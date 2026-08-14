"""Multi-channel intake: whatever arrives becomes one `ClaimSubmission`.

Claims arrive as an SMTP message, a portal form post, a REST call from a
broker's system, or a pile of files dragged into the UI. Every downstream stage
— OCR, extraction, validation — is written against exactly one shape, and this
module is the only place that knows the difference between the channels. That
boundary is what keeps a new channel from rippling through the pipeline.

Normalisation is deliberately defensive: this is the module that touches
untrusted input first. Attachment counts and sizes are capped, ZIPs are
expanded through `documents.expand_archives` (depth- and size-bounded), and
byte-identical attachments are collapsed — a forwarded email chain carrying the
same estimate four times should be one document, not four OCR bills.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import time
from pathlib import PurePosixPath

from codeforge.claims.documents import expand_archives
from codeforge.claims.schemas import Channel, ClaimSubmission, RawDocument

log = logging.getLogger("codeforge.claims.intake")

#: Per-attachment ceiling. Generous enough for a scanned 60-page medical file,
#: bounded because the sender chooses this number.
MAX_DOCUMENT_BYTES = 25 * 1024 * 1024
#: Attachments accepted from one submission, counted *after* archive expansion.
MAX_DOCUMENTS = 50
#: Free-text body kept on the claim. The full text still reaches extraction;
#: this only bounds what is persisted verbatim on the row.
MAX_BODY_CHARS = 100_000


class IntakeError(ValueError):
    """The submission cannot be turned into a claim at all (no body, no
    documents, unknown channel). Distinct from a claim that arrives *with*
    problems — those become validation issues, not intake failures."""


class ClaimIntake:
    """Normalises inbound submissions. Stateless apart from its settings, so
    one instance is shared by every channel."""

    def __init__(self, settings=None):
        self.settings = settings

    # --- channels --------------------------------------------------------
    def normalize(self, payload: dict) -> ClaimSubmission:
        """A JSON-ish payload (REST, web form, portal) → `ClaimSubmission`.

        Accepts documents as either `content_b64` (what the HTTP API sends) or
        raw `content` bytes (what the SDK and tests send), because forcing a
        base64 round-trip on an in-process caller is pure ceremony.
        """
        channel = self._channel(payload.get("channel", Channel.REST_API))
        documents = self._documents(payload.get("documents") or [])
        body = str(payload.get("body") or "")[:MAX_BODY_CHARS]
        subject = str(payload.get("subject") or "")
        if not (body.strip() or subject.strip() or documents):
            raise IntakeError("submission has no subject, body or documents")
        return ClaimSubmission(
            channel=channel, external_id=str(payload.get("external_id") or ""),
            subject=subject, body=body, sender=str(payload.get("sender") or ""),
            received_at=float(payload.get("received_at") or time.time()),
            documents=documents, metadata=dict(payload.get("metadata") or {}))

    def from_email(self, raw: bytes, *, external_id: str = "") -> ClaimSubmission:
        """A raw RFC-822 message → `ClaimSubmission`.

        The message itself is kept as an attachment as well as being unpacked
        into subject/body/sender. Extraction reads the covering note as
        evidence — it is very often where the incident date and a plain-English
        description of what happened actually live — and an adjuster later
        needs the original to check what the claimant was told.
        """
        from email import message_from_bytes
        from email.policy import default as default_policy

        message = message_from_bytes(raw, policy=default_policy)
        body_part = message.get_body(preferencelist=("plain", "html"))
        body = str(body_part.get_content()) if body_part else ""

        attachments = [RawDocument(filename=PurePosixPath(part.get_filename() or "attachment").name,
                                   media_type=part.get_content_type(),
                                   content=part.get_payload(decode=True) or b"")
                       for part in message.iter_attachments()]
        attachments.insert(0, RawDocument(filename="message.eml",
                                          media_type="message/rfc822", content=raw))
        return self.normalize({
            "channel": Channel.EMAIL,
            "external_id": external_id or str(message["Message-ID"] or ""),
            "subject": str(message["Subject"] or ""),
            "body": body,
            "sender": str(message["From"] or ""),
            "documents": [{"filename": a.filename, "media_type": a.media_type,
                           "content": a.content} for a in attachments],
        })

    def from_upload(self, files: list[tuple[str, bytes]], *, subject: str = "",
                    body: str = "", sender: str = "",
                    channel: Channel | str = Channel.UPLOAD) -> ClaimSubmission:
        """Files posted as multipart, with optional covering text."""
        return self.normalize({
            "channel": channel, "subject": subject, "body": body, "sender": sender,
            "documents": [{"filename": name, "content": data} for name, data in files]})

    # --- internals -------------------------------------------------------
    @staticmethod
    def _channel(value: Channel | str) -> Channel:
        try:
            return Channel(value)
        except ValueError as exc:
            raise IntakeError(
                f"unknown channel {value!r}; known: {[c.value for c in Channel]}") from exc

    def _documents(self, entries: list) -> list[RawDocument]:
        raw: list[RawDocument] = []
        for entry in entries:
            document = _to_raw_document(entry)
            if document is None:
                continue
            if len(document.content) > MAX_DOCUMENT_BYTES:
                log.warning("dropping oversized attachment %s (%d bytes, limit %d)",
                            document.filename, len(document.content), MAX_DOCUMENT_BYTES)
                continue
            raw.append(document)
        return _dedupe(expand_archives(raw))[:MAX_DOCUMENTS]


def _to_raw_document(entry) -> RawDocument | None:
    if isinstance(entry, RawDocument):
        return entry
    if not isinstance(entry, dict):
        log.warning("ignoring attachment of unexpected type %s", type(entry).__name__)
        return None
    content = entry.get("content")
    if isinstance(content, str):
        content = content.encode()
    if content is None:
        try:
            content = base64.b64decode(entry.get("content_b64") or "", validate=True)
        except (binascii.Error, ValueError):
            log.warning("attachment %r has undecodable base64 content; dropped",
                        entry.get("filename"))
            return None
    filename = PurePosixPath(str(entry.get("filename") or "attachment")).name
    return RawDocument(filename=filename or "attachment",
                       media_type=str(entry.get("media_type") or ""), content=content)


def _dedupe(documents: list[RawDocument]) -> list[RawDocument]:
    """Collapse byte-identical attachments, keeping the first name seen.

    Content hash rather than filename: the same estimate forwarded twice
    arrives as `estimate.pdf` and `estimate (1).pdf`, which a name-based check
    would happily process twice.
    """
    seen: set[str] = set()
    out: list[RawDocument] = []
    for document in documents:
        digest = hashlib.sha256(document.content).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        out.append(document)
    return out


def document_hash(document: RawDocument) -> str:
    """Stable identifier for an attachment's bytes. Written to the audit trail
    in place of the bytes themselves — see contract §14."""
    return hashlib.sha256(document.content).hexdigest()
