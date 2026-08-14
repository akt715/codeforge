"""Document AI layer: turn attachment bytes into text, pages and tables.

Pluggable behind `DocumentAIAdapter` with the same registry shape the rest of
CodeForge uses for swappable backends. The default `local` adapter is the one
that matters most: it must work on a machine with nothing installed but the
core dependencies, because a claims intake that refuses to accept an email
until someone runs `pip install pytesseract` is not an intake at all. Every
optional dependency therefore degrades to a *warning on the document* naming
the pip package, never an exception.

Cloud adapters (Azure/Google/AWS) are thin httpx REST wrappers — no vendor
SDKs, matching how `codeforge/llm/providers.py` treats model vendors — and are
never reachable from tests because `create_document_ai` falls back to `local`
whenever the configured adapter reports `available() is False`.
"""

from __future__ import annotations

import base64
import io
import logging
import re
import time
import zipfile
from abc import ABC, abstractmethod
from pathlib import PurePosixPath
from typing import Callable

import httpx

from codeforge.claims.schemas import DocType, DocumentPage, ExtractedDocument, RawDocument

log = logging.getLogger("codeforge.claims.documents")

#: Recursion ceiling for nested ZIPs. Three is generous for real submissions
#: (an adjuster forwarding a zipped mail folder containing a zipped photo set)
#: and low enough that a zip bomb runs out of depth long before it runs out of
#: our memory.
MAX_ARCHIVE_DEPTH = 3
#: Cumulative *uncompressed* budget across one expansion. Enforced on the
#: running total rather than per entry, because the classic compression bomb is
#: many individually-plausible members.
MAX_ARCHIVE_BYTES = 200 * 1024 * 1024

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
_TEXT_SUFFIXES = {".txt", ".eml", ".msg", ".md", ".csv", ".json", ".html", ".htm"}


class DocumentAIAdapter(ABC):
    """One document-understanding backend.

    `analyze` must never raise for a *recoverable* problem (unreadable page,
    missing optional parser, no text layer). Those become warnings on the
    returned document so the pipeline can carry on with whatever was legible
    and surface the gap to a human. It may raise for genuinely fatal ones — a
    dead cloud endpoint — which the pipeline converts into an OCR_FAILURE
    exception row and retries.
    """

    name: str = "base"

    @abstractmethod
    def analyze(self, content: bytes, filename: str, media_type: str = "") -> ExtractedDocument:
        """Bytes → text, pages, tables, an engine confidence and warnings."""

    def available(self) -> bool:
        """False when credentials or dependencies are missing.

        Checked *before* use so a half-configured cloud adapter degrades to
        `local` at construction time, rather than failing on the first real
        claim that arrives at 2am.
        """
        return True


_ADAPTERS: dict[str, Callable[..., DocumentAIAdapter]] = {}


def register_document_ai(name: str, factory: Callable[..., DocumentAIAdapter]) -> Callable:
    _ADAPTERS[name] = factory
    return factory


def available_document_ai() -> list[str]:
    return sorted(_ADAPTERS)


def create_document_ai(settings) -> DocumentAIAdapter:
    """The configured adapter, or `local` when it cannot actually run.

    The fallback is deliberate and logged rather than fatal: a claim that lands
    while an Azure key is expired should be processed at lower confidence and
    flagged, not rejected. `local` itself is unconditionally constructible.
    """
    name = getattr(settings, "claims_document_ai", "local") or "local"
    factory = _ADAPTERS.get(name)
    if factory is None:
        log.warning("unknown claims_document_ai %r; falling back to 'local'. Registered: %s",
                    name, available_document_ai())
        return _ADAPTERS["local"](settings=settings)
    adapter = factory(settings=settings)
    if not adapter.available():
        log.warning("document AI adapter %r is configured but not usable "
                    "(missing credentials or dependencies); falling back to 'local'", name)
        return _ADAPTERS["local"](settings=settings)
    return adapter


# --------------------------------------------------------------------------
# deterministic document classification
# --------------------------------------------------------------------------

#: Keyword → DocType, checked against filename + the first page of text. Ordered
#: most-specific first: "acord" beats "claim form", "police report" beats
#: "report". A language model is deliberately NOT used here — this runs before
#: OCR routing, on every attachment, and must be free, instant and reproducible.
_DOC_TYPE_KEYWORDS: tuple[tuple[DocType, tuple[str, ...]], ...] = (
    (DocType.ACORD_FORM, ("acord", "acord 1", "standard property loss notice")),
    (DocType.POLICE_REPORT, ("police report", "incident report", "officer",
                             "traffic collision report", "police department")),
    (DocType.MEDICAL_REPORT, ("medical report", "diagnosis", "attending physician",
                              "discharge summary", "icd-10", "treatment plan")),
    (DocType.REPAIR_ESTIMATE, ("repair estimate", "estimate of repair", "body shop",
                               "labor hours", "parts and labor", "collision estimate")),
    (DocType.INVOICE, ("invoice", "invoice no", "bill to", "amount due")),
    (DocType.RECEIPT, ("receipt", "paid in full", "transaction id")),
    (DocType.CLAIM_FORM, ("claim form", "notice of loss", "first notice of loss",
                          "fnol", "claim number")),
    (DocType.CORRESPONDENCE, ("letter", "to whom it may concern", "dear sir")),
)


def classify_document(filename: str, text: str) -> DocType:
    """Keyword/heuristic document type. Never calls an LLM.

    Filename evidence is weighted above body text: a file someone deliberately
    named `police-report.pdf` is stronger evidence than the word "officer"
    appearing once in a covering email.
    """
    name = (filename or "").lower()
    suffix = PurePosixPath(name).suffix
    body = (text or "")[:4000].lower()

    for doc_type, keywords in _DOC_TYPE_KEYWORDS:
        if any(k.replace(" ", "-") in name or k.replace(" ", "_") in name
               or k in name for k in keywords):
            return doc_type

    if suffix in _IMAGE_SUFFIXES:
        return DocType.PHOTO
    if suffix in (".eml", ".msg") or name.endswith("email.txt"):
        return DocType.EMAIL

    for doc_type, keywords in _DOC_TYPE_KEYWORDS:
        if any(k in body for k in keywords):
            return doc_type

    # An email that arrived as raw text still looks like an email in the body.
    if re.search(r"^(from|subject|to):", body, re.M | re.I):
        return DocType.EMAIL
    return DocType.UNKNOWN


# --------------------------------------------------------------------------
# archive expansion
# --------------------------------------------------------------------------

def _is_safe_member(name: str) -> bool:
    """Reject anything that would escape the (notional) extraction root.

    We never write these to disk — expansion is entirely in memory — so this is
    not about a traversal write. It is about the *name* travelling onward into
    a document record, a DMS upload path and an audit line: a member called
    `../../etc/passwd` is an attacker probing, and the honest response is to
    drop it rather than sanitise it into something that looks legitimate.
    """
    if not name or name.endswith("/"):
        return False
    if name.startswith("/") or name.startswith("\\") or ":" in name[:3]:
        return False
    parts = PurePosixPath(name.replace("\\", "/")).parts
    return ".." not in parts


def expand_archives(docs: list[RawDocument], _depth: int = 0,
                    _budget: list[int] | None = None) -> list[RawDocument]:
    """Recursively replace ZIP attachments with their members.

    Bounded on three axes — nesting depth, cumulative uncompressed size, and
    member-name safety — because this is the one place in intake where a
    remote party chooses how much work the server does.
    """
    budget = _budget if _budget is not None else [MAX_ARCHIVE_BYTES]
    out: list[RawDocument] = []
    for doc in docs:
        if not doc.content[:4].startswith(b"PK\x03\x04"):
            out.append(doc)
            continue
        if _depth >= MAX_ARCHIVE_DEPTH:
            log.warning("archive %s exceeds the depth limit of %d; kept unexpanded",
                        doc.filename, MAX_ARCHIVE_DEPTH)
            out.append(doc)
            continue
        try:
            archive = zipfile.ZipFile(io.BytesIO(doc.content))
        except zipfile.BadZipFile:
            log.warning("attachment %s looks like a ZIP but could not be opened", doc.filename)
            out.append(doc)
            continue

        members: list[RawDocument] = []
        with archive:
            for info in archive.infolist():
                if info.is_dir() or not _is_safe_member(info.filename):
                    if not info.is_dir():
                        log.warning("dropping unsafe archive member %r from %s",
                                    info.filename, doc.filename)
                    continue
                if info.file_size > budget[0]:
                    log.warning("archive %s exceeds the %d byte expansion budget; truncating",
                                doc.filename, MAX_ARCHIVE_BYTES)
                    break
                try:
                    payload = archive.read(info)
                except (RuntimeError, zipfile.BadZipFile) as exc:
                    # Encrypted or corrupt member: skip it, keep the rest.
                    log.warning("could not read %s from %s: %s", info.filename, doc.filename, exc)
                    continue
                budget[0] -= len(payload)
                members.append(RawDocument(
                    filename=PurePosixPath(info.filename).name,
                    media_type=_guess_media_type(info.filename),
                    content=payload))
        out.extend(expand_archives(members, _depth + 1, budget))
    return out


def _guess_media_type(filename: str) -> str:
    import mimetypes
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def _looks_like_text(content: bytes) -> bool:
    """Sniff a suffix-less attachment. A claim forwarded by a mail gateway
    routinely arrives as `part-001` with no extension at all, and refusing to
    read a perfectly legible plain-text notice of loss over a missing `.txt`
    would be an absurd reason to fail a claim."""
    if not content:
        return False
    sample = content[:1024]
    printable = bytes(range(32, 127)) + b"\r\n\t"
    return not sample.translate(None, printable)


# --------------------------------------------------------------------------
# local adapter (default)
# --------------------------------------------------------------------------

class LocalDocumentAI(DocumentAIAdapter):
    """Offline document reader: pypdf for text PDFs, pytesseract when a PDF has
    no text layer, stdlib decoding for email and plain text.

    Confidence is a coarse, honest statement about *how* the text was obtained
    rather than a model score, because everything downstream multiplies field
    confidence by it: a clean digital PDF is near-certain, an OCR pass is not,
    and a document we could not read at all is zero. Getting that ordering
    right matters more than the exact numbers.
    """

    name = "local"

    #: Provenance-based confidence. See the class docstring.
    CONF_DIGITAL_TEXT = 0.95
    CONF_PDF_TEXT = 0.92
    CONF_OCR = 0.6
    CONF_NONE = 0.0

    def __init__(self, settings=None):
        self.settings = settings

    def analyze(self, content: bytes, filename: str, media_type: str = "") -> ExtractedDocument:
        suffix = PurePosixPath((filename or "").lower()).suffix
        warnings: list[str] = []

        if content[:5] == b"%PDF-" or suffix == ".pdf":
            pages, confidence, warnings = self._read_pdf(content)
        elif suffix in _IMAGE_SUFFIXES or (media_type or "").startswith("image/"):
            text, ocr_warnings = self._ocr_image(content)
            warnings = ocr_warnings
            pages = [DocumentPage(page_no=1, text=text)]
            confidence = self.CONF_OCR if text else self.CONF_NONE
        elif suffix in (".eml", ".msg"):
            pages = [DocumentPage(page_no=1, text=self._read_email(content))]
            confidence = self.CONF_DIGITAL_TEXT
        elif suffix in _TEXT_SUFFIXES or _looks_like_text(content):
            pages = [DocumentPage(page_no=1, text=self._decode(content))]
            confidence = self.CONF_DIGITAL_TEXT
        else:
            warnings.append(
                f"UNSUPPORTED_FORMAT: no local reader for '{suffix or media_type or 'unknown'}'")
            pages, confidence = [], self.CONF_NONE

        full_text = "\n\n".join(p.text for p in pages if p.text).strip()
        if not full_text and not warnings:
            warnings.append("EMPTY_DOCUMENT: the reader produced no text")
        return ExtractedDocument(
            doc_id=f"doc_{int(time.time() * 1000) % 10**10}_{abs(hash(filename)) % 10**6}",
            filename=filename, media_type=media_type or _guess_media_type(filename),
            doc_type=classify_document(filename, full_text),
            page_count=len(pages), pages=pages, full_text=full_text,
            confidence=confidence if full_text else self.CONF_NONE,
            engine=self.name, warnings=warnings)

    # --- readers ---------------------------------------------------------
    def _read_pdf(self, content: bytes) -> tuple[list[DocumentPage], float, list[str]]:
        try:
            from pypdf import PdfReader
        except ImportError:
            return ([], self.CONF_NONE,
                    ["PDF_PARSER_UNAVAILABLE: install pypdf to read PDF attachments "
                     "(pip install pypdf)"])
        warnings: list[str] = []
        try:
            reader = PdfReader(io.BytesIO(content))
            raw_pages = list(reader.pages)
        except Exception as exc:                      # noqa: BLE001 — malformed PDFs are routine
            return [], self.CONF_NONE, [f"OCR_FAILURE: could not open the PDF ({exc})"]

        pages: list[DocumentPage] = []
        for index, page in enumerate(raw_pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:                  # noqa: BLE001 — one bad page, not a bad file
                text = ""
                warnings.append(f"MISSING_PAGES: page {index} could not be read ({exc})")
            pages.append(DocumentPage(page_no=index, text=text.strip()))

        if any(p.text for p in pages):
            return pages, self.CONF_PDF_TEXT, warnings

        # No text layer anywhere: a scan. OCR is the only way through, and it is
        # optional, so say so on the document instead of returning silence.
        text, ocr_warnings = self._ocr_pdf(content)
        warnings.extend(ocr_warnings)
        if text:
            return [DocumentPage(page_no=1, text=text)], self.CONF_OCR, warnings
        return pages, self.CONF_NONE, warnings

    def _ocr_pdf(self, content: bytes) -> tuple[str, list[str]]:
        try:
            import pytesseract
            from pdf2image import convert_from_bytes
        except ImportError:
            return "", ["OCR_UNAVAILABLE: this PDF has no text layer and OCR is not "
                        "installed (pip install pytesseract pdf2image, plus the "
                        "tesseract and poppler binaries)"]
        try:
            images = convert_from_bytes(content)
            return "\n\n".join(pytesseract.image_to_string(img) for img in images).strip(), []
        except Exception as exc:                      # noqa: BLE001 — OCR is best-effort
            return "", [f"OCR_FAILURE: OCR of the scanned PDF failed ({exc})"]

    def _ocr_image(self, content: bytes) -> tuple[str, list[str]]:
        try:
            import pytesseract
            from PIL import Image
        except ImportError:
            return "", ["OCR_UNAVAILABLE: install OCR support to read image attachments "
                        "(pip install pytesseract pillow, plus the tesseract binary)"]
        try:
            return pytesseract.image_to_string(Image.open(io.BytesIO(content))).strip(), []
        except Exception as exc:                      # noqa: BLE001
            return "", [f"OCR_FAILURE: could not OCR the image ({exc})"]

    def _read_email(self, content: bytes) -> str:
        """Headers a human would care about, then the plain-text body.

        Subject/From/Date are kept as text because the extraction prompt reads
        them as evidence — "the incident date is in the email header" is a real
        and common case.
        """
        from email import message_from_bytes
        from email.policy import default as default_policy

        try:
            message = message_from_bytes(content, policy=default_policy)
        except Exception:                             # noqa: BLE001 — fall back to raw text
            return self._decode(content)
        header_lines = [f"{h}: {message[h]}" for h in ("From", "To", "Subject", "Date")
                        if message[h]]
        try:
            body_part = message.get_body(preferencelist=("plain", "html"))
            body = body_part.get_content() if body_part else ""
        except Exception:                             # noqa: BLE001
            body = self._decode(content)
        return "\n".join(header_lines + ["", str(body).strip()]).strip()

    @staticmethod
    def _decode(content: bytes) -> str:
        return content.decode("utf-8", errors="replace").strip()


register_document_ai("local", LocalDocumentAI)


# --------------------------------------------------------------------------
# cloud adapters — thin REST, no vendor SDKs
# --------------------------------------------------------------------------

class _RestDocumentAI(DocumentAIAdapter):
    """Shared plumbing for the hosted layout engines.

    They differ only in endpoint, auth header and response shape; the failure
    policy is identical, and it is the interesting part: a transport or auth
    failure *raises*, because unlike a missing OCR binary it is not something
    the pipeline can meaningfully continue past — the pipeline's retry/exception
    machinery is the right place to handle it.
    """

    timeout_s = 120.0

    def _post(self, url: str, headers: dict, json_body: dict) -> dict:
        response = httpx.post(url, headers=headers, json=json_body, timeout=self.timeout_s)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _document(doc_id: str, filename: str, media_type: str, pages: list[DocumentPage],
                  engine: str, confidence: float) -> ExtractedDocument:
        full_text = "\n\n".join(p.text for p in pages if p.text).strip()
        return ExtractedDocument(
            doc_id=doc_id, filename=filename, media_type=media_type,
            doc_type=classify_document(filename, full_text), page_count=len(pages),
            pages=pages, full_text=full_text, confidence=confidence, engine=engine)


class AzureDocumentAI(_RestDocumentAI):
    """Azure AI Document Intelligence `prebuilt-layout` over REST.

    The analyze call is asynchronous (202 + Operation-Location), so this polls;
    there is no SDK dependency and no callback endpoint to expose.
    """

    name = "azure"
    api_version = "2024-11-30"
    poll_interval_s = 1.0
    max_polls = 60

    def __init__(self, settings=None):
        self.endpoint = (getattr(settings, "claims_azure_endpoint", "") or "").rstrip("/")
        self.key = getattr(settings, "claims_azure_key", "") or ""

    def available(self) -> bool:
        return bool(self.endpoint and self.key)

    def analyze(self, content: bytes, filename: str, media_type: str = "") -> ExtractedDocument:
        url = (f"{self.endpoint}/documentintelligence/documentModels/prebuilt-layout:analyze"
               f"?api-version={self.api_version}")
        headers = {"Ocp-Apim-Subscription-Key": self.key}
        started = httpx.post(url, headers=headers,
                             json={"base64Source": base64.b64encode(content).decode()},
                             timeout=self.timeout_s)
        started.raise_for_status()
        operation = started.headers.get("Operation-Location", "")
        if not operation:
            raise RuntimeError("Azure Document Intelligence did not return an Operation-Location")

        result: dict = {}
        for _ in range(self.max_polls):
            time.sleep(self.poll_interval_s)
            poll = httpx.get(operation, headers=headers, timeout=self.timeout_s)
            poll.raise_for_status()
            body = poll.json()
            if body.get("status") in ("succeeded", "failed"):
                if body.get("status") == "failed":
                    raise RuntimeError(f"Azure analyze failed: {body.get('error')}")
                result = body.get("analyzeResult", {})
                break
        else:
            raise TimeoutError("Azure Document Intelligence analyze did not finish in time")

        pages = [DocumentPage(page_no=int(p.get("pageNumber", i + 1)),
                              text="\n".join(line.get("content", "")
                                             for line in p.get("lines", [])))
                 for i, p in enumerate(result.get("pages", []))]
        for table in result.get("tables", []):
            grid = _grid_from_cells(table.get("cells", []), table.get("rowCount", 0),
                                    table.get("columnCount", 0))
            page_no = int((table.get("boundingRegions") or [{}])[0].get("pageNumber", 1))
            for page in pages:
                if page.page_no == page_no:
                    page.tables.append(grid)
                    break
        return self._document(f"az_{abs(hash(filename)) % 10**10}", filename, media_type,
                              pages, self.name, 0.97)


def _grid_from_cells(cells: list[dict], rows: int, columns: int) -> list[list[str]]:
    grid = [["" for _ in range(max(columns, 1))] for _ in range(max(rows, 1))]
    for cell in cells:
        r, c = int(cell.get("rowIndex", 0)), int(cell.get("columnIndex", 0))
        if r < len(grid) and c < len(grid[r]):
            grid[r][c] = cell.get("content", "")
    return grid


class GoogleDocumentAI(_RestDocumentAI):
    """Google Document AI processor, synchronous `:process` endpoint."""

    name = "google"

    def __init__(self, settings=None):
        #: Full resource name, e.g.
        #: projects/123/locations/us/processors/abc — it encodes the region, so
        #: the endpoint host is derived from it rather than configured twice.
        self.processor = getattr(settings, "claims_google_processor", "") or ""
        self.key = getattr(settings, "claims_google_key", "") or ""

    def available(self) -> bool:
        return bool(self.processor and self.key)

    def analyze(self, content: bytes, filename: str, media_type: str = "") -> ExtractedDocument:
        location = "us"
        parts = self.processor.split("/")
        if "locations" in parts:
            location = parts[parts.index("locations") + 1]
        url = (f"https://{location}-documentai.googleapis.com/v1/{self.processor}:process")
        body = self._post(url, {"Authorization": f"Bearer {self.key}"},
                          {"rawDocument": {"content": base64.b64encode(content).decode(),
                                           "mimeType": media_type or "application/pdf"}})
        document = body.get("document", {})
        text = document.get("text", "")
        pages = [DocumentPage(page_no=int(p.get("pageNumber", i + 1)),
                              text=_google_segment(text, p.get("layout", {})))
                 for i, p in enumerate(document.get("pages", []))]
        return self._document(f"gc_{abs(hash(filename)) % 10**10}", filename, media_type,
                              pages, self.name, 0.96)


def _google_segment(text: str, layout: dict) -> str:
    """Google returns offsets into one flat document string, not per-page text."""
    segments = (layout.get("textAnchor") or {}).get("textSegments") or []
    return "".join(text[int(s.get("startIndex", 0)):int(s.get("endIndex", 0))]
                   for s in segments)


class TextractDocumentAI(_RestDocumentAI):
    """AWS Textract `AnalyzeDocument`.

    SigV4 is not implemented here; this expects a pre-signed proxy or a
    session token supplied as `claims_policy_api_token`-style credentials, and
    reports `available() is False` otherwise. Signing AWS requests by hand is a
    genuine footgun and pulling in botocore for one call would contradict the
    no-vendor-SDK rule the rest of the platform follows.
    """

    name = "textract"

    def __init__(self, settings=None):
        self.endpoint = (getattr(settings, "claims_textract_endpoint", "") or "").rstrip("/")
        self.token = getattr(settings, "claims_textract_token", "") or ""

    def available(self) -> bool:
        return bool(self.endpoint and self.token)

    def analyze(self, content: bytes, filename: str, media_type: str = "") -> ExtractedDocument:
        body = self._post(
            self.endpoint,
            {"Authorization": f"Bearer {self.token}",
             "X-Amz-Target": "Textract.AnalyzeDocument",
             "Content-Type": "application/x-amz-json-1.1"},
            {"Document": {"Bytes": base64.b64encode(content).decode()},
             "FeatureTypes": ["TABLES", "FORMS"]})
        by_page: dict[int, list[str]] = {}
        for block in body.get("Blocks", []):
            if block.get("BlockType") == "LINE":
                by_page.setdefault(int(block.get("Page", 1)), []).append(block.get("Text", ""))
        pages = [DocumentPage(page_no=n, text="\n".join(lines))
                 for n, lines in sorted(by_page.items())]
        return self._document(f"tx_{abs(hash(filename)) % 10**10}", filename, media_type,
                              pages, self.name, 0.94)


register_document_ai("azure", AzureDocumentAI)
register_document_ai("google", GoogleDocumentAI)
register_document_ai("textract", TextractDocumentAI)
