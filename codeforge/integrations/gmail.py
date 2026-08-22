"""Gmail connector: read-only mail search over the Gmail REST API.

Auth is Google's OAuth refresh-token grant, the same shape `GoogleDriveAuth`
uses for Drive: a long-lived refresh token is swapped for short-lived access
tokens, minted on demand and re-minted before expiry. The REST API is called
directly over httpx, so there is no dependency on the Google client libraries.

Read-only by construction: the credentials are expected to carry only the
`gmail.readonly` scope, and this module exposes no send/modify/delete call —
there is nothing here for a staged-write flow to reach even by mistake.

Configure with `gmail_client_id`, `gmail_client_secret` and
`gmail_refresh_token` (Google Cloud Console → APIs & Services → Credentials →
OAuth client ID, Desktop app; then run the consent flow once with
`access_type=offline` and `prompt=consent` to get a refresh token that names
the `gmail.readonly` scope).
"""

from __future__ import annotations

import base64
import binascii
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector
from codeforge.knowledge import html_to_markdown_text

GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GMAIL_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"

TIMEOUT = 30
#: messages.list caps a page at 500 however much you ask for.
_MAX_PAGE = 500
#: Re-mint this many seconds before the token actually expires — enough to
#: cover a request that starts just under the wire.
_TOKEN_MARGIN_S = 60.0
_MESSAGE_URL = "https://mail.google.com/mail/u/0/#inbox/{msg_id}"
_METADATA_HEADERS = ["From", "To", "Subject", "Date"]

_NOT_CONFIGURED = (
    "Gmail is not configured: set gmail_client_id, gmail_client_secret and "
    "gmail_refresh_token (an OAuth refresh token with the gmail.readonly scope). "
    "Without credentials this would 401 rather than return an empty mailbox")


def gmail_detected(settings) -> bool:
    """Manifest detect(): configured = the full refresh-token trio is set.

    Shared by the manifest and `create_gmail_provider` so the connector card
    and the container can never disagree about what "configured" means.
    """
    return bool(getattr(settings, "gmail_client_id", "")
                and getattr(settings, "gmail_client_secret", "")
                and getattr(settings, "gmail_refresh_token", ""))


# ------------------------------------------------------------- query building

#: `newer_than:` takes days, weeks, months or years — anything else is a query
#: Gmail rejects outright.
_TIME_UNITS = "dwmy"
_NEWER_THAN_RE = re.compile(rf"^(\d+)\s*([{_TIME_UNITS}])$")


def _quote(value: str) -> str:
    """Quote a filter value if it contains spaces (Gmail reads a bare space as AND)."""
    v = value.strip()
    if not v or (v.startswith('"') and v.endswith('"')):
        return v
    return f'"{v}"' if any(ch.isspace() for ch in v) else v


def _parse_newer_than(value) -> str:
    """Normalize a time window to a Gmail `newer_than` token, e.g. "6m".

    Accepts "7d"/"2w"/"6m"/"1y" (case-insensitive, whitespace tolerated) or a
    bare number meaning days, so both `30` and `"30"` mean thirty days back.
    Anything unparseable returns "" and the caller drops the term: a malformed
    date filter makes Gmail reject the whole query, which is a worse answer
    than searching without a time bound.
    """
    if value is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{int(value)}d" if int(value) > 0 else ""
    text = str(value).strip().lower()
    if not text:
        return ""
    if text.isdigit():
        return f"{int(text)}d" if int(text) > 0 else ""
    match = _NEWER_THAN_RE.match(text)
    if not match:
        return ""
    amount, unit = int(match.group(1)), match.group(2)
    return f"{amount}{unit}" if amount > 0 else ""


def build_query(
    sender: str | None = None,
    subject: str | None = None,
    label: str | None = None,
    extra: str | None = None,
    newer_than=None,
    newer_than_days: int | None = None,
) -> str:
    """Compose a Gmail search string from the filters, e.g.
    ``from:a@b.com subject:"job alert" label:Upwork newer_than:6m``. Returns ""
    when no filters are given.

    `newer_than` carries its own unit ("7d", "2w", "6m", "1y", or a bare number
    of days); `newer_than_days` is the older days-only spelling kept for callers
    written against it. `newer_than` wins when both are supplied.
    """
    parts: list[str] = []
    if sender and sender.strip():
        parts.append(f"from:{_quote(sender)}")
    if subject and subject.strip():
        parts.append(f"subject:{_quote(subject)}")
    if label and label.strip():
        parts.append(f"label:{_quote(label)}")
    window = _parse_newer_than(
        newer_than if newer_than is not None and str(newer_than).strip() else newer_than_days)
    if window:
        parts.append(f"newer_than:{window}")
    if extra and extra.strip():
        parts.append(extra.strip())
    return " ".join(parts)


# ------------------------------------------------------------- body decoding


def _decode_b64url(data: str) -> str:
    """Decode Gmail's base64url payloads, tolerating missing padding."""
    if not data:
        return ""
    try:
        raw = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
    except (binascii.Error, ValueError):
        return ""
    return raw.decode("utf-8", errors="replace")


def _html_to_text(markup: str) -> str:
    """Flatten HTML mail to text, keeping link targets.

    Delegates to the product's single HTML-to-text implementation (the one
    behind Confluence, Drive and uploaded pages) so a mail body reads the same
    as any other ingested document — and so the URLs callers grep bodies for
    survive tag stripping.
    """
    try:
        return html_to_markdown_text(markup)
    except Exception:  # noqa: BLE001 — malformed markup is data, not a bug
        return ""


def _extract_body(payload: dict | None) -> tuple[str, str]:
    """Walk the MIME tree and return (text, html).

    `text` prefers text/plain and falls back to flattened text/html. `html` is
    the raw markup when the message carried any — a caller that needs the
    original anchors would otherwise have nothing to work with, since
    flattening drops every tag.
    """
    if not payload:
        return "", ""
    plain: list[str] = []
    html: list[str] = []

    def walk(node: dict) -> None:
        mime = (node.get("mimeType") or "").lower()
        data = (node.get("body") or {}).get("data") or ""
        if data:
            text = _decode_b64url(data)
            if mime.startswith("text/plain"):
                plain.append(text)
            elif mime.startswith("text/html"):
                html.append(text)
        for child in node.get("parts") or []:
            if isinstance(child, dict):
                walk(child)

    walk(payload)
    raw_html = "\n".join(h for h in html if h.strip()).strip()
    if plain:
        return "\n".join(p.strip() for p in plain if p.strip()).strip(), raw_html
    if raw_html:
        return _html_to_text(raw_html), raw_html
    return "", ""


def _headers_map(payload: dict | None) -> dict[str, str]:
    return {
        (h.get("name") or "").lower(): h.get("value") or ""
        for h in ((payload or {}).get("headers") or [])
        if isinstance(h, dict)
    }


def _iso_date(header_value: str, internal_ms: str | None) -> str:
    """RFC-2822 Date header → ISO-8601 UTC, falling back to internalDate."""
    if header_value:
        try:
            dt = parsedate_to_datetime(header_value)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        except (TypeError, ValueError):
            pass
    if internal_ms:
        try:
            return datetime.fromtimestamp(int(internal_ms) / 1000, tz=timezone.utc).isoformat()
        except (TypeError, ValueError, OSError):
            pass
    return ""


def _google_error(resp) -> str:
    """Pull Google's own human-readable message out of a failed response, so a
    caller sees "Invalid grant" rather than a bare status code."""
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001 — error bodies are not always JSON
        return (resp.text or "").strip()[:300] or f"HTTP {resp.status_code}"
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            return err.get("message") or str(err)
        desc = data.get("error_description")
        if err or desc:
            return f"{err}: {desc}" if err and desc else str(desc or err)
    return str(data)[:300]


# ------------------------------------------------------------------ connector


@connector(ConnectorManifest(
    id="gmail", kind="mail", title="Gmail",
    capabilities=("search", "read"),
    # All optional, with `detect` deciding configured-ness — the Drive/GCP
    # shape. The three fields are only useful as a set, so marking any one of
    # them required would make a half-filled form read as configured.
    config=(ConfigField("gmail_client_id", required=False),
            ConfigField("gmail_client_secret", secret=True, required=False),
            ConfigField("gmail_refresh_token", secret=True, required=False)),
    detect=gmail_detected))
class GmailProvider:
    """Read-only gateway to a mailbox: search by sender/subject/label and read
    individual messages, normalized to plain dicts.

    The access token and the label map are cached on the instance, so a
    long-lived provider costs one token POST per hour and one /labels call,
    rather than one of each per search.
    """

    name = "gmail"

    def __init__(self, settings=None):
        self.settings = settings
        self.client_id = (getattr(settings, "gmail_client_id", "") or "").strip()
        self.client_secret = (getattr(settings, "gmail_client_secret", "") or "").strip()
        self.refresh_token = (getattr(settings, "gmail_refresh_token", "") or "").strip()
        self._token: str = ""
        self._token_exp: float = 0.0
        self._label_ids: dict[str, str] | None = None  # name.lower() -> id
        self._label_names_by_id: dict[str, str] = {}   # id -> display name
        self._address: str | None = None              # /profile emailAddress

    # ---------------- auth ----------------

    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.refresh_token)

    def access_token(self) -> str:
        """Cached access token; only hits Google when the current one expires."""
        if not self.is_configured():
            raise RuntimeError(_NOT_CONFIGURED)
        if self._token and time.time() < self._token_exp - _TOKEN_MARGIN_S:
            return self._token
        try:
            resp = httpx.post(GOOGLE_TOKEN_URL, data={
                "client_id": self.client_id, "client_secret": self.client_secret,
                "refresh_token": self.refresh_token, "grant_type": "refresh_token"},
                timeout=TIMEOUT)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"could not reach Google's token endpoint: {exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(
                f"minting a Gmail access token failed ({resp.status_code}): "
                f"{_google_error(resp)} — the refresh token is expired or revoked, or "
                "the client id/secret do not match it")
        data = resp.json()
        token = str(data.get("access_token") or "")
        if not token:
            raise RuntimeError("Google's token endpoint returned no access_token")
        self._token = token
        self._token_exp = time.time() + float(data.get("expires_in", 3600) or 3600)
        return token

    # ---------------- transport ----------------

    def _api_get(self, path: str, params: dict | None = None) -> dict:
        token = self.access_token()
        try:
            resp = httpx.get(
                f"{GMAIL_API_BASE}{path}",
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                params=params, timeout=TIMEOUT)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Gmail request to {path} failed: {exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(
                f"Gmail API error ({resp.status_code}) on {path}: {_google_error(resp)}")
        return resp.json()

    # ---------------- labels ----------------

    def _cache_labels(self, labels: list[dict]) -> None:
        self._label_ids = {}
        self._label_names_by_id = {}
        for entry in labels:
            name, label_id = entry.get("name"), entry.get("id")
            if name and label_id:
                self._label_ids[name.lower()] = label_id
                self._label_names_by_id[label_id] = name

    def _label_map(self) -> dict[str, str]:
        """name.lower() -> label id, fetched once per instance."""
        if self._label_ids is None:
            self._cache_labels(self._api_get("/labels").get("labels") or [])
        return self._label_ids

    def _label_map_soft(self) -> dict[str, str]:
        """Same, but a failure only means "could not resolve" — the caller then
        falls back to a `label:` term and lets Gmail's own search do it."""
        try:
            return self._label_map()
        except RuntimeError:
            return {}

    def _label_names(self, label_ids: list[str]) -> list[str]:
        if not label_ids:
            return []  # nothing to resolve — don't pay for a /labels round-trip
        self._label_map_soft()  # populates the id -> name cache if it can
        return [self._label_names_by_id.get(lid, lid) for lid in label_ids]

    # ---------------- read ----------------

    @property
    def address(self) -> str:
        """The mailbox being read, from /profile. Cached because it is asked
        once per tool call and never changes for a given refresh token; ""
        when unreachable, since this only ever decorates an answer."""
        if self._address is None:
            try:
                self._address = str(self._api_get("/profile").get("emailAddress") or "")
            except Exception:  # noqa: BLE001 — naming the account is best-effort
                self._address = ""
        return self._address

    def test_connection(self) -> bool:
        """True when the credentials actually open the mailbox. Never raises —
        this is a health probe, and its caller wants a boolean either way."""
        if not self.is_configured():
            return False
        try:
            self._api_get("/profile")
            return True
        except Exception:  # noqa: BLE001 — any failure means "not reachable"
            return False

    def labels(self) -> list[str]:
        """Label display names (INBOX, STARRED, … plus user labels), sorted.
        Empty when unconfigured or unreachable; never raises, because this
        feeds pickers that must still render."""
        if not self.is_configured():
            return []
        try:
            labels = self._api_get("/labels").get("labels") or []
        except Exception:  # noqa: BLE001 — an unreachable mailbox has no labels
            return []
        self._cache_labels(labels)  # reuse the call for name -> id resolution
        return sorted(entry["name"] for entry in labels if entry.get("name"))

    def search(
        self,
        sender: str | None = None,
        subject: str | None = None,
        label: str | None = None,
        query: str | None = None,
        limit: int = 25,
        include_body: bool = False,
        newer_than=None,
        newer_than_days: int | None = None,
    ) -> list[dict]:
        """Messages matching sender/subject/label (and/or a raw Gmail query),
        newest first, as normalized dicts.

        `newer_than` bounds how far back to look and carries its own unit
        ("7d", "2w", "6m", "1y", or a bare number of days); `newer_than_days`
        is the days-only spelling. Bodies are fetched only when asked for —
        `include_body=False` costs one metadata request per message instead of
        pulling every attachment-bearing MIME tree.
        """
        if not self.is_configured():
            raise RuntimeError(_NOT_CONFIGURED)
        try:
            limit = max(1, int(limit))
        except (TypeError, ValueError):
            limit = 25

        label_ids: list[str] = []
        unresolved_label: str | None = None
        if label and label.strip():
            name = label.strip()
            label_id = self._label_map_soft().get(name.lower())
            if label_id:
                label_ids.append(label_id)
            else:
                # Unknown name: let Gmail's own search resolve it rather than
                # returning nothing.
                unresolved_label = name

        q = build_query(sender=sender, subject=subject, label=unresolved_label,
                        extra=query, newer_than=newer_than,
                        newer_than_days=newer_than_days)
        return [self.get_message(mid, include_body=include_body)
                for mid in self._list_message_ids(q, label_ids, limit)]

    def _list_message_ids(self, q: str, label_ids: list[str], limit: int) -> list[str]:
        """Page through messages.list, never asking for more than `limit`."""
        ids: list[str] = []
        page_token: str | None = None
        while len(ids) < limit:
            params: dict = {"maxResults": min(limit - len(ids), _MAX_PAGE)}
            if q:
                params["q"] = q
            if label_ids:
                params["labelIds"] = label_ids
            if page_token:
                params["pageToken"] = page_token
            data = self._api_get("/messages", params)
            page = data.get("messages") or []
            ids.extend(m["id"] for m in page if m.get("id"))
            page_token = data.get("nextPageToken")
            if not page or not page_token:
                break
        return ids[:limit]

    def get_message(self, message_id: str, include_body: bool = True) -> dict:
        """One message, normalized. Raises RuntimeError carrying Google's own
        message when the API rejects the call."""
        params: dict = ({"format": "full"} if include_body
                        else {"format": "metadata", "metadataHeaders": _METADATA_HEADERS})
        return self._normalize(self._api_get(f"/messages/{message_id}", params), include_body)

    def _normalize(self, msg: dict, include_body: bool = True) -> dict:
        payload = msg.get("payload") or {}
        headers = _headers_map(payload)
        msg_id = msg.get("id", "")
        body_text, body_html = _extract_body(payload) if include_body else ("", "")
        return {
            "id": msg_id,
            "thread_id": msg.get("threadId", ""),
            "from": headers.get("from", ""),
            "to": headers.get("to", ""),
            "subject": headers.get("subject", ""),
            "date": _iso_date(headers.get("date", ""), msg.get("internalDate")),
            "snippet": msg.get("snippet", "") or "",
            "labels": self._label_names(msg.get("labelIds") or []),
            "body_text": body_text,
            "body_html": body_html,  # raw markup when present, "" otherwise
            "url": _MESSAGE_URL.format(msg_id=msg_id),
        }


def create_gmail_provider(settings) -> GmailProvider | None:
    """Factory used by the container: a provider exists once the credential
    trio is set; every call still surfaces precise errors if the refresh token
    turns out to be revoked."""
    if gmail_detected(settings):
        return GmailProvider(settings=settings)
    return None
