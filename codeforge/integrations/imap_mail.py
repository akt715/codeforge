"""IMAP mail connector: read-only mailbox access with nothing but an app password.

The Gmail connector next door talks to Google's REST API, which means a Google
Cloud project, an OAuth client and a consent flow before the first message can
be read. This one needs none of that: it logs into IMAP with the address and
app password the user already has, which is all Gmail asks for (Google Account
-> Security -> 2-Step Verification -> App passwords; the account password
itself is refused over IMAP).

It is a drop-in for `GmailProvider` — same method names, same normalized dict,
same newest-first ordering — so the `gmail_search` / `gmail_read_message` /
`gmail_labels` chat tools work against either provider unchanged.

Read-only by construction, exactly like the Gmail connector: every mailbox is
opened with `readonly=True`, every fetch goes through BODY.PEEK so nothing is
ever marked "\\Seen", and there is no delete/move/flag/append method here for a
staged-write flow to reach even by mistake.

Configure with `imap_host` (default imap.gmail.com), `imap_port` (993),
`imap_username`, `imap_password` and `imap_folder` (default INBOX).

CREDENTIAL FALLBACK — deliberate, not magic: when `imap_username` /
`imap_password` are empty this connector falls back to `smtp_username` /
`smtp_password`. A Gmail app password is a credential for the *account*, not
for one protocol — the same 16 characters that send mail through
smtp.gmail.com read it back through imap.gmail.com — so a deployment that has
already configured outgoing mail gets a working mailbox reader with zero new
settings. The resolution lives in `_resolve_credentials`, which both
`imap_mail_detected` and `ImapMailProvider.__init__` call, so the connector
card and the provider can never disagree about which account is in play or
whether one is configured at all.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import email
import imaplib
import re
from datetime import datetime, timedelta, timezone
from email.header import decode_header, make_header
from email.utils import parsedate_to_datetime

from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector
from codeforge.knowledge import html_to_markdown_text

DEFAULT_HOST = "imap.gmail.com"
DEFAULT_PORT = 993
DEFAULT_FOLDER = "INBOX"

#: A hung mailbox must not hang the chat turn that asked about it.
TIMEOUT = 30
#: Long enough to tell one message from another in a search hit list; chat
#: truncates further before it reaches the model.
_SNIPPET_CHARS = 200
#: Deep link for a Gmail message id (X-GM-MSGID, in hex — the form the web UI
#: puts in its own URLs). Left empty for non-Gmail servers, which have no web UI.
_MESSAGE_URL = "https://mail.google.com/mail/u/0/#all/{msg_id}"

_NOT_CONFIGURED = (
    "IMAP mail is not configured: set imap_username and imap_password (for Gmail, an app "
    "password from Google Account -> Security -> App passwords; the account password is "
    "refused over IMAP). smtp_username/smtp_password are used when the imap_* pair is "
    "blank, since the same app password works for both protocols")

#: IMAP dates are protocol syntax, not display text — `strftime("%b")` would
#: emit a localized month name on a non-English host and the server would
#: reject the whole SEARCH.
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


# ------------------------------------------------------------- configuration


def _resolve_credentials(settings) -> tuple[str, str]:
    """(username, password) for the mailbox, with the documented SMTP fallback.

    Both halves fall back independently: a deployment that names the mailbox in
    `imap_username` but keeps the one app password under `smtp_password` is the
    common case, not an odd one.
    """
    username = (getattr(settings, "imap_username", "") or "").strip()
    password = getattr(settings, "imap_password", "") or ""
    if not username:
        username = (getattr(settings, "smtp_username", "") or "").strip()
    if not password:
        password = getattr(settings, "smtp_password", "") or ""
    return username, password


def imap_mail_detected(settings) -> bool:
    """Manifest detect(): configured = a username and password resolve.

    Shared with `create_imap_mail_provider` — and, through `_resolve_credentials`,
    with the provider itself — so the connector card, the container and the
    running provider all mean the same thing by "configured". Host, port and
    folder all have defaults and so say nothing about configuredness.
    """
    username, password = _resolve_credentials(settings)
    return bool(username and password)


def _int_setting(settings, name: str, default: int) -> int:
    """A port that arrived as "993" (env vars are strings, and Settings may not
    carry this field yet) must not take the connector down."""
    try:
        value = int(getattr(settings, name, default) or default)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


# ------------------------------------------------------- folder-name encoding

#: IMAP spells non-ASCII folder names in modified UTF-7 (RFC 3501 §5.1.3): "&"
#: shifts into base64-of-UTF-16BE, "-" shifts back, and "," stands in for "/"
#: because "/" is a hierarchy separator. Names cross this boundary in both
#: directions — LIST hands them out encoded, SELECT wants them encoded back —
#: so both halves live here.


def _decode_mutf7(name: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(name):
        if name[i] != "&":
            out.append(name[i])
            i += 1
            continue
        end = name.find("-", i + 1)
        if end < 0:  # unterminated shift: emit the rest verbatim rather than lose it
            out.append(name[i:])
            break
        chunk = name[i + 1:end]
        if not chunk:
            out.append("&")  # "&-" is a literal ampersand
        else:
            b64 = chunk.replace(",", "/")
            try:
                out.append(base64.b64decode(b64 + "=" * (-len(b64) % 4)).decode("utf-16-be"))
            except (binascii.Error, ValueError, UnicodeDecodeError):
                out.append(name[i:end + 1])  # not really mUTF-7; show what the server said
        i = end + 1
    return "".join(out)


def _encode_mutf7(name: str) -> str:
    out: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            raw = base64.b64encode("".join(buf).encode("utf-16-be")).decode("ascii")
            out.append("&" + raw.rstrip("=").replace("/", ",") + "-")
            buf.clear()

    for ch in name:
        if ch == "&":
            flush()
            out.append("&-")
        elif 0x20 <= ord(ch) <= 0x7E:
            flush()
            out.append(ch)
        else:
            buf.append(ch)
    flush()
    return "".join(out)


def _quote(value: str) -> str:
    """Wrap a value as an IMAP quoted string, escaping the two chars that end one."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _quote_folder(name: str) -> str:
    return _quote(_encode_mutf7(name))


# ---------------------------------------------------------------- LIST/folders

#: `(\HasNoChildren \All) "/" "[Gmail]/All Mail"` — flags, separator, name.
_LIST_RE = re.compile(r'^\((?P<flags>[^)]*)\)\s+(?:"(?P<sep>[^"]*)"|NIL)\s+(?P<name>.+)$')

#: Gmail's special folders are named in the account's UI language ("[Gmail]/All
#: Mail", "[Gmail]/Alle Nachrichten", …), so aliases resolve through the
#: RFC 6154 special-use flag first and only fall back to the English name.
_FOLDER_ALIASES = {
    "all": "\\All", "all mail": "\\All", "allmail": "\\All", "archive": "\\All",
    "archived": "\\All", "[gmail]/all mail": "\\All",
    "sent": "\\Sent", "sent mail": "\\Sent",
    "drafts": "\\Drafts", "draft": "\\Drafts",
    "spam": "\\Junk", "junk": "\\Junk",
    "trash": "\\Trash", "bin": "\\Trash", "deleted": "\\Trash",
    "starred": "\\Flagged", "important": "\\Important",
}
_ALIAS_FALLBACK = {
    "\\All": "[Gmail]/All Mail", "\\Sent": "[Gmail]/Sent Mail",
    "\\Drafts": "[Gmail]/Drafts", "\\Junk": "[Gmail]/Spam",
    "\\Trash": "[Gmail]/Trash", "\\Flagged": "[Gmail]/Starred",
    "\\Important": "[Gmail]/Important",
}


def _parse_list_line(line) -> tuple[list[str], str]:
    """One LIST response line -> (flags, decoded folder name). ("", "") if unparseable."""
    if isinstance(line, (bytes, bytearray)):
        text = bytes(line).decode("utf-8", errors="replace")
    elif isinstance(line, tuple):  # literal-form name: (b'(...) "/" {12}', b'name')
        head = line[0].decode("utf-8", errors="replace") if isinstance(line[0], bytes) else str(line[0])
        tail = line[1].decode("utf-8", errors="replace") if isinstance(line[1], bytes) else str(line[1])
        text = re.sub(r"\{\d+\}\s*$", _quote(tail), head)
    else:
        text = str(line)
    match = _LIST_RE.match(text.strip())
    if not match:
        return [], ""
    name = match.group("name").strip()
    if name.startswith('"') and name.endswith('"') and len(name) > 1:
        name = name[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return match.group("flags").split(), _decode_mutf7(name)


def _list_folders(imap) -> list[tuple[list[str], str]]:
    typ, data = imap.list()
    if typ != "OK":
        return []
    parsed = [_parse_list_line(line) for line in (data or []) if line]
    return [(flags, name) for flags, name in parsed if name]


def _resolve_folder(imap, label: str | None, default: str) -> str:
    """Turn a caller's label into a real folder name.

    A label here is an IMAP folder, with one convenience on top: the aliases in
    `_FOLDER_ALIASES`. "all"/"all mail" reaching `[Gmail]/All Mail` is the one
    that earns its keep — archived mail is not in INBOX, so a search for an
    older job-alert mail finds nothing at all without it.
    """
    name = (label or "").strip() or default
    flag = _FOLDER_ALIASES.get(name.lower())
    if not flag:
        return name
    wanted = flag.lower()
    for flags, folder in _list_folders(imap):
        if any(f.lower() == wanted for f in flags):
            return folder
    return _ALIAS_FALLBACK.get(flag, name)


# ------------------------------------------------------------- search criteria

_TIME_UNIT_DAYS = {"d": 1, "w": 7, "m": 30, "y": 365}
_NEWER_THAN_RE = re.compile(rf"^(\d+)\s*([{''.join(_TIME_UNIT_DAYS)}])$")


def _newer_than_days(value) -> int:
    """A time window in days: "7d"/"2w"/"6m"/"1y" or a bare number of days.

    IMAP has no `newer_than:` term, only `SINCE <date>`, so unlike Gmail's own
    parser this one resolves the unit to days here. Months and years are the
    usual 30/365 approximation — the window is a "roughly how far back" filter,
    not an accounting boundary. Anything unparseable returns 0 and the caller
    drops the term: searching without a time bound beats erroring out on one
    malformed filter.
    """
    if value is None:
        return 0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0, int(value))
    text = str(value).strip().lower()
    if not text:
        return 0
    if text.isdigit():
        return max(0, int(text))
    match = _NEWER_THAN_RE.match(text)
    if not match:
        return 0
    return int(match.group(1)) * _TIME_UNIT_DAYS[match.group(2)]


def _since_date(days: int) -> str:
    """`SINCE` takes a date, not a duration — DD-Mon-YYYY, English months."""
    day = datetime.now(timezone.utc) - timedelta(days=days)
    return f"{day.day:02d}-{_MONTHS[day.month - 1]}-{day.year}"


def _is_ascii(text: str) -> bool:
    return all(ord(ch) < 128 for ch in text)


def build_criteria(
    sender: str | None = None,
    subject: str | None = None,
    query: str | None = None,
    newer_than=None,
    newer_than_days: int | None = None,
    gmail_ext: bool = False,
) -> list[str]:
    """IMAP SEARCH terms for the filters — `['FROM "a@b.com"', 'SINCE 01-Feb-2026']`.

    Terms are ANDed by the server (that is what a bare sequence means in IMAP),
    and an empty list means every message in the folder.

    `query` is raw Gmail search syntax and rides on `X-GM-RAW`, Gmail's own
    extension. Off Gmail it degrades: keyword-only queries become a `TEXT`
    match, but a query using Gmail operators (`has:attachment`, `newer_than:`)
    is dropped, because matching `newer_than:7d` as literal body text returns
    junk, and junk is a worse answer than an unfiltered one.
    """
    terms: list[str] = []
    if sender and sender.strip():
        terms.append(f"FROM {_quote(sender.strip())}")
    if subject and subject.strip():
        terms.append(f"SUBJECT {_quote(subject.strip())}")
    days = _newer_than_days(
        newer_than if newer_than is not None and str(newer_than).strip() else newer_than_days)
    if days > 0:
        terms.append(f"SINCE {_since_date(days)}")
    raw = (query or "").strip()
    if raw:
        if gmail_ext:
            terms.append(f"X-GM-RAW {_quote(raw)}")
        elif ":" not in raw:
            terms.append(f"TEXT {_quote(raw)}")
    return terms


def _uid_search(imap, terms: list[str]) -> list[str]:
    """UID SEARCH -> uids as strings, in the server's ascending order."""
    args = terms or ["ALL"]

    def issue(criteria: list[str]):
        if all(_is_ascii(term) for term in criteria):
            return imap.uid("SEARCH", *criteria)
        # 8-bit terms need an announced charset, and imaplib puts str args on
        # the wire as ASCII — hand it bytes so they survive the trip.
        return imap.uid("SEARCH", "CHARSET", "UTF-8",
                        *[term.encode("utf-8") for term in criteria])

    try:
        typ, data = issue(args)
    except imaplib.IMAP4.error as exc:
        ascii_only = [term for term in args if _is_ascii(term)]
        if len(ascii_only) == len(args):
            raise RuntimeError(f"IMAP search failed: {exc}") from exc
        # Some servers refuse CHARSET UTF-8 outright. Dropping the non-ASCII
        # terms over-returns; the caller still gets mail to look at.
        typ, data = issue(ascii_only or ["ALL"])
    if typ != "OK":
        raise RuntimeError(f"IMAP search rejected ({typ}): {' '.join(args)}")
    blob = b" ".join(part for part in (data or []) if isinstance(part, (bytes, bytearray)))
    return [uid.decode("ascii", "replace") for uid in blob.split() if uid.isdigit()]


# ---------------------------------------------------------------- fetch/decode

_HEADER_SPEC = "BODY.PEEK[HEADER.FIELDS (FROM TO SUBJECT DATE)]"
_FULL_SPEC = "BODY.PEEK[]"
#: Gmail's thread id, permanent message id and labels — the three things plain
#: IMAP has no concept of, and the reason a Gmail hit can carry the same
#: metadata the REST connector returns.
_GM_SPEC = "X-GM-THRID X-GM-MSGID X-GM-LABELS"

_UID_RE = re.compile(rb"\bUID\s+(\d+)")
_THRID_RE = re.compile(rb"\bX-GM-THRID\s+(\d+)")
_MSGID_RE = re.compile(rb"\bX-GM-MSGID\s+(\d+)")
_LABELS_RE = re.compile(rb"\bX-GM-LABELS\s+\(([^)]*)\)")
_TOKEN_RE = re.compile(r'"((?:[^"\\]|\\.)*)"|(\S+)')

#: Gmail reports system labels as flags; the REST connector reports them as
#: display names. Map them so both providers name the same label the same way.
_GM_SYSTEM_LABELS = {
    "\\inbox": "INBOX", "\\sent": "SENT", "\\draft": "DRAFT", "\\drafts": "DRAFT",
    "\\starred": "STARRED", "\\flagged": "STARRED", "\\important": "IMPORTANT",
    "\\trash": "TRASH", "\\junk": "SPAM", "\\spam": "SPAM", "\\all": "ALL MAIL",
    "\\muted": "MUTED", "\\chat": "CHAT", "\\unread": "UNREAD",
}


def _has_gmail_ext(imap) -> bool:
    """True when the server advertises X-GM-EXT-1 (X-GM-RAW, labels, thread ids).

    Asked after login on purpose: a server may advertise a shorter capability
    list to an unauthenticated client, and imaplib only snapshots the greeting.
    """
    try:
        typ, data = imap.capability()
        if typ == "OK" and data:
            caps = b" ".join(p for p in data if isinstance(p, (bytes, bytearray))).upper()
            return b"X-GM-EXT-1" in caps
    except Exception:  # noqa: BLE001 — a server that won't answer has no extensions
        pass
    return "X-GM-EXT-1" in {str(c).upper() for c in getattr(imap, "capabilities", ())}


def _decode_header(value: str) -> str:
    """RFC 2047 encoded-words -> text, so subjects aren't `=?UTF-8?B?…?=` mojibake."""
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value))).strip()
    except (UnicodeDecodeError, ValueError, LookupError):
        return value.strip()


def _iso_date(header_value: str) -> str:
    """RFC 2822 Date header -> ISO 8601 UTC. "" when the header is missing or junk."""
    if not header_value:
        return ""
    try:
        dt = parsedate_to_datetime(header_value)
    except (TypeError, ValueError):
        return ""
    if dt is None:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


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


def _part_text(part) -> str:
    try:
        payload = part.get_payload(decode=True)
    except Exception:  # noqa: BLE001 — a broken transfer encoding is data, not a bug
        return ""
    if not payload:
        return ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except (LookupError, UnicodeDecodeError):  # charset the sender invented
        return payload.decode("utf-8", errors="replace")


def _extract_body(msg) -> tuple[str, str]:
    """Walk the MIME tree and return (text, html).

    `text` prefers text/plain and falls back to flattened text/html. `html` is
    the raw markup when the message carried any — a caller that needs the
    original anchors would otherwise have nothing to work with, since
    flattening drops every tag. Attachments are skipped: the body is the
    message, not the files stapled to it.
    """
    plain: list[str] = []
    html: list[str] = []
    for part in msg.walk():
        if part.get_content_maintype() == "multipart":
            continue
        if (part.get_content_disposition() or "") == "attachment":
            continue
        ctype = (part.get_content_type() or "").lower()
        if ctype == "text/plain":
            plain.append(_part_text(part))
        elif ctype == "text/html":
            html.append(_part_text(part))
    raw_html = "\n".join(h for h in html if h.strip()).strip()
    if any(p.strip() for p in plain):
        return "\n".join(p.strip() for p in plain if p.strip()).strip(), raw_html
    if raw_html:
        return _html_to_text(raw_html), raw_html
    return "", ""


def _snippet(body_text: str) -> str:
    if not body_text:
        return ""
    return " ".join(body_text.split())[:_SNIPPET_CHARS]


def _gmail_labels(prefix: bytes) -> list[str]:
    match = _LABELS_RE.search(prefix)
    if not match:
        return []
    inner = match.group(1).decode("utf-8", errors="replace")
    names: list[str] = []
    for quoted, bare in _TOKEN_RE.findall(inner):
        token = (quoted.replace('\\"', '"').replace("\\\\", "\\") if quoted else bare)
        if not token:
            continue
        if token.startswith("\\"):
            names.append(_GM_SYSTEM_LABELS.get(token.lower(), token.lstrip("\\").upper()))
        else:
            names.append(_decode_mutf7(token))
    return names


def _fetch_items(data) -> list[tuple[bytes, bytes]]:
    """(prefix, payload) pairs out of a FETCH response, dropping the bare
    `)` continuation lines imaplib leaves between them."""
    items: list[tuple[bytes, bytes]] = []
    for item in data or []:
        if isinstance(item, tuple) and len(item) >= 2:
            head = item[0] if isinstance(item[0], (bytes, bytearray)) else b""
            body = item[1] if isinstance(item[1], (bytes, bytearray)) else b""
            items.append((bytes(head), bytes(body)))
    return items


# ------------------------------------------------------------------ connector


@connector(ConnectorManifest(
    id="imap_mail", kind="mail", title="Mail (IMAP)",
    capabilities=("search", "read"),
    # All optional, with `detect` deciding configured-ness: host, port and
    # folder have working defaults, and the credentials may legitimately be
    # blank here because they fall back to the SMTP pair.
    config=(ConfigField("imap_host", required=False),
            ConfigField("imap_port", required=False),
            ConfigField("imap_username", required=False),
            ConfigField("imap_password", secret=True, required=False),
            ConfigField("imap_folder", required=False)),
    detect=imap_mail_detected))
class ImapMailProvider:
    """Read-only gateway to a mailbox over IMAP: search by sender/subject/folder
    and read individual messages, normalized to the same plain dicts the Gmail
    connector returns.

    Nothing is cached across calls, unlike the Gmail provider's token: an IMAP
    connection is stateful (logged in, one folder selected) and holding one
    open between chat turns means a socket that has usually been dropped by a
    NAT or the server's idle timeout before the next question arrives. Each
    call therefore pays one login — a few hundred milliseconds — in exchange
    for never handing a caller a half-dead connection.
    """

    name = "imap_mail"

    def __init__(self, settings=None):
        self.settings = settings
        self.host = (getattr(settings, "imap_host", "") or "").strip() or DEFAULT_HOST
        self.port = _int_setting(settings, "imap_port", DEFAULT_PORT)
        self.folder = (getattr(settings, "imap_folder", "") or "").strip() or DEFAULT_FOLDER
        self.username, self.password = _resolve_credentials(settings)

    # ---------------- connection ----------------

    @property
    def address(self) -> str:
        """The mailbox being read. Callers surface this so an answer can say
        WHICH account it searched — with the SMTP fallback in play the user may
        not remember which one is wired up, and a model that cannot name it
        invents one."""
        return self.username

    def is_configured(self) -> bool:
        return bool(self.username and self.password)

    @contextlib.contextmanager
    def _session(self):
        """Logged-in connection, always logged out again — including when the
        body raises, so a failed search never leaks a socket or an IMAP session
        slot (Gmail caps those per account)."""
        if not self.is_configured():
            raise RuntimeError(_NOT_CONFIGURED)
        try:
            imap = imaplib.IMAP4_SSL(self.host, self.port, timeout=TIMEOUT)
        except (OSError, imaplib.IMAP4.error) as exc:
            raise RuntimeError(
                f"could not reach IMAP server {self.host}:{self.port}: {exc}") from exc
        try:
            try:
                imap.login(self.username, self.password)
            except imaplib.IMAP4.error as exc:
                raise RuntimeError(
                    f"IMAP login failed for {self.username}: {exc} — for Gmail this means the "
                    "password is not a valid app password, or IMAP access is switched off in "
                    "Gmail settings") from exc
            yield imap
        finally:
            with contextlib.suppress(Exception):  # teardown must not mask the real error
                imap.logout()

    def _select(self, imap, label: str | None) -> str:
        """Open a folder read-only and return the name it actually resolved to.

        `readonly=True` is not a preference: it is what keeps this connector
        incapable of changing the mailbox, message flags included.
        """
        folder = _resolve_folder(imap, label, self.folder)
        typ, data = imap.select(_quote_folder(folder), readonly=True)
        if typ != "OK":
            detail = b" ".join(p for p in (data or []) if isinstance(p, (bytes, bytearray)))
            raise RuntimeError(
                f"could not open IMAP folder {folder!r}: "
                f"{detail.decode('utf-8', 'replace') or typ} — call labels() for the folders "
                "this account actually has")
        return folder

    # ---------------- read ----------------

    def test_connection(self) -> bool:
        """True when the credentials actually open the configured folder. Never
        raises — this is a health probe, and its caller wants a boolean either
        way. Selecting (not just logging in) is the point: a login that lands
        on a folder the account cannot open is not a working mailbox."""
        if not self.is_configured():
            return False
        try:
            with self._session() as imap:
                self._select(imap, None)
            return True
        except Exception:  # noqa: BLE001 — any failure means "not reachable"
            return False

    def labels(self) -> list[str]:
        """Folder names (INBOX, [Gmail]/All Mail, user folders…), sorted.

        Folders are this connector's labels — on Gmail the two are the same
        thing seen from different protocols. Empty when unconfigured or
        unreachable; never raises, because this feeds pickers that must still
        render. \\Noselect entries (Gmail's bare "[Gmail]" container) are left
        out: they cannot be searched, so offering them only invites an error.
        """
        if not self.is_configured():
            return []
        try:
            with self._session() as imap:
                folders = _list_folders(imap)
        except Exception:  # noqa: BLE001 — an unreachable mailbox has no folders
            return []
        return sorted({name for flags, name in folders
                       if not any(f.lower() == "\\noselect" for f in flags)})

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
        """Messages matching sender/subject (and/or a raw Gmail query) in one
        folder, newest first, as normalized dicts.

        `label` is a folder name, defaulting to `imap_folder`; "all"/"all mail"
        reaches Gmail's archive, where mail that has left the inbox lives.
        `newer_than` bounds how far back to look and carries its own unit
        ("7d", "2w", "6m", "1y", or a bare number of days); `newer_than_days`
        is the days-only spelling.

        Bodies are fetched only when asked for: `include_body=False` pulls four
        headers per message instead of every MIME part and attachment, which is
        the difference between a fast hit list and downloading a mailbox. The
        cost is that `snippet` is empty in that mode — IMAP, unlike Gmail's
        API, has no server-side preview to hand back for free.
        """
        try:
            limit = max(1, int(limit))
        except (TypeError, ValueError):
            limit = 25
        with self._session() as imap:
            folder = self._select(imap, label)
            gmail_ext = _has_gmail_ext(imap)
            terms = build_criteria(sender=sender, subject=subject, query=query,
                                   newer_than=newer_than, newer_than_days=newer_than_days,
                                   gmail_ext=gmail_ext)
            # SEARCH answers in ascending uid order, i.e. oldest first. The last
            # `limit` of them are the newest ones; reversing puts them in the
            # order every caller of this method expects.
            uids = list(reversed(_uid_search(imap, terms)[-limit:]))
            if not uids:
                return []
            found = self._fetch(imap, folder, uids, include_body, gmail_ext)
        return [found[uid] for uid in uids if uid in found]

    def get_message(self, message_id: str, include_body: bool = True) -> dict:
        """One message, by an id from `search()`. Raises RuntimeError when the
        id is malformed or the message is gone (expunged, or moved to another
        folder — a uid does not follow a message across folders)."""
        folder, uid = self._split_id(message_id)
        with self._session() as imap:
            folder = self._select(imap, folder)
            found = self._fetch(imap, folder, [uid], include_body, _has_gmail_ext(imap))
        if uid not in found:
            raise RuntimeError(
                f"no message with uid {uid} in folder {folder!r} — it was deleted or moved "
                "since the search that produced this id")
        return found[uid]

    # ---------------- ids ----------------

    def _split_id(self, message_id: str) -> tuple[str, str]:
        """`"[Gmail]/All Mail/12345"` -> `("[Gmail]/All Mail", "12345")`.

        Split from the right, once: folder names contain slashes (Gmail's do),
        while a uid never does. A bare number is accepted as a uid in the
        configured folder, since a model asked to "read message 12345" will
        eventually send one.
        """
        raw = str(message_id or "").strip()
        if not raw:
            raise RuntimeError("a message id is required (get one from search())")
        folder, _, uid = raw.rpartition("/")
        if not uid.isdigit():
            raise RuntimeError(
                f"malformed message id {raw!r}: expected \"<folder>/<uid>\", e.g. \"INBOX/12345\", "
                "as returned by search()")
        return (folder or self.folder), uid

    @staticmethod
    def _make_id(folder: str, uid: str) -> str:
        """Folder + uid, because a uid is only unique within one folder — and
        IMAP sequence numbers, the other candidate, renumber on expunge and so
        would point at a different message by the next call."""
        return f"{folder}/{uid}"

    # ---------------- fetch ----------------

    def _fetch(self, imap, folder: str, uids: list[str], include_body: bool,
               gmail_ext: bool) -> dict[str, dict]:
        """uid -> normalized dict, for a batch of uids in the selected folder.

        One FETCH for the whole batch: 25 round trips to a server on the other
        side of the Atlantic is the difference between a fast search and a
        slow one. BODY.PEEK (never BODY) is what keeps reading a message from
        marking it read.
        """
        spec = _FULL_SPEC if include_body else _HEADER_SPEC
        spec = f"({_GM_SPEC} {spec})" if gmail_ext else f"({spec})"
        typ, data = imap.uid("FETCH", ",".join(uids), spec)
        if typ != "OK":
            raise RuntimeError(f"IMAP fetch failed ({typ}) for {len(uids)} message(s)")
        out: dict[str, dict] = {}
        for prefix, raw in _fetch_items(data):
            match = _UID_RE.search(prefix)
            if not match:
                continue  # untagged noise (FLAGS updates, the closing paren)
            uid = match.group(1).decode("ascii")
            out[uid] = self._normalize(folder, uid, prefix, raw, include_body)
        return out

    def _normalize(self, folder: str, uid: str, prefix: bytes, raw: bytes,
                   include_body: bool) -> dict:
        """One FETCH response -> the shared mail dict. Same keys as the Gmail
        connector's `_normalize`, in the same order, so a caller cannot tell
        which provider answered."""
        msg = email.message_from_bytes(raw)
        body_text, body_html = _extract_body(msg) if include_body else ("", "")
        thrid = _THRID_RE.search(prefix)
        msgid = _MSGID_RE.search(prefix)
        labels = _gmail_labels(prefix) if _LABELS_RE.search(prefix) else [folder]
        return {
            "id": self._make_id(folder, uid),
            # Gmail's thread id when the server has one; plain IMAP has no
            # threading concept, and inventing one from References would give
            # callers an id no other call accepts.
            "thread_id": thrid.group(1).decode("ascii") if thrid else "",
            "from": _decode_header(msg.get("From", "")),
            "to": _decode_header(msg.get("To", "")),
            "subject": _decode_header(msg.get("Subject", "")),
            "date": _iso_date(msg.get("Date", "")),
            "snippet": _snippet(body_text),  # "" without a body — see search()
            "labels": labels,
            "body_text": body_text,
            "body_html": body_html,  # raw markup when present, "" otherwise
            "url": (_MESSAGE_URL.format(msg_id=format(int(msgid.group(1)), "x"))
                    if msgid else ""),
        }


def create_imap_mail_provider(settings) -> ImapMailProvider | None:
    """Factory used by the container: a provider exists once a username and
    password resolve (`imap_*`, else the `smtp_*` fallback). Every call still
    surfaces precise errors if the app password turns out to be wrong or IMAP
    is disabled on the account."""
    if imap_mail_detected(settings):
        return ImapMailProvider(settings=settings)
    return None
