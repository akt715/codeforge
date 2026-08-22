"""The IMAP mail connector: reading a mailbox with nothing but an app password.

The Gmail connector (`codeforge/integrations/gmail.py`) can only be switched on
by somebody willing to create an OAuth client in Google Cloud Console. This one
exists so that a user who already has a Gmail app password — very likely the one
sitting in their SMTP settings — can read their own mail immediately. It is a
drop-in for the Gmail provider: the `gmail_search` / `gmail_read_message` /
`gmail_labels` chat tools call whichever of the two is connected, so the dict
shape and the newest-first ordering are load-bearing, not decoration.

What this file pins down:

* **Never mutating the mailbox.** IMAP is a read/write protocol and the obvious
  spellings (`SELECT` without `readonly`, `FETCH (RFC822)`) silently stamp
  `\\Seen` on the user's real mail. Those are the two assertions worth having a
  test suite for at all, so they get their own tests rather than a passing
  mention inside a happy-path one.
* **The SMTP credential fallback**, which is the whole reason this connector is
  cheap to turn on, plus the rule that detect and the factory can never disagree.
* **Search-criteria translation**, especially the date arithmetic behind
  `newer_than` — a wrong `SINCE` silently returns the wrong mail rather than
  failing, which is the worst kind of bug to ship in a mail reader.
* **Message ids that round-trip**: an IMAP UID is only unique inside one folder,
  so the id has to carry the folder with it or `get_message` reads the wrong
  message out of the wrong mailbox.

No socket is ever opened: `imaplib.IMAP4_SSL` is replaced with a fake server
that records every command it was handed.
"""

from __future__ import annotations

import base64
import imaplib
import re
from datetime import date, datetime

import pytest

from codeforge.integrations.imap_mail import (
    ImapMailProvider,
    create_imap_mail_provider,
    imap_mail_detected,
)

#: The dict every mail provider hands back. Shared verbatim with the Gmail
#: connector — the chat tools index into these keys without knowing which
#: provider answered, so an extra or missing key is a break, not a detail.
MESSAGE_KEYS = {
    "id", "thread_id", "from", "to", "subject", "date", "snippet",
    "labels", "body_text", "body_html", "url",
}


# --------------------------------------------------------------- raw mail

def _filler(uid: int) -> bytes:
    """A boring message whose Date rises with its UID, so "newest by arrival
    order" and "newest by Date header" agree and the ordering tests cannot pass
    by accident under one reading and fail under the other."""
    day = uid - 90  # uid 101 -> 11 Aug, uid 105 -> 15 Aug
    return (
        f"From: someone{uid}@example.com\r\n"
        f"To: me@example.com\r\n"
        f"Subject: Filler {uid}\r\n"
        f"Date: {day} Aug 2026 08:00:00 +0000\r\n"
        f"Message-ID: <filler-{uid}@example.com>\r\n"
        f"\r\n"
        f"Body of filler {uid}.\r\n"
    ).encode()


#: multipart/alternative — the shape almost all real marketing/notification mail
#: arrives in. The plain and HTML parts say different things on purpose so a
#: provider that grabs the wrong branch is caught rather than merely suspected.
MULTIPART_MSG = (
    b"From: Upwork <notifications@upwork.com>\r\n"
    b"To: me@example.com\r\n"
    b"Subject: New job matching Python\r\n"
    b"Date: 18 Aug 2026 09:15:00 +0000\r\n"
    b"Message-ID: <job-abc@upwork.com>\r\n"
    b"MIME-Version: 1.0\r\n"
    b'Content-Type: multipart/alternative; boundary="BOUND1"\r\n'
    b"\r\n"
    b"--BOUND1\r\n"
    b'Content-Type: text/plain; charset="utf-8"\r\n'
    b"\r\n"
    b"Plain branch:   there is    a new job for you.\r\n"
    b"--BOUND1\r\n"
    b'Content-Type: text/html; charset="utf-8"\r\n'
    b"\r\n"
    b"<html><body><p>HTML branch with <b>markup</b>.</p></body></html>\r\n"
    b"--BOUND1--\r\n"
)

#: No text/plain part at all. Plenty of senders ship this; without a flattening
#: step the body would come back as a wall of tags the model then tries to read.
HTML_ONLY_MSG = (
    b"From: reports@acme.com\r\n"
    b"To: me@example.com\r\n"
    b"Subject: Quarterly report\r\n"
    b"Date: 17 Aug 2026 12:00:00 +0000\r\n"
    b"MIME-Version: 1.0\r\n"
    b'Content-Type: text/html; charset="utf-8"\r\n'
    b"\r\n"
    b"<html><body><h1>Revenue</h1><p>Revenue grew by 12 percent.</p></body></html>\r\n"
)

#: A non-ASCII Subject as it actually travels on the wire (RFC 2047). Left
#: undecoded it reaches the user as "=?UTF-8?B?..." gibberish.
ENCODED_SUBJECT_TEXT = "Café ☕ Zahlungsbestätigung"
ENCODED_SUBJECT_MSG = (
    "From: billing@example.de\r\n"
    "To: me@example.com\r\n"
    "Subject: =?UTF-8?B?"
    + base64.b64encode(ENCODED_SUBJECT_TEXT.encode()).decode()
    + "?=\r\n"
    "Date: 16 Aug 2026 07:45:00 +0000\r\n"
    'Content-Type: text/plain; charset="utf-8"\r\n'
    "\r\n"
    "Vielen Dank.\r\n"
).encode()

#: UID -> raw message. Ascending UID == ascending arrival time, as on a real
#: server. 106/107/108 are the three interesting ones and are deliberately the
#: newest, so the `limit` test doubles as a check that the newest are kept.
INBOX_MESSAGES = {
    101: _filler(101), 102: _filler(102), 103: _filler(103),
    104: _filler(104), 105: _filler(105),
    106: ENCODED_SUBJECT_MSG,
    107: HTML_ONLY_MSG,
    108: MULTIPART_MSG,
}

UPWORK_MESSAGES = {7: MULTIPART_MSG}
#: Gmail's archive. Its name contains a slash, which is the case that decides
#: whether message ids can be split back apart at all.
ALL_MAIL_MESSAGES = {55: HTML_ONLY_MSG}

FOLDER_LINES = [
    b'(\\HasNoChildren) "/" "INBOX"',
    b'(\\HasChildren \\Noselect) "/" "[Gmail]"',
    b'(\\HasNoChildren \\All) "/" "[Gmail]/All Mail"',
    b'(\\HasNoChildren \\Sent) "/" "[Gmail]/Sent Mail"',
    b'(\\HasNoChildren) "/" "Upwork"',
]


# ------------------------------------------------------------- fake server

class _FakeIMAP:
    """Stand-in for `imaplib.IMAP4_SSL`, recording every command verbatim.

    It answers only the handful of commands a read-only reader needs, and it
    deliberately answers them the way a real server does rather than the way a
    test would find convenient: `UID SEARCH` returns UIDs in *ascending* order,
    so any newest-first guarantee has to be produced by the provider itself.
    """

    def __init__(self, server, host: str, port: int):
        self.server = server
        self.host = host
        self.port = port
        self.selected: str = ""
        self.logged_out = False
        self.closed = False

    # imaplib supports `with IMAP4_SSL(...) as M:`; support it too so a
    # context-manager implementation is not forced to change shape for tests.
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.logout()
        return False

    def login(self, user, password):
        self.server.logins.append((user, password))
        if self.server.login_error is not None:
            raise self.server.login_error
        return "OK", [b"LOGIN completed"]

    def login_cram_md5(self, user, password):  # pragma: no cover - defensive
        return self.login(user, password)

    def capability(self):
        self.server.commands.append(("capability",))
        caps = "IMAP4rev1 IDLE NAMESPACE UIDPLUS"
        if self.server.gmail_ext:
            caps += " X-GM-EXT-1"
        return "OK", [caps.encode()]

    def noop(self):
        self.server.commands.append(("noop",))
        return "OK", [b"NOOP completed"]

    def select(self, mailbox="INBOX", readonly=False):
        folder = _text(mailbox).strip('"')
        self.server.selects.append((folder, readonly))
        self.server.commands.append(("select", folder, readonly))
        if folder not in self.server.messages:
            return "NO", [b"Mailbox doesn't exist"]
        self.selected = folder
        return "OK", [str(len(self.server.messages[folder])).encode()]

    def list(self, directory='""', pattern="*"):
        self.server.commands.append(("list", _text(directory), _text(pattern)))
        if self.server.list_error is not None:
            raise self.server.list_error
        return "OK", list(FOLDER_LINES)

    def uid(self, command, *args):
        name = _text(command).upper()
        self.server.commands.append(("uid", name) + tuple(_text(a) for a in args if a is not None))
        if name == "SEARCH":
            return self._search(args)
        if name == "FETCH":
            return self._fetch(args)
        return "NO", [b"unsupported"]  # pragma: no cover - defensive

    def close(self):
        self.closed = True
        self.server.commands.append(("close",))
        return "OK", [b"CLOSE completed"]

    def logout(self):
        self.logged_out = True
        self.server.commands.append(("logout",))
        return "BYE", [b"LOGOUT completed"]

    def shutdown(self):  # pragma: no cover - defensive
        self.logged_out = True

    # ---- command bodies ----

    def _search(self, args) -> tuple[str, list]:
        criteria = _join_criteria(args)
        self.server.searches.append(criteria)
        if self.server.search_error is not None:
            raise self.server.search_error
        uids = sorted(self.server.messages.get(self.selected, {}))  # ascending, as IMAP does
        return "OK", [" ".join(str(u) for u in uids).encode()]

    def _fetch(self, args) -> tuple[str, list]:
        uid_arg = _text(args[0]) if args else ""
        spec = " ".join(_text(a) for a in args[1:])
        self.server.fetches.append((uid_arg, spec))
        wanted = [int(tok) for tok in re.split(r"[,\s]+", uid_arg) if tok.isdigit()]
        folder = self.server.messages.get(self.selected, {})
        response: list = []
        # Ascending, whatever order was asked for — a real server ignores the
        # order of the UID set, which is exactly why "newest first" has to be
        # the provider's job.
        for seq, uid in enumerate(sorted(u for u in wanted if u in folder), start=1):
            payload = _payload_for(folder[uid], spec)
            attrs = self._gm_attrs(uid, spec)
            if payload is None:
                response.append(f"{seq} ({attrs}UID {uid} FLAGS (\\Seen))".encode())
                continue
            head = f"{seq} ({attrs}UID {uid} BODY[] {{{len(payload)}}}".encode()
            response.append((head, payload))
            response.append(b")")
        return "OK", response

    def _gm_attrs(self, uid: int, spec: str) -> str:
        """The X-GM-* attributes Gmail interleaves into a FETCH response, only
        when the server advertises the extension and the fetch asked for them —
        a plain IMAP server has no thread ids, labels or permanent message ids
        to give, which is a branch the provider has to survive."""
        if not self.server.gmail_ext:
            return ""
        upper = spec.upper()
        parts = []
        if "X-GM-THRID" in upper:
            parts.append(f"X-GM-THRID {900000 + uid}")
        if "X-GM-MSGID" in upper:
            parts.append(f"X-GM-MSGID {800000 + uid}")
        if "X-GM-LABELS" in upper:
            parts.append('X-GM-LABELS (\\Inbox \\Important "Job Alerts")')
        return " ".join(parts) + (" " if parts else "")


def _payload_for(raw: bytes, spec: str) -> bytes | None:
    """What a FETCH of `spec` should return: the whole message, just the header
    block, or None for a metadata-only fetch such as FLAGS."""
    upper = spec.upper()
    if "HEADER" in upper:
        head, sep, _ = raw.partition(b"\r\n\r\n")
        return head + sep
    if "BODY[" in upper or "BODY.PEEK[" in upper or "RFC822" in upper:
        return raw
    return None


def _text(value) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _join_criteria(args) -> str:
    """Flatten SEARCH arguments into one wire-shaped string.

    Providers spell this either as a token list (`"FROM", "upwork.com"`) or as a
    single pre-built criteria string; quoting tokens that contain spaces makes
    both spellings land on the same text, so the assertions below don't care
    which one the implementation chose.
    """
    parts = []
    for arg in args:
        if arg is None:
            continue
        token = _text(arg)
        # A token that is already a whole term — an uppercase IMAP keyword, or
        # anything carrying its own quoting — goes on the wire untouched. Only a
        # bare multi-word *value* needs quotes added, and only because an
        # implementation that passes values as separate arguments would
        # otherwise be indistinguishable from two criteria.
        needs_quotes = (" " in token and '"' not in token
                        and not re.match(r"^[A-Z][A-Z0-9.\-]*\s", token))
        parts.append(f'"{token}"' if needs_quotes else token)
    return " ".join(parts)


class _FakeServer:
    """The mailbox and the log of what was done to it."""

    def __init__(self, messages=None, gmail_ext=True):
        # Gmail by default: imap.gmail.com is the default host and the mailbox
        # this connector was built for.
        self.gmail_ext = gmail_ext
        self.messages = messages if messages is not None else {
            "INBOX": dict(INBOX_MESSAGES), "Upwork": dict(UPWORK_MESSAGES),
            "[Gmail]/All Mail": dict(ALL_MAIL_MESSAGES)}
        self.connections: list[_FakeIMAP] = []
        self.logins: list[tuple[str, str]] = []
        self.selects: list[tuple[str, object]] = []
        self.searches: list[str] = []
        self.fetches: list[tuple[str, str]] = []
        self.commands: list[tuple] = []
        self.connect_error: BaseException | None = None
        self.login_error: BaseException | None = None
        self.list_error: BaseException | None = None
        self.search_error: BaseException | None = None

    @property
    def fetch_specs(self) -> list[str]:
        return [spec for _, spec in self.fetches]

    @property
    def fetched_uids(self) -> set[int]:
        uids: set[int] = set()
        for uid_arg, _ in self.fetches:
            uids.update(int(t) for t in re.split(r"[,\s]+", uid_arg) if t.isdigit())
        return uids


@pytest.fixture
def fake_imap(monkeypatch):
    """Install a fake IMAP server and hand it back for inspection."""

    def install(server: _FakeServer | None = None, **kwargs) -> _FakeServer:
        server = server if server is not None else _FakeServer(**kwargs)

        def factory(host="", port=993, *args, **kwargs):
            if server.connect_error is not None:
                raise server.connect_error
            conn = _FakeIMAP(server, host, int(port))
            server.connections.append(conn)
            return conn

        # Patch the stdlib attribute so `imaplib.IMAP4_SSL(...)` is caught, and
        # the module attribute too in case it was imported by name.
        monkeypatch.setattr(imaplib, "IMAP4_SSL", factory)
        monkeypatch.setattr(
            "codeforge.integrations.imap_mail.IMAP4_SSL", factory, raising=False)
        return server

    return install


# ------------------------------------------------------------- test helpers

def _configure(settings, **fields):
    for key, value in fields.items():
        setattr(settings, key, value)
    return settings


def _imap_settings(settings, **overrides):
    """Settings with explicit IMAP credentials, the normal configured case."""
    return _configure(settings, imap_username="me@example.com",
                      imap_password="app-password", **overrides)


_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun",
           "jul", "aug", "sep", "oct", "nov", "dec")


def _parse_imap_date(value: str) -> date:
    """`20-May-2026` -> date. Hand-rolled rather than strptime("%d-%b-%Y") so
    the assertion does not depend on the locale of whoever runs the suite."""
    day, month, year = value.strip('"').split("-")
    return date(int(year), _MONTHS.index(month.lower()[:3]) + 1, int(day))


def _term(criteria: str, key: str) -> str | None:
    """The value of a SEARCH term, e.g. _term(c, "FROM") -> "upwork.com"."""
    match = re.search(rf'\b{key}\b\s+(?:"([^"]*)"|([^"\s()]+))', criteria, re.IGNORECASE)
    if not match:
        return None
    return match.group(1) if match.group(1) is not None else match.group(2)


def _since_days_ago(criteria: str) -> int:
    value = _term(criteria, "SINCE")
    assert value, f"expected a SINCE term in {criteria!r}"
    return (date.today() - _parse_imap_date(value)).days


# ------------------------------------------------- configuration & detection

def test_a_bare_install_is_not_a_configured_mailbox(settings):
    """Settings ship an imap_host default, so "has a host" cannot be the test —
    only credentials can be."""
    provider = ImapMailProvider(settings=settings)
    assert provider.is_configured() is False
    assert imap_mail_detected(settings) is False
    assert create_imap_mail_provider(settings) is None


def test_explicit_imap_credentials_configure_the_connector(settings):
    _imap_settings(settings)
    assert ImapMailProvider(settings=settings).is_configured() is True
    assert imap_mail_detected(settings) is True
    assert create_imap_mail_provider(settings) is not None


def test_a_username_without_a_password_is_not_configured(settings):
    """Half a credential opens nothing; letting it read as configured would
    replace a "not connected" hint with a login failure at query time."""
    _configure(settings, imap_username="me@example.com", imap_password="")
    assert ImapMailProvider(settings=settings).is_configured() is False
    assert imap_mail_detected(settings) is False


def test_smtp_credentials_alone_configure_the_imap_connector(settings):
    """The point of this connector. A user who set up outbound mail already
    pasted a Google app password into `smtp_password`, and the same password is
    what IMAP wants — so requiring them to paste it a second time under
    `imap_*` would be asking for a step that buys nothing. (Contrast the Gmail
    connector, where SMTP settings must *not* count: OAuth cannot be derived
    from an app password. See tests/test_gmail_chat.py.)"""
    _configure(settings, smtp_host="smtp.gmail.com", smtp_username="me@example.com",
               smtp_password="app-password")
    assert imap_mail_detected(settings) is True
    assert ImapMailProvider(settings=settings).is_configured() is True
    assert create_imap_mail_provider(settings) is not None


def test_the_smtp_fallback_password_is_the_one_actually_used_to_log_in(settings, fake_imap):
    """Detecting as configured but then logging in with an empty password would
    be worse than not detecting at all."""
    server = fake_imap()
    _configure(settings, smtp_username="me@example.com", smtp_password="app-password")
    assert ImapMailProvider(settings=settings).test_connection() is True
    assert server.logins == [("me@example.com", "app-password")]


def test_explicit_imap_credentials_win_over_the_smtp_ones(settings, fake_imap):
    server = fake_imap()
    _configure(settings, imap_username="reader@example.com", imap_password="imap-secret",
               smtp_username="sender@example.com", smtp_password="smtp-secret")
    assert ImapMailProvider(settings=settings).test_connection() is True
    assert server.logins == [("reader@example.com", "imap-secret")]


@pytest.mark.parametrize("fields", [
    {},
    {"imap_username": "me@example.com"},
    {"imap_password": "app-password"},
    {"imap_username": "me@example.com", "imap_password": "app-password"},
    {"smtp_username": "me@example.com", "smtp_password": "app-password"},
    {"smtp_username": "me@example.com"},
])
def test_the_factory_and_detect_never_disagree(settings, fields):
    """The connector card reads `detect`, the container reads the factory. If
    they ever diverge the UI says "connected" while chat says "not connected"."""
    _configure(settings, **fields)
    assert (create_imap_mail_provider(settings) is not None) is imap_mail_detected(settings)


def test_the_provider_dials_the_configured_host_and_port(settings, fake_imap):
    server = fake_imap()
    _imap_settings(settings, imap_host="imap.fastmail.com", imap_port=1993)
    ImapMailProvider(settings=settings).test_connection()
    assert (server.connections[0].host, server.connections[0].port) == ("imap.fastmail.com", 1993)


def test_gmail_is_the_default_host(settings):
    """The default exists so the common case needs two fields, not four."""
    assert settings.imap_host == "imap.gmail.com"
    assert settings.imap_port == 993
    assert settings.imap_folder == "INBOX"


# ------------------------------------------------------------ health probe

def test_test_connection_is_true_when_the_credentials_open_the_mailbox(settings, fake_imap):
    server = fake_imap()
    _imap_settings(settings)
    assert ImapMailProvider(settings=settings).test_connection() is True
    assert server.logins == [("me@example.com", "app-password")]


def test_test_connection_is_false_rather_than_raising_on_a_bad_password(settings, fake_imap):
    """A health probe feeds a status dot. Its caller wants a boolean, and an
    exception here would take the whole connectors page down with it."""
    server = fake_imap()
    server.login_error = imaplib.IMAP4.error("[AUTHENTICATIONFAILED] Invalid credentials")
    _imap_settings(settings)
    assert ImapMailProvider(settings=settings).test_connection() is False


def test_test_connection_is_false_when_the_host_is_unreachable(settings, fake_imap):
    server = fake_imap()
    server.connect_error = OSError("connection refused")
    _imap_settings(settings)
    assert ImapMailProvider(settings=settings).test_connection() is False


def test_test_connection_is_false_for_an_unconfigured_provider(settings, fake_imap):
    server = fake_imap()
    assert ImapMailProvider(settings=settings).test_connection() is False
    assert server.connections == []  # no credentials, so nothing to try


# ----------------------------------------------------------------- folders

def test_labels_lists_the_mailbox_folders(settings, fake_imap):
    """IMAP folders are this connector's answer to Gmail labels — they are what
    the `gmail_labels` tool renders, so the quoting from the wire format has to
    be stripped before a user sees them."""
    fake_imap()
    _imap_settings(settings)
    names = ImapMailProvider(settings=settings).labels()
    assert "INBOX" in names and "Upwork" in names
    assert all(isinstance(n, str) and '"' not in n for n in names)


def test_labels_is_empty_rather_than_exploding_when_the_connection_dies(settings, fake_imap):
    """This feeds a picker that still has to render. An empty list reads as
    "no folders yet"; a traceback reads as a broken product."""
    server = fake_imap()
    server.connect_error = OSError("connection reset by peer")
    _imap_settings(settings)
    assert ImapMailProvider(settings=settings).labels() == []


def test_labels_is_empty_when_the_list_command_fails(settings, fake_imap):
    server = fake_imap()
    server.list_error = imaplib.IMAP4.error("LIST failed")
    _imap_settings(settings)
    assert ImapMailProvider(settings=settings).labels() == []


def test_labels_is_empty_for_an_unconfigured_provider(settings, fake_imap):
    server = fake_imap()
    assert ImapMailProvider(settings=settings).labels() == []
    assert server.connections == []


# ------------------------------------------------------- read-only guarantees

def test_the_mailbox_is_always_selected_read_only(settings, fake_imap):
    """The one that matters most. `select()` defaults to read/write in imaplib,
    and a read/write SELECT lets the server expunge on close and lets any later
    FETCH set \\Seen. This connector points at a real person's personal Gmail;
    it must not be able to change what they see in their own client."""
    server = fake_imap()
    _imap_settings(settings)
    provider = ImapMailProvider(settings=settings)
    provider.search(sender="upwork.com", include_body=True)
    provider.get_message("INBOX/108")
    provider.labels()
    assert server.selects, "expected the provider to select a mailbox"
    assert all(readonly is True for _, readonly in server.selects), server.selects


def test_bodies_are_fetched_with_peek_so_nothing_is_marked_seen(settings, fake_imap):
    """`FETCH BODY[]` and `FETCH RFC822` both set the \\Seen flag as a side
    effect; only `BODY.PEEK[...]` does not. Reading mail in CodeForge must not
    make it look read in the user's phone."""
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(sender="upwork.com", include_body=True, limit=3)
    assert server.fetch_specs, "expected the provider to fetch something"
    for spec in server.fetch_specs:
        upper = spec.upper()
        assert "BODY.PEEK[" in upper, spec
        # A bare BODY[ alongside the PEEK would undo the point of the PEEK.
        assert "BODY[" not in upper.replace("BODY.PEEK[", ""), spec
        assert "RFC822" not in upper, spec


def test_no_mutating_command_is_ever_issued(settings, fake_imap):
    """There is no staged-write path into this module, and the fake would
    happily accept a STORE/EXPUNGE — so assert the absence directly."""
    server = fake_imap()
    _imap_settings(settings)
    provider = ImapMailProvider(settings=settings)
    provider.search(sender="upwork.com", include_body=True)
    provider.get_message("INBOX/107")
    issued = {part.upper() for cmd in server.commands for part in cmd if isinstance(part, str)}
    assert not issued & {"STORE", "EXPUNGE", "COPY", "APPEND", "DELETE", "RENAME"}


def test_the_connection_is_closed_after_a_search(settings, fake_imap):
    """One search must not leave a socket and an authenticated session behind."""
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(sender="upwork.com")
    assert server.connections
    assert all(c.logged_out or c.closed for c in server.connections)


# --------------------------------------------------------- search criteria

def test_sender_becomes_a_from_criterion(settings, fake_imap):
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(sender="notifications@upwork.com")
    assert _term(server.searches[0], "FROM") == "notifications@upwork.com"


def test_subject_becomes_a_subject_criterion_even_with_spaces(settings, fake_imap):
    """A multi-word subject has to reach the server as one quoted atom; sent as
    bare tokens IMAP reads the second word as a separate (invalid) criterion."""
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(subject="job alert")
    assert _term(server.searches[0], "SUBJECT") == "job alert"


def test_sender_and_subject_combine_into_one_search(settings, fake_imap):
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(sender="upwork.com", subject="invoice")
    criteria = server.searches[0]
    assert _term(criteria, "FROM") == "upwork.com"
    assert _term(criteria, "SUBJECT") == "invoice"


def test_a_search_with_no_filters_still_asks_the_server_something(settings, fake_imap):
    """IMAP rejects an empty criteria list, so "no filters" has to become ALL
    rather than nothing."""
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(limit=2)
    assert server.searches and server.searches[0].strip()


@pytest.mark.parametrize("value,low,high", [
    ("7d", 6, 8),
    ("2w", 13, 15),
    ("30", 29, 31),
    (30, 29, 31),
    # Months and years have no fixed length; both the 30-day reading and the
    # calendar reading are defensible, so the window brackets them rather than
    # pinning an arbitrary choice.
    ("6m", 179, 185),
    ("1y", 364, 367),
])
def test_newer_than_becomes_a_since_date_the_right_distance_back(
        settings, fake_imap, value, low, high):
    """IMAP has no `newer_than:`; the window has to be turned into an absolute
    `SINCE dd-Mon-yyyy` here. Getting the arithmetic wrong returns plausible
    mail from the wrong period — a silent wrong answer, not an error."""
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(sender="upwork.com", newer_than=value)
    assert low <= _since_days_ago(server.searches[0]) <= high


def test_newer_than_days_is_still_honoured(settings, fake_imap):
    """The older days-only spelling, kept because callers were written against
    it before `newer_than` carried its own unit."""
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(newer_than_days=45)
    assert 44 <= _since_days_ago(server.searches[0]) <= 46


def test_newer_than_wins_when_both_windows_are_given(settings, fake_imap):
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(newer_than="7d", newer_than_days=365)
    assert 6 <= _since_days_ago(server.searches[0]) <= 8


@pytest.mark.parametrize("junk", ["banana", "", "  ", "3x", "-5d", "0d", "0"])
def test_an_unparseable_window_is_dropped_instead_of_raising(settings, fake_imap, junk):
    """A malformed date makes the server reject the whole SEARCH, which loses
    the results the user did ask for. Searching without a time bound is a worse
    answer than the one they wanted but a far better one than an error."""
    server = fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search(sender="upwork.com", newer_than=junk, limit=2)
    assert _term(server.searches[0], "FROM") == "upwork.com"
    assert _term(server.searches[0], "SINCE") is None
    assert len(hits) == 2


def test_label_selects_that_folder_and_ids_carry_it(settings, fake_imap):
    """`label` is a folder here. Because it changes which mailbox is open, it
    also changes what a UID means — hence the folder in every id."""
    server = fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search(label="Upwork")
    assert [folder for folder, _ in server.selects] == ["Upwork"]
    assert [h["id"] for h in hits] == ["Upwork/7"]


def test_search_defaults_to_the_configured_folder(settings, fake_imap):
    server = fake_imap()
    _imap_settings(settings, imap_folder="Upwork")
    hits = ImapMailProvider(settings=settings).search()
    assert [folder for folder, _ in server.selects] == ["Upwork"]
    assert hits[0]["id"] == "Upwork/7"


# ---------------------------------------------------- the real target case

def test_searching_upwork_mail_from_the_last_three_months(settings, fake_imap):
    """The case this connector was built for: "what has Upwork sent me lately",
    answerable with nothing but the app password already in SMTP settings."""
    server = fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search(sender="upwork.com", newer_than="3m")

    criteria = server.searches[0]
    assert _term(criteria, "FROM") == "upwork.com"
    assert 88 <= _since_days_ago(criteria) <= 93

    assert [h["id"] for h in hits] == [f"INBOX/{uid}" for uid in sorted(INBOX_MESSAGES, reverse=True)]
    assert hits[0]["from"] == "Upwork <notifications@upwork.com>"
    assert set(hits[0]) == MESSAGE_KEYS


# --------------------------------------------------------- limits & ordering

def test_limit_keeps_the_newest_messages_and_fetches_only_those(settings, fake_imap):
    """UID SEARCH answers in ascending order, so a naive `uids[:limit]` returns
    the *oldest* n — the exact opposite of what "latest 3 emails" means. The
    fetch assertion matters too: the five older messages are the expensive part
    of the mailbox and must never be pulled down at all."""
    server = fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search(limit=3)
    assert [h["id"] for h in hits] == ["INBOX/108", "INBOX/107", "INBOX/106"]
    assert server.fetched_uids == {106, 107, 108}


def test_results_are_newest_first(settings, fake_imap):
    fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search()
    dates = [h["date"] for h in hits]
    assert dates == sorted(dates, reverse=True)


def test_a_limit_larger_than_the_mailbox_returns_everything_once(settings, fake_imap):
    fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search(limit=500)
    ids = [h["id"] for h in hits]
    assert len(ids) == len(INBOX_MESSAGES) == len(set(ids))


@pytest.mark.parametrize("bad_limit", [0, -1, "many", None])
def test_a_nonsense_limit_falls_back_instead_of_raising(settings, fake_imap, bad_limit):
    """`limit` arrives from a model-authored tool call, so it can be anything."""
    fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search(limit=bad_limit)
    assert 1 <= len(hits) <= len(INBOX_MESSAGES)


# ------------------------------------------------------------ body fetching

def test_include_body_false_fetches_headers_only(settings, fake_imap):
    """A list view shows sender/subject/date. Pulling every MIME tree — image
    attachments included — to render that would make a 25-hit search enormous."""
    server = fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search(limit=3, include_body=False)
    assert all("HEADER" in spec.upper() for spec in server.fetch_specs), server.fetch_specs
    assert all(h["body_text"] == "" for h in hits)
    assert hits[0]["subject"] == "New job matching Python"  # headers still parsed


def test_include_body_true_returns_the_body_text(settings, fake_imap):
    fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search(limit=1, include_body=True)
    assert "there is" in hits[0]["body_text"]


# ---------------------------------------------------------------- parsing

def test_a_multipart_message_yields_plain_text_not_markup(settings, fake_imap):
    """text/plain is the branch a reader wants; picking text/html instead fills
    body_text with tags that the model then has to see through."""
    fake_imap()
    _imap_settings(settings)
    msg = ImapMailProvider(settings=settings).get_message("INBOX/108")
    assert "Plain branch" in msg["body_text"]
    assert "<b>" not in msg["body_text"] and "HTML branch" not in msg["body_text"]
    assert "<b>markup</b>" in msg["body_html"]  # the raw markup is still available


def test_an_html_only_message_is_converted_to_readable_text(settings, fake_imap):
    fake_imap()
    _imap_settings(settings)
    msg = ImapMailProvider(settings=settings).get_message("INBOX/107")
    assert "Revenue grew by 12 percent" in msg["body_text"]
    assert "<p>" not in msg["body_text"] and "<h1>" not in msg["body_text"]


def test_an_rfc2047_subject_decodes_to_real_characters(settings, fake_imap):
    """Non-ASCII headers travel base64-wrapped. Undecoded they surface to the
    user as `=?UTF-8?B?...?=`, which looks like a CodeForge bug."""
    fake_imap()
    _imap_settings(settings)
    msg = ImapMailProvider(settings=settings).get_message("INBOX/106")
    assert msg["subject"] == ENCODED_SUBJECT_TEXT
    assert "=?" not in msg["subject"]


def test_the_date_comes_back_as_iso_8601(settings, fake_imap):
    """Callers sort and compare these. RFC 2822 strings do neither."""
    fake_imap()
    _imap_settings(settings)
    msg = ImapMailProvider(settings=settings).get_message("INBOX/108")
    parsed = datetime.fromisoformat(msg["date"])
    assert (parsed.year, parsed.month, parsed.day) == (2026, 8, 18)


def test_the_snippet_is_a_whitespace_collapsed_head_of_the_body(settings, fake_imap):
    """The snippet is what the chat tool shows in a list of results, so it has
    to survive the ragged wrapping and indentation real mail bodies carry."""
    fake_imap()
    _imap_settings(settings)
    msg = ImapMailProvider(settings=settings).get_message("INBOX/108")
    snippet = msg["snippet"]
    assert snippet.startswith("Plain branch: there is a new job")
    assert "  " not in snippet and "\n" not in snippet and "\r" not in snippet


def test_every_message_carries_exactly_the_contract_keys(settings, fake_imap):
    """The chat tools index into these without knowing which mail provider
    answered, so search() and get_message() must agree with each other and with
    the Gmail connector."""
    fake_imap()
    _imap_settings(settings)
    provider = ImapMailProvider(settings=settings)
    from_search = provider.search(limit=1, include_body=True)[0]
    from_get = provider.get_message("INBOX/108")
    assert set(from_search) == MESSAGE_KEYS
    assert set(from_get) == MESSAGE_KEYS
    assert isinstance(from_get["labels"], list)
    assert all(isinstance(label, str) for label in from_get["labels"])
    for key in ("id", "thread_id", "from", "to", "subject", "date",
                "snippet", "body_text", "body_html", "url"):
        assert isinstance(from_get[key], str), key


# ---------------------------------------------------------- id round-trip

def test_an_id_from_search_is_accepted_by_get_message(settings, fake_imap):
    """A UID is unique only inside one folder and IMAP sequence numbers move
    under you, so the id has to name both. If this round-trip breaks, the chat
    flow "search, then open the third result" reads the wrong mail."""
    server = fake_imap()
    _imap_settings(settings)
    provider = ImapMailProvider(settings=settings)
    hit = provider.search(sender="upwork.com", limit=1)[0]

    server.selects.clear()
    server.fetches.clear()
    msg = provider.get_message(hit["id"])

    assert msg["id"] == hit["id"] == "INBOX/108"
    assert msg["subject"] == hit["subject"]
    assert [folder for folder, _ in server.selects] == ["INBOX"]
    assert server.fetched_uids == {108}


def test_an_id_from_another_folder_reaches_that_folder(settings, fake_imap):
    """The whole reason the folder is in the id: UID 7 exists in Upwork and
    means nothing in INBOX."""
    server = fake_imap()
    _imap_settings(settings)
    msg = ImapMailProvider(settings=settings).get_message("Upwork/7")
    assert [folder for folder, _ in server.selects] == ["Upwork"]
    assert server.fetched_uids == {7}
    assert msg["id"] == "Upwork/7"


# ------------------------------------------------------ unconfigured access

def test_search_on_an_unconfigured_provider_never_dials_out(settings, fake_imap):
    """Either contract-legal answer is fine (the Gmail connector raises a
    RuntimeError naming the fix; an empty list would also be honest). What is
    not fine is opening a socket with no credentials — that turns a
    misconfiguration into a hung request and, against a real host, a failed
    login attempt against the user's account."""
    server = fake_imap()
    provider = ImapMailProvider(settings=settings)
    try:
        result = provider.search(sender="upwork.com")
    except RuntimeError as exc:
        assert "imap" in str(exc).lower()
    else:
        assert result == []
    assert server.connections == []


def test_get_message_on_an_unconfigured_provider_never_dials_out(settings, fake_imap):
    server = fake_imap()
    provider = ImapMailProvider(settings=settings)
    try:
        provider.get_message("INBOX/108")
    except RuntimeError as exc:
        assert "imap" in str(exc).lower()
    assert server.connections == []


def test_the_provider_names_itself_for_the_connector_registry(settings):
    """The container and the connector card key off this."""
    assert ImapMailProvider(settings=settings).name == "imap_mail"


# ------------------------------------------- Gmail extensions vs plain IMAP

def test_gmail_supplies_the_thread_id_labels_and_deep_link(settings, fake_imap):
    """Plain IMAP has no notion of a thread, a label, or a permanent message
    id, so those three keys would be dead weight on every hit. Gmail exposes
    them through X-GM-EXT-1, which is what lets an IMAP hit carry the same
    metadata the REST connector returns — the drop-in promise in practice."""
    fake_imap()
    _imap_settings(settings)
    msg = ImapMailProvider(settings=settings).get_message("INBOX/108")
    assert msg["thread_id"] == "900108"
    assert msg["labels"] == ["INBOX", "IMPORTANT", "Job Alerts"]
    # Gmail's web UI addresses a message by its X-GM-MSGID in hex.
    assert msg["url"].endswith(format(800108, "x"))


def test_a_plain_imap_server_degrades_instead_of_failing(settings, fake_imap):
    """Fastmail, Dovecot, an ISP mailbox: no X-GM-EXT-1. The connector must
    still return the full dict, just with the Gmail-only fields empty and the
    folder standing in for the label."""
    fake_imap(gmail_ext=False)
    _imap_settings(settings)
    msg = ImapMailProvider(settings=settings).get_message("INBOX/108")
    assert set(msg) == MESSAGE_KEYS
    assert msg["thread_id"] == "" and msg["url"] == ""
    assert msg["labels"] == ["INBOX"]  # the folder is the only label there is
    assert msg["subject"] == "New job matching Python"


def test_a_raw_query_rides_on_gmails_own_search_extension(settings, fake_imap):
    """`query` is Gmail search syntax. Translating `has:attachment` into IMAP
    terms by hand is a losing game; handing it to X-GM-RAW makes Gmail run its
    own parser."""
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(query="has:attachment")
    assert _term(server.searches[0], "X-GM-RAW") == "has:attachment"


def test_a_gmail_operator_query_is_dropped_on_a_plain_server(settings, fake_imap):
    """Without X-GM-RAW there is nowhere for `has:attachment` to go. Matching
    it as literal body text would return confidently wrong results, which is
    worse than an unfiltered search the user can see is unfiltered."""
    server = fake_imap(gmail_ext=False)
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(sender="upwork.com", query="has:attachment")
    criteria = server.searches[0]
    assert _term(criteria, "FROM") == "upwork.com"
    assert "has:attachment" not in criteria


def test_a_keyword_query_becomes_a_text_match_on_a_plain_server(settings, fake_imap):
    """Bare keywords carry no Gmail-only meaning, so they do translate."""
    server = fake_imap(gmail_ext=False)
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(query="invoice")
    assert _term(server.searches[0], "TEXT") == "invoice"


def test_a_non_ascii_search_term_announces_a_charset(settings, fake_imap):
    """IMAP atoms are ASCII; an 8-bit term is only legal after CHARSET UTF-8.
    Sent without it the server rejects the whole SEARCH, so a user searching a
    German subject line would get an error rather than their mail."""
    server = fake_imap()
    _imap_settings(settings)
    ImapMailProvider(settings=settings).search(subject="Zahlungsbestätigung")
    criteria = server.searches[0]
    assert "CHARSET UTF-8" in criteria.upper()
    assert "Zahlungsbestätigung" in criteria


# ------------------------------------------------------------ folder aliases

def test_the_all_mail_alias_reaches_gmails_archive(settings, fake_imap):
    """Archived mail is not in INBOX, so "find that job alert from March" comes
    back empty without this. The alias resolves through the RFC 6154 \\All flag
    rather than the English folder name, which is localized per account."""
    server = fake_imap()
    _imap_settings(settings)
    hits = ImapMailProvider(settings=settings).search(label="all mail")
    assert [folder for folder, _ in server.selects] == ["[Gmail]/All Mail"]
    assert [h["id"] for h in hits] == ["[Gmail]/All Mail/55"]


def test_the_noselect_container_folder_is_not_offered_as_a_label(settings, fake_imap):
    """Gmail's bare "[Gmail]" node holds no mail and refuses SELECT. Listing it
    only invites a picker click that turns into an error."""
    fake_imap()
    _imap_settings(settings)
    names = ImapMailProvider(settings=settings).labels()
    assert "[Gmail]" not in names
    assert "[Gmail]/All Mail" in names


def test_an_id_whose_folder_contains_slashes_round_trips(settings, fake_imap):
    """"[Gmail]/All Mail/55" has three slashes and only the last one separates
    the uid — splitting on the first would look for folder "[Gmail]"."""
    server = fake_imap()
    _imap_settings(settings)
    msg = ImapMailProvider(settings=settings).get_message("[Gmail]/All Mail/55")
    assert [folder for folder, _ in server.selects] == ["[Gmail]/All Mail"]
    assert server.fetched_uids == {55}
    assert msg["id"] == "[Gmail]/All Mail/55"


# ------------------------------------------------------------- error paths

@pytest.mark.parametrize("bad_id", ["", "   ", "INBOX/", "INBOX/abc", "not-an-id"])
def test_a_malformed_id_is_rejected_with_an_example(settings, fake_imap, bad_id):
    """Ids reach this method from a model, which will invent one sooner or
    later. The error has to say what a real one looks like."""
    server = fake_imap()
    _imap_settings(settings)
    with pytest.raises(RuntimeError):
        ImapMailProvider(settings=settings).get_message(bad_id)
    assert server.connections == []  # rejected before dialling out


def test_reading_a_vanished_message_explains_what_happened(settings, fake_imap):
    """UIDs do not follow a message across folders and do not survive deletion,
    so a stale id from an earlier search is an expected failure, not a crash."""
    fake_imap()
    _imap_settings(settings)
    with pytest.raises(RuntimeError, match="deleted or moved"):
        ImapMailProvider(settings=settings).get_message("INBOX/999999")


def test_selecting_a_folder_that_does_not_exist_names_the_way_out(settings, fake_imap):
    fake_imap()
    _imap_settings(settings)
    with pytest.raises(RuntimeError, match=r"labels\(\)"):
        ImapMailProvider(settings=settings).search(label="Nonexistent")


def test_a_failed_search_does_not_leak_the_session(settings, fake_imap):
    """Gmail caps simultaneous IMAP sessions per account; a connector that
    abandons one per error locks the user out of their own mailbox."""
    server = fake_imap()
    server.search_error = imaplib.IMAP4.error("SEARCH command error")
    _imap_settings(settings)
    with pytest.raises(RuntimeError):
        ImapMailProvider(settings=settings).search(sender="upwork.com")
    assert all(c.logged_out or c.closed for c in server.connections)


# ------------------------------------------------- known divergence, pinned

def test_a_headers_only_hit_has_no_snippet(settings, fake_imap):
    """Pinned because it is the one place this provider does *not* match the
    Gmail connector: Gmail's API returns a server-side snippet for free, IMAP
    has none, and synthesizing one would mean fetching the body that
    include_body=False exists to avoid. Callers that want previews in a hit
    list must pass include_body=True."""
    fake_imap()
    _imap_settings(settings)
    provider = ImapMailProvider(settings=settings)
    assert provider.search(limit=1)[0]["snippet"] == ""
    assert provider.search(limit=1, include_body=True)[0]["snippet"]
