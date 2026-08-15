"""Google Drive as a knowledge source: recursion, token refresh, backoff.

Offline throughout — a `FakeDriveClient` stands in for `httpx.Client`, which is
injectable precisely so this file needs no network and no `google-api-python-client`.
`conftest.py`'s autouse guard fails anything that tries to reach out anyway.

The three cases that carry the design, and why a "does it list files?" test
would not catch any of them:

* **Recursion with a cycle.** Drive is a graph, not a tree: a file can have
  several parents and a shortcut can point at an ancestor. Without a visited
  set that is an infinite enumeration, and the failure mode is a hung sync
  rather than a wrong answer, so it has to be asserted with a deliberate loop.
* **Token expiry mid-sync.** Google's access tokens last an hour. The old
  connector captured one at construction, so every sync longer than that died
  at a 401 — and the bigger the Drive, the more certain that was. The test
  advances a fake clock past expiry *between* items and asserts a second mint.
* **Missing credentials raise.** Returning `[]` would be indistinguishable from
  an empty Drive, and an operator would spend the afternoon looking at their
  sharing settings. This is the same contract `test_gdrive_sharepoint.py`
  already holds the `DocConnector` to.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from codeforge.config import Settings
from codeforge.container import Container
from codeforge.sync.gdrive import DriveAuthError, GoogleDriveSource, gdrive_configured

FOLDER = "application/vnd.google-apps.folder"
GDOC = "application/vnd.google-apps.document"
SHORTCUT = "application/vnd.google-apps.shortcut"
SHEET = "application/vnd.google-apps.spreadsheet"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# ---------------------------------------------------------------- fake Drive

class FakeResponse:
    def __init__(self, payload=None, *, status=200, text="", content=b"",
                 headers=None):
        self.status_code = status
        self._payload = payload
        self.text = text if text or payload is None else json.dumps(payload)
        self.content = content
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"{self.status_code}", request=httpx.Request("GET", "https://drive"),
                response=httpx.Response(self.status_code))


class FakeDriveClient:
    """A Drive with a folder tree in a dict. `tree` maps a folder id (or "" for
    the root listing) to the entries directly inside it."""

    def __init__(self, tree: dict, docs: dict | None = None, *,
                 token_lifetime: int = 3600):
        self.tree = tree
        self.docs = docs or {}
        self.token_lifetime = token_lifetime
        self.mints = 0
        self.list_calls: list[str] = []
        self.exports: list[str] = []
        self.responses: dict[str, list] = {}      # file_id -> queued responses

    def post(self, url, data=None, timeout=None, **kw):
        assert "oauth2" in url, url
        assert data["grant_type"] == "refresh_token"
        self.mints += 1
        return FakeResponse({"access_token": f"tok-{self.mints}",
                             "expires_in": self.token_lifetime})

    def get(self, url, headers=None, params=None, timeout=None, **kw):
        assert headers and headers["Authorization"].startswith("Bearer "), headers
        if url.endswith("/files"):
            return self._list(params or {})
        file_id = url.rsplit("/", 1)[-1].replace("?alt=media", "")
        if url.endswith("/export"):
            file_id = url.split("/files/")[1].split("/export")[0]
            self.exports.append(file_id)
            return FakeResponse(text=self.docs.get(file_id, ""))
        queued = self.responses.get(file_id)
        if queued:
            return queued.pop(0)
        return FakeResponse(content=self.docs.get(file_id, "").encode())

    def _list(self, params):
        query = params.get("q", "")
        folder_id = ""
        if "' in parents" in query:
            folder_id = query.split("'")[1]
        self.list_calls.append(folder_id)
        return FakeResponse({"files": list(self.tree.get(folder_id, []))})

    def close(self):
        pass


def entry(file_id, name, mime="text/markdown", **extra):
    return {"id": file_id, "name": name, "mimeType": mime,
            "webViewLink": f"https://drive.google.com/file/d/{file_id}",
            "modifiedTime": extra.pop("modified", "2026-08-01T10:00:00Z"), **extra}


def make_source(client, **kw):
    kw.setdefault("client_id", "cid")
    kw.setdefault("client_secret", "secret")
    kw.setdefault("refresh_token", "refresh")
    return GoogleDriveSource(client=client, **kw)


# ---------------------------------------------------------------------- auth

def test_missing_credentials_raise_rather_than_returning_an_empty_drive():
    """A silent empty result sends an operator to look at their sharing
    settings for a problem that is a missing token."""
    with pytest.raises(ValueError) as exc:
        GoogleDriveSource()
    message = str(exc.value).lower()
    assert "google_drive_refresh_token" in message
    assert "google_drive_client_id" in message


def test_gdrive_configured_accepts_either_auth_path():
    assert not gdrive_configured(Settings(_env_file=None))
    assert gdrive_configured(Settings(_env_file=None,
                                      google_drive_access_token="static"))
    assert gdrive_configured(Settings(
        _env_file=None, google_drive_client_id="c",
        google_drive_client_secret="s", google_drive_refresh_token="r"))
    # A partial trio is not configured — three fields, all required.
    assert not gdrive_configured(Settings(_env_file=None,
                                          google_drive_client_id="c",
                                          google_drive_client_secret="s"))


def test_a_refresh_token_mints_an_access_token_once_per_expiry_window():
    client = FakeDriveClient({"": [entry("f1", "a.md")]}, {"f1": "# A"})
    now = [1000.0]
    source = make_source(client, clock=lambda: now[0])

    list(source.enumerate())
    assert client.mints == 1

    # Still inside the window: no new mint.
    now[0] += 100
    list(source.enumerate())
    assert client.mints == 1


def test_the_token_is_re_minted_when_it_expires_mid_sync():
    """The entire reason this source exists rather than the static-token
    connector: a sync longer than an hour must not die at a 401."""
    client = FakeDriveClient({"": [entry("f1", "a.md"), entry("f2", "b.md")]},
                             {"f1": "# A", "f2": "# B"}, token_lifetime=3600)
    now = [1000.0]
    source = make_source(client, clock=lambda: now[0])

    items = list(source.enumerate())
    assert client.mints == 1

    now[0] += 3600          # the first token has expired
    source.read(items[0])
    assert client.mints == 2, "an expired token must be re-minted, not reused"


def test_a_401_is_retried_once_with_a_fresh_token():
    """An access token can expire between the pre-flight check and the request
    itself. That is a mint, not a failure."""
    client = FakeDriveClient({"": [entry("f1", "a.md")]}, {"f1": "# A"})
    calls = {"n": 0}
    original = client.get

    def flaky(url, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse(status=401)
        return original(url, **kw)

    client.get = flaky
    source = make_source(client)
    assert len(list(source.enumerate())) == 1
    assert client.mints == 2, "the 401 forces a re-mint"


def test_a_second_401_is_an_actionable_error():
    client = FakeDriveClient({})
    client.get = lambda url, **kw: FakeResponse(status=401)
    source = make_source(client)
    with pytest.raises(DriveAuthError) as exc:
        list(source.enumerate())
    assert "scope" in str(exc.value) or "revoked" in str(exc.value)


def test_a_static_token_still_works_and_never_mints():
    client = FakeDriveClient({"": [entry("f1", "a.md")]}, {"f1": "# A"})
    source = GoogleDriveSource(access_token="static-token", client=client)
    assert len(list(source.enumerate())) == 1
    assert client.mints == 0


# ---------------------------------------------------------------- the walk

def test_enumeration_recurses_into_subfolders():
    """The connector this replaces listed one folder's direct children, so a
    file three levels down was invisible unless you registered every folder."""
    client = FakeDriveClient({
        "": [entry("d1", "Handbook", FOLDER)],
        "d1": [entry("d2", "Onboarding", FOLDER), entry("f0", "index.md")],
        "d2": [entry("d3", "Week one", FOLDER)],
        "d3": [entry("f3", "day-one.md")],
    }, {"f0": "# Index", "f3": "# Day one"})
    items = {i.path: i for i in make_source(client).enumerate()}
    assert set(items) == {"Handbook/index.md",
                          "Handbook/Onboarding/Week one/day-one.md"}
    # The breadcrumb is the path, so a citation reads as a location rather than
    # a bare file name.
    assert items["Handbook/Onboarding/Week one/day-one.md"].title == "day-one.md"


def test_a_folder_cycle_terminates():
    """Drive is a graph. A folder reachable from its own descendant would loop
    forever without the visited set."""
    client = FakeDriveClient({
        "": [entry("d1", "A", FOLDER)],
        "d1": [entry("d2", "B", FOLDER), entry("f1", "a.md")],
        "d2": [entry("d1", "A", FOLDER), entry("f2", "b.md")],   # back-edge
    }, {"f1": "# A", "f2": "# B"})
    items = list(make_source(client).enumerate())
    assert {i.title for i in items} == {"a.md", "b.md"}
    assert client.list_calls.count("d1") == 1


def test_a_shortcut_to_a_folder_is_followed_once():
    client = FakeDriveClient({
        "": [entry("d1", "A", FOLDER),
             entry("s1", "link", SHORTCUT,
                   shortcutDetails={"targetId": "d1", "targetMimeType": FOLDER})],
        "d1": [entry("f1", "a.md")],
    }, {"f1": "# A"})
    items = list(make_source(client).enumerate())
    assert len(items) == 1
    assert client.list_calls.count("d1") == 1


def test_a_multi_parented_file_is_yielded_once():
    client = FakeDriveClient({
        "": [entry("d1", "A", FOLDER), entry("d2", "B", FOLDER)],
        "d1": [entry("f1", "shared.md")],
        "d2": [entry("f1", "shared.md")],
    }, {"f1": "# Shared"})
    items = list(make_source(client).enumerate())
    assert len(items) == 1


def test_max_depth_bounds_the_walk():
    client = FakeDriveClient({
        "": [entry("d1", "A", FOLDER)],
        "d1": [entry("d2", "B", FOLDER)],
        "d2": [entry("f1", "deep.md")],
    }, {"f1": "# Deep"})
    assert list(make_source(client, max_depth=1).enumerate()) == []
    assert len(list(make_source(client, max_depth=3).enumerate())) == 1


def test_native_sheets_and_unknown_formats_are_skipped_not_errored():
    """Flattening a spreadsheet into prose is a lossy, differently-scoped
    problem — but it must not fail the sync of the folder it sits in."""
    client = FakeDriveClient({"": [
        entry("s1", "Budget", SHEET),
        entry("i1", "logo.png", "image/png"),
        entry("g1", "Policy", GDOC),
    ]}, {"g1": "# Policy\n\nThe security policy."})
    items = list(make_source(client).enumerate())
    assert [i.title for i in items] == ["Policy"]


def test_a_native_file_is_judged_by_its_mime_not_its_name():
    """A workbook imported into Sheets can keep the name `Budget.xlsx` while
    being a native Sheet with no bytes of its own. Consulting the extension
    first routes it to the download path, where Drive answers 403 — a failed
    item where a clean skip belongs. Mime decides, before the name is read."""
    client = FakeDriveClient({"": [
        entry("s1", "Q3 Budget.xlsx", SHEET),
        entry("p1", "Deck.pptx", "application/vnd.google-apps.presentation"),
        entry("f1", "Survey.html", "application/vnd.google-apps.form"),
    ]})
    assert list(make_source(client).enumerate()) == []


def test_a_real_uploaded_spreadsheet_is_still_indexed():
    """The other half of the rule: an actual .xlsx *file* in Drive has bytes and
    an extractor, so tightening the native check must not have excluded it."""
    client = FakeDriveClient({"": [
        entry("x1", "Q3 Budget.xlsx", XLSX_MIME),
        entry("c1", "metrics.csv", "text/csv"),
    ]})
    assert {i.title for i in make_source(client).enumerate()} == {
        "Q3 Budget.xlsx", "metrics.csv"}


def test_a_google_doc_named_with_an_extension_still_exports():
    """The inverse of the case above — a native Doc called `Policy.docx` must
    take the export path, not the download path."""
    client = FakeDriveClient({"": [entry("g1", "Policy.docx", GDOC)]},
                             {"g1": "# Policy\n\nExported as markdown."})
    source = make_source(client)
    item = next(iter(source.enumerate()))
    assert source.read(item) == "# Policy\n\nExported as markdown."
    assert client.exports == ["g1"], "a native Doc is exported, never downloaded"


def test_pagination_follows_next_page_token():
    client = FakeDriveClient({})
    pages = [
        FakeResponse({"files": [entry("f1", "a.md")], "nextPageToken": "p2"}),
        FakeResponse({"files": [entry("f2", "b.md")]}),
    ]
    client.get = lambda url, **kw: pages.pop(0)
    assert len(list(make_source(client).enumerate())) == 2


def test_a_google_doc_is_exported_as_markdown():
    """Markdown, not plain text: it keeps the headings the chunker navigates by,
    which is what makes a long doc retrievable by section."""
    client = FakeDriveClient({"": [entry("g1", "Policy", GDOC)]},
                             {"g1": "# Policy\n\n## Access\n\nUse SSO."})
    source = make_source(client)
    item = next(iter(source.enumerate()))
    assert source.read(item) == "# Policy\n\n## Access\n\nUse SSO."
    assert client.exports == ["g1"]


def test_files_over_the_size_cap_are_skipped():
    client = FakeDriveClient({"": [entry("f1", "huge.md", size=str(80 * 1024 * 1024))]})
    assert list(make_source(client, max_file_mb=50).enumerate()) == []


# -------------------------------------------------------------------- retry

def test_a_429_is_retried_honouring_retry_after():
    slept: list[float] = []
    client = FakeDriveClient({"": [entry("f1", "a.md")]}, {"f1": "# A"})
    original = client.get
    calls = {"n": 0}

    def rate_limited(url, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse(status=429, headers={"retry-after": "7"})
        return original(url, **kw)

    client.get = rate_limited
    source = make_source(client, sleep=slept.append)
    assert len(list(source.enumerate())) == 1
    assert slept == [7.0], "Drive knows its own quota window better than a guess"


def test_exhausting_the_retry_budget_raises():
    client = FakeDriveClient({})
    client.get = lambda url, **kw: FakeResponse(status=503)
    source = make_source(client, sleep=lambda _s: None)
    with pytest.raises(httpx.HTTPStatusError):
        list(source.enumerate())


# ------------------------------------------------------------- through a sync

@pytest.fixture
def container(tmp_path: Path) -> Container:
    return Container(Settings(
        _env_file=None, data_dir=tmp_path / "data", graph_backend="sqlite",
        vector_backend="sqlite-hybrid", embedding_provider="local",
        llm_provider="mock", sync_interval_minutes=0,
        google_drive_client_id="cid", google_drive_client_secret="secret",
        google_drive_refresh_token="refresh"))


def drive_source(container, client, **config):
    """Register a Drive source whose `ItemSource` is our fake."""
    source = container.syncs.create_source("Company Drive", kind="google_drive",
                                           kb_scope="org", config=config)
    built = GoogleDriveSource.from_source(
        container.crawls.sources.get(source.id), container.settings)
    built._client = client
    built._owns_client = False
    container.syncs._build_item_source = lambda _s: built
    return source


def test_a_drive_sync_indexes_and_is_retrievable(container):
    client = FakeDriveClient({
        "": [entry("d1", "Handbook", FOLDER)],
        "d1": [entry("g1", "Security Policy", GDOC)],
    }, {"g1": "# Security Policy\n\nRotate credentials every ninety days."})
    source = drive_source(container, client)

    result = container.syncs.start(source.id, background=False)
    assert result["job"]["state"] == "completed"

    hits = container.knowledge.search_chunks("rotate credentials ninety days",
                                             scopes=["org"], k=3)
    assert hits
    citations: list[dict] = []
    container.knowledge.as_context("rotate credentials", k=3, scopes=["org"],
                                   citations=citations)
    assert any(c["url"].startswith("https://drive.google.com/") for c in citations)


def test_an_unchanged_drive_downloads_nothing_on_resync(container):
    """`modifiedTime` gates the *download*, which is what makes a weekly sync of
    a 5,000-file Drive cost almost nothing."""
    client = FakeDriveClient({"": [entry("g1", "Policy", GDOC)]},
                             {"g1": "# Policy\n\nContent."})
    source = drive_source(container, client)
    container.syncs.start(source.id, background=False)
    assert client.exports == ["g1"]

    client.exports.clear()
    container.syncs.start(source.id, background=False)
    assert client.exports == [], "an unchanged file must not be downloaded again"


def test_a_file_deleted_from_drive_is_pruned(container):
    client = FakeDriveClient({"": [entry("g1", "Policy", GDOC),
                                   entry("g2", "Handbook", GDOC)]},
                             {"g1": "# Policy\n\nRotate credentials.",
                              "g2": "# Handbook\n\nOffice hours are nine to five."})
    source = drive_source(container, client)
    container.syncs.start(source.id, background=False)
    assert container.syncs.counts(source.id)["items"] == 2

    client.tree[""] = [entry("g1", "Policy", GDOC)]
    container.syncs.start(source.id, background=False)

    assert container.syncs.counts(source.id)["items"] == 1
    hits = container.knowledge.search_chunks("office hours nine to five",
                                             scopes=["org"], k=10)
    assert not any("Handbook" in h["title"] for h in hits)


def test_a_wholly_unreachable_drive_fails_the_job_and_prunes_nothing(container):
    """Every item failing is a broken source, not a successful sync of nothing —
    and treating it as success would let pruning wipe the index."""
    client = FakeDriveClient({"": [entry("g1", "Policy", GDOC)]},
                             {"g1": "# Policy\n\nContent."})
    source = drive_source(container, client)
    container.syncs.start(source.id, background=False)
    assert container.syncs.counts(source.id)["items"] == 1

    # The file must have *changed*, or gate 1 would correctly skip the read and
    # the pass would succeed without ever touching the broken endpoint — which
    # is the right behaviour, and not what this test is about.
    def explode(url, **kw):
        if url.endswith("/files"):
            return FakeResponse({"files": [
                entry("g1", "Policy", GDOC, modified="2026-09-01T10:00:00Z")]})
        raise httpx.ConnectError("drive is down", request=httpx.Request("GET", url))

    client.get = explode
    result = container.syncs.start(source.id, background=False)
    assert result["job"]["state"] == "failed"
    assert container.syncs.counts(source.id)["items"] == 1
