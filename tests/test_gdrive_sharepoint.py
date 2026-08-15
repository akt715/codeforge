"""Google Drive and SharePoint document connectors: listing, native-Docs
markdown export, binary (PDF/Office) download + extraction, pagination,
manifest/catalog wiring, and the honest-degradation contract — a missing
credential or a permission error must raise, never come back as an empty
list that reads like an empty folder. Offline — httpx is monkeypatched,
mirroring tests/test_gitlab.py's fake-response pattern.
"""

from __future__ import annotations

import time

import httpx
import pytest

from codeforge.config import EDITABLE_CONNECTOR_FIELDS, SECRET_FIELDS, Settings
from codeforge.integrations.base import create_doc_connectors
from codeforge.integrations.doc_connectors import (
    GoogleDriveConnector,
    SharePointConnector,
    sharepoint_configured,
)
from codeforge.integrations.manifest import describe_connectors
from codeforge.knowledge import DOC_EXTRACTORS, MissingExtractor


def _settings(tmp_path, **kw) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", **kw)


class _FakeResponse:
    def __init__(self, payload=None, status_code=200, text="", content=b""):
        self.payload = payload
        self.status_code = status_code
        self.text = text
        self.content = content

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=self)


# =============================================================================
# GoogleDriveConnector
# =============================================================================

def test_gdrive_missing_token_raises_actionable_error(tmp_path):
    """No token configured must fail loudly, not return []," which would be
    indistinguishable from "folder is genuinely empty"."""
    conn = GoogleDriveConnector(settings=_settings(tmp_path))
    with pytest.raises(RuntimeError, match="google_drive_access_token"):
        conn.fetch()


def test_gdrive_lists_and_exports_google_doc_as_markdown(tmp_path, monkeypatch):
    seen = []

    def fake_get(url, headers=None, params=None, timeout=None):
        seen.append((url, params, headers))
        if url.endswith("/files"):
            return _FakeResponse({"files": [
                {"id": "doc1", "name": "Runbook",
                 "mimeType": "application/vnd.google-apps.document",
                 "webViewLink": "https://drive.google.com/doc1"}]})
        assert url.endswith("/files/doc1/export")
        assert params == {"mimeType": "text/markdown"}
        return _FakeResponse(text="# Runbook\n\nRestart with run.sh.")

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = GoogleDriveConnector(settings=_settings(
        tmp_path, google_drive_access_token="tok", google_drive_folder_id="folder1"))
    pages = conn.fetch()

    assert pages == [{"external_id": "google_drive:doc1", "title": "Runbook",
                      "content": "# Runbook\n\nRestart with run.sh.",
                      "url": "https://drive.google.com/doc1"}]
    list_call = seen[0]
    assert "'folder1' in parents" in list_call[1]["q"]
    assert list_call[2] == {"Authorization": "Bearer tok"}


def test_gdrive_downloads_and_extracts_binary_file(tmp_path, monkeypatch):
    """PDFs/.docx/.xlsx/.pptx are downloaded via alt=media and handed to
    knowledge.py's own extractors — verify the connector round-trips the raw
    bytes to the extractor via a real temp file (not that pypdf itself
    works, which test_document_formats.py already covers)."""
    captured_paths = []

    def fake_extractor(path):
        captured_paths.append(path)
        return path.read_bytes().decode()

    monkeypatch.setitem(DOC_EXTRACTORS, ".pdf", fake_extractor)

    def fake_get(url, headers=None, params=None, timeout=None):
        if url.endswith("/files"):
            return _FakeResponse({"files": [
                {"id": "file1", "name": "handbook.pdf", "mimeType": "application/pdf",
                 "webViewLink": "https://drive.google.com/file1"}]})
        assert url.endswith("/files/file1") and params == {"alt": "media"}
        return _FakeResponse(content=b"employees get unlimited PTO")

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = GoogleDriveConnector(settings=_settings(
        tmp_path, google_drive_access_token="tok"))
    pages = conn.fetch()

    assert pages == [{"external_id": "google_drive:file1", "title": "handbook.pdf",
                      "content": "employees get unlimited PTO",
                      "url": "https://drive.google.com/file1"}]
    # the temp file used for extraction must not survive the call
    assert not captured_paths[0].exists()


def test_gdrive_missing_parser_propagates_not_swallowed(tmp_path, monkeypatch):
    """A supported-but-uninstalled format (e.g. no python-pptx) must abort
    the sync with a named dependency, never silently drop the file."""
    monkeypatch.setitem(DOC_EXTRACTORS, ".pptx",
                        lambda p: (_ for _ in ()).throw(MissingExtractor("python-pptx")))

    def fake_get(url, headers=None, params=None, timeout=None):
        if url.endswith("/files"):
            return _FakeResponse({"files": [
                {"id": "d1", "name": "deck.pptx", "mimeType": "application/vnd.ms-powerpoint",
                 "webViewLink": "https://drive.google.com/d1"}]})
        return _FakeResponse(content=b"\x00\x01")

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = GoogleDriveConnector(settings=_settings(
        tmp_path, google_drive_access_token="tok"))
    with pytest.raises(MissingExtractor) as caught:
        conn.fetch()
    assert caught.value.package == "python-pptx"


def test_gdrive_permission_error_propagates(tmp_path, monkeypatch):
    """A 403 from Drive must surface as a real error, not an empty list that
    looks like an empty/accessible-but-unshared folder."""
    def fake_get(url, headers=None, params=None, timeout=None):
        return _FakeResponse(status_code=403)

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = GoogleDriveConnector(settings=_settings(
        tmp_path, google_drive_access_token="tok"))
    with pytest.raises(httpx.HTTPStatusError):
        conn.fetch()


def test_gdrive_unsupported_native_type_is_skipped_not_erred(tmp_path, monkeypatch):
    """Native Sheets/Slides/etc. are out of scope by design, not a bug."""
    def fake_get(url, headers=None, params=None, timeout=None):
        return _FakeResponse({"files": [
            {"id": "s1", "name": "Budget",
             "mimeType": "application/vnd.google-apps.spreadsheet",
             "webViewLink": "https://drive.google.com/s1"}]})

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = GoogleDriveConnector(settings=_settings(
        tmp_path, google_drive_access_token="tok"))
    assert conn.fetch() == []


def test_gdrive_shared_drive_scopes_the_query(tmp_path, monkeypatch):
    seen = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        seen["params"] = params
        return _FakeResponse({"files": []})

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = GoogleDriveConnector(settings=_settings(
        tmp_path, google_drive_access_token="tok"))
    conn.fetch(shared_drive_id="drive9")

    assert seen["params"]["driveId"] == "drive9"
    assert seen["params"]["corpora"] == "drive"


def test_gdrive_paginates_until_no_next_page_token(tmp_path, monkeypatch):
    list_calls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        if not url.endswith("/files"):
            return _FakeResponse(content=b"binary")  # per-file alt=media download
        list_calls.append(params.get("pageToken"))
        if params.get("pageToken") is None:
            return _FakeResponse({"files": [
                {"id": "a", "name": "a.pdf", "mimeType": "application/pdf",
                 "webViewLink": "u/a"}], "nextPageToken": "p2"})
        return _FakeResponse({"files": [
            {"id": "b", "name": "b.pdf", "mimeType": "application/pdf",
             "webViewLink": "u/b"}]})

    def fake_extractor(path):
        return "text"

    monkeypatch.setitem(DOC_EXTRACTORS, ".pdf", fake_extractor)
    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = GoogleDriveConnector(settings=_settings(
        tmp_path, google_drive_access_token="tok"))
    pages = conn.fetch(limit=10)

    ids = [p["external_id"] for p in pages]
    assert ids == ["google_drive:a", "google_drive:b"]
    assert list_calls == [None, "p2"]


# =============================================================================
# SharePointConnector
# =============================================================================

def test_sharepoint_missing_credentials_raises_actionable_error(tmp_path):
    conn = SharePointConnector(settings=_settings(tmp_path, sharepoint_site_id="s1"))
    with pytest.raises(RuntimeError, match="sharepoint_access_token|sharepoint_tenant_id"):
        conn.fetch()


def test_sharepoint_missing_site_raises_value_error(tmp_path):
    conn = SharePointConnector(settings=_settings(
        tmp_path, sharepoint_access_token="tok"))
    with pytest.raises(ValueError, match="site id|hostname"):
        conn.fetch()


def test_sharepoint_static_token_used_without_minting(tmp_path, monkeypatch):
    posts = []
    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.post",
                        lambda *a, **kw: posts.append((a, kw)))

    def fake_get(url, headers=None, params=None, timeout=None):
        assert headers == {"Authorization": "Bearer static-tok"}
        return _FakeResponse({"value": []})

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = SharePointConnector(settings=_settings(
        tmp_path, sharepoint_access_token="static-tok", sharepoint_site_id="site1"))
    assert conn.fetch() == []
    assert posts == []


def test_sharepoint_client_credentials_are_minted_and_cached(tmp_path, monkeypatch):
    posts = []

    def fake_post(url, data=None, timeout=None):
        posts.append((url, data))
        return _FakeResponse({"access_token": "minted-tok", "expires_in": 3600})

    def fake_get(url, headers=None, params=None, timeout=None):
        assert headers == {"Authorization": "Bearer minted-tok"}
        return _FakeResponse({"value": []})

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.post", fake_post)
    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = SharePointConnector(settings=_settings(
        tmp_path, sharepoint_tenant_id="ten1", sharepoint_client_id="cid",
        sharepoint_client_secret="csecret", sharepoint_site_id="site1"))

    conn.fetch()
    conn.fetch()  # second call must reuse the cached token, not re-mint

    assert len(posts) == 1
    assert posts[0][0] == ("https://login.microsoftonline.com/ten1"
                           "/oauth2/v2.0/token")
    assert posts[0][1]["client_id"] == "cid"
    assert posts[0][1]["client_secret"] == "csecret"
    assert posts[0][1]["scope"] == "https://graph.microsoft.com/.default"


def test_sharepoint_remints_after_expiry(tmp_path, monkeypatch):
    posts = []

    def fake_post(url, data=None, timeout=None):
        posts.append(url)
        return _FakeResponse({"access_token": f"tok{len(posts)}", "expires_in": 3600})

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.post", fake_post)
    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get",
                        lambda *a, **kw: _FakeResponse({"value": []}))
    conn = SharePointConnector(settings=_settings(
        tmp_path, sharepoint_tenant_id="ten1", sharepoint_client_id="cid",
        sharepoint_client_secret="csecret", sharepoint_site_id="site1"))
    conn.fetch()
    conn._token_exp = time.time() - 1  # force expiry
    conn.fetch()

    assert len(posts) == 2


def test_sharepoint_lists_children_downloads_content_and_skips_folders(tmp_path, monkeypatch):
    seen_urls = []

    def fake_extractor(path):
        return path.read_bytes().decode()

    monkeypatch.setitem(DOC_EXTRACTORS, ".docx", fake_extractor)

    def fake_get(url, headers=None, params=None, timeout=None):
        seen_urls.append(url)
        if url.endswith("/children"):
            return _FakeResponse({"value": [
                {"id": "folder1", "name": "Old", "folder": {"childCount": 2}},
                {"id": "item1", "name": "handbook.docx",
                 "webUrl": "https://contoso.sharepoint.com/handbook.docx"}]})
        assert url.endswith("/items/item1/content")
        return _FakeResponse(content=b"benefits summary")

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = SharePointConnector(settings=_settings(
        tmp_path, sharepoint_access_token="tok", sharepoint_site_id="site1"))
    pages = conn.fetch()

    assert pages == [{"external_id": "sharepoint:item1", "title": "handbook.docx",
                      "content": "benefits summary",
                      "url": "https://contoso.sharepoint.com/handbook.docx"}]
    assert any(u.endswith("/sites/site1/drive/root/children") for u in seen_urls)


def test_sharepoint_hostname_and_path_build_the_shorthand_site_id(tmp_path, monkeypatch):
    seen_urls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        seen_urls.append(url)
        return _FakeResponse({"value": []})

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = SharePointConnector(settings=_settings(tmp_path, sharepoint_access_token="tok"))
    conn.fetch(hostname="contoso.sharepoint.com", site_path="/sites/Engineering")

    assert any("contoso.sharepoint.com:/sites/Engineering" in u for u in seen_urls)


def test_sharepoint_named_drive_resolution_and_missing_drive_error(tmp_path, monkeypatch):
    def fake_get_ok(url, headers=None, params=None, timeout=None):
        if url.endswith("/drives"):
            return _FakeResponse({"value": [{"id": "drv1", "name": "Policies"}]})
        if url.endswith("/root/children"):
            return _FakeResponse({"value": []})
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get_ok)
    conn = SharePointConnector(settings=_settings(
        tmp_path, sharepoint_access_token="tok", sharepoint_site_id="site1"))
    assert conn.fetch(drive_name="Policies") == []

    def fake_get_missing(url, headers=None, params=None, timeout=None):
        return _FakeResponse({"value": [{"id": "drv1", "name": "Other"}]})

    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get_missing)
    with pytest.raises(RuntimeError, match="Policies"):
        conn.fetch(drive_name="Policies")


def test_sharepoint_permission_error_propagates(tmp_path, monkeypatch):
    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get",
                        lambda *a, **kw: _FakeResponse(status_code=403))
    conn = SharePointConnector(settings=_settings(
        tmp_path, sharepoint_access_token="tok", sharepoint_site_id="site1"))
    with pytest.raises(httpx.HTTPStatusError):
        conn.fetch()


def test_sharepoint_paginates_via_odata_next_link(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        calls.append(url)
        if len(calls) == 1:
            return _FakeResponse({"value": [
                {"id": "i1", "name": "a.pdf", "webUrl": "u/a"}],
                "@odata.nextLink": "https://graph.microsoft.com/v1.0/next-page"})
        return _FakeResponse({"value": [
            {"id": "i2", "name": "b.pdf", "webUrl": "u/b"}]})

    monkeypatch.setitem(DOC_EXTRACTORS, ".pdf", lambda p: "text")
    monkeypatch.setattr("codeforge.integrations.doc_connectors.httpx.get", fake_get)
    conn = SharePointConnector(settings=_settings(
        tmp_path, sharepoint_access_token="tok", sharepoint_site_id="site1"))
    pages = conn.fetch(limit=10)

    ids = [p["external_id"] for p in pages]
    assert ids == ["sharepoint:i1", "sharepoint:i2"]
    # first two /content GETs plus two /children GETs = 4 total; the second
    # /children call must hit the literal nextLink url, not a re-derived one
    assert "next-page" in calls[2] or "next-page" in calls[1]


def test_sharepoint_configured_detects_either_auth_path(tmp_path):
    assert sharepoint_configured(_settings(tmp_path)) is False
    assert sharepoint_configured(
        _settings(tmp_path, sharepoint_access_token="tok")) is True
    assert sharepoint_configured(
        _settings(tmp_path, sharepoint_tenant_id="t")) is False  # partial trio
    assert sharepoint_configured(_settings(
        tmp_path, sharepoint_tenant_id="t", sharepoint_client_id="c",
        sharepoint_client_secret="s")) is True


# =============================================================================
# manifest / catalog / factory wiring
# =============================================================================

def test_gdrive_and_sharepoint_appear_in_connector_catalog(tmp_path):
    cons = {c["id"]: c for c in describe_connectors(_settings(tmp_path))}

    gdrive = cons["google_drive"]
    assert gdrive["kind"] == "docs" and gdrive["configured"] is False
    token_field = next(f for f in gdrive["config"]
                       if f["setting"] == "google_drive_access_token")
    assert token_field["secret"] is True

    sp = cons["sharepoint"]
    assert sp["kind"] == "docs" and sp["configured"] is False
    secret_fields = {f["setting"] for f in sp["config"] if f["secret"]}
    assert secret_fields == {"sharepoint_access_token", "sharepoint_client_secret"}


def test_gdrive_and_sharepoint_catalog_reflects_configuration(tmp_path):
    cons = {c["id"]: c for c in describe_connectors(_settings(
        tmp_path, google_drive_access_token="tok",
        sharepoint_tenant_id="t", sharepoint_client_id="c",
        sharepoint_client_secret="s"))}
    assert cons["google_drive"]["configured"] is True
    assert cons["sharepoint"]["configured"] is True


def test_create_doc_connectors_gates_gdrive_and_sharepoint_on_settings(tmp_path):
    assert create_doc_connectors(_settings(tmp_path)) == []

    only_gdrive = create_doc_connectors(_settings(
        tmp_path, google_drive_access_token="tok"))
    assert [c.name for c in only_gdrive] == ["google_drive"]

    only_sharepoint = create_doc_connectors(_settings(
        tmp_path, sharepoint_access_token="tok"))
    assert [c.name for c in only_sharepoint] == ["sharepoint"]

    both = create_doc_connectors(_settings(
        tmp_path, google_drive_access_token="g-tok",
        sharepoint_access_token="sp-tok"))
    assert {c.name for c in both} == {"google_drive", "sharepoint"}


def test_config_keeps_new_connector_fields_in_sync():
    """The explicit setting-name lists near the top of config.py must stay in
    sync with the Settings dataclass — this is exactly the kind of thing that
    silently breaks the runtime-settings API if only one side is updated."""
    new_fields = {"google_drive_access_token", "google_drive_folder_id",
                 "google_drive_shared_drive_id", "sharepoint_access_token",
                 "sharepoint_tenant_id", "sharepoint_client_id",
                 "sharepoint_client_secret", "sharepoint_site_id"}
    assert new_fields <= EDITABLE_CONNECTOR_FIELDS
    assert {"google_drive_access_token", "sharepoint_access_token",
           "sharepoint_client_secret"} <= SECRET_FIELDS
    # tenant/client id and site id are not secrets, and must stay that way so
    # the connectors UI can display them back (unlike tokens, which never echo)
    assert "sharepoint_tenant_id" not in SECRET_FIELDS
    assert "sharepoint_client_id" not in SECRET_FIELDS
    assert "sharepoint_site_id" not in SECRET_FIELDS
    assert "google_drive_folder_id" not in SECRET_FIELDS
    # every field actually exists on Settings (typos here would pass the set
    # checks above but blow up the first time someone loads settings)
    s = Settings(_env_file=None)
    for field in new_fields:
        assert hasattr(s, field)


# ---------------------------------------------------------------- credentials

def test_gdrive_is_configured_by_either_credential_shape(tmp_path):
    """Regression: the connector gated on `google_drive_access_token` alone, so
    a Drive configured with the refresh-token trio — the shape the docs
    recommend, and the only one that survives a sync longer than an hour —
    produced no connector at all and a Settings card reading *not configured*,
    with nothing anywhere saying why."""
    from codeforge.integrations.base import create_doc_connectors
    from codeforge.integrations.doc_connectors import gdrive_configured
    from codeforge.integrations.manifest import describe_connectors

    def drive_card(settings):
        return next(m for m in describe_connectors(settings)
                    if m["id"] == "google_drive")

    trio = _settings(tmp_path, google_drive_client_id="cid",
                     google_drive_client_secret="secret",
                     google_drive_refresh_token="refresh")
    assert gdrive_configured(trio)
    assert "google_drive" in [c.name for c in create_doc_connectors(trio)]
    assert drive_card(trio)["configured"] is True

    static = _settings(tmp_path, google_drive_access_token="tok")
    assert gdrive_configured(static)
    assert "google_drive" in [c.name for c in create_doc_connectors(static)]
    assert drive_card(static)["configured"] is True

    # A partial trio is not configured — all three fields or none.
    partial = _settings(tmp_path, google_drive_client_id="cid",
                        google_drive_client_secret="secret")
    assert not gdrive_configured(partial)
    assert create_doc_connectors(partial) == []
    assert drive_card(partial)["configured"] is False


def test_gdrive_connector_mints_a_token_from_a_refresh_token(tmp_path, monkeypatch):
    """The connector must actually *work* with the trio, not merely be listed:
    being visible in the catalog while failing every fetch would be a worse bug
    than being absent."""
    minted = []

    def fake_post(url, data=None, timeout=None):
        minted.append(data)
        return _FakeResponse({"access_token": "fresh-token", "expires_in": 3600})

    def fake_get(url, headers=None, params=None, timeout=None):
        assert headers == {"Authorization": "Bearer fresh-token"}
        if url.endswith("/files"):
            return _FakeResponse({"files": [
                {"id": "doc1", "name": "Runbook", "webViewLink": "https://drive/doc1",
                 "mimeType": "application/vnd.google-apps.document"}]})
        return _FakeResponse(text="# Runbook\n\nRestart with run.sh.")

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", fake_get)

    conn = GoogleDriveConnector(settings=_settings(
        tmp_path, google_drive_client_id="cid", google_drive_client_secret="secret",
        google_drive_refresh_token="refresh"))
    pages = conn.fetch()

    assert minted and minted[0]["grant_type"] == "refresh_token"
    assert [p["title"] for p in pages] == ["Runbook"]
