"""Document connectors: pull wiki/notes content into the knowledge stores.

Confluence and Notion fetch pages as normalized {external_id, title, content,
url} dicts; KnowledgeService.sync_documents upserts them by external_id so a
re-sync updates changed pages instead of duplicating them. Local Markdown/PDF
folders are ingested directly by KnowledgeService.ingest_folder — the
'local_docs' manifest below just makes that capability discoverable in the
connector catalog.
"""

from __future__ import annotations

import html as html_lib
import os
import re
import tempfile
import time
from pathlib import Path

import httpx

from codeforge.integrations.base import DocConnector, register_doc_connector
from codeforge.integrations.manifest import (ConfigField, ConnectorManifest,
                                             connector, register_manifest)
from codeforge.knowledge import (DOC_EXTRACTORS, MissingExtractor,
                                 html_to_markdown_text)


def html_to_text(markup: str, base_url: str = "") -> str:
    """Confluence 'storage format' is XHTML; flatten it to readable plain text.

    Delegates to `html_to_markdown_text`, which is the single HTML-to-text
    implementation in the product. This was previously a second, regex-based
    stripper, and the two drifted: only one of them dropped page furniture and
    kept link targets, so what a page became depended on whether it arrived as
    a Confluence sync or as an uploaded file. `base_url` is the page's own
    address, used to make its relative links absolute.
    """
    return html_to_markdown_text(markup, base_url=base_url)


@register_doc_connector("confluence")
@connector(ConnectorManifest(
    id="confluence", kind="docs", title="Confluence",
    capabilities=("fetch_pages", "sync_to_knowledge", "publish_page"),
    config=(ConfigField("confluence_base_url"), ConfigField("confluence_email"),
            ConfigField("confluence_api_token", secret=True),
            ConfigField("confluence_space_key", required=False))))
class ConfluenceConnector(DocConnector):
    name = "confluence"

    def __init__(self, settings=None):
        self.base = settings.confluence_base_url.rstrip("/")
        self.auth = (settings.confluence_email, settings.confluence_api_token)
        self.default_space = settings.confluence_space_key

    def fetch(self, space: str = "", limit: int = 200, **_) -> list[dict]:
        space = space or self.default_space
        pages, start = [], 0
        while len(pages) < limit:
            params = {"type": "page", "expand": "body.storage,version",
                      "limit": min(50, limit - len(pages)), "start": start}
            if space:
                params["spaceKey"] = space
            resp = httpx.get(f"{self.base}/rest/api/content", params=params,
                             auth=self.auth, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            for page in data.get("results", []):
                body = ((page.get("body") or {}).get("storage") or {}).get("value", "")
                # The page's own address doubles as the base for its relative
                # links — Confluence bodies are full of them, and a bare
                # /wiki/spaces/... is unusable once it is sitting in a chunk.
                url = self.base + ((page.get("_links") or {}).get("webui") or "")
                pages.append({
                    "external_id": f"confluence:{page['id']}",
                    "title": page.get("title", f"page {page['id']}"),
                    "content": html_to_text(body, base_url=url or self.base),
                    "url": url,
                })
            if start + data.get("size", 0) >= data.get("totalSize", 0) or not data.get("results"):
                break
            start += data.get("size", 0)
        return pages

    def _text_to_storage(self, body: str) -> str:
        """Plain text -> minimal Confluence storage-format XHTML (one <p> per
        paragraph). Callers writing from chat pass plain text, not markup."""
        paras = [html_lib.escape(p).replace("\n", "<br/>")
                 for p in body.split("\n\n") if p.strip()]
        return "".join(f"<p>{p}</p>" for p in paras) or "<p></p>"

    def publish_page(self, title: str, body: str, space: str = "",
                     page_id: str = "") -> dict:
        storage = {"value": self._text_to_storage(body), "representation": "storage"}
        if page_id:
            current = httpx.get(f"{self.base}/rest/api/content/{page_id}",
                                params={"expand": "version"}, auth=self.auth, timeout=30)
            current.raise_for_status()
            next_version = (current.json().get("version") or {}).get("number", 1) + 1
            resp = httpx.put(f"{self.base}/rest/api/content/{page_id}", auth=self.auth,
                             json={"type": "page", "title": title,
                                   "version": {"number": next_version},
                                   "body": {"storage": storage}}, timeout=30)
        else:
            space = space or self.default_space
            if not space:
                raise ValueError("confluence publish requires a space (no page_id given)")
            resp = httpx.post(f"{self.base}/rest/api/content", auth=self.auth,
                              json={"type": "page", "title": title,
                                    "space": {"key": space},
                                    "body": {"storage": storage}}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"id": data.get("id", page_id), "title": data.get("title", title),
                "url": self.base + ((data.get("_links") or {}).get("webui") or "")}


NOTION_VERSION = "2022-06-28"
_NOTION_TEXT_BLOCKS = ("paragraph", "heading_1", "heading_2", "heading_3",
                       "bulleted_list_item", "numbered_list_item", "quote",
                       "to_do", "callout", "code", "toggle")


@register_doc_connector("notion")
@connector(ConnectorManifest(
    id="notion", kind="docs", title="Notion",
    capabilities=("fetch_pages", "sync_to_knowledge"),
    config=(ConfigField("notion_api_key", secret=True),)))
class NotionConnector(DocConnector):
    name = "notion"

    def __init__(self, settings=None):
        self.headers = {"Authorization": f"Bearer {settings.notion_api_key}",
                        "Notion-Version": NOTION_VERSION}

    def fetch(self, query: str = "", limit: int = 100, **_) -> list[dict]:
        pages, cursor = [], None
        while len(pages) < limit:
            body: dict = {"filter": {"property": "object", "value": "page"},
                          "page_size": min(50, limit - len(pages))}
            if query:
                body["query"] = query
            if cursor:
                body["start_cursor"] = cursor
            resp = httpx.post("https://api.notion.com/v1/search",
                              headers=self.headers, json=body, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            for page in data.get("results", []):
                pages.append({
                    "external_id": f"notion:{page['id']}",
                    "title": self._page_title(page),
                    "content": self._page_text(page["id"]),
                    "url": page.get("url", ""),
                })
            cursor = data.get("next_cursor")
            if not data.get("has_more") or not cursor:
                break
        return pages

    @staticmethod
    def _page_title(page: dict) -> str:
        for prop in (page.get("properties") or {}).values():
            if prop.get("type") == "title":
                return "".join(t.get("plain_text", "") for t in prop.get("title", [])) \
                    or "untitled"
        return "untitled"

    def _page_text(self, page_id: str) -> str:
        lines, cursor = [], None
        while True:
            params = {"page_size": 100, **({"start_cursor": cursor} if cursor else {})}
            resp = httpx.get(f"https://api.notion.com/v1/blocks/{page_id}/children",
                             headers=self.headers, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            for block in data.get("results", []):
                kind = block.get("type", "")
                if kind not in _NOTION_TEXT_BLOCKS:
                    continue
                rich = (block.get(kind) or {}).get("rich_text", [])
                text = "".join(t.get("plain_text", "") for t in rich)
                if text.strip():
                    lines.append(text)
            cursor = data.get("next_cursor")
            if not data.get("has_more") or not cursor:
                return "\n\n".join(lines)


def _extract_via_temp_file(data: bytes, ext: str) -> str | None:
    """Downloaded binary bytes (a Drive/SharePoint file body) -> extracted
    text, by handing off to KnowledgeService's own PDF/Office extractors
    instead of re-implementing them here.

    Why a temp file and not a BytesIO straight into the parser: this module
    intentionally has zero opinions about pypdf/python-docx/openpyxl/
    python-pptx — it borrows `codeforge.knowledge.DOC_EXTRACTORS`, which is
    typed `Callable[[Path], str]` because `_read_document`'s callers always
    had a file on disk (a repo checkout, an uploaded file already saved to a
    temp dir). Reusing that dict verbatim keeps Drive/SharePoint binaries on
    the exact same parsing code path as a local folder ingest — same
    behaviour, same optional dependency, and no second copy to drift out of
    sync — at the cost of one extra disk round-trip per file, which is noise
    next to the network fetch that produced `data`.

    Returns None when there is no extractor for `ext` (the caller treats that
    as "not a format this connector indexes", not an error) or when the file
    turns out to be corrupt (`KnowledgeService._read_document`'s "malformed
    documents are data, not bugs" rule — one bad file must not abort a whole
    folder sync). Raises `MissingExtractor`, uncaught, when the format IS
    supported but the parser package is not installed: that is the one
    failure this function refuses to swallow, because it is exactly the kind
    of "0 results" that looks identical to an empty/inaccessible folder
    unless something says so out loud.
    """
    extractor = DOC_EXTRACTORS.get(ext)
    if extractor is None:
        return None
    fd, tmp_name = tempfile.mkstemp(suffix=ext)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return extractor(tmp_path)
    except MissingExtractor:
        raise
    except Exception:  # noqa: BLE001 — malformed documents are data, not bugs
        return None
    finally:
        tmp_path.unlink(missing_ok=True)


@register_doc_connector("google_drive")
@connector(ConnectorManifest(
    id="google_drive", kind="docs", title="Google Drive",
    capabilities=("fetch_pages", "sync_to_knowledge"),
    config=(ConfigField("google_drive_access_token", secret=True),
            ConfigField("google_drive_folder_id", required=False),
            ConfigField("google_drive_shared_drive_id", required=False))))
class GoogleDriveConnector(DocConnector):
    """Lists a Google Drive folder (or, with a token scoped to see it, an
    entire shared drive) and pulls each file's text into the knowledge base.

    Auth: a caller-supplied bearer token (`google_drive_access_token`) —
    either an OAuth2 access token minted for a user with the
    `drive.readonly` scope, or the access token of a service account that
    has been given access to the target folder/drive. This module never
    mints or refreshes that token itself and does not depend on
    google-api-python-client; whatever process obtains the token (an OAuth
    consent flow, `gcloud auth`, a service-account JWT exchange) is the
    caller's concern. A token that expires mid-sync surfaces as a 401 from
    Drive, which `raise_for_status()` turns into an `httpx.HTTPStatusError`
    — the caller sees "the token is bad", never a folder that quietly
    reads as empty.

    Content extraction, by Drive's own type system:
      - Native Google Docs (`application/vnd.google-apps.document`) have no
        bytes of their own — they are exported through Drive's
        `files/{id}/export` endpoint as `text/markdown`, which preserves
        headings/lists/links far better than the flattened plain text
        Confluence pages get. (Google rolled out Markdown export for Docs
        API-wide; if a given Workspace domain has not received it yet, the
        export call fails loudly with an HTTPStatusError rather than
        silently degrading to a worse format — swap the mimeType below to
        `text/plain` if that turns out to be needed.)
      - Everything else Drive can hand back as raw bytes (PDF, .docx, .xlsx,
        .pptx — matched by file name extension, same as a local folder
        ingest) is downloaded via `files/{id}?alt=media` and run through
        `codeforge.knowledge`'s existing extractors.
      - Native Sheets, Slides, Forms, shortcuts, and anything else Drive
        knows about are skipped, not erred on — exporting spreadsheets/decks
        to prose is a lossy, differently-scoped problem this connector does
        not attempt. Folders (`application/vnd.google-apps.folder`) are
        excluded from the listing query outright: this is a flat,
        single-folder listing, not a recursive tree walk — point it at each
        folder you want indexed, the same limitation Confluence's
        `space`-scoped fetch has.

    `folder_id` (or the configured `google_drive_folder_id` default) scopes
    the listing to one folder's direct children; leave both empty and, like
    Notion's unscoped search, the fetch lists everything the token can see
    trashed=false — a broad default that is occasionally exactly what an
    admin wants for "index whatever this service account was shared", and
    otherwise a hint to go set a folder id. `shared_drive_id` (or
    `google_drive_shared_drive_id`) additionally scopes to one Shared Drive,
    since those files live outside "My Drive" and need
    `supportsAllDrives`/`includeItemsFromAllDrives` set to be visible at
    all — both are always sent so a shared-drive folder id works with no
    other flag to remember.
    """

    name = "google_drive"

    DRIVE_API = "https://www.googleapis.com/drive/v3"
    GOOGLE_DOC_MIME = "application/vnd.google-apps.document"

    def __init__(self, settings=None):
        self.token = (getattr(settings, "google_drive_access_token", "") or "").strip()
        self.default_folder_id = getattr(settings, "google_drive_folder_id", "") or ""
        self.default_shared_drive_id = (
            getattr(settings, "google_drive_shared_drive_id", "") or "")

    def _headers(self) -> dict:
        # Checked here, not just left to a 401, so a connector constructed
        # without a token (e.g. reached directly rather than through the
        # settings-gated factory) fails with a message that names the fix
        # instead of an authentication error deep inside an HTTP stack trace.
        if not self.token:
            raise RuntimeError(
                "google_drive_access_token is not set — mint an OAuth access "
                "token with the drive.readonly scope (or use a service "
                "account's token) and configure it before syncing Drive; "
                "without one this would 401, not return an empty folder")
        return {"Authorization": f"Bearer {self.token}"}

    def fetch(self, folder_id: str = "", limit: int = 100,
             shared_drive_id: str = "", **_) -> list[dict]:
        headers = self._headers()
        folder_id = folder_id or self.default_folder_id
        shared_drive_id = shared_drive_id or self.default_shared_drive_id
        clauses = ["trashed = false",
                  "mimeType != 'application/vnd.google-apps.folder'"]
        if folder_id:
            clauses.append(f"'{folder_id}' in parents")
        params_base = {
            "q": " and ".join(clauses),
            "fields": "nextPageToken, files(id,name,mimeType,webViewLink,modifiedTime)",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if shared_drive_id:
            params_base["driveId"] = shared_drive_id
            params_base["corpora"] = "drive"

        pages: list[dict] = []
        page_token = ""
        while len(pages) < limit:
            params = {**params_base, "pageSize": max(1, min(100, limit - len(pages)))}
            if page_token:
                params["pageToken"] = page_token
            resp = httpx.get(f"{self.DRIVE_API}/files", headers=headers,
                             params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            for f in data.get("files", []):
                content = self._read_file(f, headers)
                if content is None:
                    continue
                pages.append({
                    "external_id": f"google_drive:{f['id']}",
                    "title": f.get("name") or f["id"],
                    "content": content,
                    "url": f.get("webViewLink", ""),
                })
            page_token = data.get("nextPageToken", "")
            if not page_token:
                break
        return pages

    def _read_file(self, f: dict, headers: dict) -> str | None:
        mime = f.get("mimeType", "")
        file_id = f["id"]
        if mime == self.GOOGLE_DOC_MIME:
            resp = httpx.get(f"{self.DRIVE_API}/files/{file_id}/export",
                             headers=headers, params={"mimeType": "text/markdown"},
                             timeout=120)
            resp.raise_for_status()
            return resp.text
        ext = Path(f.get("name", "")).suffix.lower()
        if ext not in DOC_EXTRACTORS:
            return None  # native Sheets/Slides/etc., or an unrecognized format
        resp = httpx.get(f"{self.DRIVE_API}/files/{file_id}", headers=headers,
                         params={"alt": "media"}, timeout=180)
        resp.raise_for_status()
        return _extract_via_temp_file(resp.content, ext)


GRAPH_API = "https://graph.microsoft.com/v1.0"
GRAPH_TOKEN_URL = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
GRAPH_SCOPE = "https://graph.microsoft.com/.default"


def sharepoint_configured(settings) -> bool:
    """True when either SharePoint auth path has enough to try: a
    caller-supplied bearer token, or the full client-credentials trio needed
    to mint one. Shared by the manifest's `detect` (drives the catalog's
    `configured` flag) and `create_doc_connectors` (drives whether the
    connector is instantiated at all), so the two can never disagree about
    what "configured" means."""
    if getattr(settings, "sharepoint_access_token", ""):
        return True
    return bool(getattr(settings, "sharepoint_tenant_id", "")
                and getattr(settings, "sharepoint_client_id", "")
                and getattr(settings, "sharepoint_client_secret", ""))


@register_doc_connector("sharepoint")
@connector(ConnectorManifest(
    id="sharepoint", kind="docs", title="SharePoint",
    capabilities=("fetch_pages", "sync_to_knowledge"),
    config=(ConfigField("sharepoint_access_token", secret=True, required=False),
            ConfigField("sharepoint_tenant_id", required=False),
            ConfigField("sharepoint_client_id", required=False),
            ConfigField("sharepoint_client_secret", secret=True, required=False),
            ConfigField("sharepoint_site_id", required=False)),
    detect=sharepoint_configured))
class SharePointConnector(DocConnector):
    """Lists a SharePoint site's document library through Microsoft Graph
    and pulls each file's text into the knowledge base.

    Auth, two ways (mirroring how enterprise Graph access is actually
    granted — see `GCPProvider` for the same two-modes-one-connector shape
    applied to GCP):
      - `sharepoint_access_token`: a caller-supplied bearer token (delegated
        or app-only) with at least `Sites.Read.All`. Used as-is; this
        connector never refreshes it, so an expired token surfaces as a 401
        from Graph, same as every other credential problem here.
      - `sharepoint_tenant_id` + `sharepoint_client_id` +
        `sharepoint_client_secret`: an Entra ID app registration's client
        credentials. When no static token is set but all three are present,
        a token is minted on first use via the standard OAuth2
        client-credentials grant against
        `login.microsoftonline.com/{tenant}/oauth2/v2.0/token` — one plain
        POST with `httpx`, not MSAL, per the "no new dependency" constraint.
        The minted token is cached and re-minted a minute before it expires.

    A site is identified by `site_id` (Graph's own id, e.g.
    `contoso.sharepoint.com,<siteGuid>,<webGuid>` — or the shorthand
    `hostname:/sites/Name`, which Graph accepts directly in the URL path),
    or by passing `hostname` + `site_path` separately, which this connector
    joins into that same shorthand. `sharepoint_site_id` is the persisted
    default; `fetch()`'s `site_id`/`hostname`/`site_path` override it for a
    one-off sync of a different site.

    `drive_name`, if given, targets a document library other than the
    site's default one (`/sites/{id}/drives`, matched by display name);
    `folder_path` scopes to a subfolder of whichever library is in play.
    Both are optional — omitting them lists the default library's root,
    mirroring `/sites/{site-id}/drive/root/children`.

    Listing is flat (one level, via `/children`) and skips subfolders —
    same intentional non-recursion as `GoogleDriveConnector`, for the same
    reason: point it at each folder you want indexed. File content is
    fetched through Graph's `/content` endpoint (`/drives/{id}/items/{id}/
    content` when a non-default library was resolved, `/sites/{id}/drive/
    items/{id}/content` otherwise) and run through the same
    `codeforge.knowledge` extractors `GoogleDriveConnector` uses — PDF,
    .docx, .xlsx, .pptx by file extension; anything else (SharePoint's own
    .aspx pages, OneNote sections, unrecognized types) is skipped rather
    than erred on, since there is no plain-text extraction story for them
    here.
    """

    name = "sharepoint"

    def __init__(self, settings=None):
        self.settings = settings
        self.default_site_id = getattr(settings, "sharepoint_site_id", "") or ""
        self._token = ""
        self._token_exp = 0.0

    def _mint_client_credentials_token(self) -> tuple[str, float]:
        tenant = getattr(self.settings, "sharepoint_tenant_id", "")
        client_id = getattr(self.settings, "sharepoint_client_id", "")
        client_secret = getattr(self.settings, "sharepoint_client_secret", "")
        resp = httpx.post(
            GRAPH_TOKEN_URL.format(tenant=tenant),
            data={"grant_type": "client_credentials", "client_id": client_id,
                 "client_secret": client_secret, "scope": GRAPH_SCOPE},
            timeout=30)
        resp.raise_for_status()
        data = resp.json()
        token = data.get("access_token", "")
        if not token:
            raise RuntimeError(
                "Microsoft identity platform accepted the request but returned "
                "no access_token — check the app registration's API permissions")
        # 60s safety margin so a token never gets handed out mid-expiry.
        return token, time.time() + float(data.get("expires_in", 3600)) - 60

    def _headers(self) -> dict:
        static_token = (getattr(self.settings, "sharepoint_access_token", "") or "").strip()
        if static_token:
            return {"Authorization": f"Bearer {static_token}"}
        if not sharepoint_configured(self.settings):
            raise RuntimeError(
                "sharepoint is not configured — set sharepoint_access_token "
                "(a Microsoft Graph bearer token with Sites.Read.All), or "
                "sharepoint_tenant_id + sharepoint_client_id + "
                "sharepoint_client_secret for app-only client-credentials auth; "
                "without one this would 401, not return an empty library")
        if not self._token or time.time() >= self._token_exp:
            self._token, self._token_exp = self._mint_client_credentials_token()
        return {"Authorization": f"Bearer {self._token}"}

    def fetch(self, site_id: str = "", hostname: str = "", site_path: str = "",
             drive_name: str = "", folder_path: str = "", limit: int = 100,
             **_) -> list[dict]:
        headers = self._headers()
        site = site_id or self.default_site_id
        if not site and hostname and site_path:
            path = site_path if site_path.startswith("/") else f"/{site_path}"
            site = f"{hostname}:{path}"
        if not site:
            raise ValueError(
                "sharepoint fetch requires a site id (sharepoint_site_id), or "
                "both hostname and site_path — e.g. hostname="
                "'contoso.sharepoint.com', site_path='/sites/Engineering'")

        drive_id = ""
        if drive_name:
            resp = httpx.get(f"{GRAPH_API}/sites/{site}/drives", headers=headers,
                             timeout=60)
            resp.raise_for_status()
            match = next((d for d in resp.json().get("value", [])
                         if (d.get("name") or "").lower() == drive_name.lower()), None)
            if match is None:
                raise RuntimeError(f"no document library named {drive_name!r} on "
                                   f"site {site} — check the name in SharePoint")
            drive_id = match["id"]
            root = f"{GRAPH_API}/drives/{drive_id}/root"
        else:
            root = f"{GRAPH_API}/sites/{site}/drive/root"
        if folder_path:
            root = f"{root}:/{folder_path.strip('/')}:"

        pages: list[dict] = []
        url = f"{root}/children"
        params: dict | None = {"$top": max(1, min(200, limit))}
        while url and len(pages) < limit:
            resp = httpx.get(url, headers=headers, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("value", []):
                if "folder" in item:
                    continue
                content = self._read_item(item, headers, site, drive_id)
                if content is None:
                    continue
                pages.append({
                    "external_id": f"sharepoint:{item['id']}",
                    "title": item.get("name") or item["id"],
                    "content": content,
                    "url": item.get("webUrl", ""),
                })
                if len(pages) >= limit:
                    break
            url = data.get("@odata.nextLink", "")
            params = None  # already folded into the nextLink
        return pages

    def _read_item(self, item: dict, headers: dict, site: str, drive_id: str) -> str | None:
        ext = Path(item.get("name", "")).suffix.lower()
        if ext not in DOC_EXTRACTORS:
            return None
        content_url = (f"{GRAPH_API}/drives/{drive_id}/items/{item['id']}/content"
                       if drive_id else
                       f"{GRAPH_API}/sites/{site}/drive/items/{item['id']}/content")
        resp = httpx.get(content_url, headers=headers, timeout=180)
        resp.raise_for_status()
        return _extract_via_temp_file(resp.content, ext)


# Folder ingestion is built into KnowledgeService (see DOC_EXTRACTORS) —
# registered here so the capability shows up in the connector catalog. Note it
# exposes no fetch(), so it is a catalog entry rather than a kb_sync target.
register_manifest(ConnectorManifest(
    id="local_docs", kind="docs", title="Local document folder",
    capabilities=("ingest_folder", "markdown", "pdf", "docx", "xlsx",
                  "pptx", "html", "csv")))
