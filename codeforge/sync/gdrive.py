"""Google Drive as a first-class knowledge source.

`GoogleDriveConnector` in `integrations/doc_connectors.py` already pulls Drive
files, and stays in place — it is a public `DocConnector` with its own tests and
its own one-shot `POST /api/knowledge/sync/{id}` route. This is the *source*
version, and it fixes the three things that made the connector unsuitable for a
real Drive:

**Recursion.** The connector lists one folder's direct children. Nobody keeps
their documentation flat, so indexing a real Drive meant registering every
subfolder by hand. This walks the tree breadth-first.

**A token that survives the sync.** The connector takes a static access token.
Google's expire in an hour, so any sync of more than a few hundred files died
mid-way with a 401 — and the larger the Drive, the more certain that was. This
mints access tokens from a refresh token and re-mints a minute before expiry,
checked before *every* request rather than captured once at construction. The
mechanism is `SharePointConnector._mint_client_credentials_token`'s, adapted to
Google's grant: plain `httpx`, no `google-api-python-client`, no new dependency.

**Backoff.** Drive rate-limits hard on large folders, and a 429 that propagates
is a failed sync. Retries are bounded and honour `Retry-After`; exhausting the
budget fails the item, and a source where *every* item fails is failed by the
runner rather than reported as a successful sync of nothing.

Cycle safety is not optional here. Drive is a graph, not a tree — a file can
have several parents and shortcuts can point back up — so the walk keeps a
visited set of folder ids. Without it a shared-drive shortcut loop is an
infinite enumeration.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import httpx

from codeforge.integrations.doc_connectors import (
    DOC_EXTRACTORS,
    DriveAuthError,
    GoogleDriveAuth,
    _extract_via_temp_file,
    gdrive_configured,
)
from codeforge.knowledge import DOC_EXTS
from codeforge.sync.base import ItemSource, SyncItem, register_item_source

# Re-exported: this module is where a reader looks for Drive-source behaviour,
# and the auth lives in `doc_connectors` only because the dependency runs that
# way (this module imports the extractors from there, so the reverse would be
# circular). Sharing the implementation is the point — see `gdrive_configured`.
__all__ = ["DriveAuthError", "GoogleDriveSource", "gdrive_configured"]

log = logging.getLogger("codeforge.sync.gdrive")

DRIVE_API = "https://www.googleapis.com/drive/v3"
#: Every Drive-native type shares this prefix. Files under it have no bytes of
#: their own — they exist only inside Google's editors — so they can be exported
#: but never downloaded. Matching the prefix is what lets one rule cover Sheets,
#: Slides, Forms, Sites, Jamboards and whatever Google adds next, rather than a
#: list that silently stops being exhaustive.
NATIVE_MIME_PREFIX = "application/vnd.google-apps."
FOLDER_MIME = "application/vnd.google-apps.folder"
GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
SHORTCUT_MIME = "application/vnd.google-apps.shortcut"

LIST_FIELDS = ("nextPageToken, files(id,name,mimeType,webViewLink,modifiedTime,"
               "size,parents,shortcutDetails)")

MAX_RETRIES = 4
RETRYABLE_STATUS = (429, 500, 502, 503, 504)

#: What we can turn into text. `DOC_EXTRACTORS` is the *binary* registry (PDF,
#: Office, HTML); `DOC_EXTS` is the decode-directly set. Both are needed — a
#: Drive full of uploaded `.md` and `.txt` files would otherwise index to
#: nothing, which is indistinguishable from an empty folder.
INDEXABLE_EXTS = set(DOC_EXTRACTORS) | DOC_EXTS


@register_item_source("google_drive")
class GoogleDriveSource(ItemSource):
    """Breadth-first walk of a Drive folder tree.

    Auth precedence, most capable first:
      1. a refresh-token trio (`client_id` + `client_secret` + `refresh_token`),
         which mints short-lived access tokens for as long as the sync runs;
      2. a static `google_drive_access_token`, kept for the service-account and
         `gcloud auth` cases that already work — with the honest caveat that it
         cannot outlive its own expiry;
      3. nothing, which raises at construction so the failure lands on the
         request that registered the source.
    """

    setup_hint = ("Configure google_drive_client_id, google_drive_client_secret "
                  "and google_drive_refresh_token (OAuth, scope drive.readonly) "
                  "in Settings → Connectors.")

    def __init__(self, *, access_token: str = "", client_id: str = "",
                 client_secret: str = "", refresh_token: str = "",
                 folder_id: str = "", shared_drive_id: str = "",
                 max_depth: int = 10, max_file_mb: int = 50,
                 client: httpx.Client | None = None,
                 clock=time.time, sleep=time.sleep):
        self.folder_id = folder_id
        self.shared_drive_id = shared_drive_id
        self.max_depth = max(0, int(max_depth or 0))
        self.max_file_bytes = max(1, int(max_file_mb or 50)) * 1024 * 1024
        self.clock = clock
        self.sleep = sleep
        self._client = client
        self._owns_client = client is None
        # Auth is `GoogleDriveAuth`, the same object the DocConnector uses, so
        # the two cannot drift on what counts as configured or on how a token is
        # minted. It gets this source's client, so the token call reuses the
        # connection pool rather than opening its own.
        self.auth = GoogleDriveAuth(
            access_token=access_token, client_id=client_id,
            client_secret=client_secret, refresh_token=refresh_token,
            # A factory, not `self.client`: the client is created lazily and can
            # be replaced, and capturing one here would both pin a stale
            # instance and open a connection pool just to validate credentials.
            client_factory=lambda: self.client, clock=clock)
        if not self.auth.configured:
            # Raised here rather than at first use: a source registered with no
            # credentials should fail the request that created it.
            raise ValueError(
                "Google Drive is not configured: set google_drive_client_id, "
                "google_drive_client_secret and google_drive_refresh_token (an "
                "OAuth refresh token with the drive.readonly scope), or a static "
                "google_drive_access_token. Without credentials this would 401 "
                "rather than return an empty Drive")

    @classmethod
    def from_source(cls, source, settings=None) -> GoogleDriveSource:
        extra = source.config.extra
        return cls(
            access_token=getattr(settings, "google_drive_access_token", "") or "",
            client_id=getattr(settings, "google_drive_client_id", "") or "",
            client_secret=getattr(settings, "google_drive_client_secret", "") or "",
            refresh_token=getattr(settings, "google_drive_refresh_token", "") or "",
            # Per-source knobs beat the process-wide defaults: one server can
            # index several Drive folders into different scopes, and the
            # Settings values are what a source falls back to, not what it must use.
            folder_id=str(extra.get("folder_id")
                          or getattr(settings, "google_drive_folder_id", "") or ""),
            shared_drive_id=str(
                extra.get("shared_drive_id")
                or getattr(settings, "google_drive_shared_drive_id", "") or ""),
            max_depth=int(getattr(source.config, "max_depth", 10) or 10),
            max_file_mb=int(extra.get("max_file_mb") or 50))

    def describe(self) -> dict:
        return {"kind": self.kind, "folder_id": self.folder_id or "(all visible)",
                "shared_drive_id": self.shared_drive_id,
                "auth": self.auth.mode}

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    # -------------------------------------------------------------------- auth
    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=60)
        return self._client

    def _headers(self) -> dict:
        """Auth headers, minting or re-minting the token as needed.

        Resolved before *every* request rather than once per sync — that is the
        entire fix for "a long sync dies at the one-hour mark", and caching the
        header anywhere reintroduces the bug the moment a sync runs long.
        """
        return self.auth.headers()

    # ----------------------------------------------------------------- request
    def _get(self, url: str, params: dict | None = None, timeout: float = 60):
        """One Drive GET with bounded retries.

        A 401 is retried exactly once, and only when we can mint: an access
        token that expired between the pre-flight check and the request itself
        is the common case on a long sync, and it is fixed by minting a new one,
        not by failing. A second 401 means the credentials are wrong.
        """
        attempt, forced_refresh = 0, False
        while True:
            resp = self.client.get(url, headers=self._headers(), params=params,
                                   timeout=timeout)
            if resp.status_code == 401 and self.auth.can_mint and not forced_refresh:
                forced_refresh = True
                self.auth.invalidate()
                continue
            if resp.status_code == 401:
                raise DriveAuthError(
                    "Google Drive rejected the credentials (401); the token is "
                    "expired, revoked, or lacks the drive.readonly scope")
            if resp.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES:
                delay = self._retry_delay(resp, attempt)
                log.debug("Drive %s on %s; retrying in %.1fs", resp.status_code, url, delay)
                self.sleep(delay)
                attempt += 1
                continue
            resp.raise_for_status()
            return resp

    @staticmethod
    def _retry_delay(resp, attempt: int) -> float:
        """`Retry-After` when Drive sends one — it knows its own quota window
        better than an exponential guess does — else 1, 2, 4, 8 seconds."""
        header = resp.headers.get("retry-after", "")
        if header:
            try:
                return min(60.0, float(header))
            except ValueError:
                pass
        return float(2 ** attempt)

    # -------------------------------------------------------------------- walk
    def enumerate(self) -> Iterator[SyncItem]:
        """Breadth-first over the folder tree, yielding files as they are found.

        Folders are queued with their breadcrumb so an item's `path` reads
        `Handbook/Onboarding/day-one.pdf` rather than a bare file name — that
        path becomes the chunk's contextual prefix and the citation label, and
        "day-one.pdf" on its own is a citation nobody can act on.
        """
        seen_folders: set[str] = set()
        seen_files: set[str] = set()
        queue: deque[tuple[str, str, int]] = deque([(self.folder_id, "", 0)])
        while queue:
            folder_id, breadcrumb, depth = queue.popleft()
            if folder_id:
                if folder_id in seen_folders:
                    # Drive is a graph: a folder reachable by two paths, or a
                    # shortcut pointing at an ancestor, would otherwise loop.
                    continue
                seen_folders.add(folder_id)
            for entry in self._list_folder(folder_id):
                mime = entry.get("mimeType", "")
                name = entry.get("name") or entry["id"]
                if mime == FOLDER_MIME:
                    if not self.max_depth or depth < self.max_depth:
                        queue.append((entry["id"],
                                      f"{breadcrumb}/{name}".lstrip("/"), depth + 1))
                    continue
                if mime == SHORTCUT_MIME:
                    target = (entry.get("shortcutDetails") or {}).get("targetId", "")
                    target_mime = (entry.get("shortcutDetails") or {}).get(
                        "targetMimeType", "")
                    if (target and target_mime == FOLDER_MIME
                            and (not self.max_depth or depth < self.max_depth)):
                        queue.append((target, f"{breadcrumb}/{name}".lstrip("/"),
                                      depth + 1))
                    continue
                if entry["id"] in seen_files:
                    continue                    # multi-parented file, seen already
                seen_files.add(entry["id"])
                item = self._to_item(entry, breadcrumb)
                if item is not None:
                    yield item

    def _list_folder(self, folder_id: str) -> Iterator[dict]:
        clauses = ["trashed = false"]
        if folder_id:
            clauses.append(f"'{folder_id}' in parents")
        params = {"q": " and ".join(clauses), "fields": LIST_FIELDS,
                  "supportsAllDrives": "true", "includeItemsFromAllDrives": "true",
                  "pageSize": "100"}
        if self.shared_drive_id:
            params["driveId"] = self.shared_drive_id
            params["corpora"] = "drive"
        page_token = ""
        while True:
            if page_token:
                params["pageToken"] = page_token
            data = self._get(f"{DRIVE_API}/files", params=dict(params)).json()
            yield from data.get("files", [])
            page_token = data.get("nextPageToken", "")
            if not page_token:
                return

    def _to_item(self, entry: dict, breadcrumb: str) -> SyncItem | None:
        """A Drive file as a `SyncItem`, or None for a format we do not index.

        Native Sheets/Slides/Forms are skipped rather than errored — flattening
        a spreadsheet into prose is a lossy, differently-scoped problem — and so
        are files whose extension has no extractor.

        The native check is on **mime alone, before the extension is consulted**,
        and the ordering is the point. A native Sheet named `Budget.xlsx` — which
        is what an imported workbook can end up called — is still a Sheet with no
        bytes of its own. Letting its extension route it to the download path
        asks Drive for content that does not exist, and Drive answers 403 ("only
        files with binary content can be downloaded"), which surfaces as a failed
        item rather than the clean skip it should be.
        """
        mime = entry.get("mimeType", "")
        name = entry.get("name") or entry["id"]
        if mime.startswith(NATIVE_MIME_PREFIX):
            if mime != GOOGLE_DOC_MIME:
                return None
        elif Path(name).suffix.lower() not in INDEXABLE_EXTS:
            return None
        size = int(entry.get("size") or 0)
        if size and size > self.max_file_bytes:
            log.debug("skipping %s: %d bytes over the cap", name, size)
            return None
        return SyncItem(
            external_id=f"google_drive:{entry['id']}",
            title=name,
            # `modifiedTime` is Drive's own revision marker and moves on every
            # edit — the cheapest possible "has this changed?" and the reason a
            # re-sync of an unchanged Drive downloads nothing.
            version=str(entry.get("modifiedTime") or ""),
            url=entry.get("webViewLink", ""),
            path=f"{breadcrumb}/{name}".lstrip("/"),
            size=size, mime=mime,
            metadata={"source_type": "google_drive", "file_id": entry["id"]})

    # ----------------------------------------------------------------- reading
    def read(self, item: SyncItem) -> str | None:
        file_id = item.metadata.get("file_id", "")
        if item.mime == GOOGLE_DOC_MIME:
            # Markdown rather than plain text: it keeps the headings the chunker
            # navigates by, which is most of what makes a long doc retrievable
            # at the section level instead of as one undifferentiated blob.
            resp = self._get(f"{DRIVE_API}/files/{file_id}/export",
                             params={"mimeType": "text/markdown"}, timeout=120)
            return resp.text
        ext = Path(item.title).suffix.lower()
        if ext not in INDEXABLE_EXTS:
            return None
        resp = self._get(f"{DRIVE_API}/files/{file_id}", params={"alt": "media"},
                         timeout=180)
        if ext in DOC_EXTRACTORS:
            return _extract_via_temp_file(resp.content, ext)
        # A text format: decode rather than round-tripping through a temp file
        # and a parser that does not exist for it. `errors="replace"` matches
        # `KnowledgeService._read_document` — one bad byte in a 40-page document
        # is not a reason to index none of it.
        return resp.content.decode("utf-8", errors="replace")
