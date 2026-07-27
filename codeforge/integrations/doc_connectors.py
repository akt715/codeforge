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
import re

import httpx

from codeforge.integrations.base import DocConnector, register_doc_connector
from codeforge.integrations.manifest import (ConfigField, ConnectorManifest,
                                             connector, register_manifest)

_TAG_BREAKS = re.compile(r"</?(?:p|div|br|li|tr|h[1-6]|blockquote|pre)[^>]*>", re.I)
_TAGS = re.compile(r"<[^>]+>")


def html_to_text(markup: str) -> str:
    """Confluence 'storage format' is XHTML; flatten it to readable plain text."""
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", markup, flags=re.I | re.S)
    text = _TAG_BREAKS.sub("\n", text)
    text = _TAGS.sub("", text)
    text = html_lib.unescape(text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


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
                pages.append({
                    "external_id": f"confluence:{page['id']}",
                    "title": page.get("title", f"page {page['id']}"),
                    "content": html_to_text(body),
                    "url": self.base + ((page.get("_links") or {}).get("webui") or ""),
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


# Folder ingestion is built into KnowledgeService (see DOC_EXTRACTORS) —
# registered here so the capability shows up in the connector catalog. Note it
# exposes no fetch(), so it is a catalog entry rather than a kb_sync target.
register_manifest(ConnectorManifest(
    id="local_docs", kind="docs", title="Local document folder",
    capabilities=("ingest_folder", "markdown", "pdf", "docx", "xlsx",
                  "pptx", "html", "csv")))
