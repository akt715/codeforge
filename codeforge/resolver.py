"""Paste-anything reference resolution.

Turns a pasted string — a GitHub repo/issue URL, a Jira/Linear link, a
Confluence page, a documentation website, a knowledge-entry id, a repo id or
name — into a structured platform reference, ingesting it on the way when
needed (unknown repos are registered and indexed; web/Confluence pages are
saved into the knowledge store). This is what makes Workflow Studio
copy-and-paste driven: the UI and the flow nodes both delegate here instead
of demanding hand-filled ids.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

import httpx

from codeforge.integrations.doc_connectors import html_to_text
from codeforge.knowledge import SCOPES

log = logging.getLogger("codeforge.resolver")

# owner/name from any https or ssh git-host URL (github/gitlab/bitbucket)
_GIT_HOSTS = ("github.com", "gitlab.com", "bitbucket.org")
_SSH_RE = re.compile(r"^git@([\w.-]+):(.+?)(?:\.git)?/?$")
_ISSUE_URL_RE = re.compile(
    r"https?://(?:www\.)?github\.com/([\w.-]+)/([\w.-]+)/(?:issues|pull)/(\d+)")
_TICKET_KEY_RE = re.compile(r"\b([A-Z][A-Z0-9]+-\d+)\b")
_CONFLUENCE_PAGE_RE = re.compile(r"/pages/(\d+)|[?&]pageId=(\d+)")
_HEX_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)

MAX_PAGE_CHARS = 200_000


def normalize_repo_url(url: str) -> str:
    """Canonical https form for matching: ssh → https, no .git, no trailing /,
    lowercased host+path (git hosts treat slugs case-insensitively)."""
    u = (url or "").strip().rstrip("/")
    m = _SSH_RE.match(u)
    if m:
        u = f"https://{m.group(1)}/{m.group(2)}"
    u = re.sub(r"^http://", "https://", u)
    u = re.sub(r"\.git$", "", u)
    return u.lower()


def parse_repo_url(text: str) -> str:
    """The repository https URL when `text` points at one (a plain repo page
    or any deeper path on a known git host, or an ssh/.git remote); else ''."""
    t = (text or "").strip()
    if _SSH_RE.match(t) or t.endswith(".git"):
        return normalize_repo_url(t)
    m = re.match(r"https?://(?:www\.)?([\w.-]+)/([\w.-]+)/([\w.-]+)", t)
    if m and m.group(1).lower() in _GIT_HOSTS:
        return normalize_repo_url(f"https://{m.group(1)}/{m.group(2)}/{m.group(3)}")
    return ""


def parse_github_issue(text: str) -> tuple[str, int] | None:
    """(repo https URL, issue number) for a GitHub issue/PR URL; else None."""
    m = _ISSUE_URL_RE.search(text or "")
    if not m:
        return None
    return normalize_repo_url(f"https://github.com/{m.group(1)}/{m.group(2)}"), int(m.group(3))


def extract_ticket_key(text: str) -> str:
    """Issue key out of a bare key or a tracker URL — 'ABC-123',
    '…atlassian.net/browse/ABC-123', 'linear.app/team/issue/ENG-42/…'."""
    m = _TICKET_KEY_RE.search(text or "")
    return m.group(1) if m else ""


class ReferenceResolver:
    """Resolves references against the live platform state. Collaborators are
    the same services the API routes use; `on_repo_registered` lets the
    composition root hook freshly registered repos into retrieval."""

    def __init__(self, pipeline, knowledge,
                 get_doc_connectors: Callable[[], list] = lambda: [],
                 on_repo_registered: Callable[[dict], None] | None = None):
        self.pipeline = pipeline
        self.knowledge = knowledge
        self.get_doc_connectors = get_doc_connectors
        self.on_repo_registered = on_repo_registered

    # ---- repositories -----------------------------------------------------
    def find_repo(self, ref: str) -> dict | None:
        """Registered repo by id, remote URL (any equivalent form), or name."""
        ref = (ref or "").strip()
        if not ref:
            return None
        try:
            return self.pipeline.get_repo(ref)
        except KeyError:
            pass
        repos = self.pipeline.list_repos()
        url = parse_repo_url(ref) or (normalize_repo_url(ref) if "://" in ref else "")
        if url:
            for repo in repos:
                if normalize_repo_url(repo.get("url", "")) == url:
                    return repo
            return None
        named = [r for r in repos if r.get("name") == ref]
        return named[0] if len(named) == 1 else None

    def repo_reference(self, ref: str) -> dict | None:
        """A repo dict usable by connector nodes: a registered repo when we
        have one, else a URL-only stub for pasted remotes (issue listing etc.
        needs only the remote URL, not a local index)."""
        repo = self.find_repo(ref)
        if repo:
            return repo
        url = parse_repo_url(ref)
        if url:
            return {"id": "", "name": url.rsplit("/", 1)[-1], "url": url,
                    "local_path": ""}
        return None

    def _repo_status(self, repo: dict) -> str:
        stats = self.pipeline.graph.stats(repo["id"]) if repo.get("id") else {}
        return "indexed" if stats.get("total_nodes", 0) > 1 else "ingesting"

    def _resolve_repo(self, url: str, ingest: bool) -> dict:
        repo = self.find_repo(url)
        status = ""
        if repo:
            status = self._repo_status(repo)
        elif ingest:
            repo = self.pipeline.register_repo(url=url)
            if self.on_repo_registered:
                self.on_repo_registered(repo)
            try:
                self.pipeline.start_run(repo["id"], kind="full")
            except ValueError:
                pass          # a run is already active — fine, it's ingesting
            status = "ingesting"
        else:
            return {"kind": "repo", "ref": "", "label": url, "url": url,
                    "status": "unregistered"}
        return {"kind": "repo", "ref": repo["id"], "label": repo["name"],
                "url": repo.get("url", url), "status": status}

    # ---- documents ----------------------------------------------------------
    def _confluence_connector(self, url: str):
        for conn in self.get_doc_connectors():
            base = getattr(conn, "base", "")
            if conn.name == "confluence" and base and url.startswith(base):
                return conn
        return None

    def _resolve_confluence(self, conn, url: str, scope: str) -> dict | None:
        m = _CONFLUENCE_PAGE_RE.search(url)
        page_id = (m.group(1) or m.group(2)) if m else ""
        if not page_id:
            return None
        resp = httpx.get(f"{conn.base}/rest/api/content/{page_id}",
                         params={"expand": "body.storage"}, auth=conn.auth, timeout=30)
        resp.raise_for_status()
        page = resp.json()
        title = page.get("title", f"page {page_id}")
        body = ((page.get("body") or {}).get("storage") or {}).get("value", "")
        doc, outcome = self.knowledge.upsert_external(
            scope, f"confluence:{page_id}", title,
            html_to_text(body, base_url=url)[:MAX_PAGE_CHARS],
            tags=["confluence"], source={"type": "confluence", "url": url})
        return {"kind": "doc", "ref": doc["id"], "label": title, "url": url,
                "origin": "confluence", "status": outcome}

    def _resolve_web_page(self, url: str, scope: str) -> dict:
        resp = httpx.get(url, timeout=30, follow_redirects=True,
                         headers={"User-Agent": "CodeForge context ingester"})
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        text = resp.text
        title = url
        if "html" in content_type or "<html" in text[:2000].lower():
            m = _TITLE_RE.search(text)
            if m:
                title = html_to_text(m.group(1))[:120] or url
            # Prefer the response's own address over the pasted one: after a
            # redirect the *final* URL is what this page's relative links are
            # relative to. Falls back to the requested URL, which is both the
            # right answer when nothing redirected and the only answer a
            # response object that does not expose `url` can give.
            text = html_to_text(text, base_url=str(getattr(resp, "url", "") or url))
        if not text.strip():
            raise ValueError(f"no readable text at {url}")
        doc, outcome = self.knowledge.upsert_external(
            scope, f"url:{url}", title, text[:MAX_PAGE_CHARS],
            tags=["url"], source={"type": "url", "url": url})
        return {"kind": "doc", "ref": doc["id"], "label": title, "url": url,
                "origin": "url", "status": outcome}

    # ---- entry point ---------------------------------------------------------
    def resolve(self, text: str, ingest: bool = True, scope: str = "org") -> dict:
        """One pasted string → one structured reference. Raises ValueError when
        nothing matches (the caller turns that into a 422)."""
        text = (text or "").strip()
        if not text:
            raise ValueError("nothing to resolve")

        issue = parse_github_issue(text)
        if issue:
            repo_url, number = issue
            repo = self.find_repo(repo_url)
            return {"kind": "github_issue", "ref": text, "number": number,
                    "repo_url": repo_url, "repo_id": repo["id"] if repo else "",
                    "label": f"{repo_url.rsplit('/', 2)[-2]}/"
                             f"{repo_url.rsplit('/', 1)[-1]}#{number}"}

        repo_url = parse_repo_url(text)
        if repo_url:
            return self._resolve_repo(repo_url, ingest)

        if text.startswith(("http://", "https://")):
            key = extract_ticket_key(text)
            if key and ("/browse/" in text or "linear.app" in text):
                return {"kind": "ticket", "ref": key, "label": key, "url": text}
            conn = self._confluence_connector(text)
            if conn:
                resolved = self._resolve_confluence(conn, text, scope)
                if resolved:
                    return resolved
            if not ingest:
                return {"kind": "doc", "ref": "", "label": text, "url": text,
                        "status": "unresolved"}
            return self._resolve_web_page(text, scope)

        if text in SCOPES:
            return {"kind": "kb_scope", "ref": text, "label": f"{text} knowledge"}

        if _HEX_ID_RE.match(text):
            repo = self.find_repo(text)
            if repo:
                return {"kind": "repo", "ref": repo["id"], "label": repo["name"],
                        "url": repo.get("url", ""), "status": self._repo_status(repo)}
            try:
                doc = self.knowledge.get_any(text)
                return {"kind": "doc", "ref": doc["id"], "label": doc["title"]}
            except KeyError:
                pass

        key = extract_ticket_key(text)
        if key == text:
            return {"kind": "ticket", "ref": key, "label": key}

        repo = self.find_repo(text)
        if repo:
            return {"kind": "repo", "ref": repo["id"], "label": repo["name"],
                    "url": repo.get("url", ""), "status": self._repo_status(repo)}

        raise ValueError(
            f"could not resolve {text!r} — expected a repository URL/id/name, an "
            "issue or ticket link, a Confluence/web page URL, a knowledge entry "
            "id, or a knowledge scope (personal/team/org)")
