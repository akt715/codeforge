"""Knowledge stores: notes, saved AI responses, and ingested documents with
semantic search, in three scopes — personal, team, org.

Documents live in the 'knowledge' storage purpose; embeddings reuse the
existing vector store under pseudo-repo ids ("kb:<scope>"), so semantic search
works with any registered vector backend and no schema changes. Long content
is chunked so retrieval stays precise.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from codeforge.storage.base import DocumentStore
from codeforge.vector.base import EmbeddingModel, VectorStore

log = logging.getLogger("codeforge.knowledge")

SCOPES = ("personal", "team", "org")
DOC_EXTS = {".md", ".rst", ".txt"}
CHUNK_CHARS = 1800


def _vector_repo(scope: str) -> str:
    return f"kb:{scope}"


def _chunk(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split on paragraph boundaries, packing up to `size` chars per chunk."""
    chunks, current = [], ""
    for para in text.split("\n\n"):
        if current and len(current) + len(para) + 2 > size:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
        while len(current) > size:            # single huge paragraph
            chunks.append(current[:size])
            current = current[size:]
    if current.strip():
        chunks.append(current)
    return chunks or [""]


class KnowledgeService:
    def __init__(self, store: DocumentStore, vectors: VectorStore, embedder: EmbeddingModel):
        self.store = store
        self.vectors = vectors
        self.embedder = embedder

    # ---- entries -----------------------------------------------------------
    def add(self, scope: str, title: str, content: str, tags: list[str] | None = None,
            source: dict[str, Any] | None = None, external_id: str = "") -> dict:
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}; allowed: {list(SCOPES)}")
        if not title.strip() or not content.strip():
            raise ValueError("title and content are required")
        kid = uuid.uuid4().hex[:12]
        chunks = _chunk(content)
        chunk_ids = [f"{kid}#c{i}" for i in range(len(chunks))]
        doc = self.store.put(scope, kid, {
            "scope": scope, "title": title, "content": content,
            "tags": tags or [], "source": source or {}, "chunk_ids": chunk_ids,
            "external_id": external_id})
        texts = [f"{title}\n{c}" for c in chunks]
        vecs = self.embedder.embed(texts)
        self.vectors.upsert(_vector_repo(scope),
                            [(cid, t[:1500], v) for cid, t, v in zip(chunk_ids, texts, vecs)])
        return doc

    def get(self, scope: str, entry_id: str) -> dict:
        doc = self.store.get(scope, entry_id)
        if not doc:
            raise KeyError(f"knowledge entry {entry_id} not found in {scope}")
        return doc

    def list(self, scope: str, limit: int = 200) -> list[dict]:
        return self.store.find(scope, limit=limit)

    def get_any(self, entry_id: str) -> dict:
        """Look up an entry by id without knowing its scope up front — used
        when pinning a note as a context source, where only the id is stored."""
        for scope in SCOPES:
            doc = self.store.get(scope, entry_id)
            if doc:
                return doc
        raise KeyError(f"knowledge entry {entry_id} not found in any scope")

    def delete(self, scope: str, entry_id: str) -> bool:
        doc = self.store.get(scope, entry_id)
        if not doc:
            return False
        self.vectors.delete(_vector_repo(scope), doc.get("chunk_ids", []))
        return self.store.delete(scope, entry_id)

    def save_message(self, scope: str, content: str, title: str = "",
                     conversation_id: str = "", tags: list[str] | None = None) -> dict:
        """'Save this AI response to memory' — provenance kept in source."""
        title = title or (content.strip().splitlines()[0][:80] if content.strip() else "")
        return self.add(scope, title, content, tags=tags or ["saved-response"],
                        source={"type": "chat", "conversation_id": conversation_id,
                                "saved_at": time.time()})

    # ---- external document sync ---------------------------------------------
    def upsert_external(self, scope: str, external_id: str, title: str, content: str,
                        tags: list[str] | None = None,
                        source: dict[str, Any] | None = None) -> tuple[dict, str]:
        """Insert or refresh a document identified by its external system id.
        Returns (doc, 'added'|'updated'|'unchanged')."""
        existing = self.store.find(scope, filters={"external_id": external_id}, limit=1)
        if existing:
            old = existing[0]
            if old.get("title") == title and old.get("content") == content:
                return old, "unchanged"
            self.vectors.delete(_vector_repo(scope), old.get("chunk_ids", []))
            self.store.delete(scope, old["id"])
            doc = self.add(scope, title, content, tags=tags or old.get("tags"),
                           source=source, external_id=external_id)
            return doc, "updated"
        doc = self.add(scope, title, content, tags=tags, source=source,
                       external_id=external_id)
        return doc, "added"

    def sync_documents(self, scope: str, docs: list[dict], connector: str) -> dict:
        """Upsert a batch of connector-fetched pages ({external_id, title,
        content, url}) into `scope`. Pages with empty content are skipped."""
        counts = {"added": 0, "updated": 0, "unchanged": 0, "skipped": 0}
        for page in docs:
            if not (page.get("external_id") and str(page.get("content", "")).strip()):
                counts["skipped"] += 1
                continue
            _, outcome = self.upsert_external(
                scope, page["external_id"], page.get("title") or page["external_id"],
                page["content"], tags=[connector],
                source={"type": connector, "url": page.get("url", ""),
                        "synced_at": time.time()})
            counts[outcome] += 1
        return {"scope": scope, "connector": connector, "total": len(docs), **counts}

    # ---- search --------------------------------------------------------------
    def search(self, query: str, scopes: list[str] | None = None, k: int = 6) -> list[dict]:
        """Semantic search across scopes; one best hit per entry, best first."""
        vec = self.embedder.embed([query])[0]
        best: dict[str, dict] = {}
        for scope in (scopes or list(SCOPES)):
            if scope not in SCOPES:
                raise ValueError(f"unknown scope {scope!r}; allowed: {list(SCOPES)}")
            for hit in self.vectors.query(_vector_repo(scope), vec, k=k):
                entry_id = hit.node_id.split("#", 1)[0]
                if entry_id in best and best[entry_id]["score"] >= hit.score:
                    continue
                doc = self.store.get(scope, entry_id)
                if not doc:
                    continue
                best[entry_id] = {"id": entry_id, "scope": scope, "title": doc["title"],
                                  "tags": doc["tags"], "score": round(hit.score, 4),
                                  "excerpt": hit.text[:400], "source": doc.get("source", {})}
        return sorted(best.values(), key=lambda h: h["score"], reverse=True)[:k]

    def as_context(self, query: str, k: int = 4, max_chars: int = 6000) -> str:
        """Knowledge block for the chat prompt; empty string when nothing relevant."""
        hits = self.search(query, k=k)
        parts, used = [], 0
        for h in hits:
            block = f"[KB:{h['scope']}:{h['title']}]\n{h['excerpt']}"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    # ---- folder ingestion ------------------------------------------------------
    def ingest_folder(self, scope: str, folder: str,
                      max_file_kb: int = 1024) -> dict:
        """Index every markdown/text (and PDF, if pypdf is installed) document
        under `folder` into the given scope."""
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"not a directory: {folder}")
        added, skipped = [], []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")
                           and d not in ("node_modules", "__pycache__", "venv", ".venv")]
            for fname in filenames:
                full = Path(dirpath) / fname
                rel = str(full.relative_to(root))
                ext = full.suffix.lower()
                if ext not in DOC_EXTS | {".pdf"} or full.stat().st_size > max_file_kb * 1024:
                    continue
                text = self._read_document(full, ext)
                if text is None:
                    skipped.append(rel)
                    continue
                if not text.strip():
                    continue
                self.upsert_external(scope, f"file:{full}", title=rel, content=text,
                                     tags=["ingested"],
                                     source={"type": "file", "path": str(full)})
                added.append(rel)
        return {"scope": scope, "folder": str(root),
                "added": len(added), "files": added[:100], "skipped": skipped[:20]}

    @staticmethod
    def _read_document(full: Path, ext: str) -> str | None:
        if ext == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                log.warning("pypdf not installed — skipping %s", full)
                return None
            try:
                return "\n\n".join(page.extract_text() or "" for page in PdfReader(full).pages)
            except Exception as exc:  # noqa: BLE001 — malformed PDFs are data, not bugs
                log.warning("unreadable pdf %s: %s", full, exc)
                return None
        return full.read_text(encoding="utf-8", errors="replace")
