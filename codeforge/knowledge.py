"""Knowledge stores: notes, saved AI responses, and ingested documents with
hybrid semantic search, in three scopes — personal, team, org.

Retrieval pipeline, in order:

1. **Chunk** with `codeforge.vector.chunking` — heading-aware, token-budgeted,
   overlapping, with a contextual breadcrumb prefix on every chunk.
2. **Embed** the prefixed text (batched + content-hash cached).
3. **Index** into the vector store. A hybrid backend also gets a BM25 index over
   the same text, so exact identifiers and lesson numbers stay findable.
4. **Retrieve** deep — `retrieval_candidates` (50) per leg, RRF-fused.
5. **Rerank** down to `k` with the configured reranker, which reads query and
   chunk together.
6. **Expand** each surviving hit with its neighbouring chunks, so an answer that
   straddles a boundary is still complete when it reaches the model.

Documents live in the 'knowledge' storage purpose; embeddings reuse the vector
store under pseudo-repo ids (`kb:<scope>`), so this works with any registered
vector backend and needs no schema change.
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
from codeforge.vector.chunking import ChunkConfig, chunk_document
from codeforge.vector.rerank import NoopReranker, RerankCandidate, Reranker

log = logging.getLogger("codeforge.knowledge")

SCOPES = ("personal", "team", "org")
DOC_EXTS = {".md", ".markdown", ".mdx", ".rst", ".txt"}
CODE_DOC_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".jl", ".go",
                 ".java", ".c", ".h", ".cpp", ".hpp", ".rb", ".sh", ".sql",
                 ".ipynb"}
MAX_CHUNK_TEXT_STORED = 8000       # per-chunk text kept in the vector index


def _vector_repo(scope: str) -> str:
    return f"kb:{scope}"


class KnowledgeService:
    """Document + chunk store with hybrid retrieval and optional reranking.

    `reranker` and `settings` are optional so existing callers that construct
    this with three positional arguments keep working — they simply get the
    no-op reranker and default chunk sizing.
    """

    def __init__(self, store: DocumentStore, vectors: VectorStore,
                 embedder: EmbeddingModel, reranker: Reranker | None = None,
                 settings=None):
        self.store = store
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker or NoopReranker()
        self.settings = settings
        self.chunk_config = (ChunkConfig.from_settings(settings) if settings
                             else ChunkConfig())

    # ---- knobs -------------------------------------------------------------
    def _opt(self, name: str, default):
        return getattr(self.settings, name, default) if self.settings else default

    @property
    def hybrid_enabled(self) -> bool:
        return bool(self._opt("retrieval_hybrid", True)) and \
            getattr(self.vectors, "supports_hybrid", False)

    def describe_retrieval(self) -> dict:
        """Active strategy — surfaced in the API so the UI can show what's on.

        Worth exposing: every stage here degrades silently by design (no
        sqlite-vec → brute force, no key → local hash embedder, mock LLM → no
        reranking), which is good for uptime and terrible for debugging a
        "why is search bad" report unless you can see what actually ran.
        """
        return {
            "embedder": self.embedder.name, "dim": self.embedder.dim,
            "vector_backend": type(self.vectors).__name__,
            "hybrid": self.hybrid_enabled,
            "vector_status": getattr(self.vectors, "status", {}),
            "reranker": getattr(self.reranker, "name", "noop"),
            "candidates": int(self._opt("retrieval_candidates", 50)),
            "neighbor_expansion": int(self._opt("retrieval_neighbor_expansion", 1)),
            "chunking": {"target": self.chunk_config.target_tokens,
                         "max": self.chunk_config.max_tokens,
                         "overlap": self.chunk_config.overlap_tokens,
                         "contextualized": self.chunk_config.contextualize},
        }

    # ---- entries -----------------------------------------------------------
    def add(self, scope: str, title: str, content: str, tags: list[str] | None = None,
            source: dict[str, Any] | None = None, external_id: str = "",
            path: str = "", lang: str = "", extra_context: str = "",
            metadata: dict[str, Any] | None = None) -> dict:
        """Store a document and index its chunks.

        `path`/`lang` steer prose-vs-code chunking; `extra_context` is a
        situating line folded into every chunk's prefix (e.g. the phase and
        lesson a file belongs to), which is what makes structural metadata
        searchable rather than merely stored.
        """
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}; allowed: {list(SCOPES)}")
        if not title.strip() or not content.strip():
            raise ValueError("title and content are required")

        kid = uuid.uuid4().hex[:12]
        chunks = chunk_document(content, title=title, path=path or title, lang=lang,
                                config=self.chunk_config, extra_context=extra_context)
        if not chunks:
            raise ValueError("content produced no chunks")
        chunk_ids = [f"{kid}#c{c.index}" for c in chunks]

        doc = self.store.put(scope, kid, {
            "scope": scope, "title": title, "content": content,
            "tags": tags or [], "source": source or {}, "chunk_ids": chunk_ids,
            "external_id": external_id, "path": path, "lang": lang,
            "extra_context": extra_context,
            "metadata": metadata or {},
            "chunks": [c.to_meta() for c in chunks],
            "chunk_count": len(chunks),
            "embedder": self.embedder.name})

        texts = [c.text for c in chunks]
        vecs = self.embedder.embed(texts)
        self.vectors.upsert(
            _vector_repo(scope),
            [(cid, t[:MAX_CHUNK_TEXT_STORED], v) for cid, t, v in zip(chunk_ids, texts, vecs)])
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
                        source: dict[str, Any] | None = None,
                        path: str = "", lang: str = "", extra_context: str = "",
                        metadata: dict[str, Any] | None = None) -> tuple[dict, str]:
        """Insert or refresh a document identified by its external system id.
        Returns (doc, 'added'|'updated'|'unchanged').

        The `unchanged` path also checks that the stored document was indexed by
        the *current* embedder. Otherwise re-running an ingest after switching
        models reports "unchanged" while leaving vectors from the old model in
        the index — silently mixing incompatible embeddings, which is close to
        impossible to diagnose from the outside.
        """
        existing = self.store.find(scope, filters={"external_id": external_id}, limit=1)
        if existing:
            old = existing[0]
            same_content = old.get("title") == title and old.get("content") == content
            same_model = old.get("embedder") == self.embedder.name
            same_context = old.get("extra_context", "") == extra_context
            if same_content and same_model and same_context:
                return old, "unchanged"
            self.vectors.delete(_vector_repo(scope), old.get("chunk_ids", []))
            self.store.delete(scope, old["id"])
            doc = self.add(scope, title, content, tags=tags or old.get("tags"),
                           source=source, external_id=external_id, path=path,
                           lang=lang, extra_context=extra_context, metadata=metadata)
            return doc, "updated"
        doc = self.add(scope, title, content, tags=tags, source=source,
                       external_id=external_id, path=path, lang=lang,
                       extra_context=extra_context, metadata=metadata)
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
    def search_chunks(self, query: str, scopes: list[str] | None = None, k: int = 6,
                      candidates: int = 0, rerank: bool | None = None,
                      expand: int | None = None) -> list[dict]:
        """Chunk-level hybrid search + rerank. The precise entry point.

        Returns one row per *chunk*, not per document, because a long lesson can
        contain several independently relevant passages and collapsing them to a
        single "best hit" throws the others away. `search()` wraps this with the
        legacy one-row-per-entry shape.
        """
        if not (query or "").strip():
            return []
        target_scopes = scopes or list(SCOPES)
        for scope in target_scopes:
            if scope not in SCOPES:
                raise ValueError(f"unknown scope {scope!r}; allowed: {list(SCOPES)}")

        depth = max(candidates or int(self._opt("retrieval_candidates", 50)), k)
        # embed_query, not embed: asymmetric models (Gemini, Voyage) produce a
        # different and better vector for a query than for a document.
        qvec = self.embedder.embed_query([query])[0]

        raw: list[dict] = []
        for scope in target_scopes:
            repo = _vector_repo(scope)
            hits = (self.vectors.hybrid_query(repo, qvec, query, k=depth)
                    if self.hybrid_enabled else
                    self.vectors.query(repo, qvec, k=depth))
            for hit in hits:
                raw.append({"scope": scope, "chunk_id": hit.node_id,
                            "entry_id": hit.node_id.split("#", 1)[0],
                            "text": hit.text, "retrieval_score": hit.score,
                            "dense_rank": hit.dense_rank,
                            "lexical_rank": hit.lexical_rank,
                            "matched": hit.matched})
        if not raw:
            return []

        # Fuse across scopes on retrieval score, then rerank the merged pool —
        # reranking per scope and merging afterwards would compare scores the
        # reranker produced in different contexts.
        raw.sort(key=lambda r: r["retrieval_score"], reverse=True)
        raw = raw[:depth]

        docs: dict[tuple[str, str], dict] = {}
        for row in raw:
            key = (row["scope"], row["entry_id"])
            if key not in docs:
                docs[key] = self.store.get(row["scope"], row["entry_id"]) or {}
        rows = [r for r in raw if docs.get((r["scope"], r["entry_id"]))]
        if not rows:
            return []

        use_rerank = (self._opt("rerank_provider", "none") != "none"
                      if rerank is None else rerank)
        if use_rerank and len(rows) > 1:
            cands = [RerankCandidate(id=r["chunk_id"], text=r["text"],
                                     title=docs[(r["scope"], r["entry_id"])].get("title", ""),
                                     retrieval_score=r["retrieval_score"], payload=r)
                     for r in rows]
            ordered = []
            for res in self.reranker.rerank(query, cands, k=k):
                row = dict(res.payload)
                row["score"] = round(res.score, 4)
                row["rerank_score"] = round(res.score, 4)
                row["rerank_reason"] = res.reason
                row["reranked"] = res.reranked
                ordered.append(row)
        else:
            ordered = []
            for r in rows[:k]:
                row = dict(r)
                row["score"] = round(r["retrieval_score"], 4)
                row["reranked"] = False
                ordered.append(row)

        span = int(self._opt("retrieval_neighbor_expansion", 1)) if expand is None else expand
        out = []
        for row in ordered:
            doc = docs[(row["scope"], row["entry_id"])]
            meta = self._chunk_meta(doc, row["chunk_id"])
            body = self._chunk_body(doc, row["chunk_id"], span)
            out.append({
                "id": row["entry_id"], "chunk_id": row["chunk_id"],
                "scope": row["scope"], "title": doc.get("title", ""),
                "tags": doc.get("tags", []), "score": row["score"],
                "retrieval_score": round(row["retrieval_score"], 4),
                "rerank_score": row.get("rerank_score"),
                "rerank_reason": row.get("rerank_reason", ""),
                "reranked": row.get("reranked", False),
                "matched": row.get("matched", "dense"),
                "dense_rank": row.get("dense_rank", 0),
                "lexical_rank": row.get("lexical_rank", 0),
                "citation": meta.get("citation", ""),
                "section": " > ".join(meta.get("heading_path", []) or []),
                "chunk_index": meta.get("index", 0),
                "excerpt": body[:1200], "text": body,
                "path": doc.get("path", ""),
                "metadata": doc.get("metadata", {}),
                "source": doc.get("source", {})})
        return out

    def search(self, query: str, scopes: list[str] | None = None, k: int = 6) -> list[dict]:
        """Semantic search across scopes; one best hit per entry, best first.

        Kept for API/SDK compatibility (`recall`, `/api/knowledge/search`). It
        over-fetches chunks and then collapses to entries, so de-duplicating
        does not also shrink the result count.
        """
        chunks = self.search_chunks(query, scopes=scopes, k=k * 3)
        best: dict[str, dict] = {}
        for row in chunks:
            prev = best.get(row["id"])
            if prev is None or row["score"] > prev["score"]:
                best[row["id"]] = row
        return sorted(best.values(), key=lambda h: h["score"], reverse=True)[:k]

    def as_context(self, query: str, k: int = 4, max_chars: int = 6000) -> str:
        """Knowledge block for the chat prompt; empty string when nothing relevant.

        Chunk-level, with a citation on each block, so the model can attribute a
        claim to a specific lesson and section rather than to a whole document —
        which is what makes the `[KB:...]` citations in chat checkable.
        """
        parts, used = [], 0
        for h in self.search_chunks(query, k=k):
            where = h.get("citation") or h.get("section") or ""
            header = f"[KB:{h['scope']}:{h['title']}" + (f" § {where}" if where else "") + "]"
            block = f"{header}\n{h['text']}"
            if used + len(block) > max_chars:
                if not parts:                      # always return something usable
                    parts.append(block[:max_chars])
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    # ---- chunk helpers -------------------------------------------------------
    @staticmethod
    def _chunk_index(chunk_id: str) -> int:
        try:
            return int(chunk_id.split("#c", 1)[1])
        except (IndexError, ValueError):
            return -1

    def _chunk_meta(self, doc: dict, chunk_id: str) -> dict:
        idx = self._chunk_index(chunk_id)
        for meta in doc.get("chunks", []) or []:
            if meta.get("index") == idx:
                return meta
        return {}

    def _chunk_body(self, doc: dict, chunk_id: str, span: int) -> str:
        """The chunk's verbatim text, plus `span` neighbours on each side.

        Sliced out of the stored document by character offset rather than
        reassembled from the index, so what reaches the model is exactly what the
        source says — no contextual prefix leaking into quoted evidence, no
        overlap duplicated back. Falls back to the document head when offsets are
        missing (documents ingested before chunk metadata existed).
        """
        metas = doc.get("chunks") or []
        content = doc.get("content") or ""
        idx = self._chunk_index(chunk_id)
        if not metas or not content or idx < 0:
            return content[:4000]
        by_index = {m.get("index"): m for m in metas}
        if idx not in by_index:
            return content[:4000]
        lo, hi = max(0, idx - max(0, span)), min(len(metas) - 1, idx + max(0, span))
        starts = [by_index[i]["start_char"] for i in range(lo, hi + 1)
                  if i in by_index and "start_char" in by_index[i]]
        ends = [by_index[i]["end_char"] for i in range(lo, hi + 1)
                if i in by_index and "end_char" in by_index[i]]
        if not starts or not ends:
            return content[:4000]
        return content[min(starts):max(ends)].strip()

    # ---- maintenance ---------------------------------------------------------
    def reindex(self, scope: str = "") -> dict:
        """Re-chunk and re-embed every document in `scope` (or all scopes).

        The upgrade path. Existing rows keep the chunking and vectors they were
        built with, so without this a chunker or embedding-model change only
        improves documents ingested *after* it — and the index quietly holds a
        mix of both. Idempotent; the embedding cache makes a repeat run nearly
        free.
        """
        scopes = [scope] if scope else list(SCOPES)
        stats = {"scopes": scopes, "documents": 0, "chunks": 0, "failed": 0}
        for sc in scopes:
            if sc not in SCOPES:
                raise ValueError(f"unknown scope {sc!r}; allowed: {list(SCOPES)}")
            for doc in self.store.find(sc, limit=100_000):
                try:
                    stats["chunks"] += self._reindex_doc(sc, doc)
                    stats["documents"] += 1
                except Exception as exc:            # noqa: BLE001 — one bad doc must not stop it
                    log.warning("reindex failed for %s/%s: %s", sc, doc.get("id"), exc)
                    stats["failed"] += 1
        log.info("reindexed %d documents into %d chunks (%d failed)",
                 stats["documents"], stats["chunks"], stats["failed"])
        return stats

    def _reindex_doc(self, scope: str, doc: dict) -> int:
        content = doc.get("content") or ""
        if not content.strip():
            return 0
        title = doc.get("title", "")
        chunks = chunk_document(content, title=title, path=doc.get("path") or title,
                                lang=doc.get("lang", ""), config=self.chunk_config,
                                extra_context=doc.get("extra_context", ""))
        if not chunks:
            return 0
        self.vectors.delete(_vector_repo(scope), doc.get("chunk_ids", []))
        chunk_ids = [f"{doc['id']}#c{c.index}" for c in chunks]
        texts = [c.text for c in chunks]
        vecs = self.embedder.embed(texts)
        self.vectors.upsert(
            _vector_repo(scope),
            [(cid, t[:MAX_CHUNK_TEXT_STORED], v) for cid, t, v in zip(chunk_ids, texts, vecs)])
        updated = dict(doc)
        updated.update({"chunk_ids": chunk_ids, "chunks": [c.to_meta() for c in chunks],
                        "chunk_count": len(chunks), "embedder": self.embedder.name})
        self.store.put(scope, doc["id"], updated)
        return len(chunks)

    # ---- folder ingestion ------------------------------------------------------
    def ingest_folder(self, scope: str, folder: str, max_file_kb: int = 1024,
                      include_code: bool = False,
                      context_for: Any = None) -> dict:
        """Index every document under `folder` into the given scope.

        Args:
            include_code: also ingest source files, with language-aware
                chunking. Off by default so existing `ingest_docs` behaviour is
                unchanged.
            context_for: optional `callable(relative_path) -> (title,
                extra_context, tags, metadata)` letting a caller inject
                structure. This is how the curriculum ingester attaches phase
                and lesson info to every file without this module needing to
                know anything about curricula.
        """
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"not a directory: {folder}")
        wanted = DOC_EXTS | {".pdf"} | (CODE_DOC_EXTS if include_code else set())
        added, skipped, unchanged = [], [], 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")
                           and d not in ("node_modules", "__pycache__", "venv", ".venv",
                                         "dist", "build", "target", "site-packages")]
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                rel = str(full.relative_to(root))
                ext = full.suffix.lower()
                if ext not in wanted:
                    continue
                try:
                    if full.stat().st_size > max_file_kb * 1024:
                        skipped.append(rel)
                        continue
                except OSError:
                    skipped.append(rel)
                    continue
                text = self._read_document(full, ext)
                if text is None:
                    skipped.append(rel)
                    continue
                if not text.strip():
                    continue
                title, extra, tags, metadata = rel, "", ["ingested"], {}
                if context_for:
                    try:
                        title, extra, tags, metadata = context_for(rel)
                    except Exception as exc:        # noqa: BLE001
                        log.warning("context_for failed for %s: %s", rel, exc)
                _, outcome = self.upsert_external(
                    scope, f"file:{full}", title=title or rel, content=text,
                    tags=tags or ["ingested"],
                    source={"type": "file", "path": str(full), "relative_path": rel},
                    path=rel, extra_context=extra, metadata=metadata)
                if outcome == "unchanged":
                    unchanged += 1
                else:
                    added.append(rel)
        return {"scope": scope, "folder": str(root), "added": len(added),
                "unchanged": unchanged, "files": added[:100],
                "skipped": skipped[:20], "skipped_count": len(skipped)}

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
        try:
            return full.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            log.warning("unreadable file %s: %s", full, exc)
            return None
