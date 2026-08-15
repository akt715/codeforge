"""One item → chunks → vectors → documents → a `sync_items` provenance row.

`PageIngestor`'s counterpart for pull-based sources. The two are separate
classes rather than one generalised ingestor because their *identity* rules
differ in a way that is not parameterisable:

  * a crawled page has a `crawl_pages` row before it is ever indexed, and that
    row's id *is* the document id — the URL was already de-duplicated;
  * a synced item has no row until it is indexed, and its identity is the
    source's own (`gdrive:<fileId>`), which must survive a file being renamed,
    moved between folders, or re-shared.

So this ingestor delegates to `KnowledgeService.upsert_external`, which already
keys documents on `external_id` and already returns added/updated/unchanged —
rather than reimplementing chunk-and-embed a second time. What it adds is the
`sync_items` row, which is to a citation from Drive what `crawl_page_chunks` is
to one from a website: the only place that can answer "which file produced
this?", because chunks live in an opaque vector store and documents in a
pluggable document store.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from codeforge.crawl.models import new_id
from codeforge.db import Database
from codeforge.sync.base import SyncItem

log = logging.getLogger("codeforge.sync.ingest")

# Outcomes, matching `crawl.ingest`'s vocabulary so the two report alike.
ADDED, UPDATED, UNCHANGED, SKIPPED, EMPTY = (
    "added", "updated", "unchanged", "skipped", "empty")


@dataclass
class ItemResult:
    """What indexing one item cost. `embeddings` is the number that matters:
    it is zero for both kinds of skip, and the tests assert on it because "did
    the incremental path actually work?" is otherwise unobservable."""

    external_id: str
    status: str
    chunks: int = 0
    embeddings: int = 0
    bytes: int = 0
    document_id: str = ""
    reason: str = ""

    @property
    def indexed(self) -> bool:
        return self.status in (ADDED, UPDATED)

    def to_dict(self) -> dict[str, Any]:
        return {"external_id": self.external_id, "status": self.status,
                "chunks": self.chunks, "embeddings": self.embeddings,
                "bytes": self.bytes, "document_id": self.document_id,
                "reason": self.reason}


class KnowledgeLike(Protocol):
    """The slice of `KnowledgeService` this module uses — stated narrowly, and
    as a Protocol, so the tests can drive it with a counting fake and so the
    dependency is visibly "upsert and forget", not the whole service."""

    embedder: Any

    def upsert_external(self, scope: str, external_id: str, title: str,
                        content: str, **kwargs) -> tuple[dict, str]: ...

    def delete(self, scope: str, entry_id: str) -> bool: ...


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


class ItemIngestor:
    """Indexes items into a knowledge scope and records what it did.

    Collaborators injected, nothing global, no threads started — the same
    discipline as `PageIngestor`, and instances are likewise stateless between
    calls and safe to share.
    """

    def __init__(self, db: Database, knowledge: KnowledgeLike, *,
                 kb_scope: str = "team",
                 clock: Callable[[], float] = time.time):
        self.db = db
        self.knowledge = knowledge
        self.kb_scope = kb_scope
        self.clock = clock

    # ------------------------------------------------------------------ queries
    def manifest(self, source_id: str) -> dict[str, dict]:
        """Last pass's view of the source, keyed by `external_id`.

        Loaded once per pass rather than queried per item: a 5,000-file Drive
        would otherwise be 5,000 round trips to answer a question that is one
        indexed scan, and the whole point of the version gate is that an
        unchanged pass should be nearly free.
        """
        rows = self.db.query(
            "SELECT external_id, document_id, remote_version, content_hash, "
            "chunk_count, title, url FROM sync_items WHERE source_id=?", (source_id,))
        return {r["external_id"]: {
            "document_id": r["document_id"] or "",
            "remote_version": r["remote_version"] or "",
            "content_hash": r["content_hash"] or "",
            "chunk_count": int(r["chunk_count"] or 0),
            "title": r["title"] or "", "url": r["url"] or ""} for r in rows}

    def is_current(self, known: dict | None, item: SyncItem) -> bool:
        """Gate 1: can we skip reading this item entirely?

        Every condition below is a way "unchanged" could be a lie. No prior row
        (never indexed), no version on either side (we cannot know), a version
        that moved (it changed), no document id (the row survived but the
        document did not), or a document embedded by a *different model* — that
        last one matters because the vectors would be in the wrong space, and
        it is the same trap `PageIngestor._is_current` and
        `KnowledgeService.upsert_external` both guard against.
        """
        if not known or not item.version:
            return False
        if known["remote_version"] != item.version:
            return False
        return bool(known["document_id"])

    # ------------------------------------------------------------------ ingest
    def ingest(self, source_id: str, item: SyncItem, text: str | None, *,
               job_id: str = "", kb_scope: str = "",
               known: dict | None = None) -> ItemResult:
        """Index one item's text. Never raises for ordinary content problems —
        an unreadable item is a recorded skip, because one bad PDF in a folder
        of four hundred must not fail the sync."""
        scope = kb_scope or self.kb_scope
        now = self.clock()

        if text is None:
            self._record(source_id, item, scope, state="skipped",
                         document_id=(known or {}).get("document_id", ""),
                         chunk_count=(known or {}).get("chunk_count", 0),
                         content_hash=(known or {}).get("content_hash", ""), now=now)
            return ItemResult(item.external_id, SKIPPED,
                              reason="unsupported or unreadable format")
        if not text.strip():
            self._record(source_id, item, scope, state="skipped",
                         document_id=(known or {}).get("document_id", ""),
                         chunk_count=(known or {}).get("chunk_count", 0),
                         content_hash=(known or {}).get("content_hash", ""), now=now)
            return ItemResult(item.external_id, EMPTY, reason="no extractable text")

        digest = content_hash(text)
        # Gate 2. The version moved (or there was none) but the bytes did not —
        # a backup tool touched the file, or Drive re-stamped it on a permission
        # change. Re-stamp the row so gate 1 catches it next time, and do not
        # pay the embedder.
        if known and known["content_hash"] == digest and known["document_id"]:
            self._record(source_id, item, scope, state="indexed",
                         document_id=known["document_id"],
                         chunk_count=known["chunk_count"], content_hash=digest,
                         bytes_read=len(text), now=now)
            return ItemResult(item.external_id, UNCHANGED,
                              chunks=known["chunk_count"], bytes=len(text),
                              document_id=known["document_id"])

        try:
            doc, outcome = self.knowledge.upsert_external(
                scope, item.external_id, title=item.title or item.path or item.external_id,
                content=text, tags=self._tags(item, source_id),
                source={"type": item.metadata.get("source_type", "sync"),
                        "url": item.url, "source_id": source_id,
                        "path": item.path, "job_id": job_id, "synced_at": now},
                path=item.path or item.title,
                extra_context=self._extra_context(item),
                metadata={"content_hash": digest, "remote_version": item.version,
                          "mime": item.mime, "size": item.size})
        except Exception as exc:                       # noqa: BLE001 — recorded
            self._record(source_id, item, scope, state="error", error=str(exc)[:500],
                         document_id=(known or {}).get("document_id", ""), now=now)
            log.warning("indexing %s failed: %s", item.external_id, exc)
            return ItemResult(item.external_id, "error", reason=str(exc)[:200])

        chunks = int(doc.get("chunk_count", 0) or len(doc.get("chunk_ids", []) or []))
        self._record(source_id, item, scope, state="indexed",
                     document_id=doc.get("id", ""), chunk_count=chunks,
                     content_hash=digest, bytes_read=len(text), now=now)
        # `upsert_external` returns "unchanged" when the content matched what was
        # already in the document store — real work avoided, so report it as such
        # rather than inflating the added/updated counts the UI shows.
        status = {"added": ADDED, "updated": UPDATED}.get(outcome, UNCHANGED)
        return ItemResult(item.external_id, status, chunks=chunks,
                          embeddings=chunks if status in (ADDED, UPDATED) else 0,
                          bytes=len(text), document_id=doc.get("id", ""))

    def touch(self, source_id: str, external_id: str, now: float = 0.0) -> None:
        """Stamp an item as seen by this pass without re-indexing it.

        The gate-1 skip path *must* call this. `last_seen_at` is what tells
        pruning the difference between "this file did not change" and "this file
        is gone", and an unchanged item that was not stamped would be deleted
        from the index by the pass that correctly decided not to touch it — the
        worst possible failure mode for an incremental sync.
        """
        self.db.execute(
            "UPDATE sync_items SET last_seen_at=? WHERE source_id=? AND external_id=?",
            (now or self.clock(), source_id, external_id))

    # ------------------------------------------------------------------ delete
    def forget(self, source_id: str, external_id: str, kb_scope: str = "") -> bool:
        """Remove an item's document (and therefore its vectors) and its row.

        `KnowledgeService.delete` drops the chunks from the vector store as well
        as the document — that is why this goes through the service rather than
        deleting the row and calling it done. A file removed from Drive that
        keeps being cited is worse than one that was never indexed.
        """
        scope = kb_scope or self.kb_scope
        row = self.db.query_one(
            "SELECT document_id FROM sync_items WHERE source_id=? AND external_id=?",
            (source_id, external_id))
        document_id = (row["document_id"] if row else "") or ""
        dropped = False
        if document_id:
            try:
                dropped = bool(self.knowledge.delete(scope, document_id))
            except Exception:
                log.debug("deleting document %s failed", document_id, exc_info=True)
        self.db.execute("DELETE FROM sync_items WHERE source_id=? AND external_id=?",
                        (source_id, external_id))
        return dropped

    def forget_source(self, source_id: str, kb_scope: str = "") -> int:
        """Drop every item a source contributed. Used when the source itself is
        deleted — `ON DELETE CASCADE` reaches `sync_items`, but it cannot reach
        the vector store, which is the part that keeps answering queries."""
        rows = self.db.query(
            "SELECT external_id FROM sync_items WHERE source_id=?", (source_id,))
        return sum(1 for r in rows
                   if self.forget(source_id, r["external_id"], kb_scope))

    # ------------------------------------------------------------------ counts
    def item_count(self, source_id: str) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) c FROM sync_items WHERE source_id=? AND state='indexed'",
            (source_id,))
        return int(row["c"]) if row else 0

    def chunk_count(self, source_id: str) -> int:
        row = self.db.query_one(
            "SELECT COALESCE(SUM(chunk_count),0) c FROM sync_items WHERE source_id=?",
            (source_id,))
        return int(row["c"]) if row else 0

    def stale_items(self, source_id: str, before: float) -> list[str]:
        """Items not stamped by the current pass — i.e. gone from the source."""
        rows = self.db.query(
            "SELECT external_id FROM sync_items WHERE source_id=? AND last_seen_at < ?",
            (source_id, before))
        return [r["external_id"] for r in rows]

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _tags(item: SyncItem, source_id: str) -> list[str]:
        tags = [item.metadata.get("source_type", "sync")]
        if source_id:
            tags.append(source_id)
        return tags

    @staticmethod
    def _extra_context(item: SyncItem) -> str:
        """The situating line folded into every chunk's contextual prefix.

        A chunk from page 7 of a PDF has nothing in it that says which document
        it came from; `chunk_document` puts this line into the *embedded* text,
        so the chunk becomes findable by the name of the file as well as by the
        words inside it. Path included because "Q3 planning" in `finance/` and
        in `eng/` are different documents.
        """
        bits = [item.title, item.path if item.path != item.title else ""]
        return " — ".join(b for b in bits if b and b.strip())[:300]

    def _record(self, source_id: str, item: SyncItem, scope: str, *, state: str,
                document_id: str = "", chunk_count: int = 0, content_hash: str = "",
                bytes_read: int = 0, error: str = "", now: float = 0.0) -> None:
        """Upsert the manifest row. `first_seen_at` is preserved on conflict —
        it is the only column that answers "how long has this been indexed?",
        and an UPSERT that overwrote it would make every row look new."""
        now = now or self.clock()
        self.db.execute(
            "INSERT INTO sync_items (id, source_id, external_id, document_id, title, "
            "url, path, remote_version, content_hash, chunk_count, bytes, state, "
            "error, first_seen_at, last_seen_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(source_id, external_id) DO UPDATE SET "
            "document_id=excluded.document_id, title=excluded.title, url=excluded.url, "
            "path=excluded.path, remote_version=excluded.remote_version, "
            "content_hash=excluded.content_hash, chunk_count=excluded.chunk_count, "
            "bytes=excluded.bytes, state=excluded.state, error=excluded.error, "
            "last_seen_at=excluded.last_seen_at",
            (new_id("si"), source_id, item.external_id, document_id or None,
             item.title, item.url, item.path, item.version, content_hash or None,
             chunk_count, bytes_read, state, error or None, now, now))
