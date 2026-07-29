"""Page → searchable: chunk, embed, index, and record provenance.

This is the second half of a crawl. `worker.py` gets a page out of a website and
into `crawl_pages`; this module gets it out of `crawl_pages` and into the vector
store, where retrieval can actually find it.

**It owns no chunker and no embedder.** Both already exist and are used by every
other ingestion path in this codebase, so a crawled page is chunked by
`codeforge.vector.chunking.chunk_document` with the *same* `ChunkConfig` the
`KnowledgeService` was built with, and embedded by that service's
`EmbeddingModel`. A second implementation of either would mean a page found
through the crawler and the same page uploaded as a file would be split
differently and embedded into a subtly different space — the kind of divergence
that is invisible until someone asks why search results depend on how a document
got in. For the same reason chunks land in the same vector partition
(`kb:<scope>`) and the same `DocumentStore` collection that `KnowledgeService`
uses, so `search_chunks` retrieves them with no change at all.

What this module adds on top of that shared path is the two things a *crawl*
needs and a one-shot upload does not:

**Per-chunk provenance.** Every vector carries the `CHUNK_METADATA_FIELDS`
metadata dict from `vector/base.py` (chunk_id, page_id, source_id, source_url,
heading_path, section, tokens), and every chunk gets a row in
`crawl_page_chunks`. A retriever hands back an opaque chunk id; these two are
what turn it into "this claim came from https://… § Billing > Refunds", and
`crawl_page_chunks` is the only one of them that can be *queried* (the vector
metadata rides along with a hit, the table can be joined against `crawl_pages`).

**Incremental re-indexing.** The rule, in one line:

    a page is re-embedded when its content hash differs from the hash recorded
    in `crawl_page_chunks` at embed time, or when it was embedded by a different
    model — never otherwise.

So a weekly sync of a 10,000-page site whose 12 changed pages are the only real
work costs 12 pages' worth of embeddings, not 10,000. The hash lives in
`crawl_page_chunks.content_hash` rather than being recomputed from text because
that is what "the hash the current vectors were built from" means; comparing
against `crawl_pages.content_hash` alone would call a page unchanged whose
embedding never actually got written. The model check mirrors the guard in
`KnowledgeService.upsert_external`: switching embedders silently invalidates
every vector, and reporting "unchanged" afterwards leaves an index quietly mixing
two incompatible spaces.

Write ordering, and why it is what it is
----------------------------------------
Embed first, then delete the old chunks, then write the new ones. Embedding is
the only step that talks to the network and therefore the only one that
realistically fails; doing it first means a failure leaves the *previous*
generation of chunks intact and the page still marked as it was, so the page is
retryable at the queue level (the worker fails its lease with `retryable=True`)
and the index never passes through a state where the page has no chunks at all.
Deleting first would produce a page that is silently missing from search for as
long as the embedding provider is down.

Known limitations:
  * The delete + upsert + link-row write are three statements across two
    pluggable stores; a crash between them can leave vectors with no link row
    (unattributable but still retrievable) or link rows whose vectors are gone
    (a citation that resolves to nothing). Both are repaired by re-ingesting the
    page, which the next sync does anyway. Making it atomic would need a
    two-phase commit across a `VectorStore` and a `DocumentStore` that may be
    two different databases, which is not worth it at this size.
  * Content-hash dedupe is per page, not per body: two URLs serving identical
    text are embedded twice. `crawl_pages` has an index on
    `(source_id, content_hash)` so cross-URL dedupe can be added later without a
    migration; it is not here because collapsing them means deciding which URL
    gets cited, and that is a product question.
  * A page that chunks to nothing (an empty body, a page that was all
    boilerplate) is reported as `empty` and leaves any previous chunks in place.
    Deleting them would mean one bad fetch silently un-indexes a good page.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from codeforge.crawl.models import PageChunkLink, insert_sql
from codeforge.db import Database
from codeforge.knowledge import MAX_CHUNK_TEXT_STORED, _vector_repo
from codeforge.vector.chunking import ChunkConfig, chunk_document

log = logging.getLogger("codeforge.crawl.ingest")

#: Outcomes of `PageIngestor.ingest`, mirroring `upsert_external`'s vocabulary
#: so the two ingestion paths report the same words for the same events.
ADDED, UPDATED, UNCHANGED, EMPTY = "added", "updated", "unchanged", "empty"


class IngestError(RuntimeError):
    """Ingestion of one page failed.

    `retryable` is the whole point of the class: the worker reads it to decide
    between `CrawlQueue.fail(retryable=True)` — back to the frontier with
    backoff, which is right for a rate-limited or unreachable embedding provider
    — and `retryable=False`, which retires the URL. Getting this wrong in the
    permissive direction wastes a site's bandwidth; getting it wrong in the
    strict direction drops pages, so the default is to retry.
    """

    def __init__(self, message: str, *, retryable: bool = True,
                 page_id: str = "", cause: BaseException | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.page_id = page_id
        self.cause = cause


@dataclass
class IngestResult:
    """What one page cost and produced. `embeddings` is separate from `chunks`
    precisely so a test — and an operator watching a sync — can prove that an
    unchanged page cost zero embedding calls rather than merely producing the
    same number of chunks."""

    page_id: str
    status: str = UNCHANGED
    chunks: int = 0
    embeddings: int = 0
    deleted: int = 0
    document_id: str = ""
    chunk_ids: list[str] = field(default_factory=list)

    @property
    def indexed(self) -> bool:
        return self.status in (ADDED, UPDATED)

    def to_dict(self) -> dict[str, Any]:
        return {"page_id": self.page_id, "status": self.status,
                "chunks": self.chunks, "embeddings": self.embeddings,
                "deleted": self.deleted, "document_id": self.document_id}


# ---------------------------------------------------------------- collaborators

class EmbedderLike(Protocol):
    """The slice of `codeforge.vector.base.EmbeddingModel` this module uses."""

    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class VectorStoreLike(Protocol):
    """The slice of `VectorStore` this module uses. `upsert` is called with
    4-tuples `(node_id, text, vector, metadata)`; every backend runs them
    through `normalize_upsert_items`, so a store that predates chunk metadata
    still accepts them."""

    def upsert(self, repo_id: str, items: list) -> None: ...

    def delete(self, repo_id: str, node_ids: list[str]) -> None: ...


class DocumentStoreLike(Protocol):
    def put(self, collection: str, doc_id: str, doc: dict) -> dict: ...

    def get(self, collection: str, doc_id: str) -> dict | None: ...

    def delete(self, collection: str, doc_id: str) -> bool: ...


class KnowledgeLike(Protocol):
    """What `PageIngestor` needs from a `KnowledgeService`.

    Stated as a Protocol rather than importing the class so this module can be
    tested against a three-attribute fake, and so the dependency is visibly
    *narrow*: the crawler uses the knowledge service's stores and its embedder,
    and nothing else. `KnowledgeService` satisfies it structurally — there is no
    adapter and no registration step.
    """

    store: DocumentStoreLike
    vectors: VectorStoreLike
    embedder: EmbedderLike
    chunk_config: ChunkConfig


class PageIngestor:
    """Turns one extracted page into vectors, documents and provenance rows.

    Collaborators are injected; nothing here is a module-level singleton and
    nothing starts a thread:

      * `db` — the `Database` holding `crawl_page_chunks`;
      * `knowledge` — supplies the document store, vector store, embedder and
        chunk config (see `KnowledgeLike`);
      * `kb_scope` — which knowledge scope crawled pages land in, i.e. who can
        retrieve them. Per *source*, so an org-wide docs site and someone's
        personal bookmarks do not share visibility;
      * `clock` — time source, so `created_at` is deterministic in tests;
      * `max_chunk_text` — how much chunk text the vector store keeps for
        display, defaulted to the same constant `KnowledgeService` uses.

    Thread safety: instances are stateless between calls and safe to share
    across the worker pool. The stores underneath are the same ones the rest of
    the platform shares concurrently.
    """

    def __init__(self, db: Database, knowledge: KnowledgeLike, *,
                 kb_scope: str = "team", clock: Callable[[], float] = time.time,
                 max_chunk_text: int = MAX_CHUNK_TEXT_STORED,
                 chunk_config: ChunkConfig | None = None):
        self.db = db
        self.knowledge = knowledge
        self.kb_scope = kb_scope
        self.clock = clock
        self.max_chunk_text = max_chunk_text
        self._chunk_config = chunk_config

    # ------------------------------------------------------------- properties
    @property
    def embedder(self) -> EmbedderLike:
        return self.knowledge.embedder

    @property
    def vectors(self) -> VectorStoreLike:
        return self.knowledge.vectors

    @property
    def store(self) -> DocumentStoreLike:
        return self.knowledge.store

    @property
    def chunk_config(self) -> ChunkConfig:
        """The knowledge service's own chunk config unless one was injected —
        so crawled pages are split exactly like uploaded ones."""
        if self._chunk_config is not None:
            return self._chunk_config
        return getattr(self.knowledge, "chunk_config", None) or ChunkConfig()

    # ------------------------------------------------------------------ ingest
    def ingest(self, page: dict, *, job_id: str = "",
               kb_scope: str = "") -> IngestResult:
        """Index one page. Returns what it cost; raises `IngestError` on failure.

        `page` is a `crawl_pages` row (or anything dict-like with the same
        keys), which is what `Crawler.process` hands back. The row is the input
        rather than an `ExtractedPage` because by the time we get here the page
        has been persisted and given an id, and that id is what every chunk,
        vector and link row is keyed on — re-deriving it would be one more way
        for the two halves to disagree.
        """
        page_id = str(page.get("id") or "")
        if not page_id:
            raise IngestError("page row has no id", retryable=False)
        scope = kb_scope or self.kb_scope
        source_id = str(page.get("source_id") or "")
        url = str(page.get("url") or page.get("normalized_url") or "")
        content_hash = str(page.get("content_hash") or "")

        recorded = self._recorded_chunks(page_id)
        if self._is_current(recorded, content_hash, scope):
            log.debug("page %s unchanged (%s chunks kept)", page_id, len(recorded))
            return IngestResult(page_id=page_id, status=UNCHANGED,
                                chunks=len(recorded), embeddings=0,
                                document_id=recorded[0]["document_id"] if recorded else "",
                                chunk_ids=[r["chunk_id"] for r in recorded])

        text = self._page_text(page)
        title = str(page.get("title") or "") or url or page_id
        if not text.strip():
            log.debug("page %s produced no text; keeping %d existing chunk(s)",
                      page_id, len(recorded))
            return IngestResult(page_id=page_id, status=EMPTY, chunks=len(recorded))

        chunks = chunk_document(text, title=title, path=url or title,
                                lang="", config=self.chunk_config,
                                extra_context=self._extra_context(page))
        if not chunks:
            return IngestResult(page_id=page_id, status=EMPTY, chunks=len(recorded))

        # The document id *is* the page id, so a chunk id (`<doc>#c3`) names its
        # page without a lookup and a re-crawl of the same URL overwrites rather
        # than accumulating a second copy — `crawl_pages` already guarantees one
        # row per (source, normalized_url).
        document_id = page_id
        chunk_ids = [f"{document_id}#c{c.index}" for c in chunks]
        texts = [c.text for c in chunks]

        # One call for the whole page: `BatchedEmbedder` owns request batching,
        # its own rate limiter and the content-hash cache. Slicing the list here
        # would defeat all three and add a second, dumber pacing layer on top of
        # a good one.
        try:
            vectors = self.embedder.embed(texts)
        except Exception as exc:                    # noqa: BLE001 — classified below
            raise IngestError(f"embedding failed for page {page_id}: {exc}",
                              retryable=True, page_id=page_id, cause=exc) from exc
        if len(vectors) != len(texts):
            raise IngestError(
                f"embedder returned {len(vectors)} vectors for {len(texts)} chunks "
                f"on page {page_id}", retryable=True, page_id=page_id)

        # Everything above this line is reversible; everything below replaces the
        # page's index entry. Old chunks go first so a page that shrank from 9
        # chunks to 4 does not leave 5 orphans behind that still retrieve.
        deleted = self._forget(page_id, scope, recorded)

        repo = _vector_repo(scope)
        self.vectors.upsert(repo, [
            (cid, txt[:self.max_chunk_text], vec,
             self._chunk_metadata(cid, page_id, source_id, url, chunk))
            for cid, txt, vec, chunk in zip(chunk_ids, texts, vectors, chunks)])

        doc = self.store.put(scope, document_id, {
            "id": document_id, "scope": scope, "title": title, "content": text,
            "tags": ["crawl", source_id] if source_id else ["crawl"],
            "source": {"type": "crawl", "url": url, "source_id": source_id,
                       "page_id": page_id, "job_id": job_id,
                       "crawled_at": page.get("fetched_at") or self.clock()},
            "chunk_ids": chunk_ids, "external_id": self.external_id(source_id, page),
            "path": url, "lang": "", "extra_context": self._extra_context(page),
            "metadata": {"content_hash": content_hash,
                         "http_status": page.get("http_status"),
                         "canonical_url": page.get("canonical_url") or ""},
            "chunks": [c.to_meta() for c in chunks],
            "chunk_count": len(chunks), "embedder": self.embedder.name})

        self._record_chunks(chunk_ids, page_id, source_id, job_id, doc.get("id", document_id),
                            scope, content_hash)
        status = UPDATED if recorded else ADDED
        log.debug("page %s %s: %d chunk(s), %d deleted", page_id, status,
                  len(chunk_ids), deleted)
        return IngestResult(page_id=page_id, status=status, chunks=len(chunk_ids),
                            embeddings=len(texts), deleted=deleted,
                            document_id=document_id, chunk_ids=chunk_ids)

    # ------------------------------------------------------------------ delete
    def forget_page(self, page_id: str, kb_scope: str = "") -> int:
        """Remove a page's chunks from the vector store, the document store and
        `crawl_page_chunks`. Returns the number of chunks dropped.

        Used when a page 404s on a re-crawl: leaving its chunks indexed means the
        assistant keeps citing a page that no longer exists, which is worse than
        having never indexed it.
        """
        scope = kb_scope or self.kb_scope
        recorded = self._recorded_chunks(page_id)
        dropped = self._forget(page_id, scope, recorded)
        if recorded:
            self.store.delete(scope, recorded[0]["document_id"] or page_id)
        return dropped

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def external_id(source_id: str, page: dict) -> str:
        """Stable cross-sync identity for a page: the source it belongs to plus
        its normalized URL. Not the page id — that is a uuid, so keying on it
        would make a document that was deleted and re-crawled look brand new."""
        url = str(page.get("normalized_url") or page.get("url") or page.get("id") or "")
        return f"crawl:{source_id}:{url}" if source_id else f"crawl:{url}"

    def _chunk_metadata(self, chunk_id: str, page_id: str, source_id: str,
                        url: str, chunk) -> dict[str, Any]:
        """The `CHUNK_METADATA_FIELDS` payload for one chunk.

        `section` duplicates `heading_path` as a pre-joined string on purpose:
        `vector/base.py` documents both because backends that store metadata as
        flat columns cannot hold a list, and a hit that has to decode JSON to
        show a breadcrumb usually ends up showing nothing.
        """
        heading_path = list(getattr(chunk, "heading_path", []) or [])
        return {"chunk_id": chunk_id, "page_id": page_id, "source_id": source_id,
                "source_url": url, "heading_path": heading_path,
                "section": " > ".join(h for h in heading_path if h),
                "tokens": int(getattr(chunk, "tokens", 0) or 0)}

    @staticmethod
    def _page_text(page: dict) -> str:
        """The text to index. Markdown from the extractor when there is any —
        it keeps headings, which is what the chunker navigates by — falling back
        to whatever plain text the row carries."""
        return str(page.get("markdown") or page.get("text") or "")

    @staticmethod
    def _extra_context(page: dict) -> str:
        """Situating line folded into every chunk's contextual prefix.

        The page title and its description: a chunk from the middle of a support
        article otherwise has nothing in it that says which article it is, and
        `chunk_document` puts this line in the embedded text, so it makes the
        chunk findable by the words on the page it came from rather than only by
        the words in the chunk.
        """
        bits = [str(page.get("title") or ""), str(page.get("description") or "")]
        return " — ".join(b for b in bits if b.strip())[:300]

    def _recorded_chunks(self, page_id: str) -> list[dict]:
        rows = self.db.query(
            "SELECT chunk_id, document_id, content_hash, chunk_index "
            "FROM crawl_page_chunks WHERE page_id=? ORDER BY chunk_index",
            (page_id,))
        return [{"chunk_id": r["chunk_id"], "document_id": r["document_id"] or "",
                 "content_hash": r["content_hash"] or "",
                 "chunk_index": r["chunk_index"] or 0} for r in rows]

    def _is_current(self, recorded: list[dict], content_hash: str, scope: str) -> bool:
        """The incremental-reindex decision, in one place.

        Every condition here is a way an "unchanged" answer can be a lie:
        no recorded chunks (nothing was ever embedded), no hash on either side
        (we cannot know), a hash that moved (the page changed), or a document
        embedded by a different model (the vectors are in the wrong space). Only
        when none of them holds is skipping the embedding safe.
        """
        if not recorded or not content_hash:
            return False
        if any(r["content_hash"] != content_hash for r in recorded):
            return False
        document_id = recorded[0]["document_id"]
        if not document_id:
            return False
        doc = self.store.get(scope, document_id)
        if not doc:
            # Link rows survived but the document did not — the chunk text and
            # neighbour expansion are gone, so this page is not really indexed.
            return False
        return doc.get("embedder") == self.embedder.name

    def _forget(self, page_id: str, scope: str, recorded: list[dict]) -> int:
        """Drop a page's existing chunks from the vector store and the link
        table. Vector store first: a failure there leaves rows that let a later
        run retry the delete, whereas dropping the rows first would lose the
        only record of which vectors to remove."""
        if not recorded:
            return 0
        ids = [r["chunk_id"] for r in recorded]
        self.vectors.delete(_vector_repo(scope), ids)
        self.db.execute("DELETE FROM crawl_page_chunks WHERE page_id=?", (page_id,))
        return len(ids)

    def _record_chunks(self, chunk_ids: list[str], page_id: str, source_id: str,
                       job_id: str, document_id: str, scope: str,
                       content_hash: str) -> None:
        now = self.clock()
        self.db.executemany(
            insert_sql("crawl_page_chunks", PageChunkLink.COLUMNS, "OR REPLACE"),
            [PageChunkLink(chunk_id=cid, page_id=page_id, source_id=source_id,
                           job_id=job_id, document_id=document_id, kb_scope=scope,
                           chunk_index=index, content_hash=content_hash,
                           created_at=now).to_row()
             for index, cid in enumerate(chunk_ids)])

    # ------------------------------------------------------------------ counts
    def chunk_count(self, source_id: str) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) c FROM crawl_page_chunks WHERE source_id=?", (source_id,))
        return int(row["c"]) if row else 0

    def page_count(self, source_id: str) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) c FROM crawl_pages WHERE source_id=?", (source_id,))
        return int(row["c"]) if row else 0
