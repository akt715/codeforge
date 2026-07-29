"""PageIngestor: the incremental re-index rule, and the no-orphans guarantee.

The chunker and the embedder are the real ones (`chunk_document`, and the
platform's `LocalHashEmbedder` behind a counting wrapper) — the point of this
component is that it *reuses* them, so faking them out would test a different
module than the one that ships. The two stores are fakes because what matters
here is exactly which ids were written and deleted, in which order, and a real
store makes that harder to see rather than easier.
"""

from __future__ import annotations

import pytest

from codeforge.crawl.ingest import (ADDED, EMPTY, UNCHANGED, UPDATED,
                                    IngestError, PageIngestor)
from codeforge.crawl.jobs import SourceService
from codeforge.crawl.models import CrawlPage, insert_sql, new_id
from codeforge.db import Database
from codeforge.vector.base import CHUNK_METADATA_FIELDS, normalize_upsert_items
from codeforge.vector.chunking import ChunkConfig
from codeforge.vector.embeddings import LocalHashEmbedder


class FakeClock:
    def __init__(self, now: float = 1_700_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


class CountingEmbedder:
    """The real local embedder, wrapped so a test can prove how many texts were
    embedded — "unchanged costs zero embeddings" is a claim about *calls*, not
    about chunk counts, and only a counter can check it."""

    def __init__(self, name: str = "", fail: bool = False):
        self._inner = LocalHashEmbedder(dim=64)
        self.name = name or self._inner.name
        self.dim = self._inner.dim
        self.calls = 0
        self.texts = 0
        self.fail = fail

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.texts += len(texts)
        if self.fail:
            raise RuntimeError("embedding provider unreachable")
        return self._inner.embed(texts)


class FakeVectorStore:
    def __init__(self):
        self.items: dict[str, dict] = {}         # repo -> {node_id: (text, meta)}
        self.deleted: list[tuple[str, list[str]]] = []

    def upsert(self, repo_id: str, items: list) -> None:
        bucket = self.items.setdefault(repo_id, {})
        for nid, text, vec, meta in normalize_upsert_items(items):
            bucket[nid] = {"text": text, "vector": vec, "metadata": meta}

    def delete(self, repo_id: str, node_ids: list[str]) -> None:
        self.deleted.append((repo_id, list(node_ids)))
        bucket = self.items.setdefault(repo_id, {})
        for nid in node_ids:
            bucket.pop(nid, None)

    def ids(self, repo_id: str = "kb:team") -> set[str]:
        return set(self.items.get(repo_id, {}))


class FakeDocStore:
    def __init__(self):
        self.docs: dict[tuple[str, str], dict] = {}

    def put(self, collection: str, doc_id: str, doc: dict) -> dict:
        stored = {**doc, "id": doc_id}
        self.docs[(collection, doc_id)] = stored
        return stored

    def get(self, collection: str, doc_id: str):
        return self.docs.get((collection, doc_id))

    def delete(self, collection: str, doc_id: str) -> bool:
        return self.docs.pop((collection, doc_id), None) is not None


class FakeKnowledge:
    """Structurally a `KnowledgeService` as far as `PageIngestor` is concerned."""

    def __init__(self, embedder=None):
        self.store = FakeDocStore()
        self.vectors = FakeVectorStore()
        self.embedder = embedder or CountingEmbedder()
        self.chunk_config = ChunkConfig(target_tokens=60, max_tokens=120,
                                        min_tokens=10, overlap_tokens=8)


# ------------------------------------------------------------------- fixtures

@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def db(tmp_path) -> Database:
    return Database(tmp_path / "crawl.db")


@pytest.fixture
def source_id(db, clock) -> str:
    return SourceService(db, clock=clock).create(
        "website", "Docs", root_url="https://docs.example.com").id


@pytest.fixture
def knowledge() -> FakeKnowledge:
    return FakeKnowledge()


@pytest.fixture
def ingestor(db, knowledge, clock) -> PageIngestor:
    return PageIngestor(db, knowledge, kb_scope="team", clock=clock)


LONG = ("\n\n".join(f"Paragraph {i} about refunds, billing and invoices, which "
                    f"is long enough to matter for chunk packing." for i in range(12)))


def write_page(db, source_id: str, clock, *, url: str = "https://docs.example.com/a",
               body: str = "", content_hash: str = "h1", title: str = "Refunds",
               page_id: str = "") -> dict:
    """Persist a `crawl_pages` row and hand back the dict shape `Crawler.process`
    produces.

    A re-crawl of the same page *updates* its row. It must never be an
    `INSERT OR REPLACE`: REPLACE deletes the old row first, and
    `crawl_page_chunks.page_id ON DELETE CASCADE` would take the page's entire
    chunk provenance with it — which would make every re-crawl look like a
    brand-new page and silently orphan the vectors it used to own.
    """
    page = CrawlPage(id=page_id or new_id("pg"), source_id=source_id, url=url,
                     normalized_url=url, http_status=200, content_type="text/html",
                     content_hash=content_hash, title=title,
                     description="How refunds work",
                     markdown=body or f"# {title}\n\n{LONG}",
                     word_count=200, bytes_fetched=4096, fetched_at=clock(),
                     created_at=clock(), updated_at=clock())
    if db.query_one("SELECT id FROM crawl_pages WHERE id=?", (page.id,)):
        db.execute("UPDATE crawl_pages SET content_hash=?, markdown=?, title=?, "
                   "updated_at=? WHERE id=?",
                   (page.content_hash, page.markdown, page.title, clock(), page.id))
    else:
        db.execute(insert_sql("crawl_pages", CrawlPage.COLUMNS), page.to_row())
    row = dict(zip(CrawlPage.COLUMNS, page.to_row()))
    row["markdown"] = page.markdown
    return row


def links(db, page_id: str) -> list[dict]:
    return [dict(r) for r in db.query(
        "SELECT * FROM crawl_page_chunks WHERE page_id=? ORDER BY chunk_index",
        (page_id,))]


# ------------------------------------------------------------------ the tests

def test_a_new_page_is_chunked_embedded_indexed_and_linked(
        db, ingestor, knowledge, source_id, clock):
    page = write_page(db, source_id, clock)
    result = ingestor.ingest(page, job_id="job1")

    assert result.status == ADDED
    assert result.chunks > 1
    assert result.embeddings == result.chunks

    # …in the vector store, under the same partition `KnowledgeService` uses,
    assert knowledge.vectors.ids("kb:team") == set(result.chunk_ids)
    # …in the document store, so neighbour expansion and citations work,
    doc = knowledge.store.get("team", page["id"])
    assert doc["chunk_count"] == result.chunks
    assert doc["embedder"] == knowledge.embedder.name
    # …and in crawl_page_chunks, which is the only queryable provenance.
    rows = links(db, page["id"])
    assert [r["chunk_id"] for r in rows] == result.chunk_ids
    assert {r["content_hash"] for r in rows} == {"h1"}
    assert {r["source_id"] for r in rows} == {source_id}
    assert {r["job_id"] for r in rows} == {"job1"}


def test_every_chunk_carries_the_documented_metadata_fields(
        db, ingestor, knowledge, source_id, clock):
    page = write_page(db, source_id, clock)
    result = ingestor.ingest(page)

    for chunk_id in result.chunk_ids:
        meta = knowledge.vectors.items["kb:team"][chunk_id]["metadata"]
        assert set(meta) == set(CHUNK_METADATA_FIELDS)
        assert meta["chunk_id"] == chunk_id
        assert meta["page_id"] == page["id"]
        assert meta["source_id"] == source_id
        assert meta["source_url"] == page["url"]
        assert isinstance(meta["heading_path"], list)
        assert meta["section"] == " > ".join(meta["heading_path"])
        assert meta["tokens"] > 0


def test_an_unchanged_page_costs_zero_embeddings(db, ingestor, knowledge,
                                                 source_id, clock):
    """The whole economics of a weekly sync: re-ingesting a page whose content
    hash has not moved must not touch the embedder at all."""
    page = write_page(db, source_id, clock)
    first = ingestor.ingest(page)
    embedded_after_first = knowledge.embedder.texts
    upserted = dict(knowledge.vectors.items["kb:team"])

    second = ingestor.ingest(page)

    assert second.status == UNCHANGED
    assert second.embeddings == 0
    assert second.chunks == first.chunks
    assert knowledge.embedder.texts == embedded_after_first, "no re-embedding"
    assert knowledge.vectors.items["kb:team"] == upserted, "no re-writing"
    assert knowledge.vectors.deleted == [], "and nothing deleted"


def test_a_changed_page_replaces_its_chunks_with_no_orphans(
        db, ingestor, knowledge, source_id, clock):
    """A page that shrinks must not leave its old chunks retrievable — that is
    how a knowledge base ends up citing a paragraph that was deleted months
    ago."""
    page = write_page(db, source_id, clock)
    first = ingestor.ingest(page)
    assert first.chunks >= 3

    shorter = write_page(db, source_id, clock, page_id=page["id"],
                         body="# Refunds\n\nRefunds now take three days.",
                         content_hash="h2")
    second = ingestor.ingest(shorter)

    assert second.status == UPDATED
    assert second.embeddings == second.chunks
    assert second.deleted == first.chunks

    live = knowledge.vectors.ids("kb:team")
    assert live == set(second.chunk_ids)
    assert not (live & (set(first.chunk_ids) - set(second.chunk_ids))), "no orphans"
    rows = links(db, page["id"])
    assert [r["chunk_id"] for r in rows] == second.chunk_ids, "no duplicates"
    assert {r["content_hash"] for r in rows} == {"h2"}


def test_a_re_embedded_page_does_not_accumulate_link_rows(
        db, ingestor, source_id, clock):
    page = write_page(db, source_id, clock)
    ingestor.ingest(page)
    for h in ("h2", "h3", "h4"):
        ingestor.ingest(write_page(db, source_id, clock, page_id=page["id"],
                                   body=f"# Refunds\n\nrevision {h}\n\n{LONG}",
                                   content_hash=h))
    rows = links(db, page["id"])
    assert len(rows) == len({r["chunk_id"] for r in rows})
    assert {r["content_hash"] for r in rows} == {"h4"}


def test_switching_embedder_invalidates_an_otherwise_unchanged_page(
        db, knowledge, source_id, clock):
    """Same hash, different model: the stored vectors are in the wrong space, so
    reporting 'unchanged' would leave the index quietly mixing two of them."""
    ingestor = PageIngestor(db, knowledge, clock=clock)
    page = write_page(db, source_id, clock)
    ingestor.ingest(page)

    knowledge.embedder = CountingEmbedder(name="a-different-model")
    again = ingestor.ingest(page)

    assert again.status == UPDATED
    assert again.embeddings == again.chunks


def test_a_missing_document_invalidates_the_unchanged_shortcut(
        db, ingestor, knowledge, source_id, clock):
    """Link rows can outlive their document (a crash between the two writes).
    The page is not really indexed then, so it must be rebuilt rather than
    reported as current."""
    page = write_page(db, source_id, clock)
    ingestor.ingest(page)
    knowledge.store.delete("team", page["id"])

    assert ingestor.ingest(page).status == UPDATED


def test_a_page_with_no_recorded_hash_is_always_re_embedded(
        db, ingestor, source_id, clock):
    page = write_page(db, source_id, clock, content_hash="")
    first = ingestor.ingest(page)
    second = ingestor.ingest(page)
    assert first.status == ADDED and second.status == UPDATED
    assert second.embeddings > 0


def test_embedding_failure_is_retryable_and_leaves_the_old_index_intact(
        db, knowledge, source_id, clock):
    """Embed-then-delete, not delete-then-embed: a provider outage must not
    un-index a page that was perfectly good a minute ago."""
    ingestor = PageIngestor(db, knowledge, clock=clock)
    page = write_page(db, source_id, clock)
    first = ingestor.ingest(page)

    knowledge.embedder = CountingEmbedder(fail=True)
    changed = write_page(db, source_id, clock, page_id=page["id"],
                         body=f"# Refunds\n\nnew text\n\n{LONG}", content_hash="h2")

    with pytest.raises(IngestError) as excinfo:
        ingestor.ingest(changed)

    assert excinfo.value.retryable is True
    assert excinfo.value.page_id == page["id"]
    assert knowledge.vectors.ids("kb:team") == set(first.chunk_ids), \
        "the previous generation of chunks survives the failure"
    assert [r["chunk_id"] for r in links(db, page["id"])] == first.chunk_ids


def test_a_short_vector_batch_is_a_retryable_failure(db, knowledge, source_id, clock):
    """A provider that silently returns fewer vectors than inputs would
    otherwise attach the wrong vector to every chunk after the gap."""
    class ShortEmbedder(CountingEmbedder):
        def embed(self, texts):
            return super().embed(texts)[:-1]

    knowledge.embedder = ShortEmbedder()
    ingestor = PageIngestor(db, knowledge, clock=clock)
    with pytest.raises(IngestError) as excinfo:
        ingestor.ingest(write_page(db, source_id, clock))
    assert excinfo.value.retryable is True


def test_a_page_with_no_id_is_not_retryable(db, ingestor, source_id, clock):
    page = write_page(db, source_id, clock)
    page["id"] = ""
    with pytest.raises(IngestError) as excinfo:
        ingestor.ingest(page)
    assert excinfo.value.retryable is False


def test_an_empty_page_keeps_whatever_was_already_indexed(
        db, ingestor, knowledge, source_id, clock):
    page = write_page(db, source_id, clock)
    first = ingestor.ingest(page)

    blank = write_page(db, source_id, clock, page_id=page["id"], body="   ",
                       content_hash="h2")
    result = ingestor.ingest(blank)

    assert result.status == EMPTY
    assert result.embeddings == 0
    assert knowledge.vectors.ids("kb:team") == set(first.chunk_ids), \
        "one bad fetch must not silently un-index a good page"


def test_forget_page_removes_vectors_document_and_links(
        db, ingestor, knowledge, source_id, clock):
    page = write_page(db, source_id, clock)
    result = ingestor.ingest(page)

    dropped = ingestor.forget_page(page["id"])

    assert dropped == result.chunks
    assert knowledge.vectors.ids("kb:team") == set()
    assert knowledge.store.get("team", page["id"]) is None
    assert links(db, page["id"]) == []


def test_two_pages_of_one_source_do_not_collide(db, ingestor, source_id, clock):
    a = ingestor.ingest(write_page(db, source_id, clock, url="https://d/a"))
    b = ingestor.ingest(write_page(db, source_id, clock, url="https://d/b"))
    assert not set(a.chunk_ids) & set(b.chunk_ids)
    assert ingestor.chunk_count(source_id) == a.chunks + b.chunks
    assert ingestor.page_count(source_id) == 2


def test_scope_decides_which_vector_partition_a_page_lands_in(
        db, knowledge, source_id, clock):
    """Crawled pages are retrievable through `KnowledgeService.search_chunks`
    only because they land in the same `kb:<scope>` partition it reads."""
    ingestor = PageIngestor(db, knowledge, kb_scope="org", clock=clock)
    result = ingestor.ingest(write_page(db, source_id, clock))
    assert knowledge.vectors.ids("kb:org") == set(result.chunk_ids)
    assert knowledge.vectors.ids("kb:team") == set()
    assert links(db, result.page_id)[0]["kb_scope"] == "org"


def test_external_id_is_stable_across_re_crawls():
    """Keyed on the normalized URL, never on the page id: a page deleted and
    re-crawled gets a fresh uuid, and keying on that would make it look like a
    brand-new document to every downstream consumer."""
    url = "https://docs.example.com/a"
    before = {"id": "pg-old", "normalized_url": url}
    after = {"id": "pg-new", "normalized_url": url}
    assert PageIngestor.external_id("src1", before) == \
        PageIngestor.external_id("src1", after) == f"crawl:src1:{url}"
    assert PageIngestor.external_id("src2", after) != \
        PageIngestor.external_id("src1", after)


def test_chunking_uses_the_knowledge_services_own_config(db, knowledge, source_id,
                                                         clock):
    """Not a second chunker: a crawled page must be split exactly like the same
    text uploaded as a file, or search quality depends on which door it came
    through."""
    from codeforge.vector.chunking import chunk_document

    ingestor = PageIngestor(db, knowledge, clock=clock)
    page = write_page(db, source_id, clock)
    result = ingestor.ingest(page)

    expected = chunk_document(page["markdown"], title=page["title"],
                              path=page["url"], config=knowledge.chunk_config,
                              extra_context=PageIngestor._extra_context(page))
    assert result.chunks == len(expected)
