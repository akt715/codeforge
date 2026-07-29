"""WorkerPool: partitioning, control points, error isolation, memory ceiling.

Everything runs against a real `CrawlQueue` and a real `JobService` on a temp
DB — the interesting behaviour here is precisely the interaction between a
leaseholder and those two, so faking them would test nothing. The *crawler* is a
fake, because these tests are about the pool's contract with it rather than about
HTML; `test_the_real_crawlers_outcome_satisfies_the_pools_contract` is what keeps
that fake honest about the seam it stands in for.

Nothing sleeps: the clock and `sleep` are injected.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import pytest

from codeforge.crawl.jobs import JobService, SourceService
from codeforge.crawl.models import (CANCELLED, DONE, FAILED, PAUSED, QUEUED,
                                    RUNNING, SKIPPED, CrawlPage, QueueItem,
                                    new_id)
from codeforge.crawl.queue import CrawlQueue
from codeforge.crawl.worker import (CANCELLED_OUT, DEFERRED, DRAINED,
                                    PAUSED_OUT, WorkerPool)
from codeforge.db import Database


class FakeClock:
    def __init__(self, now: float = 1_700_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def tick(self, seconds: float) -> float:
        self.now += seconds
        return self.now


@dataclass
class FakeOutcome:
    """Structurally what `Crawler.process` returns — same field names, same
    meanings, including the `error`/`retryable` pair a fetch failure rides on
    and the `discovered` *count* (the crawler enqueues links itself)."""

    page: dict | None = None
    discovered: int = 0
    skipped_reason: str = ""
    unchanged: bool = False
    error: str = ""
    retryable: bool = False
    status: int = 0
    bytes_fetched: int = 0


class FakeCrawler:
    """Seeds a fixed URL list and builds a `crawl_pages` row per leased URL.

    Faithful to the real division of labour: it *builds* the row and never
    writes it (the pool does), and it enqueues discovered links itself, handing
    back only a count. Instrumented rather than clever — it records every URL it
    was handed, so "exactly once" is checkable, and per-URL hooks let a test make
    one page raise, skip, fail its fetch, come back unchanged, or discover links.
    """

    def __init__(self, db: Database, source_id: str, urls: list[str],
                 clock: FakeClock):
        self.db = db
        self.source_id = source_id
        self.urls = urls
        self.clock = clock
        self.queue = CrawlQueue(db, clock=clock)
        self.processed: list[str] = []
        self.raises: dict[str, Exception] = {}
        self.skips: dict[str, str] = {}
        self.errors: dict[str, tuple[str, bool]] = {}   # url -> (message, retryable)
        self.unchanged: set[str] = set()
        self.discoveries: dict[str, list[str]] = {}
        self.on_process = None          # callable(item) -> None, for probes
        self._lock = threading.Lock()

    def seed(self, job_id: str) -> int:
        return len(self.queue.enqueue(job_id, self.source_id, self.urls))

    def process(self, leased: QueueItem) -> FakeOutcome:
        with self._lock:
            self.processed.append(leased.url)
        if self.on_process is not None:
            self.on_process(leased)
        if leased.url in self.raises:
            raise self.raises[leased.url]

        # Links are filtered and enqueued by the crawler, transactionally; the
        # pool is told only how many.
        discovered = len(self.queue.enqueue(
            leased.job_id, self.source_id, self.discoveries.get(leased.url, []),
            depth=leased.depth + 1, discovered_from=leased.url))

        if leased.url in self.errors:
            message, retryable = self.errors[leased.url]
            return FakeOutcome(discovered=discovered, skipped_reason=message,
                               error=message, retryable=retryable, status=503)
        if leased.url in self.skips:
            return FakeOutcome(skipped_reason=self.skips[leased.url],
                               discovered=discovered)
        return FakeOutcome(page=self._row(leased), discovered=discovered,
                           unchanged=leased.url in self.unchanged,
                           status=200, bytes_fetched=1024)

    def _row(self, item: QueueItem) -> dict:
        """A `crawl_pages` row, unwritten, with a *fresh* id every time — which
        is what the real `Crawler._page_row` does, and precisely why
        `CrawlPageWriter` has to resolve the id before writing."""
        now = self.clock()
        page = CrawlPage(id=new_id("pg_"), source_id=self.source_id, url=item.url,
                         normalized_url=item.normalized_url, depth=item.depth,
                         http_status=200, content_type="text/html",
                         content_hash=f"h-{item.normalized_url}",
                         title=item.url, markdown=f"# {item.url}\n\nbody",
                         word_count=2, bytes_fetched=1024, fetched_at=now,
                         created_at=now, updated_at=now)
        return {**dict(zip(CrawlPage.COLUMNS, page.to_row())),
                "id": page.id, "markdown": page.markdown}


class FakeIngestor:
    """Counts calls and reports a fixed chunk count."""

    def __init__(self, chunks: int = 3, raises: Exception | None = None):
        self.chunks = chunks
        self.raises = raises
        self.calls: list[str] = []
        self.embedder = type("E", (), {"name": "fake-embedder"})()

    def ingest(self, page: dict, *, job_id: str = ""):
        self.calls.append(page["id"])
        if self.raises is not None:
            raise self.raises
        return type("R", (), {"chunks": self.chunks, "embeddings": self.chunks,
                              "status": "added"})()


# ------------------------------------------------------------------- fixtures

@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def db(tmp_path) -> Database:
    return Database(tmp_path / "crawl.db")


@pytest.fixture
def sources(db, clock) -> SourceService:
    return SourceService(db, clock=clock)


@pytest.fixture
def jobs(db, clock) -> JobService:
    return JobService(db, clock=clock, stale_after_seconds=60.0)


@pytest.fixture
def queue(db, clock) -> CrawlQueue:
    return CrawlQueue(db, clock=clock, lease_seconds=30.0, max_attempts=3)


@pytest.fixture
def source_id(sources) -> str:
    return sources.create("website", "Docs", root_url="https://docs.example.com").id


def urls(n: int, prefix: str = "https://docs.example.com/p") -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


def make(db, jobs, queue, source_id, clock, page_urls, *, workers=1,
         lease_batch=4, ingestor=None, max_idle_polls=2):
    crawler = FakeCrawler(db, source_id, page_urls, clock)
    job = jobs.create(source_id, kind="crawl")
    crawler.seed(job.id)
    jobs.start(job.id, worker_id="test")
    pool = WorkerPool(queue, jobs, crawler, ingestor, workers=workers,
                      lease_batch=lease_batch, clock=clock, sleep=lambda _s: None,
                      heartbeat_interval=0.0, idle_sleep=0.0,
                      max_idle_polls=max_idle_polls)
    return crawler, job, pool


# ------------------------------------------------------------------ the tests

def test_frontier_is_partitioned_exactly_once_across_workers(
        db, jobs, queue, source_id, clock):
    """Four workers, twelve URLs: every URL is fetched once and only once.

    This is the property the whole lease design exists for — a read-then-write
    claim hands the same URL to two workers under exactly this shape of load.
    """
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(12),
                              workers=4, lease_batch=2)
    stats = pool.run(job.id, source_id)

    assert stats.outcome == DRAINED
    assert sorted(crawler.processed) == sorted(urls(12))
    assert len(crawler.processed) == len(set(crawler.processed)) == 12
    assert stats.pages_done == 12
    counts = queue.counters(job.id)
    assert counts[DONE] == 12 and counts["remaining"] == 0


def test_pages_and_bytes_are_reported_to_the_job(db, jobs, queue, source_id, clock):
    ingestor = FakeIngestor(chunks=2)
    _, job, pool = make(db, jobs, queue, source_id, clock, urls(5),
                        ingestor=ingestor)
    stats = pool.run(job.id, source_id)

    assert stats.pages_done == 5 and stats.chunks_written == 10
    refreshed = jobs.get(job.id)
    assert refreshed.pages_done == 5
    assert refreshed.chunks_written == 10
    assert refreshed.bytes_fetched == 5 * 1024
    assert len(ingestor.calls) == 5


def test_pause_stops_between_pages_and_leaves_the_frontier_intact(
        db, jobs, queue, source_id, clock):
    """A pause must cost nothing but the pages already finished.

    The request lands while page 1 is in flight; the worker observes it at its
    next page boundary, so the remaining URLs go back to `queued` untouched and
    a second pool picks up exactly where the first stopped.
    """
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(6),
                              lease_batch=6)
    crawler.on_process = lambda item: (
        jobs.request_pause(job.id) if len(crawler.processed) == 1 else None)

    stats = pool.run(job.id, source_id)

    assert stats.outcome == PAUSED_OUT
    assert jobs.get(job.id).state == PAUSED
    assert stats.pages_done == 1
    counts = queue.counters(job.id)
    assert counts[DONE] == 1
    assert counts[QUEUED] == 5, "the un-processed leases must return to the queue"
    assert counts["remaining"] == 5

    # …and resuming finishes the job from that boundary, without re-fetching.
    crawler.on_process = None
    jobs.request_resume(job.id)
    resumed = pool.run(job.id, source_id)
    assert resumed.outcome == DRAINED
    assert sorted(crawler.processed) == sorted(urls(6))
    assert len(crawler.processed) == 6, "no URL is fetched twice across the pause"


def test_cancel_stops_promptly_without_corrupting_state(
        db, jobs, queue, source_id, clock):
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(10),
                              lease_batch=10)
    crawler.on_process = lambda item: (
        jobs.request_cancel(job.id) if len(crawler.processed) == 2 else None)

    stats = pool.run(job.id, source_id)

    assert stats.outcome == CANCELLED_OUT
    assert jobs.get(job.id).state == CANCELLED
    assert len(crawler.processed) == 2, "cancel is honoured at the next page"
    counts = queue.counters(job.id)
    assert counts[DONE] == 2
    assert counts["leased"] == 0, "a cancel must not leave a dangling lease"
    assert counts[QUEUED] == 8


def test_one_pages_exception_fails_that_page_not_the_pool(
        db, jobs, queue, source_id, clock):
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(5))
    crawler.raises[urls(5)[2]] = RuntimeError("boom")

    stats = pool.run(job.id, source_id)

    # The other four pages are done — that is the point: the pool survived.
    assert stats.pages_done == 4
    assert stats.pages_failed == 1
    assert queue.counters(job.id)[DONE] == 4

    # The bad URL goes back to the frontier with backoff and is retried until
    # `max_attempts` is spent, then retired — so a page that reliably raises
    # cannot loop forever either.
    for _ in range(2):
        clock.tick(3600)                    # let the backoff expire
        pool.run(job.id, source_id)
    counts = queue.counters(job.id)
    assert counts[FAILED] == 1
    assert counts["remaining"] == 0


def test_embedding_failure_marks_the_page_retryable(db, jobs, queue, source_id, clock):
    """An `IngestError(retryable=True)` returns the URL to the frontier with
    backoff rather than retiring it — a rate-limited embedder is a temporary
    condition, and dropping pages over it is unrecoverable."""
    from codeforge.crawl.ingest import IngestError

    ingestor = FakeIngestor(raises=IngestError("provider down", retryable=True))
    _, job, pool = make(db, jobs, queue, source_id, clock, urls(1),
                        ingestor=ingestor, max_idle_polls=1)
    stats = pool.run(job.id, source_id)

    assert stats.pages_failed >= 1
    assert stats.pages_done == 0
    item = queue.items(job.id)[0]
    assert item.state == QUEUED, "retryable failures go back to the frontier"
    assert item.next_attempt_at > clock(), "…deferred by backoff"
    assert stats.outcome == DEFERRED, "the run must not claim to have completed"


def test_non_retryable_failure_retires_the_url_immediately(
        db, jobs, queue, source_id, clock):
    from codeforge.crawl.ingest import IngestError

    ingestor = FakeIngestor(raises=IngestError("page has no id", retryable=False))
    _, job, pool = make(db, jobs, queue, source_id, clock, urls(1), ingestor=ingestor)
    pool.run(job.id, source_id)

    item = queue.items(job.id)[0]
    assert item.state == FAILED
    assert item.attempts == 1, "a non-retryable failure is not retried"


def test_memory_stays_bounded_under_a_large_frontier(db, jobs, queue, source_id, clock):
    """The ceiling is `workers * lease_batch` frontier rows, whatever the size of
    the frontier — measured, not asserted by comment."""
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(400),
                              workers=4, lease_batch=5)
    observed: list[int] = []
    crawler.on_process = lambda item: observed.append(
        queue.counters(job.id)["leased"])

    stats = pool.run(job.id, source_id)

    assert stats.pages_done == 400
    assert pool.max_resident_items == 20
    assert stats.peak_leased <= pool.max_resident_items
    assert max(observed) <= pool.max_resident_items, (
        f"held {max(observed)} frontier rows at once against a ceiling of "
        f"{pool.max_resident_items}")


def test_a_dead_workers_lease_returns_to_the_queue(db, jobs, queue, source_id, clock):
    """A worker killed mid-page leaves an expired lease. The next `lease()` call
    reclaims it, so no URL is lost to a crash."""
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(3))
    stolen = queue.lease(2, "ghost-worker", job.id, lease_seconds=10.0)
    assert len(stolen) == 2

    clock.tick(30)          # the ghost's lease expires
    stats = pool.run(job.id, source_id)

    assert stats.outcome == DRAINED
    assert sorted(crawler.processed) == sorted(urls(3))
    assert queue.counters(job.id)[DONE] == 3


def test_graceful_shutdown_returns_in_flight_leases(db, jobs, queue, source_id, clock):
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(8),
                              lease_batch=8)
    crawler.on_process = lambda item: (
        pool.request_stop() if len(crawler.processed) == 1 else None)

    stats = pool.run(job.id, source_id)

    assert stats.leases_returned == 7
    assert queue.counters(job.id)["leased"] == 0
    assert queue.counters(job.id)[QUEUED] == 7
    assert jobs.get(job.id).state == RUNNING, "a process stop must not end the job"


def test_unchanged_pages_never_reach_the_ingestor(db, jobs, queue, source_id, clock):
    ingestor = FakeIngestor()
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(4),
                              ingestor=ingestor)
    crawler.unchanged.update(urls(4)[:3])

    stats = pool.run(job.id, source_id)

    assert stats.pages_done == 4
    assert stats.pages_unchanged == 3
    assert len(ingestor.calls) == 1, "an unchanged page costs zero embeddings"


def test_skipped_pages_are_skipped_not_failed(db, jobs, queue, source_id, clock):
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(3))
    crawler.skips[urls(3)[1]] = "disallowed by robots.txt"

    stats = pool.run(job.id, source_id)

    assert stats.pages_skipped == 1 and stats.pages_failed == 0
    counts = queue.counters(job.id)
    assert counts[SKIPPED] == 1 and counts[DONE] == 2
    assert queue.items(job.id, state=SKIPPED)[0].error == "disallowed by robots.txt"


def test_discovered_links_are_enqueued_and_crawled(db, jobs, queue, source_id, clock):
    crawler, job, pool = make(db, jobs, queue, source_id, clock, ["https://x/"])
    crawler.discoveries["https://x/"] = ["https://x/a", "https://x/b"]
    crawler.discoveries["https://x/a"] = ["https://x/b"]      # already known

    stats = pool.run(job.id, source_id)

    assert stats.discovered == 2, "the duplicate is deduped by the frontier"
    assert sorted(crawler.processed) == ["https://x/", "https://x/a", "https://x/b"]
    assert queue.get(queue.items(job.id)[1].id).depth == 1


def test_discovered_links_are_followed_even_from_a_skipped_page(
        db, jobs, queue, source_id, clock):
    """"Do not index this page" is not "do not follow it" — an index page that
    is all navigation is exactly the page whose links matter most."""
    crawler, job, pool = make(db, jobs, queue, source_id, clock, ["https://x/"])
    crawler.skips["https://x/"] = "no main content"
    crawler.discoveries["https://x/"] = ["https://x/a"]

    pool.run(job.id, source_id)
    assert "https://x/a" in crawler.processed


def test_max_pages_caps_the_run(db, jobs, queue, source_id, clock):
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(20),
                              lease_batch=3)
    stats = pool.run(job.id, source_id, max_pages=5)

    assert stats.outcome == DRAINED
    assert stats.pages_done == 5
    assert queue.counters(job.id)["remaining"] > 0


def test_heartbeat_is_throttled_but_control_flags_are_not(
        db, jobs, queue, source_id, clock):
    """Liveness is written on an interval; the cancel flag is read every page.

    Reversing those two is the bug this guards: a pool that only checked
    control state when it happened to heartbeat would ignore a cancel for a
    quarter of a minute.
    """
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(6),
                              lease_batch=6)
    pool.heartbeat_interval = 1000.0        # effectively never beat again
    before = jobs.get(job.id).heartbeat_at
    crawler.on_process = lambda item: (
        jobs.request_cancel(job.id) if len(crawler.processed) == 1 else None)

    stats = pool.run(job.id, source_id)

    assert stats.outcome == CANCELLED_OUT, "cancel seen without a heartbeat"
    assert jobs.get(job.id).heartbeat_at == before


def test_a_fetch_failure_is_failed_not_skipped(db, jobs, queue, source_id, clock):
    """A 503 is not "we chose not to index this". Skipping it would retire a URL
    the next attempt would have got, which is how a crawl quietly loses a
    section of a site during a bad ten minutes."""
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(3),
                              max_idle_polls=1)
    crawler.errors[urls(3)[1]] = ("503 Service Unavailable", True)

    stats = pool.run(job.id, source_id)

    assert stats.pages_failed == 1 and stats.pages_skipped == 0
    failed = [i for i in queue.items(job.id) if i.url == urls(3)[1]][0]
    assert failed.state == QUEUED, "a retryable fetch failure comes back"
    assert failed.next_attempt_at > clock()


def test_a_permanent_fetch_failure_is_retired_at_once(db, jobs, queue, source_id,
                                                      clock):
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(2))
    crawler.errors[urls(2)[0]] = ("404 Not Found", False)

    pool.run(job.id, source_id)

    retired = [i for i in queue.items(job.id) if i.url == urls(2)[0]][0]
    assert retired.state == FAILED and retired.attempts == 1


def test_the_pool_writes_the_page_row_the_crawler_builds(db, jobs, queue,
                                                         source_id, clock):
    """The crawler deliberately never touches `crawl_pages`; the pool does."""
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(3))
    pool.run(job.id, source_id)

    rows = db.query("SELECT * FROM crawl_pages WHERE source_id=?", (source_id,))
    assert sorted(r["url"] for r in rows) == sorted(urls(3))
    assert all(r["markdown"] for r in rows)


def test_re_crawling_a_url_keeps_its_page_id(db, jobs, queue, source_id, clock):
    """The id-preservation guarantee, stated as a test because getting it wrong
    is silent: `crawl_page_chunks.page_id ON DELETE CASCADE` means a replaced
    row takes the page's whole chunk provenance with it, so every sync would
    re-embed an unchanged site and orphan the vectors it replaced."""
    crawler, job, pool = make(db, jobs, queue, source_id, clock, urls(2))
    pool.run(job.id, source_id)
    first = {r["normalized_url"]: r["id"]
             for r in db.query("SELECT * FROM crawl_pages")}

    second_job = jobs.create(source_id, kind="sync")
    crawler.seed(second_job.id)
    jobs.start(second_job.id)
    pool.run(second_job.id, source_id)

    again = {r["normalized_url"]: r["id"]
             for r in db.query("SELECT * FROM crawl_pages")}
    assert again == first, "a re-crawl must update the row, never replace it"
    assert len(again) == 2, "…and must not add a second row per URL"


def test_page_writer_preserves_identity_and_updates_content(db, source_id, clock):
    from codeforge.crawl.worker import CrawlPageWriter

    writer = CrawlPageWriter(db)
    base = {"id": "pg_first", "source_id": source_id, "url": "https://d/a",
            "normalized_url": "https://d/a", "content_hash": "h1",
            "markdown": "one", "title": "A", "created_at": clock(),
            "updated_at": clock()}
    stored = writer.upsert(base)
    assert stored["id"] == "pg_first"

    # The crawler mints a fresh id on every fetch; the writer must ignore it.
    stored2 = writer.upsert({**base, "id": "pg_second", "content_hash": "h2",
                             "markdown": "two"})
    assert stored2["id"] == "pg_first"
    rows = db.query("SELECT * FROM crawl_pages WHERE source_id=?", (source_id,))
    assert len(rows) == 1
    assert rows[0]["content_hash"] == "h2" and rows[0]["markdown"] == "two"
    assert rows[0]["created_at"] == base["created_at"], "history is not rewritten"


def test_discovered_accepts_a_count_or_a_url_list(db, jobs, queue, source_id, clock):
    """Both shapes the two halves of this package have used. An int means the
    crawler already enqueued them under its own scope rules; a list is a request
    for the pool to enqueue."""
    crawler, job, pool = make(db, jobs, queue, source_id, clock, ["https://x/"])
    crawler.discoveries["https://x/"] = ["https://x/a", "https://x/b"]
    stats = pool.run(job.id, source_id)
    assert stats.discovered == 2
    assert sorted(crawler.processed) == ["https://x/", "https://x/a", "https://x/b"]

    # …and the list form, where the pool does the enqueueing itself.
    class ListCrawler(FakeCrawler):
        def process(self, leased):
            outcome = super().process(leased)
            outcome.discovered = (["https://x/c"] if leased.url == "https://x/" else [])
            return outcome

    other = ListCrawler(db, source_id, ["https://x/"], clock)
    job2 = jobs.create(source_id, kind="crawl")
    other.seed(job2.id)
    jobs.start(job2.id)
    pool2 = WorkerPool(queue, jobs, other, workers=1, lease_batch=4, clock=clock,
                       sleep=lambda _s: None, heartbeat_interval=0.0,
                       idle_sleep=0.0, max_idle_polls=2)
    stats2 = pool2.run(job2.id, source_id)
    assert stats2.discovered == 1
    assert "https://x/c" in other.processed


def test_the_real_crawlers_outcome_satisfies_the_pools_contract():
    """A contract test across the seam this pool is most exposed to.

    `crawler.py` is owned by another component, and every field below is one the
    pool branches on. If one is renamed or changes meaning the failure would
    otherwise be a silent behaviour change in production — a fetch error read as
    a skip, or a page never written — rather than a red test.
    """
    from codeforge.crawl.crawler import Crawler as RealCrawler
    from codeforge.crawl.crawler import PageOutcome as RealOutcome

    outcome = RealOutcome()
    for attribute in ("page", "discovered", "skipped_reason", "unchanged",
                      "error", "retryable"):
        assert hasattr(outcome, attribute), f"PageOutcome lost {attribute!r}"
    assert isinstance(outcome.discovered, int), \
        "the pool counts `discovered`; a list here would be enqueued twice"
    assert outcome.page is None and outcome.skipped_reason == ""
    assert callable(RealCrawler.seed) and callable(RealCrawler.process)


def test_worker_stats_are_thread_safe_under_concurrency(
        db, jobs, queue, source_id, clock):
    """Eight workers incrementing shared counters must not lose an increment."""
    ingestor = FakeIngestor(chunks=1)
    _, job, pool = make(db, jobs, queue, source_id, clock, urls(64), workers=8,
                        lease_batch=2, ingestor=ingestor)
    stats = pool.run(job.id, source_id)

    assert stats.pages_done == 64
    assert stats.chunks_written == 64
    assert len(ingestor.calls) == 64
