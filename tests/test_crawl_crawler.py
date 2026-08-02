"""Crawler: seeding, page processing, canonical dedupe, and the caps.

These run against a **real** `Database`, `CrawlQueue`, `JobService` and
`SourceService` — the frontier, its unique index and the page-cap statement are
the things being tested, and a fake queue would test nothing. Only HTTP is
faked, by a `FakeSite` that maps URL to canned response.
"""

from __future__ import annotations

import pytest

from codeforge.crawl.crawler import Crawler, PageStore
from codeforge.crawl.extract import BoilerplateProfile
from codeforge.crawl.fetcher import FetchResult
from codeforge.crawl.jobs import JobService, SourceService
from codeforge.crawl.models import (FAILED, QUEUED, SKIPPED, CrawlConfig,
                                    QueueItem)
from codeforge.crawl.queue import CrawlQueue
from codeforge.crawl.robots import RobotsCache, RobotsGate
from codeforge.crawl.sitemap import SitemapFetcher
from codeforge.crawl.urls import make_normalizer
from codeforge.db import Database

ROOT = "https://docs.example"


_normalize = make_normalizer()


class FakeSite:
    """A site as a dict of URL -> (html | FetchResult). Missing URLs 404.

    Lookups go through the normalizer so that `https://docs.example` and
    `https://docs.example/` reach the same page — which is what a real server
    does, and what the crawler relies on when it fetches a queue row's `url`
    (as discovered) rather than its `normalized_url`.
    """

    def __init__(self, pages: dict[str, str | FetchResult] | None = None):
        self.pages = {_normalize(u): v for u, v in (pages or {}).items()}
        self.calls: list[str] = []
        self.conditional: list[tuple[str, str, str]] = []

    def fetch(self, url: str, *, etag: str = "", last_modified: str = "") -> FetchResult:
        self.calls.append(url)
        self.conditional.append((url, etag, last_modified))
        body = self.pages.get(_normalize(url))
        if body is None:
            return FetchResult(url=url, final_url=url, status=404,
                               error="HTTP 404", retryable=False)
        if isinstance(body, FetchResult):
            body.url = body.url or url
            body.final_url = body.final_url or url
            return body
        return FetchResult(url=url, final_url=url, status=200,
                           body=body.encode(), content_type="text/html",
                           headers={"content-type": "text/html; charset=utf-8"})


def page(title: str, *links: str, canonical: str = "", body: str = "") -> str:
    head = f"<title>{title}</title>"
    if canonical:
        head += f'<link rel="canonical" href="{canonical}">'
    anchors = "".join(f'<a href="{href}">{href}</a>' for href in links)
    return (f"<html><head>{head}</head><body><main><h1>{title}</h1>"
            f"<p>{body or title + ' content, long enough to render as prose.'}</p>"
            f"{anchors}</main></body></html>")


@pytest.fixture
def db(tmp_path) -> Database:
    return Database(tmp_path / "crawl.db")


@pytest.fixture
def queue(db) -> CrawlQueue:
    return CrawlQueue(db, normalize=make_normalizer())


def make_source(db, config: CrawlConfig | None = None, root: str = ROOT):
    service = SourceService(db)
    source = service.create("website", "Docs", root_url=root)
    if config is not None:
        source.config = config
    return source


def make_job(db, source_id: str) -> str:
    return JobService(db).create(source_id, "crawl").id


def make_crawler(db, queue, site: FakeSite, *, config: CrawlConfig | None = None,
                 robots_text: str | None = None, sitemaps=None,
                 root: str = ROOT, **kw) -> Crawler:
    source = make_source(db, config, root)
    gate = None
    if robots_text is not None:
        def robots_fetch(url: str, **_):
            return FetchResult(url=url, status=200, body=robots_text.encode(),
                               content_type="text/plain")
        gate = RobotsGate(RobotsCache(robots_fetch))
    return Crawler(site, queue, source, robots=gate, sitemaps=sitemaps,
                   pages=PageStore(db), **kw)


def lease_one(queue: CrawlQueue, job_id: str) -> QueueItem:
    batch = queue.lease(1, "w1", job_id)
    assert batch, "nothing left in the frontier"
    return batch.items[0]


def drain(crawler: Crawler, queue: CrawlQueue, job_id: str, limit: int = 200):
    """Run the crawl to completion, returning the page rows produced."""
    rows = []
    for _ in range(limit):
        batch = queue.lease(1, "w1", job_id)
        if not batch:
            break
        item = batch.items[0]
        outcome = crawler.process(item)
        if outcome.page:
            rows.append(outcome.page)
        queue.complete(item.id, batch.token)
    return rows


# ==========================================================================
# seed()
# ==========================================================================


def test_seed_enqueues_the_root_url(db, queue):
    crawler = make_crawler(db, queue, FakeSite())
    job_id = make_job(db, crawler.source.id)
    assert crawler.seed(job_id) == 1
    assert [i.normalized_url for i in queue.items(job_id)] == ["https://docs.example/"]


def test_seed_adds_sitemap_urls(db, queue):
    site = FakeSite()
    robots = "User-agent: *\nSitemap: https://docs.example/sitemap.xml\n"

    def fetch(url: str, **kw) -> FetchResult:
        if url.endswith("sitemap.xml"):
            body = ('<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                    "<url><loc>https://docs.example/a</loc></url>"
                    "<url><loc>https://docs.example/b</loc></url></urlset>")
            return FetchResult(url=url, status=200, body=body.encode(),
                               content_type="application/xml")
        return FetchResult(url=url, status=200,
                           body=robots.encode(), content_type="text/plain")

    crawler = make_crawler(db, queue, site, robots_text=robots,
                           sitemaps=SitemapFetcher(fetch))
    job_id = make_job(db, crawler.source.id)
    assert crawler.seed(job_id) == 3
    assert sorted(i.normalized_url for i in queue.items(job_id)) == [
        "https://docs.example/", "https://docs.example/a", "https://docs.example/b"]


def test_seed_skips_sitemap_urls_that_robots_disallows(db, queue):
    robots = "User-agent: *\nDisallow: /private\n"

    def fetch(url: str, **kw) -> FetchResult:
        body = ('<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                "<url><loc>https://docs.example/a</loc></url>"
                "<url><loc>https://docs.example/private/x</loc></url></urlset>")
        return FetchResult(url=url, status=200, body=body.encode(),
                           content_type="application/xml")

    crawler = make_crawler(db, queue, FakeSite(), robots_text=robots,
                           sitemaps=SitemapFetcher(fetch))
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    urls = {i.normalized_url for i in queue.items(job_id)}
    assert "https://docs.example/private/x" not in urls
    assert "https://docs.example/a" in urls


def test_seed_enqueues_the_root_even_when_include_patterns_exclude_it(db, queue):
    """Otherwise the frontier starts empty and nothing the patterns *do* match
    is ever reachable — they are found by following links from the root."""
    config = CrawlConfig(include_patterns=["/docs/*"])
    crawler = make_crawler(db, queue, FakeSite(), config=config)
    job_id = make_job(db, crawler.source.id)
    assert crawler.seed(job_id) == 1


def test_seed_respects_a_robots_disallow_on_the_root(db, queue):
    crawler = make_crawler(db, queue, FakeSite(),
                           robots_text="User-agent: *\nDisallow: /\n")
    job_id = make_job(db, crawler.source.id)
    assert crawler.seed(job_id) == 0


def test_seed_with_no_root_url_returns_zero(db, queue):
    crawler = make_crawler(db, queue, FakeSite(), root="")
    job_id = make_job(db, crawler.source.id)
    assert crawler.seed(job_id) == 0


def test_fresh_sitemap_entries_get_priority_on_an_incremental_recrawl(db, queue):
    body = ('<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<url><loc>https://docs.example/old</loc><lastmod>2020-01-01</lastmod></url>"
            "<url><loc>https://docs.example/new</loc><lastmod>2099-01-01</lastmod></url>"
            "</urlset>")

    def fetch(url: str, **kw) -> FetchResult:
        return FetchResult(url=url, status=200, body=body.encode(),
                           content_type="application/xml")

    crawler = make_crawler(db, queue, FakeSite(), sitemaps=SitemapFetcher(fetch))
    crawler.source.last_sync_at = 1_600_000_000.0
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    by_url = {i.normalized_url: i.priority for i in queue.items(job_id)}
    assert by_url["https://docs.example/new"] == 1
    assert by_url["https://docs.example/old"] == 0


# ==========================================================================
# process(): the happy path
# ==========================================================================


def test_process_returns_a_row_shaped_for_crawl_pages(db, queue):
    site = FakeSite({ROOT + "/": page("Guide")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)

    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.skipped_reason == "" and outcome.page is not None
    row = outcome.page
    assert row["normalized_url"] == "https://docs.example/"
    assert row["title"] == "Guide"
    assert row["http_status"] == 200
    assert row["content_hash"]
    assert "Guide" in row["markdown"]
    assert row["word_count"] > 0

    # The dict must be insertable into crawl_pages as-is.
    from codeforge.crawl.models import CrawlPage, insert_sql
    db.execute(insert_sql("crawl_pages", CrawlPage.COLUMNS),
               tuple(row[c] for c in CrawlPage.COLUMNS))
    assert db.query_one("SELECT COUNT(*) c FROM crawl_pages")["c"] == 1


def test_links_are_discovered_and_enqueued_at_the_next_depth(db, queue):
    site = FakeSite({ROOT + "/": page("Home", "/a", "/b", "/a")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)

    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.discovered == 2
    depths = {i.normalized_url: i.depth for i in queue.items(job_id)}
    assert depths["https://docs.example/a"] == 1
    assert depths["https://docs.example/b"] == 1


def test_a_link_reachable_three_ways_is_enqueued_once(db, queue):
    site = FakeSite({ROOT + "/": page(
        "Home", "/docs/guide", "/docs/guide/", "/docs/guide/index.html",
        "/docs/guide?utm_source=nav", "/docs/guide#section")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.discovered == 1
    assert {i.normalized_url for i in queue.items(job_id)} == {
        "https://docs.example/", "https://docs.example/docs/guide"}


def test_a_whole_small_site_is_crawled_once_each(db, queue):
    site = FakeSite({
        ROOT + "/": page("Home", "/a", "/b"),
        ROOT + "/a": page("A", "/b", "/"),
        ROOT + "/b": page("B", "/a", "/"),
    })
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    rows = drain(crawler, queue, job_id)
    assert sorted(r["normalized_url"] for r in rows) == [
        "https://docs.example/", "https://docs.example/a", "https://docs.example/b"]
    assert len(site.calls) == 3


# ==========================================================================
# Scope filtering
# ==========================================================================


def test_off_site_links_are_not_followed(db, queue):
    site = FakeSite({ROOT + "/": page("Home", "/a", "https://evil.example/x",
                                      "https://other.example/y")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    crawler.process(lease_one(queue, job_id))
    assert {i.normalized_url for i in queue.items(job_id)} == {
        "https://docs.example/", "https://docs.example/a"}


def test_subdomains_follow_only_when_configured(db, queue):
    html = page("Home", "https://api.docs.example/v1")
    strict = make_crawler(db, queue, FakeSite({ROOT + "/": html}))
    job_id = make_job(db, strict.source.id)
    strict.seed(job_id)
    strict.process(lease_one(queue, job_id))
    assert len(queue.items(job_id)) == 1

    loose = make_crawler(db, queue, FakeSite({ROOT + "/": html}),
                         config=CrawlConfig(follow_subdomains=True))
    job2 = make_job(db, loose.source.id)
    loose.seed(job2)
    loose.process(lease_one(queue, job2))
    assert "https://api.docs.example/v1" in {i.normalized_url for i in queue.items(job2)}


def test_include_patterns_restrict_discovery(db, queue):
    site = FakeSite({ROOT + "/": page("Home", "/docs/a", "/blog/b", "/docs/c")})
    crawler = make_crawler(db, queue, site,
                           config=CrawlConfig(include_patterns=["/docs/*"]))
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    crawler.process(lease_one(queue, job_id))
    found = {i.normalized_url for i in queue.items(job_id)}
    assert found == {"https://docs.example/", "https://docs.example/docs/a",
                     "https://docs.example/docs/c"}


def test_exclude_patterns_win_over_include(db, queue):
    site = FakeSite({ROOT + "/": page("Home", "/docs/a", "/docs/secret/x")})
    crawler = make_crawler(db, queue, site, config=CrawlConfig(
        include_patterns=["/docs/*"], exclude_patterns=["*/secret/*"]))
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    crawler.process(lease_one(queue, job_id))
    assert "https://docs.example/docs/secret/x" not in {
        i.normalized_url for i in queue.items(job_id)}


def test_robots_disallowed_links_are_never_enqueued(db, queue):
    site = FakeSite({ROOT + "/": page("Home", "/ok", "/private/x")})
    crawler = make_crawler(db, queue, site,
                           robots_text="User-agent: *\nDisallow: /private\n")
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    crawler.process(lease_one(queue, job_id))
    assert "https://docs.example/private/x" not in {
        i.normalized_url for i in queue.items(job_id)}


def test_a_leased_url_robots_now_forbids_is_skipped_not_fetched(db, queue):
    site = FakeSite({ROOT + "/private/x": page("Secret")})
    crawler = make_crawler(db, queue, site,
                           robots_text="User-agent: *\nDisallow: /private\n")
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/private/x"])
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.page is None
    assert "robots" in outcome.skipped_reason
    assert site.calls == []


def test_the_root_is_processed_even_when_include_patterns_exclude_it(db, queue):
    """The counterpart to the seed exemption: if `process()` rejected the root
    as out of scope, a crawl with `include_patterns` could never reach the pages
    those patterns select, because they are only found by following links from
    the root."""
    site = FakeSite({ROOT + "/": page("Home", "/docs/a")})
    crawler = make_crawler(db, queue, site,
                           config=CrawlConfig(include_patterns=["/docs/*"]))
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.page is not None
    assert outcome.discovered == 1


def test_the_root_exemption_does_not_waive_robots(db, queue):
    """Our own configuration may exempt the root; the site's instruction not
    to crawl it still stands."""
    crawler = make_crawler(db, queue, FakeSite({ROOT + "/": page("Home")}),
                           robots_text="User-agent: *\nDisallow: /\n")
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/"])
    assert crawler.process(lease_one(queue, job_id)).page is None


def test_a_url_that_falls_out_of_scope_between_enqueue_and_lease_is_skipped(db, queue):
    site = FakeSite({ROOT + "/blog/x": page("Blog")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/blog/x"])
    crawler.config.exclude_patterns = ["/blog/*"]          # config changed mid-job
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.skipped_reason == "out of scope"
    assert site.calls == []


# ==========================================================================
# Depth and page caps
# ==========================================================================


def test_depth_cap_stops_expansion(db, queue):
    site = FakeSite({
        ROOT + "/": page("L0", "/l1"),
        ROOT + "/l1": page("L1", "/l2"),
        ROOT + "/l2": page("L2", "/l3"),
        ROOT + "/l3": page("L3", "/l4"),
    })
    crawler = make_crawler(db, queue, site, config=CrawlConfig(max_depth=2))
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    rows = drain(crawler, queue, job_id)
    assert sorted(r["normalized_url"] for r in rows) == [
        "https://docs.example/", "https://docs.example/l1", "https://docs.example/l2"]
    assert "https://docs.example/l4" not in {i.normalized_url for i in queue.items(job_id)}


def test_max_depth_zero_crawls_only_the_root(db, queue):
    site = FakeSite({ROOT + "/": page("Home", "/a", "/b")})
    crawler = make_crawler(db, queue, site, config=CrawlConfig(max_depth=0))
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.discovered == 0


def test_page_cap_trims_the_frontier(db, queue):
    links = [f"/p{n}" for n in range(30)]
    site = FakeSite({ROOT + "/": page("Home", *links)})
    crawler = make_crawler(db, queue, site, config=CrawlConfig(max_pages=10))
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    crawler.process(lease_one(queue, job_id))

    counts = queue.counters(job_id)
    assert counts["total"] == 31, "rows are marked skipped, not deleted"
    assert counts[QUEUED] + counts["leased"] + counts["done"] <= 10
    skipped = queue.items(job_id, state=SKIPPED)
    assert len(skipped) == 21
    assert all("max_pages" in i.error for i in skipped)


def test_the_page_cap_cannot_be_raced_past_by_concurrent_workers(db, queue):
    """N workers each enqueueing a batch must not produce N times the cap. The
    trim is a single statement whose bound comes from a subquery in the same
    statement, so SQLite's write lock covers both halves."""
    import threading

    crawler = make_crawler(db, queue, FakeSite(), config=CrawlConfig(max_pages=25))
    job_id = make_job(db, crawler.source.id)
    errors: list[Exception] = []

    def worker(base: int):
        try:
            urls = [f"{ROOT}/w{base}-{n}" for n in range(20)]
            queue.enqueue(job_id, crawler.source.id, urls, depth=1)
            crawler._enforce_page_cap(job_id)
        except Exception as exc:                           # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    counts = queue.counters(job_id)
    assert counts["total"] == 160, "every row was still recorded"
    assert counts[QUEUED] == 25, f"cap breached: {counts}"


def test_a_lost_page_cap_write_does_not_poison_the_worker_connection(db, queue, monkeypatch):
    """The crawl-killer, reproduced in the order it actually happened.

    `_enforce_page_cap` is the only write in a crawl that logs its own failure
    and lets the page carry on. `sqlite3` opens an implicit transaction before
    any DML, so a swallowed SQLITE_BUSY used to leave this worker's *cached*
    connection sitting inside one. The pool's next counter read then pinned a
    snapshot, a concurrent worker committed past it, and the worker's
    `crawl_pages` write — followed by the `CrawlQueue.fail` in the handler meant
    to record that write's death — both failed instantly with
    SQLITE_BUSY_SNAPSHOT, reported as "database is locked". Two locked writes
    back to back, the second from the error path, and the pool logs "crawl
    worker died" and fails the job at exactly the page cap.

    Real `Crawler`, `CrawlQueue` and `CrawlPageWriter` over a real temp-file
    database, and a real second connection holding the write lock — the bug only
    exists between connections, so a fake of any of them would test nothing.
    """
    import sqlite3
    import threading

    import codeforge.db as db_module
    from codeforge.crawl.worker import CrawlPageWriter

    # The retry, without its wait: the point here is the connection's state
    # after the write is finally given up on, not how long it waits first.
    monkeypatch.setattr(db_module, "_BUSY_BACKOFF", 0.0)

    crawler = make_crawler(db, queue, FakeSite(), config=CrawlConfig(max_pages=5))
    source_id = crawler.source.id
    job_id = make_job(db, source_id)
    queue.enqueue(job_id, source_id, [f"{ROOT}/p{n}" for n in range(20)])
    batch = queue.lease(1, "w1", job_id)
    item = batch.items[0]

    lock_held = threading.Event()
    cap_attempted = threading.Event()
    lock_released = threading.Event()
    failures: list[BaseException] = []
    observed: dict[str, object] = {}

    def worker() -> None:
        try:
            conn = db.conn()                     # this thread's own connection
            conn.execute("PRAGMA busy_timeout=0")    # lose the race immediately
            assert lock_held.wait(10)

            # 1. the swallowed failure
            crawler._enforce_page_cap(job_id)
            observed["in_transaction"] = conn.in_transaction

            # 2. a read the pool does between every batch — this is what used to
            #    pin a snapshot inside the leaked transaction
            cap_attempted.set()
            observed["counters"] = queue.counters(job_id)["total"]
            assert lock_released.wait(10)

            # 3. the two writes that died, in the order they died
            observed["page"] = CrawlPageWriter(db).upsert(
                {"source_id": source_id, "url": item.url,
                 "normalized_url": item.normalized_url, "http_status": 200,
                 "markdown": "hello", "content_hash": "h1"})
            observed["failed"] = queue.fail(item.id, error="boom", retryable=False,
                                            lease_token=batch.token)
        except BaseException as exc:              # noqa: BLE001 — reported below
            failures.append(exc)
        finally:
            cap_attempted.set()

    thread = threading.Thread(target=worker)
    thread.start()

    holder = sqlite3.connect(db.path)
    holder.execute("PRAGMA busy_timeout=0")
    try:
        holder.execute("BEGIN IMMEDIATE")
        holder.execute("UPDATE crawl_queue SET priority=1 WHERE job_id=?", (job_id,))
        lock_held.set()
        assert cap_attempted.wait(10)
        # Commit while the worker holds its (formerly leaked) read snapshot: this
        # is the concurrent write that made the snapshot stale.
        holder.commit()
    finally:
        lock_released.set()
        holder.close()
    thread.join(timeout=20)

    assert not failures, f"worker died: {failures[0]!r}"
    assert observed["in_transaction"] is False, \
        "a failed write must not leave the connection inside a transaction"
    assert observed["page"], "the crawl_pages write must survive a swallowed lock"
    assert observed["failed"] is True, "the error path's own write must survive too"
    assert queue.get(item.id).state == FAILED


def test_the_page_cap_never_cancels_work_already_in_flight(db, queue):
    crawler = make_crawler(db, queue, FakeSite(), config=CrawlConfig(max_pages=3))
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [f"{ROOT}/p{n}" for n in range(3)])
    batch = queue.lease(2, "w1", job_id)
    queue.enqueue(job_id, crawler.source.id, [f"{ROOT}/later{n}" for n in range(5)])
    crawler._enforce_page_cap(job_id)
    still_leased = [i for i in queue.items(job_id) if i.state == "leased"]
    assert len(still_leased) == len(batch.items) == 2


def test_a_frontier_under_the_cap_is_untouched(db, queue):
    crawler = make_crawler(db, queue, FakeSite(), config=CrawlConfig(max_pages=100))
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [f"{ROOT}/p{n}" for n in range(5)])
    assert crawler._enforce_page_cap(job_id) == 0
    assert queue.counters(job_id)[QUEUED] == 5


# ==========================================================================
# Canonical URLs
# ==========================================================================


def test_a_page_canonicalising_elsewhere_is_not_indexed_and_its_target_is_queued(db, queue):
    site = FakeSite({ROOT + "/blog/post?page=1":
                     page("Post", canonical=ROOT + "/blog/post")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/blog/post?page=1"])

    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.page is None
    assert outcome.skipped_reason.startswith("canonical:")
    assert outcome.discovered == 1
    assert "https://docs.example/blog/post" in {i.normalized_url for i in queue.items(job_id)}


def test_the_canonical_target_does_not_consume_depth_budget(db, queue):
    """It is the same page, so it must not count as a level deeper."""
    site = FakeSite({ROOT + "/a/dup": page("Dup", canonical=ROOT + "/a/real")})
    crawler = make_crawler(db, queue, site, config=CrawlConfig(max_depth=1))
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/a/dup"], depth=1)
    crawler.process(lease_one(queue, job_id))
    depths = {i.normalized_url: i.depth for i in queue.items(job_id)}
    assert depths["https://docs.example/a/real"] == 1


def test_three_urls_with_one_canonical_produce_one_indexed_page(db, queue):
    canonical = ROOT + "/blog/post"
    site = FakeSite({
        canonical: page("Post", canonical=canonical),
        ROOT + "/blog/post?page=1": page("Post", canonical=canonical),
        ROOT + "/2024/03/post": page("Post", canonical=canonical),
    })
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, list(site.pages))
    rows = drain(crawler, queue, job_id)
    assert [r["normalized_url"] for r in rows] == ["https://docs.example/blog/post"]


def test_a_self_referential_canonical_is_indexed_normally(db, queue):
    site = FakeSite({ROOT + "/p": page("P", canonical=ROOT + "/p")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.page is not None
    assert outcome.page["canonical_url"] == "https://docs.example/p"


def test_a_canonical_differing_only_by_tracking_params_is_self_referential(db, queue):
    site = FakeSite({ROOT + "/p": page("P", canonical=ROOT + "/p/?utm_source=x")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])
    assert crawler.process(lease_one(queue, job_id)).page is not None


def test_a_cross_site_canonical_is_recorded_but_never_obeyed(db, queue):
    """It is attacker-controlled: obeying it lets any page erase itself from our
    index or point the crawl at a host the scope rules exclude."""
    site = FakeSite({ROOT + "/p": page("P", canonical="https://evil.example/theirs")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.page is not None, "the page removed itself from the index"
    assert outcome.page["canonical_url"] == "https://evil.example/theirs"
    assert "https://evil.example/theirs" not in {
        i.normalized_url for i in queue.items(job_id)}


def test_a_canonical_pointing_at_an_excluded_path_is_ignored(db, queue):
    """Otherwise a page opts out of the operator's exclusions by declaring one."""
    site = FakeSite({ROOT + "/p": page("P", canonical=ROOT + "/secret/real")})
    crawler = make_crawler(db, queue, site,
                           config=CrawlConfig(exclude_patterns=["/secret/*"]))
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.page is not None
    assert "https://docs.example/secret/real" not in {
        i.normalized_url for i in queue.items(job_id)}


# ==========================================================================
# Change detection
# ==========================================================================


def test_stored_validators_are_replayed_as_conditional_headers(db, queue):
    site = FakeSite({ROOT + "/p": page("P")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    db.execute(
        "INSERT INTO crawl_pages (id, source_id, url, normalized_url, etag, "
        "last_modified, content_hash, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
        ("pg1", crawler.source.id, ROOT + "/p", "https://docs.example/p",
         'W/"v1"', "Wed, 21 Oct 2015 07:28:00 GMT", "oldhash", 0.0, 0.0))
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])
    crawler.process(lease_one(queue, job_id))
    assert site.conditional[0] == (ROOT + "/p", 'W/"v1"',
                                   "Wed, 21 Oct 2015 07:28:00 GMT")


def test_a_304_is_unchanged_and_refreshes_the_stored_row(db, queue):
    site = FakeSite({ROOT + "/p": FetchResult(status=304, not_modified=True,
                                              etag='W/"v1"')})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    db.execute(
        "INSERT INTO crawl_pages (id, source_id, url, normalized_url, etag, "
        "content_hash, markdown, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
        ("pg1", crawler.source.id, ROOT + "/p", "https://docs.example/p",
         'W/"v1"', "hash1", "# Old content", 0.0, 0.0))
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])

    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.unchanged is True
    assert outcome.page is not None
    assert outcome.page["content_hash"] == "hash1"
    assert outcome.page["markdown"] == "# Old content", "content was not clobbered"
    assert outcome.page["fetched_at"] > 0


def test_a_304_with_no_stored_row_yields_no_page(db, queue):
    site = FakeSite({ROOT + "/p": FetchResult(status=304, not_modified=True)})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.unchanged is True and outcome.page is None


def test_identical_content_is_unchanged_even_without_a_304(db, queue):
    """Servers that ignore conditional requests still send the whole body; the
    content hash is the second line of defence."""
    site = FakeSite({ROOT + "/p": page("P")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])

    first = crawler.process(lease_one(queue, job_id))
    assert first.unchanged is False
    db.execute(
        "INSERT INTO crawl_pages (id, source_id, url, normalized_url, content_hash, "
        "created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
        ("pg1", crawler.source.id, ROOT + "/p", "https://docs.example/p",
         first.page["content_hash"], 0.0, 0.0))

    job2 = make_job(db, crawler.source.id)
    queue.enqueue(job2, crawler.source.id, [ROOT + "/p"])
    second = crawler.process(lease_one(queue, job2))
    assert second.unchanged is True


def test_the_hash_tracks_the_text_not_the_boilerplate(db, queue):
    """A rotating CSRF token or request id in the HTML must not report the page
    as changed, or the incremental crawl saves nothing."""
    crawler = make_crawler(db, queue, FakeSite())
    job_id = make_job(db, crawler.source.id)

    hashes = set()
    for token in ("aaa111", "bbb222"):
        site = FakeSite({ROOT + "/p": page("P").replace(
            "<body>", f'<body><meta name="csrf" content="{token}">')})
        crawler.fetcher = site
        job = make_job(db, crawler.source.id)
        queue.enqueue(job, crawler.source.id, [ROOT + "/p"])
        hashes.add(crawler.process(lease_one(queue, job)).page["content_hash"])
    assert len(hashes) == 1, "boilerplate churn was mistaken for a content change"
    assert job_id


def test_changed_content_produces_a_different_hash(db, queue):
    crawler = make_crawler(db, queue, FakeSite())
    hashes = []
    for text in ("The first version of this documentation page.",
                 "A completely rewritten second version of the page."):
        crawler.fetcher = FakeSite({ROOT + "/p": page("P", body=text)})
        job = make_job(db, crawler.source.id)
        queue.enqueue(job, crawler.source.id, [ROOT + "/p"])
        hashes.append(crawler.process(lease_one(queue, job)).page["content_hash"])
    assert hashes[0] != hashes[1]


# ==========================================================================
# Failures
# ==========================================================================


def test_a_404_yields_no_page_and_is_not_retryable(db, queue):
    crawler = make_crawler(db, queue, FakeSite())
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/missing"])
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.page is None
    assert outcome.error == "HTTP 404" and outcome.retryable is False


def test_a_5xx_is_reported_as_retryable_so_the_queue_backs_off(db, queue):
    site = FakeSite({ROOT + "/p": FetchResult(status=503, error="HTTP 503",
                                              retryable=True)})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.retryable is True and outcome.page is None


def test_a_fetcher_that_raises_becomes_a_retryable_outcome_not_an_exception(db, queue):
    class Exploding:
        def fetch(self, url, **kw):
            raise RuntimeError("socket exploded")

    crawler = make_crawler(db, queue, FakeSite())
    crawler.fetcher = Exploding()
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.retryable is True
    assert "socket exploded" in outcome.error


def test_malformed_html_still_produces_a_row(db, queue):
    site = FakeSite({ROOT + "/p": "<html><body><div><p>unclosed forever"})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/p"])
    assert crawler.process(lease_one(queue, job_id)).page is not None


def test_a_non_html_body_is_stored_without_markdown(db, queue):
    site = FakeSite({ROOT + "/manual.pdf": FetchResult(
        status=200, body=b"%PDF-1.7 binary", content_type="application/pdf")})
    crawler = make_crawler(db, queue, site)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/manual.pdf"])
    row = crawler.process(lease_one(queue, job_id)).page
    assert row["content_type"] == "application/pdf"
    assert row["markdown"] == ""
    assert row["bytes_fetched"] == len(b"%PDF-1.7 binary")
    assert row["content_hash"], "a PDF still gets a change-detection hash"


# ==========================================================================
# Wiring
# ==========================================================================


DOCS_ROOT = "https://docs.example/documentation/"


def _sitemap_serving(*locs: str):
    """A fetch callable that answers every request with a sitemap of `locs`."""
    body = ('<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            + "".join(f"<url><loc>{loc}</loc></url>" for loc in locs)
            + "</urlset>")

    def fetch(url: str, **kw) -> FetchResult:
        return FetchResult(url=url, status=200, body=body.encode(),
                           content_type="application/xml")
    return fetch


def _seeded(crawler: Crawler, queue: CrawlQueue, db) -> list[str]:
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    return sorted(i.normalized_url for i in queue.items(job_id))


def test_a_root_url_with_a_path_does_not_seed_outside_that_path(db, queue):
    """The reported bug. A site-wide sitemap seeds every section at depth 0,
    `_enforce_page_cap` trims whatever exceeds `max_pages`, and so a crawl of
    `/documentation/` came back holding one documentation page and 29 blog
    posts — the frontier having been decided by the order of an XML file."""
    crawler = make_crawler(db, queue, FakeSite(), root=DOCS_ROOT)
    crawler.sitemaps = SitemapFetcher(
        _sitemap_serving("https://docs.example/documentation/triggers",
                         "https://docs.example/documentation/windowing",
                         "https://docs.example/blog/release-2.62.0",
                         "https://docs.example/case-studies/acme",
                         "https://docs.example/categories/blog"),
        url_filter=crawler.in_scope)
    assert _seeded(crawler, queue, db) == [
        "https://docs.example/documentation",
        "https://docs.example/documentation/triggers",
        "https://docs.example/documentation/windowing",
    ]


def test_a_bare_host_root_still_seeds_the_whole_site(db, queue):
    """The other half of the default: ticking "crawl the whole site" on a bare
    host must keep crawling the whole host, sitemap and all."""
    crawler = make_crawler(db, queue, FakeSite())          # ROOT is a bare host
    crawler.sitemaps = SitemapFetcher(
        _sitemap_serving("https://docs.example/documentation/triggers",
                         "https://docs.example/blog/release-2.62.0"),
        url_filter=crawler.in_scope)
    assert _seeded(crawler, queue, db) == [
        "https://docs.example/",
        "https://docs.example/blog/release-2.62.0",
        "https://docs.example/documentation/triggers",
    ]


def test_links_out_of_the_root_path_are_not_followed(db, queue):
    """Scope has to hold on the link-expansion path too, not only at seeding —
    otherwise the first documentation page walks straight back into the blog."""
    site = FakeSite({
        DOCS_ROOT: page("Docs", "/documentation/triggers", "/blog/release"),
        "https://docs.example/documentation/triggers": page("Triggers"),
        "https://docs.example/blog/release": page("Release notes"),
    })
    crawler = make_crawler(db, queue, site, root=DOCS_ROOT)
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    rows = drain(crawler, queue, job_id)
    assert sorted(r["normalized_url"] for r in rows) == [
        "https://docs.example/documentation",
        "https://docs.example/documentation/triggers",
    ]


def test_a_sibling_path_sharing_a_prefix_is_out_of_scope(db, queue):
    crawler = make_crawler(db, queue, FakeSite(), root=DOCS_ROOT)
    assert crawler.in_scope("https://docs.example/documentation/triggers")
    assert not crawler.in_scope("https://docs.example/documentation-archive/x")


def test_explicit_include_patterns_replace_the_derived_path_scope(db, queue):
    """An operator who states the scope owns it — which makes `["*"]` the
    opt-out that restores host-wide crawling from a deep root URL."""
    crawler = make_crawler(db, queue, FakeSite(), root=DOCS_ROOT,
                           config=CrawlConfig(include_patterns=["*"]))
    assert crawler.path_scope == ""
    assert crawler.in_scope("https://docs.example/blog/release")


def test_a_redirect_out_of_the_root_path_is_still_followed(db, queue):
    """Redirects are gated by `on_site`, not `in_scope`. A rejected hop is a
    hard, non-retryable fetch error, so applying the subtree here would turn a
    site that redirects the pasted URL out of its own subtree (`/docs/` →
    `/en/docs/`) into a crawl that fetches nothing at all."""
    crawler = make_crawler(db, queue, FakeSite(), root=DOCS_ROOT)
    assert not crawler.in_scope("https://docs.example/en/documentation/x")
    assert crawler.on_site("https://docs.example/en/documentation/x")
    assert not crawler.on_site("https://evil.example/x")


def test_a_canonical_pointing_out_of_the_root_path_is_ignored(db, queue):
    """Otherwise a page opts itself — and the crawl — out of the subtree."""
    site = FakeSite({
        DOCS_ROOT: page("Docs", canonical="https://docs.example/blog/release"),
    })
    crawler = make_crawler(db, queue, site, root=DOCS_ROOT)
    job_id = make_job(db, crawler.source.id)
    crawler.seed(job_id)
    outcome = crawler.process(lease_one(queue, job_id))
    assert outcome.page is not None, "the page should be indexed as itself"
    assert "https://docs.example/blog/release" not in {
        i.normalized_url for i in queue.items(job_id)}


def test_in_scope_is_usable_as_the_fetchers_hop_predicate(db, queue):
    crawler = make_crawler(db, queue, FakeSite(),
                           config=CrawlConfig(exclude_patterns=["/private/*"]))
    assert crawler.in_scope(ROOT + "/docs/a")
    assert not crawler.in_scope("https://evil.example/x")
    assert not crawler.in_scope(ROOT + "/private/x")
    assert not crawler.in_scope("javascript:alert(1)")


def test_the_boilerplate_profile_is_shared_across_pages(db, queue):
    profile = BoilerplateProfile()
    site = FakeSite({ROOT + "/": page("Home"), ROOT + "/a": page("A")})
    crawler = make_crawler(db, queue, site, profile=profile)
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, list(site.pages))
    drain(crawler, queue, job_id)
    assert crawler.extractor.profile is profile
    assert profile.to_dict(), "the profile learned nothing across the crawl"


def test_no_robots_gate_means_no_robots_enforcement(db, queue):
    site = FakeSite({ROOT + "/anything": page("X")})
    crawler = make_crawler(db, queue, site)
    assert crawler.robots is None
    job_id = make_job(db, crawler.source.id)
    queue.enqueue(job_id, crawler.source.id, [ROOT + "/anything"])
    assert crawler.process(lease_one(queue, job_id)).page is not None


def test_the_crawler_and_the_queue_agree_on_the_dedupe_key(db):
    """The disagreement `queue.py` warns about: if the queue normalizes
    differently from the crawler, `crawl_queue.normalized_url` and
    `crawl_pages.normalized_url` name different things."""
    queue = CrawlQueue(db, normalize=make_normalizer())
    crawler = make_crawler(db, queue, FakeSite())
    for raw in (ROOT + "/docs/guide/", ROOT + "/docs/guide/index.html",
                ROOT + "/docs/guide?utm_source=x"):
        assert queue.normalize(raw) == crawler.normalize(raw)
