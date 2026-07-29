"""The crawl worker pool: N leaseholders draining one job's frontier.

A worker is a loop over five steps — lease a small batch from `CrawlQueue`, ask
the `Crawler` to turn each leased URL into a page row, write that row, hand it to
the `PageIngestor`, and settle the lease — with a control check between every
page. Everything interesting about this module is in *where* those checks sit and
in what is deliberately never held in memory.

The row is written *here* rather than by the crawler, and that is the crawler's
own stated division of labour: `process()` never touches the lease, the job
counters or `crawl_pages`, so retry and lease semantics live in exactly one place
and it can be tested with a fake fetcher and no job at all. The corollary is a
subtle obligation this module discharges in `CrawlPageWriter`: the row arrives
with a freshly minted id every fetch, and writing it as an insert-or-replace
would cascade away the page's chunk provenance. Re-crawls preserve the id.

Where the safe points are (pause / cancel)
------------------------------------------
`JobService` models pause and cancel as *requests*: the API sets a flag and a
worker calls `observe()` at a point where acting on it cannot corrupt anything.
This module defines two such points and no others:

  1. **Before leasing a batch.** Nothing is owned yet, so stopping here costs
     nothing at all.
  2. **Between pages, before `Crawler.process`.** The previous page has been
     fully settled — its row written, its chunks indexed, its lease closed — and
     the next one has not been touched.

There is deliberately *no* check inside `process` or inside `ingest`. A page is
fetched, extracted, embedded and linked as one indivisible step, because a
cancel landing between "vectors written" and "link rows written" is exactly the
half-written state `crawl_page_chunks` exists to make impossible. The cost is
latency: a cancel is honoured within one page, not instantly. That is the right
trade for a crawl, where one page is a second or two.

When a worker stops for either reason it simply abandons the rest of its batch.
Once every worker has joined, `run()` calls `CrawlQueue.resume_pending()`, which
hands every still-leased row for the job back to `queued`. So a pause leaves the
frontier exactly as it was minus the pages actually finished — resuming
continues from that boundary — and a cancel stops without a single dangling
lease. If the *process* dies instead of stopping cleanly, the same rows are
recovered by lease expiry (`reclaim_expired_leases`, run at the top of every
`lease()`), so no path silently drops work.

Heartbeat
---------
`observe()` doubles as the heartbeat, which is why liveness is honest here: the
only way a worker keeps its job looking alive is by reaching a point where it
would also have honoured a cancel. A worker that wedges inside a fetch stops
heartbeating, `JobService.recover_stale()` parks the job as `paused`, and its
leases expire back to the queue. `heartbeat_interval` only throttles how often
the timestamp is *written* — the control flags are read on every page regardless,
because a cancel that waits 15 seconds to be noticed is a bug report.

Memory ceiling
--------------
**The pool holds at most `workers * lease_batch` frontier rows plus `workers`
in-flight pages, whatever the size of the frontier.** With the defaults (4
workers, batch of 8) that is 32 `QueueItem` rows — the same 32 whether the job
has 100 URLs queued or 100,000.

It is enforced structurally rather than by a policy anyone has to remember:

  * `CrawlQueue.lease(n, …)` is the *only* way a frontier row enters this
    process, and `n` is never larger than `lease_batch`;
  * a worker does not lease again until it has drained the batch it holds, so
    its own footprint cannot grow past one batch;
  * discovered links never accumulate here. The crawler enqueues them itself and
    reports a count; when a caller hands back URLs instead, they go straight
    through `queue.enqueue()` to SQLite and only the count is kept. A "to
    enqueue later" list is the usual way a BFS crawler ends up with the whole
    site in RAM;
  * nothing here ever SELECTs the frontier without a LIMIT. Progress uses
     `CrawlQueue.counters()`, which returns aggregates.

The page body itself is the real memory cost (a large HTML page plus its
markdown), and exactly `workers` of them exist at once. Raise concurrency, not
`lease_batch`, if you want more throughput; raising `lease_batch` only buys
fewer lease round-trips at the cost of more attempts burned when a worker is
interrupted.

Error isolation
---------------
Every page is processed inside its own `try`. An exception fails *that lease*
(retryable or not, per `IngestError.retryable`) and the worker moves to the next
URL; it never escapes to the loop, and one page that reliably raises therefore
cannot take down the pool. `CrawlQueue` burns an attempt on lease rather than on
failure, so a URL that kills its worker outright is still retired by
`max_attempts` instead of being retried forever.

Known limitations:
  * Pausing costs the leased-but-unprocessed URLs one attempt each, because
    attempts are burned at lease time and `resume_pending` does not roll them
    back (queue.py explains why). Pausing a crawl more times than `max_attempts`
    will retire URLs that were never actually tried. Small `lease_batch` values
    keep the blast radius to a handful of URLs per pause.
  * One pool serves one job. Running several jobs concurrently means several
    pools, and they will contend for SQLite's single writer — see the
    concurrency argument in `queue.py` for where that ceiling is.
  * Progress is recorded once per batch, not once per page, to keep a 100k-page
    crawl from doing 100k ETA recomputations. Live counters therefore lag by up
    to `lease_batch` pages.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from codeforge.crawl.jobs import CANCEL, CONTINUE, PAUSE, JobService
from codeforge.crawl.models import (LEASED, QUEUED, CrawlPage, QueueItem,
                                    insert_sql, new_id)
from codeforge.crawl.queue import CrawlQueue
from codeforge.db import Database

log = logging.getLogger("codeforge.crawl.worker")

#: Concurrent leaseholders. Four is the same default as
#: `Settings.pipeline_concurrency` and `CrawlConfig.concurrency`; well above a
#: handful, SQLite's single writer becomes the bottleneck (queue.py).
DEFAULT_WORKERS = 4

#: URLs claimed per `lease()` call. Small on purpose — see the memory ceiling
#: and the pause-cost limitation above. Larger batches only save lease
#: round-trips.
DEFAULT_LEASE_BATCH = 8

# Why the pool stopped. `DRAINED` is the only one that means "this job is done".
DRAINED, PAUSED_OUT, CANCELLED_OUT = "drained", "paused", "cancelled"
STOPPED_OUT, DEFERRED, FAILED_OUT = "stopped", "deferred", "failed"


# --------------------------------------------------------------- collaborators
#
# These are Protocols, not imports, and that is deliberate: `crawler.py` is
# owned by another component and may not exist yet. Structural typing means the
# real `Crawler` satisfies this with no registration, no base class and no
# import cycle, and the tests here run against a fake that implements exactly
# these three attributes — which is also a useful check that the contract is as
# small as it claims to be.

class PageOutcome(Protocol):
    """What the crawler made of one leased URL.

    Read in this order, because the cases overlap: `error` (the fetch failed —
    `retryable` says whether the URL comes back), then `skipped_reason` (we
    deliberately did not index it: robots, an exclude pattern, a `rel=canonical`
    pointing elsewhere), then `page`. `unchanged` marks a page the crawler
    already knows is current — a 304, or a body whose hash matches the stored
    one — and is what lets a sync skip the embedder entirely.

    `page` is a dict keyed by `crawl_pages` column names and is **not yet
    persisted**: writing it is this pool's job (see `CrawlPageWriter`), because
    the crawler is deliberately free of the lease and row semantics.

    `discovered` is accepted in both shapes the two halves of this package have
    used. An `int` means the crawler already enqueued the links itself, which is
    the right split — filtering by scope, depth and robots is crawl policy, and
    handing back URLs would mean trusting every caller to re-apply it. A
    sequence of URLs means "these are new, enqueue them", which the pool then
    does. Supporting both costs three lines and removes a way for the two
    components to disagree silently.
    """

    page: dict | None
    discovered: int | Sequence[str]
    skipped_reason: str
    unchanged: bool


class Crawler(Protocol):
    def seed(self, job_id: str) -> int: ...

    def process(self, leased: QueueItem) -> PageOutcome: ...


class PageWriter(Protocol):
    """Persists the row `Crawler.process` hands back. Returns the stored row."""

    def upsert(self, page: dict) -> dict: ...


class CrawlPageWriter:
    """Upserts a `crawl_pages` row, **preserving the id of a page we already
    have**.

    This tiny class exists because the obvious implementation is a data-loss
    bug. `Crawler._page_row` mints a fresh `id` for every fetch, and
    `crawl_pages` is unique on `(source_id, normalized_url)` — so an
    `INSERT OR REPLACE` would delete the previous row and insert a new one under
    a new id. `crawl_page_chunks.page_id` is `ON DELETE CASCADE`, so that
    silently takes the page's entire chunk provenance with it. The consequences
    compound: every re-crawl looks like a brand-new page, so an unchanged site
    is fully re-embedded on every sync, and the previous generation of vectors
    is orphaned in the store with nothing left pointing at it — they keep being
    retrieved and can never be deleted.

    So: look the page up by its real identity, keep the id if it is there, and
    UPDATE. Only a genuinely new URL gets an INSERT.
    """

    #: Columns a re-fetch is allowed to change. `id`, `source_id`,
    #: `normalized_url` and `created_at` are identity and history — rewriting
    #: them is what this class exists to prevent.
    MUTABLE = tuple(c for c in CrawlPage.COLUMNS
                    if c not in ("id", "source_id", "normalized_url", "created_at"))

    def __init__(self, db: Database):
        self.db = db

    def upsert(self, page: dict) -> dict:
        source_id = page.get("source_id") or ""
        normalized = page.get("normalized_url") or page.get("url") or ""
        existing = self.db.query_one(
            "SELECT id FROM crawl_pages WHERE source_id=? AND normalized_url=?",
            (source_id, normalized))
        row = dict(page)
        row.setdefault("normalized_url", normalized)
        if existing:
            row["id"] = existing["id"]
            columns = [c for c in self.MUTABLE if c in row]
            if columns:
                self.db.execute(
                    f"UPDATE crawl_pages SET {','.join(f'{c}=?' for c in columns)} "
                    "WHERE id=?",
                    (*(self._value(row, c) for c in columns), row["id"]))
            return row
        row.setdefault("id", new_id("pg_"))
        self.db.execute(
            insert_sql("crawl_pages", CrawlPage.COLUMNS),
            tuple(self._value(row, c) for c in CrawlPage.COLUMNS))
        return row

    @staticmethod
    def _value(row: dict, column: str):
        """Empty strings become NULL, matching `CrawlPage.to_row`, so a column
        means the same thing however the row was built."""
        value = row.get(column)
        if column in ("created_at", "updated_at") and not value:
            return time.time()
        return None if value == "" else value


class Ingestor(Protocol):
    """`PageIngestor` — narrowed to the one method the pool calls."""

    def ingest(self, page: dict, *, job_id: str = "") -> Any: ...


# ---------------------------------------------------------------------- stats

@dataclass
class PoolStats:
    """Outcome of one `WorkerPool.run`.

    `outcome` answers the only question the runner actually has: may this job be
    marked complete? Only `DRAINED` says yes. `PAUSED_OUT`/`CANCELLED_OUT` mean
    `JobService` already moved the job (via `observe`), `DEFERRED` means work
    remains but every URL is serving a backoff penalty, and `FAILED_OUT` carries
    the exception in `error`.
    """

    job_id: str
    outcome: str = DRAINED
    pages_done: int = 0
    pages_failed: int = 0
    pages_skipped: int = 0
    pages_unchanged: int = 0
    chunks_written: int = 0
    bytes_fetched: int = 0
    discovered: int = 0
    batches: int = 0
    leases_returned: int = 0
    error: str = ""
    #: High-water mark of frontier rows this pool held at once. Recorded so the
    #: memory ceiling in the module docstring is a measured property rather than
    #: a claim (the tests assert on it).
    peak_leased: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in
                ("job_id", "outcome", "pages_done", "pages_failed",
                 "pages_skipped", "pages_unchanged", "chunks_written",
                 "bytes_fetched", "discovered", "batches", "leases_returned",
                 "error", "peak_leased")}


class WorkerPool:
    """N workers draining one job's frontier, with observable control points.

    Every collaborator is injected and nothing is constructed here — no clock,
    no thread, no store — so the pool can be driven with a fake crawler and a
    fake clock, and a test never sleeps:

      * `queue` / `jobs` — the durable frontier and the control plane;
      * `crawler` — turns a leased URL into a page (`Crawler` protocol);
      * `ingestor` — turns a page into chunks (`Ingestor`); optional, so a
        fetch-only crawl (a link check, a warm-up pass) needs no embedder;
      * `pages` — writes the row the crawler builds. Defaults to a
        `CrawlPageWriter` over the queue's database; injectable because "how a
        page row is persisted" is exactly the decision the crawler was kept out
        of, and it should not be hard-wired here either;
      * `workers` / `lease_batch` — concurrency and the memory ceiling;
      * `clock` / `sleep` — time. `sleep` is injected because the only waiting
        this module does is idle-polling an empty-but-not-finished frontier, and
        a suite that really sleeps for that is a suite people learn to skip;
      * `heartbeat_interval` — how often `observe()` is asked to stamp
        liveness. Must be comfortably under `JobService.stale_after_seconds` or
        a healthy worker gets declared dead;
      * `max_idle_polls` — how many empty leases to tolerate before concluding
        that whatever remains is not coming (all deferred by backoff, or held by
        a worker that is going to lose its lease).
    """

    def __init__(self, queue: CrawlQueue, jobs: JobService, crawler: Crawler,
                 ingestor: Ingestor | None = None, *,
                 pages: PageWriter | None = None,
                 workers: int = DEFAULT_WORKERS,
                 lease_batch: int = DEFAULT_LEASE_BATCH,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep,
                 heartbeat_interval: float = 15.0,
                 idle_sleep: float = 0.25, max_idle_polls: int = 120,
                 worker_prefix: str = ""):
        self.queue = queue
        self.jobs = jobs
        self.crawler = crawler
        self.ingestor = ingestor
        self.pages = pages if pages is not None else CrawlPageWriter(queue.db)
        self.workers = max(1, int(workers))
        self.lease_batch = max(1, int(lease_batch))
        self.clock = clock
        self.sleep = sleep
        self.heartbeat_interval = max(0.0, float(heartbeat_interval))
        self.idle_sleep = max(0.0, float(idle_sleep))
        self.max_idle_polls = max(1, int(max_idle_polls))
        self.worker_prefix = worker_prefix or f"crawl-{uuid.uuid4().hex[:6]}"
        self._stop = threading.Event()
        self._lock = threading.Lock()

    # ----------------------------------------------------------- memory ceiling
    @property
    def max_resident_items(self) -> int:
        """Upper bound on frontier rows this pool can hold at once.

        Exposed rather than merely documented so callers (and tests) can assert
        against the number instead of trusting the prose.
        """
        return self.workers * self.lease_batch

    # -------------------------------------------------------------------- run
    def request_stop(self) -> None:
        """Ask every worker to finish its current page and stop.

        Graceful shutdown for the *process* (SIGTERM, a redeploy), as distinct
        from pausing the *job*: the job's state is left alone, so a supervisor
        elsewhere can pick it up, and `run()` still returns its leases.
        """
        self._stop.set()

    def run(self, job_id: str, source_id: str = "", *, max_pages: int = 0,
            on_batch: Callable[[PoolStats], None] | None = None) -> PoolStats:
        """Drain `job_id`'s frontier and return why we stopped.

        Blocks until the frontier is empty, a control request is observed, or
        `request_stop()` is called. The caller (`runner.CrawlRunner`) owns the
        job's state transitions; this method only *reads* control requests
        through `observe()` and lets `JobService` apply whatever they imply.

        `max_pages` caps this run, not the job — it is `CrawlConfig.max_pages`,
        enforced here because the pool is the only component that knows how many
        pages have actually been finished.
        """
        job = self.jobs.get(job_id)
        source_id = source_id or job.source_id
        stats = PoolStats(job_id=job_id)
        self._stop.clear()

        if self.workers == 1:
            self._worker_loop(0, job_id, source_id, max_pages, stats, on_batch)
        else:
            with ThreadPoolExecutor(max_workers=self.workers,
                                    thread_name_prefix=self.worker_prefix) as pool:
                futures = [pool.submit(self._worker_loop, i, job_id, source_id,
                                       max_pages, stats, on_batch)
                           for i in range(self.workers)]
                for future in futures:
                    future.result()      # _worker_loop swallows its own errors

        # Graceful shutdown, after every worker has joined: anything still
        # leased belongs to a batch nobody is going to finish, so it goes back
        # to the frontier rather than waiting out a lease expiry.
        stats.leases_returned = self.queue.resume_pending(job_id)
        log.info("pool %s finished job %s: %s (%d pages, %d chunks, %d returned)",
                 self.worker_prefix, job_id, stats.outcome, stats.pages_done,
                 stats.chunks_written, stats.leases_returned)
        return stats

    # ------------------------------------------------------------ worker loop
    def _worker_loop(self, index: int, job_id: str, source_id: str,
                     max_pages: int, stats: PoolStats,
                     on_batch: Callable[[PoolStats], None] | None) -> None:
        """One worker. Never raises: an escape here would leave the pool short a
        leaseholder for the rest of the crawl with nothing in the log to say
        so."""
        worker_id = f"{self.worker_prefix}-{index}"
        last_heartbeat = 0.0
        idle_polls = 0
        try:
            while not self._stop.is_set():
                if max_pages and self._read(stats, "pages_done") >= max_pages:
                    self._finish(stats, DRAINED)
                    return

                # --- safe point 1: nothing leased, nothing owned -------------
                decision, last_heartbeat = self._observe(job_id, last_heartbeat)
                if decision != CONTINUE:
                    self._finish(stats, PAUSED_OUT if decision == PAUSE else CANCELLED_OUT)
                    return

                batch = self.queue.lease(self.lease_batch, worker_id, job_id)
                if not batch:
                    verdict = self._idle(job_id, idle_polls)
                    if verdict is None:
                        idle_polls += 1
                        if self.idle_sleep:
                            self.sleep(self.idle_sleep)
                        continue
                    self._finish(stats, verdict)
                    return
                idle_polls = 0
                self._note_leased(job_id, stats)

                stopped = self._drain_batch(batch, job_id, source_id, worker_id,
                                            stats, max_pages)
                with self._lock:
                    stats.batches += 1
                if on_batch is not None:
                    self._notify(on_batch, stats)
                if stopped is not None:
                    self._finish(stats, stopped)
                    return
        except Exception as exc:                    # noqa: BLE001 — see docstring
            log.exception("crawl worker %s died on job %s", worker_id, job_id)
            self._finish(stats, FAILED_OUT, error=str(exc)[:500])

    def _drain_batch(self, batch, job_id: str, source_id: str, worker_id: str,
                     stats: PoolStats, max_pages: int) -> str | None:
        """Process one leased batch. Returns a stop reason, or None to continue.

        Progress is reported once, at the end, for the whole batch: every
        `record_progress` call rewrites the job row and recomputes the ETA, and
        doing that per page on a 100k-page crawl is a measurable share of the
        crawl.
        """
        pages = chunks = 0
        page_bytes = 0
        stop: str | None = None
        for item in batch:
            # --- safe point 2: the previous page is fully settled ------------
            if self._stop.is_set():
                stop = STOPPED_OUT
                break
            decision = self.jobs.observe(job_id, heartbeat=False)
            if decision == CANCEL:
                stop = CANCELLED_OUT
                break
            if decision == PAUSE:
                stop = PAUSED_OUT
                break
            # `stats.pages_done` is already global and already updated by
            # `_process_one`, so the local counter must not be added to it.
            if max_pages and self._read(stats, "pages_done") >= max_pages:
                stop = DRAINED
                break

            done, wrote, fetched = self._process_one(item, batch.token, job_id,
                                                     source_id, stats)
            pages += done
            chunks += wrote
            page_bytes += fetched

        if pages or chunks or page_bytes:
            self.jobs.record_progress(job_id, pages=pages, chunks=chunks,
                                      bytes_fetched=page_bytes)
        return stop

    def _process_one(self, item: QueueItem, token: str, job_id: str,
                     source_id: str, stats: PoolStats) -> tuple[int, int, int]:
        """One URL, start to finish, inside its own error boundary.

        Returns `(pages, chunks, bytes)` deltas. Every exit path settles the
        lease exactly once — complete, skip or fail — which is what keeps
        "nothing is silently dropped" true even when the crawler misbehaves.
        """
        try:
            outcome = self.crawler.process(item)
            page = getattr(outcome, "page", None)
            error = getattr(outcome, "error", "") or ""
            skipped_reason = getattr(outcome, "skipped_reason", "") or ""

            # Links the crawler found are already in SQLite (it enqueues them
            # itself, transactionally) or are enqueued here — either way the
            # pool keeps a count, never a list. This happens even for a skipped
            # page: "do not index this page" is not "do not follow it".
            with self._lock:
                stats.discovered += self._absorb_discovered(outcome, item, job_id,
                                                            source_id)

            # A *fetch* failure is not a skip. Conflating them would retire a
            # URL that a 503 or a connection reset would have given us on the
            # next attempt, which is how a crawl quietly loses a section of a
            # site during a bad ten minutes.
            if error:
                retryable = bool(getattr(outcome, "retryable", True))
                self.queue.fail(item.id, error=error[:500], retryable=retryable,
                                lease_token=token)
                with self._lock:
                    stats.pages_failed += 1
                self.jobs.log(job_id, "warn", f"fetch failed: {error}"[:500],
                              url=item.url,
                              detail={"retryable": retryable,
                                      "status": getattr(outcome, "status", 0)})
                return 0, 0, 0

            if skipped_reason or page is None:
                self.queue.skip(item.id, skipped_reason or "no page produced",
                                lease_token=token)
                with self._lock:
                    stats.pages_skipped += 1
                self.jobs.log(job_id, "debug", "skipped", url=item.url,
                              detail={"reason": skipped_reason or "no page produced"})
                return 0, 0, 0

            # The crawler builds the row and never writes it, so that lease and
            # row semantics stay in one place. Writing it here — id-preserving,
            # see `CrawlPageWriter` — is that place.
            stored = self.pages.upsert(page)

            chunks = 0
            if getattr(outcome, "unchanged", False):
                # The whole point of the incremental path: a page the crawler
                # already knows is current costs zero embeddings and zero
                # vector writes. `ingest` is not called at all.
                with self._lock:
                    stats.pages_unchanged += 1
            elif self.ingestor is not None:
                result = self.ingestor.ingest(stored, job_id=job_id)
                chunks = int(getattr(result, "chunks", 0) or 0)
                if getattr(result, "status", "") == "unchanged":
                    with self._lock:
                        stats.pages_unchanged += 1
                    chunks = 0

            self.queue.complete(item.id, lease_token=token)
            fetched = int(stored.get("bytes_fetched")
                          or getattr(outcome, "bytes_fetched", 0) or 0)
            with self._lock:
                stats.pages_done += 1
                stats.chunks_written += chunks
                stats.bytes_fetched += fetched
            return 1, chunks, fetched
        except Exception as exc:                    # noqa: BLE001 — isolation
            retryable = bool(getattr(exc, "retryable", True))
            self.queue.fail(item.id, error=str(exc)[:500], retryable=retryable,
                            lease_token=token)
            with self._lock:
                stats.pages_failed += 1
            self.jobs.log(job_id, "warn", f"page failed: {exc}"[:500], url=item.url,
                          detail={"retryable": retryable,
                                  "error_type": type(exc).__name__})
            log.warning("crawl page failed (%s, retryable=%s): %s",
                        item.url, retryable, exc)
            return 0, 0, 0

    def _absorb_discovered(self, outcome: Any, item: QueueItem, job_id: str,
                           source_id: str) -> int:
        """Reconcile the two shapes of `PageOutcome.discovered`.

        An `int` is a report: the crawler already enqueued those links under its
        own scope/depth/robots rules, and re-enqueueing them here would apply
        none of that. A sequence is a request, and the pool enqueues it at
        `item.depth + 1`. Either way what is retained is a number — holding the
        URLs is precisely how a BFS crawler ends up with a whole site in memory.
        """
        discovered = getattr(outcome, "discovered", 0)
        if discovered is None:
            return 0
        if isinstance(discovered, int):
            return max(0, discovered)
        urls = list(discovered)
        if not urls:
            return 0
        return len(self.queue.enqueue(job_id, source_id, urls,
                                      depth=item.depth + 1,
                                      discovered_from=item.url))

    # -------------------------------------------------------------- observing
    def _observe(self, job_id: str, last_heartbeat: float) -> tuple[str, float]:
        """Read the control flags, stamping liveness at most every
        `heartbeat_interval` seconds.

        The throttle is on the *write*, never on the read: the flags are checked
        on every call, so a cancel is honoured at the next page regardless of
        when the last heartbeat landed.
        """
        now = self.clock()
        beat = (now - last_heartbeat) >= self.heartbeat_interval
        decision = self.jobs.observe(job_id, heartbeat=beat)
        return decision, (now if beat else last_heartbeat)

    def _idle(self, job_id: str, idle_polls: int) -> str | None:
        """Decide what an empty lease means. None = keep polling.

        Three distinguishable situations, and conflating them is how crawls end
        up either finishing early or hanging:
          * nothing queued or leased → the frontier really is drained;
          * rows are leased by another worker → wait; it will finish or its lease
            will expire back to us;
          * rows are queued but none are ready → backoff is deferring them.
            Worth waiting for briefly, but we will not sit here for an hour of
            exponential backoff, so after `max_idle_polls` we report `DEFERRED`
            and let the caller decide (it parks the job rather than completing
            it — those URLs have not been crawled).
        """
        counts = self.queue.counters(job_id)
        if counts["remaining"] <= 0:
            return DRAINED
        if idle_polls >= self.max_idle_polls:
            return DEFERRED if counts[QUEUED] else DRAINED
        return None

    # ---------------------------------------------------------------- helpers
    def _note_leased(self, job_id: str, stats: PoolStats) -> None:
        """Record the high-water mark of resident frontier rows.

        A counted assertion beats a comment: `peak_leased` is what the test suite
        checks against `max_resident_items` to prove the ceiling holds under a
        large frontier.
        """
        row = self.db_leased(job_id)
        with self._lock:
            if row > stats.peak_leased:
                stats.peak_leased = row

    def db_leased(self, job_id: str) -> int:
        """Frontier rows currently leased for this job — an aggregate, never the
        rows themselves."""
        return self.queue.counters(job_id)[LEASED]

    def _read(self, stats: PoolStats, attr: str) -> int:
        with self._lock:
            return int(getattr(stats, attr))

    def _finish(self, stats: PoolStats, outcome: str, error: str = "") -> None:
        """First non-`DRAINED` reason wins.

        With several workers, one may drain the frontier at the same instant
        another observes a cancel. Reporting "drained" there would let the runner
        mark a cancelled job complete, which `LEGAL_TRANSITIONS` would then
        refuse — so the more specific answer is kept.
        """
        with self._lock:
            if outcome != DRAINED and stats.outcome == DRAINED:
                stats.outcome = outcome
                stats.error = error or stats.error
            elif outcome == FAILED_OUT:
                stats.outcome = FAILED_OUT
                stats.error = error or stats.error

    @staticmethod
    def _notify(callback: Callable[[PoolStats], None], stats: PoolStats) -> None:
        """A progress subscriber must never be able to fail a crawl."""
        try:
            callback(stats)
        except Exception:                           # noqa: BLE001
            log.exception("crawl progress callback failed")
