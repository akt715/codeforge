"""Orchestration: start / sync / pause / resume / cancel, and progress out.

`JobService` owns job state, `CrawlQueue` owns the frontier, `WorkerPool` owns
the leaseholders and `PageIngestor` owns the index. None of them knows about the
others. This module is the one place that does — it is the only thing in the
crawl package that composes them, which is what keeps every one of them
independently testable.

The three responsibilities, and the reasoning behind each:

**Lifecycle.** `start_crawl` creates a job, seeds the frontier through the
crawler, then hands it to a pool. `sync` is the same call with `kind="sync"` and
no re-seed policy of its own — incrementality is not a mode here, it is a
property of `PageIngestor`: an unchanged page costs zero embeddings whether it
was reached by a first crawl or a weekly re-crawl, so there is no second code
path to keep in agreement with the first. `pause`/`resume`/`cancel` are pass-
throughs to `JobService`'s *request* flags, because the worker is the only thing
allowed to act on them (see `worker.py` for where those safe points are).

**Boot recovery.** `resume_interrupted()` is what makes a SIGKILL a non-event.
It runs `JobService.recover_stale()` (jobs whose heartbeat went cold become
`paused`), hands back every dangling lease with `CrawlQueue.resume_pending`, and
optionally restarts a pool for each. This is the crawler's answer to
`PipelineService.recover_after_restart`, generalised from "is my thread alive?"
to "has anybody heartbeated?" — the only form of the question that works when
the crawl fleet is more than one process.

**Progress.** Two shapes, because there are two kinds of consumer.
`progress(job_id)` is a snapshot for a REST GET. `progress_events()` is a
subscription for a stream: the REST layer turns it into SSE, and this module
deliberately knows nothing about SSE, HTTP or JSON framing — no route lives here.
Subscribers are bounded queues that *drop their oldest event* when a slow client
falls behind, which is the only choice that keeps a stalled browser tab from
growing memory inside the crawler; a dropped intermediate progress frame is
invisible to the user because the next one carries absolute counters, not deltas.

Threading stance
----------------
`start_crawl(background=True)` spawns a thread, because an HTTP handler cannot
block for a 20-minute crawl. That is the *only* place this package starts one,
it goes through the injected `spawn` callable, and `background=False` runs the
whole crawl inline — which is what the tests use, so nothing in the suite races
or sleeps. There is no scheduler here and no module-level singleton: something
outside must call `resume_interrupted()` on boot and `sync()` on a timer, the
same stance `jobs.py` takes about `recover_stale`.

Known limitations:
  * One in-flight job per source is enforced by a check-then-create, not by a
    constraint, so two simultaneous `start_crawl` calls for one source can both
    win. The damage is bounded — they get separate frontiers and
    `crawl_pages` is unique on `(source_id, normalized_url)`, so they duplicate
    fetches rather than rows — but it is a real race, and the fix is a unique
    partial index on active jobs, which SQLite supports and this schema does not
    yet have.
  * `pages_total_estimate` starts as the seed count and grows as BFS discovers
    links, so the percentage moves backwards on a big site. That is honest —
    the denominator genuinely is not known — and `Job.percent` returns None
    rather than inventing one when there is no estimate at all.
  * A progress subscriber that is never consumed holds its bounded queue until
    `close()`. The REST layer must close its stream when the client disconnects.
"""

from __future__ import annotations

import logging
import queue as _queue
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from codeforge.crawl.jobs import JobService, SourceService
from codeforge.crawl.models import PAUSED, PENDING, Job
from codeforge.crawl.queue import CrawlQueue
from codeforge.crawl.worker import (CANCELLED_OUT, DEFERRED, DRAINED,
                                    FAILED_OUT, PAUSED_OUT, Crawler, Ingestor,
                                    PoolStats, WorkerPool)

log = logging.getLogger("codeforge.crawl.runner")

#: Events a subscriber can receive. `progress` frames carry absolute counters,
#: so dropping one loses nothing that the next does not restate.
EVENT_STARTED, EVENT_PROGRESS, EVENT_FINISHED = "started", "progress", "finished"


class PoolFactory(Protocol):
    """Builds the pool for one job. Injected so a caller can size concurrency
    per source (a docs site and an API reference deserve different politeness)
    without this module growing a policy for it."""

    def __call__(self, job_id: str, source_id: str) -> WorkerPool: ...


# ------------------------------------------------------------------- progress

class ProgressStream:
    """One subscriber's bounded view of the event feed.

    A `queue.Queue` with a hard cap and *oldest-first* eviction. The alternative
    — an unbounded queue — means one browser tab that stopped reading can grow
    the crawler's memory without limit, and blocking the publisher instead would
    let a slow subscriber throttle the actual crawl. Neither is acceptable, and
    a lost intermediate progress frame is not: every frame carries absolute
    counters.
    """

    def __init__(self, job_id: str = "", maxsize: int = 256):
        self.job_id = job_id
        self.maxsize = max(1, maxsize)
        self.dropped = 0
        self._q: _queue.Queue = _queue.Queue(maxsize=self.maxsize)
        self._closed = threading.Event()

    def offer(self, event: dict) -> None:
        if self._closed.is_set():
            return
        while True:
            try:
                self._q.put_nowait(event)
                return
            except _queue.Full:
                try:
                    self._q.get_nowait()
                    self.dropped += 1
                except _queue.Empty:      # drained by the consumer in between
                    continue

    def close(self) -> None:
        """End the generator. Idempotent, and safe from another thread — the
        sentinel is what wakes a consumer blocked in `get()`."""
        if not self._closed.is_set():
            self._closed.set()
            try:
                self._q.put_nowait(None)
            except _queue.Full:
                pass

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    def events(self, timeout: float | None = None) -> Iterator[dict]:
        """Yield events until the stream is closed.

        `timeout` bounds a single wait, not the stream: on expiry the generator
        returns rather than yielding, so an SSE handler can decide whether to
        send a keep-alive and re-subscribe instead of holding a socket forever.
        """
        while True:
            try:
                event = self._q.get(timeout=timeout) if timeout else self._q.get()
            except _queue.Empty:
                return
            if event is None:
                return
            yield event

    def drain(self) -> list[dict]:
        """Everything queued right now, without blocking. For tests and for a
        client that polls instead of streaming."""
        out = []
        while True:
            try:
                event = self._q.get_nowait()
            except _queue.Empty:
                return out
            if event is None:
                return out
            out.append(event)


class ProgressBroker:
    """Fan-out to `ProgressStream` subscribers and plain callbacks.

    Publishing never raises and never blocks: a crawl must not be able to fail
    because something was watching it.
    """

    def __init__(self, maxsize: int = 256):
        self.maxsize = maxsize
        self._streams: list[ProgressStream] = []
        self._callbacks: list[Callable[[dict], None]] = []
        self._lock = threading.Lock()

    def subscribe(self, job_id: str = "") -> ProgressStream:
        stream = ProgressStream(job_id=job_id, maxsize=self.maxsize)
        with self._lock:
            self._streams.append(stream)
        return stream

    def unsubscribe(self, stream: ProgressStream) -> None:
        stream.close()
        with self._lock:
            if stream in self._streams:
                self._streams.remove(stream)

    def on_event(self, callback: Callable[[dict], None]) -> Callable[[], None]:
        """Register a callback; returns its unsubscribe function (the same shape
        `EventBus.subscribe` uses, so the two are interchangeable to a caller)."""
        with self._lock:
            self._callbacks.append(callback)

        def off() -> None:
            with self._lock:
                if callback in self._callbacks:
                    self._callbacks.remove(callback)
        return off

    def publish(self, event: dict) -> None:
        with self._lock:
            streams = list(self._streams)
            callbacks = list(self._callbacks)
        job_id = event.get("job_id", "")
        for stream in streams:
            if stream.closed:
                self.unsubscribe(stream)
                continue
            if stream.job_id and job_id and stream.job_id != job_id:
                continue
            stream.offer(event)
        for callback in callbacks:
            try:
                callback(event)
            except Exception:                       # noqa: BLE001
                log.exception("crawl progress callback failed")

    def close_all(self) -> None:
        with self._lock:
            streams, self._streams = list(self._streams), []
        for stream in streams:
            stream.close()


# --------------------------------------------------------------------- runner

@dataclass
class StartResult:
    """What a start/sync call returns before the crawl has finished."""

    job: Job
    seeded: int
    thread: threading.Thread | None = None
    stats: PoolStats | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {"job": self.job.to_dict(), "seeded": self.seeded}
        if self.stats is not None:
            out["stats"] = self.stats.to_dict()
        return out


class CrawlRunner:
    """Composes jobs, frontier, crawler, pool and ingestor into one crawl.

    Injected collaborators only — there is no container lookup and no module
    singleton, so the API layer, a CLI and a test all build the same object with
    different parts:

      * `jobs` / `sources` — the control plane and the source registry;
      * `queue` — the durable frontier;
      * `crawler` — seeds the frontier and turns URLs into pages;
      * `ingestor` — turns pages into chunks (optional: a link-check crawl needs
        no embedder);
      * `pool_factory` — builds the `WorkerPool` for a job; defaults to a pool
        sized from the source's own `CrawlConfig.concurrency`;
      * `clock` / `spawn` — time and thread creation, both injected so the tests
        neither sleep nor race;
      * `broker` — progress fan-out.
    """

    def __init__(self, jobs: JobService, sources: SourceService, queue: CrawlQueue,
                 crawler: Crawler, ingestor: Ingestor | None = None, *,
                 pool_factory: PoolFactory | None = None,
                 broker: ProgressBroker | None = None,
                 clock: Callable[[], float] = time.time,
                 spawn: Callable[..., threading.Thread] | None = None,
                 workers: int = 0, lease_batch: int = 0,
                 runner_id: str = ""):
        self.jobs = jobs
        self.sources = sources
        self.queue = queue
        self.crawler = crawler
        self.ingestor = ingestor
        self.broker = broker or ProgressBroker()
        self.clock = clock
        self.spawn = spawn or self._default_spawn
        self.workers = workers
        self.lease_batch = lease_batch
        self.runner_id = runner_id or f"runner-{uuid.uuid4().hex[:8]}"
        self.pool_factory = pool_factory or self._default_pool
        self._pools: dict[str, WorkerPool] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------- lifecycle
    def start_crawl(self, source_id: str, *, kind: str = "crawl",
                    background: bool = True, max_pages: int = 0,
                    pages_total_estimate: int = 0) -> StartResult:
        """Create a job, seed its frontier and run it.

        Seeding happens *before* the pool starts and inside the caller's thread
        even in background mode, so a source with an unreachable root URL fails
        the API call that started it instead of failing silently thirty seconds
        later in a thread nobody is watching.
        """
        source = self.sources.get(source_id)
        active = self._active_job(source_id)
        if active is not None:
            raise ValueError(
                f"job {active.id} is already {active.state} for source {source_id}")

        job = self.jobs.create(source_id, kind=kind,
                               pages_total_estimate=pages_total_estimate)
        try:
            seeded = int(self.crawler.seed(job.id) or 0)
        except Exception as exc:                    # noqa: BLE001
            self.jobs.fail(job.id, f"seeding failed: {exc}"[:500])
            self.sources.update_status(source_id, "error", str(exc)[:500])
            raise
        if seeded and seeded > job.pages_total_estimate:
            job = self.jobs.set_total_estimate(job.id, seeded)
        self.jobs.log(job.id, "info", f"seeded {seeded} URL(s)",
                      detail={"kind": kind, "root_url": source.root_url})
        self.sources.update_status(source_id, "syncing")

        cap = max_pages or int(getattr(source.config, "max_pages", 0) or 0)
        return self._launch(job, source_id, cap, background)

    def sync(self, source_id: str, *, background: bool = True,
             max_pages: int = 0) -> StartResult:
        """Re-crawl a source. Cheap by construction, not by a separate path:
        the frontier is rebuilt but every page whose content hash has not moved
        skips the embedder entirely (`ingest.PageIngestor`), so the cost is
        proportional to what actually changed."""
        return self.start_crawl(source_id, kind="sync", background=background,
                                max_pages=max_pages)

    def _launch(self, job: Job, source_id: str, max_pages: int,
                background: bool) -> StartResult:
        seeded = self.queue.counters(job.id)["total"]
        if not background:
            stats = self._run_job(job.id, source_id, max_pages)
            return StartResult(job=self.jobs.get(job.id), seeded=seeded, stats=stats)
        thread = self.spawn(target=self._run_job, args=(job.id, source_id, max_pages),
                            name=f"crawl-{job.id}", daemon=True)
        with self._lock:
            self._threads[job.id] = thread
        thread.start()
        return StartResult(job=job, seeded=seeded, thread=thread)

    # ------------------------------------------------------------- execution
    def _run_job(self, job_id: str, source_id: str, max_pages: int = 0) -> PoolStats:
        """Claim the job, drain its frontier, then settle its final state.

        The final transition is decided by *why the pool stopped*, never by
        "the loop ended": a pool that stopped because it observed a cancel has
        already had the job moved to `cancelled` by `JobService.observe`, and
        stamping `completed` on top of that is precisely the zombie-job bug that
        `LEGAL_TRANSITIONS` exists to make impossible.
        """
        pool = self.pool_factory(job_id, source_id)
        with self._lock:
            self._pools[job_id] = pool
        stats = PoolStats(job_id=job_id)
        try:
            self.jobs.start(job_id, worker_id=self.runner_id)
            # A previous process may have died holding leases on this frontier;
            # they are worthless now, and waiting out their expiry would stall
            # the resume for `lease_seconds`.
            requeued = self.queue.resume_pending(job_id)
            if requeued:
                self.jobs.log(job_id, "info",
                              f"reclaimed {requeued} lease(s) from a previous run")
            self._emit(EVENT_STARTED, job_id)
            stats = pool.run(job_id, source_id, max_pages=max_pages,
                             on_batch=lambda _s: self._emit(EVENT_PROGRESS, job_id))
            self._settle(job_id, source_id, stats)
        except Exception as exc:                    # noqa: BLE001 — see docstring
            log.exception("crawl job %s crashed", job_id)
            stats.outcome, stats.error = FAILED_OUT, str(exc)[:500]
            self._fail(job_id, source_id, str(exc))
        finally:
            with self._lock:
                self._pools.pop(job_id, None)
                self._threads.pop(job_id, None)
            self._emit(EVENT_FINISHED, job_id, outcome=stats.outcome,
                       error=stats.error)
        return stats

    def _settle(self, job_id: str, source_id: str, stats: PoolStats) -> None:
        """Apply the terminal state the pool's outcome implies."""
        if stats.outcome == DRAINED:
            self._complete(job_id, source_id, stats)
        elif stats.outcome == FAILED_OUT:
            self._fail(job_id, source_id, stats.error or "worker pool failed")
        elif stats.outcome == DEFERRED:
            # Work remains but every URL is serving a backoff penalty. Parking
            # it `paused` is the honest state: `completed` would claim pages
            # were crawled that never were, and leaving it `running` with no
            # worker is the stuck-job lie `recover_stale` exists to clean up.
            self._park(job_id, "stopped with URLs still deferred by backoff")
        elif stats.outcome in (PAUSED_OUT, CANCELLED_OUT):
            pass          # JobService.observe already moved it
        else:             # STOPPED_OUT — process shutdown, job untouched
            self._park(job_id, "worker pool stopped")

    def _complete(self, job_id: str, source_id: str, stats: PoolStats) -> None:
        try:
            self.jobs.complete(job_id)
        except Exception as exc:                    # noqa: BLE001 — lost a race
            log.warning("could not complete job %s: %s", job_id, exc)
            return
        pages, chunks = self._source_counts(source_id)
        embedder = getattr(getattr(self.ingestor, "embedder", None), "name", "")
        self.sources.record_sync(source_id, page_count=pages, chunk_count=chunks,
                                 embedding_model=embedder)
        self.jobs.log(job_id, "info", "crawl complete",
                      detail={"pages": stats.pages_done, "chunks": stats.chunks_written,
                              "skipped": stats.pages_skipped,
                              "failed": stats.pages_failed,
                              "unchanged": stats.pages_unchanged})

    def _fail(self, job_id: str, source_id: str, error: str) -> None:
        try:
            self.jobs.fail(job_id, error[:500])
        except Exception:                           # noqa: BLE001 — already terminal
            log.warning("could not fail job %s (already terminal)", job_id)
        self.sources.update_status(source_id, "error", error[:500])

    def _park(self, job_id: str, reason: str) -> None:
        try:
            self.jobs.transition(job_id, PAUSED, error=reason)
        except Exception:                           # noqa: BLE001 — already terminal
            log.debug("job %s could not be parked (%s)", job_id, reason)

    # --------------------------------------------------------------- control
    def pause(self, job_id: str) -> Job:
        """Ask the worker to stop at its next page boundary. The job stays
        `running` until it acknowledges, so the UI can say "pausing…" rather
        than claiming a pause that has not happened yet."""
        return self.jobs.request_pause(job_id)

    def cancel(self, job_id: str) -> Job:
        """Ask the worker to abandon the job. A job with no live worker is
        cancelled immediately by `JobService`, since nothing would ever observe
        the flag."""
        return self.jobs.request_cancel(job_id)

    def resume(self, job_id: str, *, background: bool = True,
               max_pages: int = 0) -> Job:
        """Clear the pause and put a worker back on the frontier.

        `JobService.request_resume` clears the flag and picks `running` or
        `pending` from the heartbeat alone, which is the best it can do — it
        cannot see whether *this* process is holding the job. This runner can, so
        the decision to start a pool is made here: anything not already running
        under this runner gets one. Starting one for a job that is already
        `running` is harmless (`transition` to the state a job is already in is
        a no-op), and skipping one for a job whose worker is long gone is the
        stuck-forever bug.

        Either way this is a resume, never a restart: `crawl_queue` still holds
        every URL that was not finished.
        """
        job = self.jobs.request_resume(job_id)
        if job.is_terminal or self._is_running_here(job_id):
            return job
        source = self.sources.get(job.source_id)
        cap = max_pages or int(getattr(source.config, "max_pages", 0) or 0)
        self._launch(job, job.source_id, cap, background)
        return self.jobs.get(job_id)

    def stop_all(self, join: float = 0.0) -> int:
        """Graceful process shutdown: ask every live pool to stop after its
        current page. Leases are returned by `WorkerPool.run` on its way out, so
        the frontier is left resumable and no job is marked terminal.

        `join` waits that many seconds for the threads. Zero means fire-and-
        forget, which is right for a SIGTERM handler that has its own deadline.
        """
        with self._lock:
            pools, threads = list(self._pools.values()), list(self._threads.values())
        for pool in pools:
            pool.request_stop()
        if join:
            deadline = time.monotonic() + join
            for thread in threads:
                thread.join(max(0.0, deadline - time.monotonic()))
        return len(pools)

    # -------------------------------------------------------- boot recovery
    def resume_interrupted(self, *, restart: bool = True,
                           background: bool = True) -> list[Job]:
        """Recover jobs orphaned by a crashed process. Call this on boot.

        Two steps, in order. `recover_stale()` demotes every `running` job whose
        heartbeat has gone cold to `paused` — cross-process liveness, which is
        the only kind that works here. Then every non-terminal job gets its
        dangling leases handed back and, with `restart`, a fresh pool.

        `pending` jobs are included: a job created a moment before the process
        died never got a worker at all, and it is exactly as stranded as one that
        lost its worker halfway through.
        """
        self.jobs.recover_stale()
        resumed: list[Job] = []
        for job in self.jobs.list(active_only=True, limit=500):
            if job.cancel_requested:
                self.jobs.request_cancel(job.id)
                continue
            if job.pause_requested:
                continue          # a deliberate pause survives a restart
            if self._is_running_here(job.id):
                continue
            requeued = self.queue.resume_pending(job.id)
            if job.state == PAUSED:
                job = self.jobs.transition(job.id, PENDING)
            log.info("resuming interrupted job %s (%d lease(s) returned)",
                     job.id, requeued)
            self.jobs.log(job.id, "warn", "resumed after process restart",
                          detail={"leases_returned": requeued})
            if restart:
                source = self.sources.get(job.source_id)
                cap = int(getattr(source.config, "max_pages", 0) or 0)
                self._launch(job, job.source_id, cap, background)
            resumed.append(self.jobs.get(job.id))
        return resumed

    # --------------------------------------------------------------- progress
    def progress(self, job_id: str) -> dict[str, Any]:
        """Snapshot for a REST GET: what is done, what is left, and how long.

        `percent` and `eta_seconds` are None rather than zero when they are not
        knowable — a progress bar that invents a denominator is worse than one
        that admits it does not have one (`Job.percent` takes the same stance).
        """
        job = self.jobs.get(job_id)
        counts = self.queue.counters(job_id)
        return {
            "job_id": job.id, "source_id": job.source_id, "kind": job.kind,
            "state": job.state, "error": job.error,
            "pages_done": job.pages_done,
            "pages_total_estimate": job.pages_total_estimate,
            "percent": job.percent, "chunks_written": job.chunks_written,
            "bytes_fetched": job.bytes_fetched, "eta_seconds": job.eta_seconds,
            "throughput_pages_per_sec": self.jobs.throughput(job_id),
            "pause_requested": job.pause_requested,
            "cancel_requested": job.cancel_requested,
            "worker_id": job.worker_id, "heartbeat_at": job.heartbeat_at,
            "started_at": job.started_at, "finished_at": job.finished_at,
            "queue": counts,
            "logs_written": job.log_written, "logs_dropped": job.log_dropped,
        }

    def progress_events(self, job_id: str = "") -> ProgressStream:
        """Subscribe to the live feed. The REST layer turns this into a stream;
        no route lives here.

        Returns the `ProgressStream` rather than a bare generator so the caller
        can `close()` it when the client disconnects — a generator alone gives a
        disconnect handler nothing to hold on to, and the subscription would
        leak until the process exits.
        """
        return self.broker.subscribe(job_id)

    def on_progress(self, callback: Callable[[dict], None]) -> Callable[[], None]:
        """Callback form of the same feed, for in-process consumers (an
        `EventBus` bridge, metrics). Returns its unsubscribe function."""
        return self.broker.on_event(callback)

    def _emit(self, event_type: str, job_id: str, **extra: Any) -> None:
        try:
            payload = self.progress(job_id)
        except KeyError:                            # job deleted mid-crawl
            payload = {"job_id": job_id}
        self.broker.publish({"event": event_type, "job_id": job_id,
                             "ts": self.clock(), **payload, **extra})

    # ---------------------------------------------------------------- helpers
    def _default_pool(self, job_id: str, source_id: str) -> WorkerPool:
        """Pool sized from the source's own crawl config, so politeness is a
        property of the site rather than a global."""
        concurrency = self.workers
        if not concurrency:
            try:
                concurrency = int(self.sources.get(source_id).config.concurrency)
            except (KeyError, TypeError, ValueError):
                concurrency = 0
        return WorkerPool(self.queue, self.jobs, self.crawler, self.ingestor,
                          workers=concurrency or 4,
                          lease_batch=self.lease_batch or 8,
                          clock=self.clock, worker_prefix=f"{self.runner_id}-{job_id[:6]}")

    @staticmethod
    def _default_spawn(target, args=(), name="", daemon=True) -> threading.Thread:
        return threading.Thread(target=target, args=args, name=name, daemon=daemon)

    def _active_job(self, source_id: str) -> Job | None:
        for job in self.jobs.list(source_id=source_id, active_only=True, limit=10):
            return job
        return None

    def _is_running_here(self, job_id: str) -> bool:
        with self._lock:
            thread = self._threads.get(job_id)
            return (job_id in self._pools) or (thread is not None and thread.is_alive())

    def _source_counts(self, source_id: str) -> tuple[int, int]:
        """Pages and chunks currently indexed for a source.

        Read from the tables rather than accumulated in the pool: a resumed job
        contributes only the pages *this run* crawled, and the source's totals
        must describe the whole index, not the last leg of it.
        """
        db = self.queue.db
        pages = db.query_one("SELECT COUNT(*) c FROM crawl_pages WHERE source_id=?",
                             (source_id,))
        chunks = db.query_one(
            "SELECT COUNT(*) c FROM crawl_page_chunks WHERE source_id=?", (source_id,))
        return (int(pages["c"]) if pages else 0, int(chunks["c"]) if chunks else 0)
