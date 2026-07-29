"""Job control plane for crawl / sync / reindex work.

This is the same idiom as `codeforge.ingestion.pipeline`, deliberately: there
should be one way to run a long job in this codebase, not two. The shared
principles are:

* **State lives in SQLite, not in a thread.** `jobs` is to a crawl what
  `pipeline_runs` is to an indexing run, and `crawl_queue` is what `file_tasks`
  is — the durable work list. A restarted process reads both and continues.
* **Terminal states are immutable.** Every write is a compare-and-swap
  (`WHERE id=? AND state=?`), so a control call racing a worker's final write
  cannot resurrect a finished job — the "stuck running" bug that
  `pipeline._set_status` exists to prevent, expressed as an explicit
  transition map instead of a NOT IN guard.
* **Pause/resume/cancel are requests, not kills.** The API sets a flag; the
  worker calls `observe()` at a safe point (between pages, never mid-write) and
  gets back CONTINUE / PAUSE / CANCEL. Nothing here interrupts a thread, so a
  cancel can never tear a half-written page or leave a lease dangling.

Where it differs from the pipeline, and why:

* The pipeline detects orphaned runs by asking "is the worker *thread* alive?",
  which only works because it assumes one server process per DB (it says so).
  A crawl fleet is explicitly multi-worker, so liveness here is a **heartbeat
  column**: `observe()`/`heartbeat()` stamp `heartbeat_at`, and
  `recover_stale()` demotes any `running` job whose heartbeat has gone cold to
  `paused`. That works across processes and machines, and it is the only
  crash-recovery mechanism this module has — a worker that never calls
  `observe()` will look dead, which is intended.
* ETA is measured, not guessed: a sliding window of (timestamp, pages_done)
  samples gives pages/second, and ETA is `remaining / rate`. When there is no
  page-count estimate, or no throughput has been observed yet, ETA is **None**
  rather than a number — see `Job.percent` for the same stance.

Ownership/actor note: there is no users table here; a job inherits its owner
from `knowledge_sources.owner_key_id` (an API key id) and audit trails come
from `security.AuditLog`. The reasoning is written out in `models.py`.

Known limitations:
  * `recover_stale()` must be called by something — a supervisor loop or the
    next API read. Nothing self-schedules in this module, by design: services
    here take collaborators, they do not start threads behind the caller's back.
  * The log counters (`log_seen`/`log_written`/`log_dropped`) are incremented in
    a separate statement from the row insert. Two workers logging at the same
    instant can therefore make the *sampling* decision from a slightly stale
    counter. The consequence is one extra or one missing sampled `info` row,
    which is the cheapest possible failure mode; the hard cap is still enforced.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from codeforge.crawl.models import (ACTIVE_JOB_STATES, CANCELLED, COMPLETED,
                                    FAILED, JOB_KINDS, JOB_STATES, LOG_LEVELS,
                                    PAUSED, PENDING, RUNNING,
                                    TERMINAL_JOB_STATES, CrawlConfig, Job,
                                    JobLog, KnowledgeSource, insert_sql,
                                    new_id)
from codeforge.db import Database

log = logging.getLogger("codeforge.crawl.jobs")

#: The only state changes this system allows. Anything else is a bug in the
#: caller and raises `IllegalTransition` — notably `completed → running`, the
#: transition that turns a finished job into a zombie that reports progress
#: forever. `failed → pending` is the single way back out of a terminal state,
#: and it is a *retry*: it bumps `retry_count` and clears the error.
LEGAL_TRANSITIONS: dict[str, frozenset[str]] = {
    PENDING: frozenset({RUNNING, CANCELLED, FAILED}),
    RUNNING: frozenset({PAUSED, COMPLETED, FAILED, CANCELLED}),
    PAUSED: frozenset({RUNNING, PENDING, CANCELLED, FAILED}),
    COMPLETED: frozenset(),
    FAILED: frozenset({PENDING}),
    CANCELLED: frozenset(),
}

# What `observe()` tells a worker to do at its next safe point.
CONTINUE, PAUSE, CANCEL = "continue", "pause", "cancel"


class IllegalTransition(ValueError):
    """Rejected state change — either not in `LEGAL_TRANSITIONS`, or the row
    moved underneath us (another worker/controller won the race)."""


class SourceService:
    """CRUD for `knowledge_sources`.

    It lives in this module rather than a `sources.py` of its own because it is
    ~60 lines of straight row mapping and every caller that touches it also
    touches jobs (you create a source, then immediately crawl it). Split it out
    the moment it grows retrieval logic.
    """

    def __init__(self, db: Database, clock: Callable[[], float] = time.time):
        self.db = db
        self.clock = clock

    def create(self, kind: str, name: str, root_url: str = "",
               kb_scope: str = "team", owner_key_id: str | None = None,
               config: CrawlConfig | dict | None = None,
               embedding_model: str = "", source_id: str = "") -> KnowledgeSource:
        if isinstance(config, dict):
            config = CrawlConfig.from_json(config)
        now = self.clock()
        source = KnowledgeSource(
            id=source_id or new_id(), kind=kind, name=name, root_url=root_url,
            kb_scope=kb_scope, owner_key_id=owner_key_id,
            config=config or CrawlConfig(), embedding_model=embedding_model,
            status="new", created_at=now, updated_at=now)
        self.db.execute(insert_sql("knowledge_sources", KnowledgeSource.COLUMNS),
                        source.to_row())
        return source

    def get(self, source_id: str) -> KnowledgeSource:
        row = self.db.query_one("SELECT * FROM knowledge_sources WHERE id=?", (source_id,))
        if not row:
            raise KeyError(f"knowledge source {source_id} not found")
        return KnowledgeSource.from_row(row)

    def list(self, kb_scope: str | None = None, kind: str | None = None,
             limit: int = 200) -> list[KnowledgeSource]:
        sql, params = "SELECT * FROM knowledge_sources WHERE 1=1", []
        if kb_scope:
            sql, params = sql + " AND kb_scope=?", params + [kb_scope]
        if kind:
            sql, params = sql + " AND kind=?", params + [kind]
        sql += " ORDER BY created_at DESC LIMIT ?"
        return [KnowledgeSource.from_row(r)
                for r in self.db.query(sql, (*params, limit))]

    def update_status(self, source_id: str, status: str, error: str = "") -> None:
        self.db.execute(
            "UPDATE knowledge_sources SET status=?, error=?, updated_at=? WHERE id=?",
            (status, error or None, self.clock(), source_id))

    def record_sync(self, source_id: str, page_count: int, chunk_count: int,
                    embedding_model: str = "") -> None:
        """Stamp the outcome of a completed crawl. `embedding_model` is recorded
        because re-embedding with a different model invalidates every chunk —
        the same trap `knowledge.upsert_external` guards against."""
        now = self.clock()
        if embedding_model:
            self.db.execute(
                "UPDATE knowledge_sources SET page_count=?, chunk_count=?, "
                "embedding_model=?, last_sync_at=?, updated_at=?, status='ready' WHERE id=?",
                (page_count, chunk_count, embedding_model, now, now, source_id))
        else:
            self.db.execute(
                "UPDATE knowledge_sources SET page_count=?, chunk_count=?, "
                "last_sync_at=?, updated_at=?, status='ready' WHERE id=?",
                (page_count, chunk_count, now, now, source_id))

    def delete(self, source_id: str) -> bool:
        """Relies on `ON DELETE CASCADE` (pages, queue, jobs, chunk links).
        `PRAGMA foreign_keys=ON` is set on every connection in db.py, so this is
        enforced rather than aspirational."""
        cur = self.db.execute("DELETE FROM knowledge_sources WHERE id=?", (source_id,))
        return cur.rowcount > 0


class JobService:
    """Create, observe and transition long-running jobs.

    Collaborators are injected (SOLID/DI, no module singletons):
      * `db` — the `Database` wrapper;
      * `clock` — time source, so crash-recovery and ETA are testable without
        sleeping;
      * `bus` — optional `EventBus`; when present, state changes are published
        as `crawl.job.*` topics for the SSE stream.

    Log bounding (the "100k-page crawl must not write 100k rows" rule) is
    configured here and enforced in `log()`:
      * `warn`/`error` are always written — they are the reason logs exist;
      * the first `log_verbatim_prefix` accepted lines are written in full,
        because setup problems all happen at the start of a job;
      * after that, `debug`/`info` are sampled 1-in-`log_sample_rate`
        deterministically off the `log_seen` counter (no RNG: the same run
        produces the same log, which matters when you are comparing two crawls);
      * `max_logs_per_job` is a hard cap enforced as a ring buffer that evicts
        the oldest `debug`/`info` row first, so errors survive an eviction
        storm;
      * everything suppressed is counted in `jobs.log_dropped`, so the UI can
        say "12,431 lines suppressed" instead of silently lying about what
        happened.
    """

    def __init__(self, db: Database, clock: Callable[[], float] = time.time,
                 bus: Any | None = None, stale_after_seconds: float = 120.0,
                 max_logs_per_job: int = 2000, log_sample_rate: int = 50,
                 log_verbatim_prefix: int = 200,
                 throughput_window_seconds: float = 120.0,
                 throughput_samples: int = 60):
        self.db = db
        self.clock = clock
        self.bus = bus
        self.stale_after_seconds = stale_after_seconds
        self.max_logs_per_job = max(1, max_logs_per_job)
        self.log_sample_rate = max(1, log_sample_rate)
        self.log_verbatim_prefix = max(0, log_verbatim_prefix)
        self.throughput_window_seconds = throughput_window_seconds
        self._samples: dict[str, deque[tuple[float, int]]] = {}
        self._samples_max = max(2, throughput_samples)
        self._lock = threading.Lock()

    # ------------------------------------------------------------- lifecycle
    def create(self, source_id: str, kind: str = "crawl",
               pages_total_estimate: int = 0,
               checkpoint: dict[str, Any] | None = None,
               job_id: str = "") -> Job:
        if kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind {kind!r}; allowed: {list(JOB_KINDS)}")
        job = Job(id=job_id or new_id(), source_id=source_id, kind=kind,
                  state=PENDING, pages_total_estimate=max(0, pages_total_estimate),
                  checkpoint=checkpoint or {}, created_at=self.clock())
        self.db.execute(insert_sql("jobs", Job.COLUMNS), job.to_row())
        self._publish("crawl.job.created", job)
        return job

    def get(self, job_id: str) -> Job:
        row = self.db.query_one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not row:
            raise KeyError(f"job {job_id} not found")
        return Job.from_row(row)

    def list(self, source_id: str | None = None, state: str | None = None,
             active_only: bool = False, limit: int = 50) -> list[Job]:
        sql, params = "SELECT * FROM jobs WHERE 1=1", []
        if source_id:
            sql, params = sql + " AND source_id=?", params + [source_id]
        if state:
            sql, params = sql + " AND state=?", params + [state]
        if active_only:
            sql += f" AND state IN ({','.join('?' * len(ACTIVE_JOB_STATES))})"
            params += list(ACTIVE_JOB_STATES)
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        return [Job.from_row(r) for r in self.db.query(sql, (*params, limit))]

    def transition(self, job_id: str, to_state: str, error: str = "",
                   worker_id: str | None = None) -> Job:
        """Move a job to `to_state`, or raise `IllegalTransition`.

        The write is a compare-and-swap on the state we read, so two callers
        racing (a cancel from the API against a worker's `completed`) cannot
        both win — the loser sees rowcount 0 and raises rather than silently
        overwriting a terminal state.
        """
        if to_state not in JOB_STATES:
            raise ValueError(f"unknown job state {to_state!r}; allowed: {list(JOB_STATES)}")
        job = self.get(job_id)
        if to_state == job.state:
            return job                      # idempotent: re-cancelling is not an error
        if to_state not in LEGAL_TRANSITIONS[job.state]:
            raise IllegalTransition(
                f"job {job_id}: {job.state} → {to_state} is not a legal transition "
                f"(allowed from {job.state}: {sorted(LEGAL_TRANSITIONS[job.state]) or 'nothing — terminal'})")

        now = self.clock()
        sets = ["state=?"]
        params: list[Any] = [to_state]
        if to_state == RUNNING:
            sets += ["started_at=COALESCE(started_at,?)", "heartbeat_at=?",
                     "pause_requested=0", "error=NULL"]
            params += [now, now]
            if worker_id is not None:
                sets.append("worker_id=?")
                params.append(worker_id or None)
        elif to_state in TERMINAL_JOB_STATES:
            sets += ["finished_at=?", "eta_seconds=NULL"]
            params.append(now)
        elif to_state == PENDING:            # retry out of failed, or re-queue
            sets += ["started_at=NULL", "finished_at=NULL", "worker_id=NULL",
                     "heartbeat_at=NULL", "error=NULL", "pause_requested=0",
                     "cancel_requested=0"]
            if job.state == FAILED:
                # `retry_count` counts genuine retries of a *failed* job. Putting
                # a crash-recovered `paused` job back in the pending pool is a
                # resume, not a retry, and must not inflate the count that
                # retry-limit policy reads.
                sets.append("retry_count=retry_count+1")
        if error:
            sets.append("error=?")
            params.append(error[:1000])

        cur = self.db.execute(
            f"UPDATE jobs SET {','.join(sets)} WHERE id=? AND state=?",
            (*params, job_id, job.state))
        if cur.rowcount == 0:
            current = self.get(job_id)
            raise IllegalTransition(
                f"job {job_id}: {job.state} → {to_state} lost a race; "
                f"the job is now {current.state}")
        updated = self.get(job_id)
        self._publish(f"crawl.job.{to_state}", updated)
        if to_state in TERMINAL_JOB_STATES:
            with self._lock:
                self._samples.pop(job_id, None)
        return updated

    def start(self, job_id: str, worker_id: str = "") -> Job:
        """Claim a pending/paused job for `worker_id` and begin heartbeating."""
        return self.transition(job_id, RUNNING, worker_id=worker_id)

    def complete(self, job_id: str) -> Job:
        return self.transition(job_id, COMPLETED)

    def fail(self, job_id: str, error: str) -> Job:
        return self.transition(job_id, FAILED, error=error)

    def retry(self, job_id: str) -> Job:
        """`failed → pending`: the one route back out of a terminal state. Bumps
        `retry_count` and clears the error; the frontier in `crawl_queue` is
        untouched, so a retry resumes rather than restarts."""
        return self.transition(job_id, PENDING)

    # ------------------------------------------------- control *requests*
    def request_pause(self, job_id: str) -> Job:
        """Ask the worker to stop at its next safe point. Not a kill: the state
        stays `running` until the worker acknowledges via `observe()`, so the UI
        can honestly show "pausing…" instead of claiming a paused job whose
        worker is still mid-fetch."""
        return self._set_flag(job_id, "pause_requested", True)

    def request_resume(self, job_id: str) -> Job:
        """Clear the pause request and put the job back in play.

        Which state it lands in depends on whether anyone is still holding it:
        a job with a *fresh* heartbeat has a live worker sitting in its pause
        loop, so it goes straight back to `running` and that worker picks it up.
        A job whose heartbeat is cold (the process was killed while paused, or
        `recover_stale` parked it) has nobody to resume, so it goes to `pending`
        — which is exactly the state a supervisor scans for when handing work to
        a fresh worker. Guessing `running` there would produce a job that looks
        busy forever, which is the failure mode this whole module is built to
        avoid.
        """
        job = self._set_flag(job_id, "pause_requested", False)
        if job.state != PAUSED:
            return job
        if self._is_fresh(job):
            return self.transition(job_id, RUNNING)
        return self.transition(job_id, PENDING)

    def request_cancel(self, job_id: str) -> Job:
        """Ask the worker to abandon the job at its next safe point.

        A job with no live worker (pending, or paused/running with a cold
        heartbeat) is cancelled immediately — nothing is going to observe the
        flag, and leaving it 'pending, cancel_requested' would be a lie.
        """
        job = self._set_flag(job_id, "cancel_requested", True)
        if job.is_terminal:
            return job
        if job.state == PENDING or not self._is_fresh(job):
            return self.transition(job_id, CANCELLED, error="cancelled")
        return job

    def observe(self, job_id: str, heartbeat: bool = True) -> str:
        """Called by the worker at a safe point. Returns CONTINUE/PAUSE/CANCEL
        and applies the state change the answer implies.

        Doubling as the heartbeat is deliberate: the safe points where a worker
        can act on a control request are exactly the moments at which it is
        provably alive, so there is no way for a worker to keep a job looking
        healthy while ignoring a cancel.
        """
        job = self.get(job_id)
        if job.is_terminal:
            return CANCEL
        if job.cancel_requested:
            self.transition(job_id, CANCELLED, error=job.error or "cancelled")
            return CANCEL
        if job.pause_requested:
            if job.state == RUNNING:
                self.transition(job_id, PAUSED)
            return PAUSE
        if job.state == PAUSED:              # resumed while we were parked
            self.transition(job_id, RUNNING)
            return CONTINUE
        if heartbeat:
            self.heartbeat(job_id)
        return CONTINUE

    def heartbeat(self, job_id: str, worker_id: str | None = None) -> None:
        if worker_id is None:
            self.db.execute("UPDATE jobs SET heartbeat_at=? WHERE id=?",
                            (self.clock(), job_id))
        else:
            self.db.execute("UPDATE jobs SET heartbeat_at=?, worker_id=? WHERE id=?",
                            (self.clock(), worker_id or None, job_id))

    def _set_flag(self, job_id: str, column: str, value: bool) -> Job:
        job = self.get(job_id)
        if job.is_terminal:
            # Mirrors pipeline.pause(): a control click on a finished job must
            # not rewrite anything.
            return job
        self.db.execute(f"UPDATE jobs SET {column}=? WHERE id=?", (int(value), job_id))
        return self.get(job_id)

    # ------------------------------------------------------ crash recovery
    def stale_jobs(self, stale_after: float | None = None) -> list[Job]:
        """`running` jobs whose heartbeat has gone cold — i.e. whose worker was
        killed. `COALESCE(heartbeat_at, started_at, created_at)` keeps a job that
        was claimed a millisecond ago from being declared dead before its first
        heartbeat lands."""
        cutoff = self.clock() - (self.stale_after_seconds if stale_after is None else stale_after)
        rows = self.db.query(
            "SELECT * FROM jobs WHERE state=? AND "
            "COALESCE(heartbeat_at, started_at, created_at) < ?", (RUNNING, cutoff))
        return [Job.from_row(r) for r in rows]

    def recover_stale(self, stale_after: float | None = None) -> list[Job]:
        """Park crashed jobs at `paused` so they can be resumed.

        `paused`, not `failed`: nothing is actually wrong with the job — its
        process died — and the frontier in `crawl_queue` is intact, so resuming
        continues from the exact URL boundary it reached. This is the same
        remedy `pipeline.recover_after_restart()` applies to runs stuck in
        `running`, generalised from "my thread is gone" to "nobody has
        heartbeated", which is the only question answerable across processes.

        The dead worker's *leases* are released separately by
        `CrawlQueue.reclaim_expired_leases()` / `resume_pending()` — this
        service deliberately knows nothing about the queue.
        """
        recovered = []
        for job in self.stale_jobs(stale_after):
            age = self.clock() - (job.heartbeat_at or job.started_at or job.created_at)
            try:
                updated = self.transition(
                    job.id, PAUSED,
                    error=f"worker {job.worker_id or '?'} lost: no heartbeat for {age:.0f}s")
            except IllegalTransition:
                continue                     # it finished between the scan and now
            self.db.execute("UPDATE jobs SET worker_id=NULL, pause_requested=0 WHERE id=?",
                            (job.id,))
            self.log(job.id, "warn", "job recovered after worker loss",
                     detail={"worker_id": job.worker_id, "stale_seconds": round(age)})
            log.warning("job %s recovered from lost worker %s (%.0fs stale)",
                        job.id, job.worker_id, age)
            recovered.append(updated)
        return recovered

    def _is_fresh(self, job: Job) -> bool:
        last = job.heartbeat_at or job.started_at or 0.0
        return bool(last) and (self.clock() - last) <= self.stale_after_seconds

    # ----------------------------------------------------------- progress
    def record_progress(self, job_id: str, pages: int = 0, chunks: int = 0,
                        bytes_fetched: int = 0) -> Job:
        """Apply *deltas* (never absolutes): several workers report progress on
        the same job concurrently, and `x = x + ?` is the only form that does
        not lose one of their increments."""
        if pages or chunks or bytes_fetched:
            self.db.execute(
                "UPDATE jobs SET pages_done=pages_done+?, chunks_written=chunks_written+?, "
                "bytes_fetched=bytes_fetched+? WHERE id=?",
                (pages, chunks, bytes_fetched, job_id))
        job = self.get(job_id)
        eta = self._recompute_eta(job)
        if eta != job.eta_seconds:
            self.db.execute("UPDATE jobs SET eta_seconds=? WHERE id=?", (eta, job_id))
            job.eta_seconds = eta
        return job

    def set_total_estimate(self, job_id: str, pages_total_estimate: int) -> Job:
        """Absolute, because a crawl's denominator genuinely moves: BFS keeps
        discovering links, and a sitemap can shrink between syncs. Callers that
        only ever want it to grow should pass `max(old, new)` themselves."""
        self.db.execute("UPDATE jobs SET pages_total_estimate=? WHERE id=?",
                        (max(0, pages_total_estimate), job_id))
        return self.get(job_id)

    def save_checkpoint(self, job_id: str, checkpoint: dict[str, Any]) -> Job:
        """Worker-defined resume cursor (current depth, sitemap offset, …). The
        queue is the real resumability guarantee; this is for the bookkeeping
        that has no row of its own."""
        from codeforge.crawl.models import _dumps
        self.db.execute("UPDATE jobs SET checkpoint_json=? WHERE id=?",
                        (_dumps(checkpoint), job_id))
        return self.get(job_id)

    def throughput(self, job_id: str) -> float | None:
        """Observed pages/second, or None if not enough has been seen yet."""
        with self._lock:
            samples = [s for s in self._samples.get(job_id, ())
                       if s[0] >= self.clock() - self.throughput_window_seconds]
        if len(samples) >= 2:
            dt = samples[-1][0] - samples[0][0]
            dp = samples[-1][1] - samples[0][1]
            if dt > 0 and dp > 0:
                return dp / dt
        return None

    def _recompute_eta(self, job: Job) -> float | None:
        """Remaining pages ÷ observed rate.

        Two estimators, in order of preference: a sliding window of recent
        samples (reacts to a crawl that has slowed down or hit a rate limit),
        and — when this process has no window, e.g. right after a restart
        adopted a running job — the lifetime average since `started_at`. If
        neither is available, or there is no page estimate to subtract from,
        the answer is None. A made-up ETA is worse than no ETA: people plan
        around it.
        """
        now = self.clock()
        with self._lock:
            samples = self._samples.setdefault(job.id, deque(maxlen=self._samples_max))
            samples.append((now, job.pages_done))
            while len(samples) > 1 and samples[0][0] < now - self.throughput_window_seconds:
                samples.popleft()
            windowed = list(samples)
        if job.pages_total_estimate <= 0:
            return None
        remaining = job.pages_total_estimate - job.pages_done
        if remaining <= 0:
            return 0.0

        rate = None
        if len(windowed) >= 2:
            dt = windowed[-1][0] - windowed[0][0]
            dp = windowed[-1][1] - windowed[0][1]
            if dt > 0 and dp > 0:
                rate = dp / dt
        if rate is None and job.started_at and job.pages_done > 0:
            elapsed = now - job.started_at
            if elapsed > 0:
                rate = job.pages_done / elapsed
        if not rate:
            return None
        return round(remaining / rate, 1)

    # --------------------------------------------------------------- logs
    def log(self, job_id: str, level: str, message: str, url: str = "",
            detail: dict[str, Any] | None = None) -> bool:
        """Append a log line, subject to the bounding policy. Returns whether it
        was actually stored.

        The policy (see the class docstring for the reasoning) is applied in
        this order: level → verbatim prefix → deterministic sampling → hard cap
        with priority eviction.
        """
        if level not in LOG_LEVELS:
            raise ValueError(f"unknown log level {level!r}; allowed: {list(LOG_LEVELS)}")
        from codeforge.crawl.models import _dumps

        self.db.execute("UPDATE jobs SET log_seen=log_seen+1 WHERE id=?", (job_id,))
        row = self.db.query_one(
            "SELECT log_seen, log_written FROM jobs WHERE id=?", (job_id,))
        if row is None:
            raise KeyError(f"job {job_id} not found")
        seen, written = row["log_seen"], row["log_written"]

        important = level in ("warn", "error")
        keep = (important
                or written < self.log_verbatim_prefix
                or seen % self.log_sample_rate == 0)
        if not keep:
            self.db.execute("UPDATE jobs SET log_dropped=log_dropped+1 WHERE id=?", (job_id,))
            return False

        self.db.execute(
            "INSERT INTO job_logs (job_id, ts, level, message, url, detail_json) "
            "VALUES (?,?,?,?,?,?)",
            (job_id, self.clock(), level, message[:2000], url or None, _dumps(detail)))
        self.db.execute("UPDATE jobs SET log_written=log_written+1 WHERE id=?", (job_id,))
        self._enforce_log_cap(job_id, written + 1)
        return True

    def _enforce_log_cap(self, job_id: str, written: int) -> None:
        """Ring buffer with priority: evict the oldest `debug`/`info` rows first
        so that a job which fails after a million chatty lines still has its
        errors. Only when nothing unimportant is left do errors themselves start
        rolling off — a bounded table is the requirement, and 'keep the oldest
        errors forever' is not a bound."""
        overflow = written - self.max_logs_per_job
        if overflow <= 0:
            return
        cur = self.db.execute(
            "DELETE FROM job_logs WHERE id IN ("
            "  SELECT id FROM job_logs WHERE job_id=? "
            "  ORDER BY (level IN ('warn','error')) ASC, id ASC LIMIT ?)",
            (job_id, overflow))
        evicted = cur.rowcount
        if evicted:
            self.db.execute(
                "UPDATE jobs SET log_written=log_written-?, log_dropped=log_dropped+? WHERE id=?",
                (evicted, evicted, job_id))

    def logs(self, job_id: str, level: str | None = None, limit: int = 200,
             since_id: int = 0) -> list[JobLog]:
        sql = "SELECT * FROM job_logs WHERE job_id=? AND id>?"
        params: list[Any] = [job_id, since_id]
        if level:
            sql, params = sql + " AND level=?", params + [level]
        sql += " ORDER BY id DESC LIMIT ?"
        return [JobLog.from_row(r) for r in self.db.query(sql, (*params, limit))]

    def log_stats(self, job_id: str) -> dict[str, int]:
        job = self.get(job_id)
        return {"seen": job.log_seen, "written": job.log_written,
                "dropped": job.log_dropped, "cap": self.max_logs_per_job}

    # ------------------------------------------------------------- helpers
    def _publish(self, topic: str, job: Job) -> None:
        if self.bus is None:
            return
        try:
            self.bus.publish(topic, job_id=job.id, source_id=job.source_id,
                             state=job.state, kind=job.kind)
        except Exception:                    # a dead subscriber must not fail a job
            log.exception("event publish failed for %s", topic)
