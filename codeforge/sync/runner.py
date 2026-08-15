"""Drives one sync pass: enumerate, index what changed, prune what vanished.

`CrawlRunner`'s counterpart, and deliberately the same shape — create a job,
claim it, do the work observing control requests at safe points, settle the
terminal state from *why the work stopped* rather than from "the loop ended".
Reusing `JobService` and `ProgressBroker` unchanged is what makes the existing
progress endpoint, the NDJSON stream and the pause/resume buttons work for a
Drive sync without a line of new UI.

Two things here have no crawl equivalent, and both come from the same property
— that a sync can see its whole source at once:

**Enumeration is materialised.** The item list is built in full before any
indexing starts. That costs memory proportional to the file count (a 50k-item
Drive is a few MB of `SyncItem`), and it buys two things worth more than that:
a real denominator for the progress bar from the first indexed item rather than
the last, and the complete key set that makes the next point possible at all.

**Deletions are pruned.** A file removed from Drive or from the folder has its
document and its vectors dropped. This only happens after a pass that ran to
*completion* — never after a failure, a cancel or a pause. A Drive API blip
that truncates enumeration would otherwise read as "the user deleted everything"
and wipe the index, which is the single most destructive thing this package
could do.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from codeforge.crawl.jobs import CANCEL, PAUSE, JobService, SourceService
from codeforge.crawl.models import Job
from codeforge.crawl.runner import EVENT_FINISHED, EVENT_PROGRESS, EVENT_STARTED, ProgressBroker, StartResult
from codeforge.sync.base import ItemSource
from codeforge.sync.ingest import ItemIngestor, ItemResult

log = logging.getLogger("codeforge.sync.runner")

#: Why a pass stopped. Mirrors `crawl.worker`'s outcome vocabulary.
DRAINED, PAUSED_OUT, CANCELLED_OUT, FAILED_OUT = (
    "drained", "paused", "cancelled", "failed")

#: How often to check for a pause/cancel while enumerating. Enumeration can run
#: for minutes on a large Drive before the first item is indexed, and a cancel
#: that is only observed after it finishes is a cancel button that does nothing.
ENUMERATE_OBSERVE_EVERY = 100

#: Progress frames per N indexed items. One frame per item would publish 50,000
#: events for a large Drive; the bounded subscriber queues would drop most of
#: them anyway, and every frame carries absolute counters so batching loses
#: nothing but noise.
PROGRESS_EVERY = 10

#: Ceiling on items per source, applied when the source config asks for none.
#: Bounds cost the way `MAX_PAGES_CEILING` does for crawls.
DEFAULT_MAX_ITEMS = 5_000


@dataclass
class SyncStats:
    """What one pass did. Every counter is reported in the completion log, so
    "0 added" is always accompanied by the reason — skipped, unchanged, failed."""

    job_id: str = ""
    outcome: str = DRAINED
    error: str = ""
    seen: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    skipped: int = 0
    failed: int = 0
    pruned: int = 0
    chunks: int = 0
    bytes: int = 0
    truncated: bool = False
    reasons: dict[str, int] = field(default_factory=dict)

    @property
    def indexed(self) -> int:
        return self.added + self.updated

    def to_dict(self) -> dict[str, Any]:
        return {"job_id": self.job_id, "outcome": self.outcome, "error": self.error,
                "seen": self.seen, "added": self.added, "updated": self.updated,
                "unchanged": self.unchanged, "skipped": self.skipped,
                "failed": self.failed, "pruned": self.pruned, "chunks": self.chunks,
                "bytes": self.bytes, "truncated": self.truncated,
                "reasons": dict(self.reasons)}


class SyncRunner:
    """One pass over one pull-based source.

    Injected collaborators only, matching `CrawlRunner`: `jobs`/`sources` are the
    control plane and registry, `ingestor` turns items into vectors,
    `source_factory` builds the `ItemSource` for a row, `clock`/`spawn` are
    injected so tests neither sleep nor race, and `broker` is the *same*
    `ProgressBroker` the crawl runner publishes to — sharing it is what lets one
    stream endpoint serve both engines.
    """

    def __init__(self, jobs: JobService, sources: SourceService,
                 ingestor: ItemIngestor,
                 source_factory: Callable[[Any], ItemSource], *,
                 broker: ProgressBroker | None = None,
                 clock: Callable[[], float] = time.time,
                 spawn: Callable[..., threading.Thread] | None = None,
                 runner_id: str = ""):
        self.jobs = jobs
        self.sources = sources
        self.ingestor = ingestor
        self.source_factory = source_factory
        self.broker = broker or ProgressBroker()
        self.clock = clock
        self.spawn = spawn or self._default_spawn
        self.runner_id = runner_id or f"sync-{uuid.uuid4().hex[:8]}"
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _default_spawn(**kwargs) -> threading.Thread:
        return threading.Thread(**kwargs)

    # ------------------------------------------------------------- lifecycle
    def start(self, source_id: str, *, kind: str = "sync",
              background: bool = True, max_items: int = 0) -> StartResult:
        """Create a job and run a pass.

        The `ItemSource` is constructed *here*, in the caller's thread, before
        the job is created — so a folder outside the allowlist or a Drive with
        no credentials fails the API call that asked for the sync, with a
        message naming the fix, rather than thirty seconds later in a thread
        nobody is watching. That is the same bargain `CrawlRunner.start_crawl`
        makes by seeding the frontier synchronously.

        Enumeration is *not* done here: it is the expensive half on a large
        Drive, and blocking an HTTP request on it would trade one failure mode
        for a worse one.
        """
        source = self.sources.get(source_id)
        active = self._active_job(source_id)
        if active is not None:
            raise ValueError(
                f"job {active.id} is already {active.state} for source {source_id}")

        item_source = self.source_factory(source)      # raises ValueError, eagerly
        job = self.jobs.create(source_id, kind=kind)
        self.jobs.log(job.id, "info", f"{source.kind} sync queued",
                      detail={"kind": kind, **item_source.describe()})
        self.sources.update_status(source_id, "syncing")

        cap = max_items or self._max_items(source)
        if not background:
            stats = self._run_job(job.id, source_id, item_source, cap)
            return StartResult(job=self.jobs.get(job.id), seeded=stats.seen)
        thread = self.spawn(target=self._run_job,
                            args=(job.id, source_id, item_source, cap),
                            name=f"sync-{job.id}", daemon=True)
        with self._lock:
            self._threads[job.id] = thread
        thread.start()
        # `seeded` is 0 rather than a guess: for a sync the count is not known
        # until enumeration finishes, and inventing one would put a number in
        # the UI that the first progress frame contradicts.
        return StartResult(job=job, seeded=0, thread=thread)

    # ------------------------------------------------------------- execution
    def _run_job(self, job_id: str, source_id: str, item_source: ItemSource,
                 max_items: int) -> SyncStats:
        stats = SyncStats(job_id=job_id)
        try:
            self.jobs.start(job_id, worker_id=self.runner_id)
            self._emit(EVENT_STARTED, job_id)
            self._pass(job_id, source_id, item_source, max_items, stats)
            self._settle(job_id, source_id, stats)
        except Exception as exc:
            log.exception("sync job %s crashed", job_id)
            stats.outcome, stats.error = FAILED_OUT, str(exc)[:500]
            self._fail(job_id, source_id, str(exc))
        finally:
            try:
                item_source.close()
            except Exception:
                log.debug("closing item source for job %s failed", job_id, exc_info=True)
            with self._lock:
                self._threads.pop(job_id, None)
            self._emit(EVENT_FINISHED, job_id, outcome=stats.outcome,
                       error=stats.error, stats=stats.to_dict())
        return stats

    def _pass(self, job_id: str, source_id: str, item_source: ItemSource,
              max_items: int, stats: SyncStats) -> None:
        started_at = self.clock()
        items = self._enumerate(job_id, item_source, max_items, stats)
        if stats.outcome != DRAINED:                   # cancelled while listing
            return
        stats.seen = len(items)
        self.jobs.set_total_estimate(job_id, len(items))
        self.jobs.log(job_id, "info", f"enumerated {len(items)} item(s)",
                      detail={"truncated": stats.truncated, "max_items": max_items})

        manifest = self.ingestor.manifest(source_id)
        scope = self.ingestor.kb_scope
        for index, item in enumerate(items):
            action = self.jobs.observe(job_id)
            if action == CANCEL:
                stats.outcome = CANCELLED_OUT
                return
            if action == PAUSE:
                stats.outcome = PAUSED_OUT
                return

            known = manifest.get(item.external_id)
            if self.ingestor.is_current(known, item):
                # Gate 1: the remote version has not moved. No read, no embed.
                # The stamp is not optional — see `ItemIngestor.touch`.
                self.ingestor.touch(source_id, item.external_id)
                stats.unchanged += 1
                self.jobs.record_progress(job_id, pages=1)
                self._maybe_emit(job_id, index)
                continue

            try:
                text = item_source.read(item)
            except Exception as exc:                   # noqa: BLE001 — per item
                # One unreadable file must not fail a sync of four hundred. The
                # failure is counted and logged against the item; a source that
                # is *wholly* broken shows up as every item failing, which
                # `_settle` turns into a failed job.
                stats.failed += 1
                self._count_reason(stats, type(exc).__name__)
                self.jobs.log(job_id, "warn", f"could not read {item.title}",
                              url=item.url, detail={"error": str(exc)[:300]})
                self.jobs.record_progress(job_id, pages=1)
                continue

            result = self.ingestor.ingest(source_id, item, text, job_id=job_id,
                                          kb_scope=scope, known=known)
            self._tally(stats, result)
            self.jobs.record_progress(job_id, pages=1, chunks=result.chunks,
                                      bytes_fetched=result.bytes)
            self._maybe_emit(job_id, index)

        if stats.failed and not (stats.indexed or stats.unchanged or stats.skipped):
            # Everything failed. That is not a completed sync with a few bad
            # files — it is a broken source (expired token, revoked share), and
            # calling it `completed` would also let pruning wipe the index.
            raise RuntimeError(
                f"every item failed ({stats.failed}); source is unreachable or "
                f"unauthorised: {self._top_reason(stats)}")

        if stats.truncated:
            # We did not see the whole source, so "not seen" does not mean "not
            # there". Pruning here would delete every file past the cap.
            self.jobs.log(job_id, "warn",
                          "skipping prune: enumeration hit the item cap")
        else:
            stats.pruned = self._prune(job_id, source_id, started_at, item_source)

    def _enumerate(self, job_id: str, item_source: ItemSource, max_items: int,
                   stats: SyncStats) -> list:
        """Materialise the item list, observing cancels as it goes."""
        items = []
        for item in item_source.enumerate():
            if len(items) >= max_items:
                stats.truncated = True
                self.jobs.log(job_id, "warn",
                              f"stopped enumerating at the {max_items}-item cap; "
                              "raise max_items on the source to index the rest")
                break
            items.append(item)
            if len(items) % ENUMERATE_OBSERVE_EVERY == 0:
                action = self.jobs.observe(job_id)
                if action == CANCEL:
                    stats.outcome = CANCELLED_OUT
                    return items
                if action == PAUSE:
                    stats.outcome = PAUSED_OUT
                    return items
                self._emit(EVENT_PROGRESS, job_id, enumerated=len(items))
        return items

    def _prune(self, job_id: str, source_id: str, started_at: float,
               item_source: ItemSource) -> int:
        """Delete items the source no longer has.

        Only reached from a pass that ran to completion — the caller's control
        flow guarantees it, and `_settle` never prunes. Truncated enumeration
        also disqualifies a pass: hitting the item cap means we did not see the
        whole source, so "not seen" does not mean "not there".
        """
        source = self.sources.get(source_id)
        if not bool(source.config.extra.get("prune_deleted", True)):
            return 0
        if getattr(item_source, "partial", False):
            self.jobs.log(job_id, "warn", "skipping prune: enumeration was partial")
            return 0
        stale = self.ingestor.stale_items(source_id, started_at)
        if not stale:
            return 0
        pruned = 0
        for external_id in stale:
            if self.ingestor.forget(source_id, external_id, self.ingestor.kb_scope):
                pruned += 1
        self.jobs.log(job_id, "info", f"pruned {pruned} deleted item(s)",
                      detail={"external_ids": stale[:20], "total": len(stale)})
        log.info("source %s: pruned %d item(s) no longer present", source_id, pruned)
        return pruned

    # --------------------------------------------------------------- settle
    def _settle(self, job_id: str, source_id: str, stats: SyncStats) -> None:
        if stats.outcome == DRAINED:
            self._complete(job_id, source_id, stats)
        elif stats.outcome == FAILED_OUT:
            self._fail(job_id, source_id, stats.error or "sync failed")
        # PAUSED_OUT / CANCELLED_OUT: `JobService.observe` already moved the job,
        # and stamping a terminal state on top of that is the zombie-job bug
        # `LEGAL_TRANSITIONS` exists to make impossible.

    def _complete(self, job_id: str, source_id: str, stats: SyncStats) -> None:
        try:
            self.jobs.complete(job_id)
        except Exception as exc:                       # noqa: BLE001 — lost a race
            log.warning("could not complete sync job %s: %s", job_id, exc)
            return
        embedder = getattr(getattr(self.ingestor.knowledge, "embedder", None),
                           "name", "")
        self.sources.record_sync(source_id,
                                 page_count=self.ingestor.item_count(source_id),
                                 chunk_count=self.ingestor.chunk_count(source_id),
                                 embedding_model=embedder)
        self.jobs.log(job_id, "info", "sync complete", detail=stats.to_dict())

    def _fail(self, job_id: str, source_id: str, error: str) -> None:
        try:
            self.jobs.fail(job_id, error[:500])
        except Exception:                              # noqa: BLE001 — already terminal
            log.warning("could not fail sync job %s (already terminal)", job_id)
        self.sources.update_status(source_id, "error", error[:500])

    # -------------------------------------------------------------- control
    def pause(self, job_id: str) -> Job:
        return self.jobs.request_pause(job_id)

    def cancel(self, job_id: str) -> Job:
        return self.jobs.request_cancel(job_id)

    def resume(self, job_id: str, *, background: bool = True) -> Job:
        """Clear the pause and run a fresh pass.

        Honest naming: unlike a crawl, this is a *restart*, not a resume. A
        crawl can resume because `crawl_queue` durably holds the URLs it had not
        reached; a sync has no frontier, because re-enumerating is cheap and the
        alternative (persisting a snapshot of a Drive listing) would resume from
        a stale view of the source. The cost is bounded by the same incremental
        gates that make any re-sync cheap: everything already indexed is skipped
        without an embed, so a resumed pass pays only for what it had left.
        """
        job = self.jobs.request_resume(job_id)
        if job.is_terminal or self._is_running_here(job_id):
            return job
        source = self.sources.get(job.source_id)
        item_source = self.source_factory(source)
        cap = self._max_items(source)
        if not background:
            self._run_job(job_id, job.source_id, item_source, cap)
            return self.jobs.get(job_id)
        thread = self.spawn(target=self._run_job,
                            args=(job_id, job.source_id, item_source, cap),
                            name=f"sync-{job_id}", daemon=True)
        with self._lock:
            self._threads[job_id] = thread
        thread.start()
        return self.jobs.get(job_id)

    def stop_all(self, join: float = 0.0) -> int:
        """Ask live passes to stop at their next item boundary, leaving each job
        `paused` with an intact manifest. Nothing is interrupted mid-write."""
        with self._lock:
            job_ids = list(self._threads)
        for job_id in job_ids:
            try:
                self.jobs.request_pause(job_id)
            except Exception:
                log.debug("could not pause sync job %s", job_id, exc_info=True)
        if join:
            for job_id in job_ids:
                with self._lock:
                    thread = self._threads.get(job_id)
                if thread is not None and thread.is_alive():
                    thread.join(join)
        return len(job_ids)

    # ------------------------------------------------------------- internals
    def _active_job(self, source_id: str) -> Job | None:
        jobs = self.jobs.list(source_id=source_id, active_only=True, limit=1)
        return jobs[0] if jobs else None

    def _is_running_here(self, job_id: str) -> bool:
        with self._lock:
            thread = self._threads.get(job_id)
        return bool(thread and thread.is_alive())

    @staticmethod
    def _max_items(source) -> int:
        raw = source.config.extra.get("max_items") or 0
        return max(1, int(raw)) if raw else DEFAULT_MAX_ITEMS

    @staticmethod
    def _tally(stats: SyncStats, result: ItemResult) -> None:
        bucket = {"added": "added", "updated": "updated", "unchanged": "unchanged",
                  "skipped": "skipped", "empty": "skipped", "error": "failed"}
        attr = bucket.get(result.status, "skipped")
        setattr(stats, attr, getattr(stats, attr) + 1)
        stats.chunks += result.chunks
        stats.bytes += result.bytes
        if result.reason:
            SyncRunner._count_reason(stats, result.reason)

    @staticmethod
    def _count_reason(stats: SyncStats, reason: str) -> None:
        key = reason[:80]
        stats.reasons[key] = stats.reasons.get(key, 0) + 1

    @staticmethod
    def _top_reason(stats: SyncStats) -> str:
        if not stats.reasons:
            return "no reason recorded"
        reason, count = max(stats.reasons.items(), key=lambda kv: kv[1])
        return f"{reason} (×{count})"

    def _maybe_emit(self, job_id: str, index: int) -> None:
        if index % PROGRESS_EVERY == 0:
            self._emit(EVENT_PROGRESS, job_id)

    def progress(self, job_id: str) -> dict:
        """Snapshot in the same shape `CrawlRunner.progress` produces, so the
        stream endpoint and the frontend's `applyFrame` need no special case.
        `queue` is empty rather than absent — a sync has no frontier, and a
        missing key would render as "undefined" in a card built for crawls."""
        job = self.jobs.get(job_id)
        return {**job.to_dict(), "percent": job.percent, "queue": {},
                "throughput_pages_per_sec": self.jobs.throughput(job_id)}

    def _emit(self, event_type: str, job_id: str, **extra: Any) -> None:
        try:
            payload = self.progress(job_id)
        except KeyError:                               # job deleted mid-sync
            payload = {"job_id": job_id}
        self.broker.publish({"event": event_type, "job_id": job_id,
                             "ts": self.clock(), **payload, **extra})
