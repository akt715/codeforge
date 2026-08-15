"""The composition root for pull-based sources: one object the API layer holds.

`CrawlService`'s counterpart, and much smaller, because a sync has no fetcher,
no robots gate, no boilerplate profile and no frontier — the per-source state
that forces `CrawlService` to build and cache a bundle per site. An `ItemSource`
is cheap to construct and is built fresh per pass, so there is nothing to cache
and nothing to close on shutdown except the passes themselves.

The important wiring decision is in the constructor: this service takes the
`SourceService`, `JobService` and `ProgressBroker` that `CrawlService` already
owns rather than building its own. Sharing them is what makes
`GET /knowledge/jobs`, `GET /knowledge/jobs/{id}/stream` and the pause/resume
buttons work for a Drive sync with no new endpoint and no new UI — one job
table, one progress feed, two engines behind them.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from codeforge.crawl.models import ACTIVE_JOB_STATES, KB_SCOPES, SYNC_SOURCE_KINDS, KnowledgeSource
from codeforge.sync.base import create_item_source
from codeforge.sync.ingest import ItemIngestor
from codeforge.sync.runner import SyncRunner

log = logging.getLogger("codeforge.sync.service")


class SyncService:
    """Register, sync and inspect pull-based knowledge sources."""

    def __init__(self, db, knowledge, *, sources, jobs, broker=None, settings=None,
                 bus: Any | None = None) -> None:
        self.db = db
        self.knowledge = knowledge
        self.sources = sources
        self.jobs = jobs
        self.broker = broker
        self.settings = settings
        self.bus = bus
        self._runners: dict[str, SyncRunner] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ policy
    @staticmethod
    def handles(kind: str) -> bool:
        """Whether this engine drives a source kind. The API's dispatch calls
        this rather than testing `kind == "website"` from the other side, so
        adding a source kind does not mean editing a condition in app.py."""
        return kind in SYNC_SOURCE_KINDS

    # ----------------------------------------------------------------- sources
    def create_source(self, name: str, *, kind: str, kb_scope: str = "team",
                      location: str = "", config: dict | None = None
                      ) -> KnowledgeSource:
        """Register a source, validating it can actually be built.

        The `ItemSource` is constructed and thrown away here purely for its
        side effect of raising: a folder outside the allowlist or a Drive with
        no credentials should fail the request that created the source, not the
        first sync. `CrawlService.create_source` runs its SSRF check at
        registration for exactly the same reason.
        """
        if not self.handles(kind):
            raise ValueError(f"{kind!r} is not a pull-based source kind; "
                             f"allowed: {list(SYNC_SOURCE_KINDS)}")
        if kb_scope not in KB_SCOPES:
            raise ValueError(f"unknown scope {kb_scope!r}; allowed: {list(KB_SCOPES)}")
        merged = dict(config or {})
        if location:
            merged.setdefault("path" if kind == "local_folder" else "folder_id",
                              location)
        source = self.sources.create(
            kind=kind, name=(name or "").strip() or location or kind,
            root_url=location, kb_scope=kb_scope, config=merged,
            embedding_model=self._embedder_name())
        try:
            self._build_item_source(source).close()
        except Exception:
            self.sources.delete(source.id)      # do not leave an unusable row
            raise
        return source

    def delete_source(self, source_id: str) -> bool:
        """Remove a source, its items, its documents and its vectors.

        `ON DELETE CASCADE` reaches `sync_items`, but it cannot reach the vector
        store — and vectors are the part that keeps answering queries after the
        source is gone. So the documents go first, explicitly.
        """
        source = self.sources.get(source_id)
        for job in self.jobs.list(source_id=source_id):
            if job.state in ACTIVE_JOB_STATES:
                try:
                    self.jobs.request_cancel(job.id)
                except Exception:               # noqa: BLE001 — best effort
                    log.warning("could not cancel job %s while deleting source %s",
                                job.id, source_id)
        self._ingestor(source.kb_scope).forget_source(source_id, source.kb_scope)
        with self._lock:
            self._runners.pop(source_id, None)
        return self.sources.delete(source_id)

    # ------------------------------------------------------------------- sync
    def start(self, source_id: str, *, kind: str = "sync", background: bool = True,
              max_items: int = 0) -> dict:
        """Run a pass. Returns the job immediately in background mode."""
        result = self._runner_for(source_id).start(
            source_id, kind=kind, background=background, max_items=max_items)
        return result.to_dict()

    def sync(self, source_id: str, *, background: bool = True) -> dict:
        return self.start(source_id, kind="sync", background=background)

    # ---------------------------------------------------------------- control
    def pause(self, job_id: str) -> dict:
        return self.jobs.request_pause(job_id).to_dict()

    def cancel(self, job_id: str) -> dict:
        return self.jobs.request_cancel(job_id).to_dict()

    def resume(self, job_id: str, *, background: bool = True) -> dict:
        job = self.jobs.get(job_id)
        return self._runner_for(job.source_id).resume(
            job_id, background=background).to_dict()

    # ----------------------------------------------------------------- status
    def items(self, source_id: str, limit: int = 100) -> list[dict]:
        """The manifest, newest first — what a source card's detail view shows.
        `error` is selected too: a source that indexed 90 of 100 files should be
        able to say which ten and why, rather than reporting a silent shortfall."""
        rows = self.db.query(
            "SELECT external_id, title, url, path, state, error, chunk_count, "
            "bytes, remote_version, first_seen_at, last_seen_at FROM sync_items "
            "WHERE source_id=? ORDER BY last_seen_at DESC LIMIT ?",
            (source_id, limit))
        return [dict(r) for r in rows]

    def counts(self, source_id: str) -> dict[str, int]:
        source = self.sources.get(source_id)
        ingestor = self._ingestor(source.kb_scope)
        return {"items": ingestor.item_count(source_id),
                "chunks": ingestor.chunk_count(source_id)}

    # -------------------------------------------------------------- internals
    def _embedder_name(self) -> str:
        return getattr(getattr(self.knowledge, "embedder", None), "name", "")

    def _ingestor(self, kb_scope: str) -> ItemIngestor:
        return ItemIngestor(self.db, self.knowledge, kb_scope=kb_scope)

    def _build_item_source(self, source: KnowledgeSource):
        return create_item_source(source, self.settings)

    def _runner_for(self, source_id: str) -> SyncRunner:
        """One runner per source, cached only so a resume can find the thread a
        start created — `SyncRunner._is_running_here` is per-instance, and a
        fresh runner would happily launch a second pass over a source that
        already has one."""
        with self._lock:
            runner = self._runners.get(source_id)
            if runner is not None:
                return runner
        source = self.sources.get(source_id)
        runner = SyncRunner(self.jobs, self.sources,
                            self._ingestor(source.kb_scope),
                            self._build_item_source, broker=self.broker)
        with self._lock:
            existing = self._runners.get(source_id)
            if existing is not None:
                return existing
            self._runners[source_id] = runner
        return runner

    # -------------------------------------------------------------- shutdown
    def close(self, join: float = 5.0) -> int:
        """Ask every live pass to stop at its next item boundary. Each job is
        left `paused` with an intact manifest, which the next pass picks up
        cheaply because everything already indexed skips the embedder."""
        with self._lock:
            runners = list(self._runners.values())
        return sum(runner.stop_all(join=join) for runner in runners)
