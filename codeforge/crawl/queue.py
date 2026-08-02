"""The crawl frontier: a durable, leasable work queue over `crawl_queue`.

This table is the resumability guarantee. A crawl holds no state in memory that
matters: every URL that has been discovered, tried, deferred or finished is a
row, so a process killed with SIGKILL loses only the handful of fetches that
were in flight — their leases expire and the rows go back to `queued`. Restart
the worker and it continues from the same frontier. That mirrors
`file_tasks` in `codeforge.ingestion.pipeline` (per-item durable work list,
statuses, attempt counts) extended with the two things a *distributed* crawl
needs and a single-threaded file walk does not: leases and backoff.

Concurrency argument (why this is safe with many workers on one SQLite file)
---------------------------------------------------------------------------
`Database` opens every connection with `journal_mode=WAL`, `foreign_keys=ON`
and `busy_timeout=5000` (db.py). On top of that:

1. **Claiming is one statement.** `lease()` issues a single
   `UPDATE … WHERE id IN (SELECT … WHERE state='queued' … LIMIT n)`. SQLite
   allows exactly one writer at a time and runs a bare statement in its own
   implicit transaction holding the write lock, so the sub-SELECT and the
   UPDATE cannot be interleaved by another writer. There is no read-then-write
   window, which is precisely the race that makes the naive
   "SELECT ids, then UPDATE them" version hand the same URL to two workers.
2. **Each lease carries a unique token.** The claim stamps `lease_token`, and
   the worker reads its rows back with `WHERE lease_token=?`. Without it, a
   worker would have to re-select by `worker_id`, which silently picks up rows
   from its own *earlier*, still-open lease.
3. **Leases expire; nothing is ever stuck.** `lease_expires_at` is advisory —
   `reclaim_expired_leases()` (called at the top of every `lease()`) returns
   rows from workers that died or hung to `queued`. The cost of a lease that
   expires while its worker is merely slow is a duplicate fetch, never a lost
   URL. Since `crawl_pages` is keyed by `(source_id, normalized_url)`, that
   duplicate fetch is an idempotent upsert, not a duplicate page.
4. **Attempts are burned on lease, not on failure.** A URL that reliably kills
   its worker (OOM on a 2 GB page) still increments `attempts` each time it is
   claimed, so `max_attempts` retires it instead of letting it crash the fleet
   forever. The trade-off — a URL leased during a clean shutdown loses one of
   its attempts — is the cheaper mistake.
5. **Completion is ownership-checked.** `complete()`/`fail()` accept the lease
   token and refuse to write when it no longer matches, so a zombie worker
   surfacing after its lease was reclaimed cannot mark work that another worker
   has since redone.
6. **Writers serialise, they do not fail.** Under contention SQLite returns
   SQLITE_BUSY; `busy_timeout=5000` turns that into a wait, and `Database`
   retries the handful of writes that still lose after it. With WAL, readers
   (counters, UI polling) never block writers at all.

   The one way that guarantee can be broken is a *stale snapshot* rather than a
   busy one: a connection left inside an open transaction reads at a snapshot
   that other writers then move past, and its next write is refused with
   SQLITE_BUSY_SNAPSHOT immediately, without the busy handler being consulted at
   all — so no timeout and no retry can rescue it. Nothing in this module opens
   a multi-statement transaction, and `Database.execute` rolls back on failure so
   none is ever left open by accident; both halves of that are what keep this
   point true. `codeforge.db.Database._write` carries the full argument.

Under heavy fan-out the single-writer bottleneck is real: this design is good
for a handful of worker threads/processes per DB, not for a hundred. When that
ceiling is hit the fix is to move `crawl_queue` to Postgres and swap the claim
for `SELECT … FOR UPDATE SKIP LOCKED`; every method here maps one-to-one onto
that, which is why the leasing vocabulary is used rather than something
SQLite-specific.

URL normalization is *not* implemented here. Collapsing tracking parameters,
fragments, default ports, trailing slashes and case belongs to the crawler
(Chunk 2), so this class takes a `normalize` callable and defaults it to
identity. Dedupe quality is therefore exactly as good as the injected function —
with the default, `/a` and `/a/` are two URLs. That is deliberate: guessing at
someone else's normalization would produce a queue that silently disagrees with
`crawl_pages.normalized_url`, and disagreeing dedupe keys are much worse than
none.

Known limitations:
  * Dedupe is scoped to `(job_id, normalized_url)` — one frontier per job. A
    re-crawl legitimately re-visits everything; cross-crawl "have I seen this
    before?" is answered by `crawl_pages` (per source, with content hashes),
    which is where change detection belongs.
  * `enqueue()` reports which URLs it believes were new. Two workers discovering
    the same link at the same instant may both report it; the unique index
    guarantees only one row exists either way, so the count can over-report by
    the size of the race, never the table.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

from codeforge.crawl.models import (DONE, FAILED, LEASED, QUEUED, SKIPPED,
                                    QueueItem)
from codeforge.db import Database

log = logging.getLogger("codeforge.crawl.queue")

#: Chunk size for `… WHERE normalized_url IN (?,?,…)` lookups — SQLite's default
#: parameter limit is 999.
_IN_CHUNK = 400


def identity(url: str) -> str:
    """Default `normalize`: the caller's URL, unchanged. See module docstring."""
    return url


@dataclass
class LeaseBatch:
    """The rows one `lease()` call won, plus the token that proves ownership."""

    token: str
    worker_id: str
    expires_at: float
    items: list[QueueItem] = field(default_factory=list)

    def __iter__(self) -> Iterator[QueueItem]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return bool(self.items)

    @property
    def ids(self) -> list[int]:
        return [item.id for item in self.items]


class CrawlQueue:
    """Durable crawl frontier.

    Collaborators are injected — no module-level singleton, and every
    time-dependent behaviour (lease expiry, retry backoff) is testable without
    sleeping:

      * `db` — the `Database` wrapper;
      * `normalize` — URL canonicalisation, owned by the crawler (Chunk 2);
      * `clock` — time source;
      * `lease_seconds` — how long a claim is honoured before another worker may
        steal it. Must exceed the slowest realistic fetch+parse, or workers will
        duplicate each other's work;
      * `max_attempts` — after this many claims a URL is retired as `failed`;
      * `backoff_base`/`backoff_factor`/`backoff_max` — exponential deferral
        written into `next_attempt_at`;
      * `strategy` — `bfs` (shallowest first, the default and the right choice
        for site coverage) or `dfs` (deepest first, useful for drilling into a
        docs tree quickly).
    """

    def __init__(self, db: Database, normalize: Callable[[str], str] = identity,
                 clock: Callable[[], float] = time.time,
                 lease_seconds: float = 300.0, max_attempts: int = 3,
                 backoff_base: float = 5.0, backoff_factor: float = 2.0,
                 backoff_max: float = 3600.0, strategy: str = "bfs"):
        self.db = db
        self.normalize = normalize
        self.clock = clock
        self.lease_seconds = lease_seconds
        self.max_attempts = max(1, max_attempts)
        self.backoff_base = backoff_base
        self.backoff_factor = backoff_factor
        self.backoff_max = backoff_max
        self.strategy = strategy

    # ------------------------------------------------------------- enqueue
    def enqueue(self, job_id: str, source_id: str, urls: Iterable[str],
                depth: int = 0, discovered_from: str = "",
                priority: int = 0) -> list[str]:
        """Add URLs to the frontier, deduped on `normalize(url)`.

        Dedupe happens twice on purpose: in Python against the rest of this
        batch and the rows already stored (so the return value is meaningful),
        and again in SQLite via `INSERT OR IGNORE` on the unique
        `(job_id, normalized_url)` index (so a concurrent enqueue of the same
        link cannot slip a duplicate past the first check). Returns the
        normalized URLs this call added.
        """
        candidates: dict[str, str] = {}
        for url in urls:
            if not url:
                continue
            normalized = self.normalize(url)
            if normalized and normalized not in candidates:
                candidates[normalized] = url
        if not candidates:
            return []

        known = self._known(job_id, list(candidates))
        fresh = {n: u for n, u in candidates.items() if n not in known}
        if not fresh:
            return []

        now = self.clock()
        self.db.executemany(
            "INSERT OR IGNORE INTO crawl_queue "
            "(source_id, job_id, url, normalized_url, depth, state, attempts, "
            " next_attempt_at, discovered_from, priority, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,0,?,?,?,?,?)",
            [(source_id, job_id, url, normalized, depth, QUEUED, now,
              discovered_from or None, priority, now, now)
             for normalized, url in fresh.items()])
        return list(fresh)

    def _known(self, job_id: str, normalized: list[str]) -> set[str]:
        found: set[str] = set()
        for start in range(0, len(normalized), _IN_CHUNK):
            batch = normalized[start:start + _IN_CHUNK]
            rows = self.db.query(
                "SELECT normalized_url FROM crawl_queue WHERE job_id=? AND "
                f"normalized_url IN ({','.join('?' * len(batch))})",
                (job_id, *batch))
            found.update(r["normalized_url"] for r in rows)
        return found

    # --------------------------------------------------------------- lease
    def lease(self, n: int, worker_id: str, job_id: str,
              lease_seconds: float | None = None,
              strategy: str | None = None) -> LeaseBatch:
        """Atomically claim up to `n` ready URLs for `worker_id`.

        "Ready" means `state='queued'` and `next_attempt_at <= now` — a URL
        deferred by backoff is invisible until its time comes. Expired leases
        are reclaimed first, so a dead worker's URLs are handed to the next
        caller rather than waiting for a separate janitor to run.
        """
        self.reclaim_expired_leases(job_id)
        if n <= 0:
            return LeaseBatch(token="", worker_id=worker_id, expires_at=0.0)

        now = self.clock()
        expires = now + (self.lease_seconds if lease_seconds is None else lease_seconds)
        token = uuid.uuid4().hex
        depth_order = "DESC" if (strategy or self.strategy) == "dfs" else "ASC"
        self.db.execute(
            "UPDATE crawl_queue SET state=?, lease_token=?, worker_id=?, "
            "lease_expires_at=?, attempts=attempts+1, updated_at=? WHERE id IN ("
            "  SELECT id FROM crawl_queue WHERE job_id=? AND state=? AND next_attempt_at<=?"
            f"  ORDER BY priority DESC, depth {depth_order}, id ASC LIMIT ?)",
            (LEASED, token, worker_id, expires, now, job_id, QUEUED, now, n))
        rows = self.db.query(
            "SELECT * FROM crawl_queue WHERE lease_token=? "
            f"ORDER BY priority DESC, depth {depth_order}, id ASC", (token,))
        return LeaseBatch(token=token, worker_id=worker_id, expires_at=expires,
                          items=[QueueItem.from_row(r) for r in rows])

    def extend_lease(self, item_id: int, lease_token: str,
                     lease_seconds: float | None = None) -> bool:
        """Push a lease's expiry out — for the genuinely slow page, so a long
        fetch does not get its work stolen mid-flight."""
        extra = self.lease_seconds if lease_seconds is None else lease_seconds
        cur = self.db.execute(
            "UPDATE crawl_queue SET lease_expires_at=?, updated_at=? "
            "WHERE id=? AND lease_token=? AND state=?",
            (self.clock() + extra, self.clock(), item_id, lease_token, LEASED))
        return cur.rowcount > 0

    # ---------------------------------------------------------- completion
    def complete(self, item_id: int, lease_token: str = "") -> bool:
        """Mark a URL finished. Idempotent, and ownership-checked when a token
        is supplied: a worker whose lease was reclaimed cannot overwrite the
        result of the worker that redid its page."""
        return self._finish(item_id, DONE, lease_token=lease_token)

    def skip(self, item_id: int, reason: str = "", lease_token: str = "") -> bool:
        """Deliberately not fetched — robots.txt, an exclude pattern, a
        non-HTML content type. Distinct from `failed` so the counters can tell
        "we chose not to" apart from "we could not"."""
        return self._finish(item_id, SKIPPED, error=reason, lease_token=lease_token)

    def fail(self, item_id: int, error: str = "", retryable: bool = True,
             lease_token: str = "") -> bool:
        """Record a failed fetch.

        A retryable failure (timeout, 5xx, connection reset) goes back to
        `queued` with `next_attempt_at` pushed out by exponential backoff, until
        `max_attempts` claims have been burned — then it is retired as `failed`
        so the crawl can finish. A non-retryable failure (404, 401, unparseable)
        is retired immediately: retrying it just spends the site's bandwidth to
        learn the same thing again.
        """
        row = self.db.query_one("SELECT * FROM crawl_queue WHERE id=?", (item_id,))
        if row is None:
            return False
        if lease_token and row["lease_token"] != lease_token:
            return False
        item = QueueItem.from_row(row)
        if not retryable or item.attempts >= self.max_attempts:
            return self._finish(item_id, FAILED, error=error, lease_token=lease_token)
        now = self.clock()
        cur = self.db.execute(
            "UPDATE crawl_queue SET state=?, next_attempt_at=?, error=?, "
            "lease_token=NULL, lease_expires_at=NULL, worker_id=NULL, updated_at=? "
            "WHERE id=?",
            (QUEUED, now + self.backoff_for(item.attempts), (error or None), now, item_id))
        return cur.rowcount > 0

    def backoff_for(self, attempts: int) -> float:
        """`base * factor^(attempts-1)`, capped. Deterministic — no jitter.

        Jitter matters when a fleet retries in lockstep after a shared outage,
        but it belongs to the fetcher's politeness layer, which already spaces
        requests per host; adding it here would only make the retry *order*
        untestable while doing nothing about thundering herd across hosts.
        """
        exponent = max(0, attempts - 1)
        return min(self.backoff_base * (self.backoff_factor ** exponent), self.backoff_max)

    def _finish(self, item_id: int, state: str, error: str = "",
                lease_token: str = "") -> bool:
        sql = ("UPDATE crawl_queue SET state=?, error=?, lease_token=NULL, "
               "lease_expires_at=NULL, updated_at=? WHERE id=?")
        params: list = [state, error[:500] or None, self.clock(), item_id]
        if lease_token:
            sql += " AND lease_token=?"
            params.append(lease_token)
        return self.db.execute(sql, tuple(params)).rowcount > 0

    # ------------------------------------------------------ crash recovery
    def _release_leases(self, where: str, where_params: tuple, reason: str) -> tuple[int, int]:
        """Hand leased rows back, retiring the ones that have burned all their
        attempts. Returns (requeued, retired).

        The retirement half is what makes "attempts are burned on lease" mean
        anything. Without it, a URL that reliably kills its worker is released
        by the expiry sweep, claimed again, kills the next worker, and loops
        forever — `max_attempts` would only ever be enforced for workers polite
        enough to survive and call `fail()`, which is exactly the case that does
        not need protecting. Attempts are never rolled back for the same reason.
        """
        now = self.clock()
        retired = self.db.execute(
            f"UPDATE crawl_queue SET state=?, error=COALESCE(error,?), lease_token=NULL, "
            f"lease_expires_at=NULL, worker_id=NULL, updated_at=? "
            f"WHERE {where} AND attempts>=?",
            (FAILED, reason, now, *where_params, self.max_attempts)).rowcount
        requeued = self.db.execute(
            f"UPDATE crawl_queue SET state=?, lease_token=NULL, lease_expires_at=NULL, "
            f"worker_id=NULL, updated_at=? WHERE {where}",
            (QUEUED, now, *where_params)).rowcount
        return requeued, retired

    def reclaim_expired_leases(self, job_id: str | None = None) -> int:
        """Return timed-out leases to the queue (or retire them once they have
        used up `max_attempts`). Returns the number of rows requeued.

        No backoff is applied: a lease expires because a *worker* died or hung,
        which says nothing about the URL, and the whole point of the sweep is
        that surviving workers pick the work up promptly.
        """
        where = "state=? AND lease_expires_at<?"
        params: tuple = (LEASED, self.clock())
        if job_id:
            where += " AND job_id=?"
            params += (job_id,)
        requeued, retired = self._release_leases(where, params, "lease expired repeatedly")
        if requeued or retired:
            log.info("reclaimed %s expired lease(s), retired %s%s", requeued, retired,
                     f" for job {job_id}" if job_id else "")
        return requeued

    def resume_pending(self, job_id: str) -> int:
        """Called when a job is (re)started: hand every leased row back to the
        queue regardless of expiry. Returns the number requeued.

        At that moment we know more than the lease timestamps do — the previous
        workers are gone — so waiting out a 5-minute expiry would just stall the
        resume. `next_attempt_at` is left alone: a URL that backed off should
        still serve its penalty, and a URL that has exhausted its attempts is
        retired here too, so a crash-loop cannot be laundered into infinite
        retries by restarting the job.
        """
        requeued, retired = self._release_leases(
            "job_id=? AND state=?", (job_id, LEASED), "worker lost repeatedly")
        if requeued or retired:
            log.info("job %s resumed: %s leased URL(s) returned to the queue, %s retired",
                     job_id, requeued, retired)
        return requeued

    def retry_failed(self, job_id: str, reset_attempts: bool = True) -> int:
        """Put retired URLs back in play — the operator's "try the 47 failures
        again" button, matching `pipeline.retry_failed`."""
        now = self.clock()
        attempts = "attempts=0, " if reset_attempts else ""
        return self.db.execute(
            f"UPDATE crawl_queue SET state=?, {attempts}next_attempt_at=?, error=NULL, "
            "updated_at=? WHERE job_id=? AND state=?",
            (QUEUED, now, now, job_id, FAILED)).rowcount

    # -------------------------------------------------------------- counts
    def counters(self, job_id: str) -> dict[str, int]:
        """Per-state counts plus `ready` (claimable right now) and `remaining`
        (queued + leased). `ready < queued` means backoff is deferring work —
        worth surfacing, since the alternative reading of an idle crawl with a
        non-empty queue is "the workers are wedged"."""
        counts = {state: 0 for state in (QUEUED, LEASED, DONE, FAILED, SKIPPED)}
        for row in self.db.query(
                "SELECT state, COUNT(*) c FROM crawl_queue WHERE job_id=? GROUP BY state",
                (job_id,)):
            counts[row["state"]] = row["c"]
        ready = self.db.query_one(
            "SELECT COUNT(*) c FROM crawl_queue WHERE job_id=? AND state=? AND next_attempt_at<=?",
            (job_id, QUEUED, self.clock()))
        counts["ready"] = ready["c"] if ready else 0
        counts["remaining"] = counts[QUEUED] + counts[LEASED]
        counts["total"] = sum(counts[s] for s in (QUEUED, LEASED, DONE, FAILED, SKIPPED))
        return counts

    def has_work(self, job_id: str) -> bool:
        """Is there anything left that will ever be claimable? Leased rows count:
        their worker may still finish, and if it does not, the lease expires back
        into the queue."""
        counts = self.counters(job_id)
        return counts["remaining"] > 0

    def items(self, job_id: str, state: str | None = None,
              limit: int = 200) -> list[QueueItem]:
        sql, params = "SELECT * FROM crawl_queue WHERE job_id=?", [job_id]
        if state:
            sql, params = sql + " AND state=?", params + [state]
        sql += " ORDER BY id LIMIT ?"
        return [QueueItem.from_row(r) for r in self.db.query(sql, (*params, limit))]

    def get(self, item_id: int) -> QueueItem:
        row = self.db.query_one("SELECT * FROM crawl_queue WHERE id=?", (item_id,))
        if row is None:
            raise KeyError(f"queue item {item_id} not found")
        return QueueItem.from_row(row)
