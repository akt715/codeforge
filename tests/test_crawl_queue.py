"""CrawlQueue: dedupe, atomic leasing, lease expiry, retry backoff, and the
resumability guarantee (a killed process must be recoverable purely from the
`crawl_queue` table).

A fake clock stands in for real time throughout — lease expiry and exponential
backoff are the two behaviours most worth testing and the two that a sleeping
test suite makes unbearable.
"""

from __future__ import annotations

import threading

import pytest

from codeforge.crawl.jobs import JobService, SourceService
from codeforge.crawl.models import DONE, FAILED, LEASED, QUEUED, SKIPPED
from codeforge.crawl.queue import CrawlQueue
from codeforge.db import Database
from tests.test_crawl_jobs import FakeClock


@pytest.fixture
def db(tmp_path) -> Database:
    return Database(tmp_path / "crawl.db")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def ids(db, clock) -> tuple[str, str]:
    """(source_id, job_id) — `crawl_queue` has real foreign keys and
    `PRAGMA foreign_keys=ON`, so both rows must exist."""
    source = SourceService(db, clock=clock).create("website", "Docs",
                                                   root_url="https://d.example")
    job = JobService(db, clock=clock).create(source.id, "crawl")
    return source.id, job.id


@pytest.fixture
def queue(db, clock) -> CrawlQueue:
    return CrawlQueue(db, clock=clock, lease_seconds=60.0, max_attempts=3,
                      backoff_base=10.0, backoff_factor=2.0, backoff_max=100.0)


def _enqueue(queue: CrawlQueue, ids, urls, **kw) -> list[str]:
    source_id, job_id = ids
    return queue.enqueue(job_id, source_id, urls, **kw)


# ------------------------------------------------------------------ dedupe

def test_enqueue_dedupes_within_a_batch_and_against_the_table(queue, ids):
    added = _enqueue(queue, ids, ["https://d.example/a", "https://d.example/a",
                                  "https://d.example/b"])
    assert sorted(added) == ["https://d.example/a", "https://d.example/b"]
    assert _enqueue(queue, ids, ["https://d.example/a"]) == []      # already known
    assert queue.counters(ids[1])["total"] == 2


def test_dedupe_uses_the_injected_normalizer(db, clock, ids):
    """URL normalization belongs to the crawler (Chunk 2). The queue only calls
    the callable it was handed — dedupe is exactly as good as that function."""
    def normalize(url: str) -> str:
        return url.split("?")[0].rstrip("/").lower()

    queue = CrawlQueue(db, normalize=normalize, clock=clock)
    added = _enqueue(queue, ids, ["https://d.example/Docs/",
                                  "https://d.example/docs?utm_source=x",
                                  "https://d.example/docs"])
    assert added == ["https://d.example/docs"]
    assert queue.counters(ids[1])["total"] == 1


def test_default_normalizer_is_identity(queue, ids):
    """Documented limitation: without an injected normalizer `/a` and `/a/` are
    two different URLs. Better than guessing at someone else's rules and
    disagreeing with `crawl_pages.normalized_url`."""
    assert len(_enqueue(queue, ids, ["https://d.example/a", "https://d.example/a/"])) == 2


def test_dedupe_is_scoped_to_the_job_not_the_source(queue, db, clock, ids):
    """A re-crawl is a new job with a fresh frontier; cross-crawl "seen before?"
    is `crawl_pages`' job, because that is where the content hashes live."""
    source_id, job_id = ids
    second = JobService(db, clock=clock).create(source_id, "sync")
    assert _enqueue(queue, ids, ["https://d.example/a"]) == ["https://d.example/a"]
    assert queue.enqueue(second.id, source_id, ["https://d.example/a"]) == \
        ["https://d.example/a"]


def test_enqueue_records_provenance_and_ignores_empties(queue, ids):
    _enqueue(queue, ids, ["https://d.example/deep", "", None],
             depth=2, discovered_from="https://d.example/", priority=5)
    item = queue.items(ids[1])[0]
    assert (item.depth, item.priority) == (2, 5)
    assert item.discovered_from == "https://d.example/"
    assert queue.counters(ids[1])["total"] == 1


# ------------------------------------------------------------------- lease

def test_lease_claims_rows_exclusively(queue, ids):
    _enqueue(queue, ids, [f"https://d.example/{i}" for i in range(5)])
    first = queue.lease(3, "w1", ids[1])
    second = queue.lease(3, "w2", ids[1])

    assert len(first) == 3 and len(second) == 2
    assert not set(first.ids) & set(second.ids)          # no URL handed out twice
    assert queue.lease(3, "w3", ids[1]).items == []      # nothing left
    assert all(item.state == LEASED for item in first)
    assert first.token != second.token


def test_lease_burns_an_attempt_so_a_poison_url_cannot_loop_forever(queue, ids, clock):
    """A URL that kills its worker (OOM on a huge page) never reaches `fail()`,
    so retirement has to happen on the expiry sweep — otherwise max_attempts
    only protects against workers polite enough to survive."""
    _enqueue(queue, ids, ["https://d.example/oom"])
    for expected in (1, 2, 3):                           # max_attempts=3
        batch = queue.lease(1, "w1", ids[1])
        assert batch.items[0].attempts == expected
        clock.tick(61)                                   # the worker died mid-fetch
    assert queue.lease(1, "w1", ids[1]).items == []      # retired, not retried
    retired = queue.get(batch.ids[0])
    assert retired.state == FAILED and "lease expired" in retired.error


def test_resume_cannot_launder_a_crash_loop_into_infinite_retries(queue, ids, clock):
    """Restarting the job must not reset the attempt budget either."""
    _enqueue(queue, ids, ["https://d.example/oom"])
    for _ in range(3):
        queue.lease(1, "w1", ids[1])
        queue.resume_pending(ids[1])                     # crash, restart, resume
    assert queue.resume_pending(ids[1]) == 0
    assert queue.get(1).state == FAILED


def test_lease_order_is_priority_then_depth(queue, ids):
    source_id, job_id = ids
    queue.enqueue(job_id, source_id, ["https://d.example/deep"], depth=3)
    queue.enqueue(job_id, source_id, ["https://d.example/shallow"], depth=0)
    queue.enqueue(job_id, source_id, ["https://d.example/urgent"], depth=9, priority=10)
    assert [i.url for i in queue.lease(3, "w1", job_id)] == [
        "https://d.example/urgent", "https://d.example/shallow", "https://d.example/deep"]


def test_dfs_strategy_takes_the_deepest_first(db, clock, ids):
    source_id, job_id = ids
    queue = CrawlQueue(db, clock=clock, strategy="dfs")
    queue.enqueue(job_id, source_id, ["https://d.example/a"], depth=0)
    queue.enqueue(job_id, source_id, ["https://d.example/b"], depth=4)
    assert queue.lease(1, "w1", job_id).items[0].depth == 4


def test_lease_of_zero_is_a_noop(queue, ids):
    _enqueue(queue, ids, ["https://d.example/a"])
    assert queue.lease(0, "w1", ids[1]).items == []
    assert queue.counters(ids[1])[QUEUED] == 1


def test_completion_is_ownership_checked(queue, ids, clock):
    """A zombie worker whose lease was reclaimed must not overwrite the result
    of the worker that redid its page."""
    _enqueue(queue, ids, ["https://d.example/slow"])
    zombie = queue.lease(1, "w1", ids[1])
    clock.tick(61)
    fresh = queue.lease(1, "w2", ids[1])
    assert fresh.ids == zombie.ids                        # same row, new lease

    assert queue.complete(zombie.ids[0], lease_token=zombie.token) is False
    assert queue.complete(fresh.ids[0], lease_token=fresh.token) is True
    assert queue.get(fresh.ids[0]).state == DONE


def test_extend_lease_keeps_a_slow_page(queue, ids, clock):
    _enqueue(queue, ids, ["https://d.example/big"])
    batch = queue.lease(1, "w1", ids[1])
    clock.tick(50)
    assert queue.extend_lease(batch.ids[0], batch.token) is True
    clock.tick(50)
    assert queue.lease(1, "w2", ids[1]).items == []       # not stolen
    assert queue.extend_lease(batch.ids[0], "wrong-token") is False


# ----------------------------------------------------------- lease expiry

def test_expired_lease_returns_the_work_to_the_queue(queue, ids, clock):
    """The crash case: a worker takes a URL and is SIGKILLed. Nothing else in
    the system knows — only the lease timestamp."""
    _enqueue(queue, ids, ["https://d.example/a", "https://d.example/b"])
    dead = queue.lease(2, "w1", ids[1])
    assert queue.counters(ids[1])[LEASED] == 2

    clock.tick(30)
    assert queue.lease(2, "w2", ids[1]).items == []       # still leased, honoured

    clock.tick(31)                                        # lease_seconds=60
    rescued = queue.lease(2, "w2", ids[1])
    assert sorted(rescued.ids) == sorted(dead.ids)
    assert all(item.worker_id == "w2" for item in rescued)


def test_reclaim_does_not_roll_back_attempts(queue, ids, clock):
    _enqueue(queue, ids, ["https://d.example/a"])
    queue.lease(1, "w1", ids[1])
    clock.tick(61)
    assert queue.reclaim_expired_leases() == 1
    assert queue.get(1).attempts == 1
    assert queue.get(1).state == QUEUED


def test_resume_pending_returns_leases_without_waiting_for_expiry(queue, ids, clock):
    """On resume we know more than the timestamps do: the previous workers are
    gone, so waiting out a 5-minute lease would just stall the restart."""
    _enqueue(queue, ids, ["https://d.example/a", "https://d.example/b"])
    queue.lease(2, "w1", ids[1])
    clock.tick(1)
    assert queue.resume_pending(ids[1]) == 2
    assert queue.counters(ids[1])[QUEUED] == 2
    assert len(queue.lease(2, "w2", ids[1])) == 2


def test_a_killed_process_is_resumable_purely_from_the_table(db, clock, ids):
    """The resumability guarantee, end to end: rebuild the queue object from
    nothing (as a restarted process would) and the frontier is intact."""
    source_id, job_id = ids
    first_run = CrawlQueue(db, clock=clock, lease_seconds=60.0)
    first_run.enqueue(job_id, source_id, [f"https://d.example/{i}" for i in range(6)])
    batch = first_run.lease(4, "w1", job_id)
    first_run.complete(batch.ids[0], batch.token)
    first_run.fail(batch.ids[1], "timeout", retryable=True, lease_token=batch.token)
    del first_run                                          # SIGKILL

    restarted = CrawlQueue(db, clock=clock, lease_seconds=60.0)
    assert restarted.resume_pending(job_id) == 2           # the two in flight
    counts = restarted.counters(job_id)
    assert counts[DONE] == 1
    assert counts["remaining"] == 5                        # nothing was lost
    clock.tick(100)                                        # let the backoff lapse
    assert len(restarted.lease(10, "w2", job_id)) == 5


# ---------------------------------------------------------- retry backoff

def test_retry_backoff_grows_exponentially(queue, ids, clock):
    _enqueue(queue, ids, ["https://d.example/flaky"])
    delays = []
    for _ in range(2):
        batch = queue.lease(1, "w1", ids[1])
        assert batch, "a deferred URL should become claimable once its time comes"
        queue.fail(batch.ids[0], "503", retryable=True, lease_token=batch.token)
        item = queue.get(batch.ids[0])
        delays.append(item.next_attempt_at - clock.now)
        clock.tick(delays[-1])                             # wait out the backoff
    assert delays == [10.0, 20.0]                          # base=10, factor=2
    assert queue.backoff_for(5) == 100.0                   # capped at backoff_max


def test_a_deferred_url_is_invisible_until_its_time(queue, ids, clock):
    _enqueue(queue, ids, ["https://d.example/flaky"])
    batch = queue.lease(1, "w1", ids[1])
    queue.fail(batch.ids[0], "503", retryable=True, lease_token=batch.token)

    assert queue.counters(ids[1])[QUEUED] == 1
    assert queue.counters(ids[1])["ready"] == 0            # backoff, not wedged
    assert queue.lease(1, "w1", ids[1]).items == []

    clock.tick(10)
    assert queue.counters(ids[1])["ready"] == 1
    assert len(queue.lease(1, "w1", ids[1])) == 1


def test_retryable_failure_retires_after_max_attempts(queue, ids, clock):
    _enqueue(queue, ids, ["https://d.example/flaky"])
    for attempt in range(3):                               # max_attempts=3
        batch = queue.lease(1, "w1", ids[1])
        assert batch, f"expected to be claimable on attempt {attempt + 1}"
        queue.fail(batch.ids[0], "503", retryable=True, lease_token=batch.token)
        clock.tick(200)
    item = queue.get(1)
    assert item.state == FAILED and item.attempts == 3
    assert queue.lease(1, "w1", ids[1]).items == []


def test_non_retryable_failure_is_retired_immediately(queue, ids):
    """A 404 does not become a 200 by asking again — retrying it just spends
    the site's bandwidth to learn the same thing."""
    _enqueue(queue, ids, ["https://d.example/gone"])
    batch = queue.lease(1, "w1", ids[1])
    queue.fail(batch.ids[0], "404", retryable=False, lease_token=batch.token)
    assert queue.get(batch.ids[0]).state == FAILED
    assert queue.get(batch.ids[0]).attempts == 1


def test_retry_failed_puts_retired_urls_back_in_play(queue, ids, clock):
    _enqueue(queue, ids, ["https://d.example/gone"])
    batch = queue.lease(1, "w1", ids[1])
    queue.fail(batch.ids[0], "404", retryable=False, lease_token=batch.token)
    assert queue.retry_failed(ids[1]) == 1
    item = queue.get(batch.ids[0])
    assert item.state == QUEUED and item.attempts == 0 and item.error == ""
    assert len(queue.lease(1, "w2", ids[1])) == 1


def test_fail_on_an_unknown_item_is_false_not_an_exception(queue, ids):
    assert queue.fail(4242, "gone") is False


# --------------------------------------------------------------- counters

def test_counters_separate_skipped_from_failed(queue, ids):
    """"We chose not to fetch this" (robots, exclude pattern) and "we could not"
    are different operational stories."""
    _enqueue(queue, ids, [f"https://d.example/{i}" for i in range(4)])
    batch = queue.lease(4, "w1", ids[1])
    queue.complete(batch.ids[0], batch.token)
    queue.skip(batch.ids[1], "robots.txt", batch.token)
    queue.fail(batch.ids[2], "404", retryable=False, lease_token=batch.token)

    counts = queue.counters(ids[1])
    assert (counts[DONE], counts[SKIPPED], counts[FAILED], counts[LEASED]) == (1, 1, 1, 1)
    assert counts["total"] == 4
    assert queue.has_work(ids[1]) is True

    queue.complete(batch.ids[3], batch.token)
    assert queue.has_work(ids[1]) is False
    assert queue.get(batch.ids[1]).error == "robots.txt"


def test_items_can_be_filtered_by_state(queue, ids):
    _enqueue(queue, ids, ["https://d.example/a", "https://d.example/b"])
    batch = queue.lease(1, "w1", ids[1])
    assert [i.id for i in queue.items(ids[1], state=LEASED)] == batch.ids
    assert len(queue.items(ids[1], state=QUEUED)) == 1
    with pytest.raises(KeyError):
        queue.get(9999)


# ------------------------------------------------------------ concurrency

def test_concurrent_workers_never_share_a_url(db, clock, ids):
    """The claim is a single `UPDATE … WHERE id IN (SELECT …)`, so SQLite's
    single-writer rule makes select-and-claim atomic. Eight threads racing for
    200 URLs must partition them exactly, with no row leased twice and none
    lost."""
    source_id, job_id = ids
    queue = CrawlQueue(db, clock=clock)
    queue.enqueue(job_id, source_id, [f"https://d.example/{i}" for i in range(200)])

    claimed: list[list[int]] = []
    lock, barrier = threading.Lock(), threading.Barrier(8)

    def worker(name: str) -> None:
        mine: list[int] = []
        barrier.wait()
        while True:
            batch = CrawlQueue(db, clock=clock).lease(7, name, job_id)
            if not batch:
                break
            mine.extend(batch.ids)
            for item_id in batch.ids:
                queue.complete(item_id)
        with lock:
            claimed.append(mine)

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    flat = [item_id for mine in claimed for item_id in mine]
    assert len(flat) == 200, "every URL must be handed out"
    assert len(set(flat)) == 200, "no URL may be handed to two workers"
    assert queue.counters(job_id)[DONE] == 200


def test_concurrent_enqueue_of_the_same_url_yields_one_row(db, clock, ids):
    """The unique `(job_id, normalized_url)` index is the real guarantee; the
    Python-side pre-check is only there to make the return value meaningful."""
    source_id, job_id = ids
    urls = [f"https://d.example/{i}" for i in range(50)]
    barrier = threading.Barrier(6)

    def worker() -> None:
        barrier.wait()
        CrawlQueue(db, clock=clock).enqueue(job_id, source_id, urls)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert CrawlQueue(db, clock=clock).counters(job_id)["total"] == 50
