"""CrawlRunner: lifecycle, boot recovery, and the progress feed.

Crawls run foreground (`background=False`) throughout, which is exactly why the
`spawn` seam exists: the composition under test is the same either way, and a
suite that starts threads to test orchestration ends up testing the scheduler.
Real `JobService`, `SourceService` and `CrawlQueue` on a temp DB; a fake crawler
and a fake ingestor, since neither exists here yet.
"""

from __future__ import annotations

import threading

import pytest

from codeforge.crawl.jobs import JobService, SourceService
from codeforge.crawl.models import (CANCELLED, COMPLETED, DONE, FAILED, PAUSED,
                                    QUEUED, RUNNING)
from codeforge.crawl.queue import CrawlQueue
from codeforge.crawl.runner import (EVENT_FINISHED, EVENT_PROGRESS,
                                    EVENT_STARTED, CrawlRunner, ProgressBroker,
                                    ProgressStream)
from codeforge.crawl.worker import WorkerPool
from codeforge.db import Database
from tests.test_crawl_worker import FakeClock, FakeCrawler, FakeIngestor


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


def urls(n: int) -> list[str]:
    return [f"https://docs.example.com/p{i}" for i in range(n)]


def live_job(jobs: JobService, source_id: str) -> str:
    """The source's active job id — what an API control endpoint would have."""
    return jobs.list(source_id=source_id, active_only=True, limit=1)[0].id


def build(db, jobs, sources, queue, source_id, clock, page_urls, *,
          ingestor=None, workers=1, lease_batch=4, max_idle_polls=2):
    crawler = FakeCrawler(db, source_id, page_urls, clock)
    ingestor = ingestor if ingestor is not None else FakeIngestor(chunks=2)

    def pool_factory(job_id: str, sid: str) -> WorkerPool:
        return WorkerPool(queue, jobs, crawler, ingestor, workers=workers,
                          lease_batch=lease_batch, clock=clock,
                          sleep=lambda _s: None, heartbeat_interval=0.0,
                          idle_sleep=0.0, max_idle_polls=max_idle_polls)

    runner = CrawlRunner(jobs, sources, queue, crawler, ingestor,
                         pool_factory=pool_factory, clock=clock,
                         runner_id="runner-test")
    return crawler, runner


# ---------------------------------------------------------------- lifecycle

def test_start_crawl_seeds_drains_and_completes(db, jobs, sources, queue,
                                                source_id, clock):
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(6))
    result = runner.start_crawl(source_id, background=False)

    assert result.seeded == 6
    assert result.stats.outcome == "drained"
    job = jobs.get(result.job.id)
    assert job.state == COMPLETED
    assert job.pages_done == 6 and job.chunks_written == 12
    assert job.pages_total_estimate == 6 and job.percent == 100.0
    assert queue.counters(job.id)[DONE] == 6

    source = sources.get(source_id)
    assert source.status == "ready"
    assert source.page_count == 6
    assert source.last_sync_at == clock()


def test_a_failed_seed_fails_the_job_and_marks_the_source(
        db, jobs, sources, queue, source_id, clock):
    """A source whose root URL is unreachable must fail the call that started
    it, not a thread thirty seconds later that nobody is watching."""
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(1))
    crawler.seed = lambda job_id: (_ for _ in ()).throw(RuntimeError("DNS failure"))

    with pytest.raises(RuntimeError, match="DNS failure"):
        runner.start_crawl(source_id, background=False)

    job = jobs.list(source_id=source_id)[0]
    assert job.state == FAILED and "DNS failure" in job.error
    assert sources.get(source_id).status == "error"


def test_only_one_job_per_source_may_be_active(db, jobs, sources, queue,
                                               source_id, clock):
    _, runner = build(db, jobs, sources, queue, source_id, clock, urls(2))
    jobs.create(source_id, kind="crawl")           # someone else got there first
    with pytest.raises(ValueError, match="already"):
        runner.start_crawl(source_id, background=False)


def test_sync_re_crawls_and_costs_nothing_for_unchanged_pages(
        db, jobs, sources, queue, source_id, clock):
    """Incrementality is a property of the ingestor, not a second code path
    here: the sync visits every page and skips the embedder for each one whose
    hash has not moved."""
    ingestor = FakeIngestor(chunks=2)
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(4),
                            ingestor=ingestor)
    runner.start_crawl(source_id, background=False)
    assert len(ingestor.calls) == 4

    crawler.unchanged.update(urls(4))              # nothing changed since
    result = runner.sync(source_id, background=False)

    assert result.job.kind == "sync"
    assert jobs.get(result.job.id).state == COMPLETED
    assert result.stats.pages_unchanged == 4
    assert len(ingestor.calls) == 4, "a sync of unchanged pages costs no ingestion"


def test_max_pages_from_the_source_config_caps_the_crawl(db, sources, jobs,
                                                         queue, clock):
    source = sources.create("website", "Big", root_url="https://big.example.com",
                            config={"max_pages": 3})
    _, runner = build(db, jobs, sources, queue, source.id, clock, urls(10))
    result = runner.start_crawl(source.id, background=False)
    assert result.stats.pages_done == 3


# ------------------------------------------------------------------- control

def test_pause_then_resume_continues_from_the_same_boundary(
        db, jobs, sources, queue, source_id, clock):
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(8),
                            lease_batch=8)
    # The pause request arrives from "the API" while the crawl is mid-batch.
    crawler.on_process = lambda item: (
        runner.pause(live_job(jobs, source_id))
        if len(crawler.processed) == 2 else None)

    result = runner.start_crawl(source_id, background=False)
    job_id = result.job.id

    assert jobs.get(job_id).state == PAUSED
    assert result.stats.pages_done == 2
    counts = queue.counters(job_id)
    assert counts[DONE] == 2 and counts[QUEUED] == 6 and counts["leased"] == 0

    crawler.on_process = None
    runner.resume(job_id, background=False)

    assert jobs.get(job_id).state == COMPLETED
    assert len(crawler.processed) == 8, "no page is fetched twice across a pause"
    assert queue.counters(job_id)[DONE] == 8


def test_cancel_stops_the_crawl_and_leaves_the_job_cancelled(
        db, jobs, sources, queue, source_id, clock):
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(9),
                            lease_batch=9)
    crawler.on_process = lambda item: (
        runner.cancel(live_job(jobs, source_id))
        if len(crawler.processed) == 3 else None)

    result = runner.start_crawl(source_id, background=False)

    assert jobs.get(result.job.id).state == CANCELLED
    assert len(crawler.processed) == 3
    assert queue.counters(result.job.id)["leased"] == 0
    assert sources.get(source_id).status != "ready", "a cancelled crawl is not a sync"


def test_cancelling_a_job_with_no_live_worker_is_immediate(
        db, jobs, sources, queue, source_id, clock):
    _, runner = build(db, jobs, sources, queue, source_id, clock, urls(2))
    job = jobs.create(source_id, kind="crawl")
    assert runner.cancel(job.id).state == CANCELLED


def test_stop_all_asks_live_pools_to_stop(db, jobs, sources, queue, source_id, clock):
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(6),
                            lease_batch=6)
    stopped: list[int] = []
    crawler.on_process = lambda item: (
        stopped.append(runner.stop_all()) if len(crawler.processed) == 1 else None)

    result = runner.start_crawl(source_id, background=False)

    assert stopped == [1], "the live pool was found and asked to stop"
    assert result.stats.outcome == "stopped"
    # A process shutdown parks the job; it does not end it, and the frontier
    # survives intact.
    assert jobs.get(result.job.id).state == PAUSED
    assert queue.counters(result.job.id)[QUEUED] == 5


# ------------------------------------------------------------- boot recovery

def test_resume_interrupted_recovers_a_job_whose_worker_was_killed(
        db, jobs, sources, queue, source_id, clock):
    """SIGKILL simulation: a `running` job, leases held, no heartbeat since.

    `recover_stale` parks it, `resume_pending` hands the leases back, and the
    restart finishes the crawl from the exact URL boundary it reached.
    """
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(5))
    job = jobs.create(source_id, kind="crawl")
    crawler.seed(job.id)
    jobs.start(job.id, worker_id="worker-that-died")
    queue.lease(3, "worker-that-died", job.id)
    queue.complete(queue.items(job.id)[0].id)
    clock.tick(600)                                # heartbeat goes cold

    resumed = runner.resume_interrupted(background=False)

    assert [j.id for j in resumed] == [job.id]
    assert jobs.get(job.id).state == COMPLETED
    assert queue.counters(job.id)[DONE] == 5
    assert sorted(crawler.processed) == sorted(urls(5)[1:]), \
        "the already-finished URL is not re-fetched"


def test_resume_interrupted_leaves_a_deliberately_paused_job_alone(
        db, jobs, sources, queue, source_id, clock):
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(3))
    job = jobs.create(source_id, kind="crawl")
    crawler.seed(job.id)
    jobs.start(job.id)
    jobs.request_pause(job.id)

    assert runner.resume_interrupted(background=False) == []
    assert jobs.get(job.id).state == RUNNING     # still awaiting its own worker
    assert crawler.processed == []


def test_resume_interrupted_honours_a_pending_cancel(db, jobs, sources, queue,
                                                     source_id, clock):
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(3))
    job = jobs.create(source_id, kind="crawl")
    crawler.seed(job.id)
    jobs.start(job.id, worker_id="dead")
    jobs.request_cancel(job.id)
    clock.tick(600)

    runner.resume_interrupted(background=False)

    assert jobs.get(job.id).state == CANCELLED
    assert crawler.processed == []


def test_resume_interrupted_adopts_a_job_that_never_got_a_worker(
        db, jobs, sources, queue, source_id, clock):
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(2))
    job = jobs.create(source_id, kind="crawl")
    crawler.seed(job.id)

    runner.resume_interrupted(background=False)

    assert jobs.get(job.id).state == COMPLETED
    assert sorted(crawler.processed) == sorted(urls(2))


# ------------------------------------------------------------------ progress

def test_progress_snapshot_reports_counters_and_admits_what_it_cannot_know(
        db, jobs, sources, queue, source_id, clock):
    _, runner = build(db, jobs, sources, queue, source_id, clock, urls(4))
    probe = jobs.create(source_id, kind="crawl")

    fresh = runner.progress(probe.id)
    assert fresh["percent"] is None, "no estimate yet — not a fake zero"
    assert fresh["eta_seconds"] is None
    assert fresh["queue"]["remaining"] == 0
    jobs.request_cancel(probe.id)                  # clear the way for a real one

    result = runner.start_crawl(source_id, background=False)
    done = runner.progress(result.job.id)
    assert done["state"] == COMPLETED
    assert done["pages_done"] == 4 and done["percent"] == 100.0
    assert done["queue"][DONE] == 4


def test_progress_events_stream_start_progress_and_finish(
        db, jobs, sources, queue, source_id, clock):
    _, runner = build(db, jobs, sources, queue, source_id, clock, urls(6),
                      lease_batch=2)
    stream = runner.progress_events()

    runner.start_crawl(source_id, background=False)
    events = stream.drain()

    kinds = [e["event"] for e in events]
    assert kinds[0] == EVENT_STARTED
    assert kinds[-1] == EVENT_FINISHED
    assert kinds.count(EVENT_PROGRESS) >= 3, "one frame per drained batch"
    assert events[-1]["outcome"] == "drained"
    assert events[-1]["pages_done"] == 6
    assert all(e["job_id"] for e in events)


def test_a_stream_only_sees_the_job_it_subscribed_to(db, jobs, sources, queue,
                                                     source_id, clock):
    _, runner = build(db, jobs, sources, queue, source_id, clock, urls(2))
    other = runner.progress_events(job_id="some-other-job")
    runner.start_crawl(source_id, background=False)
    assert other.drain() == []


def test_on_progress_callbacks_receive_the_same_feed(db, jobs, sources, queue,
                                                     source_id, clock):
    _, runner = build(db, jobs, sources, queue, source_id, clock, urls(2))
    seen: list[str] = []
    off = runner.on_progress(lambda e: seen.append(e["event"]))
    runner.start_crawl(source_id, background=False)
    assert EVENT_FINISHED in seen

    off()
    seen.clear()
    runner.sync(source_id, background=False)
    assert seen == [], "unsubscribe actually unsubscribes"


def test_a_failing_subscriber_cannot_fail_a_crawl(db, jobs, sources, queue,
                                                  source_id, clock):
    _, runner = build(db, jobs, sources, queue, source_id, clock, urls(3))
    runner.on_progress(lambda e: (_ for _ in ()).throw(RuntimeError("bad watcher")))
    result = runner.start_crawl(source_id, background=False)
    assert jobs.get(result.job.id).state == COMPLETED


def test_a_slow_subscriber_drops_its_oldest_frames_rather_than_growing():
    """The bound that keeps a stalled browser tab from growing the crawler's
    memory. Losing an intermediate frame is safe: every frame carries absolute
    counters, so the next one restates everything."""
    stream = ProgressStream(maxsize=3)
    for i in range(10):
        stream.offer({"event": "progress", "n": i})

    kept = stream.drain()
    assert len(kept) == 3
    assert [e["n"] for e in kept] == [7, 8, 9], "the newest frames survive"
    assert stream.dropped == 7


def test_closing_a_stream_ends_its_generator():
    broker = ProgressBroker()
    stream = broker.subscribe()
    broker.publish({"event": "progress", "job_id": "j1"})
    stream.close()

    assert [e["event"] for e in stream.events()] == ["progress"]
    broker.publish({"event": "progress", "job_id": "j1"})
    assert stream.drain() == [], "a closed stream accepts nothing further"


def test_a_background_crawl_runs_on_its_own_thread(db, jobs, sources, queue,
                                                   source_id, clock):
    """The path the API actually takes: `start_crawl` returns immediately with
    the job, and the crawl finishes on the injected thread."""
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(4))
    result = runner.start_crawl(source_id, background=True)

    assert result.thread is not None and result.stats is None
    result.thread.join(timeout=10.0)

    assert not result.thread.is_alive()
    assert jobs.get(result.job.id).state == COMPLETED
    assert sorted(crawler.processed) == sorted(urls(4))


def test_end_to_end_a_crawl_makes_pages_searchable(db, jobs, sources, queue,
                                                   source_id, clock):
    """Runner → pool → real `PageIngestor`: the whole chunk-5 path, wired.

    Also the incremental claim end to end — a second sync of a site where one
    page changed re-embeds that page and nothing else.
    """
    from codeforge.crawl.ingest import PageIngestor
    from tests.test_crawl_ingest import FakeKnowledge

    knowledge = FakeKnowledge()
    ingestor = PageIngestor(db, knowledge, kb_scope="team", clock=clock)
    crawler, runner = build(db, jobs, sources, queue, source_id, clock, urls(3),
                            ingestor=ingestor)

    first = runner.start_crawl(source_id, background=False)
    assert jobs.get(first.job.id).state == COMPLETED
    assert first.stats.chunks_written > 0
    assert len(knowledge.vectors.ids("kb:team")) == first.stats.chunks_written
    assert sources.get(source_id).chunk_count == first.stats.chunks_written
    assert sources.get(source_id).embedding_model == knowledge.embedder.name

    embedded_after_first = knowledge.embedder.texts
    second = runner.sync(source_id, background=False)

    assert jobs.get(second.job.id).state == COMPLETED
    assert second.stats.pages_done == 3
    assert second.stats.chunks_written == 0, "nothing changed, so nothing indexed"
    assert knowledge.embedder.texts == embedded_after_first, "zero embeddings"


def test_events_generator_yields_across_threads():
    """The shape the REST layer actually uses: a generator blocked on the queue,
    woken by a publisher on the crawl thread."""
    broker = ProgressBroker()
    stream = broker.subscribe()
    received: list[dict] = []

    def consume():
        for event in stream.events(timeout=2.0):
            received.append(event)

    reader = threading.Thread(target=consume, daemon=True)
    reader.start()
    broker.publish({"event": EVENT_PROGRESS, "job_id": "j1", "pages_done": 1})
    broker.publish({"event": EVENT_FINISHED, "job_id": "j1", "pages_done": 2})
    broker.close_all()
    reader.join(timeout=5.0)

    assert not reader.is_alive()
    assert [e["event"] for e in received] == [EVENT_PROGRESS, EVENT_FINISHED]
