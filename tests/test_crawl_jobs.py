"""JobService: the state machine, control *requests*, crash recovery, measured
ETA and the log-bounding policy.

Everything runs on an in-memory DB with a fake clock — crash recovery and lease
expiry are time-dependent by nature, and a suite that sleeps to test them is a
suite people start skipping.
"""

from __future__ import annotations

import pytest

from codeforge.crawl.jobs import (CANCEL, CONTINUE, LEGAL_TRANSITIONS, PAUSE,
                                  IllegalTransition, JobService, SourceService)
from codeforge.crawl.models import (CANCELLED, COMPLETED, FAILED, JOB_STATES,
                                    KB_SCOPES, PAUSED, PENDING, RUNNING,
                                    CrawlConfig)
from codeforge.db import Database


class FakeClock:
    """Monotonic-by-fiat clock; `tick()` advances it."""

    def __init__(self, now: float = 1_700_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def tick(self, seconds: float) -> float:
        self.now += seconds
        return self.now


@pytest.fixture
def db(tmp_path) -> Database:
    return Database(tmp_path / "crawl.db")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def sources(db, clock) -> SourceService:
    return SourceService(db, clock=clock)


@pytest.fixture
def jobs(db, clock) -> JobService:
    return JobService(db, clock=clock, stale_after_seconds=60.0,
                      max_logs_per_job=10, log_sample_rate=5,
                      log_verbatim_prefix=3)


@pytest.fixture
def source_id(sources) -> str:
    return sources.create("website", "Docs", root_url="https://docs.example.com").id


@pytest.fixture
def job(jobs, source_id):
    return jobs.create(source_id, "crawl", pages_total_estimate=100)


# ----------------------------------------------------------- source & schema

def test_scopes_match_knowledge_module():
    """models.KB_SCOPES is a copy of knowledge.SCOPES; if one moves without the
    other, sources become unroutable to their knowledge base."""
    from codeforge.knowledge import SCOPES
    assert KB_SCOPES == SCOPES


def test_source_round_trips_its_crawl_config(sources):
    config = CrawlConfig(max_depth=5, max_pages=250, follow_subdomains=True,
                         exclude_patterns=["/login", "*.pdf"], strategy="dfs",
                         extra={"user_agent": "cf-bot"})
    created = sources.create("website", "Handbook", root_url="https://h.example",
                             kb_scope="org", owner_key_id="key123", config=config)
    loaded = sources.get(created.id)
    assert loaded.config.max_depth == 5
    assert loaded.config.strategy == "dfs"
    assert loaded.config.exclude_patterns == ["/login", "*.pdf"]
    # unknown keys survive a round trip so Chunk 2 can add knobs without a migration
    assert loaded.config.extra == {"user_agent": "cf-bot"}
    # ownership is an API key + scope, never a users row
    assert loaded.owner_key_id == "key123"
    assert loaded.kb_scope == "org"


def test_rejects_unknown_vocabulary(sources):
    with pytest.raises(ValueError):
        sources.create("website", "x", kb_scope="everyone")
    with pytest.raises(ValueError):
        sources.create("carrier-pigeon", "x")
    with pytest.raises(ValueError):
        CrawlConfig(strategy="random")


def test_normalized_url_is_the_page_dedupe_key(db, sources, source_id):
    """`(source_id, normalized_url)` is UNIQUE: the same page reached by three
    different links is stored once, which is what makes a re-crawl an upsert
    instead of a table that doubles in size every sync."""
    import sqlite3

    from codeforge.crawl.models import CrawlPage, insert_sql

    def page(page_id: str, url: str, normalized: str, source: str = source_id) -> CrawlPage:
        return CrawlPage(id=page_id, source_id=source, url=url,
                         normalized_url=normalized, created_at=1.0, updated_at=1.0)

    db.execute(insert_sql("crawl_pages", CrawlPage.COLUMNS),
               page("p1", "https://d/a?utm=x", "https://d/a").to_row())
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(insert_sql("crawl_pages", CrawlPage.COLUMNS),
                   page("p2", "https://d/a#top", "https://d/a").to_row())

    other = sources.create("website", "Other").id          # …but per source
    db.execute(insert_sql("crawl_pages", CrawlPage.COLUMNS),
               page("p3", "https://d/a", "https://d/a", source=other).to_row())
    stored = CrawlPage.from_row(db.query_one("SELECT * FROM crawl_pages WHERE id=?", ("p1",)))
    assert stored.normalized_url == "https://d/a" and stored.has_raw() is False


def test_chunk_links_are_traceable_both_ways_and_cascade(db, sources, jobs, source_id):
    """The chunk↔page join table: a retrieved chunk must name its page and
    source (citations), a page must be able to list its chunks (delete/re-embed
    on a content-hash change), and dropping the page must not leave dangling
    provenance."""
    from codeforge.crawl.models import CrawlPage, PageChunkLink, insert_sql

    job = jobs.create(source_id, "crawl")
    db.execute(insert_sql("crawl_pages", CrawlPage.COLUMNS),
               CrawlPage(id="p1", source_id=source_id, url="https://d/a",
                         normalized_url="https://d/a", content_hash="h1",
                         created_at=1.0, updated_at=1.0).to_row())
    db.executemany(insert_sql("crawl_page_chunks", PageChunkLink.COLUMNS),
                   [PageChunkLink(chunk_id=f"doc1#c{i}", page_id="p1",
                                  source_id=source_id, job_id=job.id,
                                  document_id="doc1", kb_scope="team",
                                  chunk_index=i, content_hash="h1",
                                  created_at=1.0).to_row() for i in range(3)])

    # chunk → page (what a citation needs)
    link = PageChunkLink.from_row(
        db.query_one("SELECT * FROM crawl_page_chunks WHERE chunk_id=?", ("doc1#c1",)))
    assert (link.page_id, link.source_id, link.document_id) == ("p1", source_id, "doc1")

    # page → chunks (what a re-embed needs), and staleness is a hash comparison
    rows = db.query("SELECT c.chunk_id FROM crawl_page_chunks c JOIN crawl_pages p "
                    "ON p.id=c.page_id WHERE c.page_id=? AND c.content_hash<>p.content_hash",
                    ("p1",))
    assert rows == []
    db.execute("UPDATE crawl_pages SET content_hash='h2' WHERE id=?", ("p1",))
    stale = db.query("SELECT c.chunk_id FROM crawl_page_chunks c JOIN crawl_pages p "
                     "ON p.id=c.page_id WHERE c.content_hash<>p.content_hash")
    assert len(stale) == 3

    db.execute("DELETE FROM crawl_pages WHERE id=?", ("p1",))
    assert db.query("SELECT * FROM crawl_page_chunks WHERE page_id=?", ("p1",)) == []


def test_deleting_a_source_cascades(db, sources, jobs, source_id):
    job = jobs.create(source_id, "crawl")
    jobs.log(job.id, "error", "boom")
    assert sources.delete(source_id) is True
    assert db.query("SELECT * FROM jobs WHERE id=?", (job.id,)) == []
    assert db.query("SELECT * FROM job_logs WHERE job_id=?", (job.id,)) == []


# ------------------------------------------------------- legal transitions

def test_transition_map_is_total_and_terminal_states_are_dead_ends():
    assert set(LEGAL_TRANSITIONS) == set(JOB_STATES)
    assert LEGAL_TRANSITIONS[COMPLETED] == frozenset()
    assert LEGAL_TRANSITIONS[CANCELLED] == frozenset()
    assert LEGAL_TRANSITIONS[FAILED] == frozenset({PENDING})   # retry only


def test_happy_path_transitions(jobs, job):
    assert jobs.start(job.id, "w1").state == RUNNING
    assert jobs.transition(job.id, PAUSED).state == PAUSED
    assert jobs.transition(job.id, RUNNING).state == RUNNING
    done = jobs.complete(job.id)
    assert done.state == COMPLETED and done.finished_at is not None


@pytest.mark.parametrize("terminal", [COMPLETED, CANCELLED])
def test_illegal_transition_out_of_a_terminal_state(jobs, job, terminal):
    jobs.start(job.id, "w1")
    jobs.transition(job.id, terminal)
    for target in (RUNNING, PAUSED, PENDING, COMPLETED, FAILED):
        if target == terminal:
            continue
        with pytest.raises(IllegalTransition):
            jobs.transition(job.id, target)
    assert jobs.get(job.id).state == terminal


def test_completed_to_running_is_the_transition_that_must_never_happen(jobs, job):
    """The zombie-job bug: a finished job flipped back to running reports
    progress forever and no worker will ever finish it."""
    jobs.start(job.id, "w1")
    jobs.complete(job.id)
    with pytest.raises(IllegalTransition, match="not a legal transition"):
        jobs.transition(job.id, RUNNING)


def test_pending_cannot_jump_straight_to_completed(jobs, job):
    with pytest.raises(IllegalTransition):
        jobs.transition(job.id, COMPLETED)


def test_transition_to_same_state_is_idempotent(jobs, job):
    jobs.start(job.id, "w1")
    jobs.transition(job.id, CANCELLED)
    assert jobs.transition(job.id, CANCELLED).state == CANCELLED


def test_transition_loses_a_race_rather_than_clobbering(jobs, job, db, monkeypatch):
    """Compare-and-swap: the worker's `completed` write landing *between* this
    controller's read and its write must win. Simulated by handing `transition`
    a stale read — exactly what it would get if the UPDATE were a microsecond
    later — and checking the guarded UPDATE, not the map check, catches it."""
    jobs.start(job.id, "w1")
    stale = jobs.get(job.id)
    db.execute("UPDATE jobs SET state=? WHERE id=?", (COMPLETED, job.id))
    assert stale.state == RUNNING

    real_get, reads = jobs.get, {"n": 0}

    def racy_get(job_id: str):
        reads["n"] += 1
        return stale if reads["n"] == 1 else real_get(job_id)

    monkeypatch.setattr(jobs, "get", racy_get)
    with pytest.raises(IllegalTransition, match="lost a race"):
        jobs.transition(job.id, PAUSED)
    monkeypatch.undo()
    assert jobs.get(job.id).state == COMPLETED


def test_failed_job_retries_back_to_pending(jobs, job):
    jobs.start(job.id, "w1")
    jobs.fail(job.id, "network unreachable")
    failed = jobs.get(job.id)
    assert failed.state == FAILED and "unreachable" in failed.error
    retried = jobs.retry(job.id)
    assert retried.state == PENDING
    assert retried.retry_count == 1 and retried.error == ""
    assert retried.finished_at is None


def test_unknown_state_is_a_value_error_not_a_transition_error(jobs, job):
    with pytest.raises(ValueError):
        jobs.transition(job.id, "sleeping")


# ------------------------------------------------ pause / resume / cancel

def test_pause_is_a_request_the_worker_observes(jobs, job):
    """A pause must not flip the state behind the worker's back: the job stays
    `running` until the worker acknowledges at a safe point."""
    jobs.start(job.id, "w1")
    requested = jobs.request_pause(job.id)
    assert requested.pause_requested is True
    assert requested.state == RUNNING          # still running — nothing was killed

    assert jobs.observe(job.id) == PAUSE       # worker reaches its safe point
    assert jobs.get(job.id).state == PAUSED
    assert jobs.observe(job.id) == PAUSE       # stays parked while paused


def test_resume_mid_run_puts_a_live_worker_back_to_work(jobs, job, clock):
    jobs.start(job.id, "w1")
    jobs.request_pause(job.id)
    assert jobs.observe(job.id) == PAUSE

    clock.tick(5)                              # worker still heartbeating
    resumed = jobs.request_resume(job.id)
    assert resumed.pause_requested is False
    assert resumed.state == RUNNING
    assert jobs.observe(job.id) == CONTINUE

    jobs.record_progress(job.id, pages=1)
    assert jobs.get(job.id).pages_done == 1


def test_resume_of_a_job_with_no_live_worker_goes_to_pending(jobs, job, clock):
    """Nothing is listening, so `running` would be a lie — `pending` is the
    state a supervisor scans to hand the job to a fresh worker."""
    jobs.start(job.id, "w1")
    jobs.request_pause(job.id)
    jobs.observe(job.id)
    clock.tick(600)                            # the paused worker's process died
    assert jobs.request_resume(job.id).state == PENDING


def test_cancel_of_a_live_job_waits_for_the_worker(jobs, job):
    jobs.start(job.id, "w1")
    requested = jobs.request_cancel(job.id)
    assert requested.cancel_requested is True
    assert requested.state == RUNNING          # not killed mid-page
    assert jobs.observe(job.id) == CANCEL
    cancelled = jobs.get(job.id)
    assert cancelled.state == CANCELLED and cancelled.finished_at is not None


def test_cancel_of_a_job_nobody_is_running_applies_immediately(jobs, job):
    """A pending job has no worker to observe the flag; leaving it
    'pending, cancel_requested' would show a cancelled job as still queued."""
    assert jobs.request_cancel(job.id).state == CANCELLED


def test_cancel_wins_over_a_pending_pause(jobs, job):
    jobs.start(job.id, "w1")
    jobs.request_pause(job.id)
    jobs.request_cancel(job.id)
    assert jobs.observe(job.id) == CANCEL


def test_control_requests_on_a_finished_job_are_noops(jobs, job):
    jobs.start(job.id, "w1")
    jobs.complete(job.id)
    for call in (jobs.request_pause, jobs.request_resume, jobs.request_cancel):
        assert call(job.id).state == COMPLETED
    assert jobs.observe(job.id) == CANCEL      # "stop working"


# --------------------------------------------------------- crash recovery

def test_stale_running_job_is_detected_and_parked_for_resume(jobs, job, clock):
    """A worker SIGKILLed mid-crawl leaves the row saying `running` forever.
    A cold heartbeat is the only cross-process evidence that it is gone."""
    jobs.start(job.id, "w1")
    jobs.record_progress(job.id, pages=7)
    clock.tick(61)                             # stale_after_seconds=60

    assert [j.id for j in jobs.stale_jobs()] == [job.id]
    recovered = jobs.recover_stale()
    assert [j.id for j in recovered] == [job.id]

    parked = jobs.get(job.id)
    assert parked.state == PAUSED              # paused, not failed — nothing is wrong
    assert "no heartbeat" in parked.error
    assert parked.worker_id == ""
    assert parked.pages_done == 7              # progress survives the crash

    # …and it is resumable by a fresh worker
    assert jobs.request_resume(job.id).state == PENDING
    assert jobs.start(job.id, "w2").state == RUNNING


def test_heartbeating_worker_is_not_declared_dead(jobs, job, clock):
    jobs.start(job.id, "w1")
    for _ in range(4):
        clock.tick(30)
        jobs.observe(job.id)                   # observe doubles as the heartbeat
    assert jobs.stale_jobs() == []
    assert jobs.recover_stale() == []
    assert jobs.get(job.id).state == RUNNING


def test_a_just_started_job_is_not_stale_before_its_first_heartbeat(db, clock, source_id):
    """COALESCE(heartbeat, started, created): a job claimed a moment ago must
    not be reaped before it has had a chance to heartbeat."""
    jobs = JobService(db, clock=clock, stale_after_seconds=60.0)
    job = jobs.create(source_id, "crawl")
    jobs.start(job.id, "w1")
    db.execute("UPDATE jobs SET heartbeat_at=NULL WHERE id=?", (job.id,))
    clock.tick(10)
    assert jobs.stale_jobs() == []
    clock.tick(120)
    assert [j.id for j in jobs.stale_jobs()] == [job.id]


def test_recovery_skips_jobs_that_finished_during_the_scan(jobs, job, clock, db):
    jobs.start(job.id, "w1")
    clock.tick(61)
    stale = jobs.stale_jobs()
    db.execute("UPDATE jobs SET state=? WHERE id=?", (COMPLETED, job.id))
    assert stale                               # we read it as running…
    assert jobs.recover_stale() == []          # …but do not resurrect it
    assert jobs.get(job.id).state == COMPLETED


def test_checkpoint_survives_a_crash(jobs, job, clock):
    jobs.start(job.id, "w1")
    jobs.save_checkpoint(job.id, {"frontier_depth": 2, "sitemap_offset": 400})
    clock.tick(61)
    jobs.recover_stale()
    assert jobs.get(job.id).checkpoint == {"frontier_depth": 2, "sitemap_offset": 400}


# ---------------------------------------------------- progress and the ETA

def test_progress_is_applied_as_deltas(jobs, job):
    jobs.start(job.id, "w1")
    jobs.record_progress(job.id, pages=3, chunks=12, bytes_fetched=5000)
    jobs.record_progress(job.id, pages=2, chunks=8, bytes_fetched=1000)
    current = jobs.get(job.id)
    assert (current.pages_done, current.chunks_written, current.bytes_fetched) == (5, 20, 6000)


def test_eta_is_derived_from_observed_throughput(jobs, job, clock):
    jobs.start(job.id, "w1")
    for _ in range(10):                        # 10 pages at 2s each
        clock.tick(2)
        jobs.record_progress(job.id, pages=1)
    current = jobs.get(job.id)
    assert current.pages_done == 10
    assert jobs.throughput(job.id) == pytest.approx(0.5, rel=0.2)
    # 90 pages left at ~0.5 pages/s ⇒ ~180s
    assert current.eta_seconds == pytest.approx(180, rel=0.2)


def test_eta_reacts_to_a_crawl_slowing_down(jobs, job, clock):
    jobs.start(job.id, "w1")
    for _ in range(10):
        clock.tick(1)
        jobs.record_progress(job.id, pages=1)
    fast = jobs.get(job.id).eta_seconds
    for _ in range(5):
        clock.tick(20)                         # rate limited
        jobs.record_progress(job.id, pages=1)
    assert jobs.get(job.id).eta_seconds > fast * 2


def test_eta_is_none_when_it_cannot_be_measured(jobs, source_id, clock):
    """No denominator and no throughput ⇒ no number. A guessed ETA is worse
    than an absent one because people plan around it."""
    no_estimate = jobs.create(source_id, "crawl")           # pages_total_estimate=0
    jobs.start(no_estimate.id, "w1")
    clock.tick(5)
    assert jobs.record_progress(no_estimate.id, pages=1).eta_seconds is None

    fresh = jobs.create(source_id, "crawl", pages_total_estimate=50)
    jobs.start(fresh.id, "w1")
    assert jobs.record_progress(fresh.id).eta_seconds is None   # nothing observed yet


def test_eta_is_cleared_when_the_job_finishes(jobs, job, clock):
    jobs.start(job.id, "w1")
    for _ in range(5):
        clock.tick(1)
        jobs.record_progress(job.id, pages=1)
    assert jobs.get(job.id).eta_seconds is not None
    assert jobs.complete(job.id).eta_seconds is None


def test_percent_is_none_without_an_estimate(jobs, source_id):
    job = jobs.create(source_id, "crawl")
    assert job.percent is None
    assert jobs.set_total_estimate(job.id, 200).percent == 0.0


# ------------------------------------------------------- log bounding policy

def test_info_logs_are_sampled_after_the_verbatim_prefix(jobs, job):
    """Fixture policy: prefix=3, sample=1-in-5, cap=10. A 100k-page crawl must
    not write 100k info rows."""
    written = [jobs.log(job.id, "info", f"fetched page {i}") for i in range(40)]
    assert sum(written) < 40                    # most were dropped
    stats = jobs.log_stats(job.id)
    assert stats["seen"] == 40
    assert stats["written"] + stats["dropped"] == 40
    assert stats["written"] <= 10               # the hard cap holds


def test_first_lines_of_a_job_are_never_sampled_away(jobs, job):
    """Setup failures all happen at the start, so the head of the log is kept
    in full."""
    assert [jobs.log(job.id, "info", f"line {i}") for i in range(3)] == [True] * 3


def test_warnings_and_errors_are_always_written(jobs, job):
    for i in range(40):
        jobs.log(job.id, "info", f"noise {i}")
    assert jobs.log(job.id, "error", "500 from origin", url="https://x/a") is True
    assert jobs.log(job.id, "warn", "slow response") is True
    levels = [entry.level for entry in jobs.logs(job.id)]
    assert "error" in levels and "warn" in levels


def test_hard_cap_evicts_chatty_lines_before_errors(jobs, job):
    """A job that fails after a million info lines must still have its errors."""
    for i in range(5):
        jobs.log(job.id, "error", f"error {i}", url=f"https://x/{i}")
    for i in range(500):
        jobs.log(job.id, "info", f"page {i}")
    stored = jobs.logs(job.id, limit=100)
    assert len(stored) <= 10                    # cap
    assert sum(1 for e in stored if e.level == "error") == 5
    assert jobs.log_stats(job.id)["dropped"] > 400


def test_cap_is_a_true_bound_even_for_errors_alone(jobs, job):
    for i in range(50):
        jobs.log(job.id, "error", f"error {i}")
    assert len(jobs.logs(job.id, limit=100)) == 10
    # oldest errors roll off — "keep every error forever" is not a bound
    assert "error 49" in {e.message for e in jobs.logs(job.id, limit=100)}
    assert "error 0" not in {e.message for e in jobs.logs(job.id, limit=100)}


def test_log_detail_and_filtering_round_trip(jobs, job):
    jobs.log(job.id, "error", "fetch failed", url="https://x/a",
             detail={"status": 503, "attempt": 2})
    entry = jobs.logs(job.id, level="error")[0]
    assert entry.url == "https://x/a"
    assert entry.detail == {"status": 503, "attempt": 2}
    assert jobs.logs(job.id, level="debug") == []


def test_unknown_log_level_is_rejected(jobs, job):
    with pytest.raises(ValueError):
        jobs.log(job.id, "critical", "…")


# ------------------------------------------------------------------- listing

def test_list_filters_by_source_state_and_activity(jobs, sources, source_id):
    other = sources.create("sitemap", "Other").id
    a = jobs.create(source_id, "crawl")
    b = jobs.create(source_id, "sync")
    jobs.create(other, "reindex")
    jobs.start(a.id, "w1")
    jobs.start(b.id, "w1")
    jobs.complete(b.id)

    assert {j.id for j in jobs.list(source_id=source_id)} == {a.id, b.id}
    assert [j.id for j in jobs.list(state=RUNNING)] == [a.id]
    assert {j.id for j in jobs.list(source_id=source_id, active_only=True)} == {a.id}


def test_get_unknown_job_raises(jobs):
    with pytest.raises(KeyError):
        jobs.get("nope")


def test_job_to_dict_is_json_shaped(jobs, job):
    payload = job.to_dict()
    assert payload["state"] == PENDING and payload["checkpoint"] == {}
    assert payload["percent"] == 0.0
