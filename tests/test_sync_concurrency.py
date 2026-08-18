"""Manual sync (the dashboard's Sync button): starting a run must claim the
repo before the slow planning phase, and the repo list must expose live
progress for the run that is in flight.

The bug both halves come from: planning a managed incremental fetches the
remote *first*, and on a large repo that takes tens of seconds. The old
check-then-insert guard left that whole window unclaimed, so a second Sync
click started a duplicate run over the same files — while the dashboard, which
refreshed once the instant the POST returned, showed no sign either run
existed.
"""

from __future__ import annotations

import threading
import time

import pytest

from codeforge.ingestion import gitops
from codeforge.ingestion.pipeline import FAILED, PAUSED, PENDING


@pytest.fixture
def repo_id(container, sample_repo) -> str:
    """A managed (url-backed) repo that has already been indexed once, so
    start_run takes the incremental path that fetches the remote."""
    rid = container.pipeline.register_repo(local_path=str(sample_repo), name="sample")["id"]
    container.pipeline.db.execute(
        "UPDATE repos SET url=?, last_indexed_commit=? WHERE id=?",
        ("https://example.invalid/sample.git", "0" * 40, rid))
    return rid


def _fake_gitops(monkeypatch, fetch, changes=None):
    """Point planning at an in-memory diff so the test controls its timing."""
    changes = changes if changes is not None else gitops.ChangedFiles([], [], [], [])
    monkeypatch.setattr(gitops, "is_git_repo", lambda p: True)
    monkeypatch.setattr(gitops, "fetch_and_update", fetch)
    monkeypatch.setattr(gitops, "head_commit", lambda p: "1" * 40)
    monkeypatch.setattr(gitops, "diff_commits", lambda p, old, new: changes)


def _active_rows(pipeline, repo_id):
    return pipeline.db.query(
        "SELECT id, status FROM pipeline_runs WHERE repo_id=? AND status IN "
        "('pending','running','paused','stopping')", (repo_id,))


def test_second_sync_click_during_the_fetch_is_rejected(container, repo_id, monkeypatch):
    """The duplicate-run bug: two clicks a few seconds apart both used to pass
    the guard, because neither had written a run row yet."""
    pipeline = container.pipeline
    fetching, release = threading.Event(), threading.Event()

    def slow_fetch(repo_dir, branch):
        fetching.set()
        release.wait(10)

    _fake_gitops(monkeypatch, slow_fetch)

    first: list = []
    worker = threading.Thread(
        target=lambda: first.append(pipeline.start_run(repo_id, kind="incremental")))
    worker.start()
    try:
        assert fetching.wait(5), "planning never reached the fetch"
        # The click that lands while the first run is still fetching.
        with pytest.raises(ValueError, match="already active"):
            pipeline.start_run(repo_id, kind="incremental")
        assert len(_active_rows(pipeline, repo_id)) == 1
    finally:
        release.set()
        worker.join(10)
    assert first and first[0]["status"] == "completed"      # no changes to index


def test_claim_is_released_when_there_is_nothing_to_index(container, repo_id, monkeypatch):
    """The no-op path must not leave the claim behind, or the next sync would
    be refused forever."""
    pipeline = container.pipeline
    _fake_gitops(monkeypatch, lambda repo_dir, branch: None)

    result = pipeline.start_run(repo_id, kind="incremental")
    assert result["id"] is None
    assert _active_rows(pipeline, repo_id) == []
    assert pipeline.db.query(
        "SELECT id FROM pipeline_runs WHERE repo_id=?", (repo_id,)) == []


def test_a_failed_fetch_frees_the_repo_and_records_why(container, repo_id, monkeypatch):
    """A claim stuck in 'pending' would wedge every later run on this repo."""
    pipeline = container.pipeline

    def boom(repo_dir, branch):
        raise RuntimeError("fatal: could not read from remote repository")

    _fake_gitops(monkeypatch, boom)

    with pytest.raises(RuntimeError):
        pipeline.start_run(repo_id, kind="incremental")

    assert _active_rows(pipeline, repo_id) == []
    row = pipeline.db.query_one(
        "SELECT status, error FROM pipeline_runs WHERE repo_id=?", (repo_id,))
    assert row["status"] == FAILED
    assert "could not read from remote" in row["error"]

    # and the repo is syncable again
    _fake_gitops(monkeypatch, lambda repo_dir, branch: None)
    assert pipeline.start_run(repo_id, kind="incremental")["id"] is None


def test_planning_run_is_not_healed_to_paused(container, repo_id, monkeypatch):
    """A run in the planning window has no worker thread yet, but it is not an
    orphan — the dashboard poll lands in that window on every large sync."""
    pipeline = container.pipeline
    fetching, release = threading.Event(), threading.Event()

    def slow_fetch(repo_dir, branch):
        fetching.set()
        release.wait(10)

    _fake_gitops(monkeypatch, slow_fetch)
    worker = threading.Thread(target=lambda: pipeline.start_run(repo_id, kind="incremental"))
    worker.start()
    try:
        assert fetching.wait(5)
        run_id = _active_rows(pipeline, repo_id)[0]["id"]
        assert pipeline.run_status(run_id)["status"] == PENDING
        assert pipeline._run_row(run_id)["status"] == PENDING   # not healed to paused
    finally:
        release.set()
        worker.join(10)


def test_list_repos_reports_the_in_flight_run(container, repo_id):
    """What the dashboard card renders: which run is going, and how far."""
    pipeline = container.pipeline
    pipeline.db.execute(
        "INSERT INTO pipeline_runs (id, repo_id, kind, status, total_files, created_at)"
        " VALUES (?,?,?,?,?,?)", ("syncrun001", repo_id, "incremental", "running", 4, time.time()))
    pipeline.db.executemany(
        "INSERT INTO file_tasks (run_id, path, status) VALUES (?,?,?)",
        [("syncrun001", "a.py", "completed"), ("syncrun001", "b.py", "failed"),
         ("syncrun001", "c.py", "processing"), ("syncrun001", "d.py", "pending")])

    repo = next(r for r in pipeline.list_repos() if r["id"] == repo_id)
    run = repo["active_run"]
    assert run["id"] == "syncrun001"
    assert run["kind"] == "incremental" and run["status"] == "running"
    assert run["done"] == 2 and run["total_files"] == 4      # completed + failed
    assert run["percent"] == 50.0


def test_list_repos_has_no_active_run_when_idle(container, repo_id):
    pipeline = container.pipeline
    pipeline.db.execute(
        "INSERT INTO pipeline_runs (id, repo_id, kind, status, total_files, created_at)"
        " VALUES (?,?,?,?,?,?)", ("doneRun001", repo_id, "full", "completed", 2, time.time()))
    repo = next(r for r in pipeline.list_repos() if r["id"] == repo_id)
    assert repo["active_run"] is None


def test_restart_drops_taskless_claims_but_resumes_real_runs(container, repo_id):
    """A process killed mid-planning leaves a claim with no work queue; parking
    it paused would make it a permanent phantom 'active' run."""
    pipeline = container.pipeline
    pipeline.db.execute(
        "INSERT INTO pipeline_runs (id, repo_id, kind, status, total_files, created_at)"
        " VALUES (?,?,?,?,?,?)", ("claimrun01", repo_id, "incremental", PENDING, 0, time.time()))
    pipeline.db.execute(
        "INSERT INTO pipeline_runs (id, repo_id, kind, status, total_files, created_at)"
        " VALUES (?,?,?,?,?,?)", ("realrun001", repo_id, "full", "running", 1, time.time()))
    pipeline.db.execute(
        "INSERT INTO file_tasks (run_id, path, status) VALUES (?,?,?)",
        ("realrun001", "main.py", "processing"))

    pipeline.recover_after_restart()

    assert pipeline.db.query_one(
        "SELECT id FROM pipeline_runs WHERE id='claimrun01'") is None
    assert pipeline._run_row("realrun001")["status"] == PAUSED
    assert pipeline.db.query_one(
        "SELECT status FROM file_tasks WHERE run_id='realrun001'")["status"] == "pending"


def test_get_api_repos_serializes_the_in_flight_run(client, container, repo_id):
    """GET /api/repos is what the dashboard polls — the progress fields have to
    survive the route, not just exist on the service."""
    pipeline = container.pipeline
    pipeline.db.execute(
        "INSERT INTO pipeline_runs (id, repo_id, kind, status, total_files, created_at)"
        " VALUES (?,?,?,?,?,?)", ("httprun001", repo_id, "incremental", "running", 5, time.time()))
    pipeline.db.executemany(
        "INSERT INTO file_tasks (run_id, path, status) VALUES (?,?,?)",
        [("httprun001", "a.py", "completed"), ("httprun001", "b.py", "completed"),
         ("httprun001", "c.py", "skipped"), ("httprun001", "d.py", "pending"),
         ("httprun001", "e.py", "pending")])

    body = client.get("/api/repos").json()
    run = next(r for r in body if r["id"] == repo_id)["active_run"]
    assert run["id"] == "httprun001"
    assert (run["done"], run["total_files"], run["percent"]) == (3, 5, 60.0)
    assert run["kind"] == "incremental" and run["status"] == "running"
    assert "current_file" in run
