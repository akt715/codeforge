"""Pipeline run-status integrity: terminal states are immutable (a late
pause/resume must never flip a completed run back to running — the "stuck
running" bug), the worker honors cancel/stop that land during the linking
stage, and runs orphaned by a killed process self-heal to paused."""

from __future__ import annotations

import time

import pytest

from codeforge.ingestion.pipeline import (CANCELLED, COMPLETED, FAILED, PAUSED,
                                          PENDING, RUNNING)


def _insert_run(pipeline, repo_id: str, status: str, run_id: str = "testrun01",
                total: int = 2) -> str:
    pipeline.db.execute(
        "INSERT INTO pipeline_runs (id, repo_id, kind, status, total_files, created_at)"
        " VALUES (?,?,?,?,?,?)", (run_id, repo_id, "full", status, total, time.time()))
    return run_id


def _status_of(pipeline, run_id: str) -> str:
    return pipeline._run_row(run_id)["status"]


@pytest.fixture
def repo_id(container, sample_repo) -> str:
    return container.pipeline.register_repo(local_path=str(sample_repo),
                                            name="sample")["id"]


# ---------------- terminal-state immutability -----------------------------------

@pytest.mark.parametrize("terminal", [COMPLETED, FAILED, CANCELLED])
def test_terminal_status_survives_late_writes(container, repo_id, terminal):
    """The stuck-running bug: a resume/pause racing the worker's final write
    used to stamp a finished run back to running/paused forever."""
    pipeline = container.pipeline
    run_id = _insert_run(pipeline, repo_id, terminal)
    for late in (RUNNING, PAUSED, PENDING):
        pipeline._set_status(run_id, late)
        assert _status_of(pipeline, run_id) == terminal
    pipeline._set_status(run_id, COMPLETED, finished=True)
    assert _status_of(pipeline, run_id) == terminal


def test_completion_write_cannot_clobber_a_cancel(container, repo_id):
    """A cancel that lands during the linking stage must win over the
    worker's COMPLETED write, not be silently overwritten."""
    pipeline = container.pipeline
    run_id = _insert_run(pipeline, repo_id, RUNNING)
    pipeline.cancel(run_id)
    assert _status_of(pipeline, run_id) == CANCELLED
    pipeline._set_status(run_id, COMPLETED, finished=True)   # the worker's write
    assert _status_of(pipeline, run_id) == CANCELLED


def test_pause_and_resume_on_a_completed_run_are_noops(container, repo_id):
    pipeline = container.pipeline
    run_id = _insert_run(pipeline, repo_id, COMPLETED)
    assert pipeline.pause(run_id)["status"] == COMPLETED
    assert pipeline.resume(run_id)["status"] == COMPLETED
    assert _status_of(pipeline, run_id) == COMPLETED


def test_stopped_stays_resumable(container, repo_id):
    """STOPPED is deliberately not terminal — stop keeps the queue so resume
    can respawn the worker and pick the run back up."""
    pipeline = container.pipeline
    run_id = _insert_run(pipeline, repo_id, "stopped")
    pipeline.db.execute("INSERT INTO file_tasks (run_id, path, status) VALUES (?,?,?)",
                        (run_id, "pkg/math_utils.py", "pending"))
    out = pipeline.resume(run_id)
    assert out["status"] in (PENDING, RUNNING, COMPLETED)   # respawned


# ---------------- orphaned-run healing -------------------------------------------

def test_orphaned_running_run_heals_to_paused(container, repo_id):
    """A run left 'running' by a killed process (no worker thread exists) can
    never finish — run_status parks it paused and requeues in-flight files,
    so Resume works instead of showing 'running' forever."""
    pipeline = container.pipeline
    run_id = _insert_run(pipeline, repo_id, RUNNING)
    pipeline.db.execute("INSERT INTO file_tasks (run_id, path, status) VALUES (?,?,?)",
                        (run_id, "pkg/math_utils.py", "processing"))
    out = pipeline.run_status(run_id)
    assert out["status"] == PAUSED
    tasks = pipeline.file_tasks(run_id)
    assert [t["status"] for t in tasks] == ["pending"]


def test_healthy_and_finished_runs_are_not_healed(container, repo_id):
    pipeline = container.pipeline
    done = _insert_run(pipeline, repo_id, COMPLETED, run_id="donerun001")
    assert pipeline.run_status(done)["status"] == COMPLETED
    paused = _insert_run(pipeline, repo_id, PAUSED, run_id="pausedrun01")
    assert pipeline.run_status(paused)["status"] == PAUSED   # legitimately workerless


# ---------------- end-to-end: the reported bug -----------------------------------

def test_completed_ingestion_never_reverts_to_running(client, indexed_repo, container):
    """Full ingestion finishes, then late pause/resume clicks arrive (the
    real-world trigger): the run must keep reporting completed."""
    runs = client.get(f"/api/runs?repo_id={indexed_repo}").json()
    run_id = runs[0]["id"]
    assert runs[0]["status"] == COMPLETED
    client.post(f"/api/runs/{run_id}/pause")
    client.post(f"/api/runs/{run_id}/resume")
    assert client.get(f"/api/runs/{run_id}").json()["status"] == COMPLETED
