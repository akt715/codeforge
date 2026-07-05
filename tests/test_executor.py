"""ExecutionEngine: isolated workspaces, edits, diffs, commits."""

from __future__ import annotations

import pytest

from codeforge.agents.executor import ExecutionEngine
from codeforge.ingestion import gitops

WF = "wf-test-1"


@pytest.fixture
def engine(tmp_path):
    return ExecutionEngine(tmp_path / "workspaces")


def test_prepare_from_plain_directory_creates_git_workspace(engine, sample_repo):
    ws = engine.prepare(WF, str(sample_repo), "codeforge/test-branch")
    assert ws.exists()
    assert gitops.is_git_repo(ws)
    assert (ws / "main.py").exists()
    assert not (ws / "main.py").samefile(sample_repo / "main.py")
    branch = gitops.run_git(ws, "rev-parse", "--abbrev-ref", "HEAD").strip()
    assert branch == "codeforge/test-branch"


def test_prepare_from_git_repo_clones(engine, sample_repo):
    gitops.run_git(sample_repo, "init")
    gitops.run_git(sample_repo, "add", "-A")
    gitops.run_git(sample_repo, "-c", "user.email=t@t", "-c", "user.name=t",
                   "commit", "-m", "init")
    ws = engine.prepare(WF, str(sample_repo), "codeforge/cloned")
    assert gitops.is_git_repo(ws)
    branch = gitops.run_git(ws, "rev-parse", "--abbrev-ref", "HEAD").strip()
    assert branch == "codeforge/cloned"


def test_edits_stay_inside_workspace(engine, sample_repo):
    engine.prepare(WF, str(sample_repo), "b")
    engine.write_file(WF, "pkg/new_module.py", "VALUE = 1\n")
    assert engine.read_file(WF, "pkg/new_module.py") == "VALUE = 1\n"
    assert not (sample_repo / "pkg" / "new_module.py").exists()   # source untouched

    engine.delete_file(WF, "pkg/new_module.py")
    assert engine.read_file(WF, "pkg/new_module.py") == ""


def test_diff_reflects_changes(engine, sample_repo):
    engine.prepare(WF, str(sample_repo), "b")
    assert engine.diff(WF).strip() == ""
    engine.write_file(WF, "main.py", "print('changed')\n")
    diff = engine.diff(WF)
    assert "main.py" in diff and "+print('changed')" in diff


def test_commit_returns_hash(engine, sample_repo):
    engine.prepare(WF, str(sample_repo), "b")
    engine.write_file(WF, "noted.txt", "hello\n")
    commit = engine.commit(WF, "test commit")
    assert len(commit) >= 7
    assert engine.diff(WF).strip() == ""   # nothing staged after commit


def test_run_command_captures_output_and_exit_code(engine, sample_repo):
    engine.prepare(WF, str(sample_repo), "b")
    ok = engine.run_command(WF, "echo hello && exit 0")
    assert ok["exit_code"] == 0 and "hello" in ok["stdout"]
    bad = engine.run_command(WF, "exit 3")
    assert bad["exit_code"] == 3


def test_run_command_timeout(engine, sample_repo):
    engine.prepare(WF, str(sample_repo), "b")
    res = engine.run_command(WF, "sleep 5", timeout=1)
    assert res["exit_code"] == -1
    assert "timed out" in res["stderr"]


def test_cleanup_removes_workspace(engine, sample_repo):
    ws = engine.prepare(WF, str(sample_repo), "b")
    engine.cleanup(WF)
    assert not ws.exists()
    engine.cleanup(WF)   # idempotent
