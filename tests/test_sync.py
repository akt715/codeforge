"""Incremental sync: committed diffs, working-tree changes (the dev workflow),
deletions, no-change short-circuit, and the fetch path for URL-registered repos."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _make_git_repo(root: Path) -> Path:
    repo = root / "syncrepo"
    repo.mkdir()
    (repo / "a.py").write_text("def alpha():\n    return 1\n")
    (repo / "b.py").write_text("def beta():\n    return 2\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "initial")
    return repo


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    return _make_git_repo(tmp_path)


def _index_full(client, wait_until, repo_id: str) -> None:
    run = client.post(f"/api/repos/{repo_id}/runs", json={"kind": "full"}).json()
    _wait_run(client, wait_until, run["id"])


def _wait_run(client, wait_until, run_id: str) -> dict:
    status = wait_until(
        lambda: (s := client.get(f"/api/runs/{run_id}").json())["status"]
        in ("completed", "failed", "cancelled") and s)
    assert status["status"] == "completed", status
    return status


def _register_local(client, path: Path) -> str:
    r = client.post("/api/repos", json={"local_path": str(path), "name": "sync"})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_sync_picks_up_committed_changes(client, wait_until, git_repo):
    repo_id = _register_local(client, git_repo)
    _index_full(client, wait_until, repo_id)

    (git_repo / "a.py").write_text("def alpha():\n    return 42\n")
    (git_repo / "c.py").write_text("def gamma():\n    return 3\n")
    (git_repo / "b.py").unlink()
    _git(git_repo, "add", "-A")
    _git(git_repo, "commit", "-qm", "changes")

    out = client.post(f"/api/repos/{repo_id}/sync").json()
    assert out["id"], out
    _wait_run(client, wait_until, out["id"])

    files = {f["path"] for f in client.get(f"/api/repos/{repo_id}/files").json()}
    assert files == {"a.py", "c.py"}          # b.py removed from the index


def test_sync_picks_up_uncommitted_and_untracked_changes(client, wait_until, git_repo):
    """The developer workflow: edits on disk, nothing committed. This was the
    'incremental sync not working' bug — diffing commit..HEAD saw nothing."""
    repo_id = _register_local(client, git_repo)
    _index_full(client, wait_until, repo_id)

    (git_repo / "a.py").write_text("def alpha():\n    return 99\n")   # modified, unstaged
    (git_repo / "d.py").write_text("def epsilon():\n    return 5\n")  # untracked
    (git_repo / "b.py").unlink()                                      # deleted, unstaged

    out = client.post(f"/api/repos/{repo_id}/sync").json()
    assert out["id"], f"sync ignored working-tree changes: {out}"
    _wait_run(client, wait_until, out["id"])

    files = {f["path"] for f in client.get(f"/api/repos/{repo_id}/files").json()}
    assert "d.py" in files and "b.py" not in files
    hits = client.post(f"/api/repos/{repo_id}/search",
                       json={"query": "epsilon", "k": 3}).json()
    assert any(h["path"] == "d.py" for h in hits)


def test_sync_reports_no_changes_when_clean(client, wait_until, git_repo):
    repo_id = _register_local(client, git_repo)
    _index_full(client, wait_until, repo_id)

    out = client.post(f"/api/repos/{repo_id}/sync").json()
    assert out["id"] is None
    assert "no changes" in out["message"]


def test_sync_fetches_new_commits_for_url_repos(client, wait_until, tmp_path):
    """URL-registered repos mirror their remote: pushing to origin and syncing
    must index the new commits (uses a local directory as the 'remote')."""
    origin = _make_git_repo(tmp_path)

    r = client.post("/api/repos", json={"url": str(origin), "name": "remote-sync"})
    assert r.status_code == 201, r.text
    repo_id = r.json()["id"]
    _index_full(client, wait_until, repo_id)

    (origin / "remote_new.py").write_text("def zeta():\n    return 6\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "remote change")

    out = client.post(f"/api/repos/{repo_id}/sync").json()
    assert out["id"], out
    _wait_run(client, wait_until, out["id"])

    files = {f["path"] for f in client.get(f"/api/repos/{repo_id}/files").json()}
    assert "remote_new.py" in files
