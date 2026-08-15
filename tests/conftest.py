"""Shared fixtures. Everything runs offline: mock LLM, local hash embedder,
SQLite graph/vector backends, tmp_path data dirs."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from codeforge.api.app import create_app
from codeforge.config import Settings
from codeforge.container import Container
from codeforge.integrations import health


@pytest.fixture(autouse=True)
def _no_real_network_calls(monkeypatch):
    """Nothing in this suite may reach the real network. Every connector
    health probe AND the Copilot connector's live-reachability detect() (it
    has no other way to tell "configured" apart from Settings.bridge_url's
    non-empty default) go through health.httpx — refuse connections here so
    a test that forgets to mock a specific response gets a clean, fast,
    deterministic ConnectError instead of a real multi-second call out to
    whatever happens to be listening on localhost:3998 on the machine
    running the suite. Tests that need a specific bridge response set their
    own monkeypatch.setattr(health.httpx, "get", ...) afterward, which wins."""
    def refuse(url, *a, **kw):
        raise httpx.ConnectError("network disabled in tests", request=httpx.Request("GET", url))
    monkeypatch.setattr(health.httpx, "get", refuse)
    monkeypatch.setattr(health.httpx, "post", refuse)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        graph_backend="sqlite",
        vector_backend="sqlite",
        embedding_provider="local",
        llm_provider="mock",
        sync_interval_minutes=0,
        # Local-folder indexing is default-deny in production (see
        # codeforge/sync/local_folder.py). Tests build their fixtures under
        # tmp_path, so allowing exactly that — and nothing else — is both what
        # a correctly-configured server looks like and a guard: a test that
        # reaches for a real path on the machine running the suite fails.
        knowledge_local_roots=str(tmp_path),
    )


@pytest.fixture
def container(settings: Settings) -> Container:
    return Container(settings)


@pytest.fixture
def client(container: Container) -> TestClient:
    return TestClient(create_app(container))


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """A tiny plain-directory (non-git) Python project."""
    repo = tmp_path / "sample-repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "math_utils.py").write_text(
        '"""Math helpers."""\n\n\n'
        "def add(a, b):\n"
        '    """Add two numbers."""\n'
        "    return a + b\n\n\n"
        "def multiply(a, b):\n"
        '    """Multiply two numbers."""\n'
        "    return add(a, 0) * b\n"
    )
    (repo / "main.py").write_text(
        "from pkg.math_utils import add, multiply\n\n\n"
        "def main():\n"
        "    print(add(2, 3), multiply(4, 5))\n\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
    (repo / "README.md").write_text("# Sample\n\nFixture project for tests.\n")
    return repo


@pytest.fixture
def wait_until():
    """wait_until(predicate, timeout=…) -> last truthy predicate() result."""

    def waiter(predicate, timeout: float = 30.0, interval: float = 0.1):
        deadline = time.time() + timeout
        while time.time() < deadline:
            result = predicate()
            if result:
                return result
            time.sleep(interval)
        raise TimeoutError(f"condition not met within {timeout}s")

    return waiter


@pytest.fixture
def indexed_repo(client: TestClient, sample_repo: Path, wait_until) -> str:
    """Register the sample repo, run a full indexing pass, return repo_id."""
    r = client.post("/api/repos", json={"local_path": str(sample_repo), "name": "sample"})
    assert r.status_code == 201, r.text
    repo_id = r.json()["id"]

    r = client.post(f"/api/repos/{repo_id}/runs", json={"kind": "full"})
    assert r.status_code == 201, r.text
    run_id = r.json()["id"]

    status = wait_until(
        lambda: (s := client.get(f"/api/runs/{run_id}").json())["status"]
        in ("completed", "failed", "cancelled") and s)
    assert status["status"] == "completed", status
    return repo_id
