"""REST API surface: system, repos, indexing runs, search, chat, auth."""

from __future__ import annotations

from fastapi.testclient import TestClient

from codeforge.api.app import create_app
from codeforge.config import Settings
from codeforge.container import Container


def test_health_reports_backends(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["graph_backend"] == "sqlite"
    assert body["llm_provider"] == "mock"


def test_settings_endpoint_redacts_secrets(client):
    body = client.get("/api/settings").json()
    assert body["llm_provider"] == "mock"
    assert body["auth_enabled"] is False
    assert "github_token" not in body          # only booleans leave the server
    assert body["github_configured"] is False


def test_metrics_endpoints(client):
    assert client.get("/api/metrics").status_code == 200
    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert prom.headers["content-type"].startswith("text/plain")


def test_repo_requires_url_or_local_path(client):
    assert client.post("/api/repos", json={}).status_code == 422


def test_repo_lifecycle_and_search(client, indexed_repo, sample_repo):
    body = client.get(f"/api/repos/{indexed_repo}").json()
    assert body["graph"]["total_nodes"] > 0
    assert body["embeddings"] > 0

    files = client.get(f"/api/repos/{indexed_repo}/files").json()
    paths = [f["path"] for f in files]
    assert "pkg/math_utils.py" in paths and "main.py" in paths

    filtered = client.get(f"/api/repos/{indexed_repo}/files", params={"prefix": "pkg/"}).json()
    assert all(f["path"].startswith("pkg/") for f in filtered)

    content = client.get(f"/api/repos/{indexed_repo}/file",
                         params={"path": "pkg/math_utils.py"}).json()
    assert "def add" in content["content"]

    escape = client.get(f"/api/repos/{indexed_repo}/file", params={"path": "../../etc/passwd"})
    assert escape.status_code in (400, 404)
    assert "passwd" not in escape.text

    hits = client.post(f"/api/repos/{indexed_repo}/search",
                       json={"query": "add two numbers", "k": 3}).json()
    assert hits
    assert any("math_utils" in (h.get("path") or "") for h in hits)

    assert client.delete(f"/api/repos/{indexed_repo}").status_code == 200
    assert client.get(f"/api/repos/{indexed_repo}").status_code == 404


def test_run_status_unknown_id_404(client):
    assert client.get("/api/runs/nope").status_code == 404


def test_chat_round_trip(client, indexed_repo):
    conv = client.post("/api/conversations", json={"repo_id": indexed_repo, "title": "t"})
    assert conv.status_code == 201
    cid = conv.json()["id"]

    reply = client.post(f"/api/conversations/{cid}/messages",
                        json={"text": "What does add do?"})
    assert reply.status_code == 200
    assert reply.json()["reply"]

    history = client.get(f"/api/conversations/{cid}/messages").json()
    roles = [m["role"] for m in history]
    assert "user" in roles and "assistant" in roles


def test_bearer_auth_enforced(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", llm_provider="mock",
                        embedding_provider="local", auth_token="sekrit",
                        sync_interval_minutes=0)
    client = TestClient(create_app(Container(settings)))

    assert client.get("/api/health").status_code == 200          # health stays open
    assert client.get("/api/repos").status_code == 401
    assert client.get("/api/repos",
                      headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/repos",
                      headers={"Authorization": "Bearer sekrit"}).status_code == 200
