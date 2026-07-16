"""Account-login coding-agent connectors (Claude Code / Codex / Copilot):
catalog presence, active resolution from provider settings + agent profiles,
and bridge health probes. Everything offline — httpx is monkeypatched."""

from __future__ import annotations

import httpx

from codeforge.integrations import health

AGENT_IDS = {"claude_code", "codex", "copilot"}


def _catalog(client) -> dict[str, dict]:
    return {c["id"]: c for c in client.get("/api/connectors").json()}


def test_agent_clis_appear_in_catalog_as_agents_kind(client):
    cat = _catalog(client)
    assert AGENT_IDS <= set(cat)
    for cid in AGENT_IDS:
        assert cat[cid]["kind"] == "agents"
        # bridge_url has a default, so they are configured out of the box
        assert cat[cid]["configured"] is True
        assert any(f["setting"] == "bridge_url" and f["set"]
                   for f in cat[cid]["config"])


def test_no_agent_cli_active_on_mock_platform(client):
    cat = _catalog(client)
    assert not any(cat[cid]["active"] for cid in AGENT_IDS)


def test_platform_bridge_provider_marks_claude_code_active(client, container):
    container.reconfigure_llm(llm_provider="bridge")
    cat = _catalog(client)
    assert cat["claude_code"]["active"] is True
    assert cat["codex"]["active"] is False


def test_agent_profile_provider_marks_connector_active(client, container):
    container.agent_profiles.set("security", provider="codex")
    cat = _catalog(client)
    assert cat["codex"]["active"] is True
    # disabled profiles do not count
    container.agent_profiles.set("security", enabled=False)
    assert _catalog(client)["codex"]["active"] is False


def _fake_bridge(monkeypatch, payload: dict):
    def fake_get(url, headers=None, auth=None, timeout=None,
                 follow_redirects=None):
        return httpx.Response(200, json=payload,
                              headers={"content-type": "application/json"},
                              request=httpx.Request("GET", url))
    monkeypatch.setattr(health.httpx, "get", fake_get)


def test_claude_code_probe_reports_account_login(client, monkeypatch):
    _fake_bridge(monkeypatch, {"status": "claude-service running"})
    out = client.post("/api/connectors/claude_code/test").json()
    assert out["ok"] is True and "no API key" in out["detail"]


def test_codex_probe_fails_when_binary_missing(client, monkeypatch):
    _fake_bridge(monkeypatch, {"codex_available": False})
    out = client.post("/api/connectors/codex/test").json()
    assert out["ok"] is False and "codex CLI" in out["detail"]

    _fake_bridge(monkeypatch, {"codex_available": True})
    assert client.post("/api/connectors/codex/test").json()["ok"] is True


def test_copilot_probe_untestable_on_standalone_bridge(client, monkeypatch):
    _fake_bridge(monkeypatch, {"mode": "isolated one-shot"})
    out = client.post("/api/connectors/copilot/test").json()
    assert out["ok"] is None and "VS Code" in out["detail"]

    _fake_bridge(monkeypatch, {"copilot_available": True})
    assert client.post("/api/connectors/copilot/test").json()["ok"] is True


def test_bridge_unreachable_surfaces_as_failure(client, monkeypatch):
    def fake_get(url, headers=None, auth=None, timeout=None,
                 follow_redirects=None):
        raise httpx.ConnectError("connection refused",
                                 request=httpx.Request("GET", url))
    monkeypatch.setattr(health.httpx, "get", fake_get)
    out = client.post("/api/connectors/claude_code/test").json()
    assert out["ok"] is False


def test_bridge_url_editable_through_connector_api(client, container):
    r = client.put("/api/connectors/claude_code",
                   json={"bridge_url": "http://10.0.0.5:3998"})
    assert r.status_code == 200
    assert container.settings.bridge_url == "http://10.0.0.5:3998"
    r = client.put("/api/connectors/claude_code", json={"bridge_url": ""})
    assert r.status_code == 200
    out = client.post("/api/connectors/claude_code/test").json()
    assert out["ok"] is False and "not configured" in out["detail"]