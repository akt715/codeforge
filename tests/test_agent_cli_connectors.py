"""Account-login coding-agent connectors (Claude Code / Codex / Copilot):
catalog presence, active resolution from provider settings + agent profiles,
and health probes. Claude Code and Codex are spawned directly (binary
discovery + a real CLI turn); Copilot still goes through the VS Code bridge.
Everything offline — binary finders, provider probes and httpx are
monkeypatched."""

from __future__ import annotations

import httpx

from codeforge.integrations import health, local_agents
from codeforge.llm import providers as llm_providers

AGENT_IDS = {"claude_code", "codex", "copilot"}


def _catalog(client) -> dict[str, dict]:
    return {c["id"]: c for c in client.get("/api/connectors").json()}


def _install(monkeypatch, claude: str | None = None, codex: str | None = None):
    """Pretend the given CLI binaries are (or are not) installed."""
    monkeypatch.setattr(local_agents, "find_claude_binary", lambda: claude)
    monkeypatch.setattr(local_agents, "find_codex_binary", lambda: codex)


def _fake_bridge(monkeypatch, payload: dict):
    def fake_get(url, headers=None, auth=None, timeout=None, follow_redirects=None):
        return httpx.Response(200, json=payload,
                              headers={"content-type": "application/json"},
                              request=httpx.Request("GET", url))
    monkeypatch.setattr(health.httpx, "get", fake_get)


def test_agent_clis_appear_in_catalog_as_agents_kind(client, monkeypatch):
    _install(monkeypatch, claude="/usr/local/bin/claude", codex=None)
    _fake_bridge(monkeypatch, {"copilot_available": False})
    cat = _catalog(client)
    assert AGENT_IDS <= set(cat)
    for cid in AGENT_IDS:
        assert cat[cid]["kind"] == "agents"
    # zero-config CLIs: "configured" now means "the binary is installed",
    # not "a Settings field is filled in" — there is nothing to configure
    assert cat["claude_code"]["configured"] is True
    assert cat["claude_code"]["config"] == []
    assert cat["codex"]["configured"] is False
    assert cat["codex"]["config"] == []
    # copilot still routes through the VS Code bridge; bridge_url is optional
    assert any(f["setting"] == "bridge_url" and not f["required"]
               for f in cat["copilot"]["config"])


def test_copilot_not_configured_by_default_despite_bridge_url_default(client, monkeypatch):
    """Regression: bridge_url defaults to http://localhost:3998 (never an
    empty string), and Copilot's only config field is `required=False` — the
    old field-based `all(f.set for f in required_fields)` is vacuously True
    over an empty required-fields list, so Copilot reported "configured"
    with nothing actually running at that URL. Copilot now uses a live
    detect() like Claude/Codex, so a bridge that doesn't report
    copilot_available (or isn't reachable at all) must NOT count."""
    _fake_bridge(monkeypatch, {"status": "claude-service running"})  # no copilot_available key
    cat = _catalog(client)
    assert cat["copilot"]["configured"] is False

    def unreachable(url, headers=None, auth=None, timeout=None, follow_redirects=None):
        raise httpx.ConnectError("connection refused", request=httpx.Request("GET", url))
    monkeypatch.setattr(health.httpx, "get", unreachable)
    assert _catalog(client)["copilot"]["configured"] is False

    _fake_bridge(monkeypatch, {"copilot_available": True})
    assert _catalog(client)["copilot"]["configured"] is True


def test_no_agent_cli_active_on_mock_platform(client, monkeypatch):
    _fake_bridge(monkeypatch, {"copilot_available": False})
    cat = _catalog(client)
    assert not any(cat[cid]["active"] for cid in AGENT_IDS)


def test_platform_provider_marks_claude_code_active(client, container, monkeypatch):
    _fake_bridge(monkeypatch, {"copilot_available": False})
    container.reconfigure_llm(llm_provider="claude_local")
    cat = _catalog(client)
    assert cat["claude_code"]["active"] is True
    assert cat["codex"]["active"] is False
    # the legacy bridge provider still counts as Claude Code
    container.reconfigure_llm(llm_provider="bridge")
    assert _catalog(client)["claude_code"]["active"] is True


def test_agent_profile_provider_marks_connector_active(client, container, monkeypatch):
    _fake_bridge(monkeypatch, {"copilot_available": False})
    container.agent_profiles.set("security", provider="codex_local")
    cat = _catalog(client)
    assert cat["codex"]["active"] is True
    # disabled profiles do not count
    container.agent_profiles.set("security", enabled=False)
    assert _catalog(client)["codex"]["active"] is False


def test_claude_code_probe_reports_account_login(client, monkeypatch):
    _install(monkeypatch, claude="/usr/local/bin/claude")
    monkeypatch.setattr(llm_providers.ClaudeLocalProvider, "probe",
                        lambda self: "ok")
    out = client.post("/api/connectors/claude_code/test").json()
    assert out["ok"] is True and "no API key" in out["detail"]
    assert "/usr/local/bin/claude" in out["detail"]


def test_codex_probe_fails_when_binary_missing(client, monkeypatch):
    _install(monkeypatch, codex=None)
    out = client.post("/api/connectors/codex/test").json()
    assert out["ok"] is False and "codex" in out["detail"]
    assert "login" in out["detail"]

    _install(monkeypatch, codex="/usr/local/bin/codex")
    monkeypatch.setattr(llm_providers.CodexLocalProvider, "probe",
                        lambda self: "ok")
    assert client.post("/api/connectors/codex/test").json()["ok"] is True


def test_cli_present_but_turn_failing_surfaces_as_failure(client, monkeypatch):
    _install(monkeypatch, claude="/usr/local/bin/claude")

    def boom(self):
        raise llm_providers.LLMError("login session expired")
    monkeypatch.setattr(llm_providers.ClaudeLocalProvider, "probe", boom)
    out = client.post("/api/connectors/claude_code/test").json()
    assert out["ok"] is False and "login session expired" in out["detail"]


def _fake_bridge(monkeypatch, payload: dict):
    def fake_get(url, headers=None, auth=None, timeout=None,
                 follow_redirects=None):
        return httpx.Response(200, json=payload,
                              headers={"content-type": "application/json"},
                              request=httpx.Request("GET", url))
    monkeypatch.setattr(health.httpx, "get", fake_get)


def test_copilot_probe_untestable_without_bridge_support(client, monkeypatch):
    _fake_bridge(monkeypatch, {"mode": "isolated one-shot"})
    out = client.post("/api/connectors/copilot/test").json()
    assert out["ok"] is None and "VS Code" in out["detail"]

    _fake_bridge(monkeypatch, {"copilot_available": True})
    assert client.post("/api/connectors/copilot/test").json()["ok"] is True


def test_bridge_url_editable_through_copilot_connector(client, container,
                                                       monkeypatch):
    _fake_bridge(monkeypatch, {"copilot_available": True})
    r = client.put("/api/connectors/copilot",
                   json={"bridge_url": "http://10.0.0.5:3998"})
    assert r.status_code == 200
    assert container.settings.bridge_url == "http://10.0.0.5:3998"
    assert client.post("/api/connectors/copilot/test").json()["ok"] is True

    # clearing the URL unconfigures the copilot probe (untestable, not broken)
    r = client.put("/api/connectors/copilot", json={"bridge_url": ""})
    assert r.status_code == 200
    out = client.post("/api/connectors/copilot/test").json()
    assert out["ok"] is None and "VS Code" in out["detail"]
