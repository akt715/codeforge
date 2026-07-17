"""In-product OAuth sign-in for the agent CLIs: the PTY session manager and
its REST surface, driven against scripted fake login CLIs. Fully offline —
no real vendor CLI or browser is involved."""

from __future__ import annotations

import os
import stat
import time

import pytest

from codeforge.integrations import cli_login
from codeforge.integrations.cli_login import CliLoginManager

pytestmark = pytest.mark.skipif(os.name != "posix",
                                reason="CLI sign-in needs a POSIX PTY")


def _script(tmp_path, name: str, body: str) -> str:
    path = tmp_path / name
    path.write_text("#!/usr/bin/env python3\nimport sys, time\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def _wait(cond, timeout=10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.05)
    return False


def _specs(monkeypatch, connector_id: str, *scripts: str):
    monkeypatch.setattr(cli_login, "LOGIN_SPECS",
                        {connector_id: tuple((s,) for s in scripts)})


def test_device_code_flow_surfaces_url_and_code(tmp_path, monkeypatch):
    fake = _script(tmp_path, "fake-gh", """
print("First copy your one-time code: ABCD-1234")
print("Open https://github.com/login/device in your browser")
time.sleep(0.3)
""")
    _specs(monkeypatch, "copilot", fake)
    mgr = CliLoginManager()
    snap = mgr.start("copilot")
    assert snap["status"] == "waiting"
    assert _wait(lambda: mgr.status("copilot")["status"] == "completed")
    done = mgr.status("copilot")
    assert done["auth_url"] == "https://github.com/login/device"
    assert done["user_code"] == "ABCD-1234"


def test_paste_back_flow_and_claude_token_capture(tmp_path, monkeypatch):
    fake = _script(tmp_path, "fake-claude", """
print("Open https://claude.ai/oauth/authorize?client=cli")
print("Paste code here if prompted:")
code = input()
print("token: sk-ant-oat01-FAKE123abc")
""")
    _specs(monkeypatch, "claude_code", fake)
    captured: list[str] = []
    mgr = CliLoginManager(on_claude_token=captured.append)
    mgr.start("claude_code")
    assert _wait(lambda: mgr.status("claude_code")["needs_code"])
    st = mgr.status("claude_code")
    assert st["auth_url"].startswith("https://claude.ai/oauth/authorize")
    mgr.submit_code("claude_code", "AC-4242")
    assert _wait(lambda: mgr.status("claude_code")["status"] == "completed")
    assert captured == ["sk-ant-oat01-FAKE123abc"]
    # the minted token never reaches the UI transcript
    transcript = mgr.status("claude_code")["transcript"]
    assert "sk-ant-oat01-FAKE123abc" not in transcript
    assert "[captured]" in transcript


def test_failed_login_reports_exit_code_and_transcript(tmp_path, monkeypatch):
    fake = _script(tmp_path, "fake-bad", """
print("could not reach auth.example.com")
sys.exit(2)
""")
    _specs(monkeypatch, "codex", fake)
    mgr = CliLoginManager()
    mgr.start("codex")
    assert _wait(lambda: mgr.status("codex")["status"] == "failed")
    st = mgr.status("codex")
    assert "code 2" in st["error"]
    assert "could not reach" in st["transcript"]


def test_fast_failure_falls_back_to_next_candidate(tmp_path, monkeypatch):
    broken = _script(tmp_path, "fake-copilot", """
print("unknown command: login")
sys.exit(1)
""")
    working = _script(tmp_path, "fake-gh2", """
print("Open https://github.com/login/device")
time.sleep(0.2)
""")
    _specs(monkeypatch, "copilot", broken, working)
    mgr = CliLoginManager()
    mgr.start("copilot")
    assert _wait(lambda: mgr.status("copilot")["status"] == "completed")
    assert mgr.status("copilot")["command"].endswith("fake-gh2")


def test_cancel_kills_the_flow(tmp_path, monkeypatch):
    fake = _script(tmp_path, "fake-slow", """
print("Open https://example.com/oauth")
time.sleep(60)
""")
    _specs(monkeypatch, "codex", fake)
    mgr = CliLoginManager()
    mgr.start("codex")
    snap = mgr.cancel("codex")
    assert snap["status"] == "cancelled"
    assert mgr.status("codex") == {"active": False, "connector": "codex"}


def test_unknown_connector_and_missing_binary(monkeypatch):
    mgr = CliLoginManager()
    with pytest.raises(KeyError):
        mgr.start("jira")
    monkeypatch.setattr(cli_login, "LOGIN_SPECS",
                        {"codex": (("definitely-not-a-real-cli-xyz",),)})
    with pytest.raises(RuntimeError, match="no login CLI found"):
        mgr.start("codex")


# --- REST surface + token persistence ---------------------------------------

def test_login_api_roundtrip_persists_claude_token(client, container,
                                                   tmp_path, monkeypatch):
    fake = _script(tmp_path, "fake-claude-api", """
print("Open https://claude.ai/oauth/authorize?client=cli")
print("token: sk-ant-oat01-API999xyz")
time.sleep(0.2)
""")
    _specs(monkeypatch, "claude_code", fake)
    snap = client.post("/api/connectors/claude_code/login").json()
    assert snap["status"] == "waiting" and snap["active"] is True
    assert _wait(lambda: client.get("/api/connectors/claude_code/login")
                 .json()["status"] == "completed")
    # the minted OAuth token was persisted and flows into claude_local turns
    assert container.settings.claude_oauth_token == "sk-ant-oat01-API999xyz"
    from codeforge.config import load_overrides
    assert load_overrides(container.settings.data_dir)[
        "claude_oauth_token"] == "sk-ant-oat01-API999xyz"
    # completing sign-in also switches the platform provider onto it, so
    # "Sign in" alone is enough — no separate trip to Settings required
    assert container.settings.llm_provider == "claude_local"
    client.delete("/api/connectors/claude_code/login")


def test_signing_in_to_a_second_cli_does_not_steal_the_platform_slot(
        client, container, tmp_path, monkeypatch):
    claude_ok = _script(tmp_path, "fake-claude-first", """
print("token: sk-ant-oat01-FIRST")
time.sleep(0.2)
""")
    codex_ok = _script(tmp_path, "fake-codex-second", """
print("Open https://auth.openai.com/oauth")
time.sleep(0.2)
""")
    monkeypatch.setattr(cli_login, "LOGIN_SPECS", {
        "claude_code": ((claude_ok,),), "codex": ((codex_ok,),)})

    client.post("/api/connectors/claude_code/login")
    assert _wait(lambda: client.get("/api/connectors/claude_code/login")
                 .json()["status"] == "completed")
    assert container.settings.llm_provider == "claude_local"

    client.post("/api/connectors/codex/login")
    assert _wait(lambda: client.get("/api/connectors/codex/login")
                 .json()["status"] == "completed")
    # claude signed in first and stays the platform provider; codex's session
    # is still saved (available to pick per-agent in Settings/Agents) — it
    # just didn't silently take over the platform default out from under you
    assert container.settings.llm_provider == "claude_local"

    client.delete("/api/connectors/claude_code/login")
    client.delete("/api/connectors/codex/login")


def test_sign_in_does_not_override_a_deliberate_api_key_provider(
        client, container, tmp_path, monkeypatch):
    container.reconfigure_llm(llm_provider="anthropic",
                              anthropic_api_key="sk-ant-real-key")
    fake = _script(tmp_path, "fake-claude-noop", """
print("token: sk-ant-oat01-IGNOREDPLATFORM")
time.sleep(0.2)
""")
    _specs(monkeypatch, "claude_code", fake)
    client.post("/api/connectors/claude_code/login")
    assert _wait(lambda: client.get("/api/connectors/claude_code/login")
                 .json()["status"] == "completed")
    # the token is still captured/persisted for later use...
    assert container.settings.claude_oauth_token == "sk-ant-oat01-IGNOREDPLATFORM"
    # ...but a deliberately chosen API-key provider is left alone
    assert container.settings.llm_provider == "anthropic"
    client.delete("/api/connectors/claude_code/login")


def test_login_api_unknown_connector_404(client):
    assert client.post("/api/connectors/github/login").status_code == 404
    # status polling for a connector with no session is a benign no-op
    assert client.get("/api/connectors/codex/login").json() == {
        "active": False, "connector": "codex"}
