"""Direct local CLI agents: binary discovery (PATH, then the VS Code
extension's bundled binary) and the claude_local / codex_local providers,
exercised end-to-end against a scripted fake CLI. Fully offline — no real
claude/codex binary is ever spawned."""

from __future__ import annotations

import json
import os
import stat
from types import SimpleNamespace

import pytest

from codeforge.integrations import local_agents
from codeforge.llm import providers as llm_providers
from codeforge.llm.base import LLMError


# --- binary discovery -------------------------------------------------------

def _no_binaries(monkeypatch, tmp_path):
    """Empty machine: nothing on PATH, no extra dirs, a bare home dir."""
    monkeypatch.setattr(local_agents.shutil, "which", lambda name: None)
    monkeypatch.setattr(local_agents, "_EXTRA_DIRS", ())
    monkeypatch.setenv("HOME", str(tmp_path))


def test_find_claude_binary_prefers_path(monkeypatch):
    monkeypatch.setattr(local_agents.shutil, "which",
                        lambda name: f"/usr/local/bin/{name}")
    assert local_agents.find_claude_binary() == "/usr/local/bin/claude"
    assert local_agents.find_codex_binary() == "/usr/local/bin/codex"


def test_find_binaries_missing_returns_none(monkeypatch, tmp_path):
    _no_binaries(monkeypatch, tmp_path)
    assert local_agents.find_claude_binary() is None
    assert local_agents.find_codex_binary() is None


def test_find_claude_binary_falls_back_to_vscode_extension(monkeypatch, tmp_path):
    _no_binaries(monkeypatch, tmp_path)
    for version in ("2.0.9", "2.1.0"):
        bin_dir = (tmp_path / ".vscode" / "extensions"
                   / f"anthropic.claude-code-{version}"
                   / "resources" / "native-binary")
        bin_dir.mkdir(parents=True)
        (bin_dir / "claude").write_text("#!/bin/sh\n")
    found = local_agents.find_claude_binary()
    assert found and "claude-code-2.1.0" in found  # newest extension wins


def test_find_codex_binary_falls_back_to_vscode_extension(monkeypatch, tmp_path):
    _no_binaries(monkeypatch, tmp_path)
    bin_dir = (tmp_path / ".vscode" / "extensions" / "openai.chatgpt-1.2.3"
               / "bin" / "darwin-arm64")
    bin_dir.mkdir(parents=True)
    (bin_dir / "codex").write_text("#!/bin/sh\n")
    found = local_agents.find_codex_binary()
    assert found and found.endswith("codex")


def test_describe_local_agents_snapshot(monkeypatch):
    monkeypatch.setattr(local_agents, "find_claude_binary",
                        lambda: "/usr/local/bin/claude")
    monkeypatch.setattr(local_agents, "find_codex_binary", lambda: None)
    snap = local_agents.describe_local_agents()
    assert snap["claude"] == {"installed": True, "path": "/usr/local/bin/claude"}
    assert snap["codex"] == {"installed": False, "path": None}


# --- claude_local provider vs a scripted fake CLI ---------------------------

def _fake_cli(tmp_path, monkeypatch, events: list[dict]) -> str:
    """Write an executable script that records its invocation and emits the
    given stream-json events, then point the provider at it."""
    record = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_CLI_RECORD", str(record))
    lines = "\n".join(
        f"print({json.dumps(json.dumps(e))})" for e in events)
    script = tmp_path / "fake-claude"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "prompt = sys.stdin.read()\n"
        "with open(os.environ['FAKE_CLI_RECORD'], 'w') as f:\n"
        "    json.dump({'argv': sys.argv[1:], 'cwd': os.getcwd(),"
        " 'prompt': prompt,"
        " 'oauth_token': os.environ.get('CLAUDE_CODE_OAUTH_TOKEN')}, f)\n"
        f"{lines}\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(llm_providers.ClaudeLocalProvider, "_find_binary",
                        lambda self: str(script))
    return str(record)


def _delta(text: str) -> dict:
    return {"type": "stream_event",
            "event": {"delta": {"type": "text_delta", "text": text}}}


def test_claude_local_streams_a_cli_turn(tmp_path, monkeypatch):
    record_path = _fake_cli(tmp_path, monkeypatch, [
        _delta("Hello"), _delta(" world"),
        {"type": "result", "is_error": False, "result": "Hello world"},
    ])
    provider = llm_providers.ClaudeLocalProvider(settings=None)
    out = provider.complete("You are terse.", [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "say hello"},
    ])
    assert out == "Hello world"

    rec = json.loads(open(record_path).read())
    argv = rec["argv"]
    assert "--model" in argv and argv[argv.index("--model") + 1] == "claude-opus-4-8"
    assert "--system-prompt" in argv
    assert argv[argv.index("--system-prompt") + 1] == "You are terse."
    # every builtin tool disabled: pure completion engine, never a free agent
    assert "--disallowed-tools" in argv
    assert "Bash" in argv[argv.index("--disallowed-tools") + 1]
    # the conversation is flattened onto stdin, not argv
    assert "say hello" in rec["prompt"] and "[ASSISTANT]" in rec["prompt"]
    # and the CLI ran in an empty sandbox dir, not the server's cwd
    assert "codeforge-claude-sandbox-" in rec["cwd"]
    assert rec["cwd"] != os.getcwd()


def test_claude_local_cli_error_raises(tmp_path, monkeypatch):
    _fake_cli(tmp_path, monkeypatch, [
        {"type": "result", "is_error": True, "result": "invalid api key"},
    ])
    provider = llm_providers.ClaudeLocalProvider(settings=None)
    with pytest.raises(LLMError, match="invalid api key"):
        provider.complete("", [{"role": "user", "content": "hi"}])


def test_claude_local_respects_configured_model(tmp_path, monkeypatch):
    record_path = _fake_cli(tmp_path, monkeypatch, [
        _delta("ok"), {"type": "result", "is_error": False, "result": "ok"},
    ])
    provider = llm_providers.ClaudeLocalProvider(
        settings=SimpleNamespace(llm_model="claude-sonnet-5"))
    provider.complete("", [{"role": "user", "content": "hi"}])
    argv = json.loads(open(record_path).read())["argv"]
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5"


def test_claude_local_injects_oauth_token_from_settings(tmp_path, monkeypatch):
    record_path = _fake_cli(tmp_path, monkeypatch, [
        _delta("ok"), {"type": "result", "is_error": False, "result": "ok"},
    ])
    provider = llm_providers.ClaudeLocalProvider(settings=SimpleNamespace(
        llm_model="", claude_oauth_token="sk-ant-oat01-SETTINGS"))
    provider.complete("", [{"role": "user", "content": "hi"}])
    rec = json.loads(open(record_path).read())
    assert rec["oauth_token"] == "sk-ant-oat01-SETTINGS"

    # and without a token, the variable is simply not set by us
    provider = llm_providers.ClaudeLocalProvider(settings=None)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    provider.complete("", [{"role": "user", "content": "hi"}])
    assert json.loads(open(record_path).read())["oauth_token"] is None


def test_claude_local_missing_binary_raises_with_login_hint(monkeypatch):
    monkeypatch.setattr(llm_providers.ClaudeLocalProvider, "_find_binary",
                        lambda self: None)
    provider = llm_providers.ClaudeLocalProvider(settings=None)
    with pytest.raises(LLMError, match="claude login"):
        provider.complete("", [{"role": "user", "content": "hi"}])


# --- codex_local model normalization ----------------------------------------

@pytest.mark.parametrize("configured, expected", [
    ("claude-opus-4-8", ""),   # stale id from another provider → CLI default
    ("codex", ""),             # bare alias → CLI default
    ("", ""),
    ("gpt-5.3-codex", "gpt-5.3-codex"),
])
def test_codex_local_model_normalization(configured, expected):
    provider = llm_providers.CodexLocalProvider(
        settings=SimpleNamespace(llm_model=configured))
    assert provider.model == expected


def test_codex_local_missing_binary_raises_with_login_hint(monkeypatch):
    monkeypatch.setattr(llm_providers.CodexLocalProvider, "_find_binary",
                        lambda self: None)
    provider = llm_providers.CodexLocalProvider(settings=None)
    with pytest.raises(LLMError, match="codex login"):
        provider.complete("", [{"role": "user", "content": "hi"}])
