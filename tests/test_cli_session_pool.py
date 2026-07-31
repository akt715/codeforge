"""Persistent CLI sessions for claude_local (`_CliSession` / `_CliSessionPool`
in codeforge/llm/providers.py).

Every plain "hi" used to pay the full CLI cold-start (tool discovery, MCP
handshake, auth check) on top of the model call itself, because
`ClaudeLocalProvider.stream()` spawned and tore down one process per turn.
These tests exercise the replacement: turn 2+ of a conversation reuses a live
process instead, sending only the newest message rather than a full
transcript replay, verified against a scripted fake CLI that speaks the real
`--input-format stream-json` multi-turn protocol (confirmed against the real
binary during development — see the module docstring on `_CliSession`).
Fully offline; no real claude binary is ever spawned.
"""

from __future__ import annotations

import json
import stat
import time

import pytest

from codeforge.llm import providers as llm_providers
from codeforge.llm.base import LLMError


def _delta(text: str) -> dict:
    return {"type": "stream_event",
            "event": {"delta": {"type": "text_delta", "text": text}}}


def _result(is_error: bool = False, text: str = "") -> dict:
    return {"type": "result", "is_error": is_error, "result": text}


def _fake_multiturn_cli(tmp_path, monkeypatch, turns: list[list[dict]]):
    """A CLI stand-in that speaks the persistent stream-json protocol: it
    reads ONE JSON line per turn from stdin and, for each, writes back the
    scripted events for that turn — without exiting, exactly like a real
    `claude -p --input-format stream-json --output-format stream-json`
    process kept open across a conversation. Exits only when stdin closes.

    `turns` supplies the canned output for turn 1, 2, 3, ...; a turn past the
    end of the list repeats the last entry, so a test can assert "and it
    keeps working" without scripting every turn explicitly.
    """
    record = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_CLI_RECORD", str(record))
    monkeypatch.setenv("FAKE_CLI_TURNS", json.dumps(turns))
    script = tmp_path / "fake-claude-session"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "argv = sys.argv[1:]\n"
        "turn_scripts = json.loads(os.environ['FAKE_CLI_TURNS'])\n"
        "received = []\n"
        "idx = 0\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if not line:\n"
        "        continue\n"
        "    received.append(json.loads(line))\n"
        # Written BEFORE the response is sent, not after: the parent only
        # ever waits for the "result" line on the pipe, never for this
        # process to do anything further, so a record written afterwards
        # races the parent reading it — the parent can win that race.
        "    with open(os.environ['FAKE_CLI_RECORD'], 'w') as f:\n"
        "        json.dump({'argv': argv, 'received': received, 'pid': os.getpid()}, f)\n"
        "    events = turn_scripts[idx] if idx < len(turn_scripts) else turn_scripts[-1]\n"
        "    for e in events:\n"
        "        print(json.dumps(e), flush=True)\n"
        "    idx += 1\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(llm_providers.ClaudeLocalProvider, "_find_binary",
                        lambda self: str(script))
    return record


def _record(record_path):
    return json.loads(record_path.read_text())


@pytest.fixture(autouse=True)
def _empty_pool():
    """Every test gets its own clean pool state and leaves none behind —
    a leaked live fake-CLI process from one test must never bleed into the
    next test's assertions about how many sessions exist."""
    llm_providers._cli_session_pool.close_all()
    yield
    llm_providers._cli_session_pool.close_all()


def test_no_conversation_id_uses_the_original_one_shot_path(tmp_path, monkeypatch):
    """The safe default: a caller with no real conversation (probe(), or any
    one-off helper call) must be unaffected by any of this — same one-shot
    process, same argv, same behavior as before persistent sessions existed."""
    record = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_CLI_RECORD", str(record))
    script = tmp_path / "fake-claude-oneshot"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "prompt = sys.stdin.read()\n"
        "with open(os.environ['FAKE_CLI_RECORD'], 'w') as f:\n"
        "    json.dump({'argv': sys.argv[1:], 'prompt': prompt}, f)\n"
        f"print({json.dumps(json.dumps(_delta('ok')))})\n"
        f"print({json.dumps(json.dumps(_result(text='ok')))})\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(llm_providers.ClaudeLocalProvider, "_find_binary",
                        lambda self: str(script))

    provider = llm_providers.ClaudeLocalProvider(settings=None)
    out = provider.complete("sys", [{"role": "user", "content": "hi"}])
    assert out == "ok"

    rec = json.loads(record.read_text())
    assert "--input-format" not in rec["argv"]     # one-shot argv, unchanged
    assert len(llm_providers._cli_session_pool._sessions) == 0


def test_second_turn_reuses_the_same_process_and_sends_only_the_delta(tmp_path, monkeypatch):
    record = _fake_multiturn_cli(tmp_path, monkeypatch, [
        [_delta("Hello"), _result(text="Hello")],
        [_delta("Still here"), _result(text="Still here")],
    ])
    provider = llm_providers.ClaudeLocalProvider(settings=None)

    out1 = provider.complete("sys prompt", [{"role": "user", "content": "hi"}],
                             conversation_id="c1")
    assert out1 == "Hello"
    pid_after_turn1 = _record(record)["pid"]

    out2 = provider.complete("sys prompt", [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "still there?"},
    ], conversation_id="c1")
    assert out2 == "Still here"

    rec = _record(record)
    assert rec["pid"] == pid_after_turn1           # same live process, not respawned
    # turn 2 sent ONLY the new message — not "hi", not the assistant's own
    # prior reply — because the live CLI session already remembers both.
    assert rec["received"][1]["message"]["content"] == "still there?"
    assert len(llm_providers._cli_session_pool._sessions) == 1


def test_first_turn_of_a_new_conversation_still_replays_full_history(tmp_path, monkeypatch):
    """A cold session (first turn, or one that was dropped/evicted) has no
    memory of its own — it must get the full flattened transcript once, the
    same context a one-shot call would have had, not just the latest line."""
    record = _fake_multiturn_cli(tmp_path, monkeypatch, [[_result(text="ok")]])
    provider = llm_providers.ClaudeLocalProvider(settings=None)

    provider.complete("sys", [
        {"role": "user", "content": "turn one"},
        {"role": "assistant", "content": "reply one"},
        {"role": "user", "content": "turn two"},
    ], conversation_id="fresh")

    sent = _record(record)["received"][0]["message"]["content"]
    assert "turn one" in sent and "reply one" in sent and "turn two" in sent


def test_different_conversations_get_independent_sessions(tmp_path, monkeypatch):
    _fake_multiturn_cli(tmp_path, monkeypatch, [[_result(text="ok")]])
    provider = llm_providers.ClaudeLocalProvider(settings=None)

    provider.complete("sys", [{"role": "user", "content": "a"}], conversation_id="conv-a")
    provider.complete("sys", [{"role": "user", "content": "b"}], conversation_id="conv-b")

    assert set(llm_providers._cli_session_pool._sessions) == {
        "claude_local:conv-a", "claude_local:conv-b"}


def test_a_changed_system_prompt_drops_the_stale_session(tmp_path, monkeypatch):
    """--system-prompt is fixed at spawn time; a live session built for the
    old prompt must never be reused once the caller's prompt changes (this
    codebase rebuilds the chat system prompt every turn from live connector
    config, so this is a real, not hypothetical, path)."""
    record = _fake_multiturn_cli(tmp_path, monkeypatch, [
        [_result(text="one")], [_result(text="two")],
    ])
    provider = llm_providers.ClaudeLocalProvider(settings=None)

    provider.complete("prompt A", [{"role": "user", "content": "hi"}], conversation_id="c1")
    pid1 = _record(record)["pid"]
    provider.complete("prompt B", [{"role": "user", "content": "hi"}], conversation_id="c1")
    pid2 = _record(record)["pid"]

    assert pid1 != pid2   # old process closed, a fresh one spawned for the new prompt


def test_a_failed_turn_is_never_reused(tmp_path, monkeypatch):
    """Retrying after a failure spawns a genuinely fresh process — so the
    fake CLI here keys its canned response on *which process this is*
    (a spawn counter), not on turn-within-a-process like the other fixtures:
    a retry is a new process, not a second turn on the dying one."""
    counter = tmp_path / "spawn_count"
    monkeypatch.setenv("FAKE_CLI_SPAWN_COUNTER", str(counter))
    monkeypatch.setenv("FAKE_CLI_PER_SPAWN", json.dumps([
        [_result(is_error=True, text="boom")],
        [_delta("recovered"), _result(text="recovered")],
    ]))
    script = tmp_path / "fake-claude-failthenrecover"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "counter_path = os.environ['FAKE_CLI_SPAWN_COUNTER']\n"
        "spawn_idx = 0\n"
        "if os.path.exists(counter_path):\n"
        "    spawn_idx = int(open(counter_path).read())\n"
        "open(counter_path, 'w').write(str(spawn_idx + 1))\n"
        "per_spawn = json.loads(os.environ['FAKE_CLI_PER_SPAWN'])\n"
        "events = per_spawn[spawn_idx] if spawn_idx < len(per_spawn) else per_spawn[-1]\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    for e in events:\n"
        "        print(json.dumps(e), flush=True)\n"
        "    break\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(llm_providers.ClaudeLocalProvider, "_find_binary",
                        lambda self: str(script))
    provider = llm_providers.ClaudeLocalProvider(settings=None)

    with pytest.raises(LLMError, match="boom"):
        provider.complete("sys", [{"role": "user", "content": "hi"}], conversation_id="c1")
    assert len(llm_providers._cli_session_pool._sessions) == 0

    # the next turn on the same conversation must spawn clean, not touch the
    # dead process's broken pipe
    out = provider.complete("sys", [{"role": "user", "content": "hi"}], conversation_id="c1")
    assert out == "recovered"


def test_pool_evicts_the_least_recently_used_session_over_the_cap(tmp_path, monkeypatch):
    _fake_multiturn_cli(tmp_path, monkeypatch, [[_result(text="ok")]])
    provider = llm_providers.ClaudeLocalProvider(settings=None)
    pool = llm_providers._cli_session_pool
    pool.max_sessions = 2

    for cid in ("c1", "c2", "c3"):
        provider.complete("sys", [{"role": "user", "content": "hi"}], conversation_id=cid)

    assert set(pool._sessions) == {"claude_local:c2", "claude_local:c3"}


def test_reap_idle_closes_stale_sessions(tmp_path, monkeypatch):
    _fake_multiturn_cli(tmp_path, monkeypatch, [[_result(text="ok")]])
    provider = llm_providers.ClaudeLocalProvider(settings=None)
    pool = llm_providers._cli_session_pool
    pool.idle_ttl = 0.01

    provider.complete("sys", [{"role": "user", "content": "hi"}], conversation_id="c1")
    session = pool._sessions["claude_local:c1"]
    time.sleep(0.05)
    pool.reap_idle()

    assert "claude_local:c1" not in pool._sessions
    assert not session.alive()


def test_close_all_kills_every_live_process(tmp_path, monkeypatch):
    _fake_multiturn_cli(tmp_path, monkeypatch, [[_result(text="ok")]])
    provider = llm_providers.ClaudeLocalProvider(settings=None)
    pool = llm_providers._cli_session_pool

    provider.complete("sys", [{"role": "user", "content": "hi"}], conversation_id="c1")
    session = pool._sessions["claude_local:c1"]
    assert session.alive()

    pool.close_all()
    assert not session.alive()
    assert len(pool._sessions) == 0
