"""Streaming & live-progress surfaces (offline, mock LLM).

Covers the incremental-delivery layer added on top of the agents:
- LLMProvider.stream default (single-chunk fallback for non-streaming providers)
- TrackedLLM.stream metering (billed once exhausted; errors recorded)
- POST /api/conversations/{id}/messages/stream NDJSON framing
- workflow.progress events published during a workflow run
"""

from __future__ import annotations

import json

import pytest

from codeforge.llm.base import LLMError, LLMProvider
from codeforge.usage import TrackedLLM, UsageTracker


class _FailingStream(LLMProvider):
    name = "boom"
    model = "boom-model"

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        return "unused"

    def stream(self, system, messages, max_tokens=4096, temperature=0.2,
              conversation_id: str = ""):
        yield "partial "
        raise LLMError("connection dropped")


def test_base_stream_defaults_to_single_chunk(container):
    provider = container.llm.inner            # unwrap TrackedLLM → mock
    msgs = [{"role": "user", "content": "What does add do?"}]
    chunks = list(provider.stream("You are a code assistant.", msgs))
    assert chunks == [provider.complete("You are a code assistant.", msgs)]


def test_tracked_stream_meters_once_exhausted(container):
    usage = UsageTracker()
    tracked = TrackedLLM(container.llm.inner, usage)
    msgs = [{"role": "user", "content": "hello"}]

    gen = tracked.stream("system", msgs)
    next(gen)                                  # partially consumed: not billed yet
    assert usage.totals["calls"] == 0
    list(gen)                                  # exhaust
    assert usage.totals["calls"] == 1
    assert usage.totals["errors"] == 0
    assert usage.totals["completion_tokens"] > 0


def test_tracked_stream_records_errors(container):
    usage = UsageTracker()
    tracked = TrackedLLM(_FailingStream(), usage)
    with pytest.raises(LLMError):
        list(tracked.stream("system", [{"role": "user", "content": "hi"}]))
    assert usage.totals["calls"] == 1
    assert usage.totals["errors"] == 1


def test_cli_provider_mixed_prose_and_tool_json_is_recovered_not_leaked(container):
    """Regression (observed live with claude_local/Opus during demo
    recording): a CLI-backed provider emitted prose AND the tool JSON in one
    turn — the first-char peek classified it as prose, streamed the raw
    protocol JSON into the chat, and never ran the tool. CLI-backed
    providers now buffer each turn so the embedded call is recovered."""
    chat = container.chat

    class MixedTurnProvider(LLMProvider):
        name = "claude_local"     # any CLI-backed name triggers buffering
        model = "claude-opus-4-8"

        def __init__(self):
            self.turn = 0

        def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                    conversation_id: str = ""):
            return "unused"

        def stream(self, system, messages, max_tokens=4096, temperature=0.2,
                  conversation_id: str = ""):
            self.turn += 1
            if self.turn == 1:    # prose + protocol JSON mixed in one turn
                yield "I'll pull up your boards first."
                yield '{"tool": "list_boards", "args": {}}'
            else:
                yield "You have one board: ABC."

    class FakeTracker:
        name = "jira"

        def list_boards(self):
            return [{"key": "ABC", "name": "Acme"}]

    chat.llm = MixedTurnProvider()
    chat.get_tracker = lambda: FakeTracker()
    cid = chat.create(None, "t")["id"]
    chunks = list(chat.send_stream(cid, "show my boards"))
    joined = "".join(chunks)
    assert '"tool"' not in joined          # protocol JSON never reaches the UI
    assert "one board: ABC" in joined      # and the tool actually ran


def test_chat_stream_endpoint_ndjson(client, indexed_repo):
    cid = client.post("/api/conversations",
                      json={"repo_id": indexed_repo, "title": "t"}).json()["id"]

    r = client.post(f"/api/conversations/{cid}/messages/stream",
                    json={"text": "What does add do?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/x-ndjson")

    events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    assert events[-1]["type"] == "done"
    reply = "".join(e["text"] for e in events if e["type"] == "delta")
    assert reply.strip()

    # the streamed turn is persisted like a normal one
    history = client.get(f"/api/conversations/{cid}/messages").json()
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[-1]["content"] == reply


def test_chat_stream_unknown_conversation_reports_error(client):
    r = client.post("/api/conversations/nope/messages/stream", json={"text": "hi"})
    events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    assert events[-1]["type"] == "error"
    assert "not found" in events[-1]["error"]


def test_workflow_publishes_progress_events(client, container, indexed_repo, wait_until):
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo,
                              "goal": "Add a subtract function to math_utils"}).json()["id"]
    wait_until(lambda: client.get(f"/api/workflows/{wf_id}").json()["state"]
               == "AWAITING_PLAN_APPROVAL", timeout=60)
    client.post(f"/api/workflows/{wf_id}/approve-plan")
    wait_until(lambda: client.get(f"/api/workflows/{wf_id}").json()["state"]
               == "AWAITING_DIFF_APPROVAL", timeout=60)

    mine = [e for e in container.bus.recent(topic_prefix="workflow.progress", limit=500)
            if e.get("workflow_id") == wf_id]
    details = [e["detail"] for e in mine]
    assert any("implementation plan" in d for d in details)       # planning
    assert any("generating" in d or "written" in d for d in details)  # per-file editing
    assert any("validation" in d for d in details)                # validating
    assert any("reviewing the diff" in d for d in details)        # review

    # the feed is also what the UI polls via the REST surface
    api_events = client.get("/api/events",
                            params={"topic": "workflow.progress"}).json()
    assert any(e.get("workflow_id") == wf_id for e in api_events)
