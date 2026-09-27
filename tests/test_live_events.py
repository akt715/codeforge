"""The push event stream (`GET /api/events/stream`) and the list/attention
query paths it replaced polling on."""

from __future__ import annotations

import json
import threading
import time

from codeforge.orchestrator.workflow import WF


def _lines(response, until: int, timeout: float = 5.0) -> list[dict]:
    out: list[dict] = []
    started = time.time()
    for line in response.iter_lines():
        if line:
            out.append(json.loads(line))
        if len(out) >= until or time.time() - started > timeout:
            break
    return out


def _publish_later(container, *events, delay: float = 0.15) -> threading.Thread:
    def run():
        time.sleep(delay)
        for topic, data in events:
            container.bus.publish(topic, **data)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_stream_opens_with_hello_then_pushes_bus_events(client, container):
    publisher = _publish_later(container, ("workflow.transition", {"workflow_id": "w1"}),
                               ("flow.finished", {"run_id": "r1"}))
    with client.stream("GET", "/api/events/stream?limit=2&heartbeat=0.05") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/x-ndjson")
        frames = [f for f in _lines(resp, until=12) if f.get("type") != "ping"]
    publisher.join()
    assert frames[0]["type"] == "hello"
    topics = [f["topic"] for f in frames[1:]]
    assert topics == ["workflow.transition", "flow.finished"]
    assert frames[1]["workflow_id"] == "w1"


def test_stream_filters_by_topic_prefix(client, container):
    publisher = _publish_later(container, ("chat.progress", {"x": 1}),
                               ("workflow.progress", {"workflow_id": "w2"}))
    with client.stream("GET", "/api/events/stream?topics=workflow.&limit=1"
                              "&heartbeat=0.05") as resp:
        frames = [f for f in _lines(resp, until=12) if f.get("type") not in ("ping",)]
    publisher.join()
    assert [f.get("topic") for f in frames[1:]] == ["workflow.progress"]


def test_stream_replays_backlog_since_a_timestamp(client, container):
    before = time.time() - 1
    container.bus.publish("workflow.awaiting_approval", workflow_id="w3", gate="plan")
    with client.stream("GET", f"/api/events/stream?since={before}&limit=1") as resp:
        frames = _lines(resp, until=2)
    assert frames[0]["type"] == "hello"
    assert frames[1]["topic"] == "workflow.awaiting_approval"
    assert frames[1]["gate"] == "plan"


def test_stream_heartbeats_and_ends_with_bye(client):
    with client.stream("GET", "/api/events/stream?heartbeat=0.05&max_seconds=1") as resp:
        frames = _lines(resp, until=200, timeout=4)
    kinds = [f.get("type") for f in frames]
    assert kinds[0] == "hello"
    assert "ping" in kinds
    assert kinds[-1] == "bye"


def test_stream_releases_its_subscription(client, container):
    def subscribers() -> int:
        return len(container.bus._subs.get("*", []))
    base = subscribers()
    with client.stream("GET", "/api/events/stream?max_seconds=1&heartbeat=0.05") as resp:
        _lines(resp, until=200, timeout=3)
    deadline = time.time() + 2
    while subscribers() != base and time.time() < deadline:
        time.sleep(0.05)
    assert subscribers() == base


def _seed_workflow(container, wid: str, state: str, created: float) -> None:
    container.db.execute(
        "INSERT OR IGNORE INTO repos (id, name, url, local_path, created_at, updated_at) "
        "VALUES ('repo', 'repo', '', '/tmp', 0, 0)")
    container.db.execute(
        "INSERT INTO workflows (id, repo_id, goal, state, branch, diff_text, "
        "context_sources_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (wid, "repo", f"goal {wid}", state, f"codeforge/{wid}", "+x\n" * 5000, "[]",
         created, created))


def test_workflow_summaries_are_slim_and_ordered(client, container):
    _seed_workflow(container, "old", WF.COMPLETED, 100.0)
    _seed_workflow(container, "new", WF.AWAITING_PLAN_APPROVAL, 200.0)
    rows = client.get("/api/workflows?view=summary").json()
    assert [r["id"] for r in rows] == ["new", "old"]
    assert "diff_text" not in rows[0] and "timeline" not in rows[0]
    assert rows[0]["state"] == WF.AWAITING_PLAN_APPROVAL
    # the full view keeps its old shape for SDK callers
    full = client.get("/api/workflows").json()
    assert "timeline" in full[0] and "plan" in full[0]


def test_attention_reads_gates_from_summaries(client, container):
    _seed_workflow(container, "gate", WF.AWAITING_DIFF_APPROVAL, 300.0)
    _seed_workflow(container, "boom", WF.FAILED, 250.0)
    data = client.get("/api/attention").json()
    assert data["counts"]["needs_review"] == 1
    assert data["gates"][0]["id"] == "gate" and data["gates"][0]["gate"] == "diff"
    assert data["failures"][0]["id"] == "boom"


def test_hot_path_indexes_exist(container):
    names = {r["name"] for r in container.db.query(
        "SELECT name FROM sqlite_master WHERE type='index'")}
    for index in ("idx_wf_events_wf", "idx_agent_memory_kind", "idx_messages_conv",
                  "idx_workflows_state"):
        assert index in names
