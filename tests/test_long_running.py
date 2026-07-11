"""Long-running workflow support: per-node retries with backoff, and
user-initiated pause/resume at node boundaries (Phase 6 item 9). The
crash-resume and failed-resume paths are covered in test_flows.py."""

from __future__ import annotations

import threading

from codeforge.flows import engine as engine_mod
from codeforge.flows.nodes import EXECUTORS, describe_node_types


def _n(nid, ntype, **config):
    return {"id": nid, "type": ntype, "label": nid, "x": 0, "y": 0, "config": config}


def _e(source, target, when=""):
    return {"source": source, "target": target, "when": when}


def _wait_run(client, wait_until, run_id, statuses=("completed",), timeout=60):
    return wait_until(
        lambda: (r := client.get(f"/api/flow-runs/{run_id}").json())["status"]
        in statuses and r, timeout=timeout)


def _flaky_webhook(monkeypatch, fail_times: int):
    """Replace the webhook executor with one that fails N times, then works."""
    calls = {"n": 0}

    def executor(config, ctx, svc, node_def):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise RuntimeError(f"transient failure #{calls['n']}")
        return {"result": "success", "calls": calls["n"]}

    monkeypatch.setitem(EXECUTORS, "webhook", executor)
    return calls


def test_node_retries_recover_from_transient_failures(client, monkeypatch, wait_until):
    calls = _flaky_webhook(monkeypatch, fail_times=2)
    flow = client.post("/api/flows", json={
        "name": "retry-recovers", "nodes": [
            _n("s", "start"),
            _n("hook", "webhook", url="http://x", retries=2, retry_delay_s=0.01),
            _n("e", "end", output="{{hook.result}}")],
        "edges": [_e("s", "hook"), _e("hook", "e")]}).json()

    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    done = _wait_run(client, wait_until, run["id"])
    assert done["status"] == "completed", done.get("error")
    assert calls["n"] == 3
    state = done["node_states"]["hook"]
    assert state["status"] == "done" and state["attempts"] == 3


def test_node_fails_run_after_retries_exhausted(client, monkeypatch, wait_until):
    calls = _flaky_webhook(monkeypatch, fail_times=99)
    flow = client.post("/api/flows", json={
        "name": "retry-exhausted", "nodes": [
            _n("s", "start"),
            _n("hook", "webhook", url="http://x", retries=1, retry_delay_s=0.01),
            _n("e", "end", output="x")],
        "edges": [_e("s", "hook"), _e("hook", "e")]}).json()

    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    done = _wait_run(client, wait_until, run["id"], statuses=("failed",))
    assert calls["n"] == 2                      # 1 initial + 1 retry
    assert done["node_states"]["hook"]["attempts"] == 2
    assert "transient failure" in done["error"]


def test_no_retries_by_default(client, monkeypatch, wait_until):
    calls = _flaky_webhook(monkeypatch, fail_times=99)
    flow = client.post("/api/flows", json={
        "name": "no-retry-default", "nodes": [
            _n("s", "start"), _n("hook", "webhook", url="http://x"),
            _n("e", "end", output="x")],
        "edges": [_e("s", "hook"), _e("hook", "e")]}).json()

    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    _wait_run(client, wait_until, run["id"], statuses=("failed",))
    assert calls["n"] == 1


def test_pause_waits_for_inflight_node_then_resume_continues(client, monkeypatch,
                                                             wait_until):
    """Pause lands while a node is executing: the node finishes and
    checkpoints, the run stops BEFORE the next node, and resume continues
    after the completed node without re-executing it."""
    release = threading.Event()
    started = threading.Event()
    calls = {"n": 0}

    def slow_webhook(config, ctx, svc, node_def):
        calls["n"] += 1
        started.set()
        assert release.wait(timeout=30)
        return {"result": "success"}

    monkeypatch.setitem(EXECUTORS, "webhook", slow_webhook)

    flow = client.post("/api/flows", json={
        "name": "pause-resume", "nodes": [
            _n("s", "start"), _n("hook", "webhook", url="http://x"),
            _n("e", "end", output="{{hook.result}}")],
        "edges": [_e("s", "hook"), _e("hook", "e")]}).json()

    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    assert started.wait(timeout=30)

    # pause while the webhook node is mid-flight
    paused = client.post(f"/api/flow-runs/{run['id']}/pause").json()
    assert paused["status"] == "paused"
    release.set()

    # the in-flight node completes + checkpoints; the run stays paused
    settled = wait_until(
        lambda: (r := client.get(f"/api/flow-runs/{run['id']}").json())
        ["node_states"]["hook"]["status"] == "done" and r)
    assert settled["status"] == "paused"
    assert settled["node_states"]["e"]["status"] == "pending"   # did not advance

    resumed = client.post(f"/api/flow-runs/{run['id']}/resume").json()
    assert resumed["status"] in ("running", "completed")
    done = _wait_run(client, wait_until, run["id"])
    assert done["status"] == "completed"
    assert calls["n"] == 1                       # hook was NOT re-executed


def test_pause_only_running_and_resume_only_paused_or_failed(client, wait_until):
    flow = client.post("/api/flows", json={
        "name": "pause-guards", "nodes": [
            _n("s", "start"), _n("e", "end", output="done")],
        "edges": [_e("s", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    done = _wait_run(client, wait_until, run["id"])

    assert client.post(f"/api/flow-runs/{run['id']}/pause").status_code == 409
    assert client.post(f"/api/flow-runs/{run['id']}/resume").status_code == 409


def test_paused_runs_stay_paused_across_restart(container, client, wait_until,
                                                monkeypatch):
    """resume_after_restart re-spawns 'running' runs only — a run the user
    paused must not silently start working again after a server restart."""
    spawned = []
    monkeypatch.setattr(engine_mod.FlowRunner, "_spawn",
                        lambda self, run_id: spawned.append(run_id))
    flow = client.post("/api/flows", json={
        "name": "paused-restart", "nodes": [
            _n("s", "start"), _n("e", "end", output="done")],
        "edges": [_e("s", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    container.flow_runs.pause(run["id"])

    spawned.clear()
    container.flow_runs.resume_after_restart()
    assert run["id"] not in spawned


def test_reliability_fields_advertised_for_retryable_categories():
    types = {t["type"]: t for t in describe_node_types()}
    hook_fields = {f["name"] for f in types["webhook"]["fields"]}
    assert {"retries", "retry_delay_s"} <= hook_fields
    agent_fields = {f["name"] for f in types["agent.architect"]["fields"]}
    assert {"retries", "retry_delay_s"} <= agent_fields
    # pure flow control has nothing worth retrying
    for t in ("condition", "transform", "delay", "approval", "start", "end"):
        assert not {"retries", "retry_delay_s"} & {f["name"] for f in
                                                   types[t]["fields"]}, t
