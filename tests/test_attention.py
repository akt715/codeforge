"""GET /api/attention — the single call behind the Inbox page and its
sidebar badge: open approval gates (flow runs + coding workflows), recent
failures, and whatever is running right now."""

from __future__ import annotations


def _n(nid, ntype, **config):
    return {"id": nid, "type": ntype, "label": nid, "x": 0, "y": 0, "config": config}


def _e(source, target, when=""):
    return {"source": source, "target": target, "when": when}


def _wait_run(client, wait_until, run_id, statuses=("completed",)):
    return wait_until(
        lambda: (r := client.get(f"/api/flow-runs/{run_id}").json())["status"]
        in statuses and r)


def test_attention_surfaces_flow_gates_failures_and_workflow_gates(
        client, indexed_repo, wait_until):
    # a flow run parked on an approval node → a gate
    flow = client.post("/api/flows", json={"name": "gated release", "nodes": [
        _n("start", "start"),
        _n("gate", "approval", message="Ship {{start.what}}?"),
        _n("end", "end"),
    ], "edges": [_e("start", "gate"), _e("gate", "end")]}).json()
    gated = client.post(f"/api/flows/{flow['id']}/run",
                        json={"inputs": {"what": "v2"}}).json()
    _wait_run(client, wait_until, gated["id"], statuses=("waiting_approval",))

    # a flow run that dies mid-node → a failure
    bad = client.post("/api/flows", json={"name": "boom", "nodes": [
        _n("start", "start"),
        _n("bad", "condition", left="x", op="gte", right="not-a-number"),
        _n("end", "end"),
    ], "edges": [_e("start", "bad"), _e("bad", "end", when="true")]}).json()
    failed = client.post(f"/api/flows/{bad['id']}/run", json={}).json()
    _wait_run(client, wait_until, failed["id"], statuses=("failed",))

    # a coding workflow parked at plan approval → a workflow gate
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo,
                              "goal": "add a subtract function"}).json()["id"]
    wait_until(lambda: client.get(f"/api/workflows/{wf_id}").json()["state"]
               == "AWAITING_PLAN_APPROVAL")

    a = client.get("/api/attention").json()
    gates = {(i["kind"], i["id"]): i for i in a["gates"]}
    assert gates[("flow_gate", gated["id"])]["title"] == "gated release"
    assert gates[("flow_gate", gated["id"])]["detail"] == "Ship v2?"
    assert gates[("workflow_gate", wf_id)]["gate"] == "plan"
    fails = {i["id"]: i for i in a["failures"]}
    assert fails[failed["id"]]["kind"] == "flow_failed" and fails[failed["id"]]["detail"]
    assert a["counts"]["needs_review"] == len(a["gates"]) >= 2
    assert a["counts"]["failed"] >= 1

    # clearing the gate drops it from the inbox
    client.post(f"/api/flow-runs/{gated['id']}/approve")
    _wait_run(client, wait_until, gated["id"])
    a = client.get("/api/attention").json()
    assert ("flow_gate", gated["id"]) not in {(i["kind"], i["id"]) for i in a["gates"]}
