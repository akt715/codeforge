"""Phase-6 observability: LLM token/cost metering, per-context attribution,
flow-run traces with per-node usage, and node execution metrics."""

from __future__ import annotations

from codeforge.observability import METRICS
from codeforge.usage import COST_PER_MTOK, TrackedLLM, UsageTracker, _cost


def _n(nid, ntype, **config):
    return {"id": nid, "type": ntype, "label": nid, "x": 0, "y": 0, "config": config}


def _e(source, target, when=""):
    return {"source": source, "target": target, "when": when}


class EchoLLM:
    name = "echo"
    model = "claude-sonnet-5"

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = ""):
        return "four".ljust(400)     # ~100 estimated completion tokens


# ---------------- tracker ----------------------------------------------------------

def test_tracked_llm_meters_calls_and_costs():
    usage = UsageTracker()
    llm = TrackedLLM(EchoLLM(), usage)
    reply = llm.complete("sys" * 100, [{"role": "user", "content": "hi" * 200}])
    assert reply.startswith("four")

    snap = usage.snapshot()
    assert snap["totals"]["calls"] == 1 and snap["totals"]["errors"] == 0
    assert snap["totals"]["prompt_tokens"] > 0
    assert snap["totals"]["cost"] > 0                 # sonnet is in the table
    assert "echo/claude-sonnet-5" in snap["by_model"]
    assert snap["recent"][-1]["context"] == "platform"


def test_tracked_llm_records_failures():
    class BoomLLM:
        name = "boom"
        model = "unknown-model"

        def complete(self, *a, **kw):
            raise RuntimeError("down")

    usage = UsageTracker()
    llm = TrackedLLM(BoomLLM(), usage)
    try:
        llm.complete("s", [{"role": "user", "content": "x"}])
    except RuntimeError:
        pass
    assert usage.totals["errors"] == 1
    assert usage.totals["cost"] == 0                  # unknown model → cost 0


def test_cost_table_prefix_matching():
    assert _cost("claude-fable-5", 1_000_000, 0) == COST_PER_MTOK["claude-fable-5"][0]
    assert _cost("claude-sonnet-5-20260101", 0, 1_000_000) == \
        COST_PER_MTOK["claude-sonnet"][1]
    assert _cost("some-local-model", 999, 999) == 0.0


# ---------------- attribution + traces ----------------------------------------------

def test_flow_run_trace_attributes_llm_usage_per_node(client, container, wait_until):
    flow = client.post("/api/flows", json={
        "name": "traced", "nodes": [
            _n("s", "start"),
            _n("sec", "agent.security", subject="review {{start.goal}}"),
            _n("e", "end", output="{{sec.summary}}")],
        "edges": [_e("s", "sec"), _e("sec", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run",
                      json={"inputs": {"goal": "auth change"}}).json()
    wait_until(lambda: client.get(f"/api/flow-runs/{run['id']}").json()
               ["status"] == "completed")

    trace = client.get(f"/api/flow-runs/{run['id']}/trace").json()
    steps = {s["node_id"]: s for s in trace["steps"]}
    assert set(steps) == {"s", "sec", "e"}
    assert steps["sec"]["status"] == "done"
    assert steps["sec"]["llm"]["calls"] >= 1          # the specialist called the LLM
    assert steps["s"]["llm"] is None                  # start node never does
    assert trace["llm_totals"]["calls"] >= 1

    # the platform-wide view has the same run under by_context
    usage = client.get("/api/usage").json()
    assert any(k.startswith(f"flow:{run['id']}:sec") for k in usage["by_context"])
    assert usage["totals"]["calls"] >= 1


def test_node_execution_metrics_increment(client, container, wait_until):
    before = METRICS.snapshot()["counters"].get("flow_nodes_executed_total", 0)
    flow = client.post("/api/flows", json={
        "name": "counted", "nodes": [
            _n("s", "start"), _n("t", "transform", template="x"), _n("e", "end")],
        "edges": [_e("s", "t"), _e("t", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    wait_until(lambda: client.get(f"/api/flow-runs/{run['id']}").json()
               ["status"] == "completed")

    counters = METRICS.snapshot()["counters"]
    assert counters["flow_nodes_executed_total"] >= before + 3
    assert counters.get("flow_node_transform_total", 0) >= 1
