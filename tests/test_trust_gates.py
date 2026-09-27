"""Risk-adaptive gates (codeforge.trust.gates)."""

from __future__ import annotations

import pytest

from trust_helpers import shop, shop_repo, workflow_at_diff_gate  # noqa: F401


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def strict_policy(client, container):
    """Everything counts as high-risk (threshold 0) and every rule is on."""
    container.gates.set_policy(enabled=True, risk_threshold=0, require_jury=True,
                               min_role="admin", two_person=True, block_automation=True)
    return container.gates.policy()


@pytest.fixture
def people(container):
    return {name: container.api_keys.create(name, role)["token"]
            for name, role in (("alice", "admin"), ("bob", "admin"), ("carol", "operator"))}


def _to_diff_gate(client, repo_id, wait_until, token):
    wf = client.post("/api/workflows", json={"repo_id": repo_id, "goal": "tidy money"},
                     headers=_auth(token)).json()
    wait_until(lambda: client.get(f"/api/workflows/{wf['id']}", headers=_auth(token))
               .json()["state"] == "AWAITING_PLAN_APPROVAL", timeout=60)
    assert client.post(f"/api/workflows/{wf['id']}/approve-plan",
                       headers=_auth(token)).status_code == 200     # plan is not governed
    wait_until(lambda: client.get(f"/api/workflows/{wf['id']}", headers=_auth(token))
               .json()["state"] == "AWAITING_DIFF_APPROVAL", timeout=90)
    return wf["id"]


def test_policy_is_off_by_default_and_changes_nothing(client, container, shop, wait_until):
    assert container.gates.policy()["enabled"] is False
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    check = client.get(f"/api/workflows/{wf_id}/gate-check").json()
    assert check["gate"] == "diff" and check["applies"] is False
    assert client.post(f"/api/workflows/{wf_id}/approve-diff").status_code == 200


def test_a_low_risk_change_passes_under_the_policy(client, container, shop, wait_until):
    container.gates.set_policy(enabled=True, risk_threshold=100)
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    assert client.get(f"/api/workflows/{wf_id}/gate-check").json()["applies"] is False
    assert client.post(f"/api/workflows/{wf_id}/approve-diff").status_code == 200


def test_high_risk_needs_a_second_senior_person_and_a_jury(
        client, container, shop, wait_until, strict_policy, people):
    wf_id = _to_diff_gate(client, shop, wait_until, people["alice"])

    # the policy convened a jury on its own (jury_auto is off)
    jury = wait_until(lambda: (j := container.jury.latest(wf_id))
                      and j["status"] == "completed" and j, timeout=30)
    assert jury["requested_by"].startswith("gate policy")

    # alice approved the plan: she may not approve the code too
    r = client.post(f"/api/workflows/{wf_id}/approve-diff", headers=_auth(people["alice"]))
    assert r.status_code == 409 and "someone other than the plan's approver" in r.text
    # carol is a different person, but not senior enough
    r = client.post(f"/api/workflows/{wf_id}/approve-diff", headers=_auth(people["carol"]))
    assert r.status_code == 409 and "admin role" in r.text

    check = client.get(f"/api/workflows/{wf_id}/gate-check",
                       headers=_auth(people["bob"])).json()
    assert check["applies"] and check["violations"] == []
    assert {r["id"] for r in check["requirements"]} == {"human", "role", "two_person", "jury"}

    r = client.post(f"/api/workflows/{wf_id}/approve-diff", headers=_auth(people["bob"]))
    assert r.status_code == 200
    decisions = client.get(f"/api/workflows/{wf_id}/decisions",
                           headers=_auth(people["bob"])).json()
    assert [(d["gate"], d["actor"]) for d in decisions] == [("plan", "alice"), ("diff", "bob")]


def test_overriding_a_jury_that_asked_for_changes_needs_a_reason(
        client, container, shop, wait_until, strict_policy, people):
    container.reconfigure_trust(jury_jurors="mock:strict=Strict")
    wf_id = _to_diff_gate(client, shop, wait_until, people["alice"])
    wait_until(lambda: (j := container.jury.latest(wf_id)) and j["status"] == "completed",
               timeout=30)
    assert container.jury.latest(wf_id)["result"]["consensus"] == "request_changes"

    r = client.post(f"/api/workflows/{wf_id}/approve-diff", headers=_auth(people["bob"]),
                    json={"note": "fine"})
    assert r.status_code == 409 and "justification" in r.text
    r = client.post(f"/api/workflows/{wf_id}/approve-diff", headers=_auth(people["bob"]),
                    json={"note": "Marker comment only; the jury objects to everything."})
    assert r.status_code == 200
    pack = container.evidence.issue(wf_id)
    diff_decision = pack["payload"]["oversight"]["decisions"][-1]
    assert diff_decision["note"].startswith("Marker comment only")


def test_stale_or_missing_jury_blocks_the_gate(client, container, shop, wait_until,
                                               strict_policy, people):
    wf_id = _to_diff_gate(client, shop, wait_until, people["alice"])
    wait_until(lambda: (j := container.jury.latest(wf_id)) and j["status"] == "completed",
               timeout=30)
    container.db.execute("UPDATE workflows SET diff_text=diff_text || '\n+x' WHERE id=?",
                         (wf_id,))
    r = client.post(f"/api/workflows/{wf_id}/approve-diff", headers=_auth(people["bob"]))
    assert r.status_code == 409 and "diff changed since the jury sat" in r.text


def test_flows_cannot_auto_approve_a_high_risk_change(client, container, shop, wait_until,
                                                      strict_policy):
    from test_flows import _e, _n, _wait_run
    flow = client.post("/api/flows", json={"name": "auto", "nodes": [
        _n("start", "start"),
        _n("code", "coding_workflow", repo_id="{{start.repo_id}}", goal="tidy money",
           auto_approve=True, timeout_s=4),
    ], "edges": [_e("start", "code")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run",
                      json={"inputs": {"repo_id": shop}}).json()
    failed = _wait_run(client, wait_until, run["id"], statuses=("failed",), timeout=40)
    wf_id = failed["context"]["code"]["workflow_id"]
    wf = client.get(f"/api/workflows/{wf_id}").json()
    assert wf["state"] == "AWAITING_DIFF_APPROVAL"            # it stopped for a person
    decisions = client.get(f"/api/workflows/{wf_id}/decisions").json()
    assert [(d["gate"], d["role"]) for d in decisions] == [("plan", "automation")]
    events = client.get("/api/events?topic=workflow.progress&limit=200").json()
    assert any("waiting for a person" in e["detail"] for e in events
               if e.get("workflow_id") == wf_id)


def test_gate_policy_api(client, container, people):
    admin, op = _auth(people["alice"]), _auth(people["carol"])
    assert client.put("/api/policies/gates", json={"enabled": True},
                      headers=op).status_code == 403
    r = client.put("/api/policies/gates", json={"enabled": True, "risk_threshold": 70},
                   headers=admin)
    assert r.status_code == 200 and r.json()["risk_threshold"] == 70
    assert client.put("/api/policies/gates", json={"min_role": "root"},
                      headers=admin).status_code == 422
    assert client.get("/api/trust/gate-policy", headers=op).json()["enabled"] is True


def test_trust_overview_counts_what_happened(client, container, shop, wait_until):
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    container.jury.convene(wf_id, spec_text="mock:mock, mock:strict", background=False)
    client.post(f"/api/workflows/{wf_id}/approve-diff")
    wait_until(lambda: client.get(f"/api/workflows/{wf_id}").json()["state"]
               == "AWAITING_PR_APPROVAL", timeout=60)
    client.post(f"/api/workflows/{wf_id}/reject", json={"reason": "not today"})
    o = client.get(f"/api/trust/overview?repo_id={shop}").json()
    assert o["workflows"] == 1 and o["with_diff"] == 1
    assert sum(o["risk"][k] for k in ("low", "medium", "high")) == 1
    assert o["gates"]["approved_by_humans"] == 2 and o["gates"]["rejected"] == 1
    assert o["juries"]["convened"] == 1 and o["juries"]["consensus"] == {"split": 1}
    assert o["evidence"]["packs"] >= 1
    row = o["recent"][0]
    assert row["id"] == wf_id and row["jury"]["consensus"] == "split"
    assert row["risk"]["stage"] == "diff"


def test_sdk_trust_surface_in_process_and_over_http(tmp_path, client, shop, wait_until):
    """The SDK is how most callers embed CodeForge: every trust capability is
    reachable from it, with the same shape in-process and over HTTP."""
    from codeforge.config import Settings
    from codeforge.sdk import CodingAgent, CodingAgentClient
    from trust_helpers import write_repo

    agent = CodingAgent(Settings(_env_file=None, data_dir=tmp_path / "sdk",
                                 graph_backend="sqlite", vector_backend="sqlite",
                                 embedding_provider="local", llm_provider="mock",
                                 sync_interval_minutes=0))
    repo = agent.ingest(str(write_repo(tmp_path / "sdk-shop")), name="shop")
    agent.wait_for_ingestion(repo["id"], timeout=60)
    assert agent.impact(repo["id"], ["shop/money.py"])["totals"]["transitive"] >= 2

    wf = agent.plan(repo["id"], "tidy shop/money.py")
    wf = agent.approve_plan(wf["id"])
    assert wf["state"] == "AWAITING_DIFF_APPROVAL"
    jury = agent.convene_jury(wf["id"], jurors="mock:mock, mock:strict")
    assert jury["status"] == "completed" and jury["result"]["consensus"] == "split"
    pack = agent.evidence(wf["id"])
    assert agent.verify_evidence(pack)["valid"]
    run = agent.run_canary(repo["id"], canaries=3, controls=1, jurors="mock:mock", seed=5)
    assert run["status"] == "completed" and run["result"]["scoreboard"]

    # the HTTP client, against the TestClient's transport
    remote = CodingAgentClient.__new__(CodingAgentClient)
    remote._http = client
    assert remote.impact(shop, ["shop/money.py"])["totals"]["transitive"] >= 2
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    jury = remote.convene_jury(wf_id, jurors="mock:mock, mock:strict")
    assert jury["status"] == "completed"
    assert remote.verify_evidence(remote.evidence(wf_id))["valid"]
    run = remote.run_canary(shop, canaries=3, controls=1, jurors="mock:mock", seed=5)
    assert run["status"] == "completed"
