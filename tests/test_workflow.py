"""Workflow state machine end-to-end with the mock LLM (offline).

Full path: CREATED → RETRIEVING → PLANNING → AWAITING_PLAN_APPROVAL →
EDITING → VALIDATING → REVIEWING → AWAITING_DIFF_APPROVAL → COMMITTING →
DRAFTING_PR → AWAITING_PR_APPROVAL → CREATING_PR → COMPLETED.
"""

from __future__ import annotations

TRANSIENT_EARLY = ("CREATED", "RETRIEVING", "PLANNING")
TRANSIENT_MID = ("EDITING", "VALIDATING", "REVIEWING")
TRANSIENT_LATE = ("COMMITTING", "DRAFTING_PR", "CREATING_PR")


def _wf(client, wf_id: str) -> dict:
    r = client.get(f"/api/workflows/{wf_id}")
    assert r.status_code == 200, r.text
    return r.json()


def _wait_out_of(client, wait_until, wf_id: str, transient: tuple) -> dict:
    return wait_until(
        lambda: (wf := _wf(client, wf_id))["state"] not in transient and wf, timeout=60)


def test_full_lifecycle_local_repo(client, indexed_repo, wait_until):
    created = client.post("/api/workflows",
                          json={"repo_id": indexed_repo,
                                "goal": "Add a subtract function to math_utils"})
    assert created.status_code == 201, created.text
    wf_id = created.json()["id"]

    # ---- gate 1: plan ----
    wf = _wait_out_of(client, wait_until, wf_id, TRANSIENT_EARLY)
    assert wf["state"] == "AWAITING_PLAN_APPROVAL", wf
    assert wf["plan"]["files_to_change"], "plan must name at least one file"

    assert client.post(f"/api/workflows/{wf_id}/approve-plan").status_code == 200

    # ---- gate 2: diff ----
    wf = _wait_out_of(client, wait_until, wf_id, TRANSIENT_MID)
    assert wf["state"] == "AWAITING_DIFF_APPROVAL", wf
    assert wf["diff_text"].strip(), "a reviewable diff must be stored"
    assert wf["review"]["verdict"] == "approve"
    assert wf["validation"]["passed"] is True

    assert client.post(f"/api/workflows/{wf_id}/approve-diff").status_code == 200

    # ---- gate 3: PR ----
    wf = _wait_out_of(client, wait_until, wf_id, ("COMMITTING", "DRAFTING_PR"))
    assert wf["state"] == "AWAITING_PR_APPROVAL", wf
    assert wf["pr"]["content"]["title"]

    assert client.post(f"/api/workflows/{wf_id}/approve-pr").status_code == 200

    wf = _wait_out_of(client, wait_until, wf_id, ("CREATING_PR",))
    assert wf["state"] == "COMPLETED", wf
    # local repo (no url): no remote PR, branch stays in workspace
    assert wf["pr"]["created"]["url"] == ""

    states = [e["to_state"] for e in wf["timeline"]]
    assert states[0] == "CREATED" and states[-1] == "COMPLETED"


def test_approve_wrong_gate_conflicts(client, indexed_repo):
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo, "goal": "noop"}).json()["id"]
    # diff gate is unreachable before the plan gate was approved
    assert client.post(f"/api/workflows/{wf_id}/approve-diff").status_code == 409
    client.post(f"/api/workflows/{wf_id}/cancel")


def test_reject_at_plan_gate_is_terminal(client, indexed_repo, wait_until):
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo,
                              "goal": "Change something"}).json()["id"]
    wf = _wait_out_of(client, wait_until, wf_id, TRANSIENT_EARLY)
    assert wf["state"] == "AWAITING_PLAN_APPROVAL"

    r = client.post(f"/api/workflows/{wf_id}/reject", json={"reason": "not needed"})
    assert r.status_code == 200
    assert r.json()["state"] == "REJECTED"
    # terminal: gates now conflict
    assert client.post(f"/api/workflows/{wf_id}/approve-plan").status_code == 409


def test_cancel_mid_flight(client, indexed_repo, wait_until):
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo, "goal": "anything"}).json()["id"]
    wf = client.post(f"/api/workflows/{wf_id}/cancel").json()
    assert wf["state"] == "CANCELLED"
    # cancel is idempotent
    assert client.post(f"/api/workflows/{wf_id}/cancel").json()["state"] == "CANCELLED"


def test_workflow_list_and_unknown_404(client, indexed_repo, wait_until):
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo, "goal": "list me"}).json()["id"]
    listed = client.get("/api/workflows", params={"repo_id": indexed_repo}).json()
    assert wf_id in [w["id"] for w in listed]
    assert client.get("/api/workflows/does-not-exist").status_code == 404
    client.post(f"/api/workflows/{wf_id}/cancel")
