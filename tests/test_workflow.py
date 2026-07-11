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


def test_cancel_during_editing_stops_generation(client, container, indexed_repo, wait_until):
    """A cancel that lands while EDITING must stop per-file generation and
    must not be resurrected to FAILED by the step that was interrupted."""
    engine = container.workflows
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo,
                              "goal": "Add a subtract function to math_utils"}).json()["id"]
    wf = _wait_out_of(client, wait_until, wf_id, TRANSIENT_EARLY)
    assert wf["state"] == "AWAITING_PLAN_APPROVAL"

    # Cancel as soon as the engine enters EDITING: the generator's per-file
    # should_abort poll sees the terminal state before generating anything.
    generated = []
    original = engine.generator.apply_plan

    def cancelling_apply_plan(workflow_id, repo_id, plan, **kwargs):
        engine.cancel(workflow_id)
        result = original(workflow_id, repo_id, plan, **kwargs)
        generated.extend(result)
        return result

    engine.generator.apply_plan = cancelling_apply_plan
    try:
        client.post(f"/api/workflows/{wf_id}/approve-plan")
        wf = wait_until(lambda: (w := _wf(client, wf_id))["state"] == "CANCELLED" and w,
                        timeout=30)
    finally:
        engine.generator.apply_plan = original

    assert wf["state"] == "CANCELLED", wf
    assert generated == [], "no files may be generated after cancellation"
    # give the interrupted step a beat — it must not flip the state to FAILED
    import time as _time
    _time.sleep(0.5)
    assert _wf(client, wf_id)["state"] == "CANCELLED"


def test_with_retry_aborts_when_terminal(container, indexed_repo):
    """_with_retry must raise WorkflowCancelled instead of calling the step
    once the workflow is terminal (e.g. LLM retries after a cancel)."""
    import pytest
    from codeforge.orchestrator.workflow import WorkflowCancelled

    engine = container.workflows
    wf = engine.create(indexed_repo, "retry abort probe")
    engine.cancel(wf["id"])

    calls = []
    with pytest.raises(WorkflowCancelled):
        engine._with_retry(wf, "probe", lambda: calls.append(1))
    assert calls == [], "step must not run after the workflow is cancelled"


def test_workflow_list_and_unknown_404(client, indexed_repo, wait_until):
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo, "goal": "list me"}).json()["id"]
    listed = client.get("/api/workflows", params={"repo_id": indexed_repo}).json()
    assert wf_id in [w["id"] for w in listed]
    assert client.get("/api/workflows/does-not-exist").status_code == 404
    client.post(f"/api/workflows/{wf_id}/cancel")

def test_parse_unified_diff_splits_files():
    from codeforge.orchestrator.workflow import parse_unified_diff
    diff = (
        "diff --git a/a.py b/a.py\n"
        "index 000..111 100644\n"
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1,2 +1,3 @@\n"
        " keep\n"
        "-old\n"
        "+new\n"
        "+added\n"
        "diff --git a/new.txt b/new.txt\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/new.txt\n"
        "@@ -0,0 +1 @@\n"
        "+hello\n"
    )
    files = parse_unified_diff(diff)
    assert [f["path"] for f in files] == ["a.py", "new.txt"]
    assert files[0]["status"] == "modified"
    assert files[0]["additions"] == 2 and files[0]["deletions"] == 1
    assert files[1]["status"] == "added" and files[1]["additions"] == 1
    assert parse_unified_diff("") == []


def test_live_diff_endpoint_serves_per_file_diff(client, indexed_repo, wait_until):
    """The studio's live code preview polls /live-diff while the agent edits;
    after editing it must still serve the workspace diff split per file."""
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo,
                              "goal": "Add a subtract function to math_utils"}).json()["id"]
    wf = _wait_out_of(client, wait_until, wf_id, TRANSIENT_EARLY)
    assert wf["state"] == "AWAITING_PLAN_APPROVAL"
    client.post(f"/api/workflows/{wf_id}/approve-plan")
    wf = _wait_out_of(client, wait_until, wf_id, TRANSIENT_MID)
    assert wf["state"] == "AWAITING_DIFF_APPROVAL", wf

    live = client.get(f"/api/workflows/{wf_id}/live-diff").json()
    assert live["state"] == "AWAITING_DIFF_APPROVAL"
    assert live["files"], "workspace diff must be split per file"
    first = live["files"][0]
    assert first["path"] and first["lines"]
    assert first["additions"] or first["deletions"]
    assert "progress" in live and "files_analyzed" in live
    assert client.get("/api/workflows/missing/live-diff").status_code == 404
