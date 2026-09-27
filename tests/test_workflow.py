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

def test_create_pr_falls_back_to_fork_without_push_access(container, indexed_repo, monkeypatch):
    """User report: PR creation on a third-party repo (OpenHands/OpenHands)
    403'd — reads work on public repos but pushing needs write access. With
    no push permission the engine must fork the upstream, push the branch to
    the fork, and open a cross-repo PR (head 'owner:branch') on the upstream."""
    import json as _json
    import time as _time
    engine = container.workflows
    wf_id = "wfforktest001"
    engine.db.execute(
        "INSERT INTO workflows (id, repo_id, goal, state, branch, pr_json, "
        "context_sources_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (wf_id, indexed_repo, "fix upstream bug", "CREATING_PR",
         f"codeforge/{wf_id}",
         _json.dumps({"content": {"title": "fix", "description": "d",
                                  "testing_notes": "", "rollout_notes": "",
                                  "rollback_notes": "", "release_notes": ""}}),
         "[]", _time.time(), _time.time()))

    created = {}

    class ForkingProvider:
        token = "tkn"

        def can_push(self, url):
            return False

        def ensure_fork(self, url):
            return {"slug": "me/demo", "owner": "me",
                    "url": "https://github.com/me/demo.git"}

        def create_pull_request(self, repo_url, title, body, head_branch, base_branch):
            created.update(repo_url=repo_url, head=head_branch, base=base_branch)
            return {"url": "https://github.com/acme/demo/pull/9", "number": 9}

    engine.pr_manager.git_provider = ForkingProvider()
    pushed = {}
    monkeypatch.setattr(engine.executor, "push",
                        lambda wid, url, branch, token="": pushed.update(url=url))
    monkeypatch.setattr(engine, "get_repo",
                        lambda rid: {"id": rid, "url": "https://github.com/acme/demo.git",
                                     "default_branch": "main", "local_path": ""})

    engine._do_create_pr(engine.get(wf_id))

    assert pushed["url"] == "https://github.com/me/demo.git", "branch must go to the fork"
    assert created["head"] == f"me:codeforge/{wf_id}", "PR head must be cross-repo"
    assert created["repo_url"] == "https://github.com/acme/demo.git"
    assert created["base"] == "main"
    wf = engine.get(wf_id)
    assert wf["state"] == "COMPLETED"
    assert wf["pr"]["created"]["number"] == 9

def test_retry_pr_reuses_commit_after_push_failure(client, container, indexed_repo, wait_until):
    """User question: does resuming a workflow that failed at the push/PR
    step redo everything, or pick up from there? It must redo nothing —
    plan/edit/validate/review/commit already happened and were approved;
    only push + create_pull_request should re-run."""
    engine = container.workflows
    container.db.execute("UPDATE repos SET url=? WHERE id=?",
                         ("https://github.com/acme/demo.git", indexed_repo))
    wf_id = client.post("/api/workflows",
                        json={"repo_id": indexed_repo,
                              "goal": "Add a subtract function to math_utils"}).json()["id"]
    wf = _wait_out_of(client, wait_until, wf_id, TRANSIENT_EARLY)
    client.post(f"/api/workflows/{wf_id}/approve-plan")
    wf = _wait_out_of(client, wait_until, wf_id, TRANSIENT_MID)
    client.post(f"/api/workflows/{wf_id}/approve-diff")
    wf = _wait_out_of(client, wait_until, wf_id, TRANSIENT_LATE)
    assert wf["state"] == "AWAITING_PR_APPROVAL", wf

    class DeniedProvider:
        """Every attempt 403s — like pushing to a repo without write access,
        before the fork fallback existed / before the caller has forked."""
        token = "tkn"
        calls = 0

        def create_pull_request(self, repo_url, title, body, head_branch, base_branch):
            self.calls += 1
            raise RuntimeError("403: permission denied")

    provider = DeniedProvider()
    engine.pr_manager.git_provider = provider
    real_push = engine.executor.push
    push_calls = []
    engine.executor.push = lambda *a, **kw: (push_calls.append(1), None)[1]
    real_create = engine.generator.apply_plan
    edit_calls = []
    engine.generator.apply_plan = lambda *a, **kw: (edit_calls.append(1), real_create(*a, **kw))[1]

    try:
        client.post(f"/api/workflows/{wf_id}/approve-pr")
        failed = wait_until(lambda: (w := _wf(client, wf_id))["state"] == "FAILED" and w,
                            timeout=30)
        assert "permission denied" in failed["error"]
        assert push_calls == [1], "push should have been attempted once before the failure"
        calls_before_retry = provider.calls

        # retrying before any commit exists is rejected
        no_commit_wf = client.post("/api/workflows",
                                   json={"repo_id": indexed_repo, "goal": "noop"}).json()["id"]
        client.post(f"/api/workflows/{no_commit_wf}/cancel")

        # "fixed" — e.g. the fork fallback now applies, or the token was
        # granted access — the next attempt(s) succeed
        provider.create_pull_request = lambda *a, **kw: {
            "url": "https://github.com/acme/demo/pull/1", "number": 1}

        retried = client.post(f"/api/workflows/{wf_id}/retry-pr").json()
        assert retried["state"] == "CREATING_PR"
        done = wait_until(lambda: (w := _wf(client, wf_id))["state"] == "COMPLETED" and w,
                          timeout=30)
        assert done["pr"]["created"]["number"] == 1
        assert push_calls == [1, 1], "push retried once, but generation must not re-run"
        assert edit_calls == [], "plan/edit/review must NOT re-run on a PR-only retry"
        assert calls_before_retry >= 1

        # retry-pr on a non-failed (now completed) workflow conflicts
        assert client.post(f"/api/workflows/{wf_id}/retry-pr").status_code == 409
    finally:
        engine.executor.push = real_push
        engine.generator.apply_plan = real_create

    assert client.post(f"/api/workflows/{no_commit_wf}/retry-pr").status_code == 409
    assert client.post("/api/workflows/missing/retry-pr").status_code == 404


def test_a_step_cannot_resurrect_a_cancelled_workflow(container, indexed_repo):
    """The terminal guard is part of the UPDATE: a step that read the state
    before a cancel landed must not write its own state over CANCELLED."""
    engine = container.workflows
    wf = engine.create(indexed_repo, "resurrection probe")
    engine.cancel(wf["id"])
    before = len(engine.get(wf["id"])["timeline"])
    engine._set_state(wf["id"], "CREATED", "RETRIEVING", "a late step")
    after = engine.get(wf["id"])
    assert after["state"] == "CANCELLED"
    assert len(after["timeline"]) == before, "no transition event for a refused write"
