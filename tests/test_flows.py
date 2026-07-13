"""Phase-3 workflow platform: flow model/validation/versioning, the node
runner (branching, gates, failures), specialist agents, and the template
library — including the roadmap exit criterion: the "Jira story → PR →
notify → update Jira" template running end-to-end offline."""

from __future__ import annotations

import pytest

from codeforge.agents.specialists import ROLES
from codeforge.flows.library import TEMPLATES, list_templates
from codeforge.flows.model import (render_value, topological_order,
                                   validate_definition)


def _n(nid, ntype, **config):
    return {"id": nid, "type": ntype, "label": nid, "x": 0, "y": 0, "config": config}


def _e(source, target, when=""):
    return {"source": source, "target": target, "when": when}


def _wait_run(client, wait_until, run_id, statuses=("completed",), timeout=60):
    return wait_until(
        lambda: (r := client.get(f"/api/flow-runs/{run_id}").json())["status"]
        in statuses and r, timeout=timeout)


# ---------------- templating & graph ------------------------------------------

def test_render_value_dotted_paths_and_lone_placeholders():
    ctx = {"start": {"goal": "add auth", "n": 3}, "scan": {"files": ["a.py", "b.py"]}}
    assert render_value("Goal: {{start.goal}}!", ctx) == "Goal: add auth!"
    assert render_value("{{start.n}}", ctx) == 3               # lone → raw value
    assert render_value("{{scan.files}}", ctx) == ["a.py", "b.py"]
    assert render_value("files: {{scan.files}}", ctx) == 'files: ["a.py", "b.py"]'
    assert render_value("{{missing.path}}", ctx) == ""
    assert render_value({"k": "{{start.goal}}"}, ctx) == {"k": "add auth"}


def test_topological_order_and_cycle_detection():
    nodes = [_n("a", "start"), _n("b", "transform", template="x"), _n("c", "end")]
    order = topological_order(nodes, [_e("a", "b"), _e("b", "c")])
    assert order == ["a", "b", "c"]
    with pytest.raises(ValueError, match="cycle"):
        topological_order(nodes, [_e("a", "b"), _e("b", "c"), _e("c", "b")])


def test_validate_definition_rejects_bad_graphs():
    good = [_n("s", "start"), _n("t", "transform", template="x")]
    validate_definition(good, [_e("s", "t")])

    with pytest.raises(ValueError, match="exactly one 'start'"):
        validate_definition([_n("t", "transform", template="x")], [])
    with pytest.raises(ValueError, match="unknown node type"):
        validate_definition([_n("s", "start"), _n("x", "nope")], [])
    with pytest.raises(ValueError, match="unique"):
        validate_definition([_n("s", "start"), _n("s", "end")], [])
    with pytest.raises(ValueError, match="unknown node"):
        validate_definition(good, [_e("s", "ghost")])
    with pytest.raises(ValueError, match="self-loop"):
        validate_definition(good, [_e("t", "t")])


# ---------------- definition store ---------------------------------------------

def test_flow_store_versioning_and_rollback(container):
    flows = container.flows
    f = flows.create("My flow", [_n("s", "start"), _n("e", "end")], [_e("s", "e")])
    assert f["version"] == 1

    f2 = flows.update(f["id"], name="My flow v2", change_note="rename")
    assert f2["version"] == 2 and f2["name"] == "My flow v2"

    assert [v["version"] for v in flows.versions(f["id"])] == [2, 1]
    f3 = flows.rollback(f["id"], 1)
    assert f3["version"] == 3 and f3["name"] == "My flow"

    listed = flows.list()
    assert listed[0]["node_count"] == 2 and "nodes" not in listed[0]

    flows.delete(f["id"])
    with pytest.raises(KeyError):
        flows.get(f["id"])


# ---------------- runner --------------------------------------------------------

def test_linear_flow_runs_to_completion(client, wait_until):
    flow = client.post("/api/flows", json={"name": "greet", "nodes": [
        _n("start", "start"),
        _n("msg", "transform", template="Hello {{start.name}}!"),
        _n("end", "end", output="{{msg.text}}"),
    ], "edges": [_e("start", "msg"), _e("msg", "end")]}).json()

    run = client.post(f"/api/flows/{flow['id']}/run",
                      json={"inputs": {"name": "Ada"}}).json()
    done = _wait_run(client, wait_until, run["id"])
    assert done["context"]["msg"]["text"] == "Hello Ada!"
    assert done["context"]["end"]["output"] == "Hello Ada!"
    assert done["node_states"]["msg"]["status"] == "done"
    assert done["finished_at"] is not None


def test_condition_branches_and_skips(client, wait_until):
    flow = client.post("/api/flows", json={"name": "branch", "nodes": [
        _n("start", "start"),
        _n("check", "condition", left="{{start.mode}}", op="equals", right="fast"),
        _n("fast", "transform", template="took the fast path"),
        _n("slow", "transform", template="took the slow path"),
        _n("end", "end", output="{{fast.text}}{{slow.text}}"),
    ], "edges": [_e("start", "check"), _e("check", "fast", when="true"),
                 _e("check", "slow", when="false"), _e("fast", "end"),
                 _e("slow", "end")]}).json()

    run = client.post(f"/api/flows/{flow['id']}/run",
                      json={"inputs": {"mode": "fast"}}).json()
    done = _wait_run(client, wait_until, run["id"])
    assert done["node_states"]["fast"]["status"] == "done"
    assert done["node_states"]["slow"]["status"] == "skipped"
    assert done["context"]["end"]["output"] == "took the fast path"


def test_approval_gate_pause_approve_and_reject(client, wait_until):
    def make_run():
        flow = client.post("/api/flows", json={"name": "gated", "nodes": [
            _n("start", "start"),
            _n("gate", "approval", message="Proceed with {{start.what}}?"),
            _n("end", "end", output="done"),
        ], "edges": [_e("start", "gate"), _e("gate", "end")]}).json()
        run = client.post(f"/api/flows/{flow['id']}/run",
                          json={"inputs": {"what": "the demo"}}).json()
        return _wait_run(client, wait_until, run["id"], statuses=("waiting_approval",))

    waiting = make_run()
    assert waiting["waiting"]["node_id"] == "gate"
    assert waiting["waiting"]["message"] == "Proceed with the demo?"

    approved = client.post(f"/api/flow-runs/{waiting['id']}/approve",
                           json={"note": "ship it"}).json()
    assert approved["status"] in ("running", "completed")
    done = _wait_run(client, wait_until, waiting["id"])
    assert done["context"]["gate"] == {"approved": True, "note": "ship it"}

    # approve on a non-waiting run conflicts; reject ends a waiting run
    assert client.post(f"/api/flow-runs/{waiting['id']}/approve").status_code == 409
    other = make_run()
    rejected = client.post(f"/api/flow-runs/{other['id']}/reject",
                           json={"reason": "nope"}).json()
    assert rejected["status"] == "rejected"
    assert rejected["node_states"]["gate"]["status"] == "rejected"


def test_node_failure_fails_the_run_with_detail(client, wait_until):
    flow = client.post("/api/flows", json={"name": "boom", "nodes": [
        _n("start", "start"),
        _n("bad", "condition", left="x", op="gte", right="not-a-number"),
        _n("end", "end"),
    ], "edges": [_e("start", "bad"), _e("bad", "end")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={}).json()
    done = _wait_run(client, wait_until, run["id"], statuses=("failed",))
    assert "numeric" in done["node_states"]["bad"]["error"]
    assert "bad" in done["error"]


def test_specialist_and_knowledge_nodes(client, container, wait_until):
    flow = client.post("/api/flows", json={"name": "review+save", "nodes": [
        _n("start", "start"),
        _n("sec", "agent.security", subject="{{start.goal}}"),
        _n("save", "kb_save", scope="org", title="Security: {{start.goal}}",
           content="{{sec.summary}}"),
        _n("end", "end", output="{{sec.verdict}}"),
    ], "edges": [_e("start", "sec"), _e("sec", "save"), _e("save", "end")]}).json()

    run = client.post(f"/api/flows/{flow['id']}/run",
                      json={"inputs": {"goal": "harden the webhook endpoint"}}).json()
    done = _wait_run(client, wait_until, run["id"])
    report = done["context"]["sec"]
    assert report["role"] == "security" and report["verdict"] == "approve"
    assert report["findings"]

    saved = container.knowledge.list("org")
    assert any(e["title"] == "Security: harden the webhook endpoint" for e in saved)


# ---------------- specialists ----------------------------------------------------

def test_specialist_roles_and_prompt_override(container):
    assert set(ROLES) == {"architect", "security", "performance", "devops",
                          "data", "database", "cloud", "release",
                          "reviewer", "docs", "rag"}
    report = container.specialists.run("architect", "split the billing module")
    assert report["role"] == "architect" and report["title"] == "Architect"

    with pytest.raises(ValueError, match="unknown specialist role"):
        container.specialists.run("astrologer", "the stars")

    # a prompt named specialist/<role> overrides the built-in user message
    container.prompts.create("specialist/security", "Audit {{subject}} carefully.")
    report = container.specialists.run("security", "the login flow")
    assert report["role"] == "security"          # still a structured report


# ---------------- template library ------------------------------------------------

def test_templates_are_valid_definitions():
    for t in TEMPLATES:
        validate_definition(t["nodes"], t["edges"])
    ids = [t["id"] for t in list_templates()]
    assert "jira-story-to-pr" in ids and "code-review-board" in ids


def test_install_template_creates_editable_flow(client):
    flow = client.post("/api/flows/library/code-review-board/install").json()
    assert flow["version"] == 1 and "template" in flow["tags"]
    assert client.get(f"/api/flows/{flow['id']}").json()["nodes"]
    assert client.post("/api/flows/library/nope/install").status_code == 404


def test_review_board_template_runs_offline(client, indexed_repo, wait_until):
    flow = client.post("/api/flows/library/code-review-board/install").json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {
        "repo_id": indexed_repo, "goal": "review the math utilities"}}).json()
    done = _wait_run(client, wait_until, run["id"])
    for nid in ("arch", "sec", "perf"):
        assert done["context"][nid]["verdict"] == "approve"
    assert "## Security" in done["context"]["combine"]["text"]
    assert done["context"]["save"]["scope"] == "org"


def test_exit_criterion_jira_story_to_pr(client, container, indexed_repo, wait_until):
    """The roadmap exit criterion: 'Jira story → PR → notify Teams → update
    Jira' runs from a saved template (offline: fake tracker + notifier)."""
    class FakeTracker:
        name = "jira"
        comments: list[tuple[str, str]] = []

        def get_issue(self, key):
            return {"key": key, "title": "Add a subtract function to math_utils",
                    "description": "As a user I want subtraction.", "status": "To Do",
                    "url": f"https://jira.local/browse/{key}"}

        def add_comment(self, key, body):
            self.comments.append((key, body))
            return {"id": "1", "key": key}

    class FakeNotifier:
        name = "teams"
        sent: list[tuple[str, str, str]] = []

        def notify(self, title, message, url=""):
            self.sent.append((title, message, url))
            return True

    container.issue_tracker = FakeTracker()
    container.notifiers = [FakeNotifier()]

    flow = client.post("/api/flows/library/jira-story-to-pr/install").json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {
        "repo_id": indexed_repo, "ticket_key": "ABC-123"}}).json()
    done = _wait_run(client, wait_until, run["id"], timeout=120)

    code = done["context"]["code"]
    assert code["state"] == "COMPLETED" and code["workflow_id"]

    # the notifier also hears the inner workflow's gate events; find the
    # flow's own announcement among them
    assert any("ABC-123" in title for title, _, _ in FakeNotifier.sent)
    key, body = FakeTracker.comments[0]
    assert key == "ABC-123" and code["branch"] in body

    # the inner coding workflow really ran through all its gates
    wf = client.get(f"/api/workflows/{code['workflow_id']}").json()
    assert wf["state"] == "COMPLETED" and wf["diff_text"].strip()


# ---------------- API surface -------------------------------------------------------

def test_node_types_palette(client):
    types = {t["type"]: t for t in client.get("/api/flows/node-types").json()}
    assert {"start", "end", "approval", "condition", "transform", "notify",
            "ticket_fetch", "ticket_comment", "kb_search", "kb_save", "prompt",
            "code_search", "coding_workflow", "webhook", "delay"} <= set(types)
    assert {f"agent.{r}" for r in ROLES} <= set(types)
    assert types["approval"]["gate"] is True
    assert any(f["name"] == "repo_id" for f in types["coding_workflow"]["fields"])


def test_flow_api_validation_and_404s(client):
    bad = client.post("/api/flows", json={"name": "x", "nodes": [
        _n("a", "transform", template="t")], "edges": []})
    assert bad.status_code == 422 and "start" in bad.text
    assert client.get("/api/flows/missing").status_code == 404
    assert client.post("/api/flow-runs/missing/approve").status_code == 404


def test_cancelling_run_cancels_child_coding_workflow(client, container, indexed_repo, wait_until):
    """Root-caused user report: cancelling a flow run whose coding_workflow
    node is mid-flight left the underlying workflow running forever —
    orphaned, invisible, still burning a real LLM call. Cancelling the run
    must cancel the child workflow too, and the child must not resurrect
    once its in-flight step finally returns (mirrors the coding-workflow
    engine's own cancel/resurrect race protection)."""
    import threading

    release = threading.Event()
    entered = threading.Event()
    real_apply_plan = container.workflows.generator.apply_plan

    def blocking_apply_plan(*args, **kwargs):
        entered.set()
        release.wait(timeout=10)
        return real_apply_plan(*args, **kwargs)

    container.workflows.generator.apply_plan = blocking_apply_plan
    try:
        flow = client.post("/api/flows", json={"name": "cancel-me", "nodes": [
            _n("start", "start"),
            _n("code", "coding_workflow", repo_id="{{start.repo_id}}",
               goal="Add a subtract function to math_utils"),
        ], "edges": [_e("start", "code")]}).json()
        run = client.post(f"/api/flows/{flow['id']}/run",
                          json={"inputs": {"repo_id": indexed_repo}}).json()

        assert entered.wait(timeout=10), "coding workflow never reached the edit step"
        # by the time apply_plan() runs, the workflow's DB row is already
        # in EDITING (the state transition happens synchronously in
        # approve_plan, before the background thread calls apply_plan)
        row = container.workflows.db.query_one(
            "SELECT id FROM workflows WHERE state='EDITING' ORDER BY created_at DESC LIMIT 1")
        assert row, "no workflow found in EDITING state"
        wf_id = row["id"]

        cancelled = client.post(f"/api/flow-runs/{run['id']}/cancel").json()
        assert cancelled["status"] == "cancelled"

        wf = wait_until(
            lambda: (w := client.get(f"/api/workflows/{wf_id}").json())["state"] == "CANCELLED" and w,
            timeout=10)
        assert wf["state"] == "CANCELLED"

        # let the blocked generation finally return — it must not resurrect
        # either the workflow or the flow run
        release.set()
        import time
        time.sleep(0.5)
        assert client.get(f"/api/workflows/{wf_id}").json()["state"] == "CANCELLED"
        assert client.get(f"/api/flow-runs/{run['id']}").json()["status"] == "cancelled"
    finally:
        container.workflows.generator.apply_plan = real_apply_plan
        release.set()

def test_resume_failed_run_reattaches_child_coding_workflow(client, container, indexed_repo, wait_until):
    """User report: a coding_workflow node timed out in DRAFTING_PR while its
    child kept running and parked at AWAITING_PR_APPROVAL — with no way to
    continue the run. Resuming the failed run must re-execute the failed node,
    re-attach to the SAME child workflow (its id is persisted into the run
    context while the node executes), and drive it to completion."""
    import threading

    release = threading.Event()
    entered = threading.Event()
    real_apply_plan = container.workflows.generator.apply_plan

    def blocking_apply_plan(*args, **kwargs):
        entered.set()
        release.wait(timeout=30)
        return real_apply_plan(*args, **kwargs)

    container.workflows.generator.apply_plan = blocking_apply_plan
    try:
        flow = client.post("/api/flows", json={"name": "resume-me", "nodes": [
            _n("start", "start"),
            _n("code", "coding_workflow", repo_id="{{start.repo_id}}",
               goal="Add a subtract function to math_utils", timeout_s=1),
        ], "edges": [_e("start", "code")]}).json()
        run = client.post(f"/api/flows/{flow['id']}/run",
                          json={"inputs": {"repo_id": indexed_repo}}).json()

        failed = _wait_run(client, wait_until, run["id"], statuses=("failed",), timeout=30)
        assert "timed out" in failed["error"]
        # the child workflow id is visible in the run context even though the
        # node never finished — recorded at creation for the monitor/resume
        wf_id = failed["context"]["code"]["workflow_id"]
        assert wf_id
        assert failed["node_states"]["code"]["status"] == "failed"

        release.set()   # let the child's blocked edit step finish
        resumed = client.post(f"/api/flow-runs/{run['id']}/resume").json()
        assert resumed["status"] == "running"
        assert resumed["error"] == ""
        done = _wait_run(client, wait_until, run["id"], timeout=60)
        assert done["context"]["code"]["workflow_id"] == wf_id, \
            "resume must re-attach to the same child workflow, not start a new one"
        assert client.get(f"/api/workflows/{wf_id}").json()["state"] == "COMPLETED"
    finally:
        container.workflows.generator.apply_plan = real_apply_plan
        release.set()

    # only failed runs can be resumed
    assert client.post(f"/api/flow-runs/{run['id']}/resume").status_code == 409
    assert client.post("/api/flow-runs/missing/resume").status_code == 404


def test_context_fields_removed_from_node_palette(client):
    """Per-node context config left the palette — context is attached through
    the flow's Context section; old saved flows with inline sources still run."""
    types = {t["type"]: t for t in client.get("/api/flows/node-types").json()}
    for ntype in ("coding_workflow", "context_gather"):
        names = {f["name"] for f in types[ntype]["fields"]}
        assert "sources" not in names and "context_config_id" not in names, ntype

def test_node_repo_ref_precedence():
    """Shape repo_id wins, then start.repo_id input, then the first repo in
    the flow's Context section; nothing set is a clear error."""
    from codeforge.flows.nodes import _node_repo_ref
    assert _node_repo_ref({"repo_id": "explicit"}, {"start": {"repo_id": "s"}}) == "explicit"
    assert _node_repo_ref({}, {"start": {"repo_id": "s"}}) == "s"
    assert _node_repo_ref({}, {"flow": {"context_sources": [
        {"kind": "kb_scope", "ref": "org"}, {"kind": "repo", "ref": "r9"}]}}) == "r9"
    with pytest.raises(ValueError, match="no repository"):
        _node_repo_ref({}, {})


def test_repo_resolves_from_flow_context_section(client, indexed_repo, wait_until):
    """Shapes need no Repository config when the flow's Context section
    (bottom of the designer) already attaches the repo."""
    flow = client.post("/api/flows", json={
        "name": "ctx-repo", "nodes": [
            _n("start", "start"),
            _n("scan", "code_search", query="add subtract"),
            _n("end", "end", output="done"),
        ], "edges": [_e("start", "scan"), _e("scan", "end")],
        "context": [{"kind": "repo", "ref": indexed_repo}]})
    assert flow.status_code == 201, flow.text
    run = client.post(f"/api/flows/{flow.json()['id']}/run", json={}).json()
    done = _wait_run(client, wait_until, run["id"])
    assert done["context"]["scan"]["files"], "repo must resolve from flow context"
