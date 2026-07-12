"""Workflow Studio phase 1: per-workflow context sources (aggregated hybrid
retrieval + explainability) and GitHub issue browsing → workflow creation.
Everything runs offline: mock LLM, monkeypatched GitHub HTTP calls."""

from __future__ import annotations

import pytest

from codeforge.integrations.git_providers import GitHubProvider


# ---------------- context configs (shared presets) ----------------------------

def test_context_config_crud(client):
    created = client.post("/api/context-configs", json={
        "name": "org docs",
        "sources": [{"kind": "kb_scope", "ref": "org", "priority": 4}]})
    assert created.status_code == 201, created.text
    cid = created.json()["id"]

    assert any(c["id"] == cid for c in client.get("/api/context-configs").json())
    got = client.get(f"/api/context-configs/{cid}").json()
    assert got["name"] == "org docs"
    assert got["sources"][0]["ref"] == "org"

    updated = client.put(f"/api/context-configs/{cid}", json={"name": "org KB"})
    assert updated.json()["name"] == "org KB"
    assert updated.json()["sources"], "update without sources keeps them"

    assert client.delete(f"/api/context-configs/{cid}").status_code == 200
    assert client.get(f"/api/context-configs/{cid}").status_code == 404


def test_context_config_validation(client):
    assert client.post("/api/context-configs", json={"name": "  "}).status_code == 422
    bad_kind = client.post("/api/context-configs", json={
        "name": "x", "sources": [{"kind": "sql", "ref": "db"}]})
    assert bad_kind.status_code == 422


# ---------------- context aggregator ------------------------------------------

def test_aggregator_merges_repo_kb_and_pinned_note(container, client, indexed_repo):
    kb = container.knowledge
    kb.add("org", "Math conventions", "All math helpers must be pure functions "
                                      "with add multiply subtract docstrings.")
    note = kb.add("personal", "Reviewer note", "Never change public signatures.")

    ctx = container.context_aggregator.gather(
        indexed_repo, "add a subtract function to math_utils",
        sources=[{"kind": "kb_scope", "ref": "org", "priority": 4},
                 {"kind": "note", "ref": note["id"], "pinned": True}])

    kinds = {s["kind"] for s in ctx.sources_consulted}
    assert kinds == {"repo", "kb_scope", "note"}
    assert 0 < ctx.confidence <= 1

    pinned = [s for s in ctx.snippets if s["pinned"]]
    assert pinned and "public signatures" in pinned[0]["text"]
    # pinned notes lead the prompt regardless of retrieval score
    assert ctx.as_prompt().index("public signatures") < ctx.as_prompt().index("def add")


def test_aggregator_does_not_double_count_primary_repo(container, indexed_repo):
    """User report: attaching only the workflow's own repo to the flow's
    Context section showed up TWICE in 'sources consulted' ('primary
    repository' and 'repo <name>') even though only one repo was attached.
    The primary repo is always searched — attaching it again in Context must
    be a no-op, not a second query with a second entry."""
    ctx = container.context_aggregator.gather(
        indexed_repo, "add a subtract function to math_utils",
        sources=[{"kind": "repo", "ref": indexed_repo, "label": "OpenHands"}])
    repo_entries = [s for s in ctx.sources_consulted if s["kind"] == "repo"]
    assert len(repo_entries) == 1, \
        f"the same repo must appear once in sources_consulted, got {repo_entries}"
    assert repo_entries[0]["ref"] == indexed_repo


def test_aggregator_skips_disabled_and_missing_sources(container, indexed_repo):
    ctx = container.context_aggregator.gather(
        indexed_repo, "add a subtract function",
        sources=[{"kind": "kb_scope", "ref": "org", "enabled": False},
                 {"kind": "note", "ref": "does-not-exist"}])
    assert {s["kind"] for s in ctx.sources_consulted} == {"repo"}


# ---------------- workflow with attached sources -------------------------------

def test_workflow_records_sources_consulted(client, container, indexed_repo, wait_until):
    container.knowledge.add("org", "House rules", "Docstrings are mandatory on "
                                                  "every new math_utils function.")
    created = client.post("/api/workflows", json={
        "repo_id": indexed_repo, "goal": "Add a subtract function to math_utils",
        "context_sources": [{"kind": "kb_scope", "ref": "org", "priority": 5}]})
    assert created.status_code == 201, created.text
    wf_id = created.json()["id"]

    wf = wait_until(lambda: (w := client.get(f"/api/workflows/{wf_id}").json())
                    ["state"] not in ("CREATED", "RETRIEVING", "PLANNING") and w,
                    timeout=60)
    assert wf["state"] == "AWAITING_PLAN_APPROVAL", wf
    assert wf["context_sources"][0]["ref"] == "org"
    consulted = wf["context"]["sources_consulted"]
    assert {"repo", "kb_scope"} <= {s["kind"] for s in consulted}
    assert wf["context"]["confidence"] > 0
    client.post(f"/api/workflows/{wf_id}/cancel")


def test_workflow_from_context_config_preset(client, container, indexed_repo, wait_until):
    container.knowledge.add("team", "Team notes", "subtract goes in math_utils.")
    cid = client.post("/api/context-configs", json={
        "name": "team", "sources": [{"kind": "kb_scope", "ref": "team"}]}).json()["id"]

    created = client.post("/api/workflows", json={
        "repo_id": indexed_repo, "goal": "Add a subtract function",
        "context_config_id": cid})
    assert created.status_code == 201, created.text
    assert created.json()["context_sources"][0]["ref"] == "team"
    client.post(f"/api/workflows/{created.json()['id']}/cancel")

    missing = client.post("/api/workflows", json={
        "repo_id": indexed_repo, "goal": "x", "context_config_id": "nope"})
    assert missing.status_code == 404


# ---------------- GitHub browsing ----------------------------------------------

ISSUES = [
    {"number": 7, "title": "Division helper missing", "state": "open",
     "html_url": "https://github.com/acme/demo/issues/7", "body": "Add divide().",
     "labels": [{"name": "bug"}], "user": {"login": "alice"}, "comments": 2,
     "created_at": "2026-07-01T00:00:00Z"},
    {"number": 8, "title": "A PR, not an issue", "state": "open",
     "pull_request": {"url": "..."}, "labels": [], "user": {"login": "bot"}},
]


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status_code = 200

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


@pytest.fixture
def github_repo(client, container, indexed_repo, monkeypatch):
    """The indexed sample repo, pretending to have a GitHub remote + token."""
    container.db.execute("UPDATE repos SET url=? WHERE id=?",
                         ("https://github.com/acme/demo", indexed_repo))
    container.github_browser = GitHubProvider(token="test-token")

    def fake_get(url, **kwargs):
        if url.endswith("/issues/7"):
            return _FakeResponse(ISSUES[0])
        if url.endswith("/issues"):
            return _FakeResponse(ISSUES)
        if url.endswith("/labels"):
            return _FakeResponse([{"name": "bug", "color": "red", "description": ""}])
        return _FakeResponse([])

    monkeypatch.setattr("codeforge.integrations.git_providers.httpx.get", fake_get)
    return indexed_repo


def test_github_routes_require_configuration(client, container, indexed_repo):
    container.github_browser = None
    r = client.get(f"/api/repos/{indexed_repo}/github/issues")
    assert r.status_code == 422  # local repo: no URL (and no token) → 422


def test_github_list_issues_filters_out_prs(client, github_repo):
    r = client.get(f"/api/repos/{github_repo}/github/issues")
    assert r.status_code == 200, r.text
    issues = r.json()
    assert [i["number"] for i in issues] == [7], "PR rows must be filtered out"
    assert issues[0]["labels"] == ["bug"]
    assert issues[0]["author"] == "alice"

    labels = client.get(f"/api/repos/{github_repo}/github/labels").json()
    assert labels[0]["name"] == "bug"


def test_github_issue_to_workflow(client, container, github_repo, wait_until):
    container.knowledge.add("org", "Division rules", "divide() must reject zero.")
    r = client.post(f"/api/repos/{github_repo}/github/issues/7/fix", json={
        "context_sources": [{"kind": "kb_scope", "ref": "org"}]})
    assert r.status_code == 201, r.text
    wf = r.json()
    assert "Division helper missing" in wf["goal"]
    assert wf["context_sources"][0]["ref"] == "org"

    detail = wait_until(lambda: (w := client.get(f"/api/workflows/{wf['id']}").json())
                        ["state"] not in ("CREATED", "RETRIEVING", "PLANNING") and w,
                        timeout=60)
    assert detail["state"] == "AWAITING_PLAN_APPROVAL", detail
    client.post(f"/api/workflows/{wf['id']}/cancel")


# ---------------- Workflow Studio (flow) nodes ----------------------------------

def _run_flow(client, wait_until, nodes, edges, inputs):
    flow = client.post("/api/flows", json={"name": "t", "nodes": nodes, "edges": edges})
    assert flow.status_code == 201, flow.text
    run = client.post(f"/api/flows/{flow.json()['id']}/run", json={"inputs": inputs})
    assert run.status_code == 201, run.text
    run_id = run.json()["id"]
    return wait_until(lambda: (r := client.get(f"/api/flow-runs/{run_id}").json())
                      ["status"] in ("completed", "failed") and r, timeout=60)


def test_flow_context_gather_node(client, container, indexed_repo, wait_until):
    container.knowledge.add("org", "Math conventions", "Helpers must be pure.")
    result = _run_flow(
        client, wait_until,
        nodes=[{"id": "start", "type": "start", "label": "S", "x": 0, "y": 0, "config": {}},
               {"id": "gather", "type": "context_gather", "label": "G", "x": 1, "y": 0,
                "config": {"repo_id": "{{start.repo_id}}", "query": "{{start.goal}}",
                           "sources": '[{"kind": "kb_scope", "ref": "org"}]', "k": 6}},
               {"id": "end", "type": "end", "label": "E", "x": 2, "y": 0,
                "config": {"output": "{{gather.confidence}}"}}],
        edges=[{"source": "start", "target": "gather"},
               {"source": "gather", "target": "end"}],
        inputs={"repo_id": indexed_repo, "goal": "add a subtract function"})
    assert result["status"] == "completed", result
    out = result["context"]["gather"]
    assert out["context"] and out["confidence"] > 0
    assert {"repo", "kb_scope"} <= {s["kind"] for s in out["sources_consulted"]}


def test_flow_github_issue_fetch_node(client, github_repo, wait_until):
    result = _run_flow(
        client, wait_until,
        nodes=[{"id": "start", "type": "start", "label": "S", "x": 0, "y": 0, "config": {}},
               {"id": "issue", "type": "github_issue_fetch", "label": "I", "x": 1, "y": 0,
                "config": {"repo_id": "{{start.repo_id}}",
                           "number": "{{start.issue_number}}"}},
               {"id": "end", "type": "end", "label": "E", "x": 2, "y": 0,
                "config": {"output": "{{issue.title}}"}}],
        edges=[{"source": "start", "target": "issue"},
               {"source": "issue", "target": "end"}],
        inputs={"repo_id": github_repo, "issue_number": "7"})
    assert result["status"] == "completed", result
    assert result["context"]["issue"]["title"] == "Division helper missing"


def test_flow_node_types_include_new_nodes(client):
    types = {t["type"] for t in client.get("/api/flows/node-types").json()}
    assert {"context_gather", "github_issues", "github_issue_fetch"} <= types


def test_github_template_installs(client):
    templates = client.get("/api/flows/library").json()
    assert any(t["id"] == "github-issue-to-pr" for t in templates)
    flow = client.post("/api/flows/library/github-issue-to-pr/install")
    assert flow.status_code == 201, flow.text
    # the template fetches through the unified auto-detecting shape
    assert any(n["type"] == "fetch_resource" for n in flow.json()["nodes"])

def test_github_provider_can_push_and_ensure_fork(monkeypatch):
    gh = GitHubProvider(token="t")

    def fake_get(url, **kw):
        if url.endswith("/repos/acme/demo"):
            return _FakeResponse({"permissions": {"push": False, "pull": True}})
        if url.endswith("/repos/me/demo"):
            return _FakeResponse({"full_name": "me/demo"})
        return _FakeResponse({})

    def fake_post(url, **kw):
        assert url.endswith("/repos/acme/demo/forks")
        return _FakeResponse({"full_name": "me/demo", "owner": {"login": "me"},
                              "clone_url": "https://github.com/me/demo.git"})

    monkeypatch.setattr("codeforge.integrations.git_providers.httpx.get", fake_get)
    monkeypatch.setattr("codeforge.integrations.git_providers.httpx.post", fake_post)

    assert gh.can_push("https://github.com/acme/demo.git") is False
    fork = gh.ensure_fork("https://github.com/acme/demo.git")
    assert fork == {"slug": "me/demo", "owner": "me",
                    "url": "https://github.com/me/demo.git"}
