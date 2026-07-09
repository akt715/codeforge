"""Workflow Studio context section + smart-paste resolution: workflow-level
context on flow definitions (fed to context-aware nodes automatically), the
paste-anything resolver (repo URLs, issue links, web pages, knowledge refs),
and URL-tolerant connector node fields. Offline: HTTP is monkeypatched."""

from __future__ import annotations

import pytest

from codeforge.flows.engine import FlowServices
from codeforge.flows.nodes import EXECUTORS, _parse_context_sources
from codeforge.resolver import (ReferenceResolver, extract_ticket_key,
                                normalize_repo_url, parse_github_issue,
                                parse_repo_url)


def _n(nid, ntype, **config):
    return {"id": nid, "type": ntype, "label": nid, "x": 0, "y": 0, "config": config}


def _e(source, target, when=""):
    return {"source": source, "target": target, "when": when}


def _services(**overrides) -> FlowServices:
    base = dict(retriever=None, knowledge=None, prompts=None, specialists=None,
                workflows=None, get_notifiers=lambda: [], get_tracker=lambda: None)
    return FlowServices(**{**base, **overrides})


# ---------------- pure URL/key parsing ------------------------------------------

def test_normalize_repo_url_equivalent_forms():
    canonical = "https://github.com/acme/widget"
    assert normalize_repo_url("https://github.com/Acme/Widget.git") == canonical
    assert normalize_repo_url("git@github.com:acme/widget.git") == canonical
    assert normalize_repo_url("http://github.com/acme/widget/") == canonical


def test_parse_repo_url_hosts_and_non_repos():
    assert parse_repo_url("https://github.com/acme/widget") == "https://github.com/acme/widget"
    assert parse_repo_url("https://github.com/acme/widget/tree/main/src") \
        == "https://github.com/acme/widget"
    assert parse_repo_url("git@gitlab.com:acme/widget.git") == "https://gitlab.com/acme/widget"
    assert parse_repo_url("https://medium.com/some/article") == ""
    assert parse_repo_url("ABC-123") == ""


def test_parse_github_issue_and_ticket_keys():
    assert parse_github_issue("https://github.com/acme/widget/issues/42") \
        == ("https://github.com/acme/widget", 42)
    assert parse_github_issue("https://github.com/acme/widget/pull/7") \
        == ("https://github.com/acme/widget", 7)
    assert parse_github_issue("https://github.com/acme/widget") is None

    assert extract_ticket_key("ABC-123") == "ABC-123"
    assert extract_ticket_key("https://corp.atlassian.net/browse/ABC-123") == "ABC-123"
    assert extract_ticket_key("https://linear.app/corp/issue/ENG-42/fix-thing") == "ENG-42"
    assert extract_ticket_key("no key here") == ""


# ---------------- resolver against live services --------------------------------

def test_resolve_kb_scope_and_knowledge_entry(container):
    entry = container.knowledge.add("org", "Style guide", "Use pure functions.")
    assert container.resolver.resolve("org")["kind"] == "kb_scope"
    doc = container.resolver.resolve(entry["id"])
    assert (doc["kind"], doc["ref"], doc["label"]) == ("doc", entry["id"], "Style guide")


def test_resolve_registered_repo_by_id_name_and_url(container, indexed_repo):
    container.pipeline.db.execute("UPDATE repos SET url=? WHERE id=?",
                                  ("https://github.com/acme/sample.git", indexed_repo))
    for ref in (indexed_repo, "sample", "https://github.com/acme/sample",
                "git@github.com:acme/sample.git"):
        r = container.resolver.resolve(ref, ingest=False)
        assert (r["kind"], r["ref"]) == ("repo", indexed_repo), ref
    assert container.resolver.resolve(indexed_repo)["status"] == "indexed"


def test_resolve_unknown_repo_url_registers_and_ingests(container, monkeypatch):
    calls = {}
    fake_repo = {"id": "abc123abc123", "name": "widget", "local_path": "/tmp/x",
                 "url": "https://github.com/acme/widget"}

    def fake_register(url="", **kw):
        calls["url"] = url
        return fake_repo

    def fake_start(repo_id, kind="full"):
        calls["run"] = (repo_id, kind)
        return {}

    monkeypatch.setattr(container.pipeline, "register_repo", fake_register)
    monkeypatch.setattr(container.pipeline, "start_run", fake_start)
    r = container.resolver.resolve("https://github.com/acme/widget")
    assert r == {"kind": "repo", "ref": "abc123abc123", "label": "widget",
                 "url": "https://github.com/acme/widget", "status": "ingesting"}
    assert calls["url"] == "https://github.com/acme/widget"
    assert calls["run"] == ("abc123abc123", "full")
    # ingest=False never registers
    passive = container.resolver.resolve("https://github.com/acme/other", ingest=False)
    assert passive["status"] == "unregistered" and passive["ref"] == ""


def test_resolve_github_issue_url(container, indexed_repo):
    container.pipeline.db.execute("UPDATE repos SET url=? WHERE id=?",
                                  ("https://github.com/acme/sample", indexed_repo))
    r = container.resolver.resolve("https://github.com/acme/sample/issues/9")
    assert (r["kind"], r["number"], r["repo_id"]) == ("github_issue", 9, indexed_repo)
    assert r["label"] == "acme/sample#9"


def test_resolve_web_page_ingests_into_knowledge(container, monkeypatch):
    class FakeResp:
        status_code = 200
        headers = {"content-type": "text/html"}
        text = ("<html><head><title>Rate limiting patterns</title></head>"
                "<body><p>Use token buckets.</p></body></html>")

        def raise_for_status(self):
            pass

    monkeypatch.setattr("codeforge.resolver.httpx.get",
                        lambda url, **kw: FakeResp())
    r = container.resolver.resolve("https://medium.com/eng/rate-limiting")
    assert r["kind"] == "doc" and r["origin"] == "url" and r["status"] == "added"
    assert r["label"] == "Rate limiting patterns"
    saved = container.knowledge.get("org", r["ref"])
    assert "token buckets" in saved["content"]
    # repaste refreshes instead of duplicating
    again = container.resolver.resolve("https://medium.com/eng/rate-limiting")
    assert again["ref"] == r["ref"] and again["status"] == "unchanged"


def test_resolve_ticket_urls_and_unresolvable(container):
    r = container.resolver.resolve("https://corp.atlassian.net/browse/ABC-123")
    assert (r["kind"], r["ref"]) == ("ticket", "ABC-123")
    assert container.resolver.resolve("ENG-42")["kind"] == "ticket"
    with pytest.raises(ValueError, match="could not resolve"):
        container.resolver.resolve("!!definitely not a reference!!")


def test_resolve_api_endpoint(client, container):
    entry = container.knowledge.add("team", "Runbook", "restart the pods")
    ok = client.post("/api/resolve", json={"input": entry["id"]})
    assert ok.status_code == 200 and ok.json()["kind"] == "doc"
    assert client.post("/api/resolve", json={"input": "???"}).status_code == 422


# ---------------- workflow-level context on flow definitions ---------------------

def test_flow_context_persists_versions_and_validates(client):
    created = client.post("/api/flows", json={
        "name": "ctx flow",
        "nodes": [_n("start", "start"), _n("end", "end")],
        "edges": [_e("start", "end")],
        "context": [{"kind": "kb_scope", "ref": "org", "priority": 4}]})
    assert created.status_code == 201, created.text
    fid = created.json()["id"]
    assert client.get(f"/api/flows/{fid}").json()["context"][0]["ref"] == "org"

    updated = client.put(f"/api/flows/{fid}", json={"context": []})
    assert updated.json()["context"] == [] and updated.json()["version"] == 2
    rolled = client.post(f"/api/flows/{fid}/rollback", json={"version": 1})
    assert rolled.json()["context"][0]["ref"] == "org"

    bad_kind = client.put(f"/api/flows/{fid}",
                          json={"context": [{"kind": "sql", "ref": "db"}]})
    assert bad_kind.status_code == 422
    no_ref = client.put(f"/api/flows/{fid}", json={"context": [{"kind": "repo"}]})
    assert no_ref.status_code == 422


def test_node_id_flow_is_reserved(client):
    r = client.post("/api/flows", json={
        "name": "bad", "nodes": [_n("start", "start"), _n("flow", "end")],
        "edges": [_e("start", "flow")]})
    assert r.status_code == 422 and "reserved" in r.text


def test_run_carries_flow_context_and_nodes_consume_it(client, container,
                                                       indexed_repo, wait_until):
    doc = container.knowledge.add("org", "House rules",
                                  "Every math_utils function needs a docstring.")
    created = client.post("/api/flows", json={
        "name": "auto context",
        "nodes": [_n("start", "start"),
                  _n("gather", "context_gather",
                     repo_id="{{start.repo_id}}", query="add subtract function"),
                  _n("end", "end", output="{{gather.confidence}}")],
        "edges": [_e("start", "gather"), _e("gather", "end")],
        "context": [{"kind": "doc", "ref": doc["id"], "label": "House rules"},
                    {"kind": "kb_scope", "ref": "org", "enabled": False}]})
    assert created.status_code == 201, created.text
    run = client.post(f"/api/flows/{created.json()['id']}/run",
                      json={"inputs": {"repo_id": indexed_repo}}).json()

    done = wait_until(
        lambda: (r := client.get(f"/api/flow-runs/{run['id']}").json())["status"]
        in ("completed", "failed") and r)
    assert done["status"] == "completed", done.get("error")
    assert done["flow_context"][0]["ref"] == doc["id"]
    # disabled sources are dropped at run start
    assert all(s["ref"] != "org" for s in done["flow_context"])
    consulted = done["context"]["gather"]["sources_consulted"]
    assert {"repo", "doc"} <= {s["kind"] for s in consulted}
    attached = next(s for s in consulted if s["kind"] == "doc")
    assert attached["label"] == "House rules"


def test_parse_context_sources_merges_flow_preset_inline(container):
    preset = container.context_configs.create(
        "p", [{"kind": "kb_scope", "ref": "team", "priority": 2}])
    svc = _services(context_configs=container.context_configs)
    ctx = {"flow": {"context_sources": [
        {"kind": "kb_scope", "ref": "org", "priority": 5},
        {"kind": "kb_scope", "ref": "team", "priority": 1}]}}
    config = {"context_config_id": preset["id"],
              "sources": '[{"kind":"kb_scope","ref":"org","priority":3}]'}
    merged = _parse_context_sources(config, svc, ctx)
    by_ref = {s["ref"]: s for s in merged}
    assert len(merged) == 2
    assert by_ref["org"]["priority"] == 3    # inline overrides flow context
    assert by_ref["team"]["priority"] == 2   # preset overrides flow context


def test_aggregator_doc_kind_is_not_pinned(container, indexed_repo):
    doc = container.knowledge.add("org", "ADR-7", "We use sqlite everywhere.")
    ctx = container.context_aggregator.gather(
        indexed_repo, "storage", sources=[{"kind": "doc", "ref": doc["id"]}])
    hit = next(s for s in ctx.snippets if s["source_kind"] == "doc")
    assert not hit["pinned"] and "sqlite" in hit["text"]
    assert any(s["kind"] == "doc" for s in ctx.sources_consulted)


# ---------------- URL-tolerant connector nodes -----------------------------------

class FakeTracker:
    def __init__(self):
        self.fetched, self.comments = [], []

    def get_issue(self, key):
        self.fetched.append(key)
        return {"key": key, "title": f"story {key}", "description": "do it",
                "status": "Open", "url": f"https://corp.atlassian.net/browse/{key}"}

    def add_comment(self, key, body):
        self.comments.append((key, body))
        return {"id": "1", "key": key}


def test_ticket_nodes_accept_full_issue_urls():
    tracker = FakeTracker()
    svc = _services(get_tracker=lambda: tracker)
    out = EXECUTORS["ticket_fetch"](
        {"key": "https://corp.atlassian.net/browse/ABC-123"}, {}, svc, {})
    assert out["key"] == "ABC-123"
    EXECUTORS["ticket_comment"](
        {"key": "https://linear.app/corp/issue/ENG-9/slug", "comment": "hi"}, {}, svc, {})
    assert tracker.comments == [("ENG-9", "hi")]
    assert tracker.fetched == ["ABC-123"]


class FakeGitHub:
    def get_issue(self, repo_url, number):
        return {"key": f"#{number}", "title": f"issue {number} of {repo_url}",
                "description": "", "status": "open", "url": repo_url}


def test_github_issue_fetch_accepts_pasted_urls(container, indexed_repo):
    container.pipeline.db.execute("UPDATE repos SET url=? WHERE id=?",
                                  ("https://github.com/acme/sample", indexed_repo))
    svc = _services(get_github=lambda: FakeGitHub(),
                    get_repo=container.pipeline.get_repo,
                    resolver=container.resolver)
    # repo_id left empty; the pasted issue URL supplies repo + number
    out = EXECUTORS["github_issue_fetch"](
        {"repo_id": "", "number": "https://github.com/acme/sample/issues/5"},
        {}, svc, {})
    assert out["key"] == "#5" and "acme/sample" in out["title"]
    # an unregistered repo URL still works — issue reads need only the remote
    out = EXECUTORS["github_issue_fetch"](
        {"repo_id": "https://github.com/other/repo", "number": 3}, {}, svc, {})
    assert out["key"] == "#3" and "other/repo" in out["title"]


def test_create_workflow_accepts_ticket_url(client, container, indexed_repo):
    tracker = FakeTracker()
    container.issue_tracker = tracker
    created = client.post("/api/workflows", json={
        "repo_id": indexed_repo, "goal": "implement the story",
        "ticket_key": "https://corp.atlassian.net/browse/ABC-77"})
    assert created.status_code == 201, created.text
    assert tracker.fetched == ["ABC-77"]
    # an explicit goal always wins over the framed one
    assert created.json()["goal"] == "implement the story"


def test_workflow_goal_framed_from_ticket(client, container, indexed_repo):
    container.issue_tracker = FakeTracker()
    created = client.post("/api/workflows", json={
        "repo_id": indexed_repo,
        "ticket_key": "https://corp.atlassian.net/browse/ABC-9"})
    assert created.status_code == 201, created.text
    assert created.json()["goal"] == "ABC-9: story ABC-9"


class FakeGitHubBrowser:
    def get_issue(self, repo_url, number):
        return {"key": f"#{number}", "title": "Login button broken",
                "description": "Clicking login 500s.", "status": "open", "url": repo_url}


def test_workflow_goal_framed_from_github_issue(client, container, indexed_repo):
    container.github_browser = FakeGitHubBrowser()
    created = client.post("/api/workflows", json={
        "repo_id": indexed_repo,
        "ticket_key": "https://github.com/acme/sample/issues/12",
        "instructions": "Prefer a frontend-only fix."})
    assert created.status_code == 201, created.text
    assert created.json()["goal"] == "Fix GitHub issue #12: Login button broken"


def test_workflow_restart(client, container, indexed_repo):
    container.issue_tracker = FakeTracker()
    created = client.post("/api/workflows", json={
        "repo_id": indexed_repo, "ticket_key": "ABC-5"}).json()
    # active workflows must be cancelled before a restart
    assert client.post(f"/api/workflows/{created['id']}/restart").status_code == 409
    client.post(f"/api/workflows/{created['id']}/cancel")
    restarted = client.post(f"/api/workflows/{created['id']}/restart")
    assert restarted.status_code == 201, restarted.text
    nw = restarted.json()
    assert nw["id"] != created["id"]
    assert nw["goal"] == created["goal"] == "ABC-5: story ABC-5"
    assert client.post("/api/workflows/nope/restart").status_code == 404


def test_workflow_instructions_only_and_nothing(client, indexed_repo):
    ok = client.post("/api/workflows", json={
        "repo_id": indexed_repo, "instructions": "Add rate limiting to the API."})
    assert ok.status_code == 201, ok.text
    assert ok.json()["goal"] == "Add rate limiting to the API."
    nothing = client.post("/api/workflows", json={"repo_id": indexed_repo})
    assert nothing.status_code == 422
