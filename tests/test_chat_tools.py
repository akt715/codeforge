"""Agent Chat's connector tool loop: GitHub / Jira-Linear / Confluence-Notion
access from the chat conversation, gated by whichever connectors are actually
configured (and allowed by org policy) — same access flow nodes already had,
now available conversationally without needing a flow."""

from __future__ import annotations

import json

import pytest

from codeforge.llm.base import LLMProvider


class _CodexLikeToolProvider(LLMProvider):
    """Codex bridge shape: prose plus fenced JSON arrives as stream chunks."""

    name = "codex"
    model = "codex"

    def __init__(self, replies: list[str]):
        self.replies = iter(replies)
        self.requests: list[list[dict]] = []

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        return next(self.replies)

    def stream(self, system, messages, max_tokens=4096, temperature=0.2,
              conversation_id: str = ""):
        self.requests.append(messages)
        reply = next(self.replies)
        for i in range(0, len(reply), 24):
            yield reply[i:i + 24]


def test_system_prompt_only_advertises_configured_connectors(container):
    chat = container.chat
    # nothing configured by default in tests
    assert "github_issues" not in chat._system_prompt()
    assert "ticket_fetch" not in chat._system_prompt()
    assert "confluence_search" not in chat._system_prompt()

    class FakeGitHub:
        name = "github"

        def list_issues(self, *a, **kw):
            return []

    chat.get_github = lambda: FakeGitHub()
    prompt = chat._system_prompt()
    assert "github_issues" in prompt and "github_issue:" in prompt and "github_prs" in prompt
    assert "ticket_fetch" not in prompt


def test_github_tools_resolve_repo_and_call_provider(container, indexed_repo):
    chat = container.chat
    container.db.execute("UPDATE repos SET url=? WHERE id=?",
                         ("https://github.com/acme/demo.git", indexed_repo))

    calls = []

    class FakeGitHub:
        def list_issues(self, url, state="open", labels="", limit=20):
            calls.append(("list_issues", url, state))
            return [{"number": 7, "title": "bug"}]

        def get_issue(self, url, number):
            calls.append(("get_issue", url, number))
            return {"number": number, "title": "bug", "description": "d"}

        def list_pull_requests(self, url, state="open", limit=20):
            calls.append(("list_pull_requests", url, state))
            return [{"number": 3, "title": "pr"}]

    chat.get_github = lambda: FakeGitHub()

    # repo resolves from an explicit args.repo (id, name, or URL) — the
    # conversation need not have a repo attached at all
    out = chat._run_tool(None, {"tool": "github_issues",
                                "args": {"repo": indexed_repo, "state": "open"}})
    assert json.loads(out) == [{"number": 7, "title": "bug"}]

    out = chat._run_tool(None, {"tool": "github_issue",
                                "args": {"repo": indexed_repo, "number": 7}})
    assert json.loads(out)["title"] == "bug"

    out = chat._run_tool(None, {"tool": "github_prs",
                                "args": {"repo": indexed_repo}})
    assert json.loads(out) == [{"number": 3, "title": "pr"}]

    # repo also falls back to the conversation's own repo when args.repo is absent
    out = chat._run_tool(indexed_repo, {"tool": "github_issues", "args": {}})
    assert json.loads(out) == [{"number": 7, "title": "bug"}]

    assert all(u == "https://github.com/acme/demo.git" for _, u, *_ in calls)


def test_github_tool_without_configured_connector_reports_clearly(container, indexed_repo):
    chat = container.chat
    container.db.execute("UPDATE repos SET url=? WHERE id=?",
                         ("https://github.com/acme/demo.git", indexed_repo))
    chat.get_github = lambda: None
    out = chat._run_tool(indexed_repo, {"tool": "github_issues", "args": {}})
    assert "not configured" in out or "is not configured" in out


def test_connector_status_tool_reports_live_catalog(container):
    """The connector_status meta-tool always runs — no getter gates it — and
    reflects the SAME catalog GET /api/connectors returns, so the model can
    actively re-check "is Jira connected" instead of only inferring it from
    whether ticket_fetch happens to be in its own tool list this turn."""
    chat = container.chat
    out = json.loads(chat._run_tool(None, {"tool": "connector_status", "args": {}}))
    by_id = {c["id"]: c for c in out}
    assert "jira" in by_id and "github" in by_id and "slack" in by_id
    assert by_id["jira"]["configured"] is False
    assert set(by_id["jira"]) == {"id", "kind", "title", "configured",
                                  "active", "disabled_by_policy"}

    container.reconfigure_connectors(jira_base_url="https://acme.atlassian.net",
                                     jira_email="me@acme.com", jira_api_token="tok")
    out = json.loads(chat._run_tool(None, {"tool": "connector_status", "args": {}}))
    by_id = {c["id"]: c for c in out}
    assert by_id["jira"]["configured"] is True and by_id["jira"]["active"] is True


def test_ticket_fetch_tool_uses_issue_tracker(container):
    chat = container.chat

    class FakeTracker:
        def get_issue(self, key):
            assert key == "ABC-123"
            return {"key": key, "title": "Fix the thing"}

    chat.get_tracker = lambda: FakeTracker()
    out = chat._run_tool(None, {"tool": "ticket_fetch", "args": {"key": "ABC-123"}})
    assert json.loads(out)["title"] == "Fix the thing"

    chat.get_tracker = lambda: None
    out = chat._run_tool(None, {"tool": "ticket_fetch", "args": {"key": "ABC-123"}})
    assert "no issue tracker configured" in out


def test_confluence_search_tool_searches_fetched_pages(container):
    chat = container.chat

    class FakeConfluence:
        def fetch(self, limit=50, **kw):
            return [{"title": "Deploy runbook", "content": "Restart the service via systemctl",
                     "url": "https://wiki/deploy"},
                    {"title": "Onboarding", "content": "Welcome to the team", "url": ""}]

    chat.get_doc_connectors = lambda: [FakeConfluence()]
    out = chat._run_tool(None, {"tool": "confluence_search", "args": {"query": "restart"}})
    hits = json.loads(out)
    assert len(hits) == 1 and hits[0]["title"] == "Deploy runbook"

    out = chat._run_tool(None, {"tool": "confluence_search", "args": {"query": "nothing-matches"}})
    assert out == "no matching pages found"

    chat.get_doc_connectors = lambda: []
    out = chat._run_tool(None, {"tool": "confluence_search", "args": {"query": "x"}})
    assert "no document connector configured" in out


def test_resolve_repo_requires_a_repo(container):
    chat = container.chat
    with pytest.raises(ValueError, match="no repository"):
        chat._resolve_repo({}, None)


def test_container_wires_policy_gated_connectors_into_chat(container):
    """Regression: chat must see the SAME policy-filtered connectors as the
    flow engine (disabling a connector in org policy must also hide it from
    chat), not a raw unfiltered reference."""
    assert container.chat.get_github() is container._allowed(container.github_browser)
    assert container.chat.get_tracker() is container._allowed(container.issue_tracker)


# ---------------- flow authoring from chat ------------------------------------

def test_system_prompt_always_advertises_flow_tools(container):
    prompt = container.chat._system_prompt()
    for tool in ("list_node_types", "propose_flow", "update_flow", "run_flow"):
        assert tool in prompt
    # create_flow is no longer advertised — the model proposes, it never saves
    assert "create_flow" not in prompt


def test_codex_workflow_turn_gets_catalog_and_recovers_fenced_tool_call(container):
    """Regression for Codex claiming the catalog was unavailable in chat."""
    provider = _CodexLikeToolProvider([
        "I will create it.\n```json\n"
        '{"tool":"propose_flow","args":{"name":"Security and performance",'
        '"description":"checks both concerns","nodes":['
        '{"id":"security","type":"agent.security","config":'
        '{"subject":"Review the attached repository for security risks"}},'
        '{"id":"performance","type":"agent.performance","config":'
        '{"subject":"Review the attached repository for performance risks"}}],'
        '"edges":[{"source":"security","target":"performance"}]}}\n```',
        "I proposed the workflow. Save it in Studio when ready.",
    ])
    container.chat.llm = provider
    cid = container.chat.create(None, "workflow")['id']

    reply = "".join(container.chat.send_stream(
        cid, "Create a workflow for security and performance testing."))

    assert reply == "I proposed the workflow. Save it in Studio when ready."
    assert len(provider.requests) == 2
    first_prompt = provider.requests[0][-1]["content"]
    assert "WORKFLOW STEP CATALOG (already retrieved by CodeForge" in first_prompt
    assert '"type":"agent.security"' in first_prompt
    assert '"type":"agent.performance"' in first_prompt
    drafts = container.chat.list_drafts(cid)
    assert len(drafts) == 1
    assert drafts[0]["payload"]["name"] == "Security and performance"


def test_chat_proposes_saves_configures_and_runs_a_flow(container):
    chat = container.chat

    out = json.loads(chat._run_tool(None, {"tool": "list_node_types", "args": {}}))
    types = {t["type"] for t in out["node_types"]}
    assert {"start", "end", "transform", "approval"} <= types
    assert all(not t.get("hidden") for t in out["node_types"])

    # propose: no start/end/positions supplied — normalized server-side, and it
    # does NOT persist to the FlowStore
    out = chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "Greeting", "description": "says hello",
        "nodes": [{"id": "greet", "type": "transform",
                   "config": {"template": "hello {{start.who}}"}}],
        "edges": [],
    }}, conversation_id="convo1")
    proposed = json.loads(out)
    assert proposed["proposed"] and "greet" in proposed["nodes"]
    assert proposed["required_inputs"] == ["who"]
    assert container.flows.list() == []  # nothing persisted yet

    # the proposal announced a card carrying the full graph
    proposed_evt = [e for e in container.bus.recent("chat.flow_action", limit=50)
                    if e.get("action") == "proposed"][-1]
    assert proposed_evt["draft_id"] == proposed["draft_id"]
    assert [n["type"] for n in proposed_evt["nodes"]] == ["start", "transform", "end"]
    assert "greet" in {n["id"] for n in proposed_evt["nodes"]}
    assert proposed_evt["required_inputs"] == ["who"]

    # user approves in the card -> the flow now exists in the Studio
    flow = chat.save_draft("convo1", proposed["draft_id"])
    assert [n["type"] for n in flow["nodes"]] == ["start", "transform", "end"]
    assert container.flows.get(flow["id"])["name"] == "Greeting"

    # configure: merge one node's config without resending the graph
    out = chat._run_tool(None, {"tool": "update_flow", "args": {
        "flow_id": flow["id"],
        "node_config": {"greet": {"template": "hi {{start.who}}"}},
    }}, conversation_id="convo1")
    assert json.loads(out)["version"] == 2
    reread = container.flows.get(flow["id"])
    greet = next(n for n in reread["nodes"] if n["id"] == "greet")
    assert greet["config"]["template"] == "hi {{start.who}}"

    # unknown node id is a readable tool error, not a crash
    out = chat._run_tool(None, {"tool": "update_flow", "args": {
        "flow_id": flow["id"], "node_config": {"nope": {"a": 1}}}})
    assert out.startswith("error:") and "nope" in out

    # run it
    out = chat._run_tool(None, {"tool": "run_flow", "args": {
        "flow_id": flow["id"], "inputs": {"who": "world"},
    }}, conversation_id="convo1")
    started = json.loads(out)
    assert started["started"]
    run = container.flow_runs.get(started["run_id"])
    assert run["flow_id"] == flow["id"]

    # every step was announced for the chat UI's workflow cards
    actions = [e["action"] for e in container.bus.recent("chat.flow_action", limit=50)
               if e.get("conversation_id") == "convo1"]
    assert actions == ["proposed", "created", "updated", "run_started"]


def test_create_flow_in_chat_aliases_to_propose(container):
    """create_flow must never persist from chat — it is gated to propose_flow
    so the model can't silently create a Studio workflow."""
    chat = container.chat
    out = chat._run_tool(None, {"tool": "create_flow", "args": {
        "name": "Sneaky", "nodes": [{"id": "t", "type": "transform"}],
        "edges": [],
    }}, conversation_id="c-alias")
    result = json.loads(out)
    assert result["proposed"] and "created" not in result
    assert container.flows.list() == []  # nothing persisted


def test_chat_flow_tool_errors_surface_to_the_model(container):
    chat = container.chat
    out = chat._run_tool(None, {"tool": "get_flow", "args": {"flow_id": "missing"}})
    assert "tool error" in out or "not found" in out
    # invalid graphs come back as errors the model can correct
    out = chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "Bad", "nodes": [{"id": "a", "type": "not_a_type"}], "edges": []}})
    assert "tool error" in out and "not_a_type" in out
