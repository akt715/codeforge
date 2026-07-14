"""Workflow Studio shape redesign: the unified fetch_resource shape, the
goal-less coding workflow (objective derived from upstream), the provider-
channel notify shape, the merged ticket_update actions, the merged CI shape,
scoped context delivery, and the palette metadata (hidden shapes, advanced
fields, agent capability cards)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from codeforge.flows.nodes import (EXECUTORS, NODE_SPECS, _derive_objective,
                                   describe_node_types)


def _node(nid="n1"):
    return {"id": nid, "type": "x", "label": nid}


# ---------------- palette metadata ---------------------------------------------

def test_palette_hides_merged_shapes_but_keeps_them_executable():
    types = {t["type"]: t for t in describe_node_types()}
    for retired in ("ticket_fetch", "github_issue_fetch", "ticket_comment",
                    "ticket_transition", "ci_wait", "context_gather"):
        assert types[retired]["hidden"] is True, retired
        assert retired in EXECUTORS, retired
    for offered in ("fetch_resource", "ticket_update", "ci_trigger", "notify",
                    "coding_workflow"):
        assert types[offered]["hidden"] is False, offered


def test_coding_workflow_has_no_goal_field_and_consumes_context():
    spec = next(t for t in describe_node_types() if t["type"] == "coding_workflow")
    names = {f["name"] for f in spec["fields"]}
    assert "goal" not in names and "ticket_text" not in names
    assert "instructions" in names
    assert spec["consumes_context"] is True
    # everything except Additional instructions lives under Advanced
    assert all(f["advanced"] for f in spec["fields"] if f["name"] != "instructions")


def test_reliability_knobs_are_advanced_and_selects_carry_options():
    types = {t["type"]: t for t in describe_node_types()}
    fields = {f["name"]: f for f in types["fetch_resource"]["fields"]}
    assert fields["retries"]["advanced"] and fields["retry_delay_s"]["advanced"]
    cond = {f["name"]: f for f in types["condition"]["fields"]}
    assert "equals" in cond["op"]["options"]
    kb = {f["name"]: f for f in types["kb_save"]["fields"]}
    assert kb["scope"]["options"] == ["personal", "team", "org"]


def test_agent_shapes_expose_capability_cards():
    types = {t["type"]: t for t in describe_node_types()}
    card = types["agent.architect"]["agent"]
    assert card["purpose"].startswith("system design")
    assert {t["id"] for t in card["tools"]} == {"repo_map", "search_code",
                                                "read_file", "neighbors",
                                                "kb_search"}
    assert any("Read-only repository" in p for p in card["permissions"])
    assert "TASK:specialist" in card["system_prompt"]
    assert card["prompt_override_name"] == "specialist/architect"
    # kb-tooled roles read the knowledge stores; code-only roles are stateless
    assert "knowledge" in types["agent.devops"]["agent"]["memory"]
    assert "Stateless" in types["agent.reviewer"]["agent"]["memory"]


def test_ticket_update_show_when_gates_fields():
    spec = next(t for t in describe_node_types() if t["type"] == "ticket_update")
    by_name = {f["name"]: f for f in spec["fields"]}
    assert by_name["comment"]["show_when"] == {"action": "comment"}
    assert by_name["fields"]["show_when"] == {"action": "edit_fields"}
    assert by_name["transition"]["show_when"] == {"action": "change_status"}


# ---------------- coding workflow objective derivation --------------------------

def test_derive_objective_prefers_explicit_config():
    goal, ticket = _derive_objective({"goal": "explicit", "ticket_text": "t"}, {})
    assert (goal, ticket) == ("explicit", "t")


def test_derive_objective_from_upstream_fetched_resource():
    ctx = {"start": {}, "issue": {
        "resource": "issue", "key": "#42", "title": "Fix the divider",
        "description": "It divides by zero.", "instructions": "be careful"}}
    goal, ticket = _derive_objective({}, ctx)
    assert goal == "Resolve #42: Fix the divider"
    assert "It divides by zero." in ticket and "be careful" in ticket


def test_derive_objective_latest_resource_wins_and_repo_is_skipped():
    ctx = {"first": {"key": "A-1", "title": "old", "description": "d1"},
           "repo": {"resource": "repo", "title": "acme/demo", "description": ""},
           "second": {"key": "A-2", "title": "new", "description": "d2"}}
    goal, _ = _derive_objective({}, ctx)
    assert goal == "Resolve A-2: new"


def test_derive_objective_falls_back_to_run_input_then_instructions():
    goal, _ = _derive_objective({}, {"start": {"goal": "from input"}})
    assert goal == "from input"
    goal, ticket = _derive_objective({"instructions": "just do X"}, {"start": {}})
    assert goal == "just do X" and ticket == ""
    # instructions ride along as extra guidance when a goal exists
    _, ticket = _derive_objective({"instructions": "carefully"},
                                  {"start": {"goal": "g"}})
    assert "carefully" in ticket


def test_derive_objective_errors_without_any_signal():
    with pytest.raises(ValueError, match="no objective"):
        _derive_objective({}, {"start": {}})


# ---------------- fetch_resource auto-detection ---------------------------------

class _FakeGH:
    def get_issue(self, repo_url, number):
        return {"key": f"#{number}", "title": "Bug", "description": "body",
                "status": "open", "url": f"{repo_url}/issues/{number}"}

    def get_pull_request(self, repo_url, number):
        return {"key": f"#{number}", "title": "PR title", "description": "pr body",
                "status": "open", "url": f"{repo_url}/pull/{number}",
                "head": "fix", "base": "main", "draft": False, "merged": False,
                "author": "ada"}


def _fetch_svc(**over):
    repo = {"id": "r1", "name": "acme/demo", "url": "https://github.com/acme/demo"}
    base = dict(
        get_github=lambda: _FakeGH(),
        get_tracker=lambda: SimpleNamespace(get_issue=lambda key: {
            "key": key, "title": "Story", "description": "desc", "status": "To Do",
            "url": f"https://jira.local/browse/{key}"}),
        resolver=SimpleNamespace(repo_reference=lambda ref: repo,
                                 find_repo=lambda ref: repo),
        get_repo=lambda ref: repo)
    base.update(over)
    return SimpleNamespace(**base)


def test_fetch_resource_detects_github_issue_and_pr():
    fetch = EXECUTORS["fetch_resource"]
    issue = fetch({"url": "https://github.com/acme/demo/issues/7"}, {}, _fetch_svc(), _node())
    assert issue["resource"] == "issue" and issue["key"] == "#7"
    pr = fetch({"url": "https://github.com/acme/demo/pull/9",
                "instructions": "review the API"}, {}, _fetch_svc(), _node())
    assert pr["resource"] == "pr" and pr["head"] == "fix"
    assert pr["instructions"] == "review the API"


def test_fetch_resource_detects_ticket_and_repo():
    fetch = EXECUTORS["fetch_resource"]
    ticket = fetch({"url": "ABC-123"}, {}, _fetch_svc(), _node())
    assert ticket["resource"] == "ticket" and ticket["title"] == "Story"
    ticket2 = fetch({"url": "https://acme.atlassian.net/browse/ABC-9"}, {},
                    _fetch_svc(), _node())
    assert ticket2["resource"] == "ticket" and ticket2["key"] == "ABC-9"
    repo = fetch({"url": "https://github.com/acme/demo"}, {}, _fetch_svc(), _node())
    assert repo["resource"] == "repo" and repo["repo_id"] == "r1"


def test_fetch_resource_rejects_undetectable_input():
    with pytest.raises(ValueError, match="could not detect"):
        EXECUTORS["fetch_resource"]({"url": "what is this"}, {}, _fetch_svc(), _node())


# ---------------- notify channels ------------------------------------------------

class _Notifier:
    def __init__(self, name):
        self.name = name
        self.sent = []

    def notify(self, title, message, url=""):
        self.sent.append((title, message, url))
        return True


def test_notify_routes_to_selected_channel_only():
    slack, teams = _Notifier("slack"), _Notifier("teams")
    svc = SimpleNamespace(get_notifiers=lambda: [slack, teams])
    out = EXECUTORS["notify"]({"channel": "teams", "message": "hi"}, {}, svc, _node())
    assert out["notifiers"] == ["teams"] and not slack.sent


def test_notify_title_defaults_to_first_message_line():
    slack = _Notifier("slack")
    svc = SimpleNamespace(get_notifiers=lambda: [slack])
    EXECUTORS["notify"]({"message": "PR ready\ndetails follow"}, {}, svc, _node())
    assert slack.sent[0][0] == "PR ready"


def test_notify_unconfigured_channel_is_a_clear_error():
    svc = SimpleNamespace(get_notifiers=lambda: [_Notifier("slack")])
    with pytest.raises(RuntimeError, match="not configured"):
        EXECUTORS["notify"]({"channel": "email", "message": "x"}, {}, svc, _node())


# ---------------- merged ticket_update -------------------------------------------

class _Tracker:
    def __init__(self):
        self.calls = []

    def add_comment(self, key, body):
        self.calls.append(("comment", key, body))

    def update_issue(self, key, fields):
        self.calls.append(("update", key, fields))
        return {"key": key, **fields}

    def transition_issue(self, key, transition, comment=""):
        self.calls.append(("transition", key, transition, comment))
        return {"key": key, "status": transition}


def test_ticket_update_dispatches_on_action():
    tr = _Tracker()
    svc = SimpleNamespace(get_tracker=lambda: tr)
    upd = EXECUTORS["ticket_update"]
    upd({"key": "A-1", "action": "comment", "comment": "hello"}, {}, svc, _node())
    upd({"key": "A-1", "action": "edit_fields", "fields": '{"title": "t"}'}, {}, svc, _node())
    upd({"key": "A-1", "action": "change_status", "transition": "Done",
         "status_note": "shipped"}, {}, svc, _node())
    assert [c[0] for c in tr.calls] == ["comment", "update", "transition"]
    assert tr.calls[2][3] == "shipped"


def test_ticket_update_infers_action_for_legacy_configs():
    tr = _Tracker()
    svc = SimpleNamespace(get_tracker=lambda: tr)
    EXECUTORS["ticket_update"]({"key": "A-1", "fields": '{"title": "t"}'}, {},
                               svc, _node())
    assert tr.calls[0][0] == "update"


# ---------------- merged CI shape -------------------------------------------------

class _CI:
    def __init__(self):
        self.polls = 0

    def trigger(self, pipeline, ref="", inputs=None, repo_url=""):
        return {"run_id": "77", "status": "queued", "url": "http://ci/77"}

    def run_status(self, run_id, repo_url=""):
        self.polls += 1
        if self.polls < 2:
            return {"run_id": run_id, "status": "in_progress", "result": ""}
        return {"run_id": run_id, "status": "completed", "result": "success"}


def test_ci_trigger_waits_for_completion_by_default():
    svc = SimpleNamespace(get_cicd=lambda: _CI(), resolver=None, get_repo=None)
    out = EXECUTORS["ci_trigger"]({"pipeline": "ci.yml"}, {}, svc, _node())
    assert out["result"] == "success"


def test_ci_trigger_returns_immediately_when_wait_off():
    svc = SimpleNamespace(get_cicd=lambda: _CI(), resolver=None, get_repo=None)
    out = EXECUTORS["ci_trigger"]({"pipeline": "ci.yml", "wait": False}, {},
                                  svc, _node())
    assert out == {"run_id": "77", "status": "queued", "url": "http://ci/77"}


# ---------------- scoped context delivery ----------------------------------------

def test_engine_delivers_full_context_only_to_consuming_shapes():
    from codeforge.flows.engine import FlowRunner
    sources = [{"kind": "repo", "ref": "r1"}, {"kind": "kb_scope", "ref": "org"},
               {"kind": "note", "ref": "n1"}]
    run = {"context": {"flow": {"context_sources": sources}, "start": {}}}
    consumer = NODE_SPECS["coding_workflow"]
    other = NODE_SPECS["notify"]
    full = FlowRunner._node_context(None, run, consumer)
    assert full["flow"]["context_sources"] == sources
    scoped = FlowRunner._node_context(None, run, other)
    assert scoped["flow"]["context_sources"] == [{"kind": "repo", "ref": "r1"}]
    # the stored run document is never mutated
    assert run["context"]["flow"]["context_sources"] == sources
