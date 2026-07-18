"""list_issues on every issue tracker (Jira/Azure Boards/ServiceNow/Linear) —
listing tickets on a board/project and/or assigned to a person — plus the
chat list_tickets tool that fronts it. Offline: httpx is monkeypatched."""

from __future__ import annotations

import json

import httpx
import pytest

from codeforge.config import Settings
from codeforge.integrations.base import create_issue_tracker


class FakeResponse:
    def __init__(self, payload=None, status_code=200):
        self._payload = payload if payload is not None else {}
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=self)


# ---------------- Jira ------------------------------------------------------

def _jira(tmp_path):
    return create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path, jira_base_url="https://j.example",
        jira_email="a@b.c", jira_api_token="tok"))


def test_jira_list_issues_builds_jql_from_filters(tmp_path, monkeypatch):
    seen = {}

    def fake_post(url, auth=None, json=None, timeout=None):
        seen["url"], seen["json"] = url, json
        return FakeResponse({"issues": [
            {"key": "ABC-1", "fields": {"summary": "Fix login",
             "status": {"name": "In Progress"},
             "assignee": {"displayName": "Alice", "emailAddress": "a@x.com"}}},
        ]})

    monkeypatch.setattr(httpx, "post", fake_post)
    out = _jira(tmp_path).list_issues(project="ABC", assignee="a@x.com", status="In Progress")
    # POST /rest/api/3/search/jql — the retired GET /rest/api/2/search (410
    # Gone as of 2026-07-18) must never be hit again.
    assert seen["url"].endswith("/rest/api/3/search/jql")
    assert seen["json"]["jql"] == (
        'project = "ABC" AND assignee = "a@x.com" AND status = "In Progress" '
        "ORDER BY updated DESC")
    assert out == [{"key": "ABC-1", "title": "Fix login", "status": "In Progress",
                    "url": "https://j.example/browse/ABC-1", "assignee": "Alice"}]


def test_jira_list_issues_no_filters_lists_recent(tmp_path, monkeypatch):
    seen = {}

    def fake_post(url, auth=None, json=None, timeout=None):
        seen["json"] = json
        return FakeResponse({"issues": []})

    monkeypatch.setattr(httpx, "post", fake_post)
    out = _jira(tmp_path).list_issues()
    assert seen["json"]["jql"] == "ORDER BY updated DESC"
    assert out == []


def test_jira_list_issues_never_uses_the_retired_v2_search_endpoint(tmp_path, monkeypatch):
    """Regression: GET /rest/api/2/search now returns 410 Gone on real Jira
    Cloud sites (confirmed live 2026-07-18) — any code path that still
    calls it must fail loudly in tests, not silently in production."""
    def fail_get(url, **kw):
        if "search" in url:
            raise AssertionError(f"must not call the retired v2 search endpoint: {url}")
        return FakeResponse({})
    monkeypatch.setattr(httpx, "get", fail_get)
    monkeypatch.setattr(httpx, "post",
                        lambda url, **kw: FakeResponse({"issues": []}))
    _jira(tmp_path).list_issues()


# ---------------- Azure Boards -----------------------------------------------

def test_azure_boards_list_issues_wiql_then_batch_fetch(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path,
        azure_boards_org_url="https://dev.azure.com/acme",
        azure_boards_project="Web", azure_boards_pat="pat"))

    posted = {}

    def fake_post(url, auth=None, json=None, timeout=None):
        posted["url"], posted["json"] = url, json
        return FakeResponse({"workItems": [{"id": 42}]})

    def fake_get(url, auth=None, params=None, timeout=None):
        assert params["ids"] == "42"
        return FakeResponse({"value": [{"id": 42, "fields": {
            "System.Title": "Fix login", "System.State": "Active",
            "System.AssignedTo": {"displayName": "Bob"}}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", fake_get)
    out = tracker.list_issues(assignee="bob@acme.com")
    assert "[System.TeamProject] = 'Web'" in posted["json"]["query"]
    assert "[System.AssignedTo] = 'bob@acme.com'" in posted["json"]["query"]
    assert out == [{"key": "42", "title": "Fix login", "status": "Active",
                    "url": "https://dev.azure.com/acme/Web/_workitems/edit/42",
                    "assignee": "Bob"}]


def test_azure_boards_list_issues_empty_result_skips_batch_fetch(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path,
        azure_boards_org_url="https://dev.azure.com/acme",
        azure_boards_project="Web", azure_boards_pat="pat"))
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: FakeResponse({"workItems": []}))

    def fail_get(*a, **kw):
        raise AssertionError("should not fetch when there are no ids")
    monkeypatch.setattr(httpx, "get", fail_get)
    assert tracker.list_issues() == []


# ---------------- ServiceNow --------------------------------------------------

def test_servicenow_list_issues_builds_encoded_query(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path,
        servicenow_instance_url="https://acme.service-now.com",
        servicenow_username="u", servicenow_password="p"))
    seen = {}

    def fake_get(url, auth=None, params=None, timeout=None):
        seen["params"] = params
        return FakeResponse({"result": [
            {"number": "INC001", "sys_id": "abc123", "short_description": "Outage",
             "state": "2", "assigned_to": {"display_value": "Carol"}},
        ]})

    monkeypatch.setattr(httpx, "get", fake_get)
    out = tracker.list_issues(assignee="carol", status="in progress")
    assert seen["params"]["sysparm_query"] == "assigned_toLIKEcarol^state=2"
    assert out == [{"key": "INC001", "title": "Outage", "status": "2",
                    "url": "https://acme.service-now.com/nav_to.do?"
                           "uri=incident.do%3Fsys_id%3Dabc123",
                    "assignee": "Carol"}]


def test_servicenow_list_issues_no_filters_omits_query_param(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path,
        servicenow_instance_url="https://acme.service-now.com",
        servicenow_username="u", servicenow_password="p"))
    seen = {}

    def fake_get(url, auth=None, params=None, timeout=None):
        seen["params"] = params
        return FakeResponse({"result": []})

    monkeypatch.setattr(httpx, "get", fake_get)
    tracker.list_issues()
    assert "sysparm_query" not in seen["params"]


# ---------------- Linear -------------------------------------------------------

def test_linear_list_issues_graphql_filter_and_shape(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path, linear_api_key="lin_key"))
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen["json"] = json
        return FakeResponse({"data": {"issues": {"nodes": [
            {"identifier": "ENG-1", "title": "Fix login", "url": "https://linear.app/x/ENG-1",
             "state": {"name": "In Progress"}, "assignee": {"name": "Dana"}},
        ]}}})

    monkeypatch.setattr(httpx, "post", fake_post)
    out = tracker.list_issues(project="ENG", assignee="Dana")
    assert seen["json"]["variables"] == {"project": "ENG", "assignee": "Dana", "status": None}
    assert "team: { key: { eq: $project } }" in seen["json"]["query"]
    assert out == [{"key": "ENG-1", "title": "Fix login", "status": "In Progress",
                    "url": "https://linear.app/x/ENG-1", "assignee": "Dana"}]


def test_linear_list_issues_graphql_error_raises(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path, linear_api_key="lin_key"))
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: FakeResponse(
        {"errors": [{"message": "bad filter"}]}))
    with pytest.raises(ValueError, match="bad filter"):
        tracker.list_issues()


# ---------------- list_boards (discovery) --------------------------------------

def test_jira_list_boards(tmp_path, monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **kw: FakeResponse(
        {"values": [{"key": "ABC", "name": "Acme Backend"},
                    {"key": "ENG", "name": "Engineering"}]}))
    out = _jira(tmp_path).list_boards()
    assert out == [{"key": "ABC", "name": "Acme Backend"},
                   {"key": "ENG", "name": "Engineering"}]


def test_azure_boards_list_boards(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path,
        azure_boards_org_url="https://dev.azure.com/acme",
        azure_boards_project="Web", azure_boards_pat="pat"))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: FakeResponse(
        {"value": [{"name": "Web"}, {"name": "Mobile"}]}))
    assert tracker.list_boards() == [{"key": "Web", "name": "Web"},
                                     {"key": "Mobile", "name": "Mobile"}]


def test_linear_list_boards(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path, linear_api_key="lin_key"))
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: FakeResponse(
        {"data": {"teams": {"nodes": [{"key": "ENG", "name": "Engineering"}]}}}))
    assert tracker.list_boards() == [{"key": "ENG", "name": "Engineering"}]


def test_servicenow_has_no_boards(tmp_path):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path,
        servicenow_instance_url="https://acme.service-now.com",
        servicenow_username="u", servicenow_password="p"))
    with pytest.raises(NotImplementedError):
        tracker.list_boards()


def test_chat_list_boards_tool(container):
    chat = container.chat
    prompt = chat._system_prompt()
    assert "list_boards" not in prompt

    class FakeTracker:
        name = "jira"
        def list_boards(self):
            return [{"key": "ABC", "name": "Acme Backend"}]

    chat.get_tracker = lambda: FakeTracker()
    prompt = chat._system_prompt()
    assert "list_boards" in prompt

    out = json.loads(chat._run_tool(None, {"tool": "list_boards", "args": {}}))
    assert out == [{"key": "ABC", "name": "Acme Backend"}]


def test_chat_list_boards_unsupported_tracker_reports_clearly(container):
    chat = container.chat

    class FakeTracker:
        name = "servicenow"
        def list_boards(self):
            raise NotImplementedError

    chat.get_tracker = lambda: FakeTracker()
    out = chat._run_tool(None, {"tool": "list_boards", "args": {}})
    assert "servicenow has no boards" in out and "list_tickets" in out


def test_chat_list_boards_no_tracker_reports_clearly(container):
    chat = container.chat
    chat.get_tracker = lambda: None
    out = chat._run_tool(None, {"tool": "list_boards", "args": {}})
    assert "no issue tracker configured" in out


# ---------------- chat tool ----------------------------------------------------

def test_chat_list_tickets_only_advertised_when_tracker_configured(container):
    chat = container.chat
    prompt = chat._system_prompt()
    assert "list_tickets" not in prompt

    class FakeTracker:
        pass

    chat.get_tracker = lambda: FakeTracker()
    prompt = chat._system_prompt()
    assert "list_tickets" in prompt


def test_chat_list_tickets_passes_filters_and_is_read_only(container):
    chat = container.chat
    calls = []

    class FakeTracker:
        def list_issues(self, project="", assignee="", status="", limit=30):
            calls.append((project, assignee, status, limit))
            return [{"key": "ABC-1", "title": "t", "status": "Open",
                     "url": "", "assignee": "alice"}]

    chat.get_tracker = lambda: FakeTracker()
    out = json.loads(chat._run_tool(None, {"tool": "list_tickets", "args": {
        "project": "ABC", "assignee": "alice", "limit": 10}}))
    assert calls == [("ABC", "alice", "", 10)]
    assert out[0]["key"] == "ABC-1"
    # no pending action created — this is a read, not a write
    assert chat.list_pending("c1") == []


def test_chat_list_tickets_empty_result_and_no_tracker(container):
    chat = container.chat

    class FakeTracker:
        def list_issues(self, **kw):
            return []

    chat.get_tracker = lambda: FakeTracker()
    assert chat._run_tool(None, {"tool": "list_tickets", "args": {}}) == \
        "no matching tickets found"

    chat.get_tracker = lambda: None
    out = chat._run_tool(None, {"tool": "list_tickets", "args": {}})
    assert "no issue tracker configured" in out
