"""Part 2: connector WRITE actions from chat — github_comment,
github_create_issue, ticket_comment, ticket_transition, confluence_publish,
trigger_ci. Every write tool call only STAGES a pending action
(kind="connector_write"); nothing touches GitHub/Jira/Confluence/CI until the
user approves the card via POST .../pending/{id}/approve (or the
/writes/... alias)."""

from __future__ import annotations

import json

import pytest


# ---------------- advertised only when configured -------------------------------

def test_write_tools_only_advertised_when_connector_configured(container):
    chat = container.chat
    prompt = chat._system_prompt()
    assert "github_comment" not in prompt
    assert "ticket_comment" not in prompt
    assert "confluence_publish" not in prompt

    class FakeGitHub:
        name = "github"

    chat.get_github = lambda: FakeGitHub()
    prompt = chat._system_prompt()
    assert "github_comment" in prompt and "github_create_issue" in prompt

    class FakeTracker:
        pass

    chat.get_tracker = lambda: FakeTracker()
    prompt = chat._system_prompt()
    assert "ticket_comment" in prompt and "ticket_transition" in prompt

    class FakeConfluence:
        name = "confluence"

    chat.get_doc_connectors = lambda: [FakeConfluence()]
    prompt = chat._system_prompt()
    assert "confluence_publish" in prompt


def test_confluence_publish_not_advertised_for_notion_only(container):
    """Regression: confluence_publish used to be gated on 'any doc connector
    configured', which includes Notion — but Notion has no publish support
    (search/read only), so a Notion-only setup advertised a write it could
    never execute, then failed at approval time with a confusing error."""
    chat = container.chat

    class FakeNotion:
        name = "notion"

    chat.get_doc_connectors = lambda: [FakeNotion()]
    prompt = chat._system_prompt()
    assert "confluence_search" in prompt      # Notion covers search
    assert "confluence_publish" not in prompt  # but not publish

    out = chat._run_tool(None, {"tool": "confluence_publish",
                                "args": {"title": "t", "body": "b"}})
    assert "Confluence is not configured" in out and "Notion" in out


def test_trigger_ci_only_advertised_when_cicd_configured(container):
    chat = container.chat
    prompt = chat._system_prompt()
    assert "trigger_ci" not in prompt and "ci_status" not in prompt

    class FakeCICD:
        pass

    chat.get_cicd = lambda: FakeCICD()
    prompt = chat._system_prompt()
    assert "trigger_ci" in prompt and "ci_status" in prompt


# ---------------- staging never executes -----------------------------------------

def test_github_comment_tool_stages_and_never_executes(container, indexed_repo):
    chat = container.chat
    container.db.execute("UPDATE repos SET url=? WHERE id=?",
                         ("https://github.com/acme/demo.git", indexed_repo))
    cid = chat.create(indexed_repo, "t")["id"]

    calls = []

    class FakeGitHub:
        def comment_on_issue(self, url, number, body):
            calls.append(("comment_on_issue", url, number, body))
            return {"url": "https://github.com/acme/demo/issues/7#comment", "number": number}

    chat.get_github = lambda: FakeGitHub()
    out = json.loads(chat._run_tool(indexed_repo, {"tool": "github_comment",
                                                    "args": {"number": 7, "body": "hi"}},
                                     conversation_id=cid))
    assert out["proposed"] and "pending_id" in out
    assert calls == []  # never executed

    pending = chat.list_pending(cid)
    assert len(pending) == 1
    assert pending[0]["kind"] == "connector_write"
    assert pending[0]["payload"]["tool"] == "github_comment"
    assert "hi" in pending[0]["payload"]["preview"]

    proposed = [e for e in container.bus.recent("chat.flow_action", limit=50)
                if e.get("action") == "write_proposed"]
    assert proposed and proposed[-1]["pending_id"] == out["pending_id"]
    assert proposed[-1]["tool"] == "github_comment" and proposed[-1]["connector"] == "github"


def test_github_create_issue_tool_stages_with_labels_preview(container, indexed_repo):
    chat = container.chat
    container.db.execute("UPDATE repos SET url=? WHERE id=?",
                         ("https://github.com/acme/demo.git", indexed_repo))
    chat.get_github = lambda: object()  # never called for staging
    out = json.loads(chat._run_tool(indexed_repo, {"tool": "github_create_issue", "args": {
        "title": "Bug found", "body": "steps to repro", "labels": ["bug", "p1"]}},
        conversation_id="c1"))
    assert out["proposed"]
    assert "bug" in out["preview"] and "Bug found" in out["preview"]


def test_trigger_ci_stages_and_never_executes(container):
    chat = container.chat

    class FakeCICD:
        def trigger(self, pipeline, ref="", inputs=None, repo_url=""):
            raise AssertionError("staging must never call trigger()")

    chat.get_cicd = lambda: FakeCICD()
    out = json.loads(chat._run_tool(None, {"tool": "trigger_ci", "args": {
        "pipeline": "ci.yml", "ref": "main"}}, conversation_id="c1"))
    assert out["proposed"]
    assert "ci.yml" in out["preview"] and "main" in out["preview"]

    pending = chat.list_pending("c1")
    assert pending[0]["kind"] == "connector_write"
    assert pending[0]["payload"]["tool"] == "trigger_ci"


def test_trigger_ci_approve_executes_and_returns_run_id(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]
    calls = []

    class FakeCICD:
        def trigger(self, pipeline, ref="", inputs=None, repo_url=""):
            calls.append((pipeline, ref, inputs, repo_url))
            return {"run_id": "42", "url": "https://ci.example/runs/42", "status": "queued"}

    chat.get_cicd = lambda: FakeCICD()
    out = json.loads(chat._run_tool(None, {"tool": "trigger_ci",
                                            "args": {"pipeline": "ci.yml"}},
                                     conversation_id=cid))
    pending_id = out["pending_id"]
    assert calls == []

    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 200, r.text
    assert calls == [("ci.yml", "", {}, "")]
    assert r.json()["outcome"]["run_id"] == "42"


def test_ci_status_is_read_only_and_runs_immediately_no_staging(container):
    """Unlike trigger_ci, ci_status is a read (like ticket_fetch/github_issues)
    — it must NOT go through the propose/approve flow."""
    chat = container.chat

    class FakeCICD:
        def run_status(self, run_id, repo_url=""):
            return {"run_id": run_id, "status": "completed", "url": "",
                    "result": "success"}

    chat.get_cicd = lambda: FakeCICD()
    out = json.loads(chat._run_tool(None, {"tool": "ci_status", "args": {"run_id": "42"}}))
    assert out == {"run_id": "42", "status": "completed", "url": "", "result": "success"}
    assert "trigger_ci" not in str(out)  # sanity: this is the direct result, not a staging envelope
    assert chat.list_pending("c1") == []


def test_ci_tools_without_configured_connector_report_clearly(container):
    chat = container.chat
    chat.get_cicd = lambda: None
    out = chat._run_tool(None, {"tool": "ci_status", "args": {"run_id": "1"}})
    assert "no CI/CD provider configured" in out
    out = chat._run_tool(None, {"tool": "trigger_ci", "args": {"pipeline": "ci.yml"}},
                         conversation_id="c1")
    assert "no CI/CD provider configured" in out


def test_send_notification_only_advertised_when_notifier_configured(container):
    chat = container.chat
    prompt = chat._system_prompt()
    assert "send_notification" not in prompt

    class FakeSlack:
        name = "slack"

    chat.get_notifiers = lambda: [FakeSlack()]
    prompt = chat._system_prompt()
    assert "send_notification" in prompt


def test_send_notification_stages_and_never_executes(container):
    chat = container.chat

    class FakeSlack:
        name = "slack"
        def notify(self, title, message, url=""):
            raise AssertionError("staging must never call notify()")

    chat.get_notifiers = lambda: [FakeSlack()]
    out = json.loads(chat._run_tool(None, {"tool": "send_notification", "args": {
        "title": "Heads up", "message": "deploy starting"}}, conversation_id="c1"))
    assert out["proposed"]
    assert "Heads up" in out["preview"] and "slack" in out["preview"]
    pending = chat.list_pending("c1")
    assert pending[0]["payload"]["tool"] == "send_notification"


def test_send_notification_approve_sends_to_all_connected_channels(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]
    sent = []

    class FakeSlack:
        name = "slack"
        def notify(self, title, message, url=""):
            sent.append(("slack", title, message))
            return True

    class FakeEmail:
        name = "email"
        def notify(self, title, message, url=""):
            sent.append(("email", title, message))
            return True

    chat.get_notifiers = lambda: [FakeSlack(), FakeEmail()]
    out = json.loads(chat._run_tool(None, {"tool": "send_notification", "args": {
        "title": "Heads up", "message": "deploy starting"}}, conversation_id=cid))
    pending_id = out["pending_id"]
    assert sent == []

    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 200, r.text
    assert sorted(sent) == [("email", "Heads up", "deploy starting"),
                           ("slack", "Heads up", "deploy starting")]
    assert r.json()["outcome"]["sent"] == {"slack": True, "email": True}


def test_send_notification_targets_one_channel_by_name(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]
    sent = []

    class FakeSlack:
        name = "slack"
        def notify(self, title, message, url=""):
            sent.append("slack")
            return True

    class FakeEmail:
        name = "email"
        def notify(self, title, message, url=""):
            sent.append("email")
            return True

    chat.get_notifiers = lambda: [FakeSlack(), FakeEmail()]
    out = json.loads(chat._run_tool(None, {"tool": "send_notification", "args": {
        "title": "t", "message": "m", "channel": "email"}}, conversation_id=cid))
    assert "email" in out["preview"] and "slack" not in out["preview"]
    client.post(f"/api/conversations/{cid}/pending/{out['pending_id']}/approve")
    assert sent == ["email"]


def test_send_notification_preview_states_real_email_recipients(container):
    """Regression (caught on video, take 4 of the demo): the preview said
    only 'Notify email:' with no destination, so the model narrated a
    recipient itself — and hallucinated a plausible-looking WRONG address.
    The preview must state each channel's real destination so the card and
    the model's own narration are grounded in config, not guesses."""
    chat = container.chat

    class FakeEmail:
        name = "email"
        recipients = ["me@outlook.com"]

    class FakeSlack:
        name = "slack"   # webhook — no recipients attribute to show

    chat.get_notifiers = lambda: [FakeEmail(), FakeSlack()]
    out = json.loads(chat._run_tool(None, {"tool": "send_notification", "args": {
        "title": "t", "message": "m", "channel": "email"}}, conversation_id="c1"))
    assert "email → me@outlook.com" in out["preview"]

    out = json.loads(chat._run_tool(None, {"tool": "send_notification", "args": {
        "title": "t", "message": "m"}}, conversation_id="c1"))
    assert "email → me@outlook.com" in out["preview"] and "slack" in out["preview"]


def test_send_notification_unknown_channel_reports_available_ones(container):
    chat = container.chat

    class FakeSlack:
        name = "slack"

    chat.get_notifiers = lambda: [FakeSlack()]
    out = chat._run_tool(None, {"tool": "send_notification", "args": {
        "title": "t", "message": "m", "channel": "teams"}})
    assert "'teams' is not connected" in out and "slack" in out


def test_send_notification_without_configured_channel_reports_clearly(container):
    chat = container.chat
    chat.get_notifiers = lambda: []
    out = chat._run_tool(None, {"tool": "send_notification",
                                "args": {"title": "t", "message": "m"}})
    assert "no notification channel configured" in out


def test_write_tool_without_configured_connector_reports_clearly(container):
    chat = container.chat
    chat.get_github = lambda: None
    out = chat._run_tool(None, {"tool": "github_comment",
                                "args": {"repo": "https://github.com/acme/demo",
                                        "number": 1, "body": "hi"}})
    assert "not configured" in out

    chat.get_tracker = lambda: None
    out = chat._run_tool(None, {"tool": "ticket_comment", "args": {"key": "X-1", "body": "hi"}})
    assert "no issue tracker configured" in out

    chat.get_confluence = lambda: None
    out = chat._run_tool(None, {"tool": "confluence_publish",
                                "args": {"title": "t", "body": "b", "space": "ENG"}})
    assert "Confluence is not configured" in out


# ---------------- approve executes exactly the staged args ----------------------

def test_approve_executes_exactly_the_staged_ticket_comment(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]

    calls = []

    class FakeTracker:
        def add_comment(self, key, body):
            calls.append((key, body))
            return {"id": "c1", "key": key}

    chat.get_tracker = lambda: FakeTracker()
    out = json.loads(chat._run_tool(None, {"tool": "ticket_comment",
                                            "args": {"key": "ABC-1", "body": "status update"}},
                                     conversation_id=cid))
    pending_id = out["pending_id"]
    assert calls == []

    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 200, r.text
    assert calls == [("ABC-1", "status update")]
    assert r.json()["outcome"] == {"id": "c1", "key": "ABC-1"}

    # marked saved; a write_executed event fired
    assert chat.list_pending(cid) == []
    executed = [e for e in container.bus.recent("chat.flow_action", limit=50)
               if e.get("action") == "write_executed"]
    assert executed and executed[-1]["pending_id"] == pending_id


def test_writes_alias_endpoints_behave_like_pending_family(container, client):
    """The /writes/... names from the Part-2 spec are thin aliases for the
    general /pending/... family — same behavior, either URL works."""
    chat = container.chat
    cid = chat.create(None, "t")["id"]

    class FakeTracker:
        def transition_issue(self, key, transition):
            return {"key": key, "transition": transition}

    chat.get_tracker = lambda: FakeTracker()
    out = json.loads(chat._run_tool(None, {"tool": "ticket_transition",
                                            "args": {"key": "ABC-2", "to": "Done"}},
                                     conversation_id=cid))
    pending_id = out["pending_id"]

    listed = client.get(f"/api/conversations/{cid}/writes").json()
    assert len(listed) == 1 and listed[0]["id"] == pending_id

    r = client.post(f"/api/conversations/{cid}/writes/{pending_id}/approve")
    assert r.status_code == 200
    assert r.json()["outcome"] == {"key": "ABC-2", "transition": "Done"}


def test_discard_never_executes(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]

    calls = []

    class FakeGitHub:
        def create_issue(self, url, title, body, labels=None):
            calls.append((url, title))
            return {"number": 1}

    chat.get_github = lambda: FakeGitHub()
    chat.resolver = None
    chat.get_repo = lambda ref: {"id": ref, "url": "https://github.com/acme/demo.git"}
    out = json.loads(chat._run_tool(None, {"tool": "github_create_issue",
                                            "args": {"repo": "demo", "title": "T", "body": "B"}},
                                     conversation_id=cid))
    pending_id = out["pending_id"]

    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/discard")
    assert r.status_code == 200 and r.json()["discarded"]
    assert calls == []

    discarded = [e for e in container.bus.recent("chat.flow_action", limit=50)
                if e.get("action") == "write_discarded"]
    assert discarded and discarded[-1]["pending_id"] == pending_id


# ---------------- execution failure keeps pending, surfaces the error -----------

def test_execution_failure_keeps_pending_and_returns_502(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]

    class FlakyTracker:
        def add_comment(self, key, body):
            raise RuntimeError("Jira is down")

    chat.get_tracker = lambda: FlakyTracker()
    out = json.loads(chat._run_tool(None, {"tool": "ticket_comment",
                                            "args": {"key": "ABC-3", "body": "x"}},
                                     conversation_id=cid))
    pending_id = out["pending_id"]

    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 502
    assert "Jira is down" in r.text

    # stays pending — the user can retry or discard
    pending = chat.list_pending(cid)
    assert len(pending) == 1 and pending[0]["id"] == pending_id
    assert pending[0]["status"] == "pending"

    # retry with a working tracker succeeds
    class WorkingTracker:
        def add_comment(self, key, body):
            return {"id": "ok", "key": key}

    chat.get_tracker = lambda: WorkingTracker()
    r2 = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r2.status_code == 200


# ---------------- policy-disabled connector refused at approval time ------------

def test_policy_disabled_connector_refused_at_approval_time(container, client):
    """Re-check happens at approval, not just propose — approving must call
    get_tracker() again, so a policy change after propose still blocks it."""
    chat = container.chat
    cid = chat.create(None, "t")["id"]

    class FakeTracker:
        def add_comment(self, key, body):
            return {"id": "c", "key": key}

    chat.get_tracker = lambda: FakeTracker()
    out = json.loads(chat._run_tool(None, {"tool": "ticket_comment",
                                            "args": {"key": "ABC-4", "body": "x"}},
                                     conversation_id=cid))
    pending_id = out["pending_id"]

    # simulate the connector being disabled by policy before approval
    chat.get_tracker = lambda: None
    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 502
    assert "not configured" in r.text or "disabled" in r.text

    # still pending — nothing executed
    assert chat.list_pending(cid) and chat.list_pending(cid)[0]["status"] == "pending"


# ---------------- confluence publish: create vs update ---------------------------

def test_confluence_publish_create_vs_update_preview_and_dispatch(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]

    calls = []

    class FakeConfluence:
        name = "confluence"

        def publish_page(self, title, body, space="", page_id=""):
            calls.append((title, body, space, page_id))
            return {"id": page_id or "new-1", "title": title, "url": "https://wiki/x"}

    chat.get_doc_connectors = lambda: [FakeConfluence()]

    # create (space given, no page_id)
    out = json.loads(chat._run_tool(None, {"tool": "confluence_publish", "args": {
        "title": "Runbook", "body": "steps", "space": "ENG"}}, conversation_id=cid))
    assert "Create" in out["preview"]
    r = client.post(f"/api/conversations/{cid}/pending/{out['pending_id']}/approve")
    assert r.status_code == 200
    assert calls[-1] == ("Runbook", "steps", "ENG", "")

    # update (page_id given)
    out2 = json.loads(chat._run_tool(None, {"tool": "confluence_publish", "args": {
        "title": "Runbook v2", "body": "more steps", "page_id": "123"}},
        conversation_id=cid))
    assert "Update" in out2["preview"]
    r2 = client.post(f"/api/conversations/{cid}/pending/{out2['pending_id']}/approve")
    assert r2.status_code == 200
    assert calls[-1] == ("Runbook v2", "more steps", "", "123")


# ---------------- a fresh write proposal supersedes the prior one ---------------

def test_second_write_proposal_supersedes_the_first(container):
    chat = container.chat
    cid = chat.create(None, "t")["id"]

    class FakeTracker:
        def add_comment(self, key, body):
            return {}

    chat.get_tracker = lambda: FakeTracker()
    first = json.loads(chat._run_tool(None, {"tool": "ticket_comment",
                                              "args": {"key": "A-1", "body": "first"}},
                                       conversation_id=cid))
    second = json.loads(chat._run_tool(None, {"tool": "ticket_comment",
                                              "args": {"key": "A-1", "body": "second"}},
                                       conversation_id=cid))
    pending = chat.list_pending(cid)
    assert [p["id"] for p in pending] == [second["pending_id"]]
    assert chat.pending.get(first["pending_id"])["status"] == "discarded"


# ---------------- unknown / foreign pending id -----------------------------------

def test_unknown_or_foreign_pending_action_404(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]
    other = chat.create(None, "o")["id"]

    class FakeTracker:
        def add_comment(self, key, body):
            return {}

    chat.get_tracker = lambda: FakeTracker()
    out = json.loads(chat._run_tool(None, {"tool": "ticket_comment",
                                            "args": {"key": "A-2", "body": "x"}},
                                     conversation_id=cid))
    pending_id = out["pending_id"]

    assert client.post(f"/api/conversations/{cid}/pending/nope/approve").status_code == 404
    assert client.post(f"/api/conversations/{other}/pending/{pending_id}/approve").status_code == 404
    assert client.post(f"/api/conversations/{other}/pending/{pending_id}/discard").status_code == 404


def test_already_actioned_pending_action_409(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]

    class FakeTracker:
        def add_comment(self, key, body):
            return {}

    chat.get_tracker = lambda: FakeTracker()
    out = json.loads(chat._run_tool(None, {"tool": "ticket_comment",
                                            "args": {"key": "A-3", "body": "x"}},
                                     conversation_id=cid))
    pending_id = out["pending_id"]

    assert client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve").status_code == 200
    assert client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve").status_code == 409
    assert client.post(f"/api/conversations/{cid}/pending/{pending_id}/discard").status_code == 409
