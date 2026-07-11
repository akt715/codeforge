"""Phase-4 enterprise connectors: PM write-back (Jira/Azure Boards/ServiceNow
update + transition), CI/CD trigger→wait→gate nodes, and interactive
approvals — signed one-click links delivered over email/Google Chat.
Everything offline: fake trackers/providers, monkeypatched httpx/smtplib."""

from __future__ import annotations

import json

import httpx
import pytest

from codeforge.approvals import ApprovalTokens
from codeforge.config import Settings
from codeforge.integrations.base import (create_cicd_provider, create_notifiers,
                                         create_issue_tracker)


def _n(nid, ntype, **config):
    return {"id": nid, "type": ntype, "label": nid, "x": 0, "y": 0, "config": config}


def _e(source, target, when=""):
    return {"source": source, "target": target, "when": when}


def _wait_run(client, wait_until, run_id, statuses=("completed",), timeout=60):
    return wait_until(
        lambda: (r := client.get(f"/api/flow-runs/{run_id}").json())["status"]
        in statuses and r, timeout=timeout)


class FakeResponse:
    def __init__(self, payload=None, status_code=200, headers=None):
        self._payload = payload if payload is not None else {}
        self.status_code = status_code
        self.headers = headers or {}
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("boom", request=None, response=None)


# ---------------- approval tokens ----------------------------------------------

def test_approval_tokens_roundtrip_tamper_and_expiry(tmp_path):
    tokens = ApprovalTokens(data_dir=tmp_path)
    token = tokens.sign("run1", "gate1")
    assert tokens.verify(token) == {"run_id": "run1", "node_id": "gate1"}

    with pytest.raises(ValueError, match="signature"):
        tokens.verify(token[:-2] + "xx")
    with pytest.raises(ValueError, match="malformed"):
        tokens.verify("not-a-token")
    with pytest.raises(ValueError, match="expired"):
        tokens.verify(tokens.sign("run1", "gate1", ttl_s=-5))

    # the auto-generated secret persists, so links survive a restart
    assert ApprovalTokens(data_dir=tmp_path).verify(token)["run_id"] == "run1"
    # a different secret rejects the old token
    with pytest.raises(ValueError):
        ApprovalTokens(secret="other").verify(token)


def test_approval_link_endpoint_approve_and_replay(client, container, wait_until):
    flow = client.post("/api/flows", json={
        "name": "gated", "nodes": [
            _n("s", "start"), _n("gate", "approval", message="ship it?"),
            _n("e", "end", output="done")],
        "edges": [_e("s", "gate"), _e("gate", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    paused = _wait_run(client, wait_until, run["id"], statuses=("waiting_approval",))

    token = container.approval_tokens.sign(run["id"], paused["waiting"]["node_id"])

    # no action → the confirmation page with both buttons
    page = client.get(f"/api/approvals/{token}")
    assert page.status_code == 200 and "Approve" in page.text and "Reject" in page.text

    approved = client.get(f"/api/approvals/{token}", params={"action": "approve"})
    assert "Approved" in approved.text
    done = _wait_run(client, wait_until, run["id"])
    assert done["status"] == "completed"

    # the link is bound to a resolved gate now — replaying is inert
    replay = client.get(f"/api/approvals/{token}", params={"action": "approve"})
    assert "Already resolved" in replay.text

    assert "Invalid link" in client.get("/api/approvals/garbage").text


def test_approval_link_reject(client, container, wait_until):
    flow = client.post("/api/flows", json={
        "name": "gated2", "nodes": [
            _n("s", "start"), _n("gate", "approval"), _n("e", "end")],
        "edges": [_e("s", "gate"), _e("gate", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    paused = _wait_run(client, wait_until, run["id"], statuses=("waiting_approval",))

    token = container.approval_tokens.sign(run["id"], paused["waiting"]["node_id"])
    assert "Rejected" in client.get(f"/api/approvals/{token}",
                                    params={"action": "reject"}).text
    assert _wait_run(client, wait_until, run["id"],
                     statuses=("rejected",))["status"] == "rejected"


def test_flow_gate_sends_interactive_approval_links(client, container, wait_until):
    class ApprovalNotifier:
        name = "email"
        requests: list[dict] = []

        def notify(self, title, message, url=""):
            return True

        def notify_approval(self, title, message, approve_url, reject_url,
                            details_url=""):
            self.requests.append({"approve": approve_url, "reject": reject_url})
            return True

    container.notifiers = [ApprovalNotifier()]
    flow = client.post("/api/flows", json={
        "name": "notified", "nodes": [
            _n("s", "start"), _n("gate", "approval"), _n("e", "end")],
        "edges": [_e("s", "gate"), _e("gate", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    _wait_run(client, wait_until, run["id"], statuses=("waiting_approval",))

    wait_until(lambda: ApprovalNotifier.requests)
    req = ApprovalNotifier.requests[-1]
    assert req["approve"].endswith("action=approve")
    token = req["approve"].split("/api/approvals/")[1].split("?")[0]
    assert container.approval_tokens.verify(token)["run_id"] == run["id"]


# ---------------- PM write-back nodes -------------------------------------------

def test_ticket_update_and_transition_nodes(client, container, wait_until):
    class FakeTracker:
        name = "jira"
        updates: list[tuple] = []
        transitions: list[tuple] = []

        def get_issue(self, key):
            return {"key": key, "title": "t", "description": "", "status": "To Do",
                    "url": ""}

        def update_issue(self, key, fields):
            self.updates.append((key, fields))
            return {"key": key, "updated": sorted(fields)}

        def transition_issue(self, key, transition, comment=""):
            self.transitions.append((key, transition, comment))
            return {"key": key, "transition": transition}

    container.issue_tracker = FakeTracker()
    flow = client.post("/api/flows", json={
        "name": "writeback", "nodes": [
            _n("s", "start"),
            _n("upd", "ticket_update", key="{{start.ticket_key}}",
               fields='{"title": "new title"}'),
            _n("mv", "ticket_transition", key="{{start.ticket_key}}",
               transition="Done", comment="shipped"),
            _n("e", "end")],
        "edges": [_e("s", "upd"), _e("upd", "mv"), _e("mv", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run",
                      json={"inputs": {"ticket_key": "ABC-9"}}).json()
    done = _wait_run(client, wait_until, run["id"])

    assert done["status"] == "completed"
    assert FakeTracker.updates == [("ABC-9", {"title": "new title"})]
    assert FakeTracker.transitions == [("ABC-9", "Done", "shipped")]


# ---------------- CI/CD nodes ----------------------------------------------------

def test_ci_trigger_wait_and_gate_branches(client, container, wait_until):
    class FakeCICD:
        name = "github_actions"
        polls = 0

        def trigger(self, pipeline, ref="", inputs=None, repo_url=""):
            assert pipeline == "ci.yml" and ref == "main"
            return {"run_id": "42", "url": "http://ci/42", "status": "queued"}

        def run_status(self, run_id, repo_url=""):
            FakeCICD.polls += 1
            if FakeCICD.polls < 2:
                return {"run_id": run_id, "status": "in_progress", "url": "", "result": ""}
            return {"run_id": run_id, "status": "completed", "url": "http://ci/42",
                    "result": "success"}

    container.cicd = FakeCICD()
    flow = client.post("/api/flows", json={
        "name": "build gate", "nodes": [
            _n("s", "start"),
            _n("ci", "ci_trigger", pipeline="ci.yml", ref="main"),
            _n("wait", "ci_wait", run_id="{{ci.run_id}}", interval_s=0.01),
            _n("good", "transform", template="build passed"),
            _n("bad", "transform", template="build failed"),
            _n("e", "end", output="{{good.text}}{{bad.text}}")],
        "edges": [_e("s", "ci"), _e("ci", "wait"),
                  _e("wait", "good", when="success"),
                  _e("wait", "bad", when="failure"),
                  _e("good", "e"), _e("bad", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    done = _wait_run(client, wait_until, run["id"])

    assert done["status"] == "completed"
    assert done["context"]["wait"]["result"] == "success"
    assert done["node_states"]["good"]["status"] == "done"
    assert done["node_states"]["bad"]["status"] == "skipped"


def test_ci_wait_timeout(client, container, wait_until):
    class StuckCICD:
        name = "jenkins"

        def trigger(self, pipeline, ref="", inputs=None, repo_url=""):
            return {"run_id": "q", "url": "", "status": "queued"}

        def run_status(self, run_id, repo_url=""):
            return {"run_id": run_id, "status": "queued", "url": "", "result": ""}

    container.cicd = StuckCICD()
    flow = client.post("/api/flows", json={
        "name": "stuck", "nodes": [
            _n("s", "start"),
            _n("wait", "ci_wait", run_id="q", timeout_s=0.05, interval_s=0.01),
            _n("e", "end")],
        "edges": [_e("s", "wait"), _e("wait", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    done = _wait_run(client, wait_until, run["id"], statuses=("failed",))
    assert "timed out" in done["error"]


# ---------------- tracker adapters (REST shapes) ---------------------------------

def _jira(tmp_path):
    return create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path, jira_base_url="https://j.example",
        jira_email="a@b.c", jira_api_token="tok"))


def test_jira_update_maps_normalized_fields(tmp_path, monkeypatch):
    calls = {}

    def fake_put(url, auth=None, json=None, timeout=0):
        calls["url"], calls["json"] = url, json
        return FakeResponse({})

    monkeypatch.setattr(httpx, "put", fake_put)
    out = _jira(tmp_path).update_issue("ABC-1", {"title": "T", "description": "D"})
    assert calls["url"].endswith("/rest/api/2/issue/ABC-1")
    assert calls["json"] == {"fields": {"summary": "T", "description": "D"}}
    assert out["updated"] == ["description", "summary"]


def test_jira_transition_matches_by_name_and_rejects_unknown(tmp_path, monkeypatch):
    posted = {}
    monkeypatch.setattr(httpx, "get", lambda url, **kw: FakeResponse(
        {"transitions": [{"id": "31", "name": "Done"}, {"id": "21", "name": "In Progress"}]}))

    def fake_post(url, auth=None, json=None, timeout=0):
        posted["url"], posted["json"] = url, json
        return FakeResponse({})

    monkeypatch.setattr(httpx, "post", fake_post)
    jira = _jira(tmp_path)
    out = jira.transition_issue("ABC-1", "done", comment="ok")
    assert posted["json"]["transition"] == {"id": "31"}
    assert posted["json"]["update"]["comment"] == [{"add": {"body": "ok"}}]
    assert out["transition"] == "Done"

    with pytest.raises(ValueError, match="In Progress"):
        jira.transition_issue("ABC-1", "Nope")


def test_azure_boards_adapter_shapes(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path,
        azure_boards_org_url="https://dev.azure.com/acme",
        azure_boards_project="Web", azure_boards_pat="pat"))
    assert tracker.name == "azure_boards"

    monkeypatch.setattr(httpx, "get", lambda url, **kw: FakeResponse(
        {"fields": {"System.Title": "Fix login", "System.State": "Active",
                    "System.Description": "desc"}}))
    issue = tracker.get_issue("123")
    assert issue == {"key": "123", "title": "Fix login", "description": "desc",
                     "status": "Active",
                     "url": "https://dev.azure.com/acme/Web/_workitems/edit/123"}

    patched = {}

    def fake_patch(url, auth=None, headers=None, json=None, timeout=0):
        patched["url"], patched["headers"], patched["json"] = url, headers, json
        return FakeResponse({})

    monkeypatch.setattr(httpx, "patch", fake_patch)
    tracker.update_issue("123", {"title": "New"})
    assert patched["headers"]["Content-Type"] == "application/json-patch+json"
    assert patched["json"] == [{"op": "add", "path": "/fields/System.Title",
                                "value": "New"}]

    tracker.transition_issue("123", "Resolved")
    assert patched["json"] == [{"op": "add", "path": "/fields/System.State",
                                "value": "Resolved"}]


def test_servicenow_adapter_shapes(tmp_path, monkeypatch):
    tracker = create_issue_tracker(Settings(
        _env_file=None, data_dir=tmp_path,
        servicenow_instance_url="https://acme.service-now.com",
        servicenow_username="u", servicenow_password="p"))
    assert tracker.name == "servicenow"

    monkeypatch.setattr(httpx, "get", lambda url, **kw: FakeResponse(
        {"result": [{"number": "INC001", "sys_id": "abc123",
                     "short_description": "Outage", "description": "d",
                     "state": "2"}]}))
    issue = tracker.get_issue("INC001")
    assert issue["title"] == "Outage" and "abc123" in issue["url"]

    patched = {}

    def fake_patch(url, auth=None, json=None, timeout=0):
        patched["url"], patched["json"] = url, json
        return FakeResponse({"result": {}})

    monkeypatch.setattr(httpx, "patch", fake_patch)
    tracker.transition_issue("INC001", "Resolved", comment="fixed")
    assert patched["url"].endswith("/api/now/table/incident/abc123")
    assert patched["json"] == {"state": "6", "work_notes": "fixed"}

    tracker.update_issue("INC001", {"title": "New title"})
    assert patched["json"] == {"short_description": "New title"}


# ---------------- CI/CD adapters --------------------------------------------------

def test_github_actions_trigger_and_status(tmp_path, monkeypatch):
    cicd = create_cicd_provider(Settings(_env_file=None, data_dir=tmp_path,
                                         github_token="tok"))
    assert cicd.name == "github_actions"

    def fake_post(url, headers=None, json=None, timeout=0):
        assert url.endswith("/actions/workflows/ci.yml/dispatches")
        assert json == {"ref": "main", "inputs": {"pr": "7"}}
        return FakeResponse({}, status_code=204)

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: FakeResponse(
        {"workflow_runs": [{"id": 99, "html_url": "http://gh/99", "status": "queued"}]}))
    out = cicd.trigger("ci.yml", ref="main", inputs={"pr": "7"},
                       repo_url="https://github.com/acme/web.git")
    assert out == {"run_id": "99", "url": "http://gh/99", "status": "queued"}

    monkeypatch.setattr(httpx, "get", lambda url, **kw: FakeResponse(
        {"status": "completed", "conclusion": "success", "html_url": "http://gh/99"}))
    status = cicd.run_status("99", repo_url="https://github.com/acme/web.git")
    assert status["result"] == "success" and status["status"] == "completed"


def test_jenkins_trigger_and_status(tmp_path, monkeypatch):
    cicd = create_cicd_provider(Settings(
        _env_file=None, data_dir=tmp_path, jenkins_base_url="https://ci.acme.com",
        jenkins_user="u", jenkins_api_token="tok"))
    assert cicd.name == "jenkins"   # jenkins beats github_actions when configured

    monkeypatch.setattr(httpx, "post", lambda url, **kw: FakeResponse(
        {}, status_code=201, headers={"Location": "https://ci.acme.com/queue/item/55/"}))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: FakeResponse(
        {"executable": {"number": 12, "url": "https://ci.acme.com/job/web/12/"}}))
    out = cicd.trigger("web", inputs={"BRANCH": "main"})
    assert out["run_id"] == "web#12" and out["status"] == "in_progress"

    monkeypatch.setattr(httpx, "get", lambda url, **kw: FakeResponse(
        {"building": False, "result": "SUCCESS", "url": "https://ci.acme.com/job/web/12/"}))
    status = cicd.run_status("web#12")
    assert status == {"run_id": "web#12", "status": "completed",
                      "url": "https://ci.acme.com/job/web/12/", "result": "success"}


# ---------------- notifiers -------------------------------------------------------

def test_notifier_selection_and_approval_fallback(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None, data_dir=tmp_path, slack_webhook_url="https://hooks/x",
        google_chat_webhook_url="https://chat/y",
        smtp_host="mail.acme.com", smtp_to="dev@acme.com")
    notifiers = {n.name: n for n in create_notifiers(settings)}
    assert set(notifiers) == {"slack", "google_chat", "email"}

    sent = []
    monkeypatch.setattr(httpx, "post", lambda url, json=None, timeout=0:
                        (sent.append((url, json)), FakeResponse({}))[1])

    # Slack has no buttons — the default implementation appends the links
    notifiers["slack"].notify_approval("t", "m", "http://a", "http://r")
    assert "http://a" in sent[-1][1]["text"] and "http://r" in sent[-1][1]["text"]

    # Google Chat renders real buttons
    notifiers["google_chat"].notify_approval("t", "m", "http://a", "http://r")
    card = sent[-1][1]["cardsV2"][0]["card"]
    buttons = card["sections"][0]["widgets"][1]["buttonList"]["buttons"]
    assert [b["onClick"]["openLink"]["url"] for b in buttons[:2]] == ["http://a", "http://r"]


def test_email_notifier_sends_html_buttons(tmp_path, monkeypatch):
    import smtplib

    outbox = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=0):
            assert (host, port) == ("mail.acme.com", 587)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def starttls(self):
            pass

        def login(self, user, password):
            assert (user, password) == ("bot", "pw")

        def sendmail(self, sender, recipients, body):
            outbox.append((sender, recipients, body))

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    [email] = create_notifiers(Settings(
        _env_file=None, data_dir=tmp_path, smtp_host="mail.acme.com",
        smtp_username="bot", smtp_password="pw", smtp_from="bot@acme.com",
        smtp_to="a@acme.com, b@acme.com"))
    assert email.notify_approval("Gate", "review please",
                                 "http://ok", "http://no", details_url="http://run")
    sender, recipients, body = outbox[0]
    assert sender == "bot@acme.com" and recipients == ["a@acme.com", "b@acme.com"]
    assert "http://ok" in body and "http://no" in body


# ---------------- catalog ----------------------------------------------------------

def test_connector_catalog_lists_phase4_connectors(client):
    catalog = {m["id"]: m for m in client.get("/api/connectors").json()}
    assert {"azure_boards", "servicenow", "github_actions", "jenkins",
            "google_chat", "email"} <= set(catalog)
    assert catalog["github_actions"]["kind"] == "cicd"
    assert catalog["email"]["kind"] == "notify"
    # secrets stay redacted: config exposes only presence booleans
    pat = next(f for f in catalog["azure_boards"]["config"]
               if f["setting"] == "azure_boards_pat")
    assert pat["secret"] is True and set(pat) == {"setting", "secret", "required", "set"}


def test_ci_trigger_repo_falls_back_to_start_input_and_flow_context(client, container,
                                                                     indexed_repo, wait_until):
    """ci_trigger/ci_wait's Repository field claimed the same 'blank uses
    start.repo_id or the flow's Context section' fallback that code_search
    and coding_workflow already have — it wasn't actually wired to it.
    A GitHub Actions run keyed off {{start.repo_id}} must not force the user
    to repeat the repo in the node when it's already the run input."""
    seen_urls = []

    class FakeCICD:
        name = "github_actions"

        def trigger(self, pipeline, ref="", inputs=None, repo_url=""):
            seen_urls.append(repo_url)
            return {"run_id": "1", "url": "", "status": "completed"}

        def run_status(self, run_id, repo_url=""):
            seen_urls.append(repo_url)
            return {"run_id": run_id, "status": "completed", "url": "", "result": "success"}

    container.cicd = FakeCICD()
    container.db.execute("UPDATE repos SET url=? WHERE id=?",
                         ("https://github.com/acme/demo.git", indexed_repo))

    flow = client.post("/api/flows", json={
        "name": "ci-no-repeat", "nodes": [
            _n("s", "start"),
            _n("ci", "ci_trigger", pipeline="ci.yml"),          # no repo_id set
            _n("wait", "ci_wait", run_id="{{ci.run_id}}", interval_s=0.01),  # no repo_id set
            _n("e", "end", output="{{wait.result}}")],
        "edges": [_e("s", "ci"), _e("ci", "wait"), _e("wait", "e")]}).json()

    run = client.post(f"/api/flows/{flow['id']}/run",
                      json={"inputs": {"repo_id": indexed_repo}}).json()
    done = _wait_run(client, wait_until, run["id"])
    assert done["status"] == "completed", done.get("error")
    assert seen_urls and all(u == "https://github.com/acme/demo.git" for u in seen_urls)
