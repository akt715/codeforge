"""Propose-then-save workflow authoring from Agent Chat: the agent stages a
workflow as a pending draft (kind flow_draft) and never persists silently; the
user approves it via the REST draft endpoints. Also exercises the generic
PendingActions store that Part 2 (connector-write approvals) will reuse."""

from __future__ import annotations

import json

import pytest

from codeforge.pending import PendingActions


# ---------------- generic PendingActions store --------------------------------

def test_pending_actions_store_is_generic(container):
    pa = PendingActions(container.storage.store("pending_actions"))
    a = pa.create("conv", "flow_draft", {"name": "A"})
    b = pa.create("conv", "connector_write", {"target": "jira"})
    assert a["status"] == "pending" and a["kind"] == "flow_draft"
    # namespaced by kind
    assert [d["id"] for d in pa.list("conv", kind="flow_draft")] == [a["id"]]
    assert [d["id"] for d in pa.list("conv", kind="connector_write")] == [b["id"]]
    # status transition
    pa.set_status(a["id"], "saved")
    assert pa.get(a["id"])["status"] == "saved"
    assert pa.list("conv", kind="flow_draft", status="pending") == []
    # supersede only touches still-pending of that kind
    c = pa.create("conv", "flow_draft", {"name": "C"})
    superseded = pa.supersede_pending("conv", "flow_draft")
    assert superseded == [c["id"]]
    assert pa.get(c["id"])["status"] == "discarded"
    # foreign id
    with pytest.raises(KeyError):
        pa.set_status("nope", "saved")


# ---------------- propose does not persist ------------------------------------

def test_propose_flow_does_not_persist(container):
    chat = container.chat
    out = json.loads(chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "P", "nodes": [{"id": "t", "type": "transform",
                                "config": {"template": "{{start.topic}}"}}],
        "edges": [],
    }}, conversation_id="c1"))
    assert out["proposed"] and out["required_inputs"] == ["topic"]
    assert container.flows.list() == []
    # a pending draft exists for the conversation
    drafts = chat.list_drafts("c1")
    assert len(drafts) == 1 and drafts[0]["payload"]["name"] == "P"


# ---------------- save persists exactly the proposed graph --------------------

def test_save_endpoint_persists_proposed_graph_and_emits_created(container, client):
    cid = container.chat.create(None, "t")["id"]
    out = json.loads(container.chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "Persist me", "description": "d",
        "nodes": [{"id": "step", "type": "transform",
                   "config": {"template": "hi {{start.name}}"}}],
        "edges": [],
    }}, conversation_id=cid))
    draft_id = out["draft_id"]

    r = client.post(f"/api/conversations/{cid}/drafts/{draft_id}/save")
    assert r.status_code == 201
    flow = r.json()
    assert flow["name"] == "Persist me"
    # exactly the proposed (normalized) graph
    assert [n["type"] for n in flow["nodes"]] == ["start", "transform", "end"]
    step = next(n for n in flow["nodes"] if n["id"] == "step")
    assert step["config"]["template"] == "hi {{start.name}}"
    assert container.flows.get(flow["id"])["name"] == "Persist me"

    # a "created" card (existing shape) was emitted, correlated by draft_id
    created = [e for e in container.bus.recent("chat.flow_action", limit=50)
               if e.get("action") == "created" and e.get("conversation_id") == cid]
    assert created and created[-1]["draft_id"] == draft_id
    assert created[-1]["flow_id"] == flow["id"]

    # draft is now saved; it no longer shows as pending
    assert container.chat.list_drafts(cid) == []


# ---------------- discard never persists --------------------------------------

def test_discard_endpoint_never_persists(container, client):
    cid = container.chat.create(None, "t")["id"]
    out = json.loads(container.chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "Discard me", "nodes": [{"id": "t", "type": "transform"}], "edges": [],
    }}, conversation_id=cid))
    draft_id = out["draft_id"]

    r = client.post(f"/api/conversations/{cid}/drafts/{draft_id}/discard")
    assert r.status_code == 200 and r.json()["discarded"]
    assert container.flows.list() == []
    assert container.chat.list_drafts(cid) == []
    # a draft_discarded card was emitted
    discarded = [e for e in container.bus.recent("chat.flow_action", limit=50)
                 if e.get("action") == "draft_discarded"]
    assert discarded and discarded[-1]["draft_id"] == draft_id


# ---------------- superseding --------------------------------------------------

def test_second_proposal_supersedes_the_first(container):
    chat = container.chat
    first = json.loads(chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "First", "nodes": [{"id": "a", "type": "transform"}], "edges": [],
    }}, conversation_id="c-sup"))
    second = json.loads(chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "Second", "nodes": [{"id": "b", "type": "transform"}], "edges": [],
    }}, conversation_id="c-sup"))

    # only the newest is pending
    pending = chat.list_drafts("c-sup")
    assert [d["id"] for d in pending] == [second["draft_id"]]
    assert chat.pending.get(first["draft_id"])["status"] == "discarded"
    # superseding emitted a draft_discarded for the old draft
    discarded = [e for e in container.bus.recent("chat.flow_action", limit=50)
                 if e.get("action") == "draft_discarded"
                 and e.get("draft_id") == first["draft_id"]]
    assert discarded


# ---------------- error cases --------------------------------------------------

def test_unknown_or_foreign_draft_404(container, client):
    cid = container.chat.create(None, "t")["id"]
    other = container.chat.create(None, "o")["id"]
    out = json.loads(container.chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "X", "nodes": [{"id": "t", "type": "transform"}], "edges": [],
    }}, conversation_id=cid))
    draft_id = out["draft_id"]

    # unknown draft id
    assert client.post(f"/api/conversations/{cid}/drafts/nope/save").status_code == 404
    # draft belongs to another conversation
    assert client.post(f"/api/conversations/{other}/drafts/{draft_id}/save").status_code == 404
    assert client.post(f"/api/conversations/{other}/drafts/{draft_id}/discard").status_code == 404


def test_already_actioned_draft_409(container, client):
    cid = container.chat.create(None, "t")["id"]
    out = json.loads(container.chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "Once", "nodes": [{"id": "t", "type": "transform"}], "edges": [],
    }}, conversation_id=cid))
    draft_id = out["draft_id"]

    assert client.post(f"/api/conversations/{cid}/drafts/{draft_id}/save").status_code == 201
    # saving again -> 409
    assert client.post(f"/api/conversations/{cid}/drafts/{draft_id}/save").status_code == 409
    # discarding an already-saved draft -> 409
    assert client.post(f"/api/conversations/{cid}/drafts/{draft_id}/discard").status_code == 409


def test_list_drafts_endpoint(container, client):
    cid = container.chat.create(None, "t")["id"]
    container.chat._run_tool(None, {"tool": "propose_flow", "args": {
        "name": "Listed", "nodes": [{"id": "t", "type": "transform"}], "edges": [],
    }}, conversation_id=cid)
    r = client.get(f"/api/conversations/{cid}/drafts")
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 1 and body[0]["payload"]["name"] == "Listed"
    assert body[0]["status"] == "pending"
