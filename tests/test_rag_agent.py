"""Part 3: the RAG Engineer specialist (role "rag") — reports on retrieval
quality of the code index / knowledge base, and (only from chat) proposes
concrete fixes as gated pending actions the user must approve before they
touch the knowledge base or trigger a reindex."""

from __future__ import annotations

import json

from codeforge.agents.specialists import ROLES, ROLE_GUIDES, ROLE_TOOLS
from codeforge.flows.nodes import describe_node_types


# ---------------- role registration --------------------------------------------

def test_rag_role_is_registered():
    assert "rag" in ROLES
    title, focus = ROLES["rag"]
    assert title == "RAG Engineer"
    assert "retrieval" in focus.lower()
    # rag's guide is longer than other roles' — it carries the executable-fix
    # output contract on top of the method checklist
    assert "rag" in ROLE_GUIDES and len(ROLE_GUIDES["rag"].splitlines()) <= 16
    assert '"fix"' in ROLE_GUIDES["rag"]  # the executable-fix contract
    assert ROLE_TOOLS["rag"] == ("search_code", "read_file", "kb_search")


def test_agent_rag_node_type_appears_with_capability_card():
    types = {t["type"]: t for t in describe_node_types()}
    assert "agent.rag" in types
    spec = types["agent.rag"]
    assert spec["category"] == "agent" and spec["hidden"] is False
    card = spec["agent"]
    assert card["purpose"].lower().startswith("retrieval")
    assert {t["id"] for t in card["tools"]} == {"search_code", "read_file", "kb_search"}
    assert "TASK:specialist" in card["system_prompt"]  # guide= formatted, no KeyError
    assert card["prompt_override_name"] == "specialist/rag"
    assert "knowledge" in card["memory"]


# ---------------- mock provider offline run -------------------------------------

def test_rag_specialist_runs_offline_with_mock_provider(container):
    """TASK:specialist branch of MockProvider is role-agnostic — a rag run
    must come back as a parseable structured report, same shape as any other
    role, with no tool calls needed (mock never emits a 'tool' field)."""
    report = container.specialists.run("rag", "assess retrieval quality for the repo")
    assert report["role"] == "rag" and report["title"] == "RAG Engineer"
    assert report["verdict"] in ("approve", "concerns", "block", "out_of_domain")
    assert isinstance(report["findings"], list)
    assert report["tools_used"] == []  # mock never calls a tool


# ---------------- rag_review chat tool: stage, never apply ----------------------

def test_rag_review_tool_unavailable_without_specialists_getter(container):
    chat = container.chat
    chat.get_specialists = lambda: None
    out = chat._run_tool(None, {"tool": "rag_review", "args": {}}, conversation_id="c1")
    assert "not available" in out


def test_rag_review_stages_fixes_without_applying(container):
    chat = container.chat
    cid = container.chat.create(None, "t")["id"]

    class FakeSpecialists:
        def run(self, role, subject, **kw):
            assert role == "rag"
            return {
                "summary": "found gaps", "verdict": "concerns",
                "findings": [
                    {"severity": "high", "issue": "Stale KB entry contradicts code",
                     "location": "kb-entry-1",
                     "recommendation": "delete the stale entry", "confidence": "high"},
                    {"severity": "medium", "issue": "No docstring on hot path",
                     "location": "pkg/core.py:10-40",
                     "recommendation": "add a KB note documenting the entry point",
                     "confidence": "medium"},
                    {"severity": "low", "issue": "Minor naming nit",
                     "location": "", "recommendation": "rename a variable",
                     "confidence": "low"},
                ],
                "risks": [],
            }

    chat.get_specialists = lambda: FakeSpecialists()
    out = json.loads(chat._run_tool(None, {"tool": "rag_review",
                                            "args": {"repo_id": "r1"}},
                                     conversation_id=cid))
    # only high/medium findings become fixes — the low nit is informational only
    assert len(out["fixes_proposed"]) == 2
    assert out["verdict"] == "concerns"

    # nothing applied yet: no KB mutation happened
    pending = chat.list_pending(cid)
    assert len(pending) == 2
    assert all(p["kind"] == "rag_fix" and p["status"] == "pending" for p in pending)

    # each fix got its own pending_id + human preview, and a proposal event
    proposed = [e for e in container.bus.recent("chat.flow_action", limit=50)
                if e.get("action") == "rag_fixes_proposed" and e.get("conversation_id") == cid]
    assert proposed  # combined announcement
    per_fix = [e for e in container.bus.recent("chat.flow_action", limit=50)
               if e.get("action") == "rag_fixes_proposed" and "pending_id" in e]
    assert len(per_fix) == 2


def test_rag_review_with_no_actionable_findings_stages_nothing(container):
    chat = container.chat
    cid = container.chat.create(None, "t")["id"]

    class FakeSpecialists:
        def run(self, role, subject, **kw):
            return {"summary": "all good", "verdict": "approve", "findings": [], "risks": []}

    chat.get_specialists = lambda: FakeSpecialists()
    out = json.loads(chat._run_tool(None, {"tool": "rag_review", "args": {}},
                                     conversation_id=cid))
    assert out["fixes_proposed"] == []
    assert chat.list_pending(cid) == []


# ---------------- approving a KB-entry fix actually writes to KnowledgeService --

def test_approving_a_kb_add_fix_writes_to_knowledge_service(container, client):
    chat = container.chat
    cid = container.chat.create(None, "t")["id"]

    class FakeSpecialists:
        def run(self, role, subject, **kw):
            return {"summary": "gap", "verdict": "concerns", "findings": [
                {"severity": "medium", "issue": "Missing KB note on the auth flow",
                 "location": "pkg/auth.py:1-20",
                 "recommendation": "Document how tokens are validated here.",
                 "confidence": "medium"}], "risks": []}

    chat.get_specialists = lambda: FakeSpecialists()
    out = json.loads(chat._run_tool(None, {"tool": "rag_review", "args": {}},
                                     conversation_id=cid))
    pending_id = out["fixes_proposed"][0]["pending_id"]

    before = len(container.knowledge.list("team"))
    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 200, r.text
    outcome = r.json()["outcome"]
    assert outcome["action"] == "kb_upserted" and outcome["scope"] == "team"

    after = container.knowledge.list("team")
    assert len(after) == before + 1
    assert any(e["id"] == outcome["id"] for e in after)

    # marked saved, not pending anymore
    assert chat.list_pending(cid) == []


def test_discarding_a_rag_fix_never_writes_to_knowledge(container, client):
    chat = container.chat
    cid = container.chat.create(None, "t")["id"]

    class FakeSpecialists:
        def run(self, role, subject, **kw):
            return {"summary": "gap", "verdict": "concerns", "findings": [
                {"severity": "medium", "issue": "Missing KB note",
                 "location": "pkg/x.py:1-5", "recommendation": "Add a note.",
                 "confidence": "medium"}], "risks": []}

    chat.get_specialists = lambda: FakeSpecialists()
    out = json.loads(chat._run_tool(None, {"tool": "rag_review", "args": {}},
                                     conversation_id=cid))
    pending_id = out["fixes_proposed"][0]["pending_id"]

    before = len(container.knowledge.list("team"))
    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/discard")
    assert r.status_code == 200 and r.json()["discarded"]
    assert len(container.knowledge.list("team")) == before
    assert chat.list_pending(cid) == []

    # discarding again -> 409; unknown id -> 404
    assert client.post(f"/api/conversations/{cid}/pending/{pending_id}/discard").status_code == 409
    assert client.post(f"/api/conversations/{cid}/pending/nope/discard").status_code == 404


# ---------------- structured fixes: applied verbatim, previewed exactly ---------

def _stage_one(container, finding, repo_id=""):
    chat = container.chat
    cid = container.chat.create(None, "t")["id"]

    class FakeSpecialists:
        def run(self, role, subject, **kw):
            return {"summary": "s", "verdict": "concerns",
                    "findings": [finding], "risks": []}

    chat.get_specialists = lambda: FakeSpecialists()
    out = json.loads(chat._run_tool(None, {"tool": "rag_review",
                                            "args": {"repo_id": repo_id}},
                                     conversation_id=cid))
    return chat, cid, out


def test_structured_kb_add_fix_saves_exact_content(container, client):
    finding = {"severity": "high", "issue": "No refund-policy entry",
               "location": "", "recommendation": "add one", "confidence": "high",
               "fix": {"type": "kb_add", "scope": "org", "title": "Refund policy",
                       "content": "Refunds are capped at the captured amount."}}
    chat, cid, out = _stage_one(container, finding)
    pending_id = out["fixes_proposed"][0]["pending_id"]
    # the card preview states exactly what approval will do
    assert "Will add org KB entry" in out["fixes_proposed"][0]["preview"]

    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 200, r.text
    outcome = r.json()["outcome"]
    assert outcome["action"] == "kb_upserted" and outcome["scope"] == "org"
    entry = next(e for e in container.knowledge.list("org")
                 if e["id"] == outcome["id"])
    assert entry["title"] == "Refund policy"
    assert entry["content"] == "Refunds are capped at the captured amount."


def test_structured_kb_delete_fix_deletes_exact_entry(container, client):
    doc = container.knowledge.add("team", "Stale note", "outdated", tags=[])
    finding = {"severity": "high", "issue": "Entry contradicts the code",
               "location": "Stale note", "recommendation": "drop it",
               "confidence": "high",
               "fix": {"type": "kb_delete", "entry_id": doc["id"]}}
    chat, cid, out = _stage_one(container, finding)
    pending_id = out["fixes_proposed"][0]["pending_id"]

    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 200, r.text
    assert r.json()["outcome"] == {"action": "deleted", "scope": "team",
                                   "id": doc["id"]}
    assert all(e["id"] != doc["id"] for e in container.knowledge.list("team"))


def test_manual_fix_is_reported_but_never_staged(container):
    finding = {"severity": "high", "issue": "Docs live outside the repo",
               "location": "", "recommendation": "migrate the wiki",
               "confidence": "high", "fix": {"type": "manual"}}
    chat, cid, out = _stage_one(container, finding)
    assert out["fixes_proposed"] == []           # nothing to approve
    assert chat.list_pending(cid) == []          # and nothing staged
    assert out["verdict"] == "concerns"          # but still reported


def test_sanitizer_validates_fix_shapes():
    from codeforge.agents.specialists import _sanitize_findings
    out = _sanitize_findings([
        # valid kb_add passes through (scope defaulted)
        {"severity": "high", "issue": "a",
         "fix": {"type": "kb_add", "title": "T", "content": "C"}},
        # kb_add with no content is not executable -> stripped
        {"severity": "high", "issue": "b", "fix": {"type": "kb_add", "title": "T"}},
        # unknown type -> stripped
        {"severity": "high", "issue": "c", "fix": {"type": "drop_tables"}},
        # non-dict -> stripped
        {"severity": "high", "issue": "d", "fix": "just do it"},
    ])
    assert out[0]["fix"] == {"type": "kb_add", "scope": "team",
                             "title": "T", "content": "C"}
    assert "fix" not in out[1] and "fix" not in out[2] and "fix" not in out[3]
