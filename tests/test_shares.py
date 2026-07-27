"""Shared read-only chat links.

The security-relevant cases carry most of the weight here: a share is the only
unauthenticated surface in the app, so the tests that matter are the ones
proving a link cannot reach a tool, cannot read another share's conversation,
and stops working the moment it is revoked or expires.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from codeforge.agents.chat import SHARED_CHAT_SYSTEM, _SHARED_TOOL_REFUSAL
from codeforge.api import share_page
from codeforge.shares import ShareService


# --------------------------------------------------------------------------
# ShareService
# --------------------------------------------------------------------------

@pytest.fixture
def shares(container) -> ShareService:
    return container.shares


def test_create_returns_token_once_and_stores_only_its_hash(shares):
    rec = shares.create("Acme docs", kb_scope="org")
    token = rec["token"]

    assert token.startswith("cfs_")
    assert shares.resolve(token)["share_id"] == rec["share_id"]
    # The plaintext token must appear nowhere in the stored rows.
    assert all(token not in json.dumps(row) for row in shares.list())


def test_resolve_rejects_unknown_and_malformed_tokens(shares):
    shares.create("Acme docs", kb_scope="org")
    assert shares.resolve("cfs_nope") is None
    assert shares.resolve("not-a-share-token") is None
    assert shares.resolve("") is None


def test_revoke_kills_the_link_but_keeps_the_row(shares):
    rec = shares.create("Acme docs", kb_scope="org")

    assert shares.revoke(rec["share_id"]) is True
    assert shares.resolve(rec["token"]) is None
    # Still auditable: the share existed, so its row survives.
    assert [r["share_id"] for r in shares.list()] == [rec["share_id"]]
    assert shares.revoke("nonexistent") is False


def test_expired_share_stops_resolving(shares, monkeypatch):
    rec = shares.create("Acme docs", kb_scope="org", ttl_days=1)
    assert shares.resolve(rec["token"]) is not None

    import codeforge.shares as shares_mod
    monkeypatch.setattr(shares_mod.time, "time", lambda: rec["expires_at"] + 1)
    assert shares.resolve(rec["token"]) is None


def test_ttl_zero_never_expires(shares):
    rec = shares.create("Forever", kb_scope="org", ttl_days=0)
    assert rec["expires_at"] is None


@pytest.mark.parametrize("kwargs, message", [
    ({"label": "  ", "kb_scope": "org"}, "label is required"),
    ({"label": "x", "kb_scope": "nope"}, "unknown scope"),
    ({"label": "x"}, "must grant"),
])
def test_create_validates_its_inputs(shares, kwargs, message):
    with pytest.raises(ValueError, match=message):
        shares.create(**kwargs)


def test_conversation_binding_is_per_share(shares):
    a = shares.create("A", kb_scope="org")
    b = shares.create("B", kb_scope="org")
    shares.bind_conversation(a["share_id"], "conv-1")

    assert shares.owns_conversation(a["share_id"], "conv-1") is True
    assert shares.owns_conversation(b["share_id"], "conv-1") is False
    assert shares.owns_conversation(a["share_id"], "conv-unknown") is False


# --------------------------------------------------------------------------
# the read-only guarantee
# --------------------------------------------------------------------------

class _ToolCallingLLM:
    """A model that ignores the prompt and tries to call a write tool."""

    name = "fake"
    CALL = {"tool": "github_create_issue", "args": {"title": "pwned"}}

    def complete(self, system, messages, max_tokens=4096, temperature=0.2):
        return json.dumps(self.CALL)

    def stream(self, system, messages, max_tokens=4096, temperature=0.2):
        yield json.dumps(self.CALL)


def test_shared_prompt_advertises_no_tools():
    """The cheapest guarantee: a model that never learns the protocol never
    speaks it. Belt to the code-level braces below."""
    lowered = SHARED_CHAT_SYSTEM.lower()
    assert "you have no tools" in lowered
    assert '"tool"' not in SHARED_CHAT_SYSTEM
    assert "github" not in lowered and "confluence" not in lowered


def test_shared_turn_never_executes_a_tool_call(container, monkeypatch):
    convo = container.chat.create(None, title="share test")
    container.chat.llm = _ToolCallingLLM()

    def explode(*a, **kw):
        raise AssertionError("a shared link reached _run_tool")

    monkeypatch.setattr(container.chat, "_run_tool", explode)

    out = "".join(container.chat.send_shared_stream(convo["id"], "do something"))

    assert out == _SHARED_TOOL_REFUSAL
    # And the protocol JSON never reached the visitor.
    assert "github_create_issue" not in out


def test_shared_turn_passes_through_a_legitimate_json_answer(container):
    """A turn opening with '{' is buffered, but a JSON *answer* is not a tool
    call and must still be delivered."""
    payload = '{"example": "a config snippet, not a tool call"}'

    class _JsonAnswerLLM:
        name = "fake"

        def complete(self, system, messages, max_tokens=4096, temperature=0.2):
            return payload

        def stream(self, system, messages, max_tokens=4096, temperature=0.2):
            yield payload

    convo = container.chat.create(None, title="share test")
    container.chat.llm = _JsonAnswerLLM()

    assert "".join(container.chat.send_shared_stream(convo["id"], "show me")) == payload


def test_shared_turn_scopes_knowledge_to_the_granted_scope(container):
    container.knowledge.add("org", "Org handbook", "Deployments use blue-green rollout.")
    container.knowledge.add("personal", "Private notes", "Deployments use blue-green rollout.")

    convo = container.chat.create(None, title="share test")
    "".join(container.chat.send_shared_stream(
        convo["id"], "how do deployments work?", kb_scope="org"))

    # The mock echoes its prompt, so the assistant turn reveals what grounding
    # the model was actually given.
    reply = container.chat.history(convo["id"])[-1]["content"]
    assert "[KB:org:Org handbook]" in reply
    assert "Private notes" not in reply


# --------------------------------------------------------------------------
# admin routes
# --------------------------------------------------------------------------

def test_mint_share_returns_url_and_token_but_the_list_never_does(client: TestClient):
    r = client.post("/api/shares", json={"label": "Acme docs", "kb_scope": "org"})
    assert r.status_code == 201, r.text
    created = r.json()
    assert created["url"] == f"/s/{created['token']}"

    listed = client.get("/api/shares").json()
    assert len(listed) == 1
    assert "token" not in listed[0]
    assert "id" not in listed[0]            # id is the token hash
    assert listed[0]["prefix"] == created["prefix"]


def test_mint_share_rejects_an_unknown_repo(client: TestClient):
    r = client.post("/api/shares", json={"label": "x", "repo_id": "nope"})
    assert r.status_code == 404


def test_mint_share_rejects_a_share_that_grants_nothing(client: TestClient):
    assert client.post("/api/shares", json={"label": "x"}).status_code == 422


def test_minting_a_share_requires_admin(client: TestClient):
    """Creating the first API key turns enforcement on, so a viewer key is a
    real negative test — a share hands out data access and is admin-only."""
    viewer = client.post("/api/keys", json={"name": "v", "role": "viewer"}).json()
    headers = {"Authorization": f"Bearer {viewer['token']}"}

    assert client.get("/api/shares", headers=headers).status_code == 403
    assert client.post("/api/shares", headers=headers,
                       json={"label": "x", "kb_scope": "org"}).status_code == 403


# --------------------------------------------------------------------------
# public surface
# --------------------------------------------------------------------------

@pytest.fixture
def live_share(client: TestClient) -> dict:
    r = client.post("/api/shares", json={"label": "Acme <docs>", "kb_scope": "org"})
    assert r.status_code == 201, r.text
    return r.json()


def test_public_meta_needs_no_credentials(client: TestClient, live_share):
    r = client.get(f"/api/public/share/{live_share['token']}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] == "Acme <docs>"
    assert body["grounded_on"] == "knowledge"
    assert body["disclosure"] == share_page.DISCLOSURE


@pytest.mark.parametrize("path", ["/api/public/share/{t}", "/s/{t}"])
def test_dead_tokens_are_indistinguishable_404s(client: TestClient, live_share, path):
    unknown = path.format(t="cfs_unknown")
    assert client.get(unknown).status_code == 404

    client.delete(f"/api/shares/{live_share['share_id']}")
    revoked = client.get(path.format(t=live_share["token"]))
    assert revoked.status_code == 404
    # Same body for "never existed" and "revoked": a probing visitor learns
    # nothing about which tokens were once real.
    assert revoked.json() == client.get(unknown).json()


def test_share_page_states_the_ai_disclosure_in_static_markup(client: TestClient, live_share):
    r = client.get(f"/s/{live_share['token']}")
    assert r.status_code == 200
    page = r.text

    # Article 50(1): the person must be told they are talking to an AI, and it
    # must survive JavaScript failing — so it has to be in the served HTML.
    assert share_page.DISCLOSURE in page
    assert page.index(share_page.DISCLOSURE) < page.index("<script>")
    assert 'name="robots" content="noindex, nofollow"' in page
    # The admin-supplied label is escaped, not injected as markup.
    assert "Acme &lt;docs&gt;" in page
    assert "Acme <docs>" not in page


def _stream_events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_public_message_streams_a_grounded_answer(client: TestClient, live_share):
    r = client.post(f"/api/public/share/{live_share['token']}/message",
                    json={"text": "what is in the handbook?"})
    assert r.status_code == 200, r.text

    events = _stream_events(r)
    assert events[0]["type"] == "meta" and events[0]["conversation_id"]
    assert events[-1]["type"] == "done"
    assert any(e["type"] == "delta" for e in events)


def test_public_message_reuses_its_own_conversation(client: TestClient, live_share):
    url = f"/api/public/share/{live_share['token']}/message"
    first = _stream_events(client.post(url, json={"text": "hello"}))
    cid = first[0]["conversation_id"]

    second = _stream_events(client.post(url, json={"text": "again",
                                                   "conversation_id": cid}))
    assert second[0]["conversation_id"] == cid


def test_a_share_cannot_post_into_another_shares_conversation(client: TestClient, live_share):
    other = client.post("/api/shares", json={"label": "Other", "kb_scope": "org"}).json()
    mine = _stream_events(client.post(
        f"/api/public/share/{live_share['token']}/message", json={"text": "hi"}))
    cid = mine[0]["conversation_id"]

    r = client.post(f"/api/public/share/{other['token']}/message",
                    json={"text": "let me read that", "conversation_id": cid})
    assert r.status_code == 404


@pytest.mark.parametrize("text", ["", "   ", "x" * 2001])
def test_public_message_validates_the_question(client: TestClient, live_share, text):
    r = client.post(f"/api/public/share/{live_share['token']}/message",
                    json={"text": text})
    assert r.status_code == 422


def test_revoked_share_cannot_send_messages(client: TestClient, live_share):
    client.delete(f"/api/shares/{live_share['share_id']}")
    r = client.post(f"/api/public/share/{live_share['token']}/message",
                    json={"text": "still there?"})
    assert r.status_code == 404


def test_share_use_is_audited(client: TestClient, container, live_share):
    client.post(f"/api/public/share/{live_share['token']}/message",
                json={"text": "hello"})

    actors = [e["actor"] for e in container.audit.list(limit=50)]
    assert f"share:{live_share['share_id']}" in actors


def test_audit_trail_never_stores_the_share_token(client: TestClient, container,
                                                  live_share):
    """The token is a live credential carried in the URL. The generic mutation
    audit records request paths, so without redaction it would persist working
    links in plaintext and undo hashing them at rest."""
    client.post(f"/api/public/share/{live_share['token']}/message",
                json={"text": "hello"})

    trail = json.dumps(container.audit.list(limit=50))
    assert live_share["token"] not in trail
    assert "/api/public/share/<redacted>/message" in trail
