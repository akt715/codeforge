"""Shared read-only chat links.

The security-relevant cases carry most of the weight here: a share is the only
unauthenticated surface in the app, so the tests that matter are the ones
proving a link cannot reach a tool, cannot read another share's conversation,
and stops working the moment it is revoked or expires.

The later sections cover what a share grew into — an embeddable widget, visitor
transcripts and lead capture — and they inherit that bias: the sentinel tests
are really "does a control marker ever reach a client's screen", and the lead
tests are really "can a link write a row against a conversation it does not
own".
"""

from __future__ import annotations

import html
import json

import pytest
from fastapi.testclient import TestClient

from codeforge.agents.chat import (NO_ANSWER_SENTINEL, NO_ANSWER_STEP,
                                   SHARED_CHAT_SYSTEM, _SHARED_TOOL_REFUSAL,
                                   _split_sentinel)
from codeforge.api import share_page
from codeforge.shares import MAX_LEADS_PER_CONVERSATION, ShareService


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


def test_share_page_ships_the_markdown_renderer_inline(client: TestClient, live_share):
    """The page has no build step and fetches nothing but the API, so the
    renderer has to arrive in the document itself — and it has to keep the two
    properties the rest of it is worth nothing without."""
    page = client.get(f"/s/{live_share['token']}").text

    assert "__MD_JS__" not in page                 # the splice happened
    assert "function md(" in page and "function esc(" in page
    # No dependency and no build step: nothing is loaded from anywhere.
    assert "<script src" not in page and "cdn" not in page.lower()
    # Escape-then-transform, and the one attribute-producing transform checks
    # its scheme. Both are asserted behaviourally in the browser; this catches
    # someone deleting them from the source.
    assert "function httpUrl(u)" in page and "if (!httpUrl(url)) return label" in page
    assert 'rel="noopener noreferrer"' in page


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


# --------------------------------------------------------------------------
# the embeddable widget
# --------------------------------------------------------------------------

def test_create_returns_an_embed_snippet_for_the_clients_own_site(client: TestClient):
    created = client.post("/api/shares",
                          json={"label": "Acme docs", "kb_scope": "org"}).json()

    # Absolute, unlike `url`: this line is pasted into a page on another origin,
    # where a relative src would point at the client's own server.
    assert created["embed_snippet"] == (
        f'<script src="http://testserver/embed/{created["token"]}.js" async>'
        "</script>")


def test_embed_script_is_javascript_that_frames_the_share_page(client: TestClient,
                                                               live_share):
    r = client.get(f"/embed/{live_share['token']}.js")

    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/javascript")
    body = r.text
    assert "iframe" in body
    assert '"/s/" + TOKEN + "?embed=1"' in body
    # Self-contained: the only request it can cause is the iframe on our own
    # origin, derived from this script's src. No CDN, no font, no beacon.
    assert "http://" not in body and "https://" not in body


@pytest.mark.parametrize("token", ["cfs_unknown", "live"])
def test_a_dead_token_yields_an_inert_script_not_an_error(client: TestClient,
                                                          live_share, token):
    """The consumer here is a <script> tag in a page we do not own. A 404 would
    put a console error on a client's site on every load, forever."""
    if token == "live":
        client.delete(f"/api/shares/{live_share['share_id']}")
        token = live_share["token"]

    r = client.get(f"/embed/{token}.js")

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/javascript")
    assert "iframe" not in r.text
    assert "document" not in r.text


@pytest.mark.parametrize("path", ["/s/{t}", "/s/{t}?embed=1", "/embed/{t}.js"])
def test_the_embeddable_routes_allow_cross_origin_framing(client: TestClient,
                                                          live_share, path):
    r = client.get(path.format(t=live_share["token"]))

    assert r.headers["content-security-policy"] == "frame-ancestors *"
    assert "x-frame-options" not in r.headers


def test_framing_is_not_relaxed_for_the_rest_of_the_app(client: TestClient):
    """Scoped, not global: the admin surface must not inherit a policy written
    for a page whose every action is read-only."""
    for path in ("/api/health", "/api/shares"):
        assert "content-security-policy" not in client.get(path).headers


def test_embed_mode_drops_the_chrome_but_never_the_disclosure(client: TestClient,
                                                              live_share):
    full = client.get(f"/s/{live_share['token']}").text
    embedded = client.get(f"/s/{live_share['token']}?embed=1").text

    assert '<div class="brand">' in full
    assert '<div class="brand">' not in embedded      # header gone
    assert '<form id="f"' in embedded                 # composer stays

    # Article 50(1) does not stop applying because the assistant is in someone
    # else's page — if anything this is the case it was written for. Static
    # markup, ahead of the script, exactly as on the standalone page.
    assert share_page.DISCLOSURE in embedded
    assert embedded.index(share_page.DISCLOSURE) < embedded.index("<script>")


def test_interpolated_values_stay_inside_their_js_string_literals():
    """The brand is an admin-set white-label string and the token is arbitrary
    text as far as this function knows. Both land in a JavaScript literal in a
    file served to a client's visitors, so quoting is the whole defence."""
    hostile = '";alert(1);//'
    body = share_page.embed_script("cfs_x", brand=hostile, accent="#000")

    line = next(ln for ln in body.splitlines()
                if ln.strip().startswith("var LAUNCHER"))
    # Parses back as the same string ⇒ it never stopped being data.
    assert json.loads(line.split("=", 1)[1].strip().rstrip(";")) == hostile


# --------------------------------------------------------------------------
# expiry field naming
# --------------------------------------------------------------------------

@pytest.mark.parametrize("body, expires", [
    ({"expires_days": 1}, True),
    ({"ttl_days": 1}, True),                       # deprecated alias
    ({"expires_days": 1, "ttl_days": 9}, True),    # canonical wins
    ({}, False),
])
def test_expiry_accepts_the_canonical_name_and_the_deprecated_alias(
        client: TestClient, body, expires):
    r = client.post("/api/shares", json={"label": "x", "kb_scope": "org", **body})
    assert r.status_code == 201, r.text
    created = r.json()

    if not expires:
        assert created["expires_at"] is None
    else:
        # One day out either way — the alias must not mean something different
        # from the name that replaced it.
        assert created["expires_at"] - created["created_at"] == pytest.approx(86400)


# --------------------------------------------------------------------------
# visitor transcripts
# --------------------------------------------------------------------------

def _ask(client: TestClient, share: dict, text: str, conversation_id: str = "") -> dict:
    """One visitor turn; returns the events keyed by type for readability."""
    r = client.post(f"/api/public/share/{share['token']}/message",
                    json={"text": text, "conversation_id": conversation_id})
    assert r.status_code == 200, r.text
    events = _stream_events(r)
    return {"meta": events[0], "events": events, "last": events[-1],
            "conversation_id": events[0]["conversation_id"]}


def test_transcripts_show_what_visitors_actually_asked(client: TestClient, live_share):
    first = _ask(client, live_share, "how do deployments work?")
    _ask(client, live_share, "and rollbacks?", first["conversation_id"])
    _ask(client, live_share, "unrelated question")

    listed = client.get(f"/api/shares/{live_share['share_id']}/conversations")
    assert listed.status_code == 200, listed.text
    rows = listed.json()

    assert len(rows) == 2
    row = next(r for r in rows if r["conversation_id"] == first["conversation_id"])
    assert row["turns"] == 2
    assert row["first_question"] == "how do deployments work?"
    assert row["started_at"] <= row["last_at"]


def test_a_transcript_returns_the_whole_conversation(client: TestClient, live_share):
    convo = _ask(client, live_share, "what is in the handbook?")

    r = client.get(f"/api/shares/{live_share['share_id']}"
                   f"/conversations/{convo['conversation_id']}")
    assert r.status_code == 200, r.text
    body = r.json()

    assert body["conversation_id"] == convo["conversation_id"]
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
    assert body["messages"][0]["content"] == "what is in the handbook?"
    assert body["messages"][0]["ts"] <= body["messages"][1]["ts"]


def test_a_transcript_cannot_be_read_through_the_wrong_share(client: TestClient,
                                                             live_share):
    """Same ownership check as the public endpoint, pointed the other way: a
    conversation id must not be a way into chat this share never started."""
    other = client.post("/api/shares",
                        json={"label": "Other", "kb_scope": "org"}).json()
    convo = _ask(client, live_share, "hello")

    assert client.get(f"/api/shares/{other['share_id']}"
                      f"/conversations/{convo['conversation_id']}").status_code == 404
    assert client.get(f"/api/shares/{live_share['share_id']}"
                      "/conversations/made-up").status_code == 404


def test_transcripts_require_admin(client: TestClient, live_share):
    viewer = client.post("/api/keys", json={"name": "v", "role": "viewer"}).json()
    headers = {"Authorization": f"Bearer {viewer['token']}"}

    for path in (f"/api/shares/{live_share['share_id']}/conversations",
                 f"/api/shares/{live_share['share_id']}/leads"):
        assert client.get(path, headers=headers).status_code == 403


# --------------------------------------------------------------------------
# unanswerable turns and lead capture
# --------------------------------------------------------------------------

class _ScriptedLLM:
    """Streams a fixed reply in the exact chunks it is handed.

    Lets a test split the sentinel across chunk boundaries the way a real
    provider does — the case where a naive filter shows `[[NO_` to a visitor.
    """

    name = "fake"

    def __init__(self, *chunks: str):
        self.chunks = chunks

    def complete(self, system, messages, max_tokens=4096, temperature=0.2):
        return "".join(self.chunks)

    def stream(self, system, messages, max_tokens=4096, temperature=0.2):
        yield from self.chunks


def test_shared_prompt_asks_for_the_no_answer_marker():
    assert NO_ANSWER_SENTINEL in SHARED_CHAT_SYSTEM
    # And it is described as a marker to emit, not as text to say out loud.
    assert "on the final line" in SHARED_CHAT_SYSTEM


@pytest.mark.parametrize("chunks", [
    ("I can't find that in the material.\n", NO_ANSWER_SENTINEL),
    ("I can't find that in the material.\n[[NO_", "ANSWER]]"),       # split marker
    ("I can't find that in the material.\n[[NO_ANSWER", "]]\n"),
])
def test_the_sentinel_never_reaches_the_visitor_however_it_is_chunked(
        container, chunks):
    convo = container.chat.create(None, title="share test")
    container.chat.llm = _ScriptedLLM(*chunks)
    outcome: dict = {}

    shown = "".join(container.chat.send_shared_stream(
        convo["id"], "something obscure", outcome=outcome))

    assert outcome["no_answer"] is True
    assert shown == "I can't find that in the material."
    # Not in the deltas, and not in what the operator reads back later either.
    stored = container.chat.history(convo["id"])[-1]["content"]
    assert "NO_ANSWER" not in stored and "[[" not in stored


def test_a_bracketed_answer_is_not_mistaken_for_the_marker(container):
    """`[` is held back mid-stream in case a sentinel follows. It has to be
    released again when it turns out to be prose."""
    convo = container.chat.create(None, title="share test")
    container.chat.llm = _ScriptedLLM("See [[note", "s]] in the guide [KB:org:x]")
    outcome: dict = {}

    shown = "".join(container.chat.send_shared_stream(
        convo["id"], "where?", outcome=outcome))

    assert shown == "See [[notes]] in the guide [KB:org:x]"
    assert outcome["no_answer"] is False


def test_split_sentinel_holds_back_only_what_could_become_a_marker():
    assert _split_sentinel("all done") == ("all done", "")
    assert _split_sentinel("answer\n[[NO_") == ("answer", "\n[[NO_")
    # Trailing whitespace is held too: it may be the newline before a marker,
    # and it costs nothing to release it with whatever comes next.
    assert _split_sentinel(f"answer\n{NO_ANSWER_SENTINEL}") == ("answer", "\n")
    # End of stream: a truncated marker is dropped rather than shown.
    assert _split_sentinel("answer\n[[NO_", final=True) == ("answer\n[[NO_", "")


def test_an_answered_turn_reports_no_answer_false(client: TestClient, live_share):
    turn = _ask(client, live_share, "what is in the handbook?")

    assert turn["last"] == {"type": "done", "no_answer": False,
                            "capture_leads": True, "citations": []}


def test_an_unanswered_turn_flags_the_done_event(client: TestClient, container,
                                                 live_share):
    container.chat.llm = _ScriptedLLM(f"No idea.\n{NO_ANSWER_SENTINEL}")

    turn = _ask(client, live_share, "what is your pricing?")

    assert turn["last"]["no_answer"] is True
    assert all("NO_ANSWER" not in e.get("text", "") for e in turn["events"])
    # The flag outlives the request via the turn's step trace, which is how the
    # lead endpoint later recovers which question went unanswered.
    steps = container.chat.history(turn["conversation_id"])[-1]["steps"]
    assert any(s["kind"] == NO_ANSWER_STEP for s in steps)


# --------------------------------------------------------------------------
# citations on the done event
# --------------------------------------------------------------------------

def test_done_event_carries_the_sources_the_answer_was_grounded_on(
        client: TestClient, container, live_share):
    container.knowledge.add("org", "Org handbook",
                            "Deployments use blue-green rollout.",
                            source={"kind": "crawl",
                                    "url": "https://acme.example/handbook"})

    turn = _ask(client, live_share, "how do deployments work?")

    cites = turn["last"]["citations"]
    assert cites and cites[0]["title"] == "Org handbook"
    assert cites[0]["url"] == "https://acme.example/handbook"
    assert cites[0]["scope"] == "org" and cites[0]["id"]
    # Once, at the end — never smeared across the deltas.
    assert all("citations" not in e for e in turn["events"][:-1])


def test_citations_are_one_chip_per_document_not_per_chunk(
        client: TestClient, container, live_share):
    """Retrieval is chunk-level, so a long document is several hits. A visitor
    should see the document once."""
    long_doc = "\n\n".join(
        f"## Section {i}\n\nDeployments use blue-green rollout, step {i}. "
        "Rollbacks flip the router back to the previous colour." for i in range(12))
    container.knowledge.add("org", "Org handbook", long_doc,
                            source={"kind": "crawl", "url": "https://acme.example/h"})

    cites = _ask(client, live_share, "how do deployments work?")["last"]["citations"]

    assert len(cites) == 1
    assert cites[0]["id"]


def test_citations_are_empty_when_nothing_was_retrieved(client: TestClient,
                                                        live_share):
    assert _ask(client, live_share, "anything at all?")["last"]["citations"] == []


def test_a_source_without_a_crawl_origin_still_gets_a_citation(
        client: TestClient, container, live_share):
    """A note typed into the knowledge base has no URL. That is a chip with no
    link, not a missing source."""
    container.knowledge.add("org", "Org handbook", "Deployments use blue-green.")

    cites = _ask(client, live_share, "how do deployments work?")["last"]["citations"]

    assert cites and cites[0]["url"] == ""


def test_citations_never_leak_a_scope_the_link_was_not_granted(
        client: TestClient, container, live_share):
    """The same boundary the prompt has: the chips must not name a document a
    visitor was never allowed to see."""
    container.knowledge.add("org", "Org handbook", "Deployments use blue-green rollout.")
    container.knowledge.add("personal", "Private notes",
                            "Deployments use blue-green rollout.")

    cites = _ask(client, live_share, "how do deployments work?")["last"]["citations"]

    assert cites
    assert all(row["scope"] == "org" for row in cites)
    assert all(row["title"] != "Private notes" for row in cites)


def test_a_lead_records_the_question_the_material_could_not_answer(
        client: TestClient, container, live_share):
    container.chat.llm = _ScriptedLLM(f"No idea.\n{NO_ANSWER_SENTINEL}")
    turn = _ask(client, live_share, "what does the enterprise plan cost?")

    r = client.post(f"/api/public/share/{live_share['token']}/lead",
                    json={"conversation_id": turn["conversation_id"],
                          "email": "buyer@acme.test", "note": "urgent"})
    assert r.status_code == 201, r.text
    assert r.json() == {"ok": True}

    leads = client.get(f"/api/shares/{live_share['share_id']}/leads").json()
    assert len(leads) == 1
    assert leads[0]["email"] == "buyer@acme.test"
    assert leads[0]["note"] == "urgent"
    # Taken from the server-side trace, not from the browser: the point of the
    # field is what the *material* was missing.
    assert leads[0]["question"] == "what does the enterprise plan cost?"
    assert leads[0]["conversation_id"] == turn["conversation_id"]
    assert leads[0]["id"]


def test_a_lead_cannot_be_attached_to_another_shares_conversation(
        client: TestClient, live_share):
    other = client.post("/api/shares",
                        json={"label": "Other", "kb_scope": "org"}).json()
    turn = _ask(client, live_share, "hello")

    r = client.post(f"/api/public/share/{other['token']}/lead",
                    json={"conversation_id": turn["conversation_id"],
                          "email": "someone@acme.test"})

    assert r.status_code == 404
    assert client.get(f"/api/shares/{other['share_id']}/leads").json() == []


@pytest.mark.parametrize("email", ["", "not-an-email", "a@b", "two@@at.test",
                                   "spaced out@acme.test", "x" * 250 + "@a.test"])
def test_a_lead_needs_an_address_that_could_receive_mail(client: TestClient,
                                                         live_share, email):
    turn = _ask(client, live_share, "hello")
    r = client.post(f"/api/public/share/{live_share['token']}/lead",
                    json={"conversation_id": turn["conversation_id"],
                          "email": email})
    assert r.status_code == 422


def test_a_lead_note_is_capped(client: TestClient, live_share):
    turn = _ask(client, live_share, "hello")
    r = client.post(f"/api/public/share/{live_share['token']}/lead",
                    json={"conversation_id": turn["conversation_id"],
                          "email": "a@acme.test", "note": "x" * 5000})
    assert r.status_code == 422


def test_lead_submissions_are_bounded_per_conversation(client: TestClient,
                                                       live_share):
    """There is no rate limit in front of this endpoint, so the per-conversation
    cap is the only thing between a script and unbounded rows."""
    turn = _ask(client, live_share, "hello")
    body = {"conversation_id": turn["conversation_id"], "email": "a@acme.test"}

    for _ in range(MAX_LEADS_PER_CONVERSATION):
        assert client.post(f"/api/public/share/{live_share['token']}/lead",
                           json=body).status_code == 201
    assert client.post(f"/api/public/share/{live_share['token']}/lead",
                       json=body).status_code == 422


def test_the_audit_trail_records_the_lead_without_the_address(
        client: TestClient, container, live_share):
    turn = _ask(client, live_share, "hello")
    client.post(f"/api/public/share/{live_share['token']}/lead",
                json={"conversation_id": turn["conversation_id"],
                      "email": "buyer@acme.test"})

    trail = json.dumps(container.audit.list(limit=50))
    assert "/api/public/share/lead" in trail
    # Personal data belongs in the one row that can later be deleted, not in an
    # append-only trail that outlives it.
    assert "buyer@acme.test" not in trail


def test_capture_leads_off_removes_the_form_and_closes_the_endpoint(
        client: TestClient, container):
    share = client.post("/api/shares", json={"label": "Internal", "kb_scope": "org",
                                             "capture_leads": False}).json()
    assert share["capture_leads"] is False

    page = client.get(f"/s/{share['token']}").text
    assert 'id="lead"' not in page          # absent from the DOM, not hidden in it

    container.chat.llm = _ScriptedLLM(f"No idea.\n{NO_ANSWER_SENTINEL}")
    turn = _ask(client, share, "what does it cost?")
    assert turn["last"]["capture_leads"] is False

    r = client.post(f"/api/public/share/{share['token']}/lead",
                    json={"conversation_id": turn["conversation_id"],
                          "email": "buyer@acme.test"})
    assert r.status_code == 403


def test_capture_leads_defaults_on_and_survives_resolve(client: TestClient,
                                                        container, live_share):
    assert live_share["capture_leads"] is True
    assert container.shares.resolve(live_share["token"])["capture_leads"] is True

    page = client.get(f"/s/{live_share['token']}").text
    assert 'id="lead"' in page
    # Escaped like every other interpolated string on this page.
    assert html.escape(share_page.LEAD_INTRO) in page


def test_a_share_minted_before_lead_capture_existed_still_resolves(container):
    """No migration was run for `capture_leads`; old rows must read as enabled
    rather than as missing."""
    rec = container.shares.create("Legacy", kb_scope="org")
    stored = container.shares.store.get(ShareService.COLLECTION,
                                        ShareService._hash(rec["token"]))
    del stored["capture_leads"]
    container.shares.store.put(ShareService.COLLECTION, stored["id"], stored)

    assert container.shares.resolve(rec["token"])["capture_leads"] is True
    assert container.shares.list()[0]["capture_leads"] is True


def test_share_list_counts_conversations_and_leads(client: TestClient, container,
                                                   live_share):
    container.chat.llm = _ScriptedLLM(f"No idea.\n{NO_ANSWER_SENTINEL}")
    turn = _ask(client, live_share, "what does it cost?")
    _ask(client, live_share, "a second conversation")
    client.post(f"/api/public/share/{live_share['token']}/lead",
                json={"conversation_id": turn["conversation_id"],
                      "email": "buyer@acme.test"})

    listed = client.get("/api/shares").json()
    assert len(listed) == 1
    assert listed[0]["conversations"] == 2
    assert listed[0]["leads"] == 1


def test_counts_are_scoped_to_their_own_share(client: TestClient, live_share):
    other = client.post("/api/shares",
                        json={"label": "Other", "kb_scope": "org"}).json()
    _ask(client, live_share, "hello")

    listed = {row["share_id"]: row for row in client.get("/api/shares").json()}
    assert listed[live_share["share_id"]]["conversations"] == 1
    assert listed[other["share_id"]]["conversations"] == 0
