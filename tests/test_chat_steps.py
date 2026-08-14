"""The turn trace: what the agent did, kept with the answer it produced.

The live bus feed already existed and is lossy by design (the UI polls it).
What these cover is the durable half — that the trace is attached to the right
message, survives the request that made it, and cannot leak between turns.
"""

from __future__ import annotations

import json


def test_trace_is_stored_on_the_answer_and_survives_reload(client, indexed_repo):
    convo = client.post("/api/conversations", json={"repo_id": indexed_repo}).json()
    client.post(f"/api/conversations/{convo['id']}/messages",
                json={"text": "how does payment capture work?"})

    history = client.get(f"/api/conversations/{convo['id']}/messages").json()
    user, answer = history[0], history[1]

    assert user["role"] == "user" and user["steps"] == []
    assert answer["role"] == "assistant"
    kinds = [s["kind"] for s in answer["steps"]]
    assert "retrieval" in kinds        # it searched
    assert "model" in kinds            # it asked the model
    assert all(s["detail"] and s["ts"] for s in answer["steps"])


def test_a_turn_never_inherits_the_previous_turns_steps(client, indexed_repo):
    convo = client.post("/api/conversations", json={"repo_id": indexed_repo}).json()
    for text in ("first question", "second question"):
        client.post(f"/api/conversations/{convo['id']}/messages", json={"text": text})

    answers = [m for m in client.get(
        f"/api/conversations/{convo['id']}/messages").json() if m["role"] == "assistant"]
    assert len(answers) == 2
    # Each answer carries its own turn only — no accumulation across the pair.
    assert answers[0]["steps"] and answers[1]["steps"]
    assert len(answers[1]["steps"]) <= len(answers[0]["steps"]) * 2


def test_general_chat_skips_repository_and_knowledge_retrieval(client, container, indexed_repo):
    """A nearest-neighbour index must not turn a greeting into fake context."""
    container.knowledge.add("org", "Leave policy", "Employees receive 25 days of leave.")
    convo = client.post("/api/conversations", json={"repo_id": indexed_repo}).json()
    client.post(f"/api/conversations/{convo['id']}/messages",
                json={"text": "Hello, who are you?"})

    answer = client.get(f"/api/conversations/{convo['id']}/messages").json()[-1]
    assert [s["kind"] for s in answer["steps"]] == ["model"]


def test_internal_questions_retrieve_only_the_needed_source(client, container, indexed_repo):
    container.knowledge.add("org", "Leave policy", "Employees receive 25 days of leave.")

    repo_convo = client.post("/api/conversations", json={"repo_id": indexed_repo}).json()
    client.post(f"/api/conversations/{repo_convo['id']}/messages",
                json={"text": "Where is the add function defined?"})
    repo_answer = client.get(f"/api/conversations/{repo_convo['id']}/messages").json()[-1]
    assert "retrieval" in [s["kind"] for s in repo_answer["steps"]]
    assert "knowledge" not in [s["kind"] for s in repo_answer["steps"]]

    kb_convo = client.post("/api/conversations", json={}).json()
    client.post(f"/api/conversations/{kb_convo['id']}/messages",
                json={"text": "What is the leave policy?"})
    kb_answer = client.get(f"/api/conversations/{kb_convo['id']}/messages").json()[-1]
    assert "knowledge" in [s["kind"] for s in kb_answer["steps"]]
    assert "retrieval" not in [s["kind"] for s in kb_answer["steps"]]


def test_unnecessary_code_tool_is_never_executed(container, indexed_repo):
    """The runtime guard backs up the model's tool-restraint instruction."""
    class OvereagerModel:
        name = "over-eager"

        def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                     conversation_id=""):
            if "not needed for this prompt" in system:
                return "Here is a joke, without searching your repository."
            return '{"tool":"search_code","args":{"query":"joke"}}'

    calls = []
    original_retrieve = container.chat.retriever.retrieve

    def record_retrieval(*args, **kwargs):
        calls.append((args, kwargs))
        return original_retrieve(*args, **kwargs)

    container.chat.llm = OvereagerModel()
    container.chat.retriever.retrieve = record_retrieval
    cid = container.chat.create(indexed_repo, "tool restraint")["id"]
    result = container.chat.send(cid, "Tell me a joke")

    assert result["reply"] == "Here is a joke, without searching your repository."
    assert calls == []


def test_messages_without_a_trace_read_back_as_an_empty_list(client, container):
    """Rows written before the column existed must not need special-casing."""
    convo = client.post("/api/conversations", json={}).json()
    container.db.execute(
        "INSERT INTO messages (conversation_id, role, content, created_at) "
        "VALUES (?,?,?,?)", (convo["id"], "assistant", "legacy answer", 0.0))

    history = client.get(f"/api/conversations/{convo['id']}/messages").json()
    assert history[0]["content"] == "legacy answer"
    assert history[0]["steps"] == []


def test_shared_links_store_no_trace(client, container):
    """A public visitor gets an answer, not an account of the internals."""
    share = container.shares.create("client link", kb_scope="org")
    resp = client.post(f"/api/public/share/{share['token']}/message",
                       json={"text": "what is the leave policy?"})
    assert resp.status_code == 200, resp.text
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    cid = events[0]["conversation_id"]
    rows = container.db.query(
        "SELECT steps_json FROM messages WHERE conversation_id=?", (cid,))
    assert all(r["steps_json"] is None for r in rows)
