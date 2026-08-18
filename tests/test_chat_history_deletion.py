"""Deleting chat history: one conversation, or all of them.

The interesting cases here are the ones where a naive implementation looks
correct and is not — a foreign key with no cascade, a listing capped at 50, and
conversations that belong to a visitor rather than to the operator doing the
clearing.
"""

from __future__ import annotations

import pytest


def _conversation(container, title="c", repo_id=None, messages=2):
    convo = container.chat.create(repo_id, title)
    for i in range(messages):
        container.db.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) "
            "VALUES (?,?,?,?)",
            (convo["id"], "user" if i % 2 == 0 else "assistant", f"m{i}", 1.0))
    return convo["id"]


def _count(container, table, cid):
    row = container.db.query_one(
        f"SELECT COUNT(*) AS n FROM {table} WHERE "
        f"{'id' if table == 'conversations' else 'conversation_id'}=?", (cid,))
    return int(row["n"])


# ---------------- single delete ---------------------------------------------

def test_delete_removes_the_conversation_and_its_messages(container):
    """The FK on messages has no ON DELETE CASCADE and foreign_keys is ON, so
    deleting the parent first raises rather than orphaning. This fails loudly
    if the delete order is ever reversed."""
    cid = _conversation(container, messages=3)
    assert _count(container, "messages", cid) == 3

    result = container.chat.delete(cid)

    assert result["deleted"] is True and result["messages"] == 3
    assert _count(container, "conversations", cid) == 0
    assert _count(container, "messages", cid) == 0


def test_delete_removes_pending_actions(container):
    """A connector write awaiting approval must not outlive the conversation
    that proposed it — it would be unreachable and unapprovable."""
    cid = _conversation(container)
    container.pending_actions.create(cid, "connector_write", {"tool": "send_email"})
    container.pending_actions.create(cid, "flow_draft", {"name": "x"})
    assert len(container.pending_actions.list(cid)) == 2

    result = container.chat.delete(cid)

    assert result["pending_actions"] == 2
    assert container.pending_actions.list(cid) == []


def test_delete_removes_the_share_binding(container):
    cid = _conversation(container)
    container.shares.bind_conversation("share_abc", cid)
    assert container.shares.owns_conversation("share_abc", cid) is True

    result = container.chat.delete(cid)

    assert result["share_binding_removed"] is True
    # Otherwise the share keeps claiming a transcript that no longer exists.
    assert container.shares.owns_conversation("share_abc", cid) is False


def test_delete_unknown_conversation_raises(container):
    with pytest.raises(KeyError, match="no conversation"):
        container.chat.delete("nope")


def test_deleting_one_leaves_the_others_untouched(container):
    keep, drop = _conversation(container, "keep"), _conversation(container, "drop")
    container.chat.delete(drop)

    assert _count(container, "conversations", keep) == 1
    assert _count(container, "messages", keep) == 2


# ---------------- bulk clear -------------------------------------------------

def test_clear_deletes_every_conversation(container):
    ids = [_conversation(container, f"c{i}") for i in range(5)]

    result = container.chat.clear()

    assert result["deleted"] == 5
    assert result["messages"] == 10
    assert all(_count(container, "conversations", cid) == 0 for cid in ids)


def test_clear_goes_past_the_fifty_row_listing_cap(container):
    """`list()` caps at 50 for the conversation picker. Clearing through it
    would delete the newest 50 and silently strand the rest — the worst
    outcome for an action whose whole promise is that nothing is left."""
    ids = [_conversation(container, f"c{i}", messages=0) for i in range(60)]
    assert len(container.chat.list()) == 50          # the cap is real

    result = container.chat.clear()

    assert result["deleted"] == 60
    assert container.chat.list() == []
    assert all(_count(container, "conversations", cid) == 0 for cid in ids)


def test_clear_spares_shared_conversations_by_default(container):
    mine = _conversation(container, "mine")
    visitor = _conversation(container, "from a share link")
    container.shares.bind_conversation("share_abc", visitor)

    result = container.chat.clear()

    assert result["deleted"] == 1 and result["preserved_shared"] == 1
    assert _count(container, "conversations", mine) == 0
    # A visitor's conversation carries a captured lead; clearing your own
    # history must not destroy someone else's enquiry.
    assert _count(container, "conversations", visitor) == 1


def test_clear_can_include_shared_when_asked_explicitly(container):
    visitor = _conversation(container, "from a share link")
    container.shares.bind_conversation("share_abc", visitor)

    result = container.chat.clear(include_shared=True)

    assert result["deleted"] == 1 and result["preserved_shared"] == 0
    assert _count(container, "conversations", visitor) == 0


def test_clear_is_scoped_by_repo(container):
    a = _conversation(container, "repo-a", repo_id="repo_a")
    b = _conversation(container, "repo-b", repo_id="repo_b")
    none = _conversation(container, "global")

    result = container.chat.clear(repo_id="repo_a")

    assert result["deleted"] == 1 and result["scope"] == "repo_a"
    assert _count(container, "conversations", a) == 0
    assert _count(container, "conversations", b) == 1
    assert _count(container, "conversations", none) == 1


def test_clear_on_an_empty_history_is_a_no_op(container):
    assert container.chat.clear()["deleted"] == 0


# ---------------- API --------------------------------------------------------

def test_delete_endpoint_removes_and_audits(client, container):
    cid = _conversation(container)

    body = client.delete(f"/api/conversations/{cid}")
    assert body.status_code == 200 and body.json()["deleted"] is True

    assert client.get(f"/api/conversations/{cid}/messages").json() == []
    assert any(e["action"] == "DELETE /api/conversations/{id}"
               for e in container.audit.list())


def test_delete_endpoint_404s_on_unknown_conversation(client):
    assert client.delete("/api/conversations/nope").status_code == 404


def test_clear_endpoint_requires_the_confirm_token(client, container):
    """A destructive bulk action reachable by a bare DELETE is one stray fetch
    away from wiping the history; no dialog protects the endpoint itself."""
    cid = _conversation(container)

    assert client.delete("/api/conversations").status_code == 422
    assert client.delete("/api/conversations?confirm=yes").status_code == 422
    assert _count(container, "conversations", cid) == 1      # nothing happened


def test_clear_endpoint_clears_and_audits(client, container):
    _conversation(container)
    _conversation(container)

    body = client.delete("/api/conversations?confirm=delete")

    assert body.status_code == 200 and body.json()["deleted"] == 2
    assert client.get("/api/conversations").json() == []
    assert any(e["action"] == "DELETE /api/conversations"
               for e in container.audit.list())


def test_clear_endpoint_honours_repo_and_shared_flags(client, container):
    visitor = _conversation(container, repo_id="repo_a")
    container.shares.bind_conversation("share_abc", visitor)

    spared = client.delete("/api/conversations?repo_id=repo_a&confirm=delete").json()
    assert spared["deleted"] == 0 and spared["preserved_shared"] == 1

    taken = client.delete(
        "/api/conversations?repo_id=repo_a&include_shared=true&confirm=delete").json()
    assert taken["deleted"] == 1
