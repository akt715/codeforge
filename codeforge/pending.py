"""Generic pending-action store: durable "propose then approve" records for
chat-driven actions the user must confirm before they take effect.

Kept deliberately generic so more than one feature can share it. Part 1 uses
kind="flow_draft" (a workflow the agent designed but has not persisted to the
FlowStore yet); Part 2 will reuse the same store for connector-write approvals
(kind="connector_write", etc.). Each record:

    {id, conversation_id, kind, payload, created_at, status}

where status is one of pending | saved | discarded. Records live in a document
store (same purpose router as everything else — see container.py); the caller
owns the payload shape per kind.
"""

from __future__ import annotations

import time
import uuid

from codeforge.storage.base import DocumentStore

COLLECTION = "pending_actions"

PENDING = "pending"
SAVED = "saved"
DISCARDED = "discarded"


class PendingActions:
    """CRUD over pending actions, namespaced by (conversation_id, kind). The
    store is generic; callers stamp `kind` and put whatever they need under
    `payload`."""

    def __init__(self, store: DocumentStore):
        self.store = store

    def create(self, conversation_id: str, kind: str, payload: dict) -> dict:
        """Record a new pending action. Returns the stored document."""
        action_id = uuid.uuid4().hex[:12]
        return self.store.put(COLLECTION, action_id, {
            "conversation_id": conversation_id,
            "kind": kind,
            "payload": payload,
            "status": PENDING,
            "created_at": time.time(),
        })

    def get(self, action_id: str) -> dict | None:
        return self.store.get(COLLECTION, action_id)

    def list(self, conversation_id: str, kind: str | None = None,
             status: str | None = None) -> list[dict]:
        """Actions for a conversation, newest first. Optionally filter by kind
        and/or status."""
        filters: dict = {"conversation_id": conversation_id}
        if kind is not None:
            filters["kind"] = kind
        if status is not None:
            filters["status"] = status
        return self.store.find(COLLECTION, filters=filters, limit=200)

    def set_status(self, action_id: str, status: str) -> dict:
        """Transition an action to a new terminal status. Returns the updated
        document. Raises KeyError if the action does not exist."""
        doc = self.store.get(COLLECTION, action_id)
        if doc is None:
            raise KeyError(f"pending action {action_id} not found")
        doc["status"] = status
        return self.store.put(COLLECTION, action_id, doc)

    def delete_for_conversation(self, conversation_id: str) -> int:
        """Remove every action belonging to a conversation. Returns the count.

        Called when a conversation is deleted. These records are only ever
        addressed through their conversation, so leaving them behind would
        create rows nothing can reach, read or approve — and one of the kinds
        here is a *connector write awaiting approval*, which should not outlive
        the conversation that proposed it.
        """
        removed = 0
        for doc in self.store.find(COLLECTION,
                                   filters={"conversation_id": conversation_id},
                                   limit=1000):
            if self.store.delete(COLLECTION, doc["id"]):
                removed += 1
        return removed

    def supersede_pending(self, conversation_id: str, kind: str) -> list[str]:
        """Discard every still-pending action of `kind` in a conversation (used
        when a fresh proposal replaces an in-flight one). Returns the ids
        discarded."""
        superseded: list[str] = []
        for doc in self.list(conversation_id, kind=kind, status=PENDING):
            self.set_status(doc["id"], DISCARDED)
            superseded.append(doc["id"])
        return superseded
