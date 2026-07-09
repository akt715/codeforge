"""Reusable, named presets of workflow context sources.

A context config is just a saved list of context-source dicts (see
`agents/context_aggregator.py` for the shape) that a workflow can load by id
instead of re-picking sources every time — the spec's "share context
configurations across workflows." Lives in the 'context_configs' storage
purpose (DocumentStore), pluggable like prompts/knowledge/flows.
"""

from __future__ import annotations

import uuid
from typing import Any

from codeforge.storage.base import DocumentStore

COLLECTION = "context_configs"


class ContextConfigService:
    def __init__(self, store: DocumentStore):
        self.store = store

    def create(self, name: str, sources: list[dict[str, Any]]) -> dict:
        if not name.strip():
            raise ValueError("name is required")
        cid = uuid.uuid4().hex[:12]
        return self.store.put(COLLECTION, cid, {"name": name, "sources": sources})

    def get(self, config_id: str) -> dict:
        doc = self.store.get(COLLECTION, config_id)
        if not doc:
            raise KeyError(f"context config {config_id} not found")
        return doc

    def list(self, limit: int = 200) -> list[dict]:
        return self.store.find(COLLECTION, limit=limit)

    def update(self, config_id: str, name: str | None = None,
               sources: list[dict[str, Any]] | None = None) -> dict:
        head = self.get(config_id)
        return self.store.put(COLLECTION, config_id, {
            "name": name if name is not None else head["name"],
            "sources": sources if sources is not None else head["sources"],
        })

    def delete(self, config_id: str) -> bool:
        return self.store.delete(COLLECTION, config_id)
