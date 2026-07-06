"""SQLite document store — the zero-dependency default for every document
purpose (prompts, memory, knowledge, audit). Reuses the shared platform
Database so lightweight mode stays a single portable file."""

from __future__ import annotations

import json
import time
from typing import Any

from codeforge.db import Database
from codeforge.storage.base import DocumentStore, register_document_store

_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    purpose TEXT NOT NULL,
    collection TEXT NOT NULL,
    id TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (purpose, collection, id)
);
CREATE INDEX IF NOT EXISTS idx_documents_scope ON documents(purpose, collection, updated_at);
"""


@register_document_store("sqlite")
class SqliteDocumentStore(DocumentStore):
    name = "sqlite"

    def __init__(self, settings=None, purpose: str = "default", db: Database | None = None):
        self.purpose = purpose
        self.db = db or Database(settings.db_path)
        self.db.conn().executescript(_TABLE_SQL)
        self.db.conn().commit()

    def put(self, collection: str, doc_id: str, doc: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        existing = self.db.query_one(
            "SELECT created_at FROM documents WHERE purpose=? AND collection=? AND id=?",
            (self.purpose, collection, doc_id))
        created = existing["created_at"] if existing else now
        stored = {**doc, "id": doc_id, "created_at": created, "updated_at": now}
        self.db.execute(
            "INSERT OR REPLACE INTO documents (purpose, collection, id, body, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (self.purpose, collection, doc_id, json.dumps(stored), created, now))
        return stored

    def get(self, collection: str, doc_id: str) -> dict[str, Any] | None:
        row = self.db.query_one(
            "SELECT body FROM documents WHERE purpose=? AND collection=? AND id=?",
            (self.purpose, collection, doc_id))
        return json.loads(row["body"]) if row else None

    def find(self, collection: str, filters: dict[str, Any] | None = None,
             limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        sql = "SELECT body FROM documents WHERE purpose=? AND collection=?"
        params: list[Any] = [self.purpose, collection]
        for field, value in (filters or {}).items():
            sql += " AND json_extract(body, ?) = ?"
            params.extend([f"$.{field}", value])
        sql += " ORDER BY updated_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        return [json.loads(r["body"]) for r in self.db.query(sql, tuple(params))]

    def delete(self, collection: str, doc_id: str) -> bool:
        cur = self.db.execute(
            "DELETE FROM documents WHERE purpose=? AND collection=? AND id=?",
            (self.purpose, collection, doc_id))
        return cur.rowcount > 0

    def count(self, collection: str) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM documents WHERE purpose=? AND collection=?",
            (self.purpose, collection))
        return row["n"] if row else 0
