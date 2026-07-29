"""SQLite vector store: float32 blobs + brute-force cosine.

Exact search is fine up to ~100k vectors (a few hundred ms). Beyond that,
plug in a real ANN store (Qdrant, pgvector) via register_vector_store.
"""

from __future__ import annotations

import array
import json
import sqlite3

from codeforge.db import Database
from codeforge.vector.base import (VectorHit, VectorStore,
                                   normalize_upsert_items, parse_metadata_json,
                                   register_vector_store)

VECTOR_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    node_id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    text TEXT NOT NULL,
    vector BLOB NOT NULL,
    dim INTEGER NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_emb_repo ON embeddings(repo_id);
"""

# `metadata` was added after this table's original CREATE TABLE shipped, so
# `CREATE TABLE IF NOT EXISTS` above only guards fresh installs — an existing
# DB file needs the column added explicitly. Same idiom as `db.py`'s
# `_ADDED_COLUMNS`: try the ALTER, swallow "duplicate column" once it exists.
_ADDED_COLUMNS = [("embeddings", "metadata", "TEXT NOT NULL DEFAULT '{}'")]


def _pack(vec: list[float]) -> bytes:
    return array.array("f", vec).tobytes()


def _unpack(blob: bytes) -> array.array:
    a = array.array("f")
    a.frombytes(blob)
    return a


@register_vector_store("sqlite")
class SqliteVectorStore(VectorStore):
    def __init__(self, settings=None, db: Database | None = None):
        self.db = db or Database(settings.db_path if settings else ":memory:")
        conn = self.db.conn()
        conn.executescript(VECTOR_SCHEMA)
        for table, col, coltype in _ADDED_COLUMNS:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {coltype}")
            except sqlite3.OperationalError:
                pass  # column already exists
        conn.commit()

    def upsert(self, repo_id: str, items: list) -> None:
        if not items:
            return
        rows = normalize_upsert_items(items)
        self.db.executemany(
            """INSERT INTO embeddings (node_id, repo_id, text, vector, dim, metadata)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(node_id) DO UPDATE SET
                 text=excluded.text, vector=excluded.vector, dim=excluded.dim,
                 metadata=excluded.metadata""",
            [(nid, repo_id, text[:4000], _pack(vec), len(vec), json.dumps(meta))
             for nid, text, vec, meta in rows],
        )

    def query(self, repo_id: str, vector: list[float], k: int = 10) -> list[VectorHit]:
        q = array.array("f", vector)
        hits: list[VectorHit] = []
        for row in self.db.query(
                "SELECT node_id, text, vector, metadata FROM embeddings WHERE repo_id=?",
                (repo_id,)):
            v = _unpack(row["vector"])
            if len(v) != len(q):
                continue
            score = sum(a * b for a, b in zip(q, v))  # vectors stored L2-normalized
            hits.append(VectorHit(node_id=row["node_id"], score=score, text=row["text"],
                                  metadata=parse_metadata_json(row["metadata"])))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def delete(self, repo_id: str, node_ids: list[str]) -> None:
        if not node_ids:
            return
        placeholders = ",".join("?" * len(node_ids))
        self.db.execute(
            f"DELETE FROM embeddings WHERE repo_id=? AND node_id IN ({placeholders})",
            (repo_id, *node_ids))

    def delete_repo(self, repo_id: str) -> None:
        self.db.execute("DELETE FROM embeddings WHERE repo_id=?", (repo_id,))

    def count(self, repo_id: str) -> int:
        row = self.db.query_one("SELECT COUNT(*) c FROM embeddings WHERE repo_id=?", (repo_id,))
        return row["c"] if row else 0

    def delete_by_path_prefix(self, repo_id: str, node_id_prefix: str) -> None:
        self.db.execute("DELETE FROM embeddings WHERE repo_id=? AND node_id LIKE ?",
                        (repo_id, node_id_prefix + "%"))
