"""Cache backends: in-process TTL cache (default) and a SQLite-persisted one.
Redis registers here the same way when a deployment needs a shared cache."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from codeforge.db import Database
from codeforge.storage.base import CacheStore, register_cache


@register_cache("memory")
class MemoryCache(CacheStore):
    name = "memory"

    def __init__(self, settings=None, db=None):
        self._data: dict[str, tuple[Any, float | None]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            value, expires = entry
            if expires is not None and time.time() >= expires:
                del self._data[key]
                return None
            return value

    def set(self, key: str, value: Any, ttl_seconds: float | None = None) -> None:
        expires = time.time() + ttl_seconds if ttl_seconds else None
        with self._lock:
            self._data[key] = (value, expires)

    def delete(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS cache_entries (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    expires_at REAL
);
"""


@register_cache("sqlite")
class SqliteCache(CacheStore):
    """Survives restarts; values must be JSON-serializable."""

    name = "sqlite"

    def __init__(self, settings=None, db: Database | None = None):
        self.db = db or Database(settings.db_path)
        self.db.conn().executescript(_TABLE_SQL)
        self.db.conn().commit()

    def get(self, key: str) -> Any | None:
        row = self.db.query_one(
            "SELECT value, expires_at FROM cache_entries WHERE key=?", (key,))
        if row is None:
            return None
        if row["expires_at"] is not None and time.time() >= row["expires_at"]:
            self.delete(key)
            return None
        return json.loads(row["value"])

    def set(self, key: str, value: Any, ttl_seconds: float | None = None) -> None:
        expires = time.time() + ttl_seconds if ttl_seconds else None
        self.db.execute(
            "INSERT OR REPLACE INTO cache_entries (key, value, expires_at) VALUES (?, ?, ?)",
            (key, json.dumps(value), expires))

    def delete(self, key: str) -> None:
        self.db.execute("DELETE FROM cache_entries WHERE key=?", (key,))

    def clear(self) -> None:
        self.db.execute("DELETE FROM cache_entries")
