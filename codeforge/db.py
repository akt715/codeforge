"""SQLite bootstrap shared by the lightweight backends and platform state.

Platform state (repos, pipeline runs, workflows, conversations) always lives
in SQLite — it is small and relational. The *graph* and *vector* stores are
pluggable; their SQLite implementations reuse this same database file so the
lightweight mode is a single portable file.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS repos (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT,
    local_path TEXT NOT NULL,
    default_branch TEXT DEFAULT 'main',
    last_indexed_commit TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL REFERENCES repos(id),
    kind TEXT NOT NULL,               -- full | incremental
    status TEXT NOT NULL,             -- pending|running|paused|stopping|stopped|cancelled|completed|failed
    total_files INTEGER DEFAULT 0,
    current_file TEXT,
    current_stage TEXT,
    error TEXT,
    started_at REAL,
    finished_at REAL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS file_tasks (
    run_id TEXT NOT NULL REFERENCES pipeline_runs(id),
    path TEXT NOT NULL,
    status TEXT NOT NULL,             -- pending|processing|completed|failed|skipped
    stage TEXT,
    error TEXT,
    attempts INTEGER DEFAULT 0,
    duration_ms INTEGER,
    PRIMARY KEY (run_id, path)
);
CREATE INDEX IF NOT EXISTS idx_file_tasks_status ON file_tasks(run_id, status);

CREATE TABLE IF NOT EXISTS workflows (
    id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL REFERENCES repos(id),
    goal TEXT NOT NULL,
    state TEXT NOT NULL,
    plan_json TEXT,
    diff_text TEXT,
    validation_json TEXT,
    review_json TEXT,
    pr_json TEXT,
    branch TEXT,
    error TEXT,
    attempts INTEGER DEFAULT 0,
    context_sources_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id TEXT NOT NULL REFERENCES workflows(id),
    ts REAL NOT NULL,
    from_state TEXT,
    to_state TEXT,
    detail TEXT
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    repo_id TEXT,
    title TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS kv_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

# Columns added after a table's original CREATE TABLE shipped. `CREATE TABLE
# IF NOT EXISTS` only guards table creation, not column additions, so an
# existing DB file needs an explicit (idempotent) ALTER TABLE.
_ADDED_COLUMNS = [
    ("workflows", "context_sources_json", "TEXT"),
    # The agent's own account of a turn — retrieval, tool calls, model rounds.
    # Nullable and JSON rather than a table: it is display-only provenance
    # attached to exactly one message, never queried across messages.
    ("messages", "steps_json", "TEXT"),
]


class Database:
    """Thread-safe SQLite wrapper (WAL mode, one connection per thread)."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_lock = threading.Lock()
        with self._init_lock:
            conn = self.conn()
            conn.executescript(SCHEMA)
            for table, col, coltype in _ADDED_COLUMNS:
                try:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {coltype}")
                except sqlite3.OperationalError:
                    pass  # column already exists
            conn.commit()

    def conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            self._local.conn = conn
        return conn

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        conn = self.conn()
        cur = conn.execute(sql, params)
        conn.commit()
        return cur

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        conn = self.conn()
        conn.executemany(sql, rows)
        conn.commit()

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.conn().execute(sql, params).fetchall()

    def query_one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        return self.conn().execute(sql, params).fetchone()
