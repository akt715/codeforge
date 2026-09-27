"""SQLite bootstrap shared by the lightweight backends and platform state.

Platform state (repos, pipeline runs, workflows, conversations) always lives
in SQLite — it is small and relational. The *graph* and *vector* stores are
pluggable; their SQLite implementations reuse this same database file so the
lightweight mode is a single portable file.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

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

-- Hot-path indexes for the tables above. Every one of these backs a query the
-- UI polls: `WorkflowEngine.get` reads a workflow's timeline and latest
-- context row (once per workflow in a list — /api/attention lists 100), and
-- chat reads a conversation's messages on every turn. Without them each read
-- was a full scan of an append-only table, so the sidebar badge got slower
-- with every workflow ever run (365 ms at 2,000 workflows).
CREATE INDEX IF NOT EXISTS idx_wf_events_wf ON workflow_events(workflow_id, id);
CREATE INDEX IF NOT EXISTS idx_agent_memory_kind ON agent_memory(kind, id);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
CREATE INDEX IF NOT EXISTS idx_workflows_created ON workflows(created_at);
CREATE INDEX IF NOT EXISTS idx_workflows_repo ON workflows(repo_id, created_at);
CREATE INDEX IF NOT EXISTS idx_workflows_state ON workflows(state);
CREATE INDEX IF NOT EXISTS idx_pipeline_runs_repo ON pipeline_runs(repo_id, created_at);

-- Who decided each human gate of a coding workflow, and how. The timeline
-- (workflow_events) says *that* a gate was passed; this says *who* passed it,
-- with which role — the record an evidence pack signs and an auditor asks for.
CREATE TABLE IF NOT EXISTS workflow_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id TEXT NOT NULL,
    gate TEXT NOT NULL,              -- plan | diff | pr | (any, for reject/cancel)
    decision TEXT NOT NULL,          -- approved | rejected | cancelled
    actor TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_wf_decisions ON workflow_decisions(workflow_id, id);

-- Review juries (codeforge.trust.jury): the same diff judged by several
-- models. `diff_sha256` pins the verdict to the exact change it judged, so a
-- regenerated diff shows its old jury as stale instead of inheriting it.
CREATE TABLE IF NOT EXISTS workflow_juries (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    status TEXT NOT NULL,            -- running | completed | failed
    spec TEXT NOT NULL DEFAULT '',
    diff_sha256 TEXT NOT NULL DEFAULT '',
    result_json TEXT NOT NULL DEFAULT '{}',
    requested_by TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_wf_juries ON workflow_juries(workflow_id, created_at);

-- Evidence ledger (codeforge.trust.evidence): every evidence pack ever
-- issued, append-only and hash-chained — `entry_hash` covers the previous
-- entry's hash and this pack's signed payload, so deleting or editing a past
-- row breaks every link after it.
CREATE TABLE IF NOT EXISTS evidence_ledger (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id TEXT NOT NULL,
    body_sha256 TEXT NOT NULL,       -- the evidence itself, minus issuance metadata
    payload_sha256 TEXT NOT NULL,    -- sha256 of the canonical signed payload
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    key_id TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    pack_json TEXT NOT NULL,
    issued_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evidence_wf ON evidence_ledger(workflow_id, seq);

-- Reviewer canary runs (codeforge.trust.canary): real bugs planted in the
-- repository's own code, and how well each reviewer model catches them.
CREATE TABLE IF NOT EXISTS canary_runs (
    id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    status TEXT NOT NULL,            -- running | completed | failed | cancelled
    config_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    requested_by TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_canary_repo ON canary_runs(repo_id, created_at);

-- ==================== website crawler / RAG ingestion =====================
-- A "knowledge source" is an addressable body of external content (a site, a
-- sitemap, an uploaded document set) that we crawl, chunk and embed into the
-- knowledge base. Ownership is deliberately NOT a users table: CodeForge
-- authenticates with API keys carrying roles (see codeforge/security.py), so a
-- source is owned by the key that created it (owner_key_id) and made visible
-- through kb_scope, the same personal|team|org triple knowledge.py already
-- uses. See codeforge/crawl/models.py for the full rationale.
CREATE TABLE IF NOT EXISTS knowledge_sources (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,               -- website|pdf|docx|markdown|sitemap|api_docs|text|git
    name TEXT NOT NULL,
    root_url TEXT,
    kb_scope TEXT NOT NULL DEFAULT 'team',   -- personal|team|org (knowledge.SCOPES)
    owner_key_id TEXT,                -- api_keys.key_id; NULL = created by the legacy admin token
    config_json TEXT,                 -- max_depth, max_pages, follow_subdomains, respect_robots,
                                      -- include_patterns, exclude_patterns, strategy(bfs|dfs), …
    embedding_model TEXT,             -- model the current chunks were built with
    status TEXT NOT NULL DEFAULT 'new',      -- new|ready|syncing|error|disabled
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_sync_at REAL,
    page_count INTEGER DEFAULT 0,
    chunk_count INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_sources_scope ON knowledge_sources(kb_scope, status);

-- One row per URL we actually fetched. normalized_url is the dedupe key: the
-- crawler collapses tracking params / fragments / trailing slashes so that the
-- same page reached by three different links is stored once.
CREATE TABLE IF NOT EXISTS crawl_pages (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES knowledge_sources(id) ON DELETE CASCADE,
    url TEXT NOT NULL,                -- as discovered
    normalized_url TEXT NOT NULL,     -- dedupe key (see UNIQUE index below)
    canonical_url TEXT,               -- <link rel=canonical>, if the page declares one
    depth INTEGER DEFAULT 0,
    http_status INTEGER,
    content_type TEXT,
    content_hash TEXT,                -- hash of extracted text: cheap "did it change?"
    etag TEXT,
    last_modified TEXT,               -- HTTP header, kept verbatim for If-Modified-Since
    title TEXT,
    description TEXT,
    lang TEXT,
    raw_html_path TEXT,               -- spill file for large payloads …
    raw_html TEXT,                    -- … or the payload inline when it is small
    markdown TEXT,
    word_count INTEGER,
    bytes_fetched INTEGER,
    fetched_at REAL,
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_pages_source_url
    ON crawl_pages(source_id, normalized_url);
CREATE INDEX IF NOT EXISTS idx_pages_source_hash
    ON crawl_pages(source_id, content_hash);

-- The crawl frontier. This table IS the resumability guarantee: everything a
-- restarted process needs to continue a half-finished crawl is here, so a
-- SIGKILLed worker loses at most the in-flight fetches (their leases expire and
-- the rows return to 'queued').
CREATE TABLE IF NOT EXISTS crawl_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL REFERENCES knowledge_sources(id) ON DELETE CASCADE,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    url TEXT NOT NULL,
    normalized_url TEXT NOT NULL,
    depth INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'queued',    -- queued|leased|done|failed|skipped
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0, -- exponential backoff lands here
    lease_expires_at REAL,
    lease_token TEXT,                 -- unique per lease() call, so a worker can
                                      -- read back exactly the rows it just claimed
    worker_id TEXT,
    discovered_from TEXT,             -- referrer URL, for debugging link graphs
    priority INTEGER NOT NULL DEFAULT 0,     -- higher first
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
-- Dedupe is per *job* (one frontier per crawl); cross-crawl dedupe belongs to
-- crawl_pages, which is per source and holds the content hashes.
CREATE UNIQUE INDEX IF NOT EXISTS idx_queue_job_url
    ON crawl_queue(job_id, normalized_url);
-- The lease hot path: "next ready row for this job".
CREATE INDEX IF NOT EXISTS idx_queue_ready
    ON crawl_queue(job_id, state, next_attempt_at);
CREATE INDEX IF NOT EXISTS idx_queue_lease
    ON crawl_queue(state, lease_expires_at);
CREATE INDEX IF NOT EXISTS idx_queue_source_url
    ON crawl_queue(source_id, normalized_url);

-- Long-running work against a source. Modelled on pipeline_runs: state lives in
-- SQLite so it survives a restart, pause/cancel are *requests* a worker observes
-- at a safe point rather than thread kills, and heartbeat_at makes a job
-- orphaned by a killed process detectable from outside the process.
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES knowledge_sources(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,               -- crawl|sync|reindex
    state TEXT NOT NULL,              -- pending|running|paused|completed|failed|cancelled
    pages_done INTEGER NOT NULL DEFAULT 0,
    pages_total_estimate INTEGER NOT NULL DEFAULT 0,
    chunks_written INTEGER NOT NULL DEFAULT 0,
    bytes_fetched INTEGER NOT NULL DEFAULT 0,
    eta_seconds REAL,                 -- from measured throughput; NULL when unknown
    error TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    checkpoint_json TEXT,             -- worker-defined resume cursor
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    pause_requested INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    heartbeat_at REAL,                -- liveness; stale + running == crashed
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    log_seen INTEGER NOT NULL DEFAULT 0,      -- log lines offered
    log_written INTEGER NOT NULL DEFAULT 0,   -- log rows actually stored
    log_dropped INTEGER NOT NULL DEFAULT 0    -- sampled away or evicted (shown in the UI)
);
CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs(source_id, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state, heartbeat_at);

-- Bounded per job — see JobService.log() for the sampling + hard-cap policy. A
-- 100k-page crawl must not write 100k rows here.
CREATE TABLE IF NOT EXISTS job_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    level TEXT NOT NULL,              -- debug|info|warn|error
    message TEXT NOT NULL,
    url TEXT,
    detail_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_job_logs_job ON job_logs(job_id, id);
CREATE INDEX IF NOT EXISTS idx_job_logs_level ON job_logs(job_id, level);

-- Chunk → page provenance. Chunks themselves live in the pluggable vector store
-- (opaque ids) and their parent document in the pluggable DocumentStore, so
-- neither can answer "which page produced this citation?" — this join table is
-- the only place that can, and it is per-chunk because one page yields many
-- chunks and one document may cover several pages.
CREATE TABLE IF NOT EXISTS crawl_page_chunks (
    chunk_id TEXT PRIMARY KEY,        -- vector-store id, e.g. '<doc_id>#c3'
    page_id TEXT NOT NULL REFERENCES crawl_pages(id) ON DELETE CASCADE,
    source_id TEXT NOT NULL REFERENCES knowledge_sources(id) ON DELETE CASCADE,
    job_id TEXT,                      -- job that wrote it (no FK: jobs are prunable)
    document_id TEXT,                 -- knowledge document holding this chunk
    kb_scope TEXT,                    -- scope the document lives in
    chunk_index INTEGER DEFAULT 0,
    content_hash TEXT,                -- page hash at embed time: stale ⇒ re-embed
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_page_chunks_page ON crawl_page_chunks(page_id);
CREATE INDEX IF NOT EXISTS idx_page_chunks_source ON crawl_page_chunks(source_id);
CREATE INDEX IF NOT EXISTS idx_page_chunks_doc ON crawl_page_chunks(document_id);

-- Pull-based sources (Google Drive, local folders). See codeforge/sync/.
--
-- What `crawl_pages` is to a crawl, this is to a sync — with one difference that
-- shapes the whole table: a crawl *discovers* its work one link at a time and
-- needs a durable frontier to resume, while a sync can *enumerate* its work up
-- front (list a folder, walk a Drive) cheaply. So there is no queue here; there
-- is a manifest of what the last pass saw.
--
-- The two hash-ish columns are two different gates and both earn their keep:
--   `remote_version` is the cheap one — Drive's modifiedTime, or an mtime:size
--     pair — and it lets a pass skip the *download* entirely.
--   `content_hash` is the honest one, computed from bytes actually read, and it
--     lets a pass skip the *embedder* when a file was touched but not edited.
-- Version alone would re-embed every file a backup tool touched; hash alone
-- would download a 5,000-file Drive in full to discover nothing changed.
--
-- `last_seen_at` is what makes deletion detectable: enumeration yields the
-- complete current key set, so rows not stamped by a pass that ran to completion
-- are gone from the source and their vectors must go too (see SyncRunner._prune).
CREATE TABLE IF NOT EXISTS sync_items (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES knowledge_sources(id) ON DELETE CASCADE,
    external_id TEXT NOT NULL,        -- stable across syncs: 'gdrive:<fileId>'
    document_id TEXT,                 -- knowledge document this item became
    title TEXT,
    url TEXT,                         -- webViewLink / file:// path, for citations
    path TEXT,                        -- relative path, for breadcrumbs
    remote_version TEXT,              -- gate 1: skip the read
    content_hash TEXT,                -- gate 2: skip the embedder
    chunk_count INTEGER DEFAULT 0,
    bytes INTEGER DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'indexed',   -- indexed|skipped|error
    error TEXT,
    first_seen_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    UNIQUE(source_id, external_id)
);
CREATE INDEX IF NOT EXISTS idx_sync_items_source ON sync_items(source_id, state);
CREATE INDEX IF NOT EXISTS idx_sync_items_seen ON sync_items(source_id, last_seen_at);

-- ==================== insurance claims intake =============================
-- See codeforge/claims/store.py. Two shapes here are load-bearing rather than
-- incidental:
--
-- `claim_extractions` is APPEND-ONLY and versioned. A reviewer correction
-- writes version N+1; nothing ever UPDATEs a row. That is what makes the
-- history reviewable and a rollback possible, and it is why there is no
-- `updated_at` on that table — a row never changes after it is written.
--
-- The searchable columns on `claims` (policy_number, claimant_name, queue, …)
-- are denormalised copies of values that also live inside the extraction JSON.
-- Duplicated deliberately: the work-queue list view is the hottest query in the
-- module and it has to be an indexed lookup, not a JSON scan of the book.
CREATE TABLE IF NOT EXISTS claims (
    id TEXT PRIMARY KEY,
    external_id TEXT,                 -- sender's own reference (Message-ID, broker ref)
    channel TEXT NOT NULL,            -- email|web_form|rest_api|portal|upload|manual
    status TEXT NOT NULL,             -- received|processing|needs_review|pending_approval|
                                      -- approved|rejected|exception|completed
    review_level TEXT,                -- auto|standard|senior|specialist
    queue TEXT,                       -- "<claim_type>-<review_level>", slugified
    policy_number TEXT,
    claim_number TEXT,                -- assigned by the book of record at commit
    claimant_name TEXT,
    incident_date TEXT,               -- ISO-8601
    incident_type TEXT,
    estimated_damage REAL DEFAULT 0,
    overall_confidence REAL DEFAULT 0,
    assigned_to TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    submitted_body TEXT               -- the covering note, kept for reprocessing
);
CREATE INDEX IF NOT EXISTS idx_claims_status ON claims(status);
CREATE INDEX IF NOT EXISTS idx_claims_policy ON claims(policy_number);

CREATE TABLE IF NOT EXISTS claim_documents (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id),
    filename TEXT,
    media_type TEXT,
    doc_type TEXT,                    -- acord_form|claim_form|police_report|…
    page_count INTEGER DEFAULT 0,
    confidence REAL DEFAULT 0,        -- the reading engine's own confidence
    engine TEXT,                      -- adapter name (local|azure|google|textract)
    text TEXT,                        -- extracted text; the original bytes are NOT stored
    warnings TEXT,                    -- JSON array
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS claim_extractions (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id),
    version INTEGER NOT NULL,         -- 1-based; append-only, see the note above
    payload TEXT NOT NULL,            -- ClaimExtraction JSON
    overall_confidence REAL DEFAULT 0,
    prompt_version TEXT,              -- claims_extract@v1 | claims_extract@v2-strict | …
    model TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS claim_issues (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id),
    extraction_id TEXT,               -- the extraction version these were raised against
    code TEXT NOT NULL,               -- MISSING_FIELD | EXPIRED_POLICY | …
    severity TEXT NOT NULL,           -- info|warning|error|blocker
    field TEXT,                       -- dotted path when field-scoped
    message TEXT,
    detail TEXT,                      -- JSON
    source TEXT,                      -- rule|lookup|llm
    resolved INTEGER DEFAULT 0,       -- superseded by a later validation pass
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claim_issues_claim ON claim_issues(claim_id);

CREATE TABLE IF NOT EXISTS claim_classifications (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id),
    payload TEXT NOT NULL,            -- Classification JSON
    created_at REAL NOT NULL
);

-- The commit gate's source of truth. `pipeline.commit` reads this table on
-- every call — never a status column, never an in-memory flag.
CREATE TABLE IF NOT EXISTS claim_approvals (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id),
    gate TEXT NOT NULL,               -- record_creation|policy_override|escalation|…
    status TEXT NOT NULL,             -- pending|approved|rejected
    actor TEXT,                       -- the human identity that decided
    note TEXT,
    requested_at REAL NOT NULL,
    decided_at REAL
);

CREATE TABLE IF NOT EXISTS claim_exceptions (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id),
    code TEXT NOT NULL,               -- OCR_FAILURE|LLM_FAILURE|TIMEOUT|RATE_LIMIT|…
    stage TEXT NOT NULL,
    message TEXT,
    detail TEXT,                      -- JSON
    attempts INTEGER DEFAULT 0,
    status TEXT NOT NULL,             -- open|resolved
    created_at REAL NOT NULL,
    resolved_at REAL
);
CREATE INDEX IF NOT EXISTS idx_claim_exceptions_status ON claim_exceptions(status);

CREATE TABLE IF NOT EXISTS claim_audit (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id),
    stage TEXT NOT NULL,              -- intake|classify_documents|ocr|…|commit
    action TEXT,                      -- ok|flagged|failed|awaiting_approval|committed|…
    actor TEXT,                       -- 'system' for automated stages
    model TEXT,
    prompt_version TEXT,
    confidence REAL DEFAULT 0,
    detail TEXT,                      -- JSON, PII-redacted (see security.redact_pii)
    duration_ms INTEGER DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claim_audit_claim ON claim_audit(claim_id, created_at);

CREATE TABLE IF NOT EXISTS claim_comments (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL REFERENCES claims(id),
    actor TEXT,
    body TEXT,
    created_at REAL NOT NULL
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
    # The crawler tables (knowledge_sources, crawl_pages, crawl_queue, jobs,
    # job_logs, crawl_page_chunks) ship complete, so CREATE TABLE IF NOT EXISTS
    # is enough for both fresh and existing DB files and nothing is listed here
    # yet. Any column added to them *after* this point must be appended below —
    # an existing DB will never re-run their CREATE TABLE.
]


_T = TypeVar("_T")

#: Primary result codes that mean "another connection had the lock" —
#: SQLITE_BUSY (5) and SQLITE_LOCKED (6), matched on the low byte so the
#: extended codes (SQLITE_BUSY_SNAPSHOT = 517, SQLITE_LOCKED_SHAREDCACHE = 262…)
#: are covered too.
_CONTENTION_CODES = (5, 6)

#: Extra attempts for a write that lost the race for SQLite's single writer.
#: Deliberately few and short: this is the tail of the `busy_timeout` wait that
#: already happened, not a replacement for it. Widening `busy_timeout` instead
#: would make *every* contended write slower rather than only the ones that
#: actually collide, and it would do nothing for SQLITE_BUSY_SNAPSHOT, which
#: never consults the busy handler at all.
_BUSY_RETRIES = 2
_BUSY_BACKOFF = 0.2


def is_contention_error(exc: sqlite3.OperationalError) -> bool:
    code = getattr(exc, "sqlite_errorcode", 0) or 0
    if code:
        return (code & 0xFF) in _CONTENTION_CODES
    return "is locked" in str(exc)          # pre-3.11: only the message exists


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

    def _write(self, run: Callable[[sqlite3.Connection], _T]) -> _T:
        """Run one write (statement or batch) as its own transaction, and leave
        no transaction behind if it fails.

        **Rollback on failure is the load-bearing half.** Python's `sqlite3`
        opens an implicit transaction before any DML, so a statement that raises
        — SQLITE_BUSY once `busy_timeout` is exhausted is the realistic case —
        leaves this thread's *cached* connection sitting inside an open
        transaction, because the `commit()` below never runs. From then on the
        connection is poisoned for the life of the process: the next read joins
        that transaction and pins a read snapshot, and the next write has to
        upgrade the snapshot to a write lock. As soon as any other connection has
        committed in between, SQLite refuses the upgrade with
        SQLITE_BUSY_SNAPSHOT — reported as "database is locked", raised in
        microseconds, and *deliberately without consulting the busy handler*,
        because no amount of waiting makes a stale snapshot fresh.

        That is invisible almost everywhere, because a write that raises normally
        aborts whatever was running. It bites where a caller catches the error and
        carries on: `Crawler._enforce_page_cap` swallows one transient BUSY, and
        the worker's very next `PageStore.upsert` then dies instantly, and so does
        the `CrawlQueue.fail` in the handler meant to record that death — which is
        how one contended UPDATE killed a whole crawl. Rolling back here keeps the
        contract this wrapper already advertised (one statement, one transaction)
        true on the error path as well as the happy one.

        **The bounded retry is the cheap half, and is only safe because of the
        rollback.** A rolled-back statement applied nothing, so re-running it is
        exactly equivalent to having waited longer — including for
        `executemany`, where the whole batch is replayed rather than resumed.
        Callers therefore do not need to be idempotent, only re-runnable from
        scratch.

        Remaining limitation: this makes a *single* write atomic and recoverable.
        Code that drives `conn()` directly to group several statements into one
        transaction still owns its own rollback (see `vector/sqlite_hybrid.py`),
        and multi-statement invariants spanning two `execute()` calls are still
        not atomic — they never were.
        """
        conn = self.conn()
        for attempt in range(_BUSY_RETRIES + 1):
            try:
                return run(conn)
            except sqlite3.OperationalError as exc:
                try:
                    conn.rollback()
                except sqlite3.Error:                  # pragma: no cover
                    pass                               # nothing was open
                if attempt == _BUSY_RETRIES or not is_contention_error(exc):
                    raise
                time.sleep(_BUSY_BACKOFF * (attempt + 1))
        raise AssertionError("unreachable")            # pragma: no cover

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        def run(conn: sqlite3.Connection) -> sqlite3.Cursor:
            cur = conn.execute(sql, params)
            conn.commit()
            return cur
        return self._write(run)

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        def run(conn: sqlite3.Connection) -> None:
            conn.executemany(sql, rows)
            conn.commit()
        self._write(run)

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.conn().execute(sql, params).fetchall()

    def query_one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        return self.conn().execute(sql, params).fetchone()
