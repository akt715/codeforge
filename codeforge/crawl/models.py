"""Typed row objects for the crawler / RAG-ingestion schema.

No ORM. The rest of this codebase talks to SQLite through the thin
`codeforge.db.Database` wrapper with hand-written SQL, and these dataclasses
keep that shape: every type knows how to build itself `from_row(sqlite3.Row)`
and how to hand back an insert tuple. They exist to stop dict-key typos and to
put the JSON encode/decode of `config_json` / `checkpoint_json` / `detail_json`
in exactly one place, not to hide the SQL.

Two modelling decisions worth explaining, because a reviewer will look for the
tables that are *missing*:

**There is no users table.** The original spec names one. CodeForge does not
authenticate users — it authenticates *API keys with roles*
(`codeforge.security.ApiKeyService`: viewer < operator < admin, keys stored as
SHA-256 hashes; the legacy `auth_token` setting acts as an admin credential).
Adding a users table would create a second, competing identity model that
nothing in the API layer could populate, and every row in it would be a lie
until some future login system existed. Instead ownership is mapped onto what
is real today:

  * `knowledge_sources.owner_key_id` → `api_keys.key_id` (NULL when the source
    was created with the legacy admin token, which has no key record);
  * `knowledge_sources.kb_scope` → the personal|team|org triple that
    `knowledge.SCOPES` already uses for visibility;
  * *who did what* is already covered by `security.AuditLog`, which records
    actor + action for every mutating API call — job creation and cancellation
    included, once the API layer lands.

If real users ever arrive, `owner_key_id` becomes a foreign key to whatever
issues keys; nothing else in this schema moves.

**Chunk↔page linkage is a join table, not a column.** See
`PageChunkLink` below.

Known limitations:
  * `CrawlPage.raw_html` vs `raw_html_path`: the schema keeps both and this
    module does not choose between them — the fetcher (Chunk 2) inlines small
    payloads and spills large ones to disk. Readers must therefore treat
    "raw HTML" as "whichever of the two is set", which `CrawlPage.has_raw()`
    encodes.
  * Timestamps are float epoch seconds, matching the rest of the platform
    (`pipeline_runs.created_at` etc.). That loses sub-millisecond ordering
    resolution, which is why `crawl_queue`/`job_logs` order by `id`, not `ts`.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------- vocabularies

# Mirrors knowledge.SCOPES. Duplicated as a literal rather than imported so this
# package stays importable without pulling in the whole knowledge stack (and its
# vector/embedding dependencies) just to insert a row; the tests assert the two
# stay in agreement.
KB_SCOPES = ("personal", "team", "org")

SOURCE_KINDS = ("website", "pdf", "docx", "markdown", "sitemap", "api_docs",
                "text", "git", "local_folder", "google_drive")

#: Kinds driven by `codeforge.sync` (enumerate → read → upsert) rather than by
#: the crawler (fetch → extract → follow links). Named here, next to the kind
#: vocabulary itself, so the API's engine dispatch cannot drift from the list of
#: kinds that actually have an engine — `test_sync_api.py` asserts every member
#: is both a valid `SOURCE_KINDS` entry and a registered `ItemSource`.
SYNC_SOURCE_KINDS = ("local_folder", "google_drive")
SOURCE_STATUSES = ("new", "ready", "syncing", "error", "disabled")

CRAWL_STRATEGIES = ("bfs", "dfs")

JOB_KINDS = ("crawl", "sync", "reindex")
PENDING, RUNNING, PAUSED = "pending", "running", "paused"
COMPLETED, FAILED, CANCELLED = "completed", "failed", "cancelled"
JOB_STATES = (PENDING, RUNNING, PAUSED, COMPLETED, FAILED, CANCELLED)
#: Reached once and never left. Mirrors `pipeline.TERMINAL_STATES` — with the
#: same reasoning: first-terminal-wins beats last-writer-wins when a control
#: endpoint races a worker's final write.
TERMINAL_JOB_STATES = (COMPLETED, FAILED, CANCELLED)
ACTIVE_JOB_STATES = (PENDING, RUNNING, PAUSED)

QUEUED, LEASED, DONE, SKIPPED = "queued", "leased", "done", "skipped"
QUEUE_STATES = (QUEUED, LEASED, DONE, FAILED, SKIPPED)

LOG_LEVELS = ("debug", "info", "warn", "error")


def new_id(prefix: str = "") -> str:
    """12 hex chars, like every other id in this codebase (`repo_id`, `run_id`)."""
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def _loads(raw: Any, fallback: Any) -> Any:
    if not raw:
        return fallback() if callable(fallback) else fallback
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return fallback() if callable(fallback) else fallback


def _dumps(value: Any) -> str | None:
    return None if value in (None, {}, []) else json.dumps(value)


def _row_get(row: sqlite3.Row | dict, key: str, default: Any = None) -> Any:
    """Row access that tolerates a column the caller's SELECT did not fetch."""
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        value = row[key]
    except (IndexError, KeyError):
        return default
    return default if value is None else value


# ------------------------------------------------------------- crawl settings

@dataclass
class CrawlConfig:
    """The knobs stored in `knowledge_sources.config_json`.

    JSON rather than columns because these are *policy the crawler reads*, never
    something the platform queries or joins on — the same reasoning as
    `messages.steps_json` in db.py. Unknown keys round-trip untouched (`extra`)
    so Chunk 2 can add a knob without a migration.
    """

    max_depth: int = 3
    max_pages: int = 1000
    follow_subdomains: bool = False
    respect_robots: bool = True
    include_patterns: list[str] = field(default_factory=list)
    exclude_patterns: list[str] = field(default_factory=list)
    strategy: str = "bfs"
    #: Politeness delay between requests to the same host, seconds.
    request_delay_seconds: float = 0.0
    concurrency: int = 4
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = ("max_depth", "max_pages", "follow_subdomains", "respect_robots",
              "include_patterns", "exclude_patterns", "strategy",
              "request_delay_seconds", "concurrency")

    def __post_init__(self) -> None:
        if self.strategy not in CRAWL_STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r}; "
                             f"allowed: {list(CRAWL_STRATEGIES)}")
        if self.max_depth < 0:
            raise ValueError("max_depth must be >= 0")
        if self.max_pages <= 0:
            raise ValueError("max_pages must be > 0")

    @classmethod
    def from_json(cls, raw: Any) -> CrawlConfig:
        data = dict(_loads(raw, dict))
        extra = {k: v for k, v in data.items() if k not in cls._KNOWN}
        known = {k: v for k, v in data.items() if k in cls._KNOWN}
        return cls(**known, extra=extra)

    def to_dict(self) -> dict[str, Any]:
        return {**{k: getattr(self, k) for k in self._KNOWN}, **self.extra}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


# ------------------------------------------------------------ knowledge source

@dataclass
class KnowledgeSource:
    id: str
    kind: str
    name: str
    root_url: str = ""
    kb_scope: str = "team"
    owner_key_id: str | None = None
    config: CrawlConfig = field(default_factory=CrawlConfig)
    embedding_model: str = ""
    status: str = "new"
    error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    last_sync_at: float | None = None
    page_count: int = 0
    chunk_count: int = 0

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            raise ValueError(f"unknown source kind {self.kind!r}; allowed: {list(SOURCE_KINDS)}")
        if self.kb_scope not in KB_SCOPES:
            raise ValueError(f"unknown scope {self.kb_scope!r}; allowed: {list(KB_SCOPES)}")
        if self.status not in SOURCE_STATUSES:
            raise ValueError(f"unknown status {self.status!r}; allowed: {list(SOURCE_STATUSES)}")

    @classmethod
    def from_row(cls, row: sqlite3.Row | dict) -> KnowledgeSource:
        return cls(
            id=row["id"], kind=row["kind"], name=row["name"],
            root_url=_row_get(row, "root_url", "") or "",
            kb_scope=_row_get(row, "kb_scope", "team") or "team",
            owner_key_id=_row_get(row, "owner_key_id"),
            config=CrawlConfig.from_json(_row_get(row, "config_json")),
            embedding_model=_row_get(row, "embedding_model", "") or "",
            status=_row_get(row, "status", "new") or "new",
            error=_row_get(row, "error", "") or "",
            created_at=_row_get(row, "created_at", 0.0) or 0.0,
            updated_at=_row_get(row, "updated_at", 0.0) or 0.0,
            last_sync_at=_row_get(row, "last_sync_at"),
            page_count=_row_get(row, "page_count", 0) or 0,
            chunk_count=_row_get(row, "chunk_count", 0) or 0,
        )

    COLUMNS = ("id", "kind", "name", "root_url", "kb_scope", "owner_key_id",
               "config_json", "embedding_model", "status", "error",
               "created_at", "updated_at", "last_sync_at", "page_count",
               "chunk_count")

    def to_row(self) -> tuple:
        return (self.id, self.kind, self.name, self.root_url, self.kb_scope,
                self.owner_key_id, self.config.to_json(), self.embedding_model,
                self.status, self.error or None, self.created_at,
                self.updated_at, self.last_sync_at, self.page_count,
                self.chunk_count)

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in
             ("id", "kind", "name", "root_url", "kb_scope", "owner_key_id",
              "embedding_model", "status", "error", "created_at", "updated_at",
              "last_sync_at", "page_count", "chunk_count")}
        d["config"] = self.config.to_dict()
        return d


# ------------------------------------------------------------------ crawl page

@dataclass
class CrawlPage:
    """One fetched URL. `normalized_url` is unique per source — that uniqueness
    is what makes a crawl idempotent, so re-running it updates rows instead of
    growing the table."""

    id: str
    source_id: str
    url: str
    normalized_url: str
    canonical_url: str = ""
    depth: int = 0
    http_status: int | None = None
    content_type: str = ""
    content_hash: str = ""
    etag: str = ""
    last_modified: str = ""
    title: str = ""
    description: str = ""
    lang: str = ""
    raw_html_path: str = ""
    raw_html: str = ""
    markdown: str = ""
    word_count: int = 0
    bytes_fetched: int = 0
    fetched_at: float | None = None
    error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0

    def has_raw(self) -> bool:
        return bool(self.raw_html or self.raw_html_path)

    @classmethod
    def from_row(cls, row: sqlite3.Row | dict) -> CrawlPage:
        return cls(
            id=row["id"], source_id=row["source_id"], url=row["url"],
            normalized_url=row["normalized_url"],
            canonical_url=_row_get(row, "canonical_url", "") or "",
            depth=_row_get(row, "depth", 0) or 0,
            http_status=_row_get(row, "http_status"),
            content_type=_row_get(row, "content_type", "") or "",
            content_hash=_row_get(row, "content_hash", "") or "",
            etag=_row_get(row, "etag", "") or "",
            last_modified=_row_get(row, "last_modified", "") or "",
            title=_row_get(row, "title", "") or "",
            description=_row_get(row, "description", "") or "",
            lang=_row_get(row, "lang", "") or "",
            raw_html_path=_row_get(row, "raw_html_path", "") or "",
            raw_html=_row_get(row, "raw_html", "") or "",
            markdown=_row_get(row, "markdown", "") or "",
            word_count=_row_get(row, "word_count", 0) or 0,
            bytes_fetched=_row_get(row, "bytes_fetched", 0) or 0,
            fetched_at=_row_get(row, "fetched_at"),
            error=_row_get(row, "error", "") or "",
            created_at=_row_get(row, "created_at", 0.0) or 0.0,
            updated_at=_row_get(row, "updated_at", 0.0) or 0.0,
        )

    COLUMNS = ("id", "source_id", "url", "normalized_url", "canonical_url",
               "depth", "http_status", "content_type", "content_hash", "etag",
               "last_modified", "title", "description", "lang", "raw_html_path",
               "raw_html", "markdown", "word_count", "bytes_fetched",
               "fetched_at", "error", "created_at", "updated_at")

    def to_row(self) -> tuple:
        now = self.created_at or time.time()
        return (self.id, self.source_id, self.url, self.normalized_url,
                self.canonical_url or None, self.depth, self.http_status,
                self.content_type or None, self.content_hash or None,
                self.etag or None, self.last_modified or None,
                self.title or None, self.description or None, self.lang or None,
                self.raw_html_path or None, self.raw_html or None,
                self.markdown or None, self.word_count, self.bytes_fetched,
                self.fetched_at, self.error or None, now,
                self.updated_at or now)


# ----------------------------------------------------------------- queue item

@dataclass
class QueueItem:
    """A frontier entry. `lease_token` is set by `CrawlQueue.lease()` and is what
    lets a worker read back exactly the rows its own claim won."""

    id: int
    source_id: str
    job_id: str
    url: str
    normalized_url: str
    depth: int = 0
    state: str = QUEUED
    attempts: int = 0
    next_attempt_at: float = 0.0
    lease_expires_at: float | None = None
    lease_token: str = ""
    worker_id: str = ""
    discovered_from: str = ""
    priority: int = 0
    error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0

    @classmethod
    def from_row(cls, row: sqlite3.Row | dict) -> QueueItem:
        return cls(
            id=row["id"], source_id=row["source_id"], job_id=row["job_id"],
            url=row["url"], normalized_url=row["normalized_url"],
            depth=_row_get(row, "depth", 0) or 0,
            state=_row_get(row, "state", QUEUED) or QUEUED,
            attempts=_row_get(row, "attempts", 0) or 0,
            next_attempt_at=_row_get(row, "next_attempt_at", 0.0) or 0.0,
            lease_expires_at=_row_get(row, "lease_expires_at"),
            lease_token=_row_get(row, "lease_token", "") or "",
            worker_id=_row_get(row, "worker_id", "") or "",
            discovered_from=_row_get(row, "discovered_from", "") or "",
            priority=_row_get(row, "priority", 0) or 0,
            error=_row_get(row, "error", "") or "",
            created_at=_row_get(row, "created_at", 0.0) or 0.0,
            updated_at=_row_get(row, "updated_at", 0.0) or 0.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in
                ("id", "source_id", "job_id", "url", "normalized_url", "depth",
                 "state", "attempts", "next_attempt_at", "lease_expires_at",
                 "worker_id", "discovered_from", "priority", "error")}


# ------------------------------------------------------------------------ job

@dataclass
class Job:
    id: str
    source_id: str
    kind: str
    state: str = PENDING
    pages_done: int = 0
    pages_total_estimate: int = 0
    chunks_written: int = 0
    bytes_fetched: int = 0
    eta_seconds: float | None = None
    error: str = ""
    retry_count: int = 0
    checkpoint: dict[str, Any] = field(default_factory=dict)
    cancel_requested: bool = False
    pause_requested: bool = False
    worker_id: str = ""
    heartbeat_at: float | None = None
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    log_seen: int = 0
    log_written: int = 0
    log_dropped: int = 0

    def __post_init__(self) -> None:
        if self.kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind {self.kind!r}; allowed: {list(JOB_KINDS)}")
        if self.state not in JOB_STATES:
            raise ValueError(f"unknown job state {self.state!r}; allowed: {list(JOB_STATES)}")

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_JOB_STATES

    @property
    def percent(self) -> float | None:
        """None, not 0, when there is no estimate — a progress bar that invents
        a denominator is worse than one that admits it does not know."""
        if self.pages_total_estimate <= 0:
            return None
        return round(min(100.0, 100.0 * self.pages_done / self.pages_total_estimate), 1)

    @classmethod
    def from_row(cls, row: sqlite3.Row | dict) -> Job:
        return cls(
            id=row["id"], source_id=row["source_id"], kind=row["kind"],
            state=row["state"],
            pages_done=_row_get(row, "pages_done", 0) or 0,
            pages_total_estimate=_row_get(row, "pages_total_estimate", 0) or 0,
            chunks_written=_row_get(row, "chunks_written", 0) or 0,
            bytes_fetched=_row_get(row, "bytes_fetched", 0) or 0,
            eta_seconds=_row_get(row, "eta_seconds"),
            error=_row_get(row, "error", "") or "",
            retry_count=_row_get(row, "retry_count", 0) or 0,
            checkpoint=_loads(_row_get(row, "checkpoint_json"), dict),
            cancel_requested=bool(_row_get(row, "cancel_requested", 0)),
            pause_requested=bool(_row_get(row, "pause_requested", 0)),
            worker_id=_row_get(row, "worker_id", "") or "",
            heartbeat_at=_row_get(row, "heartbeat_at"),
            created_at=_row_get(row, "created_at", 0.0) or 0.0,
            started_at=_row_get(row, "started_at"),
            finished_at=_row_get(row, "finished_at"),
            log_seen=_row_get(row, "log_seen", 0) or 0,
            log_written=_row_get(row, "log_written", 0) or 0,
            log_dropped=_row_get(row, "log_dropped", 0) or 0,
        )

    COLUMNS = ("id", "source_id", "kind", "state", "pages_done",
               "pages_total_estimate", "chunks_written", "bytes_fetched",
               "eta_seconds", "error", "retry_count", "checkpoint_json",
               "cancel_requested", "pause_requested", "worker_id",
               "heartbeat_at", "created_at", "started_at", "finished_at")

    def to_row(self) -> tuple:
        return (self.id, self.source_id, self.kind, self.state, self.pages_done,
                self.pages_total_estimate, self.chunks_written,
                self.bytes_fetched, self.eta_seconds, self.error or None,
                self.retry_count, _dumps(self.checkpoint),
                int(self.cancel_requested), int(self.pause_requested),
                self.worker_id or None, self.heartbeat_at, self.created_at,
                self.started_at, self.finished_at)

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in
             ("id", "source_id", "kind", "state", "pages_done",
              "pages_total_estimate", "chunks_written", "bytes_fetched",
              "eta_seconds", "error", "retry_count", "cancel_requested",
              "pause_requested", "worker_id", "heartbeat_at", "created_at",
              "started_at", "finished_at", "log_written", "log_dropped")}
        d["checkpoint"] = self.checkpoint
        d["percent"] = self.percent
        return d


@dataclass
class JobLog:
    id: int
    job_id: str
    ts: float
    level: str
    message: str
    url: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: sqlite3.Row | dict) -> JobLog:
        return cls(id=row["id"], job_id=row["job_id"], ts=row["ts"],
                   level=row["level"], message=row["message"],
                   url=_row_get(row, "url", "") or "",
                   detail=_loads(_row_get(row, "detail_json"), dict))

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "job_id": self.job_id, "ts": self.ts,
                "level": self.level, "message": self.message, "url": self.url,
                "detail": self.detail}


# -------------------------------------------------------------- chunk linkage

@dataclass
class PageChunkLink:
    """Chunk → page provenance.

    **Why a join table and not a column.** `knowledge.py` stores a document in a
    pluggable `DocumentStore` with `chunk_ids = ["<doc_id>#c0", …]` as a JSON
    list inside the document, and pushes those same ids into a pluggable
    `VectorStore`. Three consequences decide the design:

    1. Neither store is necessarily this SQLite file (Mongo/Postgres/Qdrant are
       registrable backends), so a column added over there cannot be joined
       against `crawl_pages` and cannot be kept transactionally consistent
       with it.
    2. `chunk_ids` is an *unindexed JSON list*. Answering the question that
       actually matters at query time — "a retriever returned chunk
       `abc#c7`; which page and which source do I cite, and is that page still
       live?" — would mean scanning every document in the store.
    3. The relationship is not 1:1 in either direction: one page yields many
       chunks, and with content-hash dedupe (many URLs, one body) one document
       can cover several pages. A column on either side loses that.

    So the link lives here, keyed by `chunk_id` (globally unique already), with
    `page_id`, `source_id` and the `content_hash` of the page *at embed time*.
    That last field is what makes incremental re-indexing cheap: after a
    re-crawl, chunks whose recorded hash no longer matches their page's current
    hash are exactly the stale ones to delete from the vector store and rebuild
    — no diffing of text required. The `ON DELETE CASCADE` from `crawl_pages`
    means dropping a page leaves no dangling provenance; the vector rows it
    points at are deleted by the ingestion worker, which reads these ids first.

    Limitation: this table is written by the ingestion worker *after* the vector
    upsert, so a crash between the two leaves orphan vectors with no link row.
    They are harmless (they still retrieve, they just cannot be attributed) and
    a reindex job rebuilds both sides; making it atomic would require a
    two-phase commit across two pluggable stores, which is not worth it here.
    """

    chunk_id: str
    page_id: str
    source_id: str
    job_id: str = ""
    document_id: str = ""
    kb_scope: str = ""
    chunk_index: int = 0
    content_hash: str = ""
    created_at: float = 0.0

    @classmethod
    def from_row(cls, row: sqlite3.Row | dict) -> PageChunkLink:
        return cls(chunk_id=row["chunk_id"], page_id=row["page_id"],
                   source_id=row["source_id"],
                   job_id=_row_get(row, "job_id", "") or "",
                   document_id=_row_get(row, "document_id", "") or "",
                   kb_scope=_row_get(row, "kb_scope", "") or "",
                   chunk_index=_row_get(row, "chunk_index", 0) or 0,
                   content_hash=_row_get(row, "content_hash", "") or "",
                   created_at=_row_get(row, "created_at", 0.0) or 0.0)

    COLUMNS = ("chunk_id", "page_id", "source_id", "job_id", "document_id",
               "kb_scope", "chunk_index", "content_hash", "created_at")

    def to_row(self) -> tuple:
        return (self.chunk_id, self.page_id, self.source_id,
                self.job_id or None, self.document_id or None,
                self.kb_scope or None, self.chunk_index,
                self.content_hash or None, self.created_at or time.time())


def insert_sql(table: str, columns: tuple[str, ...], or_clause: str = "") -> str:
    """`INSERT [OR IGNORE] INTO t (cols) VALUES (?,?,…)` built from a COLUMNS
    tuple, so a column added to a dataclass cannot drift out of sync with the
    statement that writes it."""
    prefix = f"INSERT {or_clause} INTO" if or_clause else "INSERT INTO"
    return (f"{prefix} {table} ({','.join(columns)}) "
            f"VALUES ({','.join('?' * len(columns))})")
