"""REST API. The UI consumes ONLY these endpoints — no business logic in
the frontend. All logic lives in the services the routes delegate to."""

from __future__ import annotations

import functools
import hashlib
import hmac
import json
import logging
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (Depends, FastAPI, File, Form, HTTPException, Query, Request,
                     Response, UploadFile)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from codeforge import __version__
from codeforge.api import share_page
from codeforge.api.live import register_live_routes
from codeforge.api.trust_routes import register_trust_routes
from codeforge.claims.routes import register_claims_routes
from codeforge.container import Container
from codeforge.flows.report import REPORT_CLAIM, build_trace, render_report
from codeforge.observability import LOG_BUFFER, METRICS

log = logging.getLogger("codeforge.api")

# Per-file ceiling for knowledge uploads. Deliberately generous — real policy
# handbooks and slide decks are large — but bounded, because the upload route
# is the one place a caller chooses how many bytes the server writes to disk.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _unique_citations(rows: list[dict] | None) -> list[dict]:
    """Retrieved sources collapsed to one entry per document, order kept.

    Retrieval is chunk-level, so two chunks of the same handbook are two hits
    and would otherwise be two identical chips on the page. De-duplication is
    on `(scope, id)` — the *document* — rather than on the chunk, and the first
    occurrence wins because that is the best-scoring one.
    """
    seen, out = set(), []
    for row in rows or []:
        key = (row.get("scope", ""), row.get("id", ""))
        if key in seen:
            continue
        seen.add(key)
        out.append({"scope": row.get("scope", ""), "title": row.get("title", ""),
                    "section": row.get("section", ""), "url": row.get("url", ""),
                    "id": row.get("id", "")})
    return out


# --------------- request/response models --------------------------------
class RepoCreate(BaseModel):
    url: str = ""
    local_path: str = ""
    name: str = ""
    branch: str = ""


class RunCreate(BaseModel):
    kind: str = Field("full", pattern="^(full|incremental)$")


class PathsBody(BaseModel):
    paths: list[str] = []
    folder: str | None = None


class ContextSourceIn(BaseModel):
    """One attached context source. kind: repo (another repo's id) |
    kb_scope (personal/team/org) | note (knowledge entry id, always included) |
    doc (knowledge entry id — an ingested document/page, normal weight)."""
    kind: str = Field(pattern="^(repo|kb_scope|note|doc)$")
    ref: str
    enabled: bool = True
    priority: int = Field(3, ge=1, le=5)
    pinned: bool = False
    label: str = ""


class WorkflowCreate(BaseModel):
    """`ticket_key` takes a Jira/Linear key or URL, or a GitHub issue URL; the
    goal is framed automatically from whatever it fetches. `instructions` is
    the optional free-text box — extra guidance, or the whole goal when no
    reference is given. `goal` stays accepted for SDK/backward compat."""
    repo_id: str
    goal: str = ""
    ticket_key: str = ""
    instructions: str = ""
    context_sources: list[ContextSourceIn] = []
    context_config_id: str = ""


class GateNote(BaseModel):
    note: str = Field("", max_length=1000)


class ImpactBody(BaseModel):
    paths: list[str] = Field(default_factory=list, max_length=500)
    diff: str = Field("", max_length=2_000_000)
    max_depth: int = Field(4, ge=1, le=8)


class RejectBody(BaseModel):
    reason: str = ""


class IssueFixBody(BaseModel):
    context_sources: list[ContextSourceIn] = []
    context_config_id: str = ""


class ContextConfigCreate(BaseModel):
    name: str
    sources: list[ContextSourceIn] = []


class ContextConfigUpdate(BaseModel):
    name: str | None = None
    sources: list[ContextSourceIn] | None = None


class ChatCreate(BaseModel):
    repo_id: str | None = None
    title: str = ""


class ChatMessage(BaseModel):
    text: str


class SearchBody(BaseModel):
    query: str
    k: int = 8


class LLMSettingsUpdate(BaseModel):
    """Runtime LLM reconfiguration. Omitted fields keep their current value;
    empty API-key strings are ignored so a saved key is never wiped by accident."""
    provider: str | None = None
    model: str | None = None
    chat_model: str | None = None
    max_tokens: int | None = None
    bridge_url: str | None = None
    ollama_url: str | None = None
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    ollama_api_key: str | None = None

    def to_changes(self) -> dict:
        m = {"llm_provider": self.provider, "llm_model": self.model,
             "chat_model": self.chat_model,
             "llm_max_tokens": self.max_tokens, "bridge_url": self.bridge_url,
             "ollama_url": self.ollama_url,
             "anthropic_api_key": self.anthropic_api_key or None,
             "openai_api_key": self.openai_api_key or None,
             "gemini_api_key": self.gemini_api_key or None,
             "ollama_api_key": self.ollama_api_key or None}
        return {k: v for k, v in m.items() if v is not None}


class KnowledgeCreate(BaseModel):
    scope: str = "personal"
    title: str
    content: str
    tags: list[str] = []


class KnowledgeSearchBody(BaseModel):
    query: str
    scopes: list[str] | None = None
    k: int = 6


class ChunkSearchBody(BaseModel):
    """Chunk-level search. `rerank`/`expand` are None = 'use the configured
    default', which is distinct from an explicit False/0."""

    query: str
    scopes: list[str] | None = None
    k: int = Field(8, ge=1, le=100)
    candidates: int = Field(0, ge=0, le=500, description="0 = configured default")
    rerank: bool | None = None
    expand: int | None = Field(None, ge=0, le=5)


class AskBody(BaseModel):
    """Grounded Q&A. `rerank` defaults to None = 'let the service decide', and
    the answer path decides *on* — precision at the top of the list is what an
    answer is built from."""

    query: str
    scopes: list[str] | None = None
    k: int = Field(6, ge=1, le=20)
    rerank: bool | None = None
    expand: int | None = Field(None, ge=0, le=5)


class EvalCaseBody(BaseModel):
    """One test case. Every field optional but `input`: a case may assert only
    tool use, only abstention, or only a reference answer."""

    input: str
    expected_output: str = ""
    expected_tools: list[str] = []
    expected_tool_args: dict[str, dict] = {}
    reference_context: list[str] = []
    expect_abstention: bool = False
    tags: list[str] = []
    metrics: list[str] = []
    notes: str = ""


class EvalDatasetCreate(BaseModel):
    name: str
    description: str = ""
    cases: list[EvalCaseBody] = []


class EvalGenerateBody(BaseModel):
    """Auto-generation request. `unanswerable_ratio` is the share of cases that
    are deliberately *not* answerable from the corpus — the cases that actually
    test hallucination, since a suite of answerable questions cannot tell a
    grounded system from a confident one."""

    name: str = ""
    scopes: list[str] | None = None
    n_cases: int = Field(20, ge=1, le=200)
    include_unanswerable: bool = True
    unanswerable_ratio: float = Field(0.25, ge=0.0, le=0.9)
    seed: int | None = None


class EvalRunBody(BaseModel):
    dataset_id: str
    target: str = "knowledge_answer"
    target_config: dict = {}
    metrics: list[str] | None = None
    thresholds: dict[str, float] | None = None
    #: Bounded low by default: the target is usually LLM-backed, and a wide pool
    #: converts a rate limit into a run of spurious failures.
    max_workers: int | None = Field(None, ge=1, le=16)


class EvalCompareBody(BaseModel):
    run_a: str
    run_b: str


class ReindexBody(BaseModel):
    scope: str = Field("", description="empty = every scope")


class SaveResponseBody(BaseModel):
    scope: str = "personal"
    content: str
    title: str = ""
    conversation_id: str = ""
    tags: list[str] = []


class IngestFolderBody(BaseModel):
    scope: str = "org"
    folder: str
    include_code: bool = Field(
        False, description="also index source files, chunked on definition boundaries")


class DocSyncBody(BaseModel):
    scope: str = "org"
    options: dict[str, str] = {}


class CrawlKnobs(BaseModel):
    """The crawl policy a caller may set, as optional fields.

    All None-defaulted and emitted through `config_dict()`, which drops the
    unset ones. That distinction is the whole point: on a PATCH, "don't follow
    subdomains" and "I didn't mention subdomains" are different instructions,
    and a model with `False` defaults cannot tell them apart. The service
    clamps whatever survives against its own ceilings — these bounds are here to
    reject nonsense early with a readable error, not to be the last word.
    """

    max_depth: int | None = Field(None, ge=0, le=10)
    #: A *soft* cap. `Crawler._enforce_page_cap` trims queued URLs but leaves
    #: leased ones alone — a fetch already in flight has been paid for — so a
    #: crawl can finish up to `concurrency * lease_batch` pages past this line.
    #: Stated here because a caller who reads "max" as "never more than" will
    #: eventually file a bug about it.
    max_pages: int | None = Field(None, ge=1, le=20_000)
    follow_subdomains: bool | None = None
    respect_robots: bool | None = None
    include_patterns: list[str] | None = None
    exclude_patterns: list[str] | None = None
    strategy: str | None = Field(None, pattern="^(bfs|dfs)$")
    request_delay_seconds: float | None = Field(None, ge=0, le=60)
    concurrency: int | None = Field(None, ge=1, le=16)

    def config_dict(self) -> dict:
        return {k: v for k, v in self.model_dump().items()
                if v is not None and k in CrawlKnobs.model_fields}


class CrawlSourceCreate(CrawlKnobs):
    root_url: str
    name: str = ""
    kind: str = "website"
    scope: str = Field("team", pattern="^(personal|team|org)$")


class CrawlConfigPatch(CrawlKnobs):
    """Merge-patch of a source's crawl knobs; every field optional."""


class CrawlSiteBody(CrawlKnobs):
    """Paste-a-URL-and-crawl-it. `respect_robots` is intentionally *not*
    defaulted to False here — the default lives in `CrawlConfig` and says True,
    and an endpoint that quietly overrode it would make ignoring robots.txt the
    easy path."""

    url: str
    name: str = ""
    scope: str = Field("team", pattern="^(personal|team|org)$")


class CrawlStartBody(BaseModel):
    kind: str = Field("crawl", pattern="^(crawl|sync)$")
    #: 0 = use the source's own `max_pages`. A per-run override, not a config
    #: change, so "just grab 20 pages to see if this site is worth indexing"
    #: does not permanently shrink the source.
    max_pages: int = Field(0, ge=0, le=20_000)


# --- knowledge-source platform bodies (the /knowledge surface) ---------------
# `CrawlKnobs` above is the same policy expressed as *flat* fields, which is
# what the older /api/crawl bodies accept. These take it as a nested `config`
# object instead, because that is the shape `knowledge_sources.config_json`
# actually has — a caller who reads back a source and posts it again should not
# have to reshape it on the way in.

class CrawlConfigIn(CrawlKnobs):
    """`config` on a knowledge-source create, validated against `CrawlConfig`.

    `extra="forbid"` is the whole point of declaring it: a typo'd knob
    (`max_page`, `follow_subdomain`) silently ignored is a crawl that quietly
    does something other than what was asked for, and the person who typed it
    finds out an hour and 10,000 pages later. `CrawlConfig.extra` deliberately
    round-trips unknown keys so the crawler can gain a knob without a
    migration; that tolerance is right *inside* the system and wrong at its
    edge, where the caller is a human who can still be told.
    """

    model_config = ConfigDict(extra="forbid")


class SourceConfigIn(CrawlConfigIn):
    """`config` for any source kind: the crawl knobs plus the pull-based ones.

    One model rather than a per-kind union because `config_json` is one column
    and a caller who reads a source back should be able to post it again
    unchanged. `extra="forbid"` is inherited and still does the work that
    matters — a typo'd knob is rejected — while a knob belonging to the *other*
    engine is accepted and ignored, which is the same tolerance
    `CrawlConfig.extra` already has one layer down. The alternative, rejecting
    `folder_id` on a website source, would make the round-trip fail for anyone
    who ever changed a source's kind.
    """

    #: local_folder: the directory to index. Checked against
    #: `knowledge_local_roots` at registration, not here — the allowlist is
    #: server policy and belongs with the code that resolves paths.
    path: str | None = None
    include_code: bool | None = None
    max_file_kb: int | None = Field(None, ge=1, le=102_400)
    #: google_drive: which folder / shared drive to walk. Empty folder_id means
    #: everything the credentials can see.
    folder_id: str | None = None
    shared_drive_id: str | None = None
    max_file_mb: int | None = Field(None, ge=1, le=2_048)
    #: Shared by both: the enumeration cap, and whether a completed pass deletes
    #: index entries for items that have vanished from the source.
    max_items: int | None = Field(None, ge=1, le=100_000)
    prune_deleted: bool | None = None

    def config_dict(self) -> dict:
        return {k: v for k, v in self.model_dump().items()
                if v is not None and k in SourceConfigIn.model_fields}


class KnowledgeSourceCreate(BaseModel):
    """Register a knowledge source.

    Three engines answer for the kinds: `website` is crawled, `local_folder` and
    `google_drive` are synced (`codeforge.sync`), and the rest are accepted as
    rows so a UI can list what is planned — the start endpoints refuse those
    with a reason rather than a stack trace.

    `kind` and `kb_scope` are checked in the handler against `SOURCE_KINDS` and
    `knowledge.SCOPES` rather than by a regex here: those tuples are the
    vocabulary the rest of the platform validates against, and a pattern copied
    into this file is a second source of truth that will eventually disagree
    with them.
    """

    kind: str = "website"
    name: str = ""
    root_url: str = ""
    kb_scope: str = "team"
    config: SourceConfigIn = Field(default_factory=SourceConfigIn)


class KnowledgeCrawlBody(BaseModel):
    source_id: str
    #: 0 = use the source's own `max_pages` (see `CrawlStartBody.max_pages`).
    max_pages: int = Field(0, ge=0, le=20_000)


class KnowledgeSyncBody(BaseModel):
    """No `max_pages`: a sync's job is to make the index match the site, and a
    cap silently truncating that would leave a source looking synced while a
    section of it went stale. Use `/knowledge/crawl` for a bounded sample."""

    source_id: str


class PromptCreate(BaseModel):
    name: str
    template: str
    category: str = "general"
    description: str = ""
    tags: list[str] = []


class PromptUpdate(BaseModel):
    name: str | None = None
    template: str | None = None
    category: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    change_note: str = ""


class RollbackBody(BaseModel):
    version: int


class FlowCreate(BaseModel):
    name: str
    description: str = ""
    nodes: list[dict]
    edges: list[dict] = []
    tags: list[str] = []
    context: list[dict] = []


class FlowUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    nodes: list[dict] | None = None
    edges: list[dict] | None = None
    tags: list[str] | None = None
    context: list[dict] | None = None
    change_note: str = ""


class ResolveBody(BaseModel):
    """Smart-paste resolution: a URL/id/name → a structured reference,
    ingesting unknown repos and web/Confluence pages along the way."""
    input: str
    ingest: bool = True
    scope: str = "org"


class FlowRunCreate(BaseModel):
    inputs: dict[str, str] = {}


class ScheduleCreate(BaseModel):
    """Recurring run of a flow. spec: {"every": "hour"} |
    {"every": "day", "at": "09:00"} |
    {"every": "week", "weekday": 0, "at": "09:00"} | {"every_minutes": 30}."""
    flow_id: str
    spec: dict
    inputs: dict[str, str] = {}
    enabled: bool = True
    deliver: bool = False       # send the run report via notifiers when done


class ScheduleUpdate(BaseModel):
    spec: dict | None = None
    inputs: dict[str, str] | None = None
    enabled: bool | None = None
    deliver: bool | None = None


class LoginCode(BaseModel):
    code: str


class BrandingUpdate(BaseModel):
    """White-label: product name in UI + reports, #rrggbb accent color."""
    brand_name: str | None = None
    brand_accent: str | None = None


class FlowGateBody(BaseModel):
    note: str = ""
    reason: str = ""


class AgentProfileUpdate(BaseModel):
    """Per-agent LLM routing + availability. None = leave unchanged."""
    provider: str | None = None
    model: str | None = None
    max_tokens: int | None = Field(None, ge=0, le=64000)
    temperature: float | None = Field(None, ge=0, le=2)
    enabled: bool | None = None
    extra_focus: str | None = None
    max_steps: int | None = Field(None, ge=0, le=32)  # 0 = platform default


class ApiKeyCreate(BaseModel):
    name: str
    role: str = Field("operator", pattern="^(viewer|operator|admin)$")


class PolicyUpdate(BaseModel):
    disabled_connectors: list[str] | None = None
    disabled_node_types: list[str] | None = None


class ShareCreate(BaseModel):
    label: str
    repo_id: str = ""
    kb_scope: str = Field("", pattern="^(|personal|team|org)$")
    expires_days: float | None = Field(
        None, ge=0, le=3650, description="0 or null = never expires")
    # Deprecated alias for `expires_days`, kept because the field shipped under
    # this name and a share link is minted by scripts and SDK callers we do not
    # control — silently 422-ing their existing payload would break working
    # integrations for a rename. `expires_days` is canonical (it matches the
    # `expires_at` it produces); if both arrive, the canonical name wins.
    ttl_days: float | None = Field(
        None, ge=0, le=3650,
        description="deprecated alias for expires_days")
    capture_leads: bool = True

    @property
    def lifetime_days(self) -> float:
        for value in (self.expires_days, self.ttl_days):
            if value is not None:
                return value
        return 0.0


class ShareMessage(BaseModel):
    text: str
    conversation_id: str = ""


class ShareLead(BaseModel):
    """A visitor asking to be contacted about something the material could not
    answer. Unauthenticated input, so every field is bounded here as well as in
    the service: the model is what stops an oversized body before it is read."""

    conversation_id: str
    email: str = Field(max_length=254)
    note: str = Field("", max_length=2000)


class PromptRunBody(BaseModel):
    variables: dict[str, str] = {}
    max_tokens: int = 1000


class BackendSettingsUpdate(BaseModel):
    graph_backend: str | None = None
    vector_backend: str | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    document_backend: str | None = None
    cache_backend: str | None = None
    storage_purposes: str | None = None
    embedding_dim: int | None = Field(None, ge=64, le=4096)
    # Client-side pacing. -1 disables it (paid tier); 0 means "provider default",
    # which for Gemini is its free-tier ceiling.
    embedding_rpm: int | None = Field(None, ge=-1, le=100_000)
    embedding_tpm: int | None = Field(None, ge=-1, le=100_000_000)
    neo4j_uri: str | None = None
    neo4j_user: str | None = None
    neo4j_password: str | None = None


class EmbeddingTestBody(BaseModel):
    provider: str = Field("", description="empty = the configured provider")
    model: str = ""
    api_key: str = Field("", description="not persisted; blank uses the saved key")
    dim: int = Field(0, ge=0, le=4096, description="0 = the model's native size")
    base_url: str = Field("", description="Ollama endpoint; blank uses the saved one")


class EmbeddingSettingsUpdate(BaseModel):
    provider: str = Field("", description="empty = keep the current provider")
    model: str = ""
    dim: int = Field(0, ge=0, le=4096, description="0 = the model's native size")
    api_key: str = Field("", description="blank keeps the saved key")
    base_url: str = Field("", description="Ollama endpoint (applies immediately)")
    rpm: int | None = Field(None, ge=-1, le=100_000,
                           description="0 = provider default, -1 = unlimited")
    tpm: int | None = Field(None, ge=-1, le=100_000_000)


class RetrievalSettingsUpdate(BaseModel):
    """Retrieval + chunking tuning. All optional; only what you send changes."""

    retrieval_hybrid: bool | None = None
    retrieval_candidates: int | None = Field(None, ge=1, le=500)
    retrieval_neighbor_expansion: int | None = Field(None, ge=0, le=5)
    hybrid_rrf_k: int | None = Field(None, ge=1, le=1000)
    hybrid_dense_weight: float | None = Field(None, ge=0.0, le=10.0)
    hybrid_lexical_weight: float | None = Field(None, ge=0.0, le=10.0)
    rerank_provider: str | None = None
    rerank_model: str | None = Field(None, description='"" = the platform LLM model')
    rerank_candidates: int | None = Field(None, ge=1, le=200)
    rerank_min_score: float | None = Field(None, ge=0.0, le=10.0)
    rerank_max_chars: int | None = Field(None, ge=100, le=8000)
    chunk_target_tokens: int | None = Field(None, ge=64, le=4000)
    chunk_max_tokens: int | None = Field(None, ge=64, le=8000)
    chunk_min_tokens: int | None = Field(None, ge=1, le=1000)
    chunk_overlap_tokens: int | None = Field(None, ge=0, le=1000)
    chunk_contextualize: bool | None = None


def create_app(container: Container | None = None) -> FastAPI:
    c = container or Container()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        c.start_background()
        # A crawl that was running when the process died left its frontier in
        # the database and its job row marked `running` with a heartbeat that
        # will never beat again. Picking those up here is the difference
        # between "resume where you left off" and a job that is stuck forever.
        try:
            resumed = c.crawls.recover_interrupted()
            if resumed:
                log.info("resumed %d interrupted crawl job(s)", len(resumed))
        except Exception:                    # noqa: BLE001 — never block boot
            log.exception("could not resume interrupted crawls")
        yield
        # claude_local/codex_local keep live CLI child processes running
        # across chat turns (see _cli_session_pool in codeforge/llm/
        # providers.py) — without this they'd survive the server that spawned
        # them.
        from codeforge.llm.providers import _cli_session_pool
        _cli_session_pool.close_all()
        c.crawls.close()
        c.syncs.close()

    app = FastAPI(title="CodeForge", version=__version__,
                  description="Embeddable coding-agent platform", lifespan=lifespan)
    app.state.container = c
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                       allow_headers=["*"])

    # Role-gated auth. Credentials: the legacy `auth_token` setting (admin) or
    # API keys with roles (viewer < operator < admin). With NO credentials
    # configured the API stays open (single-user dev mode) — creating the
    # first key or setting auth_token turns enforcement on.
    ADMIN_PATHS = ("/api/settings", "/api/keys", "/api/policies", "/api/audit",
                   "/api/shares")

    # POSTs that only *read*: checking an evidence pack is what an auditor with
    # a viewer key is there to do, and it changes nothing.
    READ_ONLY_POSTS = ("/api/evidence/verify", "/api/evidence/render",
                       "/api/trust/jury/check", "/api/trust/canary/preview")

    def _required_role(request: Request) -> str:
        path = request.url.path
        if path.startswith(ADMIN_PATHS) or (
                request.method != "GET" and path.startswith("/api/connectors")):
            return "admin"
        if request.method == "POST" and path in READ_ONLY_POSTS:
            return "viewer"
        return "viewer" if request.method in ("GET", "HEAD", "OPTIONS") else "operator"

    def auth(request: Request) -> None:
        from codeforge.security import role_at_least
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.startswith("Bearer ") else ""
        legacy = c.settings.auth_token
        if token and legacy and hmac.compare_digest(token, legacy):
            actor, role = "root", "admin"
        elif token and (rec := c.api_keys.resolve(token)):
            actor, role = rec["name"], rec["role"]
        elif legacy or c.api_keys.count():
            raise HTTPException(401, "invalid or missing bearer token")
        else:
            actor, role = "anonymous", "admin"    # open dev mode
        request.state.actor, request.state.role = actor, role
        required = _required_role(request)
        if not role_at_least(role, required):
            raise HTTPException(403, f"requires the {required} role")

    dep = [Depends(auth)]

    SHARE_PREFIX = "/api/public/share/"

    def _audit_path(path: str) -> str:
        """Strip a share token out of a path before it is persisted.

        A share token is a live bearer credential that travels in the URL, so
        recording the raw path would write working links into the audit trail in
        plaintext — defeating the point of storing only their hash. The share
        routes record their own entry keyed on `share:<share_id>`, which is the
        useful identifier anyway.
        """
        if not path.startswith(SHARE_PREFIX):
            return path
        tail = path[len(SHARE_PREFIX):].split("/", 1)
        suffix = f"/{tail[1]}" if len(tail) > 1 else ""
        return f"{SHARE_PREFIX}<redacted>{suffix}"

    @app.middleware("http")
    async def audit_mutations(request: Request, call_next):
        response = await call_next(request)
        if (request.method not in ("GET", "HEAD", "OPTIONS")
                and request.url.path.startswith("/api/")):
            c.audit.record(getattr(request.state, "actor", "unknown"),
                           f"{request.method} {_audit_path(request.url.path)}",
                           status=str(response.status_code))
        return response

    # ---------------- system -------------------------------------------
    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "ts": time.time(),
                "graph_backend": c.settings.graph_backend,
                "llm_provider": c.settings.llm_provider}

    @app.get("/api/metrics", dependencies=dep)
    def metrics_json() -> dict:
        return METRICS.snapshot()

    @app.get("/metrics")
    def metrics_prometheus() -> Response:
        return Response(METRICS.prometheus(), media_type="text/plain")

    @app.get("/api/usage", dependencies=dep)
    def usage(recent: int = 50) -> dict:
        """LLM usage: totals, per-model and per-context aggregates, recent
        calls. Tokens are estimates; costs indicative."""
        return c.usage.snapshot(recent=min(recent, 500))

    @app.get("/api/logs", dependencies=dep)
    def logs(limit: int = 200, level: str | None = None) -> list[dict]:
        return LOG_BUFFER.tail(limit=limit, level=level)

    @app.get("/api/events", dependencies=dep)
    def events(topic: str = "", limit: int = 100) -> list[dict]:
        return c.bus.recent(topic_prefix=topic, limit=limit)

    @app.get("/api/settings", dependencies=dep)
    def get_settings() -> dict:
        return c.settings_snapshot()

    @app.get("/api/branding")
    def branding() -> dict:
        # un-gated: the UI needs the product name/accent before login,
        # and neither is a secret
        return c.branding()

    @app.put("/api/settings/branding", dependencies=dep)
    def update_branding(body: BrandingUpdate) -> dict:
        try:
            return c.reconfigure_branding(brand_name=body.brand_name,
                                          brand_accent=body.brand_accent)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.put("/api/settings/llm", dependencies=dep)
    def update_llm(body: LLMSettingsUpdate) -> dict:
        """Switch LLM provider/model at runtime (e.g. to the VS Code bridge).
        Takes effect immediately and persists across restarts."""
        try:
            return c.reconfigure_llm(**body.to_changes())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/settings/llm/test", dependencies=dep)
    def test_llm(body: LLMSettingsUpdate | None = None) -> dict:
        """Probe a provider (current settings, or the supplied overrides) without
        saving — lets the user confirm a bridge/key works before switching."""
        return c.test_llm(**(body.to_changes() if body else {}))

    @app.get("/api/connectors", dependencies=dep)
    def list_connectors() -> list[dict]:
        """Connector catalog: every registered integration with its kind,
        capabilities, config status (secrets redacted), and whether it is
        the active choice for its kind."""
        return c.connector_catalog()

    @app.put("/api/connectors/{connector_id}", dependencies=dep)
    def configure_connector(connector_id: str, body: dict[str, str]) -> dict:
        """Set a connector's credentials at runtime (empty string clears one).
        Only the fields declared in the connector's manifest are accepted."""
        from codeforge.integrations.manifest import get_manifest
        manifest = get_manifest(connector_id)
        if manifest is None:
            raise HTTPException(404, f"unknown connector '{connector_id}'")
        if manifest.sdk_only:
            raise HTTPException(422, f"{connector_id} is configurable via the SDK only")
        allowed = {f.setting for f in manifest.config}
        unknown = set(body) - allowed
        if unknown:
            raise HTTPException(422, f"fields not accepted by {connector_id}: "
                                     f"{sorted(unknown)}; allowed: {sorted(allowed)}")
        if not body:
            raise HTTPException(422, "no fields provided")
        catalog = c.reconfigure_connectors(**body)
        return next(x for x in catalog if x["id"] == connector_id)

    @app.post("/api/connectors/{connector_id}/test", dependencies=dep)
    def test_connector(connector_id: str) -> dict:
        """Non-intrusive health check: reachability + credentials via the
        smallest read the service offers. ok=null means the connector has no
        safe probe (e.g. webhooks, which would post a visible message)."""
        from codeforge.integrations.health import timed_probe
        from codeforge.integrations.manifest import get_manifest
        if get_manifest(connector_id) is None:
            raise HTTPException(404, f"unknown connector '{connector_id}'")
        return timed_probe(connector_id, c.settings)

    @app.post("/api/connectors/{connector_id}/login", dependencies=dep)
    def start_connector_login(connector_id: str) -> dict:
        """Begin an in-product OAuth 2.0 sign-in for an agent-CLI connector:
        spawns the vendor's own login command (authorization-code + PKCE for
        Claude/Codex, GitHub's device-authorization grant for Copilot) and
        surfaces the auth URL / device code for the browser leg."""
        try:
            return c.cli_login.start(connector_id)
        except KeyError:
            raise HTTPException(404, f"no sign-in flow for '{connector_id}'")
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @app.get("/api/connectors/{connector_id}/login", dependencies=dep)
    def connector_login_status(connector_id: str) -> dict:
        """Poll the in-flight sign-in: status, auth URL, device code, whether
        the CLI is waiting for a pasted authorization code, transcript tail."""
        return c.cli_login.status(connector_id)

    @app.post("/api/connectors/{connector_id}/login/code", dependencies=dep)
    def submit_connector_login_code(connector_id: str, body: LoginCode) -> dict:
        """Hand the authorization code the browser displayed back to the
        waiting CLI (flows without a localhost callback use paste-back)."""
        try:
            return c.cli_login.submit_code(connector_id, body.code)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @app.delete("/api/connectors/{connector_id}/login", dependencies=dep)
    def cancel_connector_login(connector_id: str) -> dict:
        return c.cli_login.cancel(connector_id)

    @app.put("/api/settings/backends", dependencies=dep)
    def update_backends(body: BackendSettingsUpdate) -> dict:
        """Persist storage-backend changes. These own live DB state, so they are
        applied on the next restart rather than hot-swapped."""
        changes = {k: v for k, v in body.model_dump().items() if v is not None}
        if not changes:
            raise HTTPException(422, "no backend fields provided")
        try:
            result = c.set_pending_backend_overrides(**changes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**result, "settings": c.settings_snapshot()}

    @app.put("/api/settings/embeddings", dependencies=dep)
    def update_embeddings(body: EmbeddingSettingsUpdate) -> dict:
        """Change the embedding configuration.

        Credential and rate-limit changes apply immediately (same vector space).
        Provider/model/dimension changes are staged for restart and need a
        reindex afterwards, because they invalidate every stored vector. The
        response says which happened.
        """
        try:
            result = c.reconfigure_embeddings(
                provider=body.provider, model=body.model, dim=body.dim or 0,
                api_key=body.api_key, base_url=body.base_url,
                rpm=body.rpm, tpm=body.tpm)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**result, "settings": c.settings_snapshot()}

    @app.post("/api/settings/embeddings/test", dependencies=dep)
    def test_embeddings(body: EmbeddingTestBody) -> dict:
        """Try a candidate embedding provider/model/key without saving it.

        Embedding backends only change on restart, so a bad key or a typo'd
        model id would otherwise be discovered by the server failing to embed
        anything after it comes back up.
        """
        try:
            return c.probe_embedder(provider=body.provider, model=body.model,
                                    api_key=body.api_key, dim=body.dim or 0,
                                    base_url=body.base_url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.put("/api/settings/retrieval", dependencies=dep)
    def update_retrieval(body: RetrievalSettingsUpdate) -> dict:
        """Tune retrieval and chunking at runtime.

        Hot-applied, unlike `/settings/backends`: nothing here owns database
        state. Chunking changes are the exception worth reading the response
        for — they only affect newly ingested documents, so the reply flags
        whether a reindex is recommended.
        """
        changes = {k: v for k, v in body.model_dump().items() if v is not None}
        if not changes:
            raise HTTPException(422, "no retrieval fields provided")
        try:
            result = c.reconfigure_retrieval(**changes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**result, "settings": c.settings_snapshot()}

    # ---------------- evaluation ------------------------------------------
    # Datasets, scored runs, live progress and run-to-run comparison. Runs are
    # started rather than awaited: a suite against an LLM-backed target takes
    # minutes, so the POST returns a run id and progress arrives over
    # `/events`. Everything here is standard-library scoring — see codeforge/eval.

    def _eval_errors(fn):
        try:
            return fn()
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\"")) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/evals/targets", dependencies=dep)
    def eval_targets() -> list[dict]:
        return c.evals.targets()

    @app.get("/api/evals/metrics", dependencies=dep)
    def eval_metrics() -> list[dict]:
        return c.evals.metrics()

    @app.get("/api/evals/datasets", dependencies=dep)
    def eval_list_datasets() -> list[dict]:
        return c.evals.list_datasets()

    @app.post("/api/evals/datasets", dependencies=dep, status_code=201)
    def eval_create_dataset(body: EvalDatasetCreate) -> dict:
        return _eval_errors(lambda: c.evals.create_dataset(
            body.name, body.description, [x.model_dump() for x in body.cases]))

    @app.post("/api/evals/datasets/generate", dependencies=dep, status_code=201)
    def eval_generate_dataset(body: EvalGenerateBody) -> dict:
        """Write a dataset from the knowledge base, questions and answers both.

        Synchronous, unlike starting a run: generation is bounded by `n_cases`,
        and a half-written dataset is worse than one that took a minute. Cases
        whose reference answer cannot be confirmed against their source passage
        are dropped rather than kept — a bad case fails a correct system forever.
        """
        return _eval_errors(lambda: c.evals.generate_dataset(
            name=body.name, scopes=body.scopes, n_cases=body.n_cases,
            include_unanswerable=body.include_unanswerable,
            unanswerable_ratio=body.unanswerable_ratio, seed=body.seed))

    @app.get("/api/evals/datasets/{dataset_id}", dependencies=dep)
    def eval_get_dataset(dataset_id: str) -> dict:
        return _eval_errors(lambda: c.evals.get_dataset(dataset_id))

    @app.delete("/api/evals/datasets/{dataset_id}", dependencies=dep)
    def eval_delete_dataset(dataset_id: str) -> dict:
        return {"deleted": c.evals.delete_dataset(dataset_id)}

    @app.get("/api/evals/runs", dependencies=dep)
    def eval_list_runs(dataset_id: str = "",
                       limit: int = Query(50, ge=1, le=500)) -> list[dict]:
        """Run summaries — deliberately without per-case results.

        A 200-case run carries every answer and every retrieved passage it
        scored. Shipping that on a list poll is what makes an evaluation UI feel
        broken; `GET /api/evals/runs/{id}` serves the full record.
        """
        return c.evals.list_runs(dataset_id=dataset_id, limit=limit)

    @app.post("/api/evals/runs", dependencies=dep, status_code=202)
    def eval_start_run(body: EvalRunBody) -> dict:
        return _eval_errors(lambda: c.evals.start_run(
            body.dataset_id, body.target, target_config=body.target_config,
            metrics=body.metrics, thresholds=body.thresholds,
            max_workers=body.max_workers))

    @app.post("/api/evals/runs/compare", dependencies=dep)
    def eval_compare_runs(body: EvalCompareBody) -> dict:
        return _eval_errors(lambda: c.evals.compare(body.run_a, body.run_b))

    @app.get("/api/evals/runs/{run_id}", dependencies=dep)
    def eval_get_run(run_id: str) -> dict:
        return _eval_errors(lambda: c.evals.get_run(run_id))

    @app.post("/api/evals/runs/{run_id}/cancel", dependencies=dep)
    def eval_cancel_run(run_id: str) -> dict:
        return _eval_errors(lambda: c.evals.cancel_run(run_id))

    @app.get("/api/evals/runs/{run_id}/events", dependencies=dep)
    def eval_run_events(run_id: str) -> StreamingResponse:
        """NDJSON progress frames, framed like the crawl and chat streams.

        The first frame is a snapshot, so a client attaching to a run already in
        flight renders immediately instead of waiting for the next case.
        """
        def gen():
            try:
                for event in c.evals.stream(run_id):
                    yield json.dumps(event) + "\n"
            except Exception as exc:  # noqa: BLE001 — don't 500 mid-stream
                yield json.dumps({"type": "error", "error": str(exc)}) + "\n"
        return StreamingResponse(gen(), media_type="application/x-ndjson")

    # ---------------- repositories --------------------------------------
    @app.get("/api/repos", dependencies=dep)
    def list_repos() -> list[dict]:
        return c.pipeline.list_repos()

    @app.post("/api/repos", dependencies=dep, status_code=201)
    def create_repo(body: RepoCreate) -> dict:
        if not body.url and not body.local_path:
            raise HTTPException(422, "either url or local_path is required")
        repo = c.pipeline.register_repo(url=body.url, local_path=body.local_path,
                                        name=body.name, branch=body.branch)
        c.retriever.set_repo_root(repo["id"], repo["local_path"])
        return repo

    @app.get("/api/repos/{repo_id}", dependencies=dep)
    def get_repo(repo_id: str) -> dict:
        try:
            repo = c.pipeline.get_repo(repo_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        repo["graph"] = c.graph.stats(repo_id)
        repo["embeddings"] = c.vectors.count(repo_id)
        return repo

    @app.delete("/api/repos/{repo_id}", dependencies=dep)
    def delete_repo(repo_id: str) -> dict:
        c.pipeline.delete_repo(repo_id)
        return {"deleted": repo_id}

    @app.get("/api/repos/{repo_id}/files", dependencies=dep)
    def repo_files(repo_id: str, prefix: str = "") -> list[dict]:
        nodes = c.graph.find_nodes(repo_id, kind="File", limit=20000)
        files = [{"path": n.path, "language": n.language,
                  "loc": n.metadata.get("loc", 0)} for n in nodes]
        if prefix:
            files = [f for f in files if f["path"].startswith(prefix)]
        return sorted(files, key=lambda f: f["path"])

    @app.get("/api/repos/{repo_id}/file", dependencies=dep)
    def repo_file_content(repo_id: str, path: str) -> dict:
        repo = c.pipeline.get_repo(repo_id)
        full = (Path(repo["local_path"]) / path).resolve()
        if not str(full).startswith(str(Path(repo["local_path"]).resolve())):
            raise HTTPException(400, "path escapes repository")
        if not full.exists():
            raise HTTPException(404, "file not found")
        return {"path": path, "content": full.read_text(encoding="utf-8", errors="replace")}

    # ---------------- pipeline -------------------------------------------
    @app.post("/api/repos/{repo_id}/runs", dependencies=dep, status_code=201)
    def start_run(repo_id: str, body: RunCreate) -> dict:
        try:
            return c.pipeline.start_run(repo_id, kind=body.kind)
        except (ValueError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/runs", dependencies=dep)
    def list_runs(repo_id: str | None = None) -> list[dict]:
        return c.pipeline.list_runs(repo_id=repo_id)

    @app.get("/api/runs/{run_id}", dependencies=dep)
    def run_status(run_id: str) -> dict:
        try:
            return c.pipeline.run_status(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/runs/{run_id}/files", dependencies=dep)
    def run_files(run_id: str, status: str | None = None, limit: int = 200) -> list[dict]:
        return c.pipeline.file_tasks(run_id, status=status, limit=limit)

    @app.post("/api/runs/{run_id}/pause", dependencies=dep)
    def pause_run(run_id: str) -> dict:
        return c.pipeline.pause(run_id)

    @app.post("/api/runs/{run_id}/resume", dependencies=dep)
    def resume_run(run_id: str) -> dict:
        return c.pipeline.resume(run_id)

    @app.post("/api/runs/{run_id}/stop", dependencies=dep)
    def stop_run(run_id: str) -> dict:
        return c.pipeline.stop(run_id)

    @app.post("/api/runs/{run_id}/cancel", dependencies=dep)
    def cancel_run(run_id: str) -> dict:
        return c.pipeline.cancel(run_id)

    @app.post("/api/runs/{run_id}/restart", dependencies=dep)
    def restart_run(run_id: str) -> dict:
        return c.pipeline.restart(run_id)

    @app.post("/api/runs/{run_id}/retry-failed", dependencies=dep)
    def retry_failed(run_id: str) -> dict:
        return c.pipeline.retry_failed(run_id)

    @app.post("/api/runs/{run_id}/skip", dependencies=dep)
    def skip_files(run_id: str, body: PathsBody) -> dict:
        if not body.paths:
            raise HTTPException(422, "paths required")
        return c.pipeline.skip_files(run_id, body.paths)

    @app.post("/api/runs/{run_id}/reprocess", dependencies=dep)
    def reprocess(run_id: str, body: PathsBody) -> dict:
        return c.pipeline.reprocess(run_id, paths=body.paths or None, folder=body.folder)

    @app.post("/api/repos/{repo_id}/truncate", dependencies=dep)
    def truncate_index(repo_id: str, body: PathsBody) -> dict:
        """Remove ingested graph/vector data for a folder (or the whole repo
        when no folder is given). Registration and run history are kept."""
        try:
            return c.pipeline.truncate_index(repo_id, folder=body.folder or "")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/repos/{repo_id}/sync", dependencies=dep)
    def manual_sync(repo_id: str) -> dict:
        try:
            return c.pipeline.start_run(repo_id, kind="incremental")
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    # ---------------- graph & search --------------------------------------
    @app.get("/api/repos/{repo_id}/graph", dependencies=dep)
    def graph_subgraph(repo_id: str, center: str | None = None, depth: int = 2,
                       max_nodes: int = Query(300, le=1000)) -> dict:
        return c.graph.subgraph(repo_id, center=center, depth=depth, max_nodes=max_nodes)

    @app.get("/api/repos/{repo_id}/graph/stats", dependencies=dep)
    def graph_stats(repo_id: str) -> dict:
        return c.graph.stats(repo_id)

    @app.get("/api/nodes/{node_id}", dependencies=dep)
    def get_node(node_id: str) -> dict:
        node = c.graph.get_node(node_id)
        if not node:
            raise HTTPException(404, "node not found")
        return {**node.__dict__,
                "neighbors": [{"id": a["node"].id, "name": a["node"].qualified_name,
                               "kind": a["node"].kind, "edge": a["edge_kind"],
                               "direction": a["direction"]}
                              for a in c.graph.neighbors(node_id, limit=50)]}

    @app.post("/api/repos/{repo_id}/impact", dependencies=dep)
    def repo_impact(repo_id: str, body: ImpactBody) -> dict:
        """Blast radius of a hypothetical change: pass `paths` (files you intend
        to touch) or a unified `diff` (exact lines, so changed functions and
        their callers are named too)."""
        try:
            c.pipeline.get_repo(repo_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        if not body.paths and not body.diff.strip():
            raise HTTPException(422, "send `paths` or a unified `diff`")
        if body.diff.strip():
            return c.impact.for_diff(repo_id, body.diff, max_depth=body.max_depth)
        return c.impact.for_paths(repo_id, body.paths, max_depth=body.max_depth)

    @app.post("/api/repos/{repo_id}/search", dependencies=dep)
    def search(repo_id: str, body: SearchBody) -> list[dict]:
        ctx = c.retriever.retrieve(repo_id, body.query, k=body.k)
        return ctx.snippets

    # ---------------- chat --------------------------------------------------
    @app.post("/api/conversations", dependencies=dep, status_code=201)
    def create_conversation(body: ChatCreate) -> dict:
        return c.chat.create(body.repo_id, body.title)

    @app.get("/api/conversations", dependencies=dep)
    def list_conversations(repo_id: str | None = None) -> list[dict]:
        return c.chat.list(repo_id)

    @app.delete("/api/conversations", dependencies=dep)
    def clear_conversations(request: Request, repo_id: str | None = None,
                            include_shared: bool = False,
                            confirm: str = Query("", description="must be 'delete'")) -> dict:
        """Delete conversations in bulk. Irreversible.

        `confirm=delete` is required. A destructive, unrecoverable bulk action
        reachable by a bare `DELETE /api/conversations` is one stray fetch — or
        one over-eager API client following a link — away from wiping the
        history, and no UI confirmation dialog protects the endpoint itself.

        Conversations started through a public share link are preserved unless
        `include_shared=true`: they belong to visitors and carry captured leads,
        so "clear my chat history" must not silently take them too. The response
        reports how many were spared, so the caller can say so rather than
        leaving the user to wonder why a count looks short.
        """
        if confirm != "delete":
            raise HTTPException(422, "pass confirm=delete to clear conversations")
        result = c.chat.clear(repo_id=repo_id, include_shared=include_shared)
        c.audit.record(getattr(request.state, "actor", "unknown"),
                       "DELETE /api/conversations", detail=result)
        return result

    @app.delete("/api/conversations/{conversation_id}", dependencies=dep)
    def delete_conversation(conversation_id: str, request: Request) -> dict:
        """Delete one conversation, its messages, its pending actions and any
        share binding. Irreversible, but single-target, so it needs no
        confirmation token the way the bulk route does."""
        try:
            result = c.chat.delete(conversation_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'\"")) from exc
        c.audit.record(getattr(request.state, "actor", "unknown"),
                       "DELETE /api/conversations/{id}", detail=result)
        return result

    @app.get("/api/conversations/{conversation_id}/messages", dependencies=dep)
    def conversation_history(conversation_id: str) -> list[dict]:
        return c.chat.history(conversation_id)

    @app.post("/api/conversations/{conversation_id}/messages", dependencies=dep)
    def send_message(conversation_id: str, body: ChatMessage) -> dict:
        try:
            return c.chat.send(conversation_id, body.text)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/conversations/{conversation_id}/messages/stream", dependencies=dep)
    def send_message_stream(conversation_id: str, body: ChatMessage) -> StreamingResponse:
        """NDJSON stream of {"type": "delta", "text": ...} chunks as the model
        generates them, terminated by {"type": "done"} (or "error"). Mirrors
        the Aurora backend's /chat/stream framing."""
        def gen():
            try:
                for chunk in c.chat.send_stream(conversation_id, body.text):
                    yield json.dumps({"type": "delta", "text": chunk}) + "\n"
                yield json.dumps({"type": "done"}) + "\n"
            except KeyError as exc:
                yield json.dumps({"type": "error", "error": str(exc)}) + "\n"
            except Exception as exc:  # noqa: BLE001 — surface to the UI, don't 500 mid-stream
                yield json.dumps({"type": "error", "error": str(exc)}) + "\n"
        return StreamingResponse(gen(), media_type="application/x-ndjson")

    # ---------------- chat-authored workflow drafts --------------------------
    # Propose-then-save: the chat agent stages a workflow as a pending draft
    # (it never persists silently); the user approves it here. These are more
    # specific than /messages so ordering is safe, but kept adjacent for clarity.
    @app.get("/api/conversations/{conversation_id}/drafts", dependencies=dep)
    def list_drafts(conversation_id: str) -> list[dict]:
        return c.chat.list_drafts(conversation_id)

    @app.post("/api/conversations/{conversation_id}/drafts/{draft_id}/save",
              dependencies=dep, status_code=201)
    def save_draft(conversation_id: str, draft_id: str) -> dict:
        try:
            return c.chat.save_draft(conversation_id, draft_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            # already saved/discarded, or authoring unavailable
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/conversations/{conversation_id}/drafts/{draft_id}/discard",
              dependencies=dep)
    def discard_draft(conversation_id: str, draft_id: str) -> dict:
        try:
            return c.chat.discard_draft(conversation_id, draft_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    # ---------------- chat-proposed connector writes + RAG fixes -------------
    # Same propose-then-approve shape as drafts above, generalized: Part 2
    # (connector_write) and Part 3 (rag_fix) both stage a PendingActions
    # record and resolve through this ONE family instead of duplicating
    # save/discard per kind. /writes/... below are thin aliases kept for the
    # Part-2 naming — both URLs resolve the same pending action.
    @app.get("/api/conversations/{conversation_id}/pending", dependencies=dep)
    def list_pending(conversation_id: str) -> list[dict]:
        return c.chat.list_pending(conversation_id)

    @app.post("/api/conversations/{conversation_id}/pending/{pending_id}/approve",
              dependencies=dep)
    def approve_pending(conversation_id: str, pending_id: str) -> dict:
        try:
            return c.chat.approve_pending(conversation_id, pending_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        except RuntimeError as exc:
            # execution failed — the action stays pending so the user can
            # retry or discard it instead of losing the proposal
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/conversations/{conversation_id}/pending/{pending_id}/discard",
              dependencies=dep)
    def discard_pending(conversation_id: str, pending_id: str) -> dict:
        try:
            return c.chat.discard_pending(conversation_id, pending_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/conversations/{conversation_id}/writes", dependencies=dep)
    def list_writes(conversation_id: str) -> list[dict]:
        return list_pending(conversation_id)

    @app.post("/api/conversations/{conversation_id}/writes/{pending_id}/approve",
              dependencies=dep)
    def approve_write(conversation_id: str, pending_id: str) -> dict:
        return approve_pending(conversation_id, pending_id)

    @app.post("/api/conversations/{conversation_id}/writes/{pending_id}/discard",
              dependencies=dep)
    def discard_write(conversation_id: str, pending_id: str) -> dict:
        return discard_pending(conversation_id, pending_id)

    # ---------------- knowledge ----------------------------------------------
    @app.post("/api/knowledge/search", dependencies=dep)
    def knowledge_search(body: KnowledgeSearchBody) -> list[dict]:
        try:
            return c.knowledge.search(body.query, scopes=body.scopes, k=body.k)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/knowledge/search-chunks", dependencies=dep)
    def knowledge_search_chunks(body: ChunkSearchBody) -> dict:
        """Chunk-level hybrid search with retrieval provenance.

        Separate from `/search` because it answers a different question: which
        *passages* are relevant, and why each one was retrieved (dense rank,
        BM25 rank, rerank score). That detail is what makes a bad result
        debuggable instead of merely disappointing.
        """
        try:
            hits = c.knowledge.search_chunks(
                body.query, scopes=body.scopes, k=body.k,
                candidates=body.candidates or 0, rerank=body.rerank,
                expand=body.expand)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"query": body.query, "strategy": c.knowledge.describe_retrieval(),
                "hits": hits}

    @app.post("/api/knowledge/ask", dependencies=dep)
    def knowledge_ask(body: AskBody) -> dict:
        """Answer a question from the knowledge base, with checkable sources.

        The difference from `/search-chunks` is not presentation. That endpoint
        returns passages and leaves the reading to the user; this one commits to
        an answer and then hands over everything needed to falsify it — the page
        URL, the section, the passage text, and a verbatim quote that the server
        has already located inside the stored chunk.

        `answered: false` is a normal, useful response, not an error: it means
        retrieval found nothing that supports an answer, and saying so is the
        entire point of grounding. Callers should render it as "not in the
        knowledge base" rather than as a failure.
        """
        try:
            return c.answers.ask(body.query, scopes=body.scopes, k=body.k,
                                 rerank=body.rerank, expand=body.expand).to_dict()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/knowledge/retrieval", dependencies=dep)
    def knowledge_retrieval_config() -> dict:
        """The retrieval stack actually in use.

        Every stage degrades silently by design — no sqlite-vec falls back to a
        brute-force scan, no API key falls back to the local hash embedder, the
        mock LLM disables reranking. Good for uptime, impossible to debug
        without a way to read back what really ran.
        """
        return c.knowledge.describe_retrieval()

    @app.post("/api/knowledge/reindex", dependencies=dep)
    def knowledge_reindex(body: ReindexBody) -> dict:
        """Re-chunk and re-embed stored documents with the current settings.

        Needed after changing the chunker, the contextual prefix or the
        embedding model: existing chunks keep whatever they were built with, so
        without this an upgrade only improves documents ingested after it.
        """
        try:
            return c.knowledge.reindex(body.scope or "")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/knowledge/save-response", dependencies=dep, status_code=201)
    def knowledge_save_response(body: SaveResponseBody) -> dict:
        """'Save this AI response to memory' — from chat or any client."""
        try:
            return c.knowledge.save_message(body.scope, body.content, title=body.title,
                                            conversation_id=body.conversation_id,
                                            tags=body.tags or None)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/knowledge/ingest-folder", dependencies=dep)
    def knowledge_ingest_folder(body: IngestFolderBody) -> dict:
        """Index a local folder of documents into a scope, once.

        Handles Markdown/RST/TXT/CSV plus PDF, Word, Excel, PowerPoint and HTML.
        Formats whose parser is not installed come back named in
        `missing_parsers` with an `install_hint` rather than silently absent.

        **The folder must be inside `knowledge_local_roots`, which is empty by
        default** — so this endpoint indexes nothing until a server operator
        says which directories it may read. That is a deliberate break with the
        previous behaviour, which accepted any absolute path from any caller
        holding the `operator` role and copied its text into a scope that a
        shared chat link can read back; `~/.ssh` and `~/.aws` were reachable
        that way. See `codeforge.sync.local_folder.resolve_local_root`.

        For a folder that should stay indexed rather than being imported once,
        register it as a `local_folder` source (POST /knowledge) — that gets
        incremental re-sync, progress and deletion propagation. This endpoint
        remains the one-shot import.
        """
        from codeforge.sync.local_folder import resolve_local_root
        try:
            folder = resolve_local_root(body.folder, c.settings)
            return c.knowledge.ingest_folder(body.scope, str(folder),
                                             include_code=body.include_code)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/knowledge/upload", dependencies=dep)
    async def knowledge_upload(scope: str = Form(...),
                               files: list[UploadFile] = File(...)) -> dict:
        """Index uploaded documents into a scope.

        The counterpart to `ingest-folder` for a caller who is not on the
        server. `ingest-folder` needs a path the *server* can see, which is fine
        for a shared drive mounted next to the deployment and useless for a
        client who has the handbook on their laptop — so this stages the upload
        into a temp directory and hands the same `(name, path)` pairs to
        `ingest_files`, which runs the identical extraction and chunking.

        Uploads are streamed to disk in chunks and abandoned the moment they
        pass `MAX_UPLOAD_BYTES`, rather than read whole and measured after. A
        cap enforced after the read is not a cap: the memory has already been
        spent by the time it fails.

        The staged filename keeps only the original *suffix*, because that is
        what selects the extractor; the display name is carried separately and
        is what the knowledge store de-duplicates on, so re-uploading a file
        updates the existing document instead of adding a twin.
        """
        with tempfile.TemporaryDirectory(prefix="cf-upload-") as tmp:
            staged: list[tuple[str, Path]] = []
            refused: list[dict[str, str]] = []
            for idx, upload in enumerate(files):
                # Take only the basename: a browser may legitimately send a
                # relative path (directory upload), and an attacker will send
                # '../'. Neither may escape the temp directory.
                name = Path(upload.filename or "").name or f"upload-{idx}"
                dest = Path(tmp) / f"{idx}{Path(name).suffix}"
                size = 0
                with dest.open("wb") as fh:
                    while chunk := await upload.read(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_UPLOAD_BYTES:
                            break
                        fh.write(chunk)
                if size > MAX_UPLOAD_BYTES:
                    dest.unlink(missing_ok=True)
                    refused.append({
                        "name": name,
                        "reason": f"exceeds the {MAX_UPLOAD_BYTES // 1048576} MB "
                                  "per-file limit"})
                    continue
                staged.append((name, dest))

            try:
                result = c.knowledge.ingest_files(scope, staged,
                                                  max_bytes=MAX_UPLOAD_BYTES)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

        # Refusals first: they happened before extraction and are the ones a
        # user is most likely to be able to act on.
        result["skipped"] = refused + result["skipped"]
        return result

    @app.post("/api/knowledge/sync/{connector_id}", dependencies=dep)
    def knowledge_sync(connector_id: str, body: DocSyncBody) -> dict:
        """Pull pages from a configured document connector (Confluence, Notion)
        and upsert them into a knowledge scope."""
        conn = next((d for d in c.doc_connectors if d.name == connector_id), None)
        if conn is None:
            raise HTTPException(404, f"document connector '{connector_id}' is not "
                                     "configured (set its credentials in Settings)")
        try:
            docs = conn.fetch(**body.options)
        except Exception as exc:  # noqa: BLE001 — remote API failures → 502
            raise HTTPException(502, f"{connector_id} fetch failed: {exc}") from exc
        try:
            return c.knowledge.sync_documents(body.scope, docs, connector=connector_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/knowledge", dependencies=dep, status_code=201)
    def knowledge_add(body: KnowledgeCreate) -> dict:
        try:
            return c.knowledge.add(body.scope, body.title, body.content,
                                   tags=body.tags or None)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/knowledge/{scope}", dependencies=dep)
    def knowledge_list(scope: str, limit: int = 200) -> list[dict]:
        from codeforge.knowledge import SCOPES
        if scope not in SCOPES:
            raise HTTPException(422, f"unknown scope '{scope}'; allowed: {list(SCOPES)}")
        return c.knowledge.list(scope, limit=limit)

    @app.get("/api/knowledge/{scope}/{entry_id}", dependencies=dep)
    def knowledge_get(scope: str, entry_id: str) -> dict:
        try:
            return c.knowledge.get(scope, entry_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.delete("/api/knowledge/{scope}/{entry_id}", dependencies=dep)
    def knowledge_delete(scope: str, entry_id: str) -> dict:
        if not c.knowledge.delete(scope, entry_id):
            raise HTTPException(404, f"knowledge entry {entry_id} not found in {scope}")
        return {"deleted": entry_id, "scope": scope}

    # ---------------- website crawling ----------------------------------------
    # Deliberately under /api/crawl rather than /api/knowledge: the latter ends
    # in the catch-all `/{scope}` and `/{scope}/{entry_id}` routes above, and a
    # literal segment registered after them would be shadowed. Its own prefix
    # costs nothing and removes a whole class of ordering bug.
    def _crawl_errors(fn):
        """Map the service's exception vocabulary onto status codes once.

        `BlockedURL` is a 422 and not a 502 on purpose — a URL pointing at link-
        local metadata is a bad *request*, and reporting it as an upstream
        failure would send the user looking at the wrong end of the problem.
        """
        from codeforge.crawl.fetcher import BlockedURL, ResolutionError
        try:
            return fn()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (ValueError, BlockedURL) as exc:
            raise HTTPException(422, str(exc)) from exc
        except ResolutionError as exc:
            raise HTTPException(502, f"could not resolve the host: {exc}") from exc

    @app.post("/api/crawl/sources", dependencies=dep, status_code=201)
    def crawl_source_create(body: CrawlSourceCreate) -> dict:
        """Register a site as a crawlable knowledge source (does not crawl it)."""
        return _crawl_errors(lambda: c.crawls.create_source(
            body.name, body.root_url, kind=body.kind, kb_scope=body.scope,
            config=body.config_dict()).to_dict())

    @app.get("/api/crawl/sources", dependencies=dep)
    def crawl_sources_list(scope: str | None = None) -> list[dict]:
        """Every registered source, each with its most relevant job attached —
        the running one if there is one, otherwise the last one — because a list
        of sources with no progress on it is a list the UI has to poll N times."""
        return c.crawls.list_sources(kb_scope=scope)

    @app.get("/api/crawl/sources/{source_id}", dependencies=dep)
    def crawl_source_get(source_id: str) -> dict:
        return _crawl_errors(lambda: c.crawls.get_source(source_id))

    @app.patch("/api/crawl/sources/{source_id}", dependencies=dep)
    def crawl_source_update(source_id: str, body: CrawlConfigPatch) -> dict:
        """Merge-patch the crawl knobs. Takes effect on the next crawl, not the
        running one — changing max_depth mid-crawl would mean a frontier built
        under two different policies."""
        return _crawl_errors(lambda: c.crawls.update_config(source_id, body.config_dict()))

    @app.delete("/api/crawl/sources/{source_id}", dependencies=dep)
    def crawl_source_delete(source_id: str) -> dict:
        """Forget a source: its pages, its frontier, its jobs and its vectors."""
        if not _crawl_errors(lambda: c.crawls.delete_source(source_id)):
            raise HTTPException(404, f"crawl source {source_id} not found")
        return {"deleted": source_id}

    @app.get("/api/crawl/sources/{source_id}/pages", dependencies=dep)
    def crawl_source_pages(source_id: str, limit: int = Query(100, ge=1, le=1000)) -> list[dict]:
        return c.crawls.pages(source_id, limit=limit)

    @app.post("/api/crawl/sources/{source_id}/start", dependencies=dep, status_code=202)
    def crawl_source_start(source_id: str, body: CrawlStartBody) -> dict:
        """Kick off a crawl or an incremental sync.

        202, not 201: the job is accepted and seeded synchronously (so an
        unreachable root URL fails *here*), but the crawl itself has only begun.
        """
        return _crawl_errors(lambda: c.crawls.start(
            source_id, kind=body.kind, max_pages=body.max_pages))

    @app.post("/api/crawl/site", dependencies=dep, status_code=202)
    def crawl_site(body: CrawlSiteBody) -> dict:
        """Paste a URL, crawl the site — the one call the Knowledge page makes.

        Re-crawls rather than duplicating when the same root URL comes back,
        because submitting a docs site twice means "refresh", not "index it
        again under a second id".
        """
        return _crawl_errors(lambda: c.crawls.crawl_url(
            body.url, kb_scope=body.scope, name=body.name,
            config=body.config_dict()))

    @app.get("/api/crawl/jobs", dependencies=dep)
    def crawl_jobs_list(source_id: str | None = None,
                        limit: int = Query(50, ge=1, le=500)) -> list[dict]:
        return c.crawls.list_jobs(source_id=source_id, limit=limit)

    @app.get("/api/crawl/jobs/{job_id}", dependencies=dep)
    def crawl_job_get(job_id: str) -> dict:
        return _crawl_errors(lambda: c.crawls.job(job_id))

    @app.get("/api/crawl/jobs/{job_id}/logs", dependencies=dep)
    def crawl_job_logs(job_id: str, level: str | None = None,
                       limit: int = Query(200, ge=1, le=2000)) -> list[dict]:
        """Per-job log tail. Bounded and sampled at write time by `JobService`,
        so a 100k-page crawl cannot fill the database with one line per URL."""
        return _crawl_errors(lambda: c.crawls.logs(job_id, level=level, limit=limit))

    @app.post("/api/crawl/jobs/{job_id}/pause", dependencies=dep)
    def crawl_job_pause(job_id: str) -> dict:
        """Request a pause. The job stays `running` until a worker acknowledges
        it at a page boundary — the UI should say "pausing…", not "paused"."""
        return _crawl_errors(lambda: c.crawls.pause(job_id))

    @app.post("/api/crawl/jobs/{job_id}/resume", dependencies=dep)
    def crawl_job_resume(job_id: str) -> dict:
        return _crawl_errors(lambda: c.crawls.resume(job_id))

    @app.post("/api/crawl/jobs/{job_id}/cancel", dependencies=dep)
    def crawl_job_cancel(job_id: str) -> dict:
        return _crawl_errors(lambda: c.crawls.cancel(job_id))

    @app.get("/api/crawl/jobs/{job_id}/events", dependencies=dep)
    def crawl_job_events(job_id: str) -> StreamingResponse:
        """NDJSON progress frames, matching the chat stream's framing.

        Frames carry absolute counters, so a dropped one loses nothing the next
        does not restate. The generator's `finally` unsubscribes — an abandoned
        subscription pins a bounded queue in the broker forever.
        """
        def gen():
            try:
                for event in c.crawls.stream(job_id):
                    yield json.dumps(event) + "\n"
            except Exception as exc:  # noqa: BLE001 — don't 500 mid-stream
                yield json.dumps({"type": "error", "error": str(exc)}) + "\n"
        return StreamingResponse(gen(), media_type="application/x-ndjson")

    # ---------------- knowledge sources ---------------------------------------
    # The knowledge-source platform: register a site, crawl it, watch the job,
    # search what it produced, and delete it *including its vectors*.
    #
    # Why these live at `/knowledge` and not `/api/knowledge/...`. Both segments
    # of that namespace are already taken by the knowledge-entry CRUD above:
    # `POST /api/knowledge` creates a note (registering a second handler on the
    # same method+path would shadow it outright), and `GET /api/knowledge/{scope}`
    # swallows every literal child segment — `/jobs`, `/status`, `/search` would
    # all arrive as `scope="jobs"`. That is the same collision the /api/crawl
    # block above sidesteps with its own prefix. This surface is the *source*
    # half of knowledge rather than a competing entry CRUD, so it gets its own
    # root instead of being wedged into one that cannot hold it.
    #
    # Two consequences of sitting outside `/api/` are handled explicitly rather
    # than inherited: the audit middleware only records mutations under `/api/`,
    # so every mutating handler here records its own entry (`models.py` promises
    # an audit trail for job creation and cancellation); and the SPA catch-all
    # `GET /{full_path:path}` is registered last, so these routes win.
    #
    # Everything delegates to `c.crawls` — the one `CrawlService` the container
    # builds — rather than composing a second crawl stack. A second stack would
    # mean a second `ProgressBroker`, and this section's stream endpoint would
    # then silently miss every event from a crawl started through /api/crawl.

    def _source_errors(fn):
        """Exception vocabulary → status codes for the knowledge-source routes.

        Two mappings here are load-bearing and are the reason this is not just
        `_crawl_errors` reused:

        * `IllegalTransition` **is a `ValueError`**, so it has to be caught
          first or a rejected pause/cancel would report 422 ("your request was
          malformed") for what is really 409 ("the job moved on without you").
        * `BlockedURL` stays a 422 for the reason `_crawl_errors` gives: a URL
          pointing at link-local metadata is a bad request, not an upstream
          failure.
        """
        from codeforge.crawl.fetcher import BlockedURL, ResolutionError
        from codeforge.crawl.jobs import IllegalTransition
        try:
            return fn()
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except IllegalTransition as exc:
            raise HTTPException(409, str(exc)) from exc
        except (ValueError, BlockedURL) as exc:
            raise HTTPException(422, str(exc)) from exc
        except ResolutionError as exc:
            raise HTTPException(502, f"could not resolve the host: {exc}") from exc

    def _kb_scope(scope: str | None) -> str | None:
        """Validate a knowledge scope against `knowledge.SCOPES` — the single
        vocabulary the document store, the vector partitions and this API all
        share. `models.KB_SCOPES` mirrors it for import-weight reasons; the
        canonical one is imported here so the two can never drift apart in a way
        the API would hide."""
        from codeforge.knowledge import SCOPES
        if scope in (None, ""):
            return None
        if scope not in SCOPES:
            raise HTTPException(422, f"unknown kb_scope '{scope}'; allowed: {list(SCOPES)}")
        return scope

    def _source_kind(kind: str | None) -> str | None:
        from codeforge.crawl.models import SOURCE_KINDS
        if kind in (None, ""):
            return None
        if kind not in SOURCE_KINDS:
            raise HTTPException(422, f"unknown kind '{kind}'; allowed: {list(SOURCE_KINDS)}")
        return kind

    def _audit(request: Request, action: str, **detail) -> None:
        """Record a mutation the `/api/`-scoped audit middleware cannot see."""
        c.audit.record(getattr(request.state, "actor", "unknown"), action,
                       detail=detail or None)

    def _active_job(source_id: str):
        """The in-flight job for a source, or None. One at a time is the rule
        `CrawlRunner` enforces (two pools draining one frontier double-lease and
        double-count); asking here first is what turns that into a 409 with a
        job id in it instead of a generic validation error."""
        jobs = c.crawls.jobs.list(source_id=source_id, active_only=True, limit=1)
        return jobs[0] if jobs else None

    def _engine(source: dict):
        """The service that can run this source kind, or a 422 naming why not.

        Dispatch lives here, in one function, rather than as a `kind ==
        "website"` test at each call site: `SyncService.handles` owns the list of
        kinds it drives, so adding a pull-based source is a change in
        `codeforge.sync`, not in this file. Checked *before* a job is created —
        letting a `pdf` source seed an empty frontier would leave a failed job
        and an `error` status behind for a request that was never going to work,
        which reads like a broken crawler rather than a missing feature.
        """
        kind = source["kind"]
        if kind == "website":
            return c.crawls
        if c.syncs.handles(kind):
            return c.syncs
        raise HTTPException(
            422, f"indexing a {kind!r} source is not supported yet; today that "
                 "works for 'website' (crawled), 'local_folder' and "
                 "'google_drive' (synced)")

    def _begin(source_id: str, kind: str, max_pages: int, request: Request) -> dict:
        """Shared body of /knowledge/crawl and /knowledge/sync.

        Returns `{job_id, seeded, job}` — the id and the seed count the contract
        promises, plus the job row itself so a UI can render the progress card
        from this response instead of immediately polling for it. `seeded` is 0
        for a synced source: its item count is not known until enumeration
        finishes on the worker thread, and a guess here would be contradicted by
        the first progress frame.
        """
        source = _source_errors(lambda: c.crawls.get_source(source_id))   # 404
        engine = _engine(source)
        active = _active_job(source_id)
        if active is not None:
            raise HTTPException(
                409, f"job {active.id} is already {active.state} for source "
                     f"{source_id}; pause or cancel it before starting another")
        start = (functools.partial(c.crawls.start, source_id, kind=kind,
                                   max_pages=max_pages)
                 if engine is c.crawls else
                 functools.partial(c.syncs.start, source_id, kind=kind))
        try:
            started = _source_errors(start)
        except HTTPException as exc:
            # The runner enforces one-in-flight-per-source too, and it raises
            # ValueError for it — which would otherwise surface as 422. A caller
            # that lost the race to another request deserves the same 409 as one
            # that arrived a moment later.
            if exc.status_code == 422 and _active_job(source_id) is not None:
                raise HTTPException(409, exc.detail) from exc
            raise
        job = started["job"]
        _audit(request, f"POST /knowledge/{kind}", source_id=source_id,
               job_id=job["id"], seeded=started["seeded"])
        return {"job_id": job["id"], "seeded": started["seeded"], "job": job}

    @app.post("/knowledge", dependencies=dep, status_code=201)
    def knowledge_source_create(body: KnowledgeSourceCreate, request: Request) -> dict:
        """Register a knowledge source. Does not crawl it — POST /knowledge/crawl does.

        Every kind that has an engine validates *at registration*, because the
        alternative is a source row that looks fine and fails in a background
        thread nobody is watching:

        * `website` goes through `CrawlService.create_source`, which normalises
          the URL and runs it past the SSRF policy (a source pointing at
          169.254.169.254 should fail the request that created it);
        * `local_folder` and `google_drive` go through `SyncService.create_source`,
          which builds the `ItemSource` and throws it away purely for its side
          effect of raising — a path outside `knowledge_local_roots` or a Drive
          with no credentials fails here, with a message naming the fix.

        The remaining kinds have no engine, so they are written straight through
        `SourceService`: they have nothing to validate, and requiring something
        would make an unimplemented kind impossible to even list.
        """
        kind = _source_kind(body.kind) or "website"
        scope = _kb_scope(body.kb_scope) or "team"
        config = body.config.config_dict()
        if kind == "website":
            source = _source_errors(lambda: c.crawls.create_source(
                body.name, body.root_url, kind=kind, kb_scope=scope, config=config))
        elif c.syncs.handles(kind):
            source = _source_errors(lambda: c.syncs.create_source(
                body.name, kind=kind, kb_scope=scope, location=body.root_url,
                config=config))
        else:
            source = _source_errors(lambda: c.crawls.sources.create(
                kind=kind, name=body.name or body.root_url or kind,
                root_url=body.root_url, kb_scope=scope, config=config))
        _audit(request, "POST /knowledge", source_id=source.id, kind=kind,
               kb_scope=scope)
        return source.to_dict()

    @app.get("/knowledge", dependencies=dep)
    def knowledge_sources_list(kb_scope: str | None = None, kind: str | None = None,
                               limit: int = Query(200, ge=1, le=500)) -> list[dict]:
        """Registered sources, newest first, each with its most relevant job
        attached — the running one if there is one, otherwise the last — so a
        list of source cards costs one request rather than N+1.

        `kind` is filtered here rather than pushed into the query because
        `CrawlService.list_sources` is the only entry point that attaches the
        job, and a source registry is a hundreds-of-rows table, not millions.
        """
        scope, kind = _kb_scope(kb_scope), _source_kind(kind)
        rows = c.crawls.list_sources(kb_scope=scope)
        if kind:
            rows = [r for r in rows if r["kind"] == kind]
        return rows[:limit]

    @app.post("/knowledge/crawl", dependencies=dep, status_code=202)
    def knowledge_crawl(body: KnowledgeCrawlBody, request: Request) -> dict:
        """Start a crawl. 202: the job is created and its frontier seeded
        synchronously (so an unreachable root URL fails *this* request), but the
        crawl itself runs on a background thread and has only begun.

        409, not 422, when a crawl is already in flight for the source — the
        request was well-formed, it just conflicts with the state of the world,
        and a UI can act on that ("a crawl is already running") without parsing
        an error string.
        """
        return _begin(body.source_id, "crawl", body.max_pages, request)

    @app.post("/knowledge/sync", dependencies=dep, status_code=202)
    def knowledge_sync_source(body: KnowledgeSyncBody, request: Request) -> dict:
        """Incremental re-crawl. Same response and error shape as /knowledge/crawl.

        "Incremental" is a property of `PageIngestor`, not a second code path:
        the frontier is rebuilt, but a page whose content hash has not moved
        skips the embedder entirely, so a weekly sync costs what actually
        changed.
        """
        return _begin(body.source_id, "sync", 0, request)

    @app.get("/knowledge/jobs", dependencies=dep)
    def knowledge_jobs_list(source_id: str | None = None,
                            limit: int = Query(50, ge=1, le=500)) -> list[dict]:
        """Jobs newest first, with progress, ETA, error and retry count.

        `percent` and `eta_seconds` are null rather than 0 when they are not
        knowable — a progress bar that invents a denominator is worse than one
        that admits it does not have one.
        """
        return c.crawls.list_jobs(source_id=source_id, limit=limit)

    @app.get("/knowledge/jobs/{job_id}", dependencies=dep)
    def knowledge_job_get(job_id: str,
                          logs: int = Query(50, ge=0, le=2000)) -> dict:
        """One job in full, with its recent log tail inline.

        The tail ships with the job because they are read together every single
        time — a job that failed is only useful next to the lines explaining
        why — and because `job_logs` is already bounded and sampled at write
        time, so "the last 50" cannot be an expensive answer.
        """
        detail = _source_errors(lambda: c.crawls.job(job_id))
        detail["logs"] = c.crawls.logs(job_id, limit=logs) if logs else []
        return detail

    def _control(job_id: str, action: str, request: Request) -> dict:
        """Pause / resume / cancel, with the one HTTP-level decision this layer
        owns: what a control click on a *finished* job means.

        `JobService` treats it as a no-op — deliberately, because a control call
        racing a worker's final write must never rewrite a terminal state. That
        is right for the service and wrong for the wire: answering 200 to
        "pause" a cancelled job tells a UI the pause worked, and it will render
        "pausing…" over a job that will never move again. So a terminal job is a
        409 here, with the actual state in the message.

        Cancel is the one exception. Re-cancelling an already-cancelled job is
        the same request arriving twice — the intent is satisfied — and a retry
        after a dropped response must not turn into an error. Cancelling a
        job that *completed* is still a 409: there was nothing to cancel.
        """
        from codeforge.crawl.models import CANCELLED
        job = _source_errors(lambda: c.crawls.jobs.get(job_id))
        if job.is_terminal and not (action == "cancel" and job.state == CANCELLED):
            raise HTTPException(
                409, f"job {job_id} is {job.state}; it cannot be {action}d")
        # Pause and cancel are pure `JobService` flag writes and identical for
        # both engines; resume is not — it has to put a worker back on the work,
        # and only the engine that owns the source knows what that means.
        source = _source_errors(lambda: c.crawls.get_source(job.source_id))
        engine = c.syncs if c.syncs.handles(source["kind"]) else c.crawls
        verb = {"pause": engine.pause, "resume": engine.resume,
                "cancel": engine.cancel}[action]
        _source_errors(lambda: verb(job_id))
        _audit(request, f"POST /knowledge/jobs/{action}", job_id=job_id,
               source_id=job.source_id)
        # Re-read through `job()` rather than returning the service's bare job
        # dict: the caller is refreshing a progress card, and this is the same
        # payload GET /knowledge/jobs/{id} gives it.
        return c.crawls.job(job_id)

    @app.post("/knowledge/jobs/{job_id}/pause", dependencies=dep)
    def knowledge_job_pause(job_id: str, request: Request) -> dict:
        """Request a pause. The job stays `running` until a worker acknowledges
        it at a page boundary, so a UI should render "pausing…" rather than
        claiming a pause that has not happened yet."""
        return _control(job_id, "pause", request)

    @app.post("/knowledge/jobs/{job_id}/resume", dependencies=dep)
    def knowledge_job_resume(job_id: str, request: Request) -> dict:
        """Clear the pause and put a worker back on the frontier. A resume, never
        a restart: `crawl_queue` still holds every URL that was not finished."""
        return _control(job_id, "resume", request)

    @app.post("/knowledge/jobs/{job_id}/cancel", dependencies=dep)
    def knowledge_job_cancel(job_id: str, request: Request) -> dict:
        """Ask the worker to abandon the job at its next safe point. A job with
        no live worker is cancelled immediately, since nothing would ever
        observe the flag."""
        return _control(job_id, "cancel", request)

    @app.get("/knowledge/jobs/{job_id}/stream", dependencies=dep)
    def knowledge_job_stream(job_id: str) -> StreamingResponse:
        """NDJSON progress frames for one job: `{"type":"progress", …}` lines
        terminated by exactly one `{"type":"done"}` or `{"type":"error", …}`,
        matching the chat stream's framing.

        Three deliberate properties:

        * **The first frame is a snapshot, sent immediately.** A subscription
          only carries events published *after* it exists, so a client attaching
          to a quiet job would otherwise stare at an empty socket while a
          perfectly good progress figure sat in the database.
        * **A job that is already finished terminates at once.** Waiting for a
          `finished` event that was published before the client connected is how
          a stream hangs for its full idle timeout on the most common case of
          all — reopening a page after a crawl ended.
        * **The subscription is always closed.** `CrawlService.stream` unsubscribes
          in a `finally`; an abandoned subscriber pins a bounded queue in the
          broker for the life of the process.

        An unknown job is a 404 before the response starts, not an error frame
        inside a 200 — a client should not have to parse a stream to find out it
        asked for something that does not exist.
        """
        _source_errors(lambda: c.crawls.job(job_id))          # 404 before streaming

        def frame(payload: dict) -> str:
            return json.dumps(payload) + "\n"

        def finished(state: str) -> bool:
            from codeforge.crawl.models import TERMINAL_JOB_STATES
            return state in TERMINAL_JOB_STATES

        def gen():
            try:
                snapshot = c.crawls.job(job_id)
                yield frame({"type": "progress", **snapshot})
                if finished(snapshot["state"]):
                    yield frame({"type": "done", "job_id": job_id,
                                 "state": snapshot["state"]})
                    return
                for event in c.crawls.stream(job_id):
                    yield frame({"type": "progress", **event})
                    # Belt and braces: the runner's `finished` event and the
                    # job's own terminal state are written by different steps,
                    # and a stream that keeps waiting after either one has
                    # landed is a socket held open for nothing.
                    if event.get("event") == "finished" or finished(
                            str(event.get("state", ""))):
                        break
                state = c.crawls.job(job_id)["state"]
                yield frame({"type": "done", "job_id": job_id, "state": state})
            except Exception as exc:                # noqa: BLE001 — never 500 mid-stream
                log.exception("crawl progress stream failed for job %s", job_id)
                yield frame({"type": "error", "job_id": job_id, "error": str(exc)})

        return StreamingResponse(gen(), media_type="application/x-ndjson")

    @app.get("/knowledge/status", dependencies=dep)
    def knowledge_status(source_id: str) -> dict:
        """Everything a source card renders, in one round trip: the source row,
        its most relevant job, and live counts.

        The counts are read from `crawl_pages` / `crawl_page_chunks` rather than
        from `knowledge_sources.page_count`, which is only stamped when a sync
        *completes*: mid-first-crawl the stamped value is 0, and a card that
        says "0 pages" while the frontier is draining is the one moment a user
        most wants a number.
        """
        snapshot = _source_errors(lambda: c.crawls.get_source(source_id))
        job = snapshot.pop("job", None)
        if c.syncs.handles(snapshot["kind"]):
            counts = c.syncs.counts(source_id)
            # `pages` rather than `items` so one card renders both engines: the
            # number means "things indexed" either way, and a second key the
            # frontend had to switch on would be a worse trade than a name that
            # is slightly wrong for one of the two.
            return {"source": snapshot, "job": job,
                    "counts": {"pages": counts["items"], "chunks": counts["chunks"],
                               "queue": {}}}
        return {"source": snapshot, "job": job,
                "counts": {"pages": c.crawl_counts.page_count(source_id),
                           "chunks": c.crawl_counts.chunk_count(source_id),
                           "queue": c.crawls.queue_counters(job["id"]) if job else {}}}

    @app.get("/knowledge/search", dependencies=dep)
    def knowledge_source_search(q: str, kb_scope: str | None = None,
                                source_id: str = "",
                                k: int = Query(8, ge=1, le=50)) -> list[dict]:
        """Search *crawled* material.

        This delegates to `KnowledgeService.search_chunks` — the same retrieval
        stack, the same vector partitions, no second implementation — and then
        keeps only crawl-origin hits (`source.type == "crawl"`, optionally one
        `source_id`). That filter is the entire value-add, and it is why this
        endpoint is not a competitor to `POST /api/knowledge/search-chunks`:
        that one answers "what does the knowledge base know", this one answers
        "what did *this site* say", which is what a source-browsing UI needs and
        what a citation back to a page has to be built from.

        It over-fetches and then trims, the way `KnowledgeService.search`
        already does, so filtering shrinks the candidate pool rather than the
        answer.
        """
        scope = _kb_scope(kb_scope)
        hits = _source_errors(lambda: c.knowledge.search_chunks(
            q, scopes=[scope] if scope else None, k=min(k * 3, 150)))
        crawled = [h for h in hits
                   if (h.get("source") or {}).get("type") == "crawl"
                   and (not source_id
                        or (h.get("source") or {}).get("source_id") == source_id)]
        return crawled[:k]

    @app.get("/knowledge/{source_id}/items", dependencies=dep)
    def knowledge_source_items(source_id: str,
                               limit: int = Query(100, ge=1, le=500)) -> list[dict]:
        """The manifest of a synced source: what was indexed, skipped or failed.

        `GET /api/crawl/sources/{id}/pages` for pull-based sources, and the
        answer to the question a summary count cannot address — a source that
        indexed 90 of 100 files should be able to name the ten and why, rather
        than reporting a shortfall the operator has to guess at. Crawled sources
        get an empty list rather than a 422: a UI that renders both card types
        should not need to know which engine backs the one it is showing.
        """
        source = _source_errors(lambda: c.crawls.get_source(source_id))     # 404
        if not c.syncs.handles(source["kind"]):
            return []
        return c.syncs.items(source_id, limit=limit)

    @app.delete("/knowledge/{source_id}", dependencies=dep)
    def knowledge_source_delete(source_id: str, request: Request) -> dict:
        """Forget a source completely: its pages, its frontier, its jobs — and
        its vectors and documents.

        That last clause is the whole reason this endpoint does not just delete
        a row. `ON DELETE CASCADE` reaches `crawl_pages`, `crawl_queue`,
        `job_logs` and `crawl_page_chunks`, and it reaches *nothing else*: the
        vector store and the document store are separately pluggable backends
        that may not even live in this database, so a cascade cannot touch them.
        Deleting only the relational rows leaves every embedded chunk of the
        site still retrievable, still cited by the assistant, and now with no
        provenance rows to find it by — which is exactly the mess that had to be
        cleaned out of production by hand.

        `CrawlService.delete_source` is the one implementation of that cleanup:
        it cancels any in-flight job first (deleting rows out from under a live
        worker pool is how you get a thread writing to a source that no longer
        exists), then walks every page through `PageIngestor.forget_page`, which
        drops the chunks from the vector store and the document from the
        document store before the row goes.

        `SyncService.delete_source` is the same contract for a Drive or folder
        source, over `sync_items` instead of `crawl_pages` — routed by kind,
        because each engine knows which provenance table holds the document ids
        whose vectors have to go.

        The counts are read before the delete so the response can say what was
        removed; afterwards there is nothing left to count.
        """
        source = _source_errors(lambda: c.crawls.get_source(source_id))    # 404
        synced = c.syncs.handles(source["kind"])
        if synced:
            counts = c.syncs.counts(source_id)
            pages, chunks = counts["items"], counts["chunks"]
        else:
            pages = c.crawl_counts.page_count(source_id)
            chunks = c.crawl_counts.chunk_count(source_id)
        delete = c.syncs.delete_source if synced else c.crawls.delete_source
        if not _source_errors(lambda: delete(source_id)):
            raise HTTPException(404, f"knowledge source {source_id} not found")
        _audit(request, "DELETE /knowledge", source_id=source_id, pages=pages,
               chunks=chunks)
        return {"deleted": source_id, "pages": pages, "chunks": chunks}

    # ---------------- prompt library ------------------------------------------
    @app.get("/api/prompts", dependencies=dep)
    def prompts_list(category: str | None = None) -> list[dict]:
        return c.prompts.list(category=category)

    @app.post("/api/prompts", dependencies=dep, status_code=201)
    def prompts_create(body: PromptCreate) -> dict:
        try:
            return c.prompts.create(body.name, body.template, category=body.category,
                                    description=body.description, tags=body.tags)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/prompts/export", dependencies=dep)
    def prompts_export() -> list[dict]:
        return c.prompts.export_bundle()

    @app.post("/api/prompts/import", dependencies=dep)
    def prompts_import(bundle: list[dict]) -> dict:
        return c.prompts.import_bundle(bundle)

    @app.get("/api/prompts/{prompt_id}", dependencies=dep)
    def prompts_get(prompt_id: str) -> dict:
        try:
            return c.prompts.get(prompt_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.put("/api/prompts/{prompt_id}", dependencies=dep)
    def prompts_update(prompt_id: str, body: PromptUpdate) -> dict:
        try:
            return c.prompts.update(prompt_id, template=body.template, name=body.name,
                                    category=body.category, description=body.description,
                                    tags=body.tags, change_note=body.change_note)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/api/prompts/{prompt_id}", dependencies=dep)
    def prompts_delete(prompt_id: str) -> dict:
        try:
            c.prompts.delete(prompt_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"deleted": prompt_id}

    @app.get("/api/prompts/{prompt_id}/versions", dependencies=dep)
    def prompts_versions(prompt_id: str) -> list[dict]:
        try:
            return c.prompts.versions(prompt_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/prompts/{prompt_id}/rollback", dependencies=dep)
    def prompts_rollback(prompt_id: str, body: RollbackBody) -> dict:
        try:
            return c.prompts.rollback(prompt_id, body.version)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/prompts/{prompt_id}/render", dependencies=dep)
    def prompts_render(prompt_id: str, body: PromptRunBody) -> dict:
        try:
            return {"rendered": c.prompts.render(prompt_id, body.variables)}
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/prompts/{prompt_id}/test", dependencies=dep)
    def prompts_test(prompt_id: str, body: PromptRunBody) -> dict:
        """Render with the given variables and run against the live LLM."""
        try:
            return c.prompts.test(prompt_id, body.variables, max_tokens=body.max_tokens)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    # ---------------- flows (workflow designer) --------------------------------
    @app.get("/api/flows/node-types", dependencies=dep)
    def flow_node_types() -> list[dict]:
        """Palette metadata for the visual designer."""
        from codeforge.flows.nodes import describe_node_types
        return describe_node_types()

    @app.get("/api/flows/library", dependencies=dep)
    def flow_library() -> list[dict]:
        from codeforge.flows.library import list_templates
        return list_templates()

    @app.post("/api/flows/library/{template_id}/install", dependencies=dep,
              status_code=201)
    def flow_install_template(template_id: str) -> dict:
        from codeforge.flows.library import install_template
        try:
            return install_template(c.flows, template_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/flows", dependencies=dep)
    def flows_list() -> list[dict]:
        return c.flows.list()

    @app.post("/api/flows", dependencies=dep, status_code=201)
    def flows_create(body: FlowCreate) -> dict:
        try:
            return c.flows.create(body.name, body.nodes, body.edges,
                                  description=body.description, tags=body.tags,
                                  context=body.context)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/flows/{flow_id}", dependencies=dep)
    def flows_get(flow_id: str) -> dict:
        try:
            return c.flows.get(flow_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.put("/api/flows/{flow_id}", dependencies=dep)
    def flows_update(flow_id: str, body: FlowUpdate) -> dict:
        try:
            return c.flows.update(flow_id, name=body.name, nodes=body.nodes,
                                  edges=body.edges, description=body.description,
                                  tags=body.tags, context=body.context,
                                  change_note=body.change_note)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/api/flows/{flow_id}", dependencies=dep)
    def flows_delete(flow_id: str) -> dict:
        try:
            c.flows.delete(flow_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"deleted": flow_id}

    @app.get("/api/flows/{flow_id}/versions", dependencies=dep)
    def flows_versions(flow_id: str) -> list[dict]:
        try:
            return c.flows.versions(flow_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/flows/{flow_id}/rollback", dependencies=dep)
    def flows_rollback(flow_id: str, body: RollbackBody) -> dict:
        try:
            return c.flows.rollback(flow_id, body.version)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/schedules", dependencies=dep)
    def schedules_list(flow_id: str | None = None) -> list[dict]:
        return c.flow_schedules.list(flow_id=flow_id)

    @app.post("/api/schedules", dependencies=dep, status_code=201)
    def schedules_create(body: ScheduleCreate) -> dict:
        try:
            return c.flow_schedules.create(body.flow_id, body.spec,
                                           inputs=body.inputs,
                                           enabled=body.enabled,
                                           deliver=body.deliver)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.put("/api/schedules/{schedule_id}", dependencies=dep)
    def schedules_update(schedule_id: str, body: ScheduleUpdate) -> dict:
        try:
            return c.flow_schedules.update(schedule_id, spec=body.spec,
                                           inputs=body.inputs,
                                           enabled=body.enabled,
                                           deliver=body.deliver)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/api/schedules/{schedule_id}", dependencies=dep)
    def schedules_delete(schedule_id: str) -> dict:
        c.flow_schedules.delete(schedule_id)
        return {"deleted": schedule_id}

    @app.post("/api/flows/{flow_id}/run", dependencies=dep, status_code=201)
    def flows_run(flow_id: str, body: FlowRunCreate) -> dict:
        try:
            return c.flow_runs.start(flow_id, dict(body.inputs))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/flow-runs", dependencies=dep)
    def flow_runs_list(flow_id: str | None = None, limit: int = 50) -> list[dict]:
        return c.flow_runs.list(flow_id=flow_id, limit=limit)

    @app.get("/api/flow-runs/{run_id}", dependencies=dep)
    def flow_runs_get(run_id: str) -> dict:
        try:
            return c.flow_runs.get(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/flow-runs/{run_id}/approve", dependencies=dep)
    def flow_runs_approve(run_id: str, body: FlowGateBody | None = None) -> dict:
        try:
            return c.flow_runs.approve(run_id, note=(body.note if body else ""))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/flow-runs/{run_id}/reject", dependencies=dep)
    def flow_runs_reject(run_id: str, body: FlowGateBody | None = None) -> dict:
        try:
            return c.flow_runs.reject(run_id, reason=(body.reason if body else ""))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/flow-runs/{run_id}/cancel", dependencies=dep)
    def flow_runs_cancel(run_id: str) -> dict:
        try:
            return c.flow_runs.cancel(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/flow-runs/{run_id}/pause", dependencies=dep)
    def flow_runs_pause(run_id: str) -> dict:
        """Pause a running run at the next node boundary; a node already in
        flight finishes and checkpoints first. Resume continues after it."""
        try:
            return c.flow_runs.pause(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/flow-runs/{run_id}/resume", dependencies=dep)
    def flow_runs_resume(run_id: str) -> dict:
        """Resume a paused run from where it stopped, or a failed run from the
        node it failed on — completed nodes keep their outputs; a
        coding_workflow node re-attaches to its child workflow when that
        child is still alive."""
        try:
            return c.flow_runs.resume(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/flow-runs/{run_id}/trace", dependencies=dep)
    def flow_run_trace(run_id: str) -> dict:
        """Execution trace: every node in run order with status, duration,
        and the LLM usage it incurred (calls/tokens/cost)."""
        try:
            run = c.flow_runs.get(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return build_trace(run, c.usage)

    def _report_html(run_id: str) -> str:
        run = c.flow_runs.get(run_id)               # KeyError -> caller's 404
        return render_report(run, build_trace(run, c.usage),
                             brand=c.settings.brand_name or "CodeForge",
                             accent=c.settings.brand_accent or "#4F46E5")

    @app.get("/api/flow-runs/{run_id}/report", dependencies=dep)
    def flow_run_report(run_id: str) -> Response:
        """Client-facing run report: one self-contained branded HTML page
        (print-to-PDF friendly, safe to forward)."""
        try:
            return Response(_report_html(run_id), media_type="text/html")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/flow-runs/{run_id}/report/link", dependencies=dep)
    def flow_run_report_link(run_id: str) -> dict:
        """Signed shareable URL for the report (30 days) — same
        token-is-the-credential model as approval links, so the recipient
        needs no account."""
        try:
            c.flow_runs.get(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        token = c.approval_tokens.sign(run_id, REPORT_CLAIM,
                                       ttl_s=30 * 24 * 3600)
        return {"url": c.public_url(f"/api/reports/{token}")}

    @app.get("/api/reports/{token}")
    def shared_report(token: str) -> Response:
        # NO auth — the signed token IS the credential (like /api/approvals).
        try:
            claim = c.approval_tokens.verify(token)
        except ValueError as exc:
            raise HTTPException(403, str(exc)) from exc
        if claim.get("node_id") != REPORT_CLAIM:
            raise HTTPException(403, "not a report token")
        try:
            return Response(_report_html(claim["run_id"]),
                            media_type="text/html")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/org/overview", dependencies=dep)
    def org_overview() -> dict:
        """Portfolio rollup across every registered repo: latest review
        verdict, open findings by severity, active schedules, and last run.
        One deployment, N client repos — the retainer control panel."""
        latest_run_by_repo: dict[str, dict] = {}
        for r in c.flow_runs.list(limit=300):
            repo_id = (r.get("inputs") or {}).get("repo_id", "")
            if repo_id and repo_id not in latest_run_by_repo:
                latest_run_by_repo[repo_id] = r    # list() is newest-first

        sched_by_repo: dict[str, list[dict]] = {}
        for s in c.flow_schedules.list():
            repo_id = (s.get("inputs") or {}).get("repo_id", "")
            if repo_id:
                sched_by_repo.setdefault(repo_id, []).append(s)

        repos = []
        totals = {"high": 0, "medium": 0, "low": 0}
        for repo in c.pipeline.list_repos():
            slim = latest_run_by_repo.get(repo["id"])
            # list() returns slim docs (no context); fetch the full run to read
            # the agents' verdicts and findings out of the node outputs.
            run = c.flow_runs.get(slim["id"]) if slim else None
            sev = {"high": 0, "medium": 0, "low": 0}
            verdict = ""
            if run:
                for node_out in (run.get("context") or {}).values():
                    if not isinstance(node_out, dict):
                        continue
                    if node_out.get("verdict") and not verdict:
                        verdict = node_out["verdict"]
                    for f in node_out.get("findings") or []:
                        s = str(f.get("severity", "")).lower()
                        if s in sev:
                            sev[s] += 1
            for k in totals:
                totals[k] += sev[k]
            scheds = sched_by_repo.get(repo["id"], [])
            repos.append({
                "repo_id": repo["id"], "name": repo["name"],
                "verdict": verdict,
                "findings": sev,
                "schedules": len(scheds),
                "next_run_at": min((s["next_run_at"] for s in scheds
                                    if s.get("enabled") and s.get("next_run_at")),
                                   default=None),
                "delivers": any(s.get("deliver") for s in scheds),
                "last_run_id": run["id"] if run else "",
                "last_run_status": run["status"] if run else "",
                "last_run_at": run.get("started_at") if run else None,
            })
        return {"repos": repos,
                "totals": {"repos": len(repos),
                           "with_schedules": sum(1 for r in repos if r["schedules"]),
                           "findings": totals}}

    @app.get("/api/attention", dependencies=dep)
    def attention() -> dict:
        """Everything competing for the operator's attention, in one call:
        open approval gates (flow runs + coding workflows), recent failures,
        and what is running right now. Powers the Inbox and its sidebar badge."""
        from codeforge.orchestrator.workflow import WF
        gates: list[dict] = []
        failures: list[dict] = []
        running: list[dict] = []
        for r in c.flow_runs.list(limit=100):
            if r["status"] == "waiting_approval" and r.get("waiting"):
                gates.append({"kind": "flow_gate", "id": r["id"],
                              "title": r["flow_name"],
                              "gate": r["waiting"].get("label") or r["waiting"]["node_id"],
                              "detail": r["waiting"].get("message", ""),
                              "since": r["started_at"]})
            elif r["status"] == "failed":
                failures.append({"kind": "flow_failed", "id": r["id"],
                                 "title": r["flow_name"], "detail": r.get("error", ""),
                                 "since": r.get("finished_at") or r["started_at"]})
            elif r["status"] in ("running", "paused"):
                running.append({"kind": "flow_run", "id": r["id"],
                                "title": r["flow_name"], "status": r["status"],
                                "since": r["started_at"]})
        gate_names = {WF.AWAITING_PLAN_APPROVAL: "plan",
                      WF.AWAITING_DIFF_APPROVAL: "diff",
                      WF.AWAITING_PR_APPROVAL: "PR"}
        # Summaries, not full workflows: this route backs the sidebar badge and
        # is polled from every open tab, and it only reads id/goal/state/error.
        for w in c.workflows.list_summaries(limit=100):
            base = {"id": w["id"], "title": w["goal"], "repo_id": w["repo_id"],
                    "since": w["updated_at"]}
            if w["state"] in WF.AWAITING:
                gates.append({"kind": "workflow_gate", "state": w["state"],
                              "gate": gate_names[w["state"]], "detail": "", **base})
            elif w["state"] == WF.FAILED:
                failures.append({"kind": "workflow_failed",
                                 "detail": w.get("error", ""), **base})
            elif w["state"] not in WF.TERMINAL:
                running.append({"kind": "workflow", "status": w["state"], **base})
        gates.sort(key=lambda i: i["since"], reverse=True)
        failures.sort(key=lambda i: i["since"], reverse=True)
        running.sort(key=lambda i: i["since"], reverse=True)
        return {"gates": gates, "failures": failures[:15], "running": running,
                "counts": {"needs_review": len(gates), "failed": len(failures),
                           "running": len(running)}}

    # ---------------- security & governance (Phase 5) --------------------------
    @app.post("/api/keys", dependencies=dep, status_code=201)
    def create_api_key(body: ApiKeyCreate) -> dict:
        """The plaintext token appears ONLY in this response."""
        try:
            return c.api_keys.create(body.name, body.role)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/keys", dependencies=dep)
    def list_api_keys() -> list[dict]:
        return [{k: v for k, v in rec.items() if k != "id"}   # id = token hash
                for rec in c.api_keys.list()]

    @app.delete("/api/keys/{key_id}", dependencies=dep)
    def revoke_api_key(key_id: str) -> dict:
        if not c.api_keys.revoke(key_id):
            raise HTTPException(404, f"api key {key_id} not found")
        return {"revoked": key_id}

    # ---------------- shared read-only chat links -----------------------------
    # Admin-gated minting (ADMIN_PATHS above); the links themselves are served
    # unauthenticated further down, gated only by the token.
    @app.post("/api/shares", dependencies=dep, status_code=201)
    def create_share(body: ShareCreate, request: Request) -> dict:
        """The share URL, its token and its embed snippet appear ONLY in this
        response — the token is stored as a hash, so this is the one chance to
        copy either form of the link."""
        if body.repo_id:
            try:
                c.pipeline.get_repo(body.repo_id)
            except KeyError as exc:
                raise HTTPException(404, f"repo {body.repo_id} not found") from exc
        try:
            share = c.shares.create(body.label, repo_id=body.repo_id,
                                    kb_scope=body.kb_scope,
                                    ttl_days=body.lifetime_days,
                                    capture_leads=body.capture_leads)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        # `url` stays relative (it is pasted into a browser that is already
        # here); the snippet cannot, because it is pasted into someone else's
        # site. The origin comes from the request rather than a setting, so a
        # deployment behind a proxy or a custom domain hands out its own name.
        return {**{k: v for k, v in share.items() if k != "id"},
                "url": f"/s/{share['token']}",
                "embed_snippet": share_page.embed_snippet(
                    str(request.base_url), share["token"])}

    @app.get("/api/shares", dependencies=dep)
    def list_shares() -> list[dict]:
        """Shares with their activity. `uses` counts visits; `conversations`
        and `leads` count what came out of them — the two numbers that say
        whether a link is worth keeping."""
        return [{**{k: v for k, v in rec.items() if k != "id"},  # id = token hash
                 "conversations": c.shares.conversation_count(rec["share_id"]),
                 "leads": c.shares.lead_count(rec["share_id"])}
                for rec in c.shares.list()]

    @app.delete("/api/shares/{share_id}", dependencies=dep)
    def revoke_share(share_id: str) -> dict:
        if not c.shares.revoke(share_id):
            raise HTTPException(404, f"share {share_id} not found")
        return {"revoked": share_id}

    # Transcripts. A share is handed to a client and then goes quiet: without
    # these, `record_use` says a link was used and nothing says what anyone
    # asked — which is the only signal that tells the operator whether the
    # indexed material is answering real questions.
    @app.get("/api/shares/{share_id}/conversations", dependencies=dep)
    def share_conversations(share_id: str) -> list[dict]:
        out = []
        for binding in c.shares.conversations(share_id):
            messages = c.chat.history(binding["conversation_id"], limit=500)
            questions = [m for m in messages if m["role"] == "user"]
            out.append({
                "conversation_id": binding["conversation_id"],
                # Falls back to the binding for a conversation that was opened
                # and abandoned before the first message was saved.
                "started_at": messages[0]["created_at"] if messages
                              else binding["created_at"],
                "last_at": messages[-1]["created_at"] if messages
                           else binding["created_at"],
                # Turns = questions asked, not rows stored: an operator scanning
                # this list is counting how much a visitor wanted to know.
                "turns": len(questions),
                # Truncated because this is a list preview; the full text is one
                # request away below.
                "first_question": questions[0]["content"][:240] if questions else "",
            })
        return out

    @app.get("/api/shares/{share_id}/conversations/{conversation_id}",
             dependencies=dep)
    def share_conversation(share_id: str, conversation_id: str) -> dict:
        # The same ownership gate the public endpoint uses, for the opposite
        # reason: there it stops a visitor reading another client's history,
        # here it stops a conversation id being a way to read chat that has
        # nothing to do with this share.
        if not c.shares.owns_conversation(share_id, conversation_id):
            raise HTTPException(404, "conversation not found for this share")
        return {"conversation_id": conversation_id,
                "messages": [{"role": m["role"], "content": m["content"],
                              "ts": m["created_at"]}
                             for m in c.chat.history(conversation_id, limit=500)]}

    @app.get("/api/shares/{share_id}/leads", dependencies=dep)
    def share_leads(share_id: str) -> list[dict]:
        """Contact requests captured on this link, newest first. `question` is
        what the assistant could not answer — the gap in the material that made
        the visitor ask for a human."""
        return [{"id": lead["id"], "conversation_id": lead["conversation_id"],
                 "email": lead["email"], "note": lead.get("note", ""),
                 "question": lead.get("question", ""),
                 "created_at": lead["created_at"]}
                for lead in c.shares.leads(share_id)]

    @app.get("/api/policies", dependencies=dep)
    def get_policies() -> dict:
        return c.policies.get()

    @app.put("/api/policies", dependencies=dep)
    def update_policies(body: PolicyUpdate) -> dict:
        try:
            return c.policies.set(**body.model_dump())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/audit", dependencies=dep)
    def audit_trail(limit: int = 200, actor: str | None = None,
                    action: str | None = None) -> list[dict]:
        return c.audit.list(limit=min(limit, 1000), actor=actor, action=action)

    # ---------------- agents (specialist + test agent profiles) ----------------
    @app.get("/api/agents", dependencies=dep)
    def agents_list() -> list[dict]:
        from codeforge.agents.specialists import ROLE_TOOLS, ROLES
        entries = [{"role": role, "title": title, "focus": focus,
                    "node_type": f"agent.{role}",
                    "tools": list(ROLE_TOOLS.get(role, ())),
                    "profile": c.agent_profiles.get(role)}
                   for role, (title, focus) in ROLES.items()]
        entries.append({"role": "test", "title": "Test Engineer",
                        "focus": "detects, writes, and runs test suites",
                        "node_type": "agent.test",
                        "tools": ["detect_test_suite", "run_tests",
                                  "generate_tests"],
                        "profile": c.agent_profiles.get("test")})
        return entries

    @app.put("/api/agents/{role}", dependencies=dep)
    def agents_update(role: str, body: AgentProfileUpdate) -> dict:
        from codeforge.agents.specialists import ROLES
        if role not in ROLES and role != "test":
            raise HTTPException(404, f"unknown agent role {role!r}")
        try:
            return c.agent_profiles.set(
                role, **body.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/agents/{role}/test", dependencies=dep)
    def agents_probe(role: str) -> dict:
        """Connectivity check against the provider THIS agent resolves to
        (profile override or platform default)."""
        from codeforge.agents.specialists import ROLES
        if role not in ROLES and role != "test":
            raise HTTPException(404, f"unknown agent role {role!r}")
        provider = c.specialists.provider_for(role)
        started = time.time()
        try:
            sample = provider.probe()
        except Exception as exc:  # noqa: BLE001 — surface any failure to the UI
            return {"ok": False, "role": role, "provider": provider.name,
                    "error": str(exc)}
        return {"ok": True, "role": role, "provider": provider.name,
                "model": getattr(provider, "model", ""),
                "latency_ms": round((time.time() - started) * 1000),
                "sample": (sample or "").strip()[:200]}

    # ---------------- one-click approvals (signed links) -----------------------
    def _approval_page(heading: str, detail: str, tone: str = "ok") -> Response:
        color = {"ok": "#16a34a", "err": "#dc2626", "info": "#4f46e5"}[tone]
        return Response(
            f"<!doctype html><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>CodeForge approval</title>"
            f"<body style='font-family:system-ui;display:grid;place-items:center;"
            f"min-height:90vh;margin:0;background:#f8fafc'>"
            f"<div style='max-width:420px;padding:32px;border-radius:12px;"
            f"background:#fff;box-shadow:0 4px 24px rgba(0,0,0,.08);text-align:center'>"
            f"<h2 style='color:{color};margin-top:0'>{heading}</h2>"
            f"<p style='color:#475569'>{detail}</p></div>",
            media_type="text/html")

    @app.get("/api/approvals/{token}")
    def approval_link(token: str, action: str = "") -> Response:
        """No auth dependency: the signed token IS the credential. It binds to
        one gate of one run; once that gate resolves the link is inert."""
        try:
            claim = c.approval_tokens.verify(token)
        except ValueError as exc:
            return _approval_page("Invalid link", str(exc), tone="err")
        try:
            run = c.flow_runs.get(claim["run_id"])
        except KeyError:
            return _approval_page("Run not found",
                                  f"Flow run {claim['run_id']} no longer exists.",
                                  tone="err")
        waiting = (run.get("waiting") or {}).get("node_id")
        if run["status"] != "waiting_approval" or waiting != claim["node_id"]:
            return _approval_page(
                "Already resolved",
                f"This gate has been handled — the run is now “{run['status']}”.",
                tone="info")
        if action not in ("approve", "reject"):
            message = (run["waiting"].get("message") or "").strip()
            detail = (f"<b>{run['flow_name']}</b> is paused at "
                      f"“{run['waiting'].get('label', waiting)}”."
                      + (f"<br><i>{message}</i>" if message else ""))
            button = ("display:inline-block;padding:10px 22px;border-radius:6px;"
                      "color:#fff;text-decoration:none;font-weight:600;margin:4px")
            return _approval_page(
                "Approval requested",
                f"{detail}<br><br>"
                f"<a href='?action=approve' style='{button};background:#16a34a'>"
                f"Approve</a>"
                f"<a href='?action=reject' style='{button};background:#dc2626'>"
                f"Reject</a>", tone="info")
        c.audit.record("approval-link", f"{action} flow-run {claim['run_id']}",
                       detail={"node_id": claim["node_id"]})
        if action == "approve":
            c.flow_runs.approve(claim["run_id"], note="approved via link")
            return _approval_page("Approved ✓",
                                  f"Flow “{run['flow_name']}” is resuming.")
        c.flow_runs.reject(claim["run_id"], reason="rejected via link")
        return _approval_page("Rejected", f"Flow “{run['flow_name']}” was stopped.",
                              tone="err")

    # ---------------- context configs (shared workflow context presets) -------
    @app.get("/api/context-configs", dependencies=dep)
    def context_configs_list() -> list[dict]:
        return c.context_configs.list()

    @app.post("/api/context-configs", dependencies=dep, status_code=201)
    def context_configs_create(body: ContextConfigCreate) -> dict:
        try:
            return c.context_configs.create(
                body.name, [s.model_dump() for s in body.sources])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/context-configs/{config_id}", dependencies=dep)
    def context_configs_get(config_id: str) -> dict:
        try:
            return c.context_configs.get(config_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.put("/api/context-configs/{config_id}", dependencies=dep)
    def context_configs_update(config_id: str, body: ContextConfigUpdate) -> dict:
        try:
            return c.context_configs.update(
                config_id, name=body.name,
                sources=None if body.sources is None
                else [s.model_dump() for s in body.sources])
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.delete("/api/context-configs/{config_id}", dependencies=dep)
    def context_configs_delete(config_id: str) -> dict:
        if not c.context_configs.delete(config_id):
            raise HTTPException(404, f"context config {config_id} not found")
        return {"deleted": config_id}

    # ---------------- smart-paste resolution ----------------------------------
    @app.post("/api/resolve", dependencies=dep)
    def resolve_reference(body: ResolveBody) -> dict:
        """Paste-anything: repo URLs (auto-registered + indexed when unknown),
        GitHub issue links, Jira/Linear links, Confluence pages and web URLs
        (ingested into knowledge), knowledge ids, repo ids/names, kb scopes."""
        try:
            return c.resolver.resolve(body.input, ingest=body.ingest,
                                      scope=body.scope)
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 — remote fetch/clone failures → 502
            raise HTTPException(502, f"resolving {body.input!r} failed: {exc}") from exc

    # ---------------- workflows ----------------------------------------------
    def _resolve_context_sources(explicit: list[ContextSourceIn],
                                 config_id: str) -> list[dict]:
        """Preset sources first (so explicit picks override on conflict is a
        UI concern, not silently deduped here), then the explicit ones."""
        sources: list[dict] = []
        if config_id:
            try:
                sources.extend(c.context_configs.get(config_id)["sources"])
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
        sources.extend(s.model_dump() for s in explicit)
        return sources

    @app.post("/api/workflows", dependencies=dep, status_code=201)
    def create_workflow(body: WorkflowCreate) -> dict:
        from codeforge.resolver import extract_ticket_key, parse_github_issue
        ref = body.ticket_key.strip()
        goal = body.goal.strip()
        ticket_text = ""
        gh_issue = parse_github_issue(ref) if ref else None
        if gh_issue:
            repo_url, number = gh_issue
            if not c.github_browser:
                ticket_text = (f"(GitHub is not configured — could not fetch {ref}; "
                               "set a github_token in Settings → Connectors)")
            else:
                try:
                    issue = c.github_browser.get_issue(repo_url, number)
                    if not issue.get("title"):
                        raise ValueError("issue not found or inaccessible")
                    ticket_text = f"{issue['title']}\n\n{issue['description']}"
                    goal = goal or f"Fix GitHub issue #{number}: {issue['title']}"
                except Exception as exc:  # noqa: BLE001
                    ticket_text = f"(failed to fetch issue {ref}: {exc})"
        elif ref:
            key = extract_ticket_key(ref) or ref
            if c.issue_tracker:
                try:
                    issue = c.issue_tracker.get_issue(key)
                    ticket_text = f"{issue['title']}\n\n{issue['description']}"
                    goal = goal or f"{key}: {issue['title']}"
                except Exception as exc:  # noqa: BLE001
                    ticket_text = f"(failed to fetch ticket {key}: {exc})"
            else:
                ticket_text = f"(no issue tracker configured — could not fetch {key})"
        instructions = body.instructions.strip()
        if instructions:
            goal = goal or instructions
            if goal != instructions:
                ticket_text = f"{ticket_text}\n\nADDITIONAL INSTRUCTIONS:\n{instructions}".strip()
        if not goal:
            hint = f"nothing could be framed automatically from {ref!r} — " if ref else ""
            raise HTTPException(422, hint + "paste a reachable ticket/issue link "
                                            "or describe what needs to be done")
        sources = _resolve_context_sources(body.context_sources, body.context_config_id)
        return c.workflows.create(body.repo_id, goal, ticket_text=ticket_text,
                                  context_sources=sources)

    @app.get("/api/workflows", dependencies=dep)
    def list_workflows(repo_id: str | None = None, view: str = "full",
                       limit: int = 50) -> list[dict]:
        """`view=summary` returns list rows only (id, goal, state, …) in one
        query — what anything that polls should ask for. `full` (the default,
        for SDK compatibility) materialises plan/diff/review/timeline too."""
        limit = max(1, min(limit, 500))
        if view == "summary":
            return c.workflows.list_summaries(repo_id, limit=limit)
        return c.workflows.list(repo_id, limit=limit)

    @app.get("/api/workflows/{wf_id}", dependencies=dep)
    def get_workflow(wf_id: str) -> dict:
        try:
            return c.workflows.get(wf_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/workflows/{wf_id}/live-diff", dependencies=dep)
    def workflow_live_diff(wf_id: str) -> dict:
        """Real-time per-file diff of the agent's workspace while it edits,
        plus generation progress — polled by the studio's live code preview."""
        try:
            return c.workflows.live_diff(wf_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    def _who(request: Request) -> dict:
        """The authenticated principal, recorded on every gate decision."""
        return {"actor": getattr(request.state, "actor", "") or "user",
                "role": getattr(request.state, "role", "") or ""}

    @app.post("/api/workflows/{wf_id}/approve-plan", dependencies=dep)
    def approve_plan(wf_id: str, request: Request, body: GateNote | None = None) -> dict:
        try:
            return c.workflows.approve_plan(wf_id, note=(body.note if body else ""),
                                            **_who(request))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/workflows/{wf_id}/approve-diff", dependencies=dep)
    def approve_diff(wf_id: str, request: Request, body: GateNote | None = None) -> dict:
        try:
            return c.workflows.approve_diff(wf_id, note=(body.note if body else ""),
                                            **_who(request))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/workflows/{wf_id}/approve-pr", dependencies=dep)
    def approve_pr(wf_id: str, request: Request, body: GateNote | None = None) -> dict:
        try:
            return c.workflows.approve_pr(wf_id, note=(body.note if body else ""),
                                          **_who(request))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/workflows/{wf_id}/decisions", dependencies=dep)
    def workflow_decisions(wf_id: str) -> list[dict]:
        """Who approved / rejected / cancelled each gate, with their role."""
        return c.workflows.decisions(wf_id)

    @app.get("/api/workflows/{wf_id}/impact", dependencies=dep)
    def workflow_impact(wf_id: str, refresh: bool = False) -> dict:
        """Blast radius recorded at the plan and diff gates (computed on demand
        for a gate that predates this feature)."""
        try:
            return c.workflows.impact(wf_id, refresh=refresh)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/workflows/{wf_id}/retry-pr", dependencies=dep)
    def retry_pr_workflow(wf_id: str) -> dict:
        """Retry only push/PR creation after a FAILED workflow that had
        already committed (e.g. a 403 from missing upstream write access,
        now covered by the fork fallback) — skips plan/edit/review entirely."""
        try:
            return c.workflows.retry_pr(wf_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/workflows/{wf_id}/reject", dependencies=dep)
    def reject_workflow(wf_id: str, body: RejectBody, request: Request) -> dict:
        return c.workflows.reject(wf_id, body.reason, **_who(request))

    @app.post("/api/workflows/{wf_id}/cancel", dependencies=dep)
    def cancel_workflow(wf_id: str, request: Request) -> dict:
        return c.workflows.cancel(wf_id, **_who(request))

    @app.post("/api/workflows/{wf_id}/restart", dependencies=dep, status_code=201)
    def restart_workflow(wf_id: str) -> dict:
        """Re-run a finished/cancelled workflow from scratch: a fresh workflow
        with the same repo, goal, ticket text, and context sources."""
        try:
            old = c.workflows.get(wf_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        if old["state"] not in ("COMPLETED", "FAILED", "REJECTED", "CANCELLED"):
            raise HTTPException(409, f"workflow is {old['state']} — cancel it first")
        ticket = c.db.query_one(
            "SELECT content FROM agent_memory WHERE kind=? ORDER BY id DESC LIMIT 1",
            (f"ticket:{wf_id}",))
        return c.workflows.create(
            old["repo_id"], old["goal"],
            ticket_text=ticket["content"] if ticket else "",
            context_sources=old.get("context_sources") or [])

    # ---------------- GitHub browsing (issues → workflows) --------------------
    def _github_repo(repo_id: str) -> tuple[dict, object]:
        try:
            repo = c.pipeline.get_repo(repo_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        if not repo["url"]:
            raise HTTPException(422, "repository has no remote URL")
        if not c.github_browser:
            raise HTTPException(422, "GitHub is not configured — set a github_token "
                                     "in Settings → Connectors")
        return repo, c.github_browser

    @app.get("/api/repos/{repo_id}/github/issues", dependencies=dep)
    def github_issues(repo_id: str, state: str = "open", labels: str = "",
                      limit: int = 30) -> list[dict]:
        repo, gh = _github_repo(repo_id)
        return gh.list_issues(repo["url"], state=state, labels=labels, limit=limit)

    @app.get("/api/repos/{repo_id}/github/pulls", dependencies=dep)
    def github_pulls(repo_id: str, state: str = "open", limit: int = 30) -> list[dict]:
        repo, gh = _github_repo(repo_id)
        return gh.list_pull_requests(repo["url"], state=state, limit=limit)

    @app.get("/api/repos/{repo_id}/github/labels", dependencies=dep)
    def github_labels(repo_id: str, limit: int = 100) -> list[dict]:
        repo, gh = _github_repo(repo_id)
        return gh.list_labels(repo["url"], limit=limit)

    @app.get("/api/repos/{repo_id}/github/milestones", dependencies=dep)
    def github_milestones(repo_id: str, state: str = "open", limit: int = 50) -> list[dict]:
        repo, gh = _github_repo(repo_id)
        return gh.list_milestones(repo["url"], state=state, limit=limit)

    @app.get("/api/repos/{repo_id}/github/releases", dependencies=dep)
    def github_releases(repo_id: str, limit: int = 20) -> list[dict]:
        repo, gh = _github_repo(repo_id)
        return gh.list_releases(repo["url"], limit=limit)

    @app.post("/api/repos/{repo_id}/github/issues/{number}/fix",
              dependencies=dep, status_code=201)
    def github_fix_issue(repo_id: str, number: int,
                         body: IssueFixBody | None = None) -> dict:
        """Turn a GitHub issue into a workflow: same pipeline as POST
        /api/workflows, pre-filled from the issue instead of typed by hand."""
        repo, gh = _github_repo(repo_id)
        issue = gh.get_issue(repo["url"], number)
        if not issue.get("title"):
            raise HTTPException(404, f"issue #{number} not found or inaccessible")
        body = body or IssueFixBody()
        sources = _resolve_context_sources(body.context_sources, body.context_config_id)
        return c.workflows.create(
            repo_id, goal=f"Fix GitHub issue #{number}: {issue['title']}",
            ticket_text=f"{issue['title']}\n\n{issue['description']}",
            context_sources=sources)

    # ---------------- webhooks --------------------------------------------
    @app.post("/webhooks/github")
    async def github_webhook(request: Request) -> dict:
        body = await request.body()
        secret = c.settings.webhook_secret
        if secret:
            signature = request.headers.get("x-hub-signature-256", "")
            expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signature, expected):
                raise HTTPException(401, "bad signature")
        payload = await request.json()
        clone_url = (payload.get("repository") or {}).get("clone_url", "")
        html_url = (payload.get("repository") or {}).get("html_url", "")
        triggered = []
        for repo in c.pipeline.list_repos():
            if repo["url"] and repo["url"].rstrip(".git") in (clone_url.rstrip(".git"),
                                                              html_url):
                try:
                    triggered.append(c.pipeline.start_run(repo["id"], kind="incremental"))
                except ValueError:
                    pass
        return {"triggered": len(triggered)}

    # ---------------- public share surface ----------------------------------
    # The ONLY routes in the app without `dependencies=dep`. They are gated by
    # the share token alone, so each one must resolve it first and must never
    # reach anything but read-only retrieval. Registered before the SPA
    # catch-all below, which would otherwise swallow /s/{token}.
    SHARE_MAX_TEXT = 2000
    SHARE_MAX_TURNS = 40        # per conversation; bounds one visitor's spend

    def _live_share(token: str) -> dict:
        share = c.shares.resolve(token)
        if share is None:
            # One message for unknown / revoked / expired: distinguishing them
            # tells a probing visitor which tokens once existed.
            raise HTTPException(404, "this link is not valid")
        return share

    def _embeddable(response: Response) -> Response:
        """Make one response framable on any origin.

        Only the two routes a client actually embeds get this, never the app:
        the admin SPA sharing a `frame-ancestors *` default would be a
        clickjacking target with real privileges behind it. Here there are
        none — the framed page can ask questions of material the framer was
        already given a bearer link to, and every action behind it is
        read-only, so an attacker who tricks a visitor into clicking through a
        transparent overlay achieves… a question being asked.

        An allow-list would be the stricter answer, but a share is pasted into
        sites we never learn the names of; the honest choice is `*` and a note
        that this is why. `frame-ancestors` also overrides `X-Frame-Options`
        in any browser that implements CSP, which is what makes this survive a
        restrictive default arriving in front of the app later — belt to the
        `pop()` braces, since we cannot remove a header a proxy adds.
        """
        response.headers["Content-Security-Policy"] = "frame-ancestors *"
        if "x-frame-options" in response.headers:
            del response.headers["X-Frame-Options"]
        return response

    @app.get("/api/public/share/{token}")
    def share_meta(token: str) -> dict:
        share = _live_share(token)
        brand = c.branding()
        return {"label": share["label"], "brand": brand["name"],
                "accent": brand["accent"],
                "disclosure": share_page.DISCLOSURE,
                # So a client rendering its own chat UI against this API knows
                # whether the hand-off form is allowed on this link; the served
                # page does not need it (the server already rendered the answer
                # into the markup).
                "capture_leads": bool(share.get("capture_leads", True)),
                "grounded_on": ("repo+knowledge" if share["repo_id"] and share["kb_scope"]
                                else "repo" if share["repo_id"] else "knowledge")}

    @app.post("/api/public/share/{token}/message")
    def share_message(token: str, body: ShareMessage) -> StreamingResponse:
        share = _live_share(token)
        text = body.text.strip()
        if not text:
            raise HTTPException(422, "a question is required")
        if len(text) > SHARE_MAX_TEXT:
            raise HTTPException(422, f"question exceeds {SHARE_MAX_TEXT} characters")

        if body.conversation_id:
            # Ownership check, not just existence: without it a visitor holding
            # one link could guess another share's conversation id and read a
            # different client's history.
            if not c.shares.owns_conversation(share["share_id"], body.conversation_id):
                raise HTTPException(404, "conversation not found for this link")
            conversation_id = body.conversation_id
            if len(c.chat.history(conversation_id, limit=SHARE_MAX_TURNS * 2)) >= SHARE_MAX_TURNS * 2:
                raise HTTPException(429, "this conversation has reached its limit; "
                                         "reload the page to start a new one")
        else:
            convo = c.chat.create(share["repo_id"] or None,
                                  title=f"share: {share['label']}")
            conversation_id = convo["id"]
            c.shares.bind_conversation(share["share_id"], conversation_id)

        c.shares.record_use(share)
        c.audit.record(f"share:{share['share_id']}", "POST /api/public/share/message",
                       detail={"label": share["label"],
                               "conversation_id": conversation_id})

        def gen():
            yield json.dumps({"type": "meta",
                              "conversation_id": conversation_id}) + "\n"
            # Filled once the stream is exhausted; see send_shared_stream for
            # why a generator hands this back through a dict.
            outcome: dict = {}
            try:
                for chunk in c.chat.send_shared_stream(
                        conversation_id, text,
                        repo_id=share["repo_id"] or None,
                        kb_scope=share["kb_scope"] or "",
                        outcome=outcome):
                    yield json.dumps({"type": "delta", "text": chunk}) + "\n"
                # The no-answer flag rides the terminal `done` event rather than
                # arriving as an event of its own: it is a property of the turn
                # that just finished, it is only knowable once the last delta is
                # out, and a client that ignores the field keeps working
                # unchanged. `capture_leads` travels with it so the caller knows
                # whether offering a hand-off is even allowed on this link.
                #
                # `citations` travels here too, and deliberately not on the
                # deltas: the source list is a property of the whole answer, and
                # streaming it per chunk would make it flicker while the reply
                # is still being written.
                yield json.dumps({
                    "type": "done",
                    "no_answer": bool(outcome.get("no_answer")),
                    "capture_leads": bool(share.get("capture_leads", True)),
                    "citations": _unique_citations(outcome.get("citations")),
                }) + "\n"
            except Exception:  # noqa: BLE001 — never 500 mid-stream
                log.exception("shared chat turn failed")
                # Generic text: an internal exception string on an unauthenticated
                # endpoint is an information leak.
                yield json.dumps({"type": "error",
                                  "error": "Sorry — that request failed."}) + "\n"
        return StreamingResponse(gen(), media_type="application/x-ndjson")

    def _unanswered_question(conversation_id: str) -> str:
        """The question that put the hand-off form on screen.

        Recovered from the step trace rather than passed up from the browser:
        the visitor's client could claim any question, and the point of the
        field is telling the operator what the *material* was missing. The
        trace is the durable record of that — `send_shared_stream` writes a
        `no_answer` step onto the assistant message, so the user message
        immediately before it is the unanswered one. Falls back to the last
        question asked, which is what a visitor who volunteers their address
        without being prompted is asking about anyway.
        """
        from codeforge.agents.chat import NO_ANSWER_STEP

        last_question = unanswered = ""
        for msg in c.chat.history(conversation_id, limit=SHARE_MAX_TURNS * 2):
            if msg["role"] == "user":
                last_question = msg["content"]
            elif any(step.get("kind") == NO_ANSWER_STEP
                     for step in msg.get("steps") or []):
                unanswered = last_question
        return unanswered or last_question

    @app.post("/api/public/share/{token}/lead", status_code=201)
    def share_lead(token: str, body: ShareLead) -> dict:
        """A visitor leaving contact details after an unanswerable question.

        The only write a share link can cause, and it stays inside the
        read-only guarantee: it appends a row about the *visitor* to the share
        that visitor already holds. It reaches no repository, no knowledge
        base, no connector, and nothing another share can read.
        """
        share = _live_share(token)
        if not share.get("capture_leads", True):
            raise HTTPException(403, "this link does not collect contact details")
        # Ownership before anything else: without it, a lead could be written
        # against another client's conversation and would surface in their
        # transcript view.
        if not c.shares.owns_conversation(share["share_id"], body.conversation_id):
            raise HTTPException(404, "conversation not found for this link")
        try:
            c.shares.add_lead(share["share_id"], body.conversation_id,
                              email=body.email, note=body.note,
                              question=_unanswered_question(body.conversation_id))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        # No email in the audit detail: the address is personal data with one
        # home (the lead row) and a retention story that has to be able to end.
        # Copying it into an append-only trail quietly defeats deleting it.
        c.audit.record(f"share:{share['share_id']}", "POST /api/public/share/lead",
                       detail={"label": share["label"],
                               "conversation_id": body.conversation_id})
        return {"ok": True}

    @app.get("/s/{token}", include_in_schema=False)
    def share_page_view(token: str, embed: str = "") -> HTMLResponse:
        share = _live_share(token)
        brand = c.branding()
        page = share_page.render(
            brand=brand["name"], label=share["label"], token=token,
            accent=brand["accent"],
            embed=embed.lower() in ("1", "true", "yes"),
            capture_leads=bool(share.get("capture_leads", True)))
        return _embeddable(HTMLResponse(page))

    @app.get("/embed/{token}.js", include_in_schema=False)
    def share_embed_script(token: str) -> Response:
        """Loader for the widget on a client's own site.

        A dead token gets a 200 with an inert script, deliberately breaking the
        rule the rest of this file follows. Everywhere else, an unknown share is
        a 404 that tells the caller to stop; here the caller is a `<script>` tag
        in a page CodeForge does not own, and a 404 there means a console error
        on every load of a client's site long after the link was revoked. The
        script is still the only thing that can render the widget, so an inert
        one leaks nothing beyond what a revoked link already tells you.
        """
        share = c.shares.resolve(token)
        if share is None:
            body = share_page.embed_script_inert()
        else:
            brand = c.branding()
            body = share_page.embed_script(token, brand=brand["name"],
                                           accent=brand["accent"])
        return _embeddable(Response(body, media_type="application/javascript"))

    # ---------------- claims intake ------------------------------------------
    # Registered as a group from codeforge/claims/routes.py. It must come
    # before the SPA catch-all below (which swallows everything not already
    # matched), and its own internal ordering — /claims/stats before
    # /claims/{claim_id} — is enforced inside that module.
    register_claims_routes(app, c, dep)
    register_live_routes(app, c, dep)
    register_trust_routes(app, c, dep)

    # ---------------- static UI --------------------------------------------
    # Installed package first (dist bundled at codeforge/ui by the build
    # script), then the repo checkout layout for development.
    pkg_ui = Path(__file__).resolve().parent.parent / "ui"
    repo_ui = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
    ui_dist = pkg_ui if (pkg_ui / "index.html").exists() else repo_ui
    if ui_dist.exists():
        app.mount("/assets", StaticFiles(directory=ui_dist / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            if full_path.startswith(("api/", "webhooks/", "metrics")):
                raise HTTPException(404)
            return FileResponse(ui_dist / "index.html")

    return app


def main() -> None:
    import uvicorn
    container = Container()
    uvicorn.run(create_app(container), host=container.settings.api_host,
                port=container.settings.api_port)


if __name__ == "__main__":
    main()
