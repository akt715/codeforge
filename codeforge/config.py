"""Central configuration. Every pluggable backend is selected here.

All values can be set via environment variables with the CODEFORGE_ prefix,
e.g. CODEFORGE_GRAPH_BACKEND=neo4j, or programmatically:

    settings = Settings(graph_backend="sqlite", llm_provider="mock")

A subset of fields can also be changed at runtime through the API/UI. Those
runtime edits are persisted to <data_dir>/settings.overrides.json and merged
back on top of the environment on the next load, so they survive restarts.
Explicit constructor kwargs > runtime overrides > environment > defaults.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger("codeforge.config")

OVERRIDE_FILENAME = "settings.overrides.json"

# Fields the API/UI may change at runtime. LLM fields are hot-swappable (the
# provider is stateless); backend fields only take effect on restart because
# they own live database state that cannot be migrated on the fly.
EDITABLE_LLM_FIELDS = frozenset({
    "llm_provider", "llm_model", "chat_model", "llm_max_tokens",
    "bridge_url", "anthropic_api_key", "openai_api_key",
    "gemini_api_key", "ollama_url", "ollama_api_key",
})
EDITABLE_BACKEND_FIELDS = frozenset({
    "graph_backend", "vector_backend", "embedding_provider", "embedding_model",
    "embedding_dim", "embedding_cache", "openai_base_url", "gemini_base_url",
    "embedding_rpm", "embedding_tpm", "ollama_url",
    "document_backend", "cache_backend", "storage_purposes",
    "neo4j_uri", "neo4j_user", "neo4j_password", "vector_chroma_path",
})
# Retrieval tuning. Hot-applied: the knowledge service and retriever read these
# at query time, so a change takes effect on the next search. Chunking knobs are
# here too, but note they only affect *newly ingested* documents — existing
# chunks keep the sizing they were built with until reindexed.
EDITABLE_RETRIEVAL_FIELDS = frozenset({
    "retrieval_hybrid", "retrieval_candidates", "retrieval_neighbor_expansion",
    "hybrid_rrf_k", "hybrid_dense_weight", "hybrid_lexical_weight",
    "rerank_provider", "rerank_model", "rerank_candidates", "rerank_min_score",
    "rerank_max_chars",
    "eval_judge_provider", "eval_judge_model", "eval_judge_temperature",
    "eval_judge_cache_size", "eval_max_workers",
    "chunk_target_tokens", "chunk_max_tokens", "chunk_min_tokens",
    "chunk_overlap_tokens", "chunk_contextualize",
    # Hot-applied like the rest, and read at *use* time by
    # `resolve_local_root` — so narrowing the allowlist takes effect on the
    # next sync rather than at the next restart, which is what you want from
    # a control whose whole job is to stop something.
    "knowledge_local_roots",
    "chat_knowledge_grounded",
})
# Connector credentials editable from the settings/connectors UI. Hot-applied:
# integrations are stateless REST adapters, rebuilt on change.
EDITABLE_CONNECTOR_FIELDS = frozenset({
    "bridge_url",       # agent-CLI connectors (claude_code/codex/copilot)
    "claude_oauth_token",  # minted by the in-product `claude setup-token` flow
    "github_token", "gitlab_token",
    "jira_base_url", "jira_email", "jira_api_token", "linear_api_key",
    "azure_boards_org_url", "azure_boards_project", "azure_boards_pat",
    "servicenow_instance_url", "servicenow_username", "servicenow_password",
    "jenkins_base_url", "jenkins_user", "jenkins_api_token",
    "slack_webhook_url", "teams_webhook_url", "google_chat_webhook_url",
    "smtp_host", "smtp_port", "smtp_username", "smtp_password",
    "smtp_from", "smtp_to",
    "confluence_base_url", "confluence_email", "confluence_api_token",
    "confluence_space_key", "notion_api_key",
    "google_drive_access_token", "google_drive_folder_id",
    "google_drive_shared_drive_id", "google_drive_client_id",
    "google_drive_client_secret", "google_drive_refresh_token",
    "gmail_client_id", "gmail_client_secret", "gmail_refresh_token",
    "imap_host", "imap_port", "imap_username", "imap_password", "imap_folder",
    "sharepoint_access_token", "sharepoint_tenant_id", "sharepoint_client_id",
    "sharepoint_client_secret", "sharepoint_site_id",
    "gcp_auth_mode", "gcp_service_account_json", "gcp_project_id",
})
# Pipeline/validation knobs, hot-applied: their consumers read settings at
# use time, so swapping the settings object on them takes effect immediately.
EDITABLE_RUNTIME_FIELDS = frozenset({
    "format_command", "test_command", "lint_command", "static_analysis_command",
    "validation_timeout_seconds", "pipeline_concurrency",
    "sync_interval_minutes", "include_git_history", "public_base_url",
    "brand_name", "brand_accent",
    "jury_jurors", "jury_auto",
})
EDITABLE_FIELDS = (EDITABLE_LLM_FIELDS | EDITABLE_BACKEND_FIELDS
                   | EDITABLE_CONNECTOR_FIELDS | EDITABLE_RUNTIME_FIELDS
                   | EDITABLE_RETRIEVAL_FIELDS)

# Never echoed back over the API — only their presence (a boolean) is exposed.
SECRET_FIELDS = frozenset({
    "claude_oauth_token",
    "anthropic_api_key", "openai_api_key", "gemini_api_key", "ollama_api_key", "neo4j_password",
    "github_token", "gitlab_token", "jira_api_token", "linear_api_key",
    "azure_boards_pat", "servicenow_password", "jenkins_api_token",
    "slack_webhook_url", "teams_webhook_url", "google_chat_webhook_url",
    "smtp_password", "approval_secret",
    "confluence_api_token", "notion_api_key",
    "google_drive_access_token", "google_drive_client_secret",
    "google_drive_refresh_token",
    "gmail_client_secret", "gmail_refresh_token", "imap_password",
    "sharepoint_access_token", "sharepoint_client_secret",
    "gcp_service_account_json",
    "claims_azure_key", "claims_google_key", "claims_textract_token",
    "claims_policy_api_token",
})

# Allowed values for the selectable backends, used to validate runtime edits.
# Only IMPLEMENTED backends belong here — this list feeds the settings UI
# dropdowns, and a name without a registered implementation would fail at the
# next restart. (Qdrant/Postgres/Redis register here when they land.)
#
# "chroma" is implemented (codeforge/vector/chroma.py) but needs the optional
# `chromadb` package — selecting it without installing `codeforge[chroma]`
# fails loudly at Container startup with the pip install command, not with a
# missing-backend error, because the name IS registered (see
# codeforge.vector.base.create_vector_store).
BACKEND_CHOICES = {
    "graph_backend": ("sqlite", "neo4j", "memgraph"),
    "vector_backend": ("sqlite", "sqlite-hybrid", "chroma"),
    "embedding_provider": ("local", "ollama", "openai", "gemini"),
    "document_backend": ("sqlite",),
    "cache_backend": ("memory", "sqlite"),
    "rerank_provider": ("none", "llm"),
    "eval_judge_provider": ("none", "llm"),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CODEFORGE_", env_file=".env", extra="ignore")

    # --- storage -------------------------------------------------------
    data_dir: Path = Path("./data")
    graph_backend: str = "sqlite"          # sqlite | neo4j | memgraph
    vector_backend: str = "sqlite"         # sqlite | sqlite-hybrid | chroma | qdrant (plugin)
    document_backend: str = "sqlite"       # sqlite | postgres/mongo (plugins)
    cache_backend: str = "memory"          # memory | sqlite | redis (plugin)
    storage_purposes: str = ""             # per-purpose overrides, "memory=postgres,cache=redis"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    # Only read when vector_backend == "chroma" (codeforge/vector/chroma.py).
    # "" = persistent client at <data_dir>/chroma; ":memory:" forces an
    # ephemeral in-process client (what the test suite uses) even with a real
    # data_dir configured.
    vector_chroma_path: str = ""

    # --- embeddings ----------------------------------------------------
    # `ollama` reuses `ollama_url` below — if you already run Ollama it is the
    # best default: free, offline, unmetered, no key.
    embedding_provider: str = "local"      # local | ollama | openai | gemini
    embedding_model: str = "local-hash-256"
    # Client-side pacing for token-metered providers. Gemini's free tier is the
    # reason this exists: ~27k tokens/min means a large ingest must be throttled
    # or it spends its time being rejected. 0 disables pacing (paid tiers).
    embedding_rpm: int = 0                 # 0 = provider default, negative = unlimited
    embedding_tpm: int = 0                 # 0 = provider default, negative = unlimited
    gemini_base_url: str = ""              # override for a proxy endpoint
    # 0 = the model's native dimension. Set it only to request Matryoshka
    # truncation (a smaller prefix of an OpenAI -3-* or Gemini vector), trading a
    # little accuracy for storage.
    #
    # This default is 0, not 256, deliberately. A concrete number here is
    # indistinguishable from a user asking for that number, so a leftover 256
    # would silently truncate a 3072-dimension model to an eighth of its size —
    # a large accuracy loss with no error and nothing in the logs. The local hash
    # embedder, which genuinely wants 256, applies that itself.
    embedding_dim: int = 0
    embedding_cache: bool = True           # cache vectors by content hash
    embedding_timeout_seconds: int = 60
    openai_api_key: str = ""
    openai_base_url: str = ""              # override for Azure/proxy endpoints

    # --- chunking ------------------------------------------------------
    # Token budgets, not characters: a character budget produces wildly
    # different chunk sizes for prose vs. dense code, which is how you end up
    # with code chunks that overflow the embedding window.
    chunk_target_tokens: int = 512         # soft target per chunk
    chunk_max_tokens: int = 900            # hard cap before a block is split
    chunk_min_tokens: int = 48             # below this, merge into a neighbour
    chunk_overlap_tokens: int = 64         # verbatim tail carried into the next chunk
    chunk_contextualize: bool = True       # prepend title + heading breadcrumb

    # Directories this server may index as `local_folder` knowledge sources,
    # os.pathsep-separated. **Default-deny**: empty means no local folder can be
    # indexed at all, by `POST /api/knowledge/ingest-folder` or by a source.
    # Empty rather than "/" because indexing a folder copies its text into a
    # knowledge scope that anyone who can reach that scope can read back —
    # including through a shared chat link — so `~/.ssh` or `~/.aws` behind an
    # operator-role token would be a credential-read primitive. Paths are
    # compared after `resolve()`, so `..` and symlinks cannot escape a root.
    # See codeforge/sync/local_folder.py.
    knowledge_local_roots: str = ""

    # Answer from the ingested documents first, and only fall back to the
    # model's own training when they do not cover the question — with the
    # boundary stated to the reader either way. Off means the older behaviour:
    # retrieved passages are *context* the model blends with what it already
    # knows, which reads fluently and makes "is this from our documents or from
    # the model?" unanswerable. On by default because a knowledge base whose
    # answers cannot be traced to it is not doing the job it was built for.
    # See KNOWLEDGE_GROUNDING in codeforge/agents/chat.py.
    chat_knowledge_grounded: bool = True

    # --- retrieval -----------------------------------------------------
    retrieval_hybrid: bool = True          # fuse BM25 with dense (needs a hybrid backend)
    retrieval_candidates: int = 50         # depth fetched per leg before fusion/rerank
    hybrid_rrf_k: int = 60                 # RRF constant
    hybrid_dense_weight: float = 1.0       # bias the dense leg in fusion
    hybrid_lexical_weight: float = 1.0     # bias the BM25 leg in fusion
    retrieval_neighbor_expansion: int = 1  # adjacent chunks pulled in around a hit
    rerank_provider: str = "none"          # none | llm
    # Reranking is classification, not generation: a small fast model does it
    # about as well as a frontier one, and it runs on every search. "" = the
    # platform's chat/llm model.
    rerank_model: str = ""
    rerank_candidates: int = 50            # candidates shown to the reranker
    rerank_min_score: float = 2.0          # 0-10; below this a candidate is dropped
    rerank_max_chars: int = 1200           # per-candidate budget in the rerank prompt

    # --- evaluation ----------------------------------------------------
    # The judge is the measuring instrument, so it is configured separately from
    # the system under test and pinned on purpose. Changing the judge and the
    # agent in the same step makes a score movement uninterpretable: you cannot
    # tell whether the agent improved or the ruler moved.
    eval_judge_provider: str = "llm"       # llm | none ("none" skips judged metrics)
    eval_judge_model: str = ""             # "" = inherit llm_model
    # Zero by default and it should stay there: a judge that disagrees with
    # itself between runs turns every regression into a coin flip.
    eval_judge_temperature: float = 0.0
    eval_judge_cache_size: int = 512       # identical verdicts within a run are free
    # Low on purpose. The target is usually LLM-backed, and a wide pool converts
    # a provider rate limit into a run full of spurious failures.
    eval_max_workers: int = 4

    # --- LLM -----------------------------------------------------------
    llm_provider: str = "mock"             # anthropic | openai | gemini | ollama | ollama_cloud | codex | copilot | bridge | mock
    llm_model: str = "claude-sonnet-5"
    chat_model: str = ""                   # faster model for Agent Chat ("" = llm_model)
    llm_max_tokens: int = 8192
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    bridge_url: str = "http://localhost:3998"   # VS Code Claude Bridge (no API key)
    # Long-lived Claude Code OAuth token minted by the in-product sign-in
    # (`claude setup-token`); injected as CLAUDE_CODE_OAUTH_TOKEN into
    # claude_local turns so agents work without a terminal-side `claude login`.
    claude_oauth_token: str = ""
    ollama_url: str = "http://localhost:11434"  # local Ollama server (no API key)
    ollama_api_key: str = ""               # required only by the remote ollama_cloud provider

    # --- ingestion -----------------------------------------------------
    max_file_size_kb: int = 512
    include_git_history: bool = False
    clone_depth: int = 0                   # 0 = full clone (needed for history); >0 = shallow
    sync_interval_minutes: int = 0         # 0 = scheduled sync disabled
    pipeline_concurrency: int = 4
    ignored_dirs: str = ".git,node_modules,dist,build,.venv,venv,__pycache__,.next,target,vendor"

    # --- workflow / validation -----------------------------------------
    workspace_dir: Path | None = None      # defaults to <data_dir>/workspaces
    format_command: str = ""               # e.g. "ruff format ."
    test_command: str = ""                 # e.g. "pytest -q"
    lint_command: str = ""                 # e.g. "ruff check ."
    static_analysis_command: str = ""      # e.g. "mypy ."
    validation_timeout_seconds: int = 600
    max_generation_retries: int = 2
    generation_concurrency: int = 3        # parallel per-file LLM generations

    # --- integrations ---------------------------------------------------
    github_token: str = ""
    gitlab_token: str = ""
    jira_base_url: str = ""
    jira_email: str = ""
    jira_api_token: str = ""
    linear_api_key: str = ""
    slack_webhook_url: str = ""
    teams_webhook_url: str = ""
    confluence_base_url: str = ""          # e.g. https://acme.atlassian.net/wiki
    confluence_email: str = ""
    confluence_api_token: str = ""
    azure_boards_org_url: str = ""         # e.g. https://dev.azure.com/acme
    azure_boards_project: str = ""
    azure_boards_pat: str = ""
    servicenow_instance_url: str = ""      # e.g. https://acme.service-now.com
    servicenow_username: str = ""
    servicenow_password: str = ""
    jenkins_base_url: str = ""             # e.g. https://ci.acme.com
    jenkins_user: str = ""
    jenkins_api_token: str = ""
    google_chat_webhook_url: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_to: str = ""                      # comma-separated default recipients
    smtp_starttls: bool = True
    confluence_space_key: str = ""         # default space for knowledge sync
    notion_api_key: str = ""
    # Google Drive, two auth paths. The refresh-token trio is what a *source*
    # (codeforge/sync/gdrive.py) wants: access tokens expire in an hour, so a
    # static one cannot survive a sync of any size. The bare access token stays
    # for the service-account and `gcloud auth` cases GoogleDriveConnector was
    # written around — it mints and refreshes nothing itself.
    google_drive_access_token: str = ""
    google_drive_client_id: str = ""       # OAuth client, for refresh-token minting
    google_drive_client_secret: str = ""
    google_drive_refresh_token: str = ""   # scope drive.readonly; mints access tokens
    google_drive_folder_id: str = ""       # default folder ("" = everything the token can see)
    google_drive_shared_drive_id: str = ""  # optional: scope listing to one Shared Drive
    # Gmail, read-only. Same refresh-token grant as Drive above, but a separate
    # OAuth client/scope so mail access is granted (and revoked) on its own.
    gmail_client_id: str = ""              # OAuth client (Desktop app), Google Cloud Console
    gmail_client_secret: str = ""
    gmail_refresh_token: str = ""          # scope gmail.readonly; mints access tokens
    # IMAP, read-only: a second way to satisfy the same three mail tools, for
    # users who already have an app password and no wish to register an OAuth
    # app in Google Cloud Console just to read their own inbox. The trade-off
    # is a credential with the whole mailbox's reach and no per-scope revoke,
    # which is why the container still prefers OAuth when both are configured.
    imap_host: str = "imap.gmail.com"      # any IMAP server; Gmail is the common case
    imap_port: int = 993                   # implicit TLS — plaintext IMAP is not offered
    imap_username: str = ""                # full email address
    imap_password: str = ""                # Gmail app password, NOT the account password
    imap_folder: str = "INBOX"             # mailbox every search opens (read-only)
    # SharePoint via Microsoft Graph: either a pre-minted bearer token, or the
    # tenant/client id/secret trio for app-only client-credentials auth (no
    # MSAL — see SharePointConnector._mint_client_credentials_token).
    sharepoint_access_token: str = ""      # bearer token, Sites.Read.All or better
    sharepoint_tenant_id: str = ""
    sharepoint_client_id: str = ""
    sharepoint_client_secret: str = ""
    sharepoint_site_id: str = ""           # Graph site id, or "hostname:/sites/Name"
    gcp_auth_mode: str = ""                # "" (auto) | service_account | gcloud
    gcp_service_account_json: str = ""     # key JSON (or path to the key file)
    gcp_project_id: str = ""               # "" = key's project / gcloud config
    webhook_secret: str = ""               # shared secret for /webhooks/github
    approval_secret: str = ""              # HMAC key for one-click approval links
                                           # ("" = auto-generated, persisted in data_dir)
    public_base_url: str = ""              # external URL for links in notifications
                                           # ("" = http://localhost:<api_port>)
    brand_name: str = "CodeForge"          # product name in the UI + client reports
    brand_accent: str = ""                 # hex accent color ("" = CodeForge indigo)

    # --- trust layer ------------------------------------------------------
    # Review jury: the same diff reviewed by several models, ideally from
    # different vendors. Comma-separated `provider:model[=label]` entries,
    # e.g. "anthropic:claude-sonnet-5, openai:gpt-5.1, ollama:qwen3-coder".
    # Empty = one juror, the platform model (a jury of one still records a
    # structured verdict, but agreement needs two or more).
    jury_jurors: str = ""
    # Convene the jury automatically when a coding workflow reaches its diff
    # gate. Off by default: a jury multiplies review cost by its size.
    jury_auto: bool = False

    # --- claims intake ----------------------------------------------------
    # Every value has a safe default: the claims module boots and processes a
    # claim end-to-end with no configuration, no keys and no network, the same
    # way the mock LLM provider lets the rest of the platform run offline.
    claims_document_ai: str = "local"       # local | azure | google | textract
    # Below this, a field is flagged LOW_CONFIDENCE and the claim cannot be
    # auto-approved. 0.75 is the point at which a field is worth a human's
    # attention but not automatically wrong.
    claims_confidence_threshold: float = 0.75
    # The auto-approval bar, deliberately far above the flag threshold: a claim
    # that writes to the book of record without anyone reading it has to be
    # near-perfect AND have a clean validation report (see pipeline._stage_gate).
    claims_auto_approve_threshold: float = 0.95
    claims_retry_attempts: int = 3
    claims_retry_base_s: float = 1.0        # exponential backoff base; tests set ~0.01
    claims_duplicate_window_days: int = 30
    claims_azure_endpoint: str = ""         # https://<resource>.cognitiveservices.azure.com
    claims_azure_key: str = ""
    claims_google_processor: str = ""       # projects/<p>/locations/<l>/processors/<id>
    claims_google_key: str = ""
    claims_textract_endpoint: str = ""      # signing proxy; see TextractDocumentAI
    claims_textract_token: str = ""
    claims_policy_api_url: str = ""         # policy admin system base URL
    claims_policy_api_token: str = ""
    claims_pii_redaction: bool = True       # mask PII in audit detail + log lines

    # --- server ----------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8100
    auth_token: str = ""                   # if set, API requires Authorization: Bearer <token>
    log_level: str = "INFO"
    log_json: bool = False

    @property
    def db_path(self) -> Path:
        return self.data_dir / "codeforge.db"

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"

    @property
    def workspaces_dir(self) -> Path:
        return self.workspace_dir or self.data_dir / "workspaces"

    @property
    def ignored_dir_set(self) -> set[str]:
        return {d.strip() for d in self.ignored_dirs.split(",") if d.strip()}


def overrides_path(data_dir: Path) -> Path:
    return Path(data_dir) / OVERRIDE_FILENAME


def load_overrides(data_dir: Path) -> dict:
    """Read persisted runtime overrides (only whitelisted fields survive).

    Credentials are resolved from the secret store rather than this file — see
    `codeforge.secret_store`. Any that are still sitting in the plaintext file
    from an older version are relocated on the way through, so upgrading fixes
    an existing install without anyone re-entering keys by hand.
    """
    from codeforge.secret_store import load_secrets, migrate_plaintext_secrets

    path = overrides_path(data_dir)
    migrate_plaintext_secrets(data_dir, path, SECRET_FIELDS)

    plain: dict = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            plain = {k: v for k, v in raw.items()
                     if k in EDITABLE_FIELDS and k not in SECRET_FIELDS}
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("ignoring unreadable overrides file %s: %s", path, exc)

    # Secrets layer on top: the store is authoritative for them.
    return {**plain, **load_secrets(data_dir, SECRET_FIELDS)}


def save_overrides(data_dir: Path, changes: dict) -> dict:
    """Persist `changes`, routing credentials to the secret store.

    Split rather than filtered: callers pass mixed dicts (a provider switch plus
    its API key, say) and should not have to know which fields are sensitive.
    """
    from codeforge.secret_store import save_secrets

    filtered = {k: v for k, v in changes.items() if k in EDITABLE_FIELDS}
    secrets = {k: v for k, v in filtered.items()
               if k in SECRET_FIELDS and isinstance(v, str)}
    plain = {k: v for k, v in filtered.items() if k not in secrets}

    if secrets:
        save_secrets(data_dir, secrets, SECRET_FIELDS)

    path = overrides_path(data_dir)
    existing: dict = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            existing = {k: v for k, v in raw.items() if k not in SECRET_FIELDS}
        except (json.JSONDecodeError, OSError):
            existing = {}
    merged_plain = {**existing, **plain}

    path.parent.mkdir(parents=True, exist_ok=True)
    # Not sensitive any more, but it still describes the deployment; keep it
    # owner-only so a stray `cat` in a shared checkout is not a disclosure.
    if not path.exists():
        path.touch(mode=0o600)
    try:
        path.chmod(0o600)
    except OSError:
        pass
    path.write_text(json.dumps(merged_plain, indent=2), encoding="utf-8")

    return {**merged_plain, **{k: v for k, v in secrets.items() if v}}


def load_settings(**overrides) -> Settings:
    """Build settings from env, layering persisted runtime overrides beneath any
    explicit kwargs (kwargs still win, so tests/embedders keep full control)."""
    base = Settings(**overrides)
    persisted = load_overrides(base.data_dir)
    if not persisted:
        return base
    return Settings(**{**persisted, **overrides})
