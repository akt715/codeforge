"""Central configuration. Every pluggable backend is selected here.

All values can be set via environment variables with the CODEFORGE_ prefix,
e.g. CODEFORGE_GRAPH_BACKEND=neo4j, or programmatically:

    settings = Settings(graph_backend="sqlite", llm_provider="mock")
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CODEFORGE_", env_file=".env", extra="ignore")

    # --- storage -------------------------------------------------------
    data_dir: Path = Path("./data")
    graph_backend: str = "sqlite"          # sqlite | neo4j | memgraph
    vector_backend: str = "sqlite"         # sqlite | qdrant (plugin)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""

    # --- embeddings ----------------------------------------------------
    embedding_provider: str = "local"      # local | openai
    embedding_model: str = "local-hash-256"
    embedding_dim: int = 256
    openai_api_key: str = ""

    # --- LLM -----------------------------------------------------------
    llm_provider: str = "mock"             # anthropic | openai | bridge | mock
    llm_model: str = "claude-sonnet-5"
    llm_max_tokens: int = 8192
    anthropic_api_key: str = ""
    bridge_url: str = "http://localhost:3999"   # VS Code Claude Bridge (no API key)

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

    # --- integrations ---------------------------------------------------
    github_token: str = ""
    gitlab_token: str = ""
    jira_base_url: str = ""
    jira_email: str = ""
    jira_api_token: str = ""
    linear_api_key: str = ""
    slack_webhook_url: str = ""
    teams_webhook_url: str = ""
    webhook_secret: str = ""               # shared secret for /webhooks/github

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


def load_settings(**overrides) -> Settings:
    return Settings(**overrides)
