"""Storage-purpose router: every storage *consumer* names a purpose, and the
router decides which backend serves it.

Defaults come from the per-kind settings (graph_backend, vector_backend,
document_backend, cache_backend); individual purposes can be repointed with
CODEFORGE_STORAGE_PURPOSES, e.g.

    CODEFORGE_STORAGE_PURPOSES="memory=postgres,cache=redis,knowledge=sqlite"

so an admin can put agent memory on Postgres, RAG vectors on Qdrant, the
knowledge graph on Neo4j, and the cache on Redis without any code change —
each name is resolved through its kind's plugin registry.
"""

from __future__ import annotations

from codeforge.graph.base import create_graph_store
from codeforge.storage.base import create_cache, create_document_store
from codeforge.vector.base import create_vector_store

# purpose -> storage kind. New document purposes are one entry here.
PURPOSE_KINDS: dict[str, str] = {
    "graph": "graph",          # code knowledge graph
    "vectors": "vector",       # RAG embeddings
    "memory": "document",      # agent + user memory
    "prompts": "document",     # prompt library
    "knowledge": "document",   # org/personal/team knowledge
    "context_configs": "document",  # reusable, shareable workflow context presets
    "flows": "document",       # flow definitions + runs
    "pending_actions": "document",  # propose-then-approve records (chat drafts, connector writes)
    "agents": "document",      # per-agent profiles (LLM routing, availability)
    "auth": "document",        # API keys (hashed) + org policies
    "audit": "document",       # audit trail
    "evals": "document",       # evaluation datasets + scored runs
    "cache": "cache",
}

_KIND_DEFAULT_FIELD = {
    "graph": "graph_backend",
    "vector": "vector_backend",
    "document": "document_backend",
    "cache": "cache_backend",
}


def parse_purpose_overrides(raw: str) -> dict[str, str]:
    """'memory=postgres, cache=redis' -> {'memory': 'postgres', 'cache': 'redis'}.
    Unknown purposes are rejected so typos fail loudly at startup, not at use."""
    overrides: dict[str, str] = {}
    for pair in (raw or "").split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"storage_purposes entry {pair!r} must be 'purpose=backend'")
        purpose, backend = (part.strip() for part in pair.split("=", 1))
        if purpose not in PURPOSE_KINDS:
            raise ValueError(
                f"unknown storage purpose {purpose!r}; known: {sorted(PURPOSE_KINDS)}")
        if not backend:
            raise ValueError(f"storage_purposes entry {pair!r} has an empty backend")
        overrides[purpose] = backend
    return overrides


class StorageRouter:
    def __init__(self, settings, db=None):
        self.settings = settings
        self.db = db
        self._overrides = parse_purpose_overrides(settings.storage_purposes)
        self._instances: dict[str, object] = {}

    def resolve(self, purpose: str) -> str:
        """Backend name serving `purpose` (override, else the kind's default)."""
        if purpose not in PURPOSE_KINDS:
            raise ValueError(
                f"unknown storage purpose {purpose!r}; known: {sorted(PURPOSE_KINDS)}")
        default_field = _KIND_DEFAULT_FIELD[PURPOSE_KINDS[purpose]]
        return self._overrides.get(purpose, getattr(self.settings, default_field))

    def store(self, purpose: str):
        """The (cached) store instance serving `purpose`."""
        if purpose in self._instances:
            return self._instances[purpose]
        backend = self.resolve(purpose)
        kind = PURPOSE_KINDS[purpose]
        if kind == "graph":
            instance = create_graph_store(
                self.settings.model_copy(update={"graph_backend": backend}), db=self.db)
        elif kind == "vector":
            instance = create_vector_store(
                self.settings.model_copy(update={"vector_backend": backend}), db=self.db)
        elif kind == "document":
            instance = create_document_store(self.settings, purpose=purpose,
                                             backend=backend, db=self.db)
        else:
            instance = create_cache(self.settings, backend=backend, db=self.db)
        self._instances[purpose] = instance
        return instance

    def describe(self) -> dict[str, dict[str, str]]:
        """{purpose: {kind, backend}} — the settings snapshot/UI view."""
        return {purpose: {"kind": kind, "backend": self.resolve(purpose)}
                for purpose, kind in PURPOSE_KINDS.items()}
