"""Embedding + vector-store contracts, with plugin registries.

Registry design (backend name -> factory), rather than an if/elif chain
picking a class: `register_vector_store("name")` is a decorator any module can
apply to a `VectorStore` subclass, and `create_vector_store` just looks the
name up in the resulting dict. Adding a new backend (Qdrant, pgvector,
Weaviate, Pinecone, Milvus, ...) is then "write the class, decorate it,
register the module for lazy import below" — nothing in `container.py` or
`StorageRouter` has to change, because they already only ever call
`create_vector_store(settings, db=db)` and never name a class directly. This
module is the one and only place backend selection logic lives.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable


class EmbeddingModel(ABC):
    name: str = "base"
    dim: int = 0

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed corpus documents/chunks for indexing."""

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Embed search queries.

        Separate from `embed` because asymmetric models exist: Gemini and Voyage
        take a task-type hint and produce a *different* vector for the same text
        depending on whether it is a query or a document. Using the document
        setting for queries measurably degrades retrieval on those models.

        Symmetric models (OpenAI, the local hash embedder) inherit this default
        and behave exactly as before.
        """
        return self.embed(texts)


@dataclass
class VectorHit:
    node_id: str
    score: float
    text: str
    # Hybrid-search provenance. Dense-only stores leave these at their
    # defaults; the hybrid store fills them so callers (and the eval harness)
    # can see *why* something was retrieved — which is the difference between
    # tuning retrieval and guessing at it.
    dense_score: float = 0.0
    lexical_score: float = 0.0
    dense_rank: int = 0            # 1-based; 0 means "not in the dense list"
    lexical_rank: int = 0          # 1-based; 0 means "not in the BM25 list"
    matched: str = "dense"         # dense | lexical | both
    # Per-chunk metadata round-tripped from `upsert` (see CHUNK_METADATA_FIELDS
    # below). Empty for hits from a store/version that never received it —
    # never a reason to fail a query, only to have less to show the user.
    metadata: dict = field(default_factory=dict)


# Documented, not enforced: a store must accept and round-trip arbitrary keys
# in the per-chunk metadata dict (additive — see `normalize_upsert_items`), but
# every caller in this codebase uses these names so a field means the same
# thing regardless of which backend is configured.
#
#   chunk_id     str   usually == node_id; explicit for stores that key on
#                       something else internally.
#   page_id      str   the page/document this chunk came from (crawl/knowledge
#                       doc id) — coarser than chunk_id, groups chunks back into
#                       their source page for display or dedup.
#   source_id    str   the source/repo the page belongs to (a crawl job, a
#                       connector sync, ...) — coarser still, groups pages.
#   source_url   str   the original URL, for citation and re-crawl.
#   heading_path list[str]   section breadcrumb, outermost to innermost —
#                       mirrors `Chunk.heading_path` from chunking.py.
#   section      str   human-readable rendering of heading_path (" > "-joined)
#                       for backends that would rather not decode a list.
#   tokens       int   chunk token count — mirrors `Chunk.tokens`.
CHUNK_METADATA_FIELDS = (
    "chunk_id", "page_id", "source_id", "source_url",
    "heading_path", "section", "tokens",
)


UpsertItem = tuple  # (node_id, text, vector) or (node_id, text, vector, metadata)


def normalize_upsert_items(
        items: "list[tuple[str, str, list[float]] | tuple[str, str, list[float], dict]]",
) -> list[tuple[str, str, list[float], dict]]:
    """Accept both item shapes `upsert` supports and return everything as
    4-tuples, so a store implementation only ever handles one shape.

    This is the seam that keeps richer chunk metadata additive: every existing
    caller passes `(node_id, text, vector)` — the original 3-tuple — and every
    one of those calls keeps working, forever, unchanged. A caller that wants
    to carry chunk id / page id / source id / source url / heading path /
    token count (see `CHUNK_METADATA_FIELDS`) appends a fourth dict element
    instead of the first three positions ever changing shape or meaning.
    """
    out: list[tuple[str, str, list[float], dict]] = []
    for item in items:
        if len(item) == 4:
            nid, text, vec, meta = item
        elif len(item) == 3:
            nid, text, vec = item
            meta = {}
        else:
            raise ValueError(
                f"upsert item must be a 3-tuple (node_id, text, vector) or a "
                f"4-tuple with metadata, got {len(item)} elements: {item!r}")
        out.append((nid, text, vec, dict(meta or {})))
    return out


def parse_metadata_json(raw: str | None) -> dict:
    """Best-effort JSON decode for the `metadata` column the sqlite backends
    persist. Corrupt or missing data degrades to `{}` rather than raising —
    losing optional provenance on a hit is a far smaller failure than losing
    the hit itself over it."""
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


class VectorStore(ABC):
    #: True when the backend implements a real lexical+dense fusion in
    #: `hybrid_query`. Callers use it to decide whether to bother passing query
    #: text, and to report the active strategy.
    supports_hybrid: bool = False

    @abstractmethod
    def upsert(self, repo_id: str, items: list) -> None:
        """items: `(node_id, text, vector)`, or `(node_id, text, vector, metadata)`
        where `metadata` is a dict using the names in `CHUNK_METADATA_FIELDS`.

        The metadata element is additive and optional — implementations should
        run every item through `normalize_upsert_items` first so both shapes
        are handled in one place, and every 3-tuple caller written before this
        existed keeps working unchanged."""

    @abstractmethod
    def query(self, repo_id: str, vector: list[float], k: int = 10) -> list[VectorHit]: ...

    def hybrid_query(self, repo_id: str, vector: list[float], text: str = "",
                     k: int = 10, candidates: int = 0) -> list[VectorHit]:
        """Fuse dense and keyword retrieval, best first.

        Default implementation is dense-only, so every existing backend keeps
        working unchanged and callers can always use this entry point.

        Args:
            repo_id: index partition (a repo id, or `kb:<scope>` for knowledge).
            vector: the query embedding.
            text: the raw query string, for the lexical leg.
            k: results to return.
            candidates: how deep to go in each leg before fusing. Defaults to
                a multiple of `k` — over-fetching then fusing is what lets a
                result that ranks 30th on one leg and 2nd on the other surface.
        """
        return self.query(repo_id, vector, k=k)

    @abstractmethod
    def delete(self, repo_id: str, node_ids: list[str]) -> None: ...

    @abstractmethod
    def delete_repo(self, repo_id: str) -> None: ...

    @abstractmethod
    def count(self, repo_id: str) -> int: ...


_EMBEDDERS: dict[str, Callable[..., EmbeddingModel]] = {}
_VSTORES: dict[str, Callable[..., VectorStore]] = {}


def register_embedder(name: str):
    def deco(factory):
        _EMBEDDERS[name] = factory
        return factory
    return deco


def register_vector_store(name: str):
    def deco(factory):
        _VSTORES[name] = factory
        return factory
    return deco


def create_embedder(settings) -> EmbeddingModel:
    import codeforge.vector.embeddings  # noqa: F401 — registers built-ins
    name = settings.embedding_provider
    if name not in _EMBEDDERS:
        raise ValueError(f"Unknown embedding provider '{name}'. Registered: {list(_EMBEDDERS)}")
    return _EMBEDDERS[name](settings=settings)


def create_vector_store(settings, db=None) -> VectorStore:
    """Resolve `settings.vector_backend` through the registry above.

    The imports below only *register* each module's `VectorStore` subclass
    (each file's `@register_vector_store(...)` decorator runs on import) — they
    do not select one. Importing `codeforge.vector.chroma` here does not
    require `chromadb` to be installed: that import is lazy, inside the class,
    so the module loads and registers fine either way, and only actually
    *constructing* the chroma backend without the package raises (with the pip
    package name in the message, not an import traceback from three frames deep).
    """
    import codeforge.vector.sqlite_hybrid  # noqa: F401 — registers built-ins
    import codeforge.vector.sqlite_vector  # noqa: F401
    import codeforge.vector.chroma         # noqa: F401
    name = settings.vector_backend
    if name not in _VSTORES:
        raise ValueError(f"Unknown vector backend '{name}'. Registered: {list(_VSTORES)}")
    return _VSTORES[name](settings=settings, db=db)
