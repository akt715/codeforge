"""Embedding + vector-store contracts, with plugin registries."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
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


class VectorStore(ABC):
    #: True when the backend implements a real lexical+dense fusion in
    #: `hybrid_query`. Callers use it to decide whether to bother passing query
    #: text, and to report the active strategy.
    supports_hybrid: bool = False

    @abstractmethod
    def upsert(self, repo_id: str, items: list[tuple[str, str, list[float]]]) -> None:
        """items: (node_id, text, vector)"""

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
    import codeforge.vector.sqlite_hybrid  # noqa: F401 — registers built-ins
    import codeforge.vector.sqlite_vector  # noqa: F401
    name = settings.vector_backend
    if name not in _VSTORES:
        raise ValueError(f"Unknown vector backend '{name}'. Registered: {list(_VSTORES)}")
    return _VSTORES[name](settings=settings, db=db)
