"""Embedding + vector-store contracts, with plugin registries."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable


class EmbeddingModel(ABC):
    name: str = "base"
    dim: int = 0

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class VectorHit:
    node_id: str
    score: float
    text: str


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, repo_id: str, items: list[tuple[str, str, list[float]]]) -> None:
        """items: (node_id, text, vector)"""

    @abstractmethod
    def query(self, repo_id: str, vector: list[float], k: int = 10) -> list[VectorHit]: ...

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
    import codeforge.vector.sqlite_vector  # noqa: F401 — registers built-ins
    name = settings.vector_backend
    if name not in _VSTORES:
        raise ValueError(f"Unknown vector backend '{name}'. Registered: {list(_VSTORES)}")
    return _VSTORES[name](settings=settings, db=db)
