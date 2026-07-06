"""Document-store and cache contracts, with plugin registries.

These are the storage kinds behind the *purpose* map (see router.py): prompt
libraries, agent memory, knowledge stores, and audit trails are collections of
JSON documents; caches are TTL'd key/value pairs. SQLite/in-memory built-ins
keep the platform zero-dependency; register Postgres/Mongo/Redis the same way
graph and vector backends are registered.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable


class DocumentStore(ABC):
    """Collections of JSON documents, namespaced by the purpose that owns the
    store — two purposes on the same backend never see each other's data."""

    name: str = "base"

    @abstractmethod
    def put(self, collection: str, doc_id: str, doc: dict[str, Any]) -> dict[str, Any]:
        """Insert or replace; returns the stored document (with id/timestamps)."""

    @abstractmethod
    def get(self, collection: str, doc_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def find(self, collection: str, filters: dict[str, Any] | None = None,
             limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """Equality filters on top-level document fields, newest first."""

    @abstractmethod
    def delete(self, collection: str, doc_id: str) -> bool: ...

    @abstractmethod
    def count(self, collection: str) -> int: ...


class CacheStore(ABC):
    name: str = "base"

    @abstractmethod
    def get(self, key: str) -> Any | None: ...

    @abstractmethod
    def set(self, key: str, value: Any, ttl_seconds: float | None = None) -> None: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def clear(self) -> None: ...


_DOC_STORES: dict[str, Callable[..., DocumentStore]] = {}
_CACHES: dict[str, Callable[..., CacheStore]] = {}


def register_document_store(name: str):
    def deco(factory):
        _DOC_STORES[name] = factory
        return factory
    return deco


def register_cache(name: str):
    def deco(factory):
        _CACHES[name] = factory
        return factory
    return deco


def _load_builtins() -> None:
    import codeforge.storage.cache        # noqa: F401
    import codeforge.storage.sqlite_docs  # noqa: F401


def create_document_store(settings, purpose: str, backend: str | None = None,
                          db=None) -> DocumentStore:
    _load_builtins()
    name = backend or settings.document_backend
    if name not in _DOC_STORES:
        raise ValueError(f"Unknown document backend '{name}'. Registered: {list(_DOC_STORES)}")
    return _DOC_STORES[name](settings=settings, purpose=purpose, db=db)


def create_cache(settings, backend: str | None = None, db=None) -> CacheStore:
    _load_builtins()
    name = backend or settings.cache_backend
    if name not in _CACHES:
        raise ValueError(f"Unknown cache backend '{name}'. Registered: {list(_CACHES)}")
    return _CACHES[name](settings=settings, db=db)
