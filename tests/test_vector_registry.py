"""Vector-backend registry: name -> factory, not an if/elif chain.

Adding a new backend (this CHUNK adds `chroma`; Qdrant/pgvector/etc. later)
should only ever require writing the class, decorating it with
`@register_vector_store("name")`, and adding one lazy import to
`create_vector_store`. These tests pin that contract down: every built-in name
resolves to its class, an unknown name fails with a helpful (not cryptic)
message, and a name registered by a throwaway class at test time is picked up
identically to a real backend — proving the registry has no hardcoded list of
"real" backends anywhere.
"""

from __future__ import annotations

import pytest

from codeforge.config import BACKEND_CHOICES, Settings
from codeforge.vector.base import (VectorStore, create_vector_store,
                                   register_vector_store)
from codeforge.vector.sqlite_hybrid import SqliteHybridVectorStore
from codeforge.vector.sqlite_vector import SqliteVectorStore


def _settings(tmp_path, **kw):
    return Settings(_env_file=None, data_dir=tmp_path / "data", **kw)


def test_registry_resolves_sqlite_backend(tmp_path):
    store = create_vector_store(_settings(tmp_path, vector_backend="sqlite"))
    assert isinstance(store, SqliteVectorStore)


def test_registry_resolves_sqlite_hybrid_backend(tmp_path):
    store = create_vector_store(_settings(tmp_path, vector_backend="sqlite-hybrid"))
    assert isinstance(store, SqliteHybridVectorStore)


def test_unknown_backend_raises_helpful_error(tmp_path):
    with pytest.raises(ValueError) as exc_info:
        create_vector_store(_settings(tmp_path, vector_backend="does-not-exist"))
    msg = str(exc_info.value)
    assert "does-not-exist" in msg
    # The registered-names list is what makes this "helpful" rather than a
    # bare KeyError — it tells the caller what they could have typed instead.
    assert "sqlite" in msg and "sqlite-hybrid" in msg and "chroma" in msg


def test_chroma_backend_choice_is_registered():
    """`chroma` must appear in the settings-UI dropdown choices — it is an
    implemented backend, not a placeholder name."""
    assert "chroma" in BACKEND_CHOICES["vector_backend"]


def test_chroma_name_is_registered_not_unknown(tmp_path):
    """Requesting 'chroma' must fail (if at all) because chromadb is not
    installed — never because the name is unregistered. Distinguishing these
    is the whole point of a registry: a missing optional dependency and a
    typo'd backend name are different problems with different fixes, and a
    caller needs a different error for each."""
    try:
        create_vector_store(_settings(tmp_path, vector_backend="chroma"))
    except ValueError as exc:
        pytest.fail(f"'chroma' must be a registered name; got 'unknown backend' "
                    f"style error instead: {exc}")
    except ImportError:
        pass  # chromadb not installed in this environment — expected, not a registry failure


def test_register_vector_store_decorator_extends_the_registry(tmp_path):
    """A third-party (or future built-in, e.g. Qdrant) backend registers
    itself purely by decorating a class — nothing in this module's selection
    logic needs to change to pick it up."""

    @register_vector_store("test-throwaway-backend")
    class _Throwaway(VectorStore):
        def __init__(self, settings=None, db=None):
            self.built = True

        def upsert(self, repo_id, items):
            pass

        def query(self, repo_id, vector, k=10):
            return []

        def delete(self, repo_id, node_ids):
            pass

        def delete_repo(self, repo_id):
            pass

        def count(self, repo_id):
            return 0

    store = create_vector_store(_settings(tmp_path, vector_backend="test-throwaway-backend"))
    assert isinstance(store, _Throwaway)
    assert store.built is True
