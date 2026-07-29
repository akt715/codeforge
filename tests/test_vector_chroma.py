"""ChromaDB vector store adapter.

Two groups of tests:

1. Tests that must pass with or without `chromadb` installed — the "clear
   error when the optional dependency is missing" contract. These simulate
   absence via `builtins.__import__` so they are meaningful in *either*
   environment, rather than only running in whichever one the CI box happens
   to have.
2. Behavioural tests against a real (in-memory) chromadb client — the same
   upsert/query/delete/count/metadata-round-trip contract
   `tests/test_hybrid_vector.py` and the sqlite store exercise, so the three
   backends are provably interchangeable from a caller's point of view. These
   are skipped cleanly (`pytest.importorskip`) when chromadb is not installed,
   per this project's rule that the suite never depends on an optional extra.
"""

from __future__ import annotations

import builtins

import pytest

from codeforge.vector.base import VectorHit
from codeforge.vector.chroma import (ChromaUnavailable, ChromaVectorStore,
                                     _collection_name, _metadata_from_chroma,
                                     _metadata_to_chroma)
from codeforge.vector.embeddings import LocalHashEmbedder

DOCS = {
    "d1": "Attention computes a scaled dot product between queries and keys.",
    "d2": "Backpropagation applies the chain rule to compute gradients.",
    "d3": "Tokenizers split text into subword units with byte pair encoding.",
}


# ---------------------------------------------------------------------------
# missing-dependency contract — no importorskip, must pass either way
# ---------------------------------------------------------------------------
def test_missing_chromadb_raises_error_naming_the_pip_package(monkeypatch):
    """Simulates `chromadb` being absent regardless of what is actually
    installed in this environment, by intercepting the `import chromadb`
    statement inside `_build_client`. This is what a user sees if they pick
    `vector_backend=chroma` without `pip install codeforge[chroma]`."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "chromadb":
            raise ImportError("No module named 'chromadb'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ChromaUnavailable) as exc_info:
        ChromaVectorStore(settings=None)
    msg = str(exc_info.value)
    assert "chromadb" in msg
    assert "pip install" in msg


def test_chroma_module_imports_without_chromadb_installed():
    """The module itself (registration, name-mapping helpers, the exception
    class) must be importable even when chromadb is not installed — only
    *constructing* the store requires the package. This is what lets
    `create_vector_store` register `chroma` unconditionally at import time."""
    import codeforge.vector.chroma  # noqa: F401 — already imported above; re-import is the assertion
    assert _collection_name("kb:org") == "kb_org"


# ---------------------------------------------------------------------------
# collection-name mapping
# ---------------------------------------------------------------------------
def test_collection_name_sanitizes_disallowed_characters():
    assert _collection_name("kb:org") == "kb_org"
    assert _collection_name("src:12345") == "src_12345"


def test_collection_name_is_legal_and_deterministic():
    for repo_id in ("kb:org", "kb:personal", "a", "x" * 100, "::::"):
        name = _collection_name(repo_id)
        assert 3 <= len(name) <= 63
        assert name[0].isalnum() and name[-1].isalnum()
        assert all(c.isalnum() or c in "_-" for c in name)
        assert name == _collection_name(repo_id)  # deterministic


def test_collection_name_avoids_collisions_after_truncation():
    a = "kb:" + "x" * 100 + "AAAA"
    b = "kb:" + "x" * 100 + "BBBB"
    assert _collection_name(a) != _collection_name(b)


# ---------------------------------------------------------------------------
# metadata (de)serialization helpers
# ---------------------------------------------------------------------------
def test_metadata_round_trips_through_chroma_safe_encoding():
    meta = {"chunk_id": "c1#0", "page_id": "p1", "source_id": "src1",
            "source_url": "https://example.com/a", "heading_path": ["Intro", "Setup"],
            "section": "Intro > Setup", "tokens": 128}
    encoded = _metadata_to_chroma(meta)
    # Chroma only accepts scalar metadata values.
    assert all(isinstance(v, (str, int, float, bool)) for v in encoded.values())
    decoded = _metadata_from_chroma(encoded)
    assert decoded == meta


def test_metadata_drops_none_values_instead_of_sending_them():
    encoded = _metadata_to_chroma({"chunk_id": "c1", "source_url": None})
    assert "source_url" not in encoded
    assert encoded["chunk_id"] == "c1"


def test_metadata_from_chroma_ignores_dim_bookkeeping_key():
    from codeforge.vector.chroma import _DIM_METADATA_KEY
    decoded = _metadata_from_chroma({_DIM_METADATA_KEY: 32, "chunk_id": "c1"})
    assert _DIM_METADATA_KEY not in decoded
    assert decoded == {"chunk_id": "c1"}


# ---------------------------------------------------------------------------
# behavioural tests against a real (in-memory) client
# ---------------------------------------------------------------------------
@pytest.fixture
def chroma_client():
    """A genuinely isolated in-memory client per test.

    `chromadb.EphemeralClient()` (and even plain `Client()`) shares its
    backing store across separate instances within one process by default —
    two "different" ephemeral clients created back-to-back can see each
    other's collections, which silently leaks state between tests that
    otherwise look independent. `allow_reset=True` + an explicit `.reset()`
    gives each test a real clean slate.
    """
    chromadb = pytest.importorskip("chromadb")
    from chromadb.config import Settings as ChromaSettings

    client = chromadb.EphemeralClient(settings=ChromaSettings(allow_reset=True))
    client.reset()
    return client


@pytest.fixture
def store(chroma_client):
    return ChromaVectorStore(client=chroma_client)


@pytest.fixture
def embedder():
    return LocalHashEmbedder(dim=32)


def _seed(store, embedder, repo="kb:org", docs=None, with_metadata=False):
    docs = docs or DOCS
    items = []
    for i, (k, v) in enumerate(docs.items()):
        vec = embedder.embed([v])[0]
        if with_metadata:
            meta = {"chunk_id": k, "page_id": f"page-{i}", "source_id": "src-1",
                    "source_url": f"https://example.com/{k}",
                    "heading_path": ["Doc", k], "section": f"Doc > {k}",
                    "tokens": len(v.split())}
            items.append((k, v, vec, meta))
        else:
            items.append((k, v, vec))
    store.upsert(repo, items)
    return items


def test_store_implements_the_vector_store_contract(store):
    from codeforge.vector.base import VectorStore
    assert isinstance(store, VectorStore)
    assert store.supports_hybrid is False
    assert store.status["fusion"] == "dense-only"


def test_upsert_and_query_roundtrip(store, embedder):
    _seed(store, embedder)
    hits = store.query("kb:org", embedder.embed(["byte pair encoding"])[0], k=3)
    assert hits
    assert isinstance(hits[0], VectorHit)
    assert hits[0].node_id == "d3"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_upsert_is_idempotent_and_updates_text(store, embedder):
    _seed(store, embedder)
    assert store.count("kb:org") == len(DOCS)
    _seed(store, embedder)
    assert store.count("kb:org") == len(DOCS)  # re-upsert, not duplicate

    new_text = "Attention now mentions rotary positional embeddings instead."
    store.upsert("kb:org", [("d1", new_text, embedder.embed([new_text])[0])])
    assert store.count("kb:org") == len(DOCS)
    hits = store.query("kb:org", embedder.embed(["rotary"])[0], k=1)
    assert hits and hits[0].node_id == "d1" and "rotary" in hits[0].text


def test_delete_removes_items(store, embedder):
    _seed(store, embedder)
    store.delete("kb:org", ["d1"])
    assert store.count("kb:org") == len(DOCS) - 1
    ids = {h.node_id for h in store.query("kb:org", embedder.embed(["attention"])[0], k=10)}
    assert "d1" not in ids


def test_delete_repo_clears_the_collection(store, embedder):
    _seed(store, embedder)
    store.delete_repo("kb:org")
    assert store.count("kb:org") == 0
    assert store.query("kb:org", embedder.embed(["anything"])[0], k=5) == []


def test_delete_repo_on_nonexistent_repo_is_a_noop(store):
    store.delete_repo("kb:never-created")  # must not raise


def test_partitions_are_isolated(store, embedder):
    _seed(store, embedder, repo="kb:org")
    _seed(store, embedder, repo="kb:team", docs={"t1": "Team-only note about deploys."})
    assert store.count("kb:org") == len(DOCS)
    assert store.count("kb:team") == 1
    hits = store.query("kb:team", embedder.embed(["deploys"])[0], k=5)
    assert {h.node_id for h in hits} == {"t1"}


def test_empty_index_returns_nothing(store, embedder):
    assert store.query("kb:org", embedder.embed(["anything"])[0], k=5) == []
    assert store.count("kb:org") == 0


def test_hybrid_query_falls_back_to_dense_only(store, embedder):
    """No lexical leg — `hybrid_query` (inherited from the base class default)
    must behave exactly like `query`, and callers can tell from `matched`."""
    _seed(store, embedder)
    q = "byte pair encoding"
    qvec = embedder.embed([q])[0]
    dense = store.query("kb:org", qvec, k=3)
    hybrid = store.hybrid_query("kb:org", qvec, text=q, k=3)
    assert [h.node_id for h in dense] == [h.node_id for h in hybrid]


# ---------------------------------------------------------------------------
# metadata round trip, including the new fields (chunk id, page id, source id,
# source url, heading path/section, token count)
# ---------------------------------------------------------------------------
def test_upsert_without_metadata_still_works(store, embedder):
    """The 3-tuple shape every existing caller uses today must keep working
    unchanged — metadata is additive, not required."""
    _seed(store, embedder, with_metadata=False)
    hits = store.query("kb:org", embedder.embed(["gradients"])[0], k=1)
    assert hits and hits[0].metadata == {}


def test_metadata_round_trips_on_query(store, embedder):
    _seed(store, embedder, with_metadata=True)
    hits = store.query("kb:org", embedder.embed(["byte pair encoding"])[0], k=1)
    assert hits
    meta = hits[0].metadata
    assert meta["chunk_id"] == "d3"
    assert meta["source_id"] == "src-1"
    assert meta["source_url"] == "https://example.com/d3"
    assert meta["heading_path"] == ["Doc", "d3"]  # list, not a JSON string
    assert meta["section"] == "Doc > d3"
    assert isinstance(meta["tokens"], int)


# ---------------------------------------------------------------------------
# dimension mismatch — must fail loudly, not corrupt the index silently
# ---------------------------------------------------------------------------
def test_mixed_dimensions_in_one_batch_raises(store):
    with pytest.raises(ValueError, match="dimension"):
        store.upsert("kb:org", [
            ("a", "text a", [0.1, 0.2, 0.3]),
            ("b", "text b", [0.1, 0.2]),
        ])


def test_dimension_change_across_upserts_raises(store):
    store.upsert("kb:org", [("a", "text a", [0.1] * 8)])
    with pytest.raises(ValueError, match="dimension mismatch"):
        store.upsert("kb:org", [("b", "text b", [0.1] * 16)])


def test_dimension_mismatch_error_names_both_widths(store):
    store.upsert("kb:org", [("a", "text a", [0.1] * 8)])
    with pytest.raises(ValueError) as exc_info:
        store.upsert("kb:org", [("b", "text b", [0.1] * 16)])
    msg = str(exc_info.value)
    assert "8" in msg and "16" in msg


def test_different_repos_may_use_different_dimensions(store):
    """The dimension constraint is per-collection (per repo_id), not global —
    two knowledge scopes can legitimately run different embedding configs."""
    store.upsert("kb:org", [("a", "text a", [0.1] * 8)])
    store.upsert("kb:team", [("b", "text b", [0.1] * 16)])  # must not raise
    assert store.count("kb:org") == 1
    assert store.count("kb:team") == 1
