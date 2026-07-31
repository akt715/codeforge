"""Hybrid vector store: sqlite-vec KNN, FTS5 BM25, RRF fusion, degradation.

The store's whole value is that it keeps working when its optional pieces are
missing, so most of these tests are about the fallback paths rather than the
happy path — a silent regression there turns "accurate retrieval" into "dense
retrieval that nobody noticed stopped being hybrid".
"""

from __future__ import annotations

import sqlite3

import pytest

from codeforge.db import Database
from codeforge.vector.embeddings import LocalHashEmbedder
from codeforge.vector.sqlite_hybrid import (RRF_K, SqliteHybridVectorStore,
                                            build_fts_query,
                                            reciprocal_rank_fusion)

DOCS = {
    "d1": "Attention computes a scaled dot product between queries and keys.",
    "d2": "Backpropagation applies the chain rule to compute gradients.",
    "d3": "Tokenizers split text into subword units with byte pair encoding.",
    "d4": "The learning rate schedule warms up and then decays on a cosine curve.",
    "d5": "scaled_dot_product_attention is the fused kernel PyTorch 2.x provides.",
}


@pytest.fixture
def store(tmp_path):
    return SqliteHybridVectorStore(db=Database(tmp_path / "v.db"))


@pytest.fixture
def embedder():
    return LocalHashEmbedder(dim=64)


def _seed(store, embedder, repo="kb:org", docs=None):
    docs = docs or DOCS
    items = [(k, v, embedder.embed([v])[0]) for k, v in docs.items()]
    store.upsert(repo, items)
    return items


# ---------------- FTS query building ---------------------------------------
def test_build_fts_query_quotes_terms_and_expands_identifiers():
    q = build_fts_query("How does scaled_dot_product_attention work?")
    assert '"scaled_dot_product_attention"' in q
    assert '"scaled"' in q and '"product"' in q     # sub-token expansion
    assert " OR " in q                              # OR, never AND
    assert "how" not in q.lower().replace('"how', "")   # stop words dropped


def test_build_fts_query_neutralises_fts5_syntax():
    """Unquoted user text is an FTS5 injection: a stray quote or a bare NEAR
    raises instead of returning results, which silently disables the whole
    lexical leg."""
    for hostile in ['what is "self-attention" NOT AND OR NEAR?',
                    "it's a * wildcard: column:value",
                    '""""', "-- comment", "a AND (b OR c)"]:
        q = build_fts_query(hostile)
        if not q:
            continue
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(text)")
        conn.execute("INSERT INTO t VALUES ('some indexed text')")
        conn.execute("SELECT * FROM t WHERE t MATCH ?", (q,)).fetchall()  # must not raise


def test_build_fts_query_empty_for_stopwords_only():
    assert build_fts_query("what is the of and to") == ""
    assert build_fts_query("") == ""


# ---------------- RRF -------------------------------------------------------
def test_rrf_rewards_agreement_between_legs():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "z"]])
    # 'a' is 1st and 2nd; 'c' is 3rd and 1st; agreement beats a single top rank
    assert fused["a"] > fused["b"]
    assert fused["c"] > fused["b"]
    assert set(fused) == {"a", "b", "c", "z"}


def test_rrf_is_scale_free():
    """RRF must depend only on ranks. If it ever starts reading raw scores it
    becomes sensitive to BM25's unbounded, corpus-dependent scale."""
    fused = reciprocal_rank_fusion([["x"]])
    assert fused["x"] == pytest.approx(1 / (RRF_K + 1))


def test_rrf_weights_bias_a_leg():
    even = reciprocal_rank_fusion([["a"], ["b"]])
    biased = reciprocal_rank_fusion([["a"], ["b"]], weights=[3.0, 1.0])
    assert even["a"] == pytest.approx(even["b"])
    assert biased["a"] > biased["b"]


# ---------------- retrieval -------------------------------------------------
def test_hybrid_finds_exact_identifier_that_dense_alone_ranks_lower(store, embedder):
    _seed(store, embedder)
    query = "scaled_dot_product_attention fused kernel"
    hits = store.hybrid_query("kb:org", embedder.embed([query])[0], query, k=3)
    assert hits[0].node_id == "d5"
    assert hits[0].matched == "both"
    assert hits[0].dense_rank and hits[0].lexical_rank


def test_hybrid_provenance_is_populated(store, embedder):
    _seed(store, embedder)
    q = "chain rule gradients"
    for hit in store.hybrid_query("kb:org", embedder.embed([q])[0], q, k=5):
        assert hit.matched in ("dense", "lexical", "both")
        if hit.matched == "both":
            assert hit.dense_rank > 0 and hit.lexical_rank > 0


def test_hybrid_falls_back_to_dense_when_query_has_no_keywords(store, embedder):
    _seed(store, embedder)
    hits = store.hybrid_query("kb:org", embedder.embed(["the of and"])[0], "the of and", k=3)
    assert hits and all(h.matched == "dense" for h in hits)


def test_dense_query_still_works_and_is_ordered(store, embedder):
    _seed(store, embedder)
    hits = store.query("kb:org", embedder.embed(["byte pair encoding"])[0], k=3)
    assert hits[0].node_id == "d3"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_partitions_are_isolated(store, embedder):
    _seed(store, embedder, repo="kb:org")
    _seed(store, embedder, repo="kb:team", docs={"t1": "Team-only note about deploys."})
    assert store.count("kb:org") == len(DOCS)
    assert store.count("kb:team") == 1
    hits = store.hybrid_query("kb:team", embedder.embed(["deploys"])[0], "deploys", k=5)
    assert {h.node_id for h in hits} == {"t1"}


def test_empty_index_returns_nothing(store, embedder):
    assert store.query("kb:org", embedder.embed(["anything"])[0], k=5) == []
    assert store.hybrid_query("kb:org", embedder.embed(["x"])[0], "x", k=5) == []


# ---------------- writes ----------------------------------------------------
def test_upsert_is_idempotent_and_updates_text(store, embedder):
    _seed(store, embedder)
    _seed(store, embedder)
    assert store.count("kb:org") == len(DOCS)

    new_text = "Attention now mentions rotary positional embeddings instead."
    store.upsert("kb:org", [("d1", new_text, embedder.embed([new_text])[0])])
    assert store.count("kb:org") == len(DOCS)
    hits = store.hybrid_query("kb:org", embedder.embed(["rotary"])[0], "rotary", k=1)
    assert hits and hits[0].node_id == "d1" and "rotary" in hits[0].text


def test_delete_removes_from_both_legs(store, embedder):
    _seed(store, embedder)
    store.delete("kb:org", ["d5"])
    assert store.count("kb:org") == len(DOCS) - 1
    q = "scaled_dot_product_attention"
    ids = {h.node_id for h in store.hybrid_query("kb:org", embedder.embed([q])[0], q, k=10)}
    assert "d5" not in ids


def test_delete_repo_and_prefix(store, embedder):
    _seed(store, embedder)
    store.upsert("kb:org", [("doc9#c0", "prefixed chunk", embedder.embed(["p"])[0])])
    store.delete_by_path_prefix("kb:org", "doc9#")
    assert store.count("kb:org") == len(DOCS)
    store.delete_repo("kb:org")
    assert store.count("kb:org") == 0


# ---------------- persistence & threading ----------------------------------
def test_ann_dimension_survives_a_restart(tmp_path, embedder):
    """A fresh process over an existing index must still use the ANN table.
    Otherwise every query silently brute-forces until the next write."""
    path = tmp_path / "v.db"
    first = SqliteHybridVectorStore(db=Database(path))
    _seed(first, embedder)
    if not first.vec_enabled:
        pytest.skip("sqlite-vec not installed")
    assert first._vec_dim == 64

    second = SqliteHybridVectorStore(db=Database(path))
    assert second._vec_dim == 64
    assert second.status["dense"] == "sqlite-vec ANN"
    q = "chain rule"
    assert second.hybrid_query("kb:org", embedder.embed([q])[0], q, k=2)


def test_queries_work_from_a_worker_thread(store, embedder):
    """`Database` is one connection per thread and a loaded SQLite extension is
    per-connection, so the ANN table is invisible to a thread that never loaded
    it."""
    import threading
    _seed(store, embedder)
    out: list = []
    err: list = []

    def work():
        try:
            q = "byte pair encoding"
            out.append([h.node_id for h in
                        store.hybrid_query("kb:org", embedder.embed([q])[0], q, k=2)])
        except Exception as exc:                      # noqa: BLE001
            err.append(exc)

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert not err, f"worker thread failed: {err}"
    assert out and "d3" in out[0]


# ---------------- rebuild / upgrade path -----------------------------------
def test_reindex_backfills_both_indexes(store, embedder):
    """The upgrade path for an install that already has vectors but no BM25
    rows — without it the lexical leg returns nothing until every document is
    re-ingested."""
    _seed(store, embedder)
    store.db.execute("DELETE FROM embeddings_fts")
    q = "byte pair encoding"
    before = store._lexical("kb:org", q, 5)
    assert before == []

    assert store.reindex_fts() == len(DOCS)
    assert store._lexical("kb:org", q, 5)

    if store.vec_enabled:
        assert store.reindex_vectors() == len(DOCS)


# ---------------- degradation ----------------------------------------------
def test_dense_falls_back_to_bruteforce_when_ann_unavailable(store, embedder):
    """Correctness must not depend on sqlite-vec — only speed."""
    _seed(store, embedder)
    q = "byte pair encoding"
    qvec = embedder.embed([q])[0]
    exact = store._dense_bruteforce("kb:org", qvec, 3)
    store.vec_enabled = False
    store.status["dense"] = "brute-force cosine"
    fallback = store.query("kb:org", qvec, k=3)
    assert [h.node_id for h in fallback] == [h.node_id for h in exact]


def test_store_behaves_as_dense_only_without_fts(store, embedder):
    _seed(store, embedder)
    store.fts_enabled = False
    q = "scaled_dot_product_attention"
    hits = store.hybrid_query("kb:org", embedder.embed([q])[0], q, k=3)
    assert hits and all(h.matched == "dense" for h in hits)
    assert store.reindex_fts() == 0


def test_status_reports_the_active_strategy(store):
    assert set(store.status) == {"dense", "lexical", "fusion"}
    assert store.supports_hybrid is True


# ---------------- mixed embedding spaces -----------------------------------
def test_changing_embedding_model_rebuilds_the_ann_index(tmp_path):
    """A vec0 table is dimension-typed at creation and `CREATE TABLE IF NOT
    EXISTS` will not re-type one, so switching model has to drop it. Recording
    the new width over a table that is still the old one is worse than either:
    every query then takes the ANN path and fails on the mismatch."""
    store = SqliteHybridVectorStore(db=Database(tmp_path / "v.db"))
    if not store.vec_enabled:
        pytest.skip("sqlite-vec not installed")

    _seed(store, LocalHashEmbedder(dim=64))
    assert store._vec_dim == 64

    wide = LocalHashEmbedder(dim=128)
    store.upsert("kb:org", [(k, v, wide.embed([v])[0]) for k, v in DOCS.items()])

    assert store._vec_dim == 128
    assert store._declared_vec_dim(store._conn()) == 128
    q = "chain rule"
    hits = store.query("kb:org", wide.embed([q])[0], k=2)
    assert hits and hits[0].node_id in DOCS


def test_reindex_builds_for_the_requested_space_and_reports_the_rest(tmp_path):
    """One ANN table holds one embedding space, so on a mixed index some rows
    are always excluded — and which ones is a correctness decision. The caller's
    dimension wins even when it is the smaller group, because it is the space
    queries actually arrive in."""
    store = SqliteHybridVectorStore(db=Database(tmp_path / "v.db"))
    if not store.vec_enabled:
        pytest.skip("sqlite-vec not installed")

    old = LocalHashEmbedder(dim=64)
    store.upsert("repo:legacy", [(f"old{i}", t, old.embed([t])[0])
                                 for i, t in enumerate(DOCS.values())])
    new = LocalHashEmbedder(dim=128)
    store.upsert("kb:org", [("new1", "Iceberg tables", new.embed(["Iceberg tables"])[0])])

    assert store.dimensions() == {64: len(DOCS), 128: 1}

    # The 64-dim rows are the majority; the active model's 128 still wins.
    assert store.reindex_vectors(dim=128) == 1
    assert store._declared_vec_dim(store._conn()) == 128

    hits = store.query("kb:org", new.embed(["Iceberg tables"])[0], k=3)
    assert [h.node_id for h in hits] == ["new1"]


def test_a_partition_in_a_stale_space_answers_nothing_and_says_so(tmp_path, caplog):
    """Silence is the failure mode that matters here: under hybrid fusion the
    BM25 leg keeps answering, so a stale partition looks like working search
    that has quietly gone keyword-only."""
    store = SqliteHybridVectorStore(db=Database(tmp_path / "v.db"))
    _seed(store, LocalHashEmbedder(dim=64), repo="repo:legacy")

    import logging
    with caplog.at_level(logging.WARNING, logger="codeforge.vector.hybrid"):
        hits = store.query("repo:legacy", LocalHashEmbedder(dim=128).embed(["gradients"])[0], k=3)

    assert hits == []
    assert "another dimension" in caplog.text
    assert str(len(DOCS)) in caplog.text

    # Logged once per partition, not once per query.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="codeforge.vector.hybrid"):
        store.query("repo:legacy", LocalHashEmbedder(dim=128).embed(["gradients"])[0], k=3)
    assert "another dimension" not in caplog.text
