"""Hybrid vector store: sqlite-vec KNN + FTS5 BM25, fused with RRF.

Why hybrid rather than a bigger embedding model. Dense retrieval fails in one
specific, predictable way: it cannot reliably match a *rare literal* — an exact
identifier (`scaled_dot_product_attention`), a filename, an error string, a
lesson number. Everything gets mapped into a smooth semantic space, so "phase
07 lesson 03" lands near every other phase-and-lesson reference. BM25 has the
mirror-image weakness: it nails literals and misses paraphrases entirely.
Running both and fusing the rankings is what makes retrieval robust to *both*
query shapes, and it is the single largest accuracy gain available after using
a real embedding model at all. Anthropic measured a 49% drop in top-20 failure
rate from adding the lexical leg to contextual embeddings, and 67% once a
reranker sits on top.

Why Reciprocal Rank Fusion rather than a weighted score blend. Cosine
similarity and BM25 are on incomparable scales — BM25 is unbounded and
corpus-dependent, cosine is [-1, 1] — so any fixed weighted sum silently
changes behaviour as the corpus grows. RRF ignores magnitudes and uses only
*ranks*: `1/(k + rank)`, summed across legs. It needs no calibration, cannot be
destabilised by an outlier score, and rewards documents that both legs agree
on. `k=60` is the standard constant from the original paper.

Everything lives in the same SQLite file as the rest of the lightweight stack,
so this stays a zero-infrastructure deployment: no server, no separate process.

Degradation is deliberate and layered, because an accuracy feature that turns
into a hard startup dependency is a worse trade than a slightly slower one:

* no `sqlite_vec` module, or a SQLite build without `enable_load_extension`
  → dense leg falls back to the brute-force scan (exact, just O(n));
* no FTS5 compiled in → lexical leg is skipped and this behaves as a dense store.

Both fallbacks are reported on `self.status` and logged once at startup.
"""

from __future__ import annotations

import array
import json
import logging
import re
import sqlite3
import struct
import threading

from codeforge.db import Database
from codeforge.vector.base import (VectorHit, VectorStore,
                                   normalize_upsert_items, parse_metadata_json,
                                   register_vector_store)

log = logging.getLogger("codeforge.vector.hybrid")

VEC_DIM_KEY = "vector_index_dim"    # kv_settings key: dim the ANN index was built for
RRF_K = 60          # the canonical constant; larger = flatter rank weighting
CANDIDATE_MULTIPLIER = 5    # over-fetch depth per leg before fusing
MIN_CANDIDATES = 30
MAX_INDEXED_CHARS = 8000    # cap on stored/indexed text per chunk

BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    node_id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    text TEXT NOT NULL,
    vector BLOB NOT NULL,
    dim INTEGER NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_emb_repo ON embeddings(repo_id);
"""

# `metadata` was added after this table's original CREATE TABLE shipped, so
# `CREATE TABLE IF NOT EXISTS` above only guards fresh installs — an existing
# DB file needs the column added explicitly. Same idiom as `db.py`'s
# `_ADDED_COLUMNS`: try the ALTER, swallow "duplicate column" once it exists.
_ADDED_COLUMNS = [("embeddings", "metadata", "TEXT NOT NULL DEFAULT '{}'")]

# `content=''` would save space but makes BM25 snippets unavailable; we keep the
# text so the lexical leg can return hit text without a join back to embeddings.
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS embeddings_fts USING fts5(
    node_id UNINDEXED,
    repo_id UNINDEXED,
    text,
    tokenize = 'porter unicode61 remove_diacritics 2'
);
"""


def _pack(vec: list[float]) -> bytes:
    return array.array("f", vec).tobytes()


def _unpack(blob: bytes) -> array.array:
    a = array.array("f")
    a.frombytes(blob)
    return a


# ---------------------------------------------------------------------------
# FTS5 query building
# ---------------------------------------------------------------------------
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
    "be", "been", "it", "its", "for", "on", "with", "as", "at", "by", "from",
    "that", "this", "these", "those", "what", "which", "who", "how", "why",
    "when", "where", "do", "does", "did", "can", "could", "should", "would",
    "i", "you", "we", "they", "he", "she", "my", "me", "us", "explain", "tell",
    "show", "about", "into", "than", "then", "there", "here", "please",
}


def build_fts_query(text: str, max_terms: int = 24) -> str:
    """Turn free-form text into a safe FTS5 MATCH expression.

    Three things matter here:

    * **Safety.** FTS5 treats `"`, `*`, `:`, `-`, `NEAR`, `AND`/`OR`/`NOT` as
      syntax. User text goes in raw at your peril — one apostrophe and the query
      raises instead of returning results. Every term is quoted.
    * **OR, not AND.** Requiring all terms makes BM25 return nothing for a
      normal sentence-shaped question, which silently reduces the whole system
      back to dense-only. OR + BM25 ranking is what you want: rare terms
      dominate the score naturally via IDF.
    * **Sub-token expansion.** `scaled_dot_product` is one FTS token but a user
      may type `scaled dot product`, so identifier-shaped terms are also
      indexed by their parts.
    """
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _FTS_TOKEN_RE.findall(text or ""):
        tok = raw.strip("._-")
        if not tok or tok.lower() in _STOP or len(tok) < 2:
            continue
        for variant in (tok, *_split_identifier(tok)):
            low = variant.lower()
            if len(low) < 2 or low in seen or low in _STOP:
                continue
            seen.add(low)
            terms.append(variant.replace('"', ""))
            if len(terms) >= max_terms:
                break
        if len(terms) >= max_terms:
            break
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms)


def _split_identifier(token: str) -> list[str]:
    """snake_case / camelCase / dotted.path → parts (only if it splits)."""
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+",
                       token.replace("_", " ").replace(".", " ").replace("-", " "))
    return [p for p in parts if len(p) > 2] if len(parts) > 1 else []


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------
def reciprocal_rank_fusion(
        ranked_lists: list[list[str]], weights: list[float] | None = None,
        k: int = RRF_K) -> dict[str, float]:
    """Fuse ranked id lists into {id: score}. Rank-only, scale-free.

    `weights` biases a leg without reintroducing score-scale sensitivity — it
    scales that leg's rank contribution, not its raw scores.
    """
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[str, float] = {}
    for lst, w in zip(ranked_lists, weights):
        for rank, node_id in enumerate(lst, start=1):
            fused[node_id] = fused.get(node_id, 0.0) + w / (k + rank)
    return fused


@register_vector_store("sqlite-hybrid")
class SqliteHybridVectorStore(VectorStore):
    """Dense KNN + BM25 in one SQLite file, fused with RRF."""

    supports_hybrid = True

    def __init__(self, settings=None, db: Database | None = None):
        self.db = db or Database(settings.db_path if settings else ":memory:")
        self._tl = threading.local()
        self._vec_dim: int | None = None
        self.rrf_k = int(getattr(settings, "hybrid_rrf_k", RRF_K) or RRF_K) if settings else RRF_K
        self.dense_weight = float(getattr(settings, "hybrid_dense_weight", 1.0) or 1.0) \
            if settings else 1.0
        self.lexical_weight = float(getattr(settings, "hybrid_lexical_weight", 1.0) or 1.0) \
            if settings else 1.0

        conn = self.db.conn()
        conn.executescript(BASE_SCHEMA)
        for table, col, coltype in _ADDED_COLUMNS:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {coltype}")
            except sqlite3.OperationalError:
                pass  # column already exists
        conn.commit()

        self.fts_enabled = self._init_fts()
        self.vec_enabled = self._init_vec()
        self._restore_vec_dim()
        self.status = {"dense": "sqlite-vec ANN" if self.vec_enabled else "brute-force cosine",
                       "lexical": "fts5 bm25" if self.fts_enabled else "disabled",
                       "fusion": "rrf" if self.fts_enabled else "dense-only"}
        log.info("hybrid vector store: dense=%s lexical=%s", self.status["dense"],
                 self.status["lexical"])

    # ---- extension / module bootstrap -------------------------------------
    def _init_fts(self) -> bool:
        try:
            conn = self.db.conn()
            conn.executescript(FTS_SCHEMA)
            conn.commit()
            return True
        except sqlite3.OperationalError as exc:
            log.warning("FTS5 unavailable (%s) — keyword leg disabled, dense-only retrieval", exc)
            return False

    def _init_vec(self) -> bool:
        """Load sqlite-vec and create the vec0 index for our dimension.

        The vec0 table is dimension-typed at creation, so it is created lazily
        on first upsert once we know `dim`. Here we only verify the extension
        loads — on this connection *and* on every future thread-local one,
        which is why `_conn` re-loads it rather than caching a flag.
        """
        try:
            import sqlite_vec  # noqa: F401
        except ImportError:
            log.info("sqlite-vec not installed — dense leg uses the exact brute-force scan "
                     "(fine below ~100k chunks; `pip install sqlite-vec` for ANN)")
            return False
        try:
            self._load_vec(self.db.conn())
        except (AttributeError, sqlite3.OperationalError, sqlite3.NotSupportedError) as exc:
            log.warning("sqlite-vec could not load (%s) — falling back to brute-force cosine", exc)
            return False
        return True

    def _restore_vec_dim(self) -> None:
        """Recover the ANN index's dimension across a restart.

        `_vec_dim` is otherwise only set by `_ensure_vec_table` during an
        upsert, so a freshly started process serving an already-populated index
        would silently answer every query by brute force until the next write.
        The dimension is persisted in `kv_settings` at build time and read back
        here.
        """
        row = self.db.query_one("SELECT value FROM kv_settings WHERE key=?",
                                (VEC_DIM_KEY,))
        if not row:
            return
        try:
            dim = int(row["value"])
        except (TypeError, ValueError):
            return
        if not self.vec_enabled:
            self._vec_dim = None
            return
        try:                              # confirm the table really is there
            self._conn().execute("SELECT node_id FROM embeddings_vec LIMIT 1").fetchone()
            self._vec_dim = dim
        except sqlite3.OperationalError:
            self._vec_dim = None

    @staticmethod
    def _load_vec(conn: sqlite3.Connection) -> None:
        import sqlite_vec
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)

    def _conn(self) -> sqlite3.Connection:
        """Connection with the sqlite-vec extension loaded.

        `Database` hands out one connection per thread and a loaded extension is
        per-connection, so a worker thread that has never loaded sqlite-vec
        would fail on `vec0`. We track readiness in our own thread-local rather
        than on the connection object — `sqlite3.Connection` does not accept
        attribute assignment, and silently swallowing that AttributeError is how
        the ANN index ends up permanently disabled.
        """
        conn = self.db.conn()
        if self.vec_enabled and not getattr(self._tl, "vec_loaded", False):
            try:
                self._load_vec(conn)
                self._tl.vec_loaded = True
            except Exception as exc:                # noqa: BLE001
                log.warning("sqlite-vec load failed on this connection (%s); brute-force", exc)
                self.vec_enabled = False
                self.status["dense"] = "brute-force cosine"
        return conn

    def _ensure_vec_table(self, dim: int) -> bool:
        """Create the vec0 virtual table for `dim` if it does not exist yet."""
        if not self.vec_enabled:
            return False
        conn = self._conn()
        if not self.vec_enabled:
            return False
        try:
            conn.execute(f"""CREATE VIRTUAL TABLE IF NOT EXISTS embeddings_vec USING vec0(
                node_id TEXT PRIMARY KEY,
                repo_id TEXT PARTITION KEY,
                embedding float[{dim}] distance_metric=cosine
            )""")
            conn.execute("INSERT OR REPLACE INTO kv_settings (key, value) VALUES (?,?)",
                         (VEC_DIM_KEY, str(dim)))
            conn.commit()
            self._vec_dim = dim
            return True
        except sqlite3.OperationalError as exc:
            # Almost always a dimension mismatch: the index was built for a
            # different embedding model. Loud, actionable, and non-fatal —
            # brute force still returns correct results.
            log.warning("vec0 table unusable for dim=%d (%s); using brute-force cosine. "
                        "If you changed embedding models, reindex to rebuild the ANN index.",
                        dim, exc)
            self.vec_enabled = False
            self.status["dense"] = "brute-force cosine"
            return False

    # ---- writes -----------------------------------------------------------
    def upsert(self, repo_id: str, items: list) -> None:
        if not items:
            return
        normalized = normalize_upsert_items(items)
        rows = [(nid, repo_id, (text or "")[:MAX_INDEXED_CHARS], _pack(vec), len(vec),
                 json.dumps(meta))
                for nid, text, vec, meta in normalized]
        self.db.executemany(
            """INSERT INTO embeddings (node_id, repo_id, text, vector, dim, metadata)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(node_id) DO UPDATE SET
                 repo_id=excluded.repo_id, text=excluded.text,
                 vector=excluded.vector, dim=excluded.dim, metadata=excluded.metadata""", rows)

        node_ids = [r[0] for r in rows]
        if self.fts_enabled:
            conn = self.db.conn()
            # FTS5 has no upsert: delete then insert.
            conn.executemany("DELETE FROM embeddings_fts WHERE node_id=?",
                             [(nid,) for nid in node_ids])
            conn.executemany(
                "INSERT INTO embeddings_fts (node_id, repo_id, text) VALUES (?,?,?)",
                [(r[0], r[1], r[2]) for r in rows])
            conn.commit()

        dim = len(normalized[0][2])
        if self._ensure_vec_table(dim):
            conn = self._conn()
            try:
                conn.executemany("DELETE FROM embeddings_vec WHERE node_id=?",
                                 [(nid,) for nid in node_ids])
                conn.executemany(
                    "INSERT INTO embeddings_vec (node_id, repo_id, embedding) VALUES (?,?,?)",
                    [(nid, repo_id, struct.pack(f"{len(vec)}f", *vec))
                     for nid, _t, vec, _m in normalized if len(vec) == dim])
                conn.commit()
            except sqlite3.OperationalError as exc:
                log.warning("vec0 write failed (%s); dense leg falls back to brute force", exc)
                self.vec_enabled = False
                self.status["dense"] = "brute-force cosine"

    # ---- reads ------------------------------------------------------------
    def query(self, repo_id: str, vector: list[float], k: int = 10) -> list[VectorHit]:
        """Dense-only KNN (ANN when available, exact scan otherwise)."""
        hits = self._dense(repo_id, vector, k)
        for i, h in enumerate(hits, start=1):
            h.dense_rank, h.matched = i, "dense"
        return hits

    def hybrid_query(self, repo_id: str, vector: list[float], text: str = "",
                     k: int = 10, candidates: int = 0) -> list[VectorHit]:
        """Dense + BM25, fused with RRF. Falls back to dense when either leg
        is unavailable or the query has no usable keyword terms."""
        depth = candidates or max(MIN_CANDIDATES, k * CANDIDATE_MULTIPLIER)
        dense = self._dense(repo_id, vector, depth)
        lexical = self._lexical(repo_id, text, depth) if (text and self.fts_enabled) else []
        if not lexical:
            for i, h in enumerate(dense[:k], start=1):
                h.dense_rank, h.matched = i, "dense"
            return dense[:k]

        dense_ids = [h.node_id for h in dense]
        lex_ids = [h.node_id for h in lexical]
        fused = reciprocal_rank_fusion([dense_ids, lex_ids],
                                       weights=[self.dense_weight, self.lexical_weight],
                                       k=self.rrf_k)
        by_id: dict[str, VectorHit] = {}
        dense_rank = {nid: i for i, nid in enumerate(dense_ids, start=1)}
        lex_rank = {nid: i for i, nid in enumerate(lex_ids, start=1)}
        for h in dense:
            by_id[h.node_id] = h
        for h in lexical:
            existing = by_id.get(h.node_id)
            if existing is None:
                by_id[h.node_id] = h
            else:
                existing.lexical_score = h.lexical_score

        out: list[VectorHit] = []
        for node_id, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]:
            hit = by_id.get(node_id)
            if hit is None:
                continue
            hit.score = score
            hit.dense_rank = dense_rank.get(node_id, 0)
            hit.lexical_rank = lex_rank.get(node_id, 0)
            hit.matched = ("both" if hit.dense_rank and hit.lexical_rank
                           else "dense" if hit.dense_rank else "lexical")
            out.append(hit)
        return out

    def _dense(self, repo_id: str, vector: list[float], k: int) -> list[VectorHit]:
        if not vector:
            return []
        if self.vec_enabled and self._vec_dim == len(vector):
            try:
                conn = self._conn()
                rows = conn.execute(
                    """SELECT v.node_id, v.distance, e.text, e.metadata
                       FROM embeddings_vec v JOIN embeddings e ON e.node_id = v.node_id
                       WHERE v.embedding MATCH ? AND v.repo_id = ? AND k = ?""",
                    (struct.pack(f"{len(vector)}f", *vector), repo_id, k)).fetchall()
                # vec0 cosine distance = 1 - cosine similarity
                return [VectorHit(node_id=r[0], score=1.0 - float(r[1]), text=r[2] or "",
                                  dense_score=1.0 - float(r[1]),
                                  metadata=parse_metadata_json(r[3])) for r in rows]
            except sqlite3.OperationalError as exc:
                log.warning("vec0 KNN failed (%s); brute-force for this query", exc)
        return self._dense_bruteforce(repo_id, vector, k)

    def _dense_bruteforce(self, repo_id: str, vector: list[float], k: int) -> list[VectorHit]:
        q = array.array("f", vector)
        hits: list[VectorHit] = []
        for row in self.db.query(
                "SELECT node_id, text, vector, metadata FROM embeddings WHERE repo_id=?",
                (repo_id,)):
            v = _unpack(row["vector"])
            if len(v) != len(q):
                continue
            score = sum(a * b for a, b in zip(q, v))   # vectors are L2-normalized
            hits.append(VectorHit(node_id=row["node_id"], score=score,
                                  text=row["text"], dense_score=score,
                                  metadata=parse_metadata_json(row["metadata"])))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def _lexical(self, repo_id: str, text: str, k: int) -> list[VectorHit]:
        match = build_fts_query(text)
        if not match:
            return []
        try:
            # `bm25(embeddings_fts)` must reference the FTS5 table by its real
            # name (the auxiliary function resolves it through the virtual
            # table's own schema entry), so the join partner is aliased instead
            # of the FTS5 table itself — swapping that around silently breaks
            # bm25() on some SQLite builds.
            rows = self.db.query(
                """SELECT embeddings_fts.node_id, embeddings_fts.text,
                          bm25(embeddings_fts) AS score, e.metadata
                   FROM embeddings_fts
                   JOIN embeddings e ON e.node_id = embeddings_fts.node_id
                   WHERE embeddings_fts MATCH ? AND embeddings_fts.repo_id = ?
                   ORDER BY score LIMIT ?""", (match, repo_id, k))
        except sqlite3.OperationalError as exc:
            log.warning("FTS5 query failed (%s) for %r", exc, match[:120])
            return []
        # bm25() is negative, more-negative = better; flip for readability.
        return [VectorHit(node_id=r["node_id"], score=-float(r["score"]),
                          text=r["text"] or "", lexical_score=-float(r["score"]),
                          metadata=parse_metadata_json(r["metadata"]))
                for r in rows]

    # ---- deletes / stats --------------------------------------------------
    def delete(self, repo_id: str, node_ids: list[str]) -> None:
        if not node_ids:
            return
        placeholders = ",".join("?" * len(node_ids))
        self.db.execute(
            f"DELETE FROM embeddings WHERE repo_id=? AND node_id IN ({placeholders})",
            (repo_id, *node_ids))
        if self.fts_enabled:
            self.db.execute(
                f"DELETE FROM embeddings_fts WHERE repo_id=? AND node_id IN ({placeholders})",
                (repo_id, *node_ids))
        if self.vec_enabled and self._vec_dim:
            try:
                conn = self._conn()
                conn.executemany("DELETE FROM embeddings_vec WHERE node_id=?",
                                 [(nid,) for nid in node_ids])
                conn.commit()
            except sqlite3.OperationalError as exc:
                log.warning("vec0 delete failed: %s", exc)

    def delete_repo(self, repo_id: str) -> None:
        self.db.execute("DELETE FROM embeddings WHERE repo_id=?", (repo_id,))
        if self.fts_enabled:
            self.db.execute("DELETE FROM embeddings_fts WHERE repo_id=?", (repo_id,))
        if self.vec_enabled and self._vec_dim:
            try:
                self._conn().execute("DELETE FROM embeddings_vec WHERE repo_id=?", (repo_id,))
                self.db.conn().commit()
            except sqlite3.OperationalError as exc:
                log.warning("vec0 repo delete failed: %s", exc)

    def delete_by_path_prefix(self, repo_id: str, node_id_prefix: str) -> None:
        rows = self.db.query(
            "SELECT node_id FROM embeddings WHERE repo_id=? AND node_id LIKE ?",
            (repo_id, node_id_prefix + "%"))
        self.delete(repo_id, [r["node_id"] for r in rows])

    def count(self, repo_id: str) -> int:
        row = self.db.query_one("SELECT COUNT(*) c FROM embeddings WHERE repo_id=?", (repo_id,))
        return row["c"] if row else 0

    def reindex_fts(self, repo_id: str = "") -> int:
        """Rebuild the BM25 index from `embeddings`.

        The upgrade path: an existing install has vectors but no FTS rows, so
        the lexical leg would return nothing until every document is re-ingested.
        This backfills it without re-embedding anything.
        """
        if not self.fts_enabled:
            return 0
        conn = self.db.conn()
        if repo_id:
            conn.execute("DELETE FROM embeddings_fts WHERE repo_id=?", (repo_id,))
            rows = self.db.query(
                "SELECT node_id, repo_id, text FROM embeddings WHERE repo_id=?", (repo_id,))
        else:
            conn.execute("DELETE FROM embeddings_fts")
            rows = self.db.query("SELECT node_id, repo_id, text FROM embeddings")
        conn.executemany("INSERT INTO embeddings_fts (node_id, repo_id, text) VALUES (?,?,?)",
                         [(r["node_id"], r["repo_id"], r["text"]) for r in rows])
        conn.commit()
        log.info("rebuilt BM25 index over %d chunks", len(rows))
        return len(rows)

    def reindex_vectors(self, repo_id: str = "") -> int:
        """Rebuild the ANN index from `embeddings` (same upgrade rationale)."""
        rows = (self.db.query("SELECT node_id, repo_id, vector, dim FROM embeddings "
                              "WHERE repo_id=?", (repo_id,)) if repo_id else
                self.db.query("SELECT node_id, repo_id, vector, dim FROM embeddings"))
        if not rows:
            return 0
        if not self._ensure_vec_table(rows[0]["dim"]):
            return 0
        conn = self._conn()
        if repo_id:
            conn.execute("DELETE FROM embeddings_vec WHERE repo_id=?", (repo_id,))
        else:
            conn.execute("DROP TABLE IF EXISTS embeddings_vec")
            self._ensure_vec_table(rows[0]["dim"])
            conn = self._conn()
        conn.executemany(
            "INSERT INTO embeddings_vec (node_id, repo_id, embedding) VALUES (?,?,?)",
            [(r["node_id"], r["repo_id"], bytes(r["vector"])) for r in rows
             if r["dim"] == rows[0]["dim"]])
        conn.commit()
        log.info("rebuilt ANN index over %d chunks", len(rows))
        return len(rows)
