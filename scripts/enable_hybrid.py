#!/usr/bin/env python3
"""Turn on hybrid retrieval over an existing index — without re-embedding anything.

This is the cheap half of the accuracy upgrade. Adding the BM25 keyword leg needs
no embedding calls at all: `embeddings.text` already holds the indexed text for
every chunk, so the FTS5 index is built from what is on disk. The same is true of
the sqlite-vec ANN index, which is built from the stored vectors. Nothing is sent
anywhere, nothing is paid for, and the existing vectors keep working exactly as
they are.

So on a corpus already indexed with the local hash embedder you get most of the
retrieval gain for free, and can switch to a real embedding model later whenever
the reindex cost is convenient.

    python scripts/enable_hybrid.py --dry-run    # report what would change
    python scripts/enable_hybrid.py              # flip the backend and backfill

What it does:

1. Checks for `sqlite-vec` (ANN) and FTS5 (keyword). Neither is required — the
   store degrades to an exact brute-force scan and to dense-only respectively —
   but it says plainly which legs you are getting.
2. Persists `vector_backend=sqlite-hybrid` so the setting survives a restart.
3. Builds the FTS5 and ANN indexes from the existing rows.

Safe to re-run. It rebuilds indexes rather than mutating vectors, so the worst
case of running it twice is doing the same work again.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codeforge.config import load_settings, save_overrides          # noqa: E402
from codeforge.db import Database                                   # noqa: E402
from codeforge.vector.sqlite_hybrid import SqliteHybridVectorStore  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true",
                   help="report the current state and stop")
    p.add_argument("--no-persist", action="store_true",
                   help="backfill the indexes but do not change the saved backend")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")

    settings = load_settings()
    db_path = settings.db_path
    print(f"Database   {db_path}")
    if not Path(db_path).exists():
        print("\nNo database found — nothing to migrate. Ingest something first.")
        return 1

    db = Database(db_path)

    # --- what is there now -------------------------------------------------
    rows = db.query("SELECT dim, COUNT(*) c FROM embeddings GROUP BY dim") \
        if _has_table(db, "embeddings") else []
    total = sum(r["c"] for r in rows)
    print(f"Backend    {settings.vector_backend}")
    print(f"Embedder   {settings.embedding_provider} / {settings.embedding_model}")
    print(f"Chunks     {total:,}" + (f"  dims={[r['dim'] for r in rows]}" if rows else ""))
    if not total:
        print("\nThe index is empty — nothing to backfill. Ingest first, then re-run.")
        return 1
    if len(rows) > 1:
        print("\n  ⚠ Multiple vector dimensions present. That means the index holds "
              "embeddings\n    from more than one model, which cannot be compared. "
              "Reindex before relying on it:\n    POST /api/knowledge/reindex")

    print("\nCapabilities")
    fts_ok = _fts5_available(db)
    vec_ok = _sqlite_vec_available()
    print(f"  keyword (FTS5)      {'available' if fts_ok else 'MISSING — dense-only'}")
    print(f"  ANN (sqlite-vec)    "
          f"{'available' if vec_ok else 'missing — exact brute-force scan (still correct)'}")
    if not vec_ok:
        print("                      pip install sqlite-vec")
    if not fts_ok:
        print("\n  ✗ Without FTS5 there is no keyword leg, so hybrid retrieval cannot")
        print("    do anything. FTS5 ships with almost every SQLite build — check that")
        print("    your Python's sqlite3 was not compiled with it disabled.")
        return 2

    existing = {t: _has_table(db, t) for t in ("embeddings_fts", "embeddings_vec")}
    print(f"\nIndexes    fts={'built' if existing['embeddings_fts'] else 'absent'}"
          f"  ann={'built' if existing['embeddings_vec'] else 'absent'}")

    if args.dry_run:
        print(f"\nDry run. Would backfill {total:,} chunks into the keyword"
              f"{' and ANN' if vec_ok else ''} index — no embedding calls, no cost.")
        return 0

    # --- backfill ----------------------------------------------------------
    print(f"\nBuilding indexes over {total:,} chunks (no embedding calls)…")
    store = SqliteHybridVectorStore(settings=settings, db=db)
    fts_rows = store.reindex_fts()
    print(f"  keyword index   {fts_rows:,} chunks")
    # One vec0 table holds one embedding space. On a mixed index the width to
    # build for is the *active embedder's*, because that is the only space a
    # query is ever expressed in — the largest group of rows can easily be a
    # retired model's. Resolving the embedder can fail (a provider that needs a
    # key, or a local server that is down), and that must not stop the keyword
    # leg from being backfilled, so it degrades to the store's own choice.
    vec_rows = store.reindex_vectors(dim=_active_dim(settings))
    print(f"  ANN index       {vec_rows:,} chunks"
          + ("" if vec_rows else "  (skipped — sqlite-vec unavailable)"))
    if total > vec_rows and vec_rows:
        print(f"                  {total - vec_rows:,} chunk(s) of another dimension "
              f"excluded — still\n                  searchable by brute force and BM25; "
              f"reindex them for ANN.")

    if not args.no_persist and settings.vector_backend != "sqlite-hybrid":
        save_overrides(settings.data_dir, {"vector_backend": "sqlite-hybrid"})
        print("\n  Saved vector_backend=sqlite-hybrid — restart the server to use it.")
    elif settings.vector_backend == "sqlite-hybrid":
        print("\n  vector_backend is already sqlite-hybrid.")

    print("\nActive strategy:", store.status)
    print("\nNext:")
    print("  1. Restart the server (or re-open your SDK session).")
    print("  2. Verify:  python scripts/eval_retrieval.py --strategies dense,hybrid")
    print("  3. Later, for the rest of the gain: set a real embedding provider in")
    print("     Settings → Embeddings, restart, then POST /api/knowledge/reindex.")
    return 0


def _active_dim(settings) -> int:
    """Vector width of the configured embedder, or 0 if it cannot be resolved."""
    from codeforge.vector.base import create_embedder

    try:
        embedder = create_embedder(settings)
    except Exception as exc:                        # noqa: BLE001 — informational
        print(f"  (could not resolve the active embedder: {exc})")
        return 0
    dim = int(getattr(embedder, "dim", 0) or 0)
    if not dim:
        resolve = getattr(embedder, "resolve_dim", None)
        dim = int(resolve() or 0) if callable(resolve) else 0
    return dim


def _has_table(db: Database, name: str) -> bool:
    return bool(db.query_one(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?", (name,)))


def _fts5_available(db: Database) -> bool:
    import sqlite3
    try:
        conn = db.conn()
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _cf_fts_probe USING fts5(x)")
        conn.execute("DROP TABLE IF EXISTS _cf_fts_probe")
        conn.commit()
        return True
    except sqlite3.OperationalError:
        return False


def _sqlite_vec_available() -> bool:
    try:
        import sqlite_vec  # noqa: F401
    except ImportError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
