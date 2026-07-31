#!/usr/bin/env python3
"""Re-extract and re-embed already-crawled pages, without re-fetching anything.

The crawler keeps each page's raw HTML in `crawl_pages`, so everything a fresh
extraction needs is already on disk. That makes this the repair path for the two
changes that otherwise require a whole new crawl:

* **the extractor improved** — a boilerplate rule that was eating content no
  longer does, so pages that indexed as zero words have text to index now;
* **the embedding model changed** — vectors from the old model are the wrong
  size and the wrong space, so every chunk has to be embedded again.

Re-crawling would do both, at the cost of thousands of requests to somebody
else's site for pages we already have. This does it from local data.

    python scripts/reindex_crawl.py --dry-run     # what would change
    python scripts/reindex_crawl.py               # do it
    python scripts/reindex_crawl.py --source 792a634b30f5

Safe to re-run, and cheap the second time: `PageIngestor` skips a page whose
content hash and embedder both still match what its chunks were built from, so a
repeat run costs zero embedding calls and reports every page `unchanged`. That
is also what makes it safe to interrupt — the next run picks up the pages that
did not finish.

Extraction here runs *without* a `BoilerplateProfile`. The profile learns which
blocks repeat across a host, which is worth having during a crawl, but it is
warm-up-dependent and therefore makes the output a function of page order.
A repair pass should be deterministic and should not be able to strip more than
the crawl already did, so it uses the tag and attribute passes only.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codeforge.container import Container                    # noqa: E402
from codeforge.crawl.extract import extract_page             # noqa: E402
from codeforge.crawl.ingest import PageIngestor              # noqa: E402
from codeforge.knowledge import _vector_repo                 # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true",
                   help="report what would change and stop")
    p.add_argument("--source", default="", help="one source id (default: all)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def page_html(row: dict) -> str:
    """The stored response body, inlined or spilled to disk."""
    if row.get("raw_html"):
        return str(row["raw_html"])
    path = row.get("raw_html_path")
    if path:
        try:
            return Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
    return ""


def content_hash(markdown: str) -> str:
    """Same definition the crawler uses (`Crawler._hash`): the hash tracks the
    *words*, not the bytes, so a re-rendered page with a new request id in its
    HTML is still recognised as unchanged."""
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest() if markdown else ""


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")

    container = Container()
    db = container.db
    embedder = container.knowledge.embedder
    print(f"Database   {container.settings.db_path}")
    print(f"Embedder   {container.settings.embedding_provider} / {embedder.name} "
          f"(dim {embedder.dim})")
    print(f"Backend    {container.settings.vector_backend}")

    sources = db.query(
        "SELECT id, name, kb_scope, embedding_model FROM knowledge_sources"
        + (" WHERE id=?" if args.source else ""),
        (args.source,) if args.source else ())
    if not sources:
        print("\nNo crawl sources found.")
        return 1

    total = {"pages": 0, "reextracted": 0, "indexed": 0, "chunks": 0,
             "empty": 0, "unchanged": 0, "failed": 0}

    for source in sources:
        pages = db.query(
            "SELECT * FROM crawl_pages WHERE source_id=? ORDER BY url", (source["id"],))
        print(f"\n{source['name']}")
        print(f"  scope={source['kb_scope']}  pages={len(pages)}  "
              f"indexed with {source['embedding_model']!r}")

        ingestor = PageIngestor(db, container.knowledge,
                                kb_scope=source["kb_scope"] or "personal")

        for row in pages:
            total["pages"] += 1
            page = dict(row)
            html = page_html(page)
            if not html:
                print(f"    -  no stored HTML: {page.get('url')}")
                continue

            extracted = extract_page(html, str(page.get("url") or ""))
            before = len(str(page.get("markdown") or ""))
            after = len(extracted.markdown)
            if after != before:
                total["reextracted"] += 1

            page.update({
                "markdown": extracted.markdown,
                "word_count": len(extracted.markdown.split()),
                "content_hash": content_hash(extracted.markdown),
                "title": extracted.title or page.get("title") or "",
                "description": extracted.description or page.get("description") or "",
                "canonical_url": extracted.canonical_url or page.get("canonical_url") or "",
            })

            if args.dry_run:
                flag = "salvaged" if extracted.salvaged else ""
                print(f"    md {before:>6} -> {after:<6} {flag:9} {page.get('url')}")
                continue

            # Persist the re-extraction before indexing it, so a failure in the
            # embedding step still leaves the page's text improved on disk and
            # the next run has less to redo.
            db.execute(
                "UPDATE crawl_pages SET markdown=?, word_count=?, content_hash=?, "
                "title=?, description=?, canonical_url=? WHERE id=?",
                (page["markdown"], page["word_count"], page["content_hash"],
                 page["title"], page["description"], page["canonical_url"], page["id"]))

            try:
                result = ingestor.ingest(page)
            except Exception as exc:                    # noqa: BLE001 — reported, not fatal
                total["failed"] += 1
                print(f"    !! {page.get('url')}: {exc}")
                continue

            total[{"added": "indexed", "updated": "indexed"}.get(result.status,
                                                                 result.status)] += 1
            total["chunks"] += result.chunks
            if args.verbose or result.status == "empty":
                print(f"    {result.status:9} {result.chunks:3} chunk(s)  {page.get('url')}")

        if not args.dry_run:
            chunks = ingestor.chunk_count(source["id"])
            db.execute(
                "UPDATE knowledge_sources SET embedding_model=?, page_count=?, "
                "chunk_count=? WHERE id=?",
                (embedder.name, ingestor.page_count(source["id"]), chunks, source["id"]))
            print(f"  -> {chunks} chunk(s) now indexed, embedding_model={embedder.name!r}")

    print(f"\nPages {total['pages']}  re-extracted {total['reextracted']}  "
          f"indexed {total['indexed']}  chunks {total['chunks']}  "
          f"empty {total['empty']}  unchanged {total['unchanged']}  "
          f"failed {total['failed']}")

    if args.dry_run:
        print("\nDry run — nothing written.")
        return 0

    # The ANN index is dimension-typed and holds one embedding space, so it has
    # to be rebuilt for whatever the embedder just wrote. Vectors of any other
    # width stay in `embeddings` and remain reachable by brute force and BM25.
    store = container.knowledge.vectors
    if hasattr(store, "reindex_vectors"):
        scopes = {s["kb_scope"] or "personal" for s in sources}
        for scope in scopes:
            store.reindex_fts(_vector_repo(scope))
        indexed = store.reindex_vectors(dim=embedder.dim)
        dims = store.dimensions()
        print(f"\nANN index rebuilt for dim={embedder.dim}: {indexed:,} chunk(s)")
        if len(dims) > 1:
            print("  index holds more than one embedding space: "
                  + ", ".join(f"dim {d} -> {n:,} chunks" for d, n in sorted(dims.items())))
            print("  only the active dimension is ANN-indexed; the rest stay "
                  "searchable\n  by brute force and BM25 but are not comparable to "
                  "the new vectors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
