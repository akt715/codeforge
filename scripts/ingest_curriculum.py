#!/usr/bin/env python3
"""Ingest the AI Engineering from Scratch curriculum into CodeForge's RAG.

    # first run: clone + ingest everything with real embeddings
    export CODEFORGE_EMBEDDING_PROVIDER=openai
    export CODEFORGE_EMBEDDING_MODEL=text-embedding-3-large
    export CODEFORGE_EMBEDDING_DIM=3072
    export CODEFORGE_VECTOR_BACKEND=sqlite-hybrid
    export CODEFORGE_OPENAI_API_KEY=sk-...
    python scripts/ingest_curriculum.py

    # smoke test, no API spend, no network
    python scripts/ingest_curriculum.py --limit 3 --clone-dir /tmp/aiefs

    # cost/size estimate only
    python scripts/ingest_curriculum.py --dry-run

Re-running is cheap and safe: unchanged files are detected by content and
skipped, and anything that does need re-embedding is served from the embedding
cache when its text has not changed.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codeforge.container import Container                        # noqa: E402
from codeforge.ingestion.curriculum import (DEFAULT_REPO_URL,    # noqa: E402
                                            discover_lessons, ensure_repo,
                                            ingest_curriculum, lesson_files)
from codeforge.vector.chunking import ChunkConfig, chunk_document, count_tokens  # noqa: E402

# List prices, USD per 1M input tokens, for the dry-run estimate only.
# Wrong-but-labelled beats silently spending money.
PRICE_PER_MTOK = {
    "text-embedding-3-large": 0.13,
    "text-embedding-3-small": 0.02,
    "gemini-embedding-001": 0.0,        # free tier; paced instead of billed
}
DEFAULT_PRICE_PER_MTOK = 0.13


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    p.add_argument("--clone-dir", default="", help="where to clone (default <data_dir>/curriculum)")
    p.add_argument("--scope", default="org", choices=("personal", "team", "org"))
    p.add_argument("--limit", type=int, default=0, help="only the first N lessons")
    p.add_argument("--no-refresh", action="store_true", help="do not git-fetch an existing clone")
    p.add_argument("--no-code", action="store_true", help="skip code/ and tests/")
    p.add_argument("--no-outputs", action="store_true", help="skip outputs/ prompt artifacts")
    p.add_argument("--no-quiz", action="store_true", help="skip quiz.json")
    p.add_argument("--no-notebooks", action="store_true", help="skip notebook/")
    p.add_argument("--no-root-docs", action="store_true", help="skip README/ROADMAP/glossary")
    p.add_argument("--max-file-kb", type=int, default=512)
    p.add_argument("--dry-run", action="store_true",
                   help="report chunk/token counts and cost estimate, index nothing")
    p.add_argument("--reindex", action="store_true",
                   help="re-chunk and re-embed what is already stored, then exit")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s")

    container = Container()
    settings = container.settings
    strategy = container.knowledge.describe_retrieval()

    print("\nRetrieval configuration")
    print(f"  embedder      {strategy['embedder']} ({strategy['dim']}d)")
    print(f"  vector store  {settings.vector_backend} → {strategy['vector_status']}")
    print(f"  hybrid        {strategy['hybrid']}")
    print(f"  reranker      {strategy['reranker']}")
    print(f"  chunking      {strategy['chunking']}")

    if strategy["embedder"].startswith("local-hash"):
        print("\n  ⚠ Using the local hash embedder — lexical only, no semantic matching.")
        print("    For accurate retrieval set:")
        print("      CODEFORGE_EMBEDDING_PROVIDER=openai")
        print("      CODEFORGE_EMBEDDING_MODEL=text-embedding-3-large")
        print("      CODEFORGE_EMBEDDING_DIM=3072")
        print("      CODEFORGE_OPENAI_API_KEY=sk-...")
    if not strategy["hybrid"]:
        print("\n  ⚠ Hybrid retrieval is off. Set CODEFORGE_VECTOR_BACKEND=sqlite-hybrid.")

    if args.reindex:
        print(f"\nReindexing scope '{args.scope}' with the current chunker + embedder…")
        started = time.time()
        stats = container.knowledge.reindex(args.scope)
        print(f"  {stats['documents']} documents → {stats['chunks']} chunks "
              f"({stats['failed']} failed) in {time.time() - started:.1f}s")
        return 0

    clone_dir = Path(args.clone_dir) if args.clone_dir else settings.data_dir / "curriculum"
    print(f"\nRepository  {args.repo_url}\n  → {clone_dir}")
    try:
        root = ensure_repo(clone_dir, args.repo_url, refresh=not args.no_refresh)
    except Exception as exc:                        # noqa: BLE001
        print(f"\nERROR: could not obtain the repository: {exc}", file=sys.stderr)
        print("Clone it manually and re-run with --clone-dir <path>.", file=sys.stderr)
        return 2

    opts = dict(include_code=not args.no_code, include_outputs=not args.no_outputs,
                include_quiz=not args.no_quiz, include_notebooks=not args.no_notebooks,
                max_file_kb=args.max_file_kb)

    if args.dry_run:
        return _dry_run(root, settings, args, opts, container)

    total_lessons = len(discover_lessons(root))
    print(f"\nIngesting {args.limit or total_lessons} of {total_lessons} lessons "
          f"into scope '{args.scope}'…\n")
    started = time.time()

    def progress(done: int, total: int, label: str) -> None:
        pct = 100 * done / max(total, 1)
        sys.stdout.write(f"\r  [{done:>4}/{total}] {pct:5.1f}%  {label[:64]:<64}")
        sys.stdout.flush()

    report = ingest_curriculum(container.knowledge, root, scope=args.scope,
                               include_root_docs=not args.no_root_docs,
                               limit=args.limit, progress=progress, **opts)
    elapsed = time.time() - started
    print("\n\nDone in %.1fs" % elapsed)
    d = report.as_dict()
    print(f"  lessons     {d['lessons']}")
    print(f"  documents   {d['documents']}  "
          f"(added {d['added']}, updated {d['updated']}, unchanged {d['unchanged']})")
    print(f"  chunks      {container.vectors.count(f'kb:{args.scope}')} in the index")
    if d["by_role"]:
        print("  by role:")
        for role, n in sorted(d["by_role"].items(), key=lambda kv: -kv[1]):
            print(f"    {role:<22} {n}")
    if d["failed_count"]:
        print(f"  failed      {d['failed_count']} → {d['failed'][:5]}")

    print("\nTry it:")
    print("  python scripts/eval_retrieval.py --scope %s" % args.scope)
    print('  python -c "from codeforge import CodingAgent; '
          "import json; print(json.dumps(CodingAgent().recall('what is contrastive loss'), indent=2))\"")
    return 0


def _dry_run(root: Path, settings, args, opts, container) -> int:
    """Count files, chunks and tokens without embedding anything."""
    print("\nDry run — nothing will be indexed.\n")
    lessons = discover_lessons(root)
    if args.limit:
        lessons = lessons[:args.limit]
    cfg = ChunkConfig.from_settings(settings)
    files = chunks = tokens = 0
    by_role: dict[str, int] = {}
    for i, lesson in enumerate(lessons, start=1):
        for path, role, kind in lesson_files(lesson, **opts):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if kind == "quiz":
                from codeforge.ingestion.curriculum import render_quiz
                text = render_quiz(text, lesson)
            if not text.strip():
                continue
            cs = chunk_document(text, title=lesson.title, path=str(path.name),
                                config=cfg, extra_context=lesson.context_line(role))
            files += 1
            chunks += len(cs)
            tokens += sum(count_tokens(c.text) for c in cs)
            by_role[role] = by_role.get(role, 0) + 1
        if i % 50 == 0 or i == len(lessons):
            sys.stdout.write(f"\r  scanned {i}/{len(lessons)} lessons…")
            sys.stdout.flush()
    print(f"\n\n  lessons     {len(lessons)}")
    print(f"  files       {files}")
    print(f"  chunks      {chunks}")
    print(f"  tokens      {tokens:,}")
    print(f"  avg tokens/chunk  {tokens / max(chunks, 1):.0f}")

    embedder = container.embedder
    model = embedder.name
    price = PRICE_PER_MTOK.get(model, DEFAULT_PRICE_PER_MTOK)
    if model.startswith("local-hash"):
        print("\n  cost        $0.00 (local embedder — no API calls)")
    else:
        cost = tokens / 1_000_000 * price
        print(f"\n  cost        ${cost:,.2f}  ({model} @ ${price}/Mtok)"
              if price else f"\n  cost        $0.00  ({model} — free tier)")

    # Wall-clock is the real cost on a throttled free tier, and it is the number
    # people are surprised by. Show it whenever pacing is active.
    limiter = getattr(embedder, "limiter", None)
    if limiter is not None and getattr(limiter, "enabled", False):
        mins = []
        if limiter.tpm:
            mins.append(tokens / limiter.tpm)
        if limiter.rpm:
            batch = max(1, getattr(embedder, "batch_size", 64))
            mins.append((chunks / batch) / limiter.rpm)
        eta = max(mins) if mins else 0
        print(f"  throttling  ~{eta:.0f} min "
              f"({limiter.tpm:,} tok/min, {limiter.rpm} req/min)")
        if eta > 20:
            print("              Ingest is rate-limited, not slow. It resumes safely if "
                  "interrupted —\n              unchanged files are skipped and the "
                  "embedding cache makes reruns near-free.")
    print("  by role:")
    for role, n in sorted(by_role.items(), key=lambda kv: -kv[1]):
        print(f"    {role:<22} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
