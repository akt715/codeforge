#!/usr/bin/env python3
"""Measure retrieval accuracy on the ingested curriculum, and compare strategies.

The gold set is built from the corpus itself, which is what makes this honest
rather than decorative: every lesson ships a `quiz.json` of natural-language
questions written *about that lesson*, so each question is a real query whose
correct source document is known without anyone hand-labelling anything. The
questions are also adversarially good for this purpose — they are phrased as a
learner would ask, not as the lesson's own prose, so a retriever cannot win by
string overlap alone.

Metrics, per strategy:

* **recall@k** — fraction of questions whose source lesson appears in the top k.
  The number that actually matters: if the right document is not in the context,
  no amount of model quality saves the answer.
* **MRR** — mean reciprocal rank of the first correct hit. Rewards ranking the
  right thing *first*, which recall@k alone cannot see.
* **failure rate** — questions with no correct hit at any k. Anthropic's
  contextual-retrieval numbers are quoted this way, so it is directly comparable.

Strategies compared (each can be turned off):

    dense       vector KNN only — the pre-change behaviour
    hybrid      dense + BM25, RRF-fused
    hybrid+rr   hybrid, then reranked

Usage::

    python scripts/eval_retrieval.py --scope org --questions 150
    python scripts/eval_retrieval.py --strategies dense,hybrid --k 5,10,20
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codeforge.container import Container                    # noqa: E402
from codeforge.knowledge import SCOPES                       # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scope", default="org", choices=SCOPES)
    p.add_argument("--questions", type=int, default=120, help="sample size (0 = all)")
    p.add_argument("--k", default="3,5,10,20", help="comma-separated cutoffs")
    p.add_argument("--strategies", default="dense,hybrid,hybrid+rerank")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--json", default="", help="write full results to this path")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def load_gold(knowledge, scope: str, limit: int, seed: int) -> list[dict]:
    """Build (question → correct lesson entry id) pairs from ingested quizzes.

    Reads the quiz documents back out of the knowledge store rather than the
    repository, so the eval only ever measures what was actually indexed — an
    eval that reads the source files can pass while the index is empty.
    """
    entries = knowledge.list(scope, limit=100_000)
    if not entries:
        return []

    lessons_by_ref: dict[str, str] = {}
    quizzes: list[tuple[str, str]] = []          # (lesson_ref, quiz content)
    for e in entries:
        meta = e.get("metadata") or {}
        ref = meta.get("lesson_ref")
        role = meta.get("role", "")
        if not ref:
            continue
        if role == "lesson":
            lessons_by_ref[ref] = e["id"]
        elif role == "quiz":
            quizzes.append((ref, e.get("content", "")))

    gold: list[dict] = []
    for ref, content in quizzes:
        target = lessons_by_ref.get(ref)
        if not target:
            continue
        for line in content.splitlines():
            line = line.strip()
            if not line.startswith("## Q"):
                continue
            # '## Q3. What does the loss function represent?  _(pre)_'
            q = line.split(".", 1)[-1].strip()
            q = q.split("_(")[0].strip()
            if len(q) > 15 and q.endswith("?"):
                gold.append({"question": q, "lesson_ref": ref, "entry_id": target})
    random.Random(seed).shuffle(gold)
    return gold[:limit] if limit else gold


def evaluate(knowledge, gold: list[dict], scope: str, cutoffs: list[int],
             hybrid: bool, rerank: bool) -> dict:
    """Run every gold question and score the ranked entry list."""
    max_k = max(cutoffs)
    original_hybrid = knowledge.settings.retrieval_hybrid if knowledge.settings else True
    if knowledge.settings is not None:
        knowledge.settings = knowledge.settings.model_copy(
            update={"retrieval_hybrid": hybrid})

    ranks: list[int] = []          # 0 = not found
    latencies: list[float] = []
    matched_kinds: dict[str, int] = {}
    try:
        for item in gold:
            started = time.perf_counter()
            hits = knowledge.search_chunks(item["question"], scopes=[scope], k=max_k,
                                           rerank=rerank)
            latencies.append(time.perf_counter() - started)
            rank = 0
            seen: list[str] = []
            for h in hits:
                if h["id"] not in seen:
                    seen.append(h["id"])
                matched_kinds[h.get("matched", "?")] = \
                    matched_kinds.get(h.get("matched", "?"), 0) + 1
            for i, entry_id in enumerate(seen, start=1):
                if entry_id == item["entry_id"]:
                    rank = i
                    break
            ranks.append(rank)
    finally:
        if knowledge.settings is not None:
            knowledge.settings = knowledge.settings.model_copy(
                update={"retrieval_hybrid": original_hybrid})

    n = len(ranks) or 1
    return {
        "n": len(ranks),
        "recall": {k: sum(1 for r in ranks if 0 < r <= k) / n for k in cutoffs},
        "mrr": sum(1 / r for r in ranks if r) / n,
        "failure_rate": sum(1 for r in ranks if r == 0) / n,
        "median_latency_ms": statistics.median(latencies) * 1000 if latencies else 0.0,
        "matched": matched_kinds,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)
    cutoffs = sorted({int(x) for x in args.k.split(",") if x.strip()})
    wanted = [s.strip() for s in args.strategies.split(",") if s.strip()]

    container = Container()
    knowledge = container.knowledge
    strategy = knowledge.describe_retrieval()

    print("Active configuration")
    for key in ("embedder", "dim", "vector_backend", "hybrid", "reranker"):
        print(f"  {key:<14} {strategy[key]}")
    print(f"  {'vector':<14} {strategy['vector_status']}")
    indexed = container.vectors.count(f"kb:{args.scope}")
    print(f"  {'chunks':<14} {indexed}")
    if not indexed:
        print(f"\nNothing indexed in scope '{args.scope}'. "
              "Run scripts/ingest_curriculum.py first.")
        return 1

    gold = load_gold(knowledge, args.scope, args.questions, args.seed)
    if not gold:
        print("\nNo gold questions found. The eval needs quiz documents ingested "
              "(do not pass --no-quiz to the ingester).")
        return 1
    print(f"\nGold set: {len(gold)} quiz questions across "
          f"{len({g['lesson_ref'] for g in gold})} lessons\n")

    plans = {
        "dense": dict(hybrid=False, rerank=False),
        "hybrid": dict(hybrid=True, rerank=False),
        "hybrid+rerank": dict(hybrid=True, rerank=True),
    }
    results: dict[str, dict] = {}
    for name in wanted:
        plan = plans.get(name)
        if plan is None:
            print(f"  (skipping unknown strategy {name!r})")
            continue
        if plan["rerank"] and strategy["reranker"] == "noop":
            print(f"  (skipping {name}: no reranker configured — "
                  "set CODEFORGE_RERANK_PROVIDER=llm with a real LLM provider)")
            continue
        if plan["hybrid"] and not strategy["hybrid"]:
            print(f"  (skipping {name}: vector backend has no hybrid support — "
                  "set CODEFORGE_VECTOR_BACKEND=sqlite-hybrid)")
            continue
        print(f"  running {name}…", flush=True)
        results[name] = evaluate(knowledge, gold, args.scope, cutoffs, **plan)

    if not results:
        print("\nNo strategies could run.")
        return 1

    # ---- table ----
    head = f"{'strategy':<16}" + "".join(f"  R@{k:<5}" for k in cutoffs) + \
        f"  {'MRR':<7}{'fail':<8}{'p50 ms':<8}"
    print("\n" + head)
    print("-" * len(head))
    for name, r in results.items():
        row = f"{name:<16}"
        row += "".join(f"  {r['recall'][k]:<7.3f}" for k in cutoffs)
        row += f"  {r['mrr']:<7.3f}{r['failure_rate']:<8.3f}{r['median_latency_ms']:<8.1f}"
        print(row)

    base = results.get("dense")
    if base and len(results) > 1:
        print("\nRelative to dense-only:")
        for name, r in results.items():
            if name == "dense":
                continue
            for k in cutoffs:
                delta = r["recall"][k] - base["recall"][k]
                if abs(delta) > 1e-9:
                    print(f"  {name:<16} R@{k:<3} {delta:+.3f}")
            if base["failure_rate"]:
                cut = 1 - (r["failure_rate"] / base["failure_rate"])
                print(f"  {name:<16} failure rate {cut:+.1%}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"config": strategy, "gold": len(gold), "results": results,
             "cutoffs": cutoffs}, indent=2, default=str))
        print(f"\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
