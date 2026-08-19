"""Reranking: a second, more expensive pass over the retrieved candidates.

Retrieval and reranking answer different questions. Retrieval asks "which 50 of
these 20,000 chunks are plausibly about this?" — it must be cheap, so it
compares a single query vector against single chunk vectors that were computed
without ever seeing each other. Reranking asks "of these 50, which 8 actually
answer *this* question?" — it looks at the query and the chunk *together*, which
is the only way to judge whether a chunk that mentions all the right words
actually contains the answer.

That difference is why reranking is the largest remaining accuracy lever once
hybrid retrieval is in place: Anthropic's numbers put contextual embeddings +
BM25 at a 49% reduction in top-20 failure rate, and reranking on top of it at
67%. Retrieve deep (50), rerank, keep few (8).

Two implementations:

* **LLMReranker** — scores candidates with the LLM provider CodeForge is
  already configured with. No extra dependency, no extra key, no model
  download. One extra call per search.
* **NoopReranker** — identity, for the offline/mock stack and for measuring
  what reranking is actually buying you.

The listwise scoring prompt asks for an explicit relevance score per candidate
rather than a reordered id list. Ordering-only output is worse in practice: it
gives no way to *drop* irrelevant candidates (a model asked to rank will
dutifully rank garbage), and no signal to threshold on. Scores let us cut at
`min_score` and return an honest "nothing relevant" instead of the least-bad
chunk, which matters a great deal for a corpus where many questions genuinely
have no answer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from codeforge.vector.chunking import fit_passage

log = logging.getLogger("codeforge.rerank")

MAX_CANDIDATES = 50          # how many we are willing to show the reranker
MAX_CHARS_PER_CANDIDATE = 1200
DEFAULT_MIN_SCORE = 2.0      # on the 0-10 scale below


@dataclass
class RerankCandidate:
    """One thing to be scored. `payload` rides along untouched."""

    id: str
    text: str
    title: str = ""
    retrieval_score: float = 0.0
    payload: Any = None


@dataclass
class RerankResult:
    id: str
    score: float                 # 0-10 relevance, from the reranker
    retrieval_score: float = 0.0
    rank: int = 0
    reason: str = ""
    payload: Any = None
    reranked: bool = True        # False when the reranker was skipped/failed


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, candidates: Sequence[RerankCandidate],
               k: int = 8) -> list[RerankResult]: ...


class NoopReranker:
    """Identity reranker: preserves retrieval order.

    Used when reranking is disabled, when the LLM is the mock provider, and as
    the control arm in the eval harness.
    """

    name = "noop"

    def rerank(self, query: str, candidates: Sequence[RerankCandidate],
               k: int = 8) -> list[RerankResult]:
        return [RerankResult(id=c.id, score=c.retrieval_score, rank=i,
                             retrieval_score=c.retrieval_score, payload=c.payload,
                             reranked=False)
                for i, c in enumerate(candidates[:k], start=1)]


SYSTEM = """\
You are a retrieval relevance judge. You are given a user's question and a \
numbered list of candidate passages retrieved from a knowledge base. Score how \
well each passage helps answer the question.

Scale:
10 — directly and completely answers the question
7-9 — contains most of the answer, or the specific thing asked about
4-6 — related and useful background, but does not answer it
1-3 — same general topic, does not help
0  — irrelevant

Judge only what the passage actually contains. Do not reward a passage for \
merely repeating the question's words, and do not penalise one for using \
different words than the question. If no passage is relevant, score them all low.

Reply with ONLY a JSON array, one object per candidate you scored:
[{"id": 1, "score": 8, "why": "defines the term and gives the formula"}]
Keep "why" under 12 words. Include every candidate id exactly once."""


class LLMReranker:
    """Listwise reranker over the configured LLM provider.

    Failure is always soft. A reranker that raises turns a working search into
    a broken one, so every error path falls back to retrieval order and logs —
    a slightly worse ordering beats no results.
    """

    name = "llm"

    def __init__(self, llm, *, model: str = "", max_candidates: int = MAX_CANDIDATES,
                 min_score: float = DEFAULT_MIN_SCORE,
                 max_chars: int = MAX_CHARS_PER_CANDIDATE):
        self.llm = llm
        self.model = model
        self.max_candidates = max_candidates
        self.min_score = min_score
        self.max_chars = max_chars
        self.name = f"llm:{model}" if model else "llm"

    def rerank(self, query: str, candidates: Sequence[RerankCandidate],
               k: int = 8) -> list[RerankResult]:
        cands = list(candidates)[: self.max_candidates]
        if not cands:
            return []
        if len(cands) <= 1:
            return NoopReranker().rerank(query, cands, k=k)

        prompt = self._build_prompt(query, cands)
        try:
            raw = self._call(prompt, len(cands))
        except Exception as exc:                       # noqa: BLE001 — soft-fail by design
            log.warning("reranker call failed (%s); keeping retrieval order", exc)
            return NoopReranker().rerank(query, cands, k=k)

        scores = self._parse(raw, len(cands))
        if not scores:
            log.warning("reranker returned no usable scores; keeping retrieval order")
            return NoopReranker().rerank(query, cands, k=k)

        results: list[RerankResult] = []
        for idx, cand in enumerate(cands, start=1):
            score, why = scores.get(idx, (None, ""))
            if score is None:
                # Unscored candidate: keep it, but below everything the model
                # actually judged relevant. Dropping it would let a truncated
                # reply silently discard the best chunk.
                score = min(self.min_score, 1.0)
                why = "not scored by reranker"
            results.append(RerankResult(id=cand.id, score=float(score), reason=why,
                                        retrieval_score=cand.retrieval_score,
                                        payload=cand.payload))

        # Stable sort on (-score, retrieval order) — ties fall back to the
        # retriever's opinion rather than to dict ordering.
        order = {c.id: i for i, c in enumerate(cands)}
        results.sort(key=lambda r: (-r.score, order.get(r.id, 0)))
        kept = [r for r in results if r.score >= self.min_score] or results[:1]
        for i, r in enumerate(kept[:k], start=1):
            r.rank = i
        return kept[:k]

    def _call(self, prompt: str, n: int):
        """One scoring call, with an optional per-reranker model override.

        Reranking is a cheap classification job, not generation — a small fast
        model does it about as well as a frontier one and at a fraction of the
        latency and cost, which matters because this runs on *every* search. So
        the reranker can name its own model instead of inheriting the platform's
        main one. Providers that do not accept a `model` kwarg simply use their
        configured default.
        """
        messages = [{"role": "user", "content": prompt}]
        budget = min(4096, 90 * n + 256)
        if self.model:
            try:
                return self.llm.complete_json(SYSTEM, messages, max_tokens=budget,
                                              model=self.model)
            except TypeError:
                pass          # provider does not support a per-call model override
        return self.llm.complete_json(SYSTEM, messages, max_tokens=budget)

    def _build_prompt(self, query: str, cands: Sequence[RerankCandidate]) -> str:
        parts = [f"Question: {query}\n", "Candidates:"]
        for i, c in enumerate(cands, start=1):
            head = f"[{i}]" + (f" {c.title}" if c.title else "")
            body = fit_passage(c.text, query, self.max_chars)
            parts.append(f"{head}\n{body}\n")
        parts.append(f"Score all {len(cands)} candidates as a JSON array.")
        return "\n".join(parts)

    @staticmethod
    def _parse(raw: Any, n: int) -> dict[int, tuple[float, str]]:
        """Pull {candidate_index: (score, why)} out of whatever the model sent.

        Tolerant on purpose: models return the array, an object wrapping it, or
        string scores. All are cheap to accept and each rejection costs a whole
        search's worth of quality.
        """
        if isinstance(raw, dict):
            for key in ("results", "scores", "candidates", "data", "ranking"):
                if isinstance(raw.get(key), list):
                    raw = raw[key]
                    break
        if not isinstance(raw, list):
            return {}
        out: dict[int, tuple[float, str]] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            idx = item.get("id", item.get("index", item.get("candidate")))
            score = item.get("score", item.get("relevance", item.get("rating")))
            try:
                idx = int(idx)
                score = float(score)
            except (TypeError, ValueError):
                continue
            if not 1 <= idx <= n:
                continue
            out[idx] = (max(0.0, min(10.0, score)), str(item.get("why", ""))[:120])
        return out


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------
def create_reranker(settings, llm=None) -> Reranker:
    """Reranker selected by settings, degrading to noop whenever it cannot work.

    The mock provider is treated as "no reranker available" rather than an
    error: the offline stack must keep working, and a deterministic mock's
    relevance judgements would be noise dressed up as signal.
    """
    provider = (getattr(settings, "rerank_provider", "none") or "none").lower()
    if provider in ("", "none", "off", "noop", "false"):
        return NoopReranker()
    if provider != "llm":
        log.warning("unknown rerank_provider %r; reranking disabled", provider)
        return NoopReranker()
    if llm is None:
        log.warning("rerank_provider=llm but no LLM was wired; reranking disabled")
        return NoopReranker()
    llm_name = (getattr(settings, "llm_provider", "") or "").lower()
    if llm_name == "mock":
        log.info("LLM provider is 'mock' — reranking disabled (mock scores are meaningless)")
        return NoopReranker()
    return LLMReranker(
        llm,
        model=(getattr(settings, "rerank_model", "") or "").strip(),
        max_candidates=int(getattr(settings, "rerank_candidates", MAX_CANDIDATES)
                           or MAX_CANDIDATES),
        min_score=float(getattr(settings, "rerank_min_score", DEFAULT_MIN_SCORE)),
        max_chars=int(getattr(settings, "rerank_max_chars", MAX_CHARS_PER_CANDIDATE)
                      or MAX_CHARS_PER_CANDIDATE))
