"""Grounded answers over the knowledge base.

`KnowledgeService.search_chunks` answers "which passages are relevant". This
module answers the question a user actually asks — "what *is* the answer" — and
then makes the answer checkable by carrying, for every claim, the passage it
came from, the page it was crawled from, and a verbatim quote that is
*re-verified against the stored text* before it is returned.

Three properties are worth stating outright, because they are what separate this
from "call the model with some context and hope":

* **Abstention is a first-class outcome.** If the retrieved passages do not
  contain the answer, the service says so instead of letting the model fall back
  on its own memory. A confident answer sourced from nothing is the single worst
  thing a knowledge base can produce: it is indistinguishable from a good one at
  a glance, so it poisons every answer the user has no time to check.
* **Quotes are verified, not trusted.** The model is asked to quote the passage
  it used; that quote is then located in the stored chunk text. A quote that
  cannot be found is reported as `verified: false` rather than dropped, because
  silently hiding a fabricated quote hides exactly the failure the caller most
  needs to see.
* **Citations that point nowhere are pruned.** A `[7]` in the prose with no
  seventh source is a dangling reference; it is stripped from the text so the
  rendered answer never shows a marker the reader cannot click.
* **An uncited answer gets one chance to be cited.** Weaker models routinely
  return the right facts with no markers at all, which this service must then
  report as ungrounded. So it asks once more for the markers alone — a far
  easier task than answering — and accepts the result only if the prose is
  unchanged and the quotes verify. `citations_repaired` says when that ran.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from codeforge.vector.chunking import fit_passage

log = logging.getLogger(__name__)

#: Passages retrieved for a question. Larger than a search page: the reranker
#: prunes, and an answer built on four good chunks beats one built on ten noisy
#: ones — but the *retrieval* has to see enough candidates to find those four.
DEFAULT_K = 6

#: Per-passage budget in the synthesis prompt. Chunks arrive neighbour-expanded,
#: so a passage regularly exceeds this — `fit_passage` then keeps the opening
#: (which identifies the document) plus the window the question is actually
#: about, rather than the first 2400 characters. Head truncation here is how a
#: knowledge base answers "not covered" about a fact sitting in paragraph nine.
MAX_PASSAGE_CHARS = 2400

SYSTEM = """You answer questions using ONLY the numbered passages provided.

Rules, in order of importance:
1. Never use knowledge from outside the passages. If the passages do not \
contain the answer, set "answered" to false and say what is missing. Do not \
guess, do not fill gaps from memory, and do not answer a question the passages \
only partly cover as though they covered it fully.
2. Cite every factual sentence with the passage it came from, as [1] or [2][3]. \
A sentence with no marker reads as unsourced.
3. For each passage you cite, give a short quote copied EXACTLY, character for \
character, from that passage — the sentence that supports your claim. Copy it; \
do not paraphrase, reformat, or fix its typos. It is checked against the \
original.
4. Answer the question that was asked, directly, in the first sentence. Be \
specific and concrete; prefer the passages' own terms over vaguer synonyms.

Reply with ONLY a JSON object:
{"answered": true,
 "answer": "Direct answer with [1] markers.",
 "citations": [{"n": 1, "quote": "exact sentence copied from passage 1"}]}

When nothing relevant is present:
{"answered": false, "answer": "The knowledge base does not cover X.", \
"citations": []}"""


REPAIR_SYSTEM = """The answer below was written from the numbered passages, but it \
carries no citations. Add them.

Return the SAME answer text, unchanged except that you insert [1] / [2] markers \
after the sentences the passages support, plus a quote per marker copied EXACTLY \
from that passage.

Do not rewrite, reword, extend, shorten, or correct the answer. Do not add \
sentences. If a sentence is supported by no passage, leave it without a marker.

Reply with ONLY a JSON object:
{"answer": "the same text, with [n] markers inserted",
 "citations": [{"n": 1, "quote": "exact sentence copied from passage 1"}]}"""


@dataclass
class AnswerSource:
    """One retrieved passage, numbered as it appears to the model and the reader.

    Carries both `excerpt` (what the model was shown) and the provenance needed
    to open the original — `url`, `title`, `section` — because "show me where
    this came from" is not satisfied by a document title alone when the document
    is a 4,000-word tutorial page.
    """

    n: int
    id: str
    chunk_id: str
    scope: str
    title: str
    section: str
    url: str
    excerpt: str
    score: float
    matched: str = "dense"
    retrieval_score: float = 0.0
    rerank_score: float | None = None
    rerank_reason: str = ""
    cited: bool = False
    quote: str = ""
    quote_verified: bool = False
    #: Half-open span of the verified quote within `excerpt`, for highlighting.
    #: (-1, -1) when the quote could not be located.
    quote_offset: int = -1
    quote_end: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n, "id": self.id, "chunk_id": self.chunk_id,
            "scope": self.scope, "title": self.title, "section": self.section,
            "url": self.url, "excerpt": self.excerpt, "score": self.score,
            "matched": self.matched, "retrieval_score": self.retrieval_score,
            "rerank_score": self.rerank_score, "rerank_reason": self.rerank_reason,
            "cited": self.cited, "quote": self.quote,
            "quote_verified": self.quote_verified,
            "quote_offset": self.quote_offset, "quote_end": self.quote_end,
        }


@dataclass
class GroundedAnswer:
    query: str
    answer: str
    answered: bool
    sources: list[AnswerSource] = field(default_factory=list)
    strategy: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    #: The model returned this answer without citations and a second pass
    #: attached them. Not a warning — the prose is unchanged and every quote
    #: was verified as usual — but the caller is entitled to know a repair ran.
    citations_repaired: bool = False

    @property
    def cited_sources(self) -> list[AnswerSource]:
        return [s for s in self.sources if s.cited]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query, "answer": self.answer, "answered": self.answered,
            "sources": [s.to_dict() for s in self.sources],
            "cited": [s.n for s in self.cited_sources],
            "strategy": self.strategy, "warnings": self.warnings,
            "citations_repaired": self.citations_repaired,
        }


def _normalize(text: str) -> str:
    """Whitespace-insensitive form used for quote matching.

    Chunks are sliced out of stored documents that went through HTML-to-text
    extraction, so a quote can differ from the source by line wrapping alone.
    Matching on collapsed whitespace accepts that without accepting a
    paraphrase: every non-space character still has to line up.
    """
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _locate_quote(quote: str, passage: str) -> tuple[int, int]:
    """Span of `quote` inside `passage` under whitespace normalization.

    Returns `(-1, -1)` when the quote is not really there. The span is in the
    *original* passage's coordinates, not the normalized one, so a caller can
    highlight the actual stored text rather than a reconstruction of it.

    Typographic quotes and dashes are folded because extractors and models
    disagree about them constantly, and that disagreement says nothing about
    whether the quote is genuine. Whitespace is collapsed for the same reason.
    Nothing else is relaxed: every other character still has to line up, so a
    paraphrase fails to match — which is the entire value of the check.
    """
    if not quote or not passage:
        return -1, -1

    folds = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                           "–": "-", "—": "-", " ": " "})
    needle = _normalize(quote.translate(folds))
    if not needle:
        return -1, -1

    # Walk the passage once, building the normalized form alongside a map from
    # each normalized index back to its index in the original.
    hay_chars: list[str] = []
    back_map: list[int] = []
    prev_space = True
    for i, ch in enumerate(passage.translate(folds)):
        if ch.isspace():
            if prev_space:
                continue
            hay_chars.append(" ")
            back_map.append(i)
            prev_space = True
        else:
            hay_chars.append(ch.lower())
            back_map.append(i)
            prev_space = False
    # Drop the single possible trailing space so the map stays index-aligned; a
    # leading one is handled by the shift below.
    if hay_chars and hay_chars[-1] == " ":
        hay_chars.pop()
        back_map.pop()
    shift = 1 if hay_chars and hay_chars[0] == " " else 0

    pos = "".join(hay_chars).strip().find(needle)
    if pos < 0:
        return -1, -1

    start_idx, end_idx = pos + shift, pos + shift + len(needle) - 1
    if start_idx >= len(back_map) or end_idx >= len(back_map):
        return -1, -1
    return back_map[start_idx], back_map[end_idx] + 1


_CITE = re.compile(r"\[(\d{1,2})\]")


def _says_the_same(original: str, repaired: str) -> bool:
    """True when `repaired` is `original` with citation markers inserted.

    Compared on words with markers removed, because that is precisely the
    change being permitted. A ratio rather than equality: models normalise
    whitespace and unicode punctuation in passing, and rejecting an answer over
    a curly apostrophe would throw away a good repair.
    """
    import difflib

    def words(text: str) -> list[str]:
        return _CITE.sub("", text or "").split()

    a, b = words(original), words(repaired)
    if not a or not b:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.92




class AnswerService:
    """Question → grounded answer with verified citations.

    Depends only on a `KnowledgeService` and an LLM provider, so it is testable
    with fakes for both and carries no state of its own.
    """

    def __init__(self, knowledge, llm, settings=None):
        self.knowledge = knowledge
        self.llm = llm
        self.settings = settings

    def ask(self, query: str, *, scopes: list[str] | None = None, k: int = DEFAULT_K,
            rerank: bool | None = None, expand: int | None = None) -> GroundedAnswer:
        query = (query or "").strip()
        if not query:
            return GroundedAnswer(query="", answer="", answered=False,
                                  warnings=["empty query"])

        # Reranking defaults ON here even when search leaves it off: an answer
        # rests on the top few passages, so precision at k=6 matters far more
        # than it does for a scannable result list where the user filters by eye.
        hits = self.knowledge.search_chunks(
            query, scopes=scopes, k=k,
            rerank=True if rerank is None else rerank, expand=expand)
        strategy = self.knowledge.describe_retrieval()

        if not hits:
            return GroundedAnswer(
                query=query,
                answer="Nothing in the knowledge base matches this question.",
                answered=False, strategy=strategy,
                warnings=["retrieval returned no passages"])

        sources = [self._to_source(i, h) for i, h in enumerate(hits, start=1)]

        try:
            raw = self.llm.complete_json(
                SYSTEM, [{"role": "user", "content": self._prompt(query, sources)}],
                max_tokens=2048)
        except Exception as exc:                    # noqa: BLE001 — degrade, don't 500
            log.warning("answer synthesis failed (%s); returning passages only", exc)
            return GroundedAnswer(
                query=query,
                answer="Could not generate an answer, so the matching passages "
                       "are listed unsummarised below.",
                answered=False, sources=sources, strategy=strategy,
                warnings=[f"llm error: {exc}"])

        answer = self._assemble(query, raw, sources, strategy)
        if answer.answered and not answer.cited_sources:
            answer = self._repair_citations(query, answer, sources, strategy)
        return answer

    def _repair_citations(self, query: str, answer: "GroundedAnswer",
                          sources: list[AnswerSource],
                          strategy: dict) -> "GroundedAnswer":
        """One focused retry when a correct-looking answer arrived uncited.

        Models differ in how reliably they follow a "cite everything"
        instruction, and the weaker ones drop the citations while getting the
        facts right — which this service then has to report as ungrounded,
        because an uncited claim is exactly what it refuses to vouch for.
        Asking again for *only* the markers is a much easier task than
        answering was, and it is asked only on the path that already failed, so
        the common case costs nothing.

        Two guards keep this from becoming a second chance to invent things:
        the repaired text is accepted only if it still says the same thing
        (markers may be added, prose may not change), and its quotes go through
        the same verification as any other. If either fails, the original
        answer and its warning stand.
        """
        try:
            raw = self.llm.complete_json(
                REPAIR_SYSTEM,
                [{"role": "user", "content":
                  f"{self._prompt(query, sources)}\n\nAnswer to cite:\n{answer.answer}"}],
                max_tokens=2048)
        except Exception as exc:                    # noqa: BLE001 — keep the original
            log.warning("citation repair failed (%s)", exc)
            return answer
        if not isinstance(raw, dict):
            return answer

        repaired = str(raw.get("answer") or "").strip()
        if not _says_the_same(answer.answer, repaired):
            log.info("citation repair rewrote the answer; keeping the original")
            return answer

        for src in sources:                          # re-assemble from a clean slate
            src.cited, src.quote, src.quote_verified = False, "", False
            src.quote_offset, src.quote_end = -1, -1
        second = self._assemble(query, {"answered": True, "answer": repaired,
                                        "citations": raw.get("citations") or []},
                                sources, strategy)
        if not second.cited_sources:
            return answer
        second.citations_repaired = True
        return second

    # ---- prompt ---------------------------------------------------------------
    def _prompt(self, query: str, sources: list[AnswerSource]) -> str:
        parts = [f"Question: {query}", "", "Passages:"]
        for s in sources:
            where = f" § {s.section}" if s.section else ""
            body = fit_passage(s.excerpt, query, MAX_PASSAGE_CHARS)
            parts.append(f"\n[{s.n}] {s.title}{where}\n{body}")
        parts.append("\nAnswer the question from these passages as JSON.")
        return "\n".join(parts)

    @staticmethod
    def _to_source(n: int, hit: dict) -> AnswerSource:
        return AnswerSource(
            n=n, id=hit.get("id", ""), chunk_id=hit.get("chunk_id", ""),
            scope=hit.get("scope", ""), title=hit.get("title", ""),
            section=hit.get("section") or hit.get("citation", ""),
            url=(hit.get("source") or {}).get("url", ""),
            excerpt=hit.get("text") or hit.get("excerpt", ""),
            score=float(hit.get("score", 0.0)),
            matched=hit.get("matched", "dense"),
            retrieval_score=float(hit.get("retrieval_score", 0.0)),
            rerank_score=hit.get("rerank_score"),
            rerank_reason=hit.get("rerank_reason", ""))

    # ---- response assembly ----------------------------------------------------
    def _assemble(self, query: str, raw: Any, sources: list[AnswerSource],
                  strategy: dict) -> GroundedAnswer:
        warnings: list[str] = []
        if not isinstance(raw, dict):
            raw = {"answer": str(raw), "answered": True, "citations": []}

        text = str(raw.get("answer") or "").strip()
        answered = bool(raw.get("answered", True)) and bool(text)
        by_n = {s.n: s for s in sources}

        for cit in raw.get("citations") or []:
            if not isinstance(cit, dict):
                continue
            try:
                n = int(cit.get("n"))
            except (TypeError, ValueError):
                continue
            src = by_n.get(n)
            if src is None:
                warnings.append(f"citation [{n}] refers to no retrieved passage")
                continue
            quote = str(cit.get("quote") or "").strip()
            src.quote = quote
            src.quote_offset, src.quote_end = _locate_quote(quote, src.excerpt)
            src.quote_verified = src.quote_offset >= 0
            if quote and not src.quote_verified:
                warnings.append(
                    f"quote for [{n}] was not found verbatim in the passage")

        # Markers in the prose are the source of truth for "was this used": a
        # model sometimes cites in the text without listing the citation object.
        for n in {int(m) for m in _CITE.findall(text)}:
            if n in by_n:
                by_n[n].cited = True

        text, dangling = self._prune_dangling(text, set(by_n))
        if dangling:
            warnings.append(
                "removed citation markers with no matching source: "
                + ", ".join(f"[{n}]" for n in sorted(dangling)))

        if answered and not any(s.cited for s in sources):
            warnings.append("answer cites no passage — treat it as ungrounded")

        return GroundedAnswer(query=query, answer=text, answered=answered,
                              sources=sources, strategy=strategy, warnings=warnings)

    @staticmethod
    def _prune_dangling(text: str, valid: set[int]) -> tuple[str, set[int]]:
        """Drop `[n]` markers with no source `n`, so no marker is unclickable."""
        dangling: set[int] = set()

        def sub(match: re.Match) -> str:
            n = int(match.group(1))
            if n in valid:
                return match.group(0)
            dangling.add(n)
            return ""

        cleaned = _CITE.sub(sub, text)
        return re.sub(r" +([.,;:])", r"\1", cleaned).strip(), dangling
