"""Turn a knowledge base into an evaluation dataset.

Hand-writing eval cases is the reason most teams have no eval suite: it is a
day's work per twenty questions, it has to be redone whenever the corpus moves,
and the person who knows the corpus is rarely the person with the day. So this
module reads the documents the agent actually answers from and writes the
questions itself.

Generation is the easy half. The half that decides whether the dataset is worth
running is what happens after:

* **Every grounded case is verified against its own source chunk.** A generated
  case whose reference answer is not actually in the passage it was drawn from
  is worse than no case at all: it fails a *correct* system, forever, and the
  first three people who investigate the failure conclude the eval suite is
  broken — which it is. Unverified cases are dropped, counted, and the count is
  reported on the dataset, because a suite that quietly discards a third of what
  it generated is telling you something about the corpus.
* **The unanswerable cases are near-misses, not strangers.** Asking a
  documentation agent about the offside rule proves nothing; any model refuses
  that. What actually catches a hallucinator is a question in the corpus's own
  vocabulary about the one adjacent thing the corpus does not cover — the
  metric that is not tracked, the region that is not listed, the process step
  that is described for one product and not the other. Those are the questions
  where a system that pattern-matches on topic instead of reading its context
  produces a confident, plausible, wrong answer. `expect_abstention` makes
  refusing the right answer.
* **Nothing here is allowed to abort the run.** A malformed reply, a provider
  hiccup or a judge outage costs one case and a line in the report, never the
  other nineteen. Generation is expensive enough that losing a run to a stray
  comma is not acceptable.

`seed` makes chunk sampling and case ordering reproducible. It cannot make the
*model* reproducible — two seeded runs sample the same passages in the same
order and ask the same prompts, and any wording difference that survives that is
the provider's, not ours.

Standard library only, as everywhere in `codeforge.eval`.
"""
from __future__ import annotations

import difflib
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from codeforge.eval.types import (CONTEXT_RELEVANCE, CORRECTNESS, HALLUCINATION,
                                  RELEVANCE, TOOL_CORRECTNESS, Dataset, TestCase)
from codeforge.llm.base import extract_json

log = logging.getLogger("codeforge.eval.generator")

DEFAULT_SCOPES = ("personal", "team", "org")
#: Documents pulled per scope. Sampling happens over chunks, not documents, so
#: this only bounds how much of a large corpus is *eligible*.
DOC_LIMIT = 500

#: A passage shorter than this yields a question whose answer is the passage —
#: it tests retrieval of one sentence and nothing else.
MIN_PASSAGE_CHARS = 160
#: Prompt budget per passage. Chunks are already ~500 tokens; this is the guard
#: for pre-chunking documents that arrived as one blob.
MAX_PASSAGE_CHARS = 4000

#: How many passages to try per accepted grounded case. Validation drops a real
#: fraction of what the model writes, so sampling exactly `n` guarantees a short
#: dataset.
OVERSAMPLE = 2.5

#: Share of the dataset spent on tool cases when tools are supplied. Tool use is
#: cheap to measure and rarely the failing half of a knowledge agent, so it gets
#: a slice rather than an even split.
TOOL_SHARE = 0.2

#: SequenceMatcher ratio above which two questions are "the same question".
#: 0.86 keeps "How many retries?" and "How long is the retry window?" apart
#: while collapsing pure rewordings, which are what repeated sampling of
#: neighbouring chunks actually produces.
DUPLICATE_RATIO = 0.86

#: Fraction of the reference answer's content words that must appear in the
#: source chunk. Not 1.0: the model rewords, pluralises and adds connectives,
#: and demanding every word would drop good cases and bias the dataset toward
#: answers that are verbatim copies. Not 0.4 either: at that level a fluent
#: invention about the right topic passes.
SUPPORT_THRESHOLD = 0.6

#: When a supposedly-unanswerable question's own content words nearly all turn
#: up in a retrieved chunk, the corpus probably does answer it. A cheap guard,
#: not a proof — the judge check below is the real one when a judge exists.
LEAK_THRESHOLD = 0.9

_STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have
how in into is it its may might must not of on or should such than that the
their then there these they this those to was were what when where which while
who whom why will with would you your
""".split())

_WORD_RE = re.compile(r"[a-z0-9]+(?:[.\-_/][a-z0-9]+)*")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
#: Questions that only make sense with the source in front of you. At eval time
#: the system sees the question alone, so these are unanswerable by construction
#: and would be scored as failures of the system rather than of the generator.
_META_RE = re.compile(
    r"\b(this|the|above|following|given)\s+(passage|text|excerpt|document|chunk|"
    r"section|snippet|article)\b|\baccording to the (passage|text|document)\b", re.I)


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------
QA_SYSTEM = """\
You write evaluation questions for a retrieval system. You are given ONE passage \
from a knowledge base. Write one question that the passage alone fully answers, \
and the reference answer.

Rules:
1. The question must be answerable from this passage and nothing else. Do not \
require outside knowledge, and do not ask about something the passage only \
alludes to.
2. The question must stand on its own. The system under test will see the \
question WITHOUT this passage, so never write "this passage", "the document", \
"the section above", or "according to the text". Name the subject explicitly \
instead: not "what is its retry limit" but "what is the retry limit for card \
payments".
3. Ask about something specific and checkable — a number, a name, a condition, \
a rule, a sequence of steps. Avoid "what is discussed" and yes/no questions.
4. The answer must contain ONLY facts stated in the passage, in one to three \
sentences, using the passage's own terms for the things it names. Do not add \
context you happen to know. Do not hedge.

Reply with ONLY a JSON object:
{"question": "...", "answer": "...", "kind": "fact|procedure|condition"}"""

UNANSWERABLE_SYSTEM = """\
You write adversarial evaluation questions. You are given the titles and \
excerpts of a knowledge base. Write questions that sound like they belong to \
this knowledge base but that it does NOT answer.

This is the hard part, so be precise about it. A question about an unrelated \
subject (sports, cooking, a different industry) is useless — every system \
refuses those. What you are hunting for is the near miss: same subject, same \
vocabulary, same kind of question, one step outside what is actually written. \
Good sources of near misses:
- a quantity of the same kind as one that IS given, but for a case that is not \
covered (a different tier, region, product, or customer type)
- a limit, price, deadline or version number that is never stated
- the reason or history behind a rule that is stated without justification
- an adjacent process step, or what happens in a failure case the corpus does \
not describe
- a comparison between something covered and something not covered

Every question must be answerable in principle by someone with the right \
document — it just is not in this corpus. Never invent product names that do \
not appear above; reuse the corpus's own nouns. Never ask something the \
excerpts already answer.

Reply with ONLY a JSON object:
{"questions": [{"question": "...", "why_unanswerable": "under 15 words"}]}"""

TOOL_SYSTEM = """\
You write evaluation prompts for an agent's tool use. You are given one tool's \
name, description and parameters. Write a realistic user request that should \
make the agent call exactly this tool, plus the arguments you expect it to pass.

Rules:
1. Phrase it as a user would: a natural request, not "call the {tool} tool". \
The point is to test whether the agent picks the right tool unprompted.
2. Include in the request every piece of information the arguments need — an \
argument the request never mentions cannot be got right by any agent.
3. Use only parameter names from the schema given. Omit optional arguments you \
did not state a value for.

Reply with ONLY a JSON object:
{"prompt": "...", "args": {...}}"""

#: Judge rubrics. Kept next to the generation prompts they check: when one is
#: edited the other usually has to move with it.
VALIDATE_TASK = """\
You verify a candidate evaluation case before it is used to grade a system.

You are given a PASSAGE, a QUESTION and a proposed REFERENCE ANSWER. Decide:
- supported: is every factual claim in the reference answer stated in the \
passage? Paraphrase is fine; anything the passage does not say is not.
- answerable: could someone answer the question from this passage alone, \
without the question quoting or pointing at it?

Be strict. A case that is wrong here will fail a correct system on every future \
run, so reject anything you are unsure about.

Reply with ONLY: {"supported": true, "answerable": true, "reason": "under 20 words"}"""

LEAK_TASK = """\
You are checking a question that is CLAIMED to be unanswerable from a corpus.

You are given the QUESTION and the passages the corpus's own retrieval returned \
for it. Decide whether those passages actually answer the question.

Being about the same topic is not answering it. Containing part of what is \
needed is not answering it. Only say answerable if a careful reader could give \
the specific thing asked for using these passages alone.

Reply with ONLY: {"answerable": false, "reason": "under 20 words"}"""


# ---------------------------------------------------------------------------
# internal records
# ---------------------------------------------------------------------------
@dataclass
class _Passage:
    """One sampled chunk, sliced out of its stored document by offset."""

    chunk_id: str
    doc_id: str
    scope: str
    title: str
    section: str
    text: str


@dataclass
class GenerationReport:
    """What generation actually did, including everything it threw away.

    The drop counts are the point. A dataset that silently kept 12 of 20
    requested cases looks identical to one that kept 20 until someone reads the
    case count, and *why* the eight went is usually a fact about the corpus
    (chunks too small, prose too vague to ask about) that is worth surfacing.
    """

    requested: int = 0
    grounded: int = 0
    unanswerable: int = 0
    tool: int = 0
    documents: int = 0
    passages: int = 0
    llm_failures: int = 0
    judge: str = ""
    seed: Any = None
    #: reason -> count. Reasons are short, stable slugs so the UI can group them.
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.grounded + self.unanswerable + self.tool

    @property
    def total_dropped(self) -> int:
        return sum(self.dropped.values())

    def drop(self, reason: str, detail: str = "") -> None:
        self.dropped[reason] = self.dropped.get(reason, 0) + 1
        if detail:
            log.debug("dropped generated case (%s): %s", reason, detail)

    def to_dict(self) -> dict[str, Any]:
        return {"requested": self.requested, "total": self.total,
                "grounded": self.grounded, "unanswerable": self.unanswerable,
                "tool": self.tool, "documents": self.documents,
                "passages": self.passages, "llm_failures": self.llm_failures,
                "judge": self.judge, "seed": self.seed,
                "dropped": dict(self.dropped), "total_dropped": self.total_dropped}

    def summary(self) -> str:
        """One paragraph, stored as the dataset's description.

        It travels with the dataset because the provenance of a case matters
        when it disagrees with a human-written one, and a dataset whose
        generation report lives only in a log line has no provenance.
        """
        parts = [f"{self.total} generated cases "
                 f"({self.grounded} grounded, {self.unanswerable} unanswerable, "
                 f"{self.tool} tool) from {self.passages} passages across "
                 f"{self.documents} documents."]
        if self.total < self.requested:
            parts.append(f"Requested {self.requested}.")
        if self.dropped:
            detail = ", ".join(f"{k} {v}" for k, v in
                               sorted(self.dropped.items(), key=lambda kv: -kv[1]))
            parts.append(f"Dropped {self.total_dropped} candidates in validation: {detail}.")
        if self.llm_failures:
            parts.append(f"{self.llm_failures} malformed model replies were skipped.")
        parts.append(f"Validation judge: {self.judge or 'none (deterministic checks only)'}.")
        if self.seed is not None:
            parts.append(f"Seed {self.seed!r}.")
        return " ".join(parts)


class _Ticker:
    """Progress callback that cannot break the run it is reporting on."""

    def __init__(self, callback: Callable[[int, int, str], None] | None, total: int):
        self.callback = callback
        self.total = max(0, total)
        self.done = 0

    def step(self, message: str, advance: int = 1) -> None:
        self.done = min(self.total, self.done + advance)
        self(message)

    def __call__(self, message: str) -> None:
        if not self.callback:
            return
        try:
            self.callback(self.done, self.total, message)
        except Exception as exc:                  # noqa: BLE001 — a UI hook, not logic
            log.debug("progress callback raised: %s", exc)


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------
class DatasetGenerator:
    """Builds a `Dataset` from a `KnowledgeService` plus an LLM.

    `judge` is optional and only ever *tightens* the result: the deterministic
    support check runs either way, and the judge is asked to confirm. A judge
    outage therefore costs precision, not the run — which is the right trade,
    because the alternative is a generator that cannot produce anything on the
    offline stack.
    """

    def __init__(self, knowledge, llm, judge=None, settings=None):
        self.knowledge = knowledge
        self.llm = llm
        self.judge = judge
        self.settings = settings
        #: Last run's report, for the API to surface next to the dataset.
        self.last_report: GenerationReport | None = None

    # ---- public API --------------------------------------------------------
    def generate(self, *, scopes: Sequence[str] | None = None, n_cases: int = 20,
                 include_unanswerable: bool = True, unanswerable_ratio: float = 0.25,
                 include_tool_cases: bool = False, tools: Sequence[Any] | None = None,
                 seed: Any = None, name: str = "",
                 progress: Callable[[int, int, str], None] | None = None) -> Dataset:
        """Generate up to `n_cases` cases. Returns fewer only when validation
        or the corpus could not honestly supply them.

        The mix is budgeted up front rather than filled opportunistically, so a
        dataset's shape does not depend on which generation calls happened to
        succeed: tool cases first (they are capped by the number of tools),
        then `unanswerable_ratio` of the remainder, then grounded Q&A.
        """
        n_cases = max(0, int(n_cases))
        rng = random.Random(seed)
        judge_ok = bool(self.judge is not None and getattr(self.judge, "available", False))
        report = GenerationReport(
            requested=n_cases, seed=seed,
            judge=getattr(self.judge, "name", "") if judge_ok else "")
        self.last_report = report

        tool_specs = [s for s in (_tool_spec(t) for t in (tools or [])) if s]
        n_tool = 0
        if include_tool_cases and tool_specs and n_cases:
            n_tool = min(len(tool_specs), max(1, round(n_cases * TOOL_SHARE)))
        remaining = max(0, n_cases - n_tool)
        ratio = min(max(float(unanswerable_ratio), 0.0), 1.0)
        n_unanswerable = round(remaining * ratio) if include_unanswerable else 0
        n_grounded = remaining - n_unanswerable

        ticker = _Ticker(progress, n_cases)
        ticker("collecting passages")
        passages = self._collect_passages(scopes)
        report.passages = len(passages)
        report.documents = len({p.doc_id for p in passages})

        cases: list[TestCase] = []
        seen: list[str] = []                       # normalised questions, for dedup

        if not passages:
            log.warning("no usable passages in scopes %s; nothing to generate",
                        list(scopes or DEFAULT_SCOPES))
            report.drop("empty_corpus")
        else:
            if n_grounded:
                cases += self._grounded_cases(
                    self._sample(rng, passages, n_grounded), n_grounded,
                    report, seen, ticker)
            if n_unanswerable:
                cases += self._unanswerable_cases(
                    passages, n_unanswerable, rng, report, seen, ticker)

        if n_tool:
            cases += self._tool_cases(tool_specs, n_tool, rng, report, seen, ticker)

        ticker(f"done: {len(cases)} cases")
        return Dataset(name=name or f"Generated {time.strftime('%Y-%m-%d %H:%M')}",
                       description=report.summary(), cases=cases)

    # ---- corpus ------------------------------------------------------------
    def _collect_passages(self, scopes: Sequence[str] | None) -> list[_Passage]:
        """Every usable chunk in the requested scopes, in stored order.

        Read through `list()`/`get()` and sliced by the stored chunk offsets
        rather than pulled from `search_chunks`, deliberately. Search needs a
        query, and any query we invented would bias the sample toward whatever
        the embedder likes — the resulting dataset would then measure retrieval
        on the passages retrieval already finds easy. Offsets give the exact
        text the retriever would return for that chunk, which is what
        `reference_context` has to be for groundedness to mean anything.
        """
        out: list[_Passage] = []
        for scope in (scopes or DEFAULT_SCOPES):
            try:
                docs = self.knowledge.list(scope, limit=DOC_LIMIT)
            except Exception as exc:              # noqa: BLE001 — unknown scope, backend
                log.warning("could not list knowledge scope %r: %s", scope, exc)
                continue
            for doc in docs or []:
                try:
                    out.extend(self._passages_of(scope, doc))
                except Exception as exc:          # noqa: BLE001 — one bad doc, not the run
                    log.warning("skipping document %s: %s", doc.get("id", "?"), exc)
        return out

    def _passages_of(self, scope: str, doc: dict) -> list[_Passage]:
        if not doc.get("content"):
            doc = self.knowledge.get(scope, doc["id"])
        content = doc.get("content") or ""
        doc_id, title = doc.get("id", ""), doc.get("title", "")
        metas = [m for m in (doc.get("chunks") or [])
                 if isinstance(m, dict) and "start_char" in m and "end_char" in m]

        if not metas:
            # Pre-chunk-metadata documents: treat the head as one passage rather
            # than dropping the document, which would silently exclude older
            # material from every dataset generated after an upgrade.
            text = content[:MAX_PASSAGE_CHARS].strip()
            return ([_Passage(f"{doc_id}#c0", doc_id, scope, title, "", text)]
                    if len(text) >= MIN_PASSAGE_CHARS else [])

        out: list[_Passage] = []
        for meta in metas:
            text = content[int(meta["start_char"]):int(meta["end_char"])].strip()
            if len(text) < MIN_PASSAGE_CHARS:
                continue
            out.append(_Passage(
                chunk_id=f"{doc_id}#c{meta.get('index', 0)}", doc_id=doc_id, scope=scope,
                title=title, section=" > ".join(meta.get("heading_path") or []),
                text=text[:MAX_PASSAGE_CHARS]))
        return out

    @staticmethod
    def _sample(rng: random.Random, passages: Sequence[_Passage], n: int) -> list[_Passage]:
        """Round-robin across documents, shuffled within each.

        Uniform sampling over chunks hands a 200-chunk manual four times the
        weight of fifty short notes, and a dataset that is 80% one document
        measures that document. Round-robin spreads the questions over the
        corpus first and only doubles up on a document once every other one has
        contributed.
        """
        want = min(len(passages), max(0, int(round(n * OVERSAMPLE))) or len(passages))
        buckets: dict[str, list[_Passage]] = {}
        for p in passages:
            buckets.setdefault(p.doc_id, []).append(p)
        order = sorted(buckets)                    # sort first: dict order is
        rng.shuffle(order)                         # insertion order, seed must win
        for doc_id in order:
            rng.shuffle(buckets[doc_id])

        picked: list[_Passage] = []
        depth = 0
        while len(picked) < want:
            added = False
            for doc_id in order:
                if depth < len(buckets[doc_id]):
                    picked.append(buckets[doc_id][depth])
                    added = True
                    if len(picked) >= want:
                        break
            if not added:
                break
            depth += 1
        return picked

    # ---- grounded cases ----------------------------------------------------
    def _grounded_cases(self, candidates: Sequence[_Passage], n: int,
                        report: GenerationReport, seen: list[str],
                        ticker: _Ticker) -> list[TestCase]:
        cases: list[TestCase] = []
        for passage in candidates:
            if len(cases) >= n:
                break
            raw = self._ask(QA_SYSTEM, self._qa_prompt(passage), max_tokens=700)
            if not isinstance(raw, dict):
                report.llm_failures += 1
                report.drop("malformed_reply")
                continue

            question = _clean(raw.get("question"))
            answer = _clean(raw.get("answer"))
            if not question or not answer:
                report.drop("empty_reply")
                continue
            if len(question.split()) < 4:
                report.drop("trivial_question", question)
                continue
            if _META_RE.search(question):
                report.drop("self_referential_question", question)
                continue
            if _is_duplicate(question, seen):
                report.drop("duplicate", question)
                continue

            ok, why = self._validate(question, answer, passage)
            if not ok:
                report.drop(why, f"{question} :: {answer}")
                continue

            seen.append(_normalise(question))
            cases.append(TestCase(
                input=question, expected_output=answer,
                reference_context=[passage.text], source_ref=passage.chunk_id,
                origin="generated",
                tags=["generated", "grounded", f"scope:{passage.scope}"],
                # Correctness is scored against the reference, groundedness
                # against the retrieved context, and context relevance against
                # the question — all three are meaningful here, which is exactly
                # what makes grounded cases the backbone of the suite.
                metrics=[CORRECTNESS, RELEVANCE, HALLUCINATION, CONTEXT_RELEVANCE],
                notes=f"Generated from {passage.title!r}"
                      + (f" § {passage.section}" if passage.section else "")))
            report.grounded += 1
            ticker.step(f"grounded case {report.grounded}/{n}")
        if len(cases) < n:
            log.info("grounded generation produced %s of %s requested cases", len(cases), n)
        return cases

    def _qa_prompt(self, passage: _Passage) -> str:
        where = f" § {passage.section}" if passage.section else ""
        return (f"Document: {passage.title}{where}\n\nPassage:\n{passage.text}\n\n"
                "Write one question and its reference answer as JSON.")

    # ---- validation --------------------------------------------------------
    def _validate(self, question: str, answer: str, passage: _Passage) -> tuple[bool, str]:
        """(ok, drop_reason). Cheap deterministic check first, judge second.

        The deterministic check is not a formality — it catches the common
        failure outright (the model answers from its own knowledge of the
        subject rather than from the passage) at zero cost, and it runs on the
        offline stack where there is no judge at all. The judge is asked only
        about what the token check cannot see: whether a well-worded paraphrase
        actually says what the passage says.
        """
        support = _support_fraction(answer, passage.text)
        if support < SUPPORT_THRESHOLD:
            return False, "unsupported_answer"
        if not _numbers_supported(answer, passage.text):
            # Numbers are where hallucination is both most likely and most
            # damaging, and unlike prose they can be checked exactly.
            return False, "unsupported_number"

        if self.judge is None or not getattr(self.judge, "available", False):
            return True, ""
        prompt = (f"PASSAGE:\n{passage.text}\n\nQUESTION: {question}\n\n"
                  f"REFERENCE ANSWER: {answer}")
        try:
            verdict = self.judge.score(task=VALIDATE_TASK, prompt=prompt, max_tokens=300)
        except Exception as exc:                  # noqa: BLE001 — includes JudgeError
            log.warning("judge validation unavailable (%s); keeping the "
                        "deterministic verdict", exc)
            return True, ""
        if not _truthy(verdict.get("supported"), default=True):
            return False, "judge_unsupported"
        if not _truthy(verdict.get("answerable"), default=True):
            return False, "judge_unanswerable"
        return True, ""

    # ---- unanswerable cases ------------------------------------------------
    def _unanswerable_cases(self, passages: Sequence[_Passage], n: int,
                            rng: random.Random, report: GenerationReport,
                            seen: list[str], ticker: _Ticker) -> list[TestCase]:
        """Near-miss questions the corpus cannot answer.

        Generated in batches from a *profile* of the corpus (several documents at
        once) rather than one chunk at a time. Shown a single passage, models
        write questions about the neighbouring paragraph — which the corpus
        usually does answer, making the case a false negative that punishes a
        correct system for answering correctly. Shown the shape of the whole
        corpus, they aim at its edges instead.
        """
        cases: list[TestCase] = []
        pool = list(passages)

        for attempt in range(2):                   # one retry, then live with fewer
            if len(cases) >= n:
                break
            # Reshuffled per attempt so the retry shows the model a different
            # slice of the corpus; re-asking with the identical profile mostly
            # returns the questions we just rejected.
            rng.shuffle(pool)
            profile = self._corpus_profile(pool, rng)
            raw = self._ask(UNANSWERABLE_SYSTEM,
                            f"{profile}\n\nWrite {n - len(cases) + 2} questions this "
                            "knowledge base does NOT answer, as JSON.",
                            max_tokens=900)
            items = raw.get("questions") if isinstance(raw, dict) else None
            if not isinstance(items, list):
                report.llm_failures += 1
                report.drop("malformed_reply")
                continue

            for item in items:
                if len(cases) >= n:
                    break
                if isinstance(item, str):
                    item = {"question": item}
                if not isinstance(item, dict):
                    report.drop("malformed_reply")
                    continue
                question = _clean(item.get("question"))
                why = _clean(item.get("why_unanswerable"))[:160]
                if len(question.split()) < 4:
                    report.drop("trivial_question", question)
                    continue
                if _META_RE.search(question):
                    report.drop("self_referential_question", question)
                    continue
                if _is_duplicate(question, seen):
                    report.drop("duplicate", question)
                    continue
                if self._looks_answerable(question):
                    report.drop("actually_answerable", question)
                    continue

                seen.append(_normalise(question))
                cases.append(TestCase(
                    input=question, expected_output="", expect_abstention=True,
                    origin="generated",
                    tags=["generated", "unanswerable", "adversarial"],
                    # No correctness: there is no reference answer to be correct
                    # against, and scoring an abstention as 0.0 correctness would
                    # penalise exactly the behaviour under test. Hallucination
                    # carries the case; relevance checks the refusal engages with
                    # the question instead of emitting a canned non-answer.
                    metrics=[HALLUCINATION, RELEVANCE],
                    notes=why or "Adjacent to the corpus but not covered by it."))
                report.unanswerable += 1
                ticker.step(f"unanswerable case {report.unanswerable}/{n}")
            if attempt and len(cases) < n:
                log.info("unanswerable generation produced %s of %s", len(cases), n)
        return cases

    @staticmethod
    def _corpus_profile(pool: Sequence[_Passage], rng: random.Random,
                        max_docs: int = 6) -> str:
        """Titles plus short excerpts from distinct documents."""
        picked: dict[str, _Passage] = {}
        for p in pool:
            picked.setdefault(p.doc_id, p)
            if len(picked) >= max_docs:
                break
        parts = ["Knowledge base contents:"]
        for p in picked.values():
            where = f" § {p.section}" if p.section else ""
            parts.append(f"\n[{p.title}{where}]\n{p.text[:600]}")
        return "\n".join(parts)

    def _looks_answerable(self, question: str) -> bool:
        """Reject a 'unanswerable' candidate the corpus in fact covers.

        Two checks, cheap first. Retrieval is run through the same service the
        system under test uses, so what is examined is what that system would
        actually see — a question the retriever cannot find anything for is
        unanswerable in the only sense the eval cares about.
        """
        try:
            hits = self.knowledge.search_chunks(question, k=3) or []
        except Exception as exc:                  # noqa: BLE001 — no retrieval, no check
            log.debug("leak check skipped (%s)", exc)
            return False
        if not hits:
            return False

        texts = [h.get("text") or h.get("excerpt") or "" for h in hits]
        if any(_support_fraction(question, t) >= LEAK_THRESHOLD for t in texts):
            return True

        if self.judge is None or not getattr(self.judge, "available", False):
            return False
        joined = "\n\n".join(f"[{i}] {t[:1200]}" for i, t in enumerate(texts, start=1))
        try:
            verdict = self.judge.score(task=LEAK_TASK,
                                       prompt=f"QUESTION: {question}\n\nPASSAGES:\n{joined}",
                                       max_tokens=250)
        except Exception as exc:                  # noqa: BLE001 — includes JudgeError
            log.debug("judge leak check unavailable (%s)", exc)
            return False
        return _truthy(verdict.get("answerable"), default=False)

    # ---- tool cases --------------------------------------------------------
    def _tool_cases(self, specs: Sequence[dict], n: int, rng: random.Random,
                    report: GenerationReport, seen: list[str],
                    ticker: _Ticker) -> list[TestCase]:
        cases: list[TestCase] = []
        order = list(specs)
        rng.shuffle(order)
        for i in range(n):
            spec = order[i % len(order)]
            raw = self._ask(TOOL_SYSTEM, _tool_prompt(spec), max_tokens=500)
            if not isinstance(raw, dict):
                report.llm_failures += 1
                report.drop("malformed_reply")
                continue
            prompt = _clean(raw.get("prompt") or raw.get("input"))
            if len(prompt.split()) < 3:
                report.drop("trivial_prompt", prompt)
                continue
            if _is_duplicate(prompt, seen):
                report.drop("duplicate", prompt)
                continue

            args = _clean_args(raw.get("args"), spec)
            seen.append(_normalise(prompt))
            cases.append(TestCase(
                input=prompt, expected_tools=[spec["name"]],
                expected_tool_args={spec["name"]: args} if args else {},
                origin="generated", tags=["generated", "tool", f"tool:{spec['name']}"],
                metrics=[TOOL_CORRECTNESS],
                notes=f"Should call {spec['name']}."))
            report.tool += 1
            ticker.step(f"tool case {report.tool}/{n}")
        return cases

    # ---- llm plumbing ------------------------------------------------------
    def _ask(self, system: str, prompt: str, max_tokens: int = 800) -> Any:
        """One generation call. Returns None instead of raising, ever.

        Generation is a loop over dozens of independent calls; letting one
        provider hiccup or one unbalanced brace end the run would throw away
        every case already paid for. The caller counts the None and moves on.
        """
        messages = [{"role": "user", "content": prompt}]
        try:
            if hasattr(self.llm, "complete_json"):
                return self.llm.complete_json(system, messages, max_tokens=max_tokens)
            return extract_json(self.llm.complete(system, messages, max_tokens=max_tokens))
        except Exception as exc:                  # noqa: BLE001 — LLMError, ValueError, network
            log.warning("generation call failed: %s", exc)
            return None


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------
def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _normalise(text: str) -> str:
    """Lowercased, punctuation-free form used for duplicate comparison."""
    return " ".join(_WORD_RE.findall((text or "").lower()))


def _stem(word: str) -> str:
    """Crude plural fold. Enough to match 'retries'/'retry' and 'days'/'day';
    a real stemmer is a dependency, and this only feeds a ratio."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _content_tokens(text: str) -> set[str]:
    return {_stem(w) for w in _WORD_RE.findall((text or "").lower())
            if w not in _STOPWORDS and len(w) > 2}


def _support_fraction(claim: str, source: str) -> float:
    """Share of `claim`'s content words that appear in `source`.

    A blunt instrument on purpose: it is a *filter*, not a score. Its job is to
    catch the answer that was written from the model's own knowledge, where the
    named entities and numbers simply are not in the passage. Judging nuance is
    the judge's job.
    """
    tokens = _content_tokens(claim)
    if not tokens:
        return 0.0
    present = _content_tokens(source)
    return len(tokens & present) / len(tokens)


def _numbers_supported(claim: str, source: str) -> bool:
    """Every number in the claim must appear in the source.

    Exact, unlike the word check: "retried three times" becoming "retried five
    times" is the single most damaging generated-case defect, it is invisible to
    a token-overlap ratio, and there is no legitimate reason for a grounded
    reference answer to contain a figure its passage does not.
    """
    claimed = {n.replace(",", "") for n in _NUM_RE.findall(claim or "")}
    if not claimed:
        return True
    available = {n.replace(",", "") for n in _NUM_RE.findall(source or "")}
    return claimed <= available


def _is_duplicate(question: str, seen: Sequence[str]) -> bool:
    """Near-duplicate detection over normalised questions.

    Neighbouring chunks repeat content, so unfiltered generation produces the
    same question three times — which inflates the case count while narrowing
    what is actually measured, and weights whatever was duplicated in the
    aggregate scores.
    """
    candidate = _normalise(question)
    if not candidate:
        return True
    for prior in seen:
        if candidate == prior:
            return True
        matcher = difflib.SequenceMatcher(None, candidate, prior)
        # quick_ratio is an upper bound on ratio and much cheaper; skip the real
        # comparison whenever it already rules a match out.
        if matcher.quick_ratio() >= DUPLICATE_RATIO and matcher.ratio() >= DUPLICATE_RATIO:
            return True
    return False


def _truthy(value: Any, *, default: bool) -> bool:
    """Judges answer with booleans, "yes"/"no", or 0/1 depending on the model."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "yes", "y", "1", "supported", "answerable"):
            return True
        if text in ("false", "no", "n", "0", "unsupported", "unanswerable"):
            return False
    return default


# ---------------------------------------------------------------------------
# tool descriptors
# ---------------------------------------------------------------------------
def _tool_spec(tool: Any) -> dict[str, Any] | None:
    """Normalise a tool descriptor: dict, or any object with name/description.

    Callers hand over whatever their tool registry holds — an OpenAI-style
    function schema, CodeForge's own tool objects, or a hand-written dict — and
    a generator that only accepted one of those would be unusable from the API.
    """
    if isinstance(tool, str):
        return {"name": tool, "description": "", "parameters": {}}
    get = (tool.get if isinstance(tool, dict) else lambda k, d=None: getattr(tool, k, d))
    if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
        return _tool_spec(tool["function"])       # OpenAI-style {"type","function"}
    name = str(get("name") or "").strip()
    if not name:
        return None
    params = get("parameters") or get("input_schema") or get("args") or get("schema") or {}
    return {"name": name, "description": str(get("description") or "").strip(),
            "parameters": params if isinstance(params, dict) else {}}


def _tool_prompt(spec: dict) -> str:
    params = spec.get("parameters") or {}
    rendered = json.dumps(params, indent=2, default=str)[:1500] if params else "(none declared)"
    return (f"Tool: {spec['name']}\nDescription: {spec.get('description') or '(none)'}\n"
            f"Parameters schema:\n{rendered}\n\n"
            "Write the user request and expected arguments as JSON.")


def _clean_args(args: Any, spec: dict) -> dict[str, Any]:
    """Keep only arguments the tool actually declares.

    An invented argument name is poison of the same kind as an unsupported
    answer: `tool_correctness` compares argument dicts structurally, so one
    hallucinated key fails every correct run forever. When the tool declares no
    schema there is nothing to check against, so the model's args are kept as-is
    and the case is only as good as the tool description.
    """
    if not isinstance(args, dict):
        return {}
    props = (spec.get("parameters") or {}).get("properties")
    if isinstance(props, dict) and props:
        return {k: v for k, v in args.items() if k in props}
    return dict(args)
