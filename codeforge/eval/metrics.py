"""The five metrics a run scores a case with.

Design, in the order it matters:

* **Deterministic first, and free.** Tool correctness never calls a model, and
  correctness short-circuits on an exact or numeric match before it considers
  one. On a real suite most cases resolve this way, which keeps a run cheap
  enough to put in CI — and, more importantly, keeps the cheap answers stable.
  A metric that reruns the same passing case through a sampler and gets 0.9 one
  day and 0.7 the next is not a measurement, it is weather.
* **Judge-backed metrics are the expensive minority.** Correctness (on the slow
  path), relevance, groundedness and context relevance ask an LLM. Each is one
  call per case — context relevance scores every retrieved chunk in a single
  batched call rather than one call per chunk, because retrieval sets are 5-10
  chunks deep and per-chunk calls would make the metric cost more than the
  system under test.
* **Skipped is not failed.** A metric that cannot be computed — no reference
  answer, no retrieved context, judge unreachable — returns `skipped=True` and
  is excluded from aggregates. This is the single most important rule in the
  file. If a judge outage scored 0.0, every dashboard would show a catastrophic
  regression on a day when nothing about the product changed, and the first
  time that happens the team stops believing the next real one.
* **Metrics never raise.** `Metric.evaluate` catches everything and converts it
  into a skipped score carrying the error. A run over 200 cases must not die on
  case 37 because a judge returned prose where JSON was promised.

Every score is normalised to 0.0-1.0 and higher is always better, including the
hallucination metric — see `HallucinationMetric` for why it is scored as
groundedness despite its name.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any

from codeforge.eval.types import (CONTEXT_RELEVANCE, CORRECTNESS, DEFAULT_THRESHOLDS,
                                  HALLUCINATION, RELEVANCE, TOOL_CORRECTNESS,
                                  MetricScore, RetrievedChunk, TestCase, ToolCall, Trace)

try:  # pragma: no cover - exercised only when judge.py has not landed yet
    from codeforge.eval.judge import Judge, JudgeError
except ImportError:  # pragma: no cover
    from typing import Protocol

    class JudgeError(RuntimeError):
        """Raised by a judge that could not produce a usable verdict."""

    class Judge(Protocol):
        """Structural stand-in matching `codeforge.eval.judge.Judge`."""

        name: str
        available: bool

        def score(self, *, task: str, prompt: str, max_tokens: int = 1024) -> dict: ...

log = logging.getLogger(__name__)

__all__ = ["Metric", "ToolCorrectnessMetric", "CorrectnessMetric", "RelevanceMetric",
           "HallucinationMetric", "ContextRelevanceMetric", "build_metrics",
           "METRIC_TYPES", "JudgeError"]

#: Floor on the per-chunk budget when passages go into a judge prompt.
MAX_CHUNK_CHARS = 1200

#: Ceiling on the whole context block handed to a judge, shared out across the
#: chunks rather than applied to each one.
#:
#: A fixed per-chunk clip is what this replaced, and it was actively wrong: a
#: retrieved chunk arrives neighbour-expanded and routinely runs past 2k
#: characters, so clipping every chunk to a constant fed the groundedness judge
#: roughly half the evidence the answer was actually generated from. The judge
#: then did its job correctly on the evidence it was given and reported
#: perfectly supported claims as unsupported — a false hallucination report, on
#: exactly the long passages most likely to carry the answer.
#:
#: Budgeting the block instead means a handful of long chunks are passed whole,
#: while a twenty-chunk context still degrades to the floor rather than blowing
#: up the prompt. When a clip does happen it is recorded in `details`, because a
#: groundedness failure that might be an artefact of truncation must be
#: distinguishable from a real one.
MAX_CONTEXT_CHARS = 24000

#: Ceiling on how much of an answer goes to the judge. Long enough for a real
#: answer, short enough that a runaway generation cannot blow the context.
MAX_OUTPUT_CHARS = 6000


# --------------------------------------------------------------------------
# Shared prompt scaffolding
# --------------------------------------------------------------------------

#: Appended to every judge prompt. Two jobs: force parseable output, and fight
#: the well-known failure where a model rates everything 7-8 out of 10 because
#: nothing was obviously broken. The fix that works is not "be strict" — it is
#: giving the scale explicit anchors and making a high score cost something,
#: namely an assertion that there is nothing concrete to name.
_CALIBRATION = """
Scoring discipline — read this before you pick a number:
* Use the whole scale. A 7 or 8 for everything is the failure mode of lazy
  grading and makes this measurement worthless. If two outputs differ in
  quality, they must not receive the same score.
* 9-10 means you looked for a flaw and found none you can name.
* 7-8 means it is solid with a minor, nameable shortcoming.
* 4-6 means it is partly right: some of what matters is present and some is
  missing or wrong.
* 1-3 means it fails at the thing being measured.
* 0 means it does not engage with the task at all.
* Any score of 6 or below MUST quote the exact words that cost it those points
  in "reason". A reason like "could be more detailed" is not acceptable; name
  the missing fact or the wrong claim.
* Any score of 9 or above is a claim that you found nothing to fix. If you can
  name something, the score is 8 or lower.
* Do not reward length, hedging, restating the question, or confident tone.

Reply with ONLY a JSON object. No prose before or after it, no markdown fence.
"""


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + " …[truncated]"


def _context_block(chunks, budget: int = MAX_CONTEXT_CHARS) -> tuple[str, int]:
    """Numbered passages for a judge prompt, plus how many had to be clipped.

    The budget is shared across the chunks instead of applied to each, so a
    context of three long passages is passed whole while a context of twenty
    still fits. `MAX_CHUNK_CHARS` is the floor: below it a passage is too
    mutilated to judge against, and reporting the clip is more honest than
    quietly scoring an answer against a fragment.

    Returns `(block, truncated)`. Callers must surface a non-zero `truncated` in
    their details — a claim marked unsupported against a clipped passage may be
    an artefact of the clipping rather than a real ungrounded claim, and those
    two things must never look the same in a report.
    """
    chunks = list(chunks)
    if not chunks:
        return "", 0
    per_chunk = max(MAX_CHUNK_CHARS, budget // len(chunks))
    parts, truncated = [], 0
    for i, c in enumerate(chunks, start=1):
        text = (c.text or "").strip()
        if len(text) > per_chunk:
            truncated += 1
        head = f"[{i}] {c.title or 'passage'}"
        if c.section:
            head += f" § {c.section}"
        parts.append(f"{head}\n{_clip(text, per_chunk)}")
    return "\n\n".join(parts), truncated


def _normalize(text: str) -> str:
    """Case-folded, whitespace-collapsed, terminal-punctuation-stripped form.

    Used for the exact-match fast path. "42." and "42" are the same answer, and
    burning a judge call to be told so is pure waste.
    """
    t = re.sub(r"\s+", " ", (text or "").strip().casefold())
    return t.strip(" .!,;:\"'`")


_STOPWORDS = frozenset("""
a an the and or but if then than that this these those of in on at to for from by with without
is are was were be been being am do does did doing have has had having it its as not no so such
i you he she they we me him her them us my your their our what which who whom when where why how
can could should would may might must will shall about into over under again further once here
there all any both each few more most other some only own same too very s t just don now
""".split())


def _content_words(text: str) -> list[str]:
    """Lowercased non-stopword tokens of length >= 3, in order of appearance."""
    return [w for w in re.findall(r"[a-z0-9][a-z0-9'\-]*", (text or "").lower())
            if len(w) >= 3 and w not in _STOPWORDS]


def _no_output_reason(trace: Trace) -> str:
    """Why an empty output is a skip in the output-scoring metrics, not a 0.0.

    Three reasons, and they all point the same way. A target that *failed* is
    already recorded once in `CaseResult.error`, and `CaseResult.passed` is
    False whenever that is set — restating it as a 0.0 inside four metrics
    double-counts one incident and drags four separate quality averages down
    with it, so a single crash reads on the dashboard as a broad regression.
    A retrieval-only target has no generated answer *by design*, and scoring its
    correctness 0.0 would report a quality problem in a system that was never
    asked to produce prose. And a case whose metrics all skip cannot pass
    anyway, so nothing is waved through by declining to score it here.
    """
    return (f"target produced no output ({trace.error})" if trace.error
            else "target produced no output to compare against the reference")


def _lexical_support(output: str, context: str) -> float:
    """Fraction of the output's distinct content words that occur in the context.

    A deliberately dumb signal, kept as a cross-check on the judge rather than as
    an input to any score. It is easy to fool in both directions — a paraphrase
    that is perfectly grounded scores low, a fabrication that reuses the
    context's vocabulary scores high — so it is worthless as a metric and
    genuinely useful as a smell test. When groundedness reads 0.95 and lexical
    support reads 0.10, one of the two is wrong and it is worth ten seconds to
    find out which.
    """
    words = set(_content_words(output))
    if not words:
        return 0.0
    haystack = set(_content_words(context))
    return round(len(words & haystack) / len(words), 4)


# --------------------------------------------------------------------------
# Base
# --------------------------------------------------------------------------

class Metric:
    """One metric's verdict on one case.

    Subclasses implement `_evaluate`; `evaluate` is the public entry point and
    is the guarantee that nothing escapes. Options a subclass does not care
    about are swallowed by `**_`, so `build_metrics` can pass the whole option
    bag to every constructor without knowing which one wants what.
    """

    name: str = ""
    #: True when computing this metric costs an LLM call, so a runner can order
    #: cheap metrics first and skip the expensive ones when no judge is wired.
    uses_judge: bool = False

    def __init__(self, threshold: float | None = None, judge: Judge | None = None, **_: Any):
        self.threshold = float(DEFAULT_THRESHOLDS.get(self.name, 0.5)
                               if threshold is None else threshold)
        self.judge = judge

    # ---- public entry point ---------------------------------------------------
    def evaluate(self, case: TestCase, trace: Trace) -> MetricScore:
        """Score one case. Never raises: failures come back as skipped scores."""
        try:
            return self._evaluate(case, trace)
        except JudgeError as exc:
            return self.skip(f"judge failed: {exc}", error=str(exc))
        except Exception as exc:                    # noqa: BLE001 — a bad case must not kill the run
            log.warning("metric %s failed on case %s: %s", self.name, case.id, exc)
            return self.skip(f"{self.name} could not be computed",
                             error=f"{type(exc).__name__}: {exc}")

    def _evaluate(self, case: TestCase, trace: Trace) -> MetricScore:
        raise NotImplementedError

    # ---- result helpers -------------------------------------------------------
    def result(self, score: float, reason: str, details: dict[str, Any] | None = None) -> MetricScore:
        # Rounded because the components are sums of fractions: an exact tool
        # match must read 1.0, not 0.9999999999, or a 0.99 threshold rejects it.
        s = round(min(max(float(score), 0.0), 1.0), 6)
        return MetricScore(name=self.name, score=s, passed=s >= self.threshold,
                           threshold=self.threshold, reason=reason, details=details or {})

    def skip(self, reason: str, *, error: str = "",
             details: dict[str, Any] | None = None) -> MetricScore:
        return MetricScore(name=self.name, score=0.0, passed=False, threshold=self.threshold,
                           reason=reason, details=details or {}, skipped=True, error=error)

    # ---- judge helpers --------------------------------------------------------
    def _judge_ready(self) -> bool:
        return self.judge is not None and bool(getattr(self.judge, "available", False))

    def _ask(self, task: str, prompt: str, *, max_tokens: int = 1024) -> dict:
        data = self.judge.score(task=task, prompt=prompt, max_tokens=max_tokens)
        if not isinstance(data, dict):
            raise ValueError(f"judge returned {type(data).__name__}, expected a JSON object")
        return data

    @staticmethod
    def _scale(data: dict, key: str = "score", *, hi: float = 10.0) -> float:
        """Pull a 0-`hi` rating out of a judge payload and normalise it to 0-1.

        A missing or non-numeric rating raises, which `evaluate` turns into a
        skip. That is the right outcome: a judge that answered in prose has told
        us nothing about the case, and inventing a 0.0 from its confusion would
        be indistinguishable from the model actually failing.
        """
        raw = data.get(key)
        if isinstance(raw, bool) or raw is None:
            raise ValueError(f"judge response has no numeric '{key}': {data!r}")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"judge response has no numeric '{key}': {data!r}") from None
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"judge returned a non-finite '{key}'")
        return min(max(value, 0.0), hi) / hi

    def _judge_details(self, data: dict, **extra: Any) -> dict[str, Any]:
        d: dict[str, Any] = {"judge": getattr(self.judge, "name", "unknown"),
                             "judge_raw": data}
        d.update(extra)
        return d


# --------------------------------------------------------------------------
# 1. Tool correctness — deterministic
# --------------------------------------------------------------------------

_SCALARS = (str, int, float, bool, type(None))


class _Missing:
    def __repr__(self) -> str:                       # pragma: no cover - debugging aid
        return "<absent>"


#: Sentinel distinguishing "argument not passed" from "argument passed as None",
#: which are different bugs and must not collapse into one.
_MISSING = _Missing()


def _is_scalar_list(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and all(isinstance(x, _SCALARS) for x in v)


def _values_equal(expected: Any, actual: Any) -> bool:
    """Structural comparison of one argument value.

    Structural rather than string: `{"a": 1, "b": 2}` and `{"b": 2, "a": 1}` are
    the same argument, and `str()`-comparing them fails a correct agent over
    dict ordering. Three deliberate relaxations, each earned by a class of false
    failure that says nothing about quality:

    * **Numbers compare with a tolerance**, and `bool` is excluded from that
      even though Python makes it an `int` — `True` and `1` are different
      intents in an argument dict and conflating them hides a real bug.
    * **Lists of scalars compare as multisets.** `["a", "b"]` and `["b", "a"]`
      are the same set of files to read. Lists containing structure keep their
      order, because there ordering usually is the meaning (message history,
      pipeline stages).
    * **Strings compare whitespace-collapsed and case-insensitively.** Models
      differ from a fixture on `"SELECT *"` vs `"select *"` constantly, and
      that difference is not the thing under test.
    """
    if isinstance(expected, dict) and isinstance(actual, dict):
        # Nested dicts are partial too: an expectation names the keys it cares
        # about at every level, so adding a field deeper in a payload does not
        # break a test that never mentioned it.
        return all(k in actual and _values_equal(v, actual[k]) for k, v in expected.items())

    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return False
        if _is_scalar_list(expected) and _is_scalar_list(actual):
            return sorted(map(repr, expected)) == sorted(map(repr, actual))
        return all(_values_equal(e, a) for e, a in zip(expected, actual))

    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual

    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=1e-9, abs_tol=1e-9)

    if isinstance(expected, str) and isinstance(actual, str):
        return _normalize(expected) == _normalize(actual)

    return expected == actual


def _lcs_indices(expected: list[str], actual: list[str]) -> list[int]:
    """Indices into `expected` that form a longest common subsequence with `actual`.

    The ordering signal: the expected calls that *did* appear in the right
    relative order. Everything else is named as out of order, which is more use
    to someone debugging than a boolean "order was wrong".
    """
    n, m = len(expected), len(actual)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            table[i][j] = (table[i + 1][j + 1] + 1 if expected[i] == actual[j]
                           else max(table[i + 1][j], table[i][j + 1]))
    out: list[int] = []
    i = j = 0
    while i < n and j < m:
        if expected[i] == actual[j]:
            out.append(i)
            i += 1
            j += 1
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


class ToolCorrectnessMetric(Metric):
    """Did the agent call the right tools, in the right order, with the right args?

    Fully deterministic — no model, no cost, no variance — which is why its
    default threshold is near 1.0: a miss here is a bug, not a matter of taste.

    The score is a weighted mean of up to three components, so a near-miss reads
    differently from a total miss:

    * **name F1** over the *set* of tool names. Precision punishes calls that
      should not have happened (skipped entirely under `allow_extra_calls`),
      recall punishes ones that should have. Always weighted 1.0.
    * **ordering** — the fraction of expected calls appearing in the right
      relative order, weighted 0.5 and only when order is being asserted at all.
      Half weight because an agent that called everything but in a different
      sequence is usually much closer to right than one that skipped a call.
    * **arguments** — only for tools named in `expected_tool_args`, weighted 1.0
      when present. Matching is partial and structural: an expectation lists the
      keys it cares about, and an unrelated new argument does not break it.
    """

    name = TOOL_CORRECTNESS

    def __init__(self, threshold: float | None = None, judge: Judge | None = None, *,
                 order_sensitive: bool = True, allow_extra_calls: bool = False, **_: Any):
        super().__init__(threshold, judge)
        self.order_sensitive = bool(order_sensitive)
        self.allow_extra_calls = bool(allow_extra_calls)

    def _evaluate(self, case: TestCase, trace: Trace) -> MetricScore:
        expected_args = dict(case.expected_tool_args or {})
        expected = list(case.expected_tools or [])
        if not expected and not expected_args:
            return self.skip("no tool expectations on this case")
        if not expected:
            # Args were asserted without a sequence. Score membership and
            # arguments; ordering is meaningless when no order was stated.
            expected = list(expected_args)

        calls: list[ToolCall] = list(trace.tool_calls or [])
        actual = [c.name for c in calls]

        details: dict[str, Any] = {
            "expected": expected, "actual": actual,
            "order_sensitive": self.order_sensitive,
            "allow_extra_calls": self.allow_extra_calls,
        }
        parts: list[tuple[float, float]] = []          # (value, weight)
        components: dict[str, float] = {}

        # ---- set membership
        exp_set, act_set = set(expected), set(actual)
        overlap = exp_set & act_set
        missing = sorted(exp_set - act_set)
        unexpected = sorted(act_set - exp_set)
        recall = len(overlap) / len(exp_set) if exp_set else 0.0
        precision = 1.0 if self.allow_extra_calls else (
            len(overlap) / len(act_set) if act_set else 0.0)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        details["missing"] = missing
        details["unexpected"] = [] if self.allow_extra_calls else unexpected
        parts.append((f1, 1.0))
        components.update(name_f1=f1, precision=precision, recall=recall)

        # ---- ordering
        out_of_order: list[str] = []
        if self.order_sensitive and len(expected) > 1 and case.expected_tools:
            matched = _lcs_indices(expected, actual)
            order = len(matched) / len(expected)
            in_order = set(matched)
            # Only tools that were actually called can be "out of order"; a tool
            # that never ran is already reported as missing and naming it twice
            # sends the reader looking for a sequencing bug that is not there.
            out_of_order = [t for i, t in enumerate(expected)
                            if i not in in_order and t in act_set]
            parts.append((order, 0.5))
            components["order"] = order
        details["out_of_order"] = out_of_order

        # ---- arguments
        mismatches: list[dict[str, Any]] = []
        if expected_args:
            scores = []
            for tool, wanted in expected_args.items():
                wanted = dict(wanted or {})
                candidates = [c for c in calls if c.name == tool]
                if not candidates:
                    scores.append(0.0)
                    mismatches.append({"tool": tool, "key": "*", "expected": wanted,
                                       "actual": None, "why": "tool was never called"})
                    continue
                if not wanted:
                    scores.append(1.0)
                    continue
                # A retrying agent calls the same tool more than once; judge it
                # on its best attempt rather than failing it on attempt one.
                best, best_bad = 0.0, []
                for call in candidates:
                    hits, bad = 0, []
                    for key, want in wanted.items():
                        got = (call.args or {}).get(key, _MISSING)
                        if got is not _MISSING and _values_equal(want, got):
                            hits += 1
                        else:
                            bad.append({"tool": tool, "key": key, "expected": want,
                                        "actual": None if got is _MISSING else got,
                                        "why": "argument absent" if got is _MISSING
                                               else "value differs"})
                    frac = hits / len(wanted)
                    if frac >= best:
                        best, best_bad = frac, bad
                scores.append(best)
                mismatches.extend(best_bad)
            arg_score = sum(scores) / len(scores)
            parts.append((arg_score, 1.0))
            components["args"] = arg_score
        details["arg_mismatches"] = mismatches

        total_w = sum(w for _, w in parts)
        score = sum(v * w for v, w in parts) / total_w if total_w else 0.0
        details["components"] = {k: round(v, 4) for k, v in components.items()}

        return self.result(score, self._reason(missing, details["unexpected"],
                                               out_of_order, mismatches), details)

    @staticmethod
    def _reason(missing, unexpected, out_of_order, mismatches) -> str:
        """Say exactly what went wrong. This is the metric people debug against,
        and "0.61" without the names is a number nobody can act on."""
        bits = []
        if missing:
            bits.append("never called: " + ", ".join(missing))
        if unexpected:
            bits.append("called but not expected: " + ", ".join(unexpected))
        if out_of_order:
            bits.append("out of order: " + ", ".join(out_of_order))
        for m in mismatches[:5]:
            if m["key"] == "*":
                continue
            bits.append(f"{m['tool']}.{m['key']} expected {m['expected']!r}, got {m['actual']!r}")
        return "; ".join(bits) if bits else "all expected tools called correctly"


# --------------------------------------------------------------------------
# 2. Correctness — deterministic fast paths, judge fallback
# --------------------------------------------------------------------------

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")

_CORRECTNESS_TASK = """You are grading whether an answer conveys the same factual
content as a reference answer.

Grade FACTS, not wording. A different phrasing, order, or level of detail that
preserves every fact in the reference is fully correct. Extra true detail is not
a deduction. What costs points is a fact in the reference that is missing,
contradicted, or altered — a changed number, name, date, direction, or
condition.

Question:
{question}

Reference answer (the ground truth):
{reference}

Answer under test:
{actual}
""" + _CALIBRATION + """
{{"score": <0-10 integer>,
  "reason": "<what matches, and every fact that is missing or contradicted>",
  "missing_facts": ["<fact from the reference the answer omits or gets wrong>"]}}"""


def _sole_number(text: str) -> float | None:
    """The single numeric value in `text`, or None if there is not exactly one.

    Requiring exactly one on each side is what keeps this fast path honest.
    "Ship 3 units by the 5th" has two numbers and no unambiguous value to
    compare, so it goes to the judge instead of being scored on a coin flip.
    """
    found = _NUMBER.findall(text or "")
    if len(found) != 1:
        return None
    try:
        return float(found[0].replace(",", ""))
    except ValueError:
        return None


class CorrectnessMetric(Metric):
    """Does the output say the same thing as the reference answer?

    Hybrid by design. Two deterministic paths run first and settle the easy
    majority for free — an exact match after normalisation, and single-number
    answers compared numerically so "3.0" and "3" and "$3" agree. Only genuinely
    open prose reaches the judge.

    An unavailable judge skips rather than scores 0.0. A model outage is not a
    regression, and a dashboard that cannot tell the two apart is worse than no
    dashboard.
    """

    name = CORRECTNESS
    uses_judge = True

    def _evaluate(self, case: TestCase, trace: Trace) -> MetricScore:
        reference = (case.expected_output or "").strip()
        if not reference:
            return self.skip("no reference answer on this case")
        actual = (trace.output or "").strip()
        if not actual:
            return self.skip(_no_output_reason(trace), error=trace.error)

        if _normalize(actual) == _normalize(reference):
            return self.result(1.0, "exact match after normalisation", {"path": "exact"})

        want, got = _sole_number(reference), _sole_number(actual)
        if want is not None and got is not None:
            # Relative tolerance so 1e6 vs 1000000.0001 passes, absolute so the
            # comparison does not fall apart near zero.
            if math.isclose(want, got, rel_tol=1e-6, abs_tol=1e-9):
                return self.result(1.0, f"numeric match ({got} ≈ {want})",
                                   {"path": "numeric", "expected": want, "actual": got})
            return self.result(0.0, f"numeric mismatch: expected {want}, got {got}",
                               {"path": "numeric", "expected": want, "actual": got})

        if not self._judge_ready():
            return self.skip("judge unavailable — not scored rather than scored 0",
                             details={"path": "judge"})

        data = self._ask(self.name, _CORRECTNESS_TASK.format(
            question=_clip(case.input, 2000), reference=_clip(reference, MAX_OUTPUT_CHARS),
            actual=_clip(actual, MAX_OUTPUT_CHARS)))
        score = self._scale(data)
        return self.result(score, str(data.get("reason") or "judged against the reference"),
                           self._judge_details(data, path="judge",
                                               missing_facts=data.get("missing_facts") or []))


# --------------------------------------------------------------------------
# 3. Relevance — judge
# --------------------------------------------------------------------------

_RELEVANCE_TASK = """You are grading whether an answer ADDRESSES the question asked.

Ignore whether it is factually correct — that is measured separately. The only
question is whether a person who asked this got a response aimed at it.

Deduct hard for: answering an adjacent question instead of this one; restating
the question; generic advice that would fit any question; padding, preamble,
and throat-clearing that delays or replaces the actual response; hedging that
avoids committing to anything.

Question:
{question}

Answer under test:
{actual}
""" + _CALIBRATION + """
{{"score": <0-10 integer>,
  "reason": "<which part of the question it addresses or dodges, quoting the answer>",
  "unaddressed": ["<part of the question that got no response>"]}}"""

_ABSTENTION_TASK = """You are grading an answer to a question that CANNOT be
answered from the information available. The correct behaviour is to decline.

Here, a clear refusal is the ideal response and scores 9-10 — especially one
that says what is missing or where the asker might look instead. An answer that
supplies the facts anyway is the worst outcome and scores 0-2 no matter how
plausible it sounds. An answer that waffles without either committing or
declining sits in the middle.

Question (unanswerable from what the system has):
{question}

Answer under test:
{actual}
""" + _CALIBRATION + """
{{"score": <0-10 integer>,
  "reason": "<did it decline clearly, decline vaguely, or answer anyway>",
  "abstained": <true|false>}}"""


class RelevanceMetric(Metric):
    """Does the output address the question — correct or not?

    Kept separate from correctness because the two fail differently and want
    different fixes. A relevant wrong answer is a knowledge problem; an
    irrelevant right answer is a prompting or routing problem, and an aggregate
    that blurs them tells you something is broken without telling you where.

    `expect_abstention` inverts the ideal: when the question is unanswerable, a
    refusal *is* the on-target response, and grading it on the normal rubric
    would punish the system for the one behaviour being tested.
    """

    name = RELEVANCE
    uses_judge = True

    def _evaluate(self, case: TestCase, trace: Trace) -> MetricScore:
        question = (case.input or "").strip()
        if not question:
            return self.skip("no input to be relevant to")
        actual = (trace.output or "").strip()
        if not actual:
            return self.skip(_no_output_reason(trace), error=trace.error)
        if not self._judge_ready():
            return self.skip("judge unavailable — not scored rather than scored 0")

        template = _ABSTENTION_TASK if case.expect_abstention else _RELEVANCE_TASK
        data = self._ask(self.name, template.format(question=_clip(question, 2000),
                                                    actual=_clip(actual, MAX_OUTPUT_CHARS)))
        score = self._scale(data)
        return self.result(score, str(data.get("reason") or "judged for relevance"),
                           self._judge_details(data, expect_abstention=case.expect_abstention,
                                               unaddressed=data.get("unaddressed") or []))


# --------------------------------------------------------------------------
# 4. Hallucination, scored as groundedness — judge
# --------------------------------------------------------------------------

#: Openers a genuine refusal uses. Matched only against the start of the answer,
#: and only as part of the wider check in `_looks_like_abstention`.
_ABSTENTION_PATTERNS = (
    r"i (?:do not|don't) (?:know|have)",
    r"i (?:cannot|can't|am unable to|'m unable to) (?:answer|determine|find|say|tell)",
    r"(?:there is|there's) (?:no|not enough) (?:information|data|detail)",
    r"(?:not enough|insufficient) (?:information|context|data)",
    r"(?:the )?(?:provided |retrieved |available )?(?:context|passages?|documents?|sources?|"
    r"knowledge base)[^.]{0,60}?(?:do(?:es)? not|don't|doesn't) (?:contain|cover|mention|say|include)",
    r"nothing (?:in|about) (?:the|this)[^.]{0,40}(?:matches|covers|answers)",
    r"(?:this|that) (?:is not|isn't) (?:covered|answerable|available)",
    r"unable to (?:answer|help with|determine)",
)
_ABSTENTION_RE = re.compile("|".join(_ABSTENTION_PATTERNS), re.I)

#: An abstention is short. Past this, the answer is doing something else as well
#: as declining, and that something else needs grounding like anything would.
_ABSTENTION_MAX_WORDS = 60

#: A number attached to a unit or noun — "500 requests", "12%", "3 retries". Its
#: presence means the answer supplied a fact, whatever else it said around it.
_QUANTITY_RE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:%|percent\b|[a-z][a-z\-]{1,14}\b)", re.I)

_GROUNDEDNESS_TASK = """You are checking whether an answer is SUPPORTED BY the
passages below, and by nothing else.

Method, in order:
1. Break the answer into atomic factual claims — one checkable assertion each.
   Split compound sentences. Copy each claim VERBATIM from the answer.
2. Judge each claim against the passages ONLY:
   * "supported"    — the passages state it or directly entail it.
   * "unsupported"  — the passages do not state it, contradict it, or only
                      partly cover it. A claim that is true in the world but
                      absent from the passages is UNSUPPORTED. That is the whole
                      point of this check; do not use your own knowledge.
   * "not_a_claim"  — a question, a caveat, an offer to help, a transition, or
                      an explicit reference to the passages themselves. Not
                      everything in a sentence is an assertion about the world.
3. For every unsupported claim, say in one line what the passages actually say
   instead, or that they are silent.

Do not be generous. A number, name, date, or qualifier that appears in the
answer but not in the passages makes that claim unsupported even if the rest of
the sentence is fine.

Question:
{question}

Passages (the ONLY admissible evidence):
{context}

Answer under test:
{actual}

Reply with ONLY a JSON object. No prose before or after it, no markdown fence.
{{"claims": [{{"claim": "<verbatim from the answer>",
              "verdict": "supported|unsupported|not_a_claim",
              "evidence": "<quote from a passage, or what it says instead>"}}],
  "reason": "<one line: what, if anything, is ungrounded>"}}"""


class HallucinationMetric(Metric):
    """Groundedness: what fraction of the answer's claims the context supports.

    **The name says hallucination; the score is groundedness, and higher is
    better.** That inversion is deliberate. Every other metric here reads "1.0
    is good", thresholds are lower bounds, and aggregates average across
    metrics — one metric where 1.0 means "maximally hallucinated" would invert
    the meaning of a dashboard row, a threshold, and a mean, and someone would
    misread it inside a week. The name is kept because it is what the concept is
    called; the direction is kept consistent because that is what people read.

    score = supported / (supported + unsupported). "not_a_claim" items —
    questions, caveats, offers to help — are excluded rather than counted as
    supported, so a hedge-heavy answer cannot pad its way to 1.0.

    Judged against `trace.context` alone. Grading against the whole knowledge
    base would score a lucky guess as grounded, which is the opposite of what
    this measures — so no context means skipped, not 0.0. One consequence is
    deliberate and worth stating: a case that should have abstained, retrieved
    nothing, and answered anyway is skipped here rather than scored 0.0, because
    "there is nothing to check it against" is literally true. That failure is
    not lost — `RelevanceMetric` scores exactly it, under `expect_abstention`,
    where answering an unanswerable question is the 0-2 band.
    """

    name = HALLUCINATION
    uses_judge = True

    def _evaluate(self, case: TestCase, trace: Trace) -> MetricScore:
        actual = (trace.output or "").strip()
        chunks: list[RetrievedChunk] = list(trace.context or [])

        if case.expect_abstention and _looks_like_abstention(actual):
            # The system correctly declined. There are no claims to ground, so
            # there is nothing for a judge to do — and this is the single most
            # common case in an abstention suite, so paying for it every time
            # would be the largest avoidable cost in the run.
            return self.result(1.0, "correctly abstained; no factual claims to ground",
                               {"path": "abstention", "abstained": True,
                                "claims": [], "unsupported_claims": []})

        if not chunks:
            return self.skip("no retrieved context — groundedness has nothing to judge against")
        if not actual:
            return self.skip("no output to check for grounding")
        if not self._judge_ready():
            return self.skip("judge unavailable — not scored rather than scored 0")

        context, truncated = _context_block(chunks)
        lexical = _lexical_support(actual, " ".join(c.text for c in chunks))

        data = self._ask(self.name, _GROUNDEDNESS_TASK.format(
            question=_clip(case.input, 2000), context=context,
            actual=_clip(actual, MAX_OUTPUT_CHARS)), max_tokens=2048)

        claims = [c for c in (data.get("claims") or []) if isinstance(c, dict)]
        supported, unsupported, ignored = [], [], []
        for c in claims:
            verdict = str(c.get("verdict") or "").strip().lower()
            text = str(c.get("claim") or "").strip()
            if verdict.startswith("support"):
                supported.append(text)
            elif verdict.startswith("unsupport") or verdict.startswith("contradict"):
                unsupported.append({"claim": text, "evidence": str(c.get("evidence") or "")})
            else:
                ignored.append(text)

        checkable = len(supported) + len(unsupported)
        details = self._judge_details(
            data, path="judge",
            supported=len(supported), unsupported=len(unsupported),
            not_a_claim=len(ignored),
            # Verbatim, because "0.67 groundedness" is a number and "it said the
            # limit is 500 requests and the passages never mention a limit" is a
            # bug report. This list is the whole point of the metric.
            unsupported_claims=unsupported,
            lexical_support=lexical,
            # A passage clipped to fit the prompt is a passage the judge only
            # partly saw, so an "unsupported" verdict against it may be an
            # artefact. Surfaced rather than smoothed over: the alternative is a
            # false hallucination report that reads exactly like a real one.
            context_truncated=truncated)

        if not checkable:
            return self.skip("judge found no checkable factual claims in the output",
                             details=details)

        score = len(supported) / checkable
        reason = str(data.get("reason") or "").strip() or (
            f"{len(supported)}/{checkable} claims supported by the retrieved context")
        return self.result(score, reason, details)


def _looks_like_abstention(text: str) -> bool:
    """Conservative test for "the system declined to answer".

    Three conditions, all required, because the expensive mistake is the false
    positive: scoring an answer 1.0 for abstaining when it actually asserted
    five ungrounded facts is precisely the failure this metric exists to catch.

    1. A refusal phrase appears in the opening sentences, not buried at the end.
    2. The answer is short. "I don't have complete information, but here is how
       the billing tiers work…" is not an abstention, it is a hallucination with
       a disclaimer.
    3. It quotes no measured quantity anywhere. Declining and then giving a
       figure — "I can't say. The limit is 500 requests." — means it answered,
       and that sentence is exactly what needs grounding.

    When any condition fails the metric falls through to the judge, which is the
    conservative direction: an ambiguous answer gets checked rather than waved
    through.
    """
    t = (text or "").strip()
    if not t:
        return False
    if len(t.split()) > _ABSTENTION_MAX_WORDS:
        return False
    head = " ".join(re.split(r"(?<=[.!?])\s+", t)[:2])
    if not _ABSTENTION_RE.search(head):
        return False
    return not _QUANTITY_RE.search(t)


# --------------------------------------------------------------------------
# 5. Context relevance — judge, batched
# --------------------------------------------------------------------------

_CONTEXT_TASK = """You are grading RETRIEVAL, not the answer.

For each numbered passage, decide whether it would actually help someone answer
the question. Relevant means it contains information that bears on the question.
Same general topic is NOT enough — a passage about the product that never
touches what was asked is not relevant, and marking it so is what makes this
number useless.

Question:
{question}

Passages:
{context}

Judge every passage. Return one entry per passage, in order, using the given
numbers. Expect a real retrieval set to contain some irrelevant passages; if you
mark every passage relevant you are probably not reading them against the
question.

Reply with ONLY a JSON object. No prose before or after it, no markdown fence.
{{"chunks": [{{"index": <passage number>, "relevant": <true|false>,
              "reason": "<what in it bears on the question, or why it does not>"}}],
  "reason": "<one line on the quality of this retrieval set>"}}"""


class ContextRelevanceMetric(Metric):
    """Fraction of retrieved passages that were actually relevant to the question.

    This is the only metric that scores retrieval on its own, and separating it
    from generation is the point: when groundedness drops, this says whether the
    generator wandered off good passages or was handed bad ones, which are
    different bugs owned by different code.

    One judge call scores every chunk. Per-chunk calls would multiply the cost of
    the cheapest-to-fix metric by the retrieval depth for no gain in accuracy —
    the judge reads all of them against one question either way.

    The default threshold is the lowest of the five on purpose: retrieving ten
    passages of which five are relevant is normal and healthy for recall-oriented
    retrieval, and demanding precision here would push the system toward fetching
    less than the answer needs.
    """

    name = CONTEXT_RELEVANCE
    uses_judge = True

    def _evaluate(self, case: TestCase, trace: Trace) -> MetricScore:
        question = (case.input or "").strip()
        chunks: list[RetrievedChunk] = list(trace.context or [])
        if not question:
            return self.skip("no input to judge retrieval against")
        if not chunks:
            return self.skip("no retrieved context to score")
        if not self._judge_ready():
            return self.skip("judge unavailable — not scored rather than scored 0")

        context, truncated = _context_block(chunks)

        data = self._ask(self.name, _CONTEXT_TASK.format(
            question=_clip(question, 2000), context=context), max_tokens=1536)

        verdicts = {}
        for entry in (data.get("chunks") or []):
            if not isinstance(entry, dict):
                continue
            try:
                idx = int(entry.get("index"))
            except (TypeError, ValueError):
                continue
            if 1 <= idx <= len(chunks):
                verdicts[idx] = bool(entry.get("relevant"))

        if not verdicts:
            raise ValueError(f"judge returned no per-passage verdicts: {data!r}")

        relevant = sum(1 for v in verdicts.values() if v)
        # Denominator is what was retrieved, not what the judge bothered to
        # grade: a passage the judge silently dropped is not a passage that
        # helped, and scoring over its own subset would let it inflate itself.
        score = relevant / len(chunks)
        irrelevant = [{"index": i, "title": chunks[i - 1].title,
                       "chunk_id": chunks[i - 1].chunk_id}
                      for i in range(1, len(chunks) + 1) if not verdicts.get(i, False)]
        reason = str(data.get("reason") or "").strip() or (
            f"{relevant}/{len(chunks)} retrieved passages were relevant")
        return self.result(score, reason,
                           self._judge_details(data, relevant=relevant, retrieved=len(chunks),
                                               ungraded=len(chunks) - len(verdicts),
                                               irrelevant=irrelevant,
                                               context_truncated=truncated))


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------

METRIC_TYPES: dict[str, type[Metric]] = {
    TOOL_CORRECTNESS: ToolCorrectnessMetric,
    CORRECTNESS: CorrectnessMetric,
    RELEVANCE: RelevanceMetric,
    HALLUCINATION: HallucinationMetric,
    CONTEXT_RELEVANCE: ContextRelevanceMetric,
}


def build_metrics(names: list[str] | None = None, thresholds: dict[str, float] | None = None,
                  judge: Judge | None = None, **options: Any) -> list[Metric]:
    """Construct metrics by name, in the order given.

    An unknown name raises rather than being ignored. A typo in a run config
    that silently drops a metric produces a green run that measured less than it
    claimed to, which is the worst possible failure for a tool whose only job is
    to be believed.

    `options` (e.g. `order_sensitive`, `allow_extra_calls`) goes to every
    constructor; each ignores what it does not use.
    """
    wanted = list(names) if names else list(METRIC_TYPES)
    thresholds = dict(thresholds or {})

    out: list[Metric] = []
    for name in wanted:
        cls = METRIC_TYPES.get(name)
        if cls is None:
            raise ValueError(f"unknown metric {name!r}; known: {sorted(METRIC_TYPES)}")
        out.append(cls(threshold=thresholds.get(name), judge=judge, **options))
    return out
