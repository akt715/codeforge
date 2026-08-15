"""The measuring instrument: one LLM-as-judge, shared by every judge-backed metric.

Correctness, relevance and groundedness have no closed-form test. Comparing an
answer to a reference with string overlap scores paraphrase as failure and
fluent nonsense as success, so the honest options are a human or a model asked
to act like one. This module is the second.

Giving the judge its own component — rather than letting each metric call the
LLM its own way — buys three things that an eval suite is worthless without:

* **A fixed instrument.** An eval run compares two versions of the thing under
  test. That comparison is only valid if everything *else* held still, and the
  judge is the largest everything-else there is: swap its model or nudge its
  wording and every score moves for reasons that have nothing to do with the
  change being measured. So the judge's model, temperature and version are
  recorded on the run (`describe()`) and are meant to be held fixed while the
  target changes. When the judge must change, that is a new baseline, not a
  regression — and the recorded metadata is what lets a reader tell those apart.
* **Determinism.** Judging runs at temperature 0 (see `DEFAULT_TEMPERATURE`).
  A judge that disagrees with itself between runs turns every small delta into
  noise, and a suite whose numbers wobble on a re-run stops being consulted
  after the first argument it loses. Temperature 0 does not make an LLM fully
  deterministic, but it removes the one source of variance we control, and it
  is why `LLMProvider.complete_json` is not used directly here: that helper
  hard-codes the provider's default sampling temperature.
* **One place to pay.** Judge calls are the dominant cost of a run. Caching,
  the call counter and the retry policy live here, so the runner can report
  judge spend and identical work inside a run is billed once.

`NoopJudge` is the offline arm. When the configured provider is `mock` or no
LLM is wired at all, judge-backed metrics must report *skipped* rather than
invent a number: a fabricated 0.0 reads as a quality regression and a
fabricated 1.0 reads as a green suite, and both are worse than an honest gap.
`create_judge` therefore degrades to it instead of raising, mirroring
`codeforge.vector.rerank.create_reranker`.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import logging
import threading
from collections import OrderedDict
from typing import Any

from codeforge.llm.base import extract_json

log = logging.getLogger("codeforge.eval.judge")

#: Bumped when the preamble or the parsing contract below changes in a way that
#: could move scores. Recorded on every run so two runs judged by different
#: instrument versions are never silently compared.
JUDGE_VERSION = "1"

#: Judges do not brainstorm. Anything above 0 buys variance and nothing else.
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 1024
DEFAULT_CACHE_SIZE = 512
DEFAULT_RETRIES = 2

#: Prepended to every metric's rubric. Metrics own their scales and their output
#: shape; this only covers what is true of all of them, so a metric author never
#: has to remember to forbid prose around the JSON.
PREAMBLE = """\
You are an impartial evaluation judge. You grade the material you are given \
against the criteria below. You do not answer the user's question yourself, you \
do not reward confident phrasing, and you do not use knowledge from outside the \
material provided.

Reply with ONLY a JSON object. No prose before or after it, no markdown fence.

"""


class JudgeError(RuntimeError):
    """The judge could not produce a usable verdict.

    Always raised rather than returned as a low score: "the judge was down" and
    "the answer was bad" are different facts, and a metric that cannot tell them
    apart reports an outage as a regression.
    """


class Judge:
    """LLM-backed judge over the provider CodeForge is already configured with.

    `score()` is the whole interface. A metric supplies `task` — its rubric,
    including the JSON shape it wants back — and `prompt`, the case-specific
    material to grade. The pair is also the cache key, so two metrics sharing a
    rubric share cached verdicts and a rubric edit invalidates them.

    Safe to call from the runner's worker threads: every mutation of the cache
    and the counters happens under `_lock`, and the LLM call itself happens
    outside it so one slow judgement does not serialise the run.
    """

    def __init__(self, llm=None, *, model: str = "",
                 temperature: float = DEFAULT_TEMPERATURE,
                 cache_size: int = DEFAULT_CACHE_SIZE,
                 retries: int = DEFAULT_RETRIES):
        self.llm = llm
        self.model = (model or "").strip()
        self.temperature = float(temperature)
        self.retries = max(0, int(retries))
        #: 0 disables caching entirely — used when measuring the judge itself,
        #: where a cache hit would hide exactly the variance under study.
        self.cache_size = max(0, int(cache_size))
        self.available = llm is not None
        self.name = f"llm:{self.model}" if self.model else "llm"

        self.calls = 0            # LLM round-trips actually paid for
        self.cache_hits = 0
        self.errors = 0

        self._lock = threading.Lock()
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._accepts = _accepted_kwargs(llm)
        self._warned_no_temperature = False

    # ---- interface ---------------------------------------------------------
    def score(self, *, task: str, prompt: str,
              max_tokens: int = DEFAULT_MAX_TOKENS) -> dict:
        """Grade `prompt` under the rubric `task`; returns the parsed JSON object.

        Always a dict. A model that replies with a bare array gets it wrapped as
        `{"items": [...]}` rather than rejected — listwise rubrics (score these
        five claims) legitimately produce one, and callers should not each have
        to re-handle that shape.

        Raises `JudgeError` on an unusable judge, an LLM failure, or a reply
        that is still not JSON after `retries` corrective turns.
        """
        if not self.available:
            raise JudgeError(f"judge {self.name!r} is not available")
        task, prompt = (task or "").strip(), (prompt or "").strip()
        if not prompt:
            raise JudgeError("empty judge prompt")

        key = self._key(task, prompt)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        verdict = self._as_dict(self._call(task, prompt, max_tokens))
        self._cache_put(key, verdict)
        return copy.deepcopy(verdict)

    def describe(self) -> dict[str, Any]:
        """Instrument identity + spend, recorded on the run that used it."""
        return {"judge": self.name, "model": self.model,
                "temperature": self.temperature, "version": JUDGE_VERSION,
                "available": self.available, "calls": self.calls,
                "cache_hits": self.cache_hits, "errors": self.errors}

    def reset_stats(self) -> None:
        with self._lock:
            self.calls = self.cache_hits = self.errors = 0

    # ---- cache -------------------------------------------------------------
    def _key(self, task: str, prompt: str) -> str:
        """Hash rather than the raw text: prompts carry whole retrieved passages,
        and keeping thousands of them alive as dict keys for a run costs more
        memory than the verdicts do. The model is in the key because the same
        question judged by a different model is a different measurement."""
        h = hashlib.sha256()
        h.update("\x1f".join((JUDGE_VERSION, self.name, self.model, task, prompt))
                 .encode("utf-8", "replace"))
        return h.hexdigest()

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if not self.cache_size:
            return None
        with self._lock:
            hit = self._cache.get(key)
            if hit is None:
                return None
            self._cache.move_to_end(key)
            self.cache_hits += 1
            # Deep copy on the way out: metrics annotate the verdict they get
            # back (adding the case id, clamping a score), and a shared dict
            # would let one case's bookkeeping leak into another's result.
            return copy.deepcopy(hit)

    def _cache_put(self, key: str, verdict: dict[str, Any]) -> None:
        if not self.cache_size:
            return
        with self._lock:
            self._cache[key] = copy.deepcopy(verdict)
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)   # LRU: drop the coldest entry

    def cache_info(self) -> dict[str, int]:
        with self._lock:
            return {"size": len(self._cache), "capacity": self.cache_size,
                    "hits": self.cache_hits, "calls": self.calls}

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    # ---- model plumbing ----------------------------------------------------
    def _call(self, task: str, prompt: str, max_tokens: int) -> Any:
        """One judgement, with corrective retries on unparseable JSON.

        This reimplements `LLMProvider.complete_json`'s retry loop instead of
        calling it for one reason: that helper cannot pass a temperature, and a
        judge sampled at the provider's default is a judge that disagrees with
        itself. Providers exposing only `complete_json` (test doubles, thin
        wrappers) still work — they just lose the temperature guarantee, which
        is logged once so a wobbling suite is explicable.
        """
        system = PREAMBLE + (task or "Grade the material below.")
        messages = [{"role": "user", "content": prompt}]
        budget = max(64, int(max_tokens))
        last_err: Exception | None = None

        for attempt in range(self.retries + 1):
            try:
                text = self._complete(system, messages, budget)
            except JudgeError:
                raise
            except Exception as exc:              # noqa: BLE001 — provider-agnostic
                with self._lock:
                    self.errors += 1
                raise JudgeError(f"judge call failed: {exc}") from exc

            if not isinstance(text, str):
                return text                        # complete_json path: already parsed
            try:
                return extract_json(text)
            except ValueError as exc:
                last_err = exc
                log.warning("judge reply was not JSON (attempt %s): %s", attempt + 1, exc)
                messages = messages + [
                    {"role": "assistant", "content": text[:4000]},
                    {"role": "user", "content": "Reply with ONLY the valid JSON, nothing else."},
                ]

        with self._lock:
            self.errors += 1
        raise JudgeError(f"judge did not return valid JSON: {last_err}")

    def _complete(self, system: str, messages: list[dict[str, str]], budget: int) -> Any:
        """Raw model call. Returns text, or a parsed object on the fallback path.

        Which kwargs the provider accepts is decided once at construction from
        its signature rather than by catching `TypeError` per call: a real
        `TypeError` raised *inside* a provider would otherwise be silently
        retried as a signature mismatch and reported as the wrong failure.
        """
        with self._lock:
            self.calls += 1

        if "complete" in self._accepts:
            kwargs: dict[str, Any] = {"max_tokens": budget}
            accepted = self._accepts["complete"]
            if accepted is None or "temperature" in accepted:
                kwargs["temperature"] = self.temperature
            # A per-call model override is passed only to providers that name it
            # in their signature. Guessing would push an unexpected key into a
            # `**kwargs` provider's request body; those providers already use
            # their configured model, which `self.model` records either way.
            if self.model and accepted is not None and "model" in accepted:
                kwargs["model"] = self.model
            return self.llm.complete(system, messages, **kwargs)

        if "complete_json" in self._accepts:
            if not self._warned_no_temperature:
                self._warned_no_temperature = True
                log.info("judge provider %r exposes only complete_json; "
                         "temperature %.1f could not be enforced",
                         type(self.llm).__name__, self.temperature)
            return self.llm.complete_json(system, messages, max_tokens=budget)

        raise JudgeError(f"judge LLM {type(self.llm).__name__!r} has neither "
                         "complete() nor complete_json()")

    @staticmethod
    def _as_dict(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, list):
            return {"items": raw}
        raise JudgeError(f"judge returned {type(raw).__name__}, not a JSON object")


class NoopJudge(Judge):
    """Always-unavailable judge, so metrics skip instead of guessing.

    A subclass rather than a look-alike: the runner annotates `judge: Judge`,
    and reporting code reads `describe()` off whichever it was handed.
    """

    def __init__(self, reason: str = "no judge configured"):
        super().__init__(None, cache_size=0)
        self.name = "noop"
        self.available = False
        self.reason = reason

    def score(self, *, task: str, prompt: str,
              max_tokens: int = DEFAULT_MAX_TOKENS) -> dict:
        raise JudgeError(f"judge unavailable: {self.reason}")

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "reason": self.reason}


def _accepted_kwargs(llm) -> dict[str, set[str] | None]:
    """{method: accepted kwarg names} for the provider's entry points.

    `None` means "accepts anything" — the method takes `**kwargs`, or its
    signature could not be read (C-implemented or a mock). Absent keys mean the
    provider does not have that method at all.
    """
    out: dict[str, set[str] | None] = {}
    for method in ("complete", "complete_json"):
        fn = getattr(llm, method, None)
        if not callable(fn):
            continue
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            out[method] = None
            continue
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            out[method] = None
        else:
            out[method] = {name for name, p in params.items()
                           if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                         inspect.Parameter.KEYWORD_ONLY)}
    return out


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------
def create_judge(settings, llm=None) -> Judge:
    """Judge selected by settings, degrading to `NoopJudge` whenever it can't work.

    Soft-fail on purpose, exactly as `create_reranker` is: a missing key or the
    offline stack must not turn an eval run into a crash. What it *does* turn
    into is a run whose judge-backed metrics are marked skipped, which is
    visible in the summary — the mock provider's canned replies would otherwise
    be scored as if they were judgements, which is noise wearing a number's
    clothes.
    """
    provider = (getattr(settings, "eval_judge_provider", "llm") or "llm").lower()
    if provider in ("", "none", "off", "noop", "false"):
        return NoopJudge("judging disabled by settings")
    if provider != "llm":
        log.warning("unknown eval_judge_provider %r; judging disabled", provider)
        return NoopJudge(f"unknown judge provider {provider!r}")
    if llm is None:
        log.warning("no LLM was wired; judge-backed metrics will be skipped")
        return NoopJudge("no LLM provider wired")

    llm_name = (getattr(settings, "llm_provider", "") or "").lower()
    if llm_name == "mock":
        log.info("LLM provider is 'mock' — judging disabled (mock verdicts are meaningless)")
        return NoopJudge("LLM provider is 'mock'")

    model = (getattr(settings, "eval_judge_model", "")
             or getattr(settings, "llm_model", "") or "").strip()
    return Judge(
        llm, model=model,
        temperature=float(getattr(settings, "eval_judge_temperature",
                                  DEFAULT_TEMPERATURE) or 0.0),
        cache_size=int(getattr(settings, "eval_judge_cache_size", DEFAULT_CACHE_SIZE)
                       if getattr(settings, "eval_judge_cache_size", None) is not None
                       else DEFAULT_CACHE_SIZE))
