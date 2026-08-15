"""Shared contracts for the evaluation framework.

Every other module in `codeforge.eval` codes against these dataclasses and
nothing else, so metrics, generation, execution and storage can each be read,
tested and replaced on their own.

Standard library only, here and throughout `codeforge.eval` — no numpy, no
scoring toolkit, no judge SDK. The scoring maths is short enough to write
outright, and writing it means every number the UI shows can be traced to a
line of code in this package rather than to a version pin.

Three ideas shape these types:

* **A score is never just a number.** `MetricScore` carries the evidence that
  produced it. A groundedness of 0.6 that cannot name the unsupported claim is
  not actionable, and an eval framework whose failures cannot be read is one
  people stop trusting after the first disagreement.
* **Errors are results, not exceptions.** A case whose target raised still
  produces a `CaseResult` with `error` set. Swallowing it would inflate the
  pass rate; aborting the run would lose the other 200 cases.
* **Runs are comparable.** Every run records the dataset version, the target,
  and the judge model behind it, because "did this change help?" is the only
  question an eval suite exists to answer, and it cannot be answered by a
  score whose provenance is unknown.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# --------------------------------------------------------------------------
# Traces: what the thing under test actually did
# --------------------------------------------------------------------------

@dataclass
class ToolCall:
    """One tool invocation. `args` is compared structurally, never as a string."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    #: Populated when the tool ran; None when only the intent was captured.
    result: Any = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ToolCall:
        return cls(name=str(d.get("name") or d.get("tool") or ""),
                   args=dict(d.get("args") or {}),
                   result=d.get("result"), error=str(d.get("error") or ""))


@dataclass
class RetrievedChunk:
    """A passage the target retrieved. `text` is what groundedness is judged
    against, so it must be the passage as stored, not a re-summarised form."""

    text: str
    title: str = ""
    url: str = ""
    section: str = ""
    chunk_id: str = ""
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RetrievedChunk:
        return cls(text=str(d.get("text") or d.get("excerpt") or ""),
                   title=str(d.get("title") or ""), url=str(d.get("url") or ""),
                   section=str(d.get("section") or ""),
                   chunk_id=str(d.get("chunk_id") or ""),
                   score=float(d.get("score") or 0.0))


@dataclass
class Trace:
    """Everything observed from one execution of the target.

    `output` is the user-visible answer. `context` is what the target retrieved
    and is the *only* admissible evidence for groundedness — judging against the
    whole knowledge base would score a lucky guess as grounded.
    """

    output: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    context: list[RetrievedChunk] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens: int = 0
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"output": self.output,
                "tool_calls": [t.to_dict() for t in self.tool_calls],
                "context": [c.to_dict() for c in self.context],
                "latency_ms": self.latency_ms, "tokens": self.tokens,
                "error": self.error, "extra": self.extra}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Trace:
        return cls(output=str(d.get("output") or ""),
                   tool_calls=[ToolCall.from_dict(t) for t in d.get("tool_calls") or []],
                   context=[RetrievedChunk.from_dict(c) for c in d.get("context") or []],
                   latency_ms=float(d.get("latency_ms") or 0.0),
                   tokens=int(d.get("tokens") or 0),
                   error=str(d.get("error") or ""), extra=dict(d.get("extra") or {}))


# --------------------------------------------------------------------------
# Cases and datasets
# --------------------------------------------------------------------------

@dataclass
class TestCase:
    """One question and what a good response to it looks like.

    `expect_abstention` is deliberately first-class rather than a reference
    answer of "I don't know": refusing to answer an unanswerable question is a
    *different* behaviour from answering it correctly, it is the behaviour that
    hallucination testing turns on, and a suite with no unanswerable cases
    cannot distinguish a grounded system from a confident one.
    """

    id: str = field(default_factory=lambda: new_id("case"))
    input: str = ""
    #: Reference answer. Empty when only tool use or abstention is under test.
    expected_output: str = ""
    #: Expected tool names, in order. Ordering is scored separately from set
    #: membership, so an out-of-order-but-complete run is not marked a total miss.
    expected_tools: list[str] = field(default_factory=list)
    expected_tool_args: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Passages the answer should rest on, when known (generated cases know it).
    reference_context: list[str] = field(default_factory=list)
    expect_abstention: bool = False
    tags: list[str] = field(default_factory=list)
    #: Which metrics to apply. Empty = every metric the runner is configured with.
    metrics: list[str] = field(default_factory=list)
    #: "generated" | "manual" | "imported" — provenance matters when a generated
    #: case disagrees with a human one.
    origin: str = "manual"
    source_ref: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TestCase:
        known = {f for f in cls.__dataclass_fields__}          # noqa: F821
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Dataset:
    id: str = field(default_factory=lambda: new_id("ds"))
    name: str = ""
    description: str = ""
    cases: list[TestCase] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    #: Bumped on every mutation so a run can name the exact dataset it scored.
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "description": self.description,
                "cases": [c.to_dict() for c in self.cases],
                "created_at": self.created_at, "updated_at": self.updated_at,
                "version": self.version}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Dataset:
        return cls(id=d.get("id") or new_id("ds"), name=str(d.get("name") or ""),
                   description=str(d.get("description") or ""),
                   cases=[TestCase.from_dict(c) for c in d.get("cases") or []],
                   created_at=float(d.get("created_at") or time.time()),
                   updated_at=float(d.get("updated_at") or time.time()),
                   version=int(d.get("version") or 1))


# --------------------------------------------------------------------------
# Scores and results
# --------------------------------------------------------------------------

@dataclass
class MetricScore:
    """One metric's verdict on one case.

    `score` is always normalised to 0.0-1.0 so metrics can be averaged and
    thresholded uniformly; a metric with a natural 0-10 scale divides before it
    gets here. `passed` is the thresholded view and is what a CI gate reads.

    `reason` and `details` are not optional extras. A judge-backed score without
    a reason cannot be audited, and the first thing anyone does with a failing
    eval is ask why — a framework that cannot answer gets overridden by feel.
    """

    name: str
    score: float = 0.0
    passed: bool = False
    threshold: float = 0.0
    reason: str = ""
    #: Metric-specific evidence: unsupported claims, missing tools, judge output.
    details: dict[str, Any] = field(default_factory=dict)
    #: True when the metric could not be computed (judge failed, no context).
    #: Skipped metrics are excluded from aggregates rather than counted as 0,
    #: which would silently turn an outage into a quality regression.
    skipped: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MetricScore:
        known = {f for f in cls.__dataclass_fields__}          # noqa: F821
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class CaseResult:
    case_id: str = ""
    input: str = ""
    trace: Trace = field(default_factory=Trace)
    scores: list[MetricScore] = field(default_factory=list)
    #: Set when the *target* failed, distinct from a metric failing.
    error: str = ""
    started_at: float = 0.0
    duration_ms: float = 0.0

    @property
    def passed(self) -> bool:
        """A case passes when no scored metric failed. A case whose target
        errored never passes, even if every metric was skipped."""
        if self.error:
            return False
        scored = [s for s in self.scores if not s.skipped]
        return bool(scored) and all(s.passed for s in scored)

    def score_for(self, metric: str) -> MetricScore | None:
        return next((s for s in self.scores if s.name == metric), None)

    def to_dict(self) -> dict[str, Any]:
        return {"case_id": self.case_id, "input": self.input,
                "trace": self.trace.to_dict(),
                "scores": [s.to_dict() for s in self.scores],
                "error": self.error, "passed": self.passed,
                "started_at": self.started_at, "duration_ms": self.duration_ms}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CaseResult:
        return cls(case_id=str(d.get("case_id") or ""), input=str(d.get("input") or ""),
                   trace=Trace.from_dict(d.get("trace") or {}),
                   scores=[MetricScore.from_dict(s) for s in d.get("scores") or []],
                   error=str(d.get("error") or ""),
                   started_at=float(d.get("started_at") or 0.0),
                   duration_ms=float(d.get("duration_ms") or 0.0))


@dataclass
class MetricSummary:
    """Aggregate for one metric across a run. `n` counts scored cases only."""

    name: str
    n: int = 0
    skipped: int = 0
    mean: float = 0.0
    median: float = 0.0
    stdev: float = 0.0
    p10: float = 0.0
    p90: float = 0.0
    pass_rate: float = 0.0
    #: 95% Wilson interval on `pass_rate`. Reported because a 20-case suite
    #: cannot distinguish 0.80 from 0.65, and pretending otherwise turns noise
    #: into a decision.
    pass_rate_low: float = 0.0
    pass_rate_high: float = 0.0
    threshold: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MetricSummary:
        known = {f for f in cls.__dataclass_fields__}          # noqa: F821
        return cls(**{k: v for k, v in d.items() if k in known})


#: Terminal states are "completed", "failed", "cancelled".
RunStatus = str


@dataclass
class EvalRun:
    id: str = field(default_factory=lambda: new_id("run"))
    dataset_id: str = ""
    dataset_name: str = ""
    dataset_version: int = 0
    target: str = ""
    target_config: dict[str, Any] = field(default_factory=dict)
    status: RunStatus = "pending"
    results: list[CaseResult] = field(default_factory=list)
    summaries: list[MetricSummary] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)
    total: int = 0
    completed: int = 0
    failed: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""
    #: Judge model and target model, recorded so two runs are only compared when
    #: they are actually comparable.
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        done = [r for r in self.results if not r.error]
        return (sum(1 for r in done if r.passed) / len(done)) if done else 0.0

    def summary_for(self, metric: str) -> MetricSummary | None:
        return next((s for s in self.summaries if s.name == metric), None)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "dataset_id": self.dataset_id,
                "dataset_name": self.dataset_name,
                "dataset_version": self.dataset_version,
                "target": self.target, "target_config": self.target_config,
                "status": self.status,
                "results": [r.to_dict() for r in self.results],
                "summaries": [s.to_dict() for s in self.summaries],
                "thresholds": self.thresholds, "total": self.total,
                "completed": self.completed, "failed": self.failed,
                "pass_rate": self.pass_rate,
                "started_at": self.started_at, "finished_at": self.finished_at,
                "error": self.error, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EvalRun:
        return cls(id=d.get("id") or new_id("run"),
                   dataset_id=str(d.get("dataset_id") or ""),
                   dataset_name=str(d.get("dataset_name") or ""),
                   dataset_version=int(d.get("dataset_version") or 0),
                   target=str(d.get("target") or ""),
                   target_config=dict(d.get("target_config") or {}),
                   status=str(d.get("status") or "pending"),
                   results=[CaseResult.from_dict(r) for r in d.get("results") or []],
                   summaries=[MetricSummary.from_dict(s) for s in d.get("summaries") or []],
                   thresholds=dict(d.get("thresholds") or {}),
                   total=int(d.get("total") or 0),
                   completed=int(d.get("completed") or 0),
                   failed=int(d.get("failed") or 0),
                   started_at=float(d.get("started_at") or 0.0),
                   finished_at=float(d.get("finished_at") or 0.0),
                   error=str(d.get("error") or ""), meta=dict(d.get("meta") or {}))


#: Metric names, fixed so the API, the UI and the store agree on spelling.
TOOL_CORRECTNESS = "tool_correctness"
CORRECTNESS = "correctness"
RELEVANCE = "relevance"
HALLUCINATION = "hallucination"
CONTEXT_RELEVANCE = "context_relevance"

ALL_METRICS = (TOOL_CORRECTNESS, CORRECTNESS, RELEVANCE, HALLUCINATION,
               CONTEXT_RELEVANCE)

#: Defaults chosen to fail loudly rather than flatter: groundedness is held to a
#: higher bar than prose quality because an ungrounded answer is the failure
#: mode that costs trust, and tool correctness is near-exact because it is
#: measured deterministically and a miss there is a real bug.
DEFAULT_THRESHOLDS: dict[str, float] = {
    TOOL_CORRECTNESS: 0.99,
    CORRECTNESS: 0.7,
    RELEVANCE: 0.7,
    HALLUCINATION: 0.9,
    CONTEXT_RELEVANCE: 0.5,
}
