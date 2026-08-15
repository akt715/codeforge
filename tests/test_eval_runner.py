"""Runner, store and target tests. Fully offline: no LLM, no judge, no network.

Every metric and target here is a fake, on purpose. The runner's contract is
about *containment and bookkeeping* — an exception becomes a result, a skip is
not a zero, a cancelled run keeps what it has — and each of those is only
provable with a collaborator that misbehaves on command. Fakes also keep this
file independent of `metrics.py` and `judge.py`, which the runner only imports
lazily; a test suite that could not run until every sibling module landed would
not be a test suite anyone runs.
"""
from __future__ import annotations

import threading
import time

import pytest

from codeforge.answers import AnswerSource, GroundedAnswer
from codeforge.db import Database
from codeforge.eval.runner import EvalRunner
from codeforge.eval.store import EvalStore
from codeforge.eval.targets import (CallableTarget, ChatAgentTarget,
                                    KnowledgeAnswerTarget,
                                    KnowledgeRetrievalTarget, create_target)
from codeforge.eval.types import (CaseResult, Dataset, EvalRun, MetricScore,
                                  Trace)
# Aliased: pytest tries to collect any module-level name starting with "Test",
# which would leave a permanent collection warning on this suite.
from codeforge.eval.types import TestCase as EvalCase
from codeforge.events import EventBus
from codeforge.storage.sqlite_docs import SqliteDocumentStore


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

class ScriptedMetric:
    """Returns a score looked up by case id, or a constant."""

    def __init__(self, name="correctness", threshold=0.7, default=1.0, scores=None):
        self.name = name
        self.threshold = threshold
        self.default = default
        self.scores = scores or {}
        self.calls = 0

    def evaluate(self, case: EvalCase, trace: Trace) -> MetricScore:
        self.calls += 1
        score = self.scores.get(case.id, self.default)
        return MetricScore(name=self.name, score=score, passed=score >= self.threshold,
                           threshold=self.threshold, reason=f"scored {score}")


class SkippingMetric:
    """Skips some cases (a judge outage, an empty context) and scores the rest."""

    def __init__(self, name="relevance", threshold=0.7, skip_ids=(), score=1.0):
        self.name = name
        self.threshold = threshold
        self.skip_ids = set(skip_ids)
        self.score = score

    def evaluate(self, case: EvalCase, trace: Trace) -> MetricScore:
        if case.id in self.skip_ids:
            return MetricScore(name=self.name, skipped=True, threshold=self.threshold,
                               reason="judge unavailable")
        return MetricScore(name=self.name, score=self.score,
                           passed=self.score >= self.threshold, threshold=self.threshold)


class ExplodingMetric:
    def __init__(self, name="hallucination", threshold=0.9):
        self.name = name
        self.threshold = threshold

    def evaluate(self, case: EvalCase, trace: Trace) -> MetricScore:
        raise RuntimeError("judge parse failed")


class ScriptedTarget:
    """Echoes the case id so results can be checked for cross-contamination."""

    def __init__(self, name="fake", fail_ids=(), delay=0.0):
        self.name = name
        self.fail_ids = set(fail_ids)
        self.delay = delay
        self.seen: list[str] = []
        self._lock = threading.Lock()

    def run(self, case: EvalCase) -> Trace:
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.seen.append(case.id)
        if case.id in self.fail_ids:
            # Targets contain their own exceptions; this is what the runner sees.
            return Trace(error="ConnectionError: provider unreachable")
        return Trace(output=f"answer:{case.id}", latency_ms=1.0)

    def describe(self) -> dict:
        return {"name": self.name, "k": 6}


def make_dataset(n=4, prefix="c", name="demo") -> Dataset:
    return Dataset(id="ds_1", name=name, version=3,
                   cases=[EvalCase(id=f"{prefix}{i}", input=f"question {i}",
                                   expected_output=f"answer {i}") for i in range(n)])


@pytest.fixture
def store(tmp_path) -> EvalStore:
    docs = SqliteDocumentStore(purpose="eval", db=Database(tmp_path / "eval.db"))
    return EvalStore(docs)


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def runner(store, bus) -> EvalRunner:
    return EvalRunner(store, bus=bus, max_workers=2)


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------

def test_run_produces_per_case_results_and_aggregates(runner, store):
    dataset = make_dataset(4)
    target = ScriptedTarget()
    metric = ScriptedMetric(scores={"c0": 1.0, "c1": 0.9, "c2": 0.4, "c3": 0.8})

    run = runner.run(dataset, target, metrics=[metric])

    assert run.status == "completed"
    assert run.total == 4 and run.completed == 4
    assert {r.case_id for r in run.results} == {"c0", "c1", "c2", "c3"}
    assert run.failed == 1                      # c2 scored 0.4 against a 0.7 bar
    assert run.pass_rate == pytest.approx(0.75)

    summary = run.summary_for("correctness")
    assert summary.n == 4 and summary.skipped == 0
    assert summary.mean == pytest.approx((1.0 + 0.9 + 0.4 + 0.8) / 4)
    assert summary.pass_rate == pytest.approx(0.75)
    # Provenance: a score is not comparable without it.
    assert run.meta["target"] == "fake"
    assert run.meta["dataset_version"] == 3
    assert run.meta["metrics"] == ["correctness"]
    assert run.target_config == {"name": "fake", "k": 6}
    assert store.get_run(run.id).completed == 4


def test_target_failure_is_isolated_and_never_passes(runner):
    dataset = make_dataset(3)
    run = runner.run(dataset, ScriptedTarget(fail_ids={"c1"}),
                     metrics=[ScriptedMetric()])

    assert run.status == "completed" and run.completed == 3
    failed = next(r for r in run.results if r.case_id == "c1")
    assert "provider unreachable" in failed.error
    assert failed.passed is False
    # A case that never ran contributes no scores — a row of zeroes would move
    # the mean for a reason that has nothing to do with quality.
    assert failed.scores == []
    assert run.summary_for("correctness").n == 2
    assert run.failed == 1


def test_target_raising_past_its_guard_becomes_a_case_error(runner):
    class Landmine:
        name = "landmine"

        def run(self, case):
            raise ValueError("boom")

    run = runner.run(make_dataset(2), Landmine(), metrics=[ScriptedMetric()])

    assert run.status == "completed" and run.completed == 2
    assert all("boom" in r.error for r in run.results)
    assert all(r.passed is False for r in run.results)
    assert run.pass_rate == 0.0


def test_metric_exception_is_contained_as_a_skip(runner):
    dataset = make_dataset(2)
    run = runner.run(dataset, ScriptedTarget(),
                     metrics=[ScriptedMetric(), ExplodingMetric()])

    assert run.status == "completed"
    for result in run.results:
        exploded = result.score_for("hallucination")
        assert exploded.skipped is True
        assert "judge parse failed" in exploded.error
        # The healthy metric still decides the case.
        assert result.score_for("correctness").passed is True
        assert result.passed is True
    assert run.summary_for("hallucination").n == 0
    assert run.summary_for("hallucination").skipped == 2


def test_skipped_metrics_are_excluded_from_the_mean_not_counted_as_zero(runner):
    dataset = make_dataset(4)
    metric = SkippingMetric(name="relevance", skip_ids={"c0"}, score=0.8)

    run = runner.run(dataset, ScriptedTarget(), metrics=[metric])

    summary = run.summary_for("relevance")
    assert summary.n == 3 and summary.skipped == 1
    assert summary.mean == pytest.approx(0.8)   # not 0.6, which is 3×0.8 over 4
    assert summary.pass_rate == pytest.approx(1.0)


def test_case_level_metric_selection(runner):
    dataset = Dataset(id="ds_sel", name="sel", cases=[
        EvalCase(id="c0", input="both"),
        EvalCase(id="c1", input="one only", metrics=["correctness"])])

    run = runner.run(dataset, ScriptedTarget(),
                     metrics=[ScriptedMetric(), SkippingMetric()])

    both = next(r for r in run.results if r.case_id == "c0")
    assert sorted(s.name for s in both.scores) == ["correctness", "relevance"]
    narrowed = next(r for r in run.results if r.case_id == "c1")
    assert [s.name for s in narrowed.scores] == ["correctness"]


# --------------------------------------------------------------------------
# Parallelism, cancellation, progress
# --------------------------------------------------------------------------

def test_parallel_execution_attributes_every_result_to_its_own_case(runner):
    dataset = make_dataset(8)
    target = ScriptedTarget(delay=0.01)

    class EchoMetric:
        name = "correctness"
        threshold = 0.7

        def evaluate(self, case, trace):
            # Scores 1.0 only when the trace really belongs to this case.
            hit = trace.output == f"answer:{case.id}"
            return MetricScore(name=self.name, score=1.0 if hit else 0.0,
                               passed=hit, threshold=self.threshold,
                               details={"saw": trace.output})

    run = runner.run(dataset, target, metrics=[EchoMetric()], max_workers=4)

    assert run.completed == 8
    assert sorted(target.seen) == [f"c{i}" for i in range(8)]
    for result in run.results:
        assert result.trace.output == f"answer:{result.case_id}"
        assert result.score_for("correctness").score == 1.0
    assert run.summary_for("correctness").n == 8
    assert run.meta["max_workers"] == 4


def test_cancel_midrun_keeps_partial_results(runner, store):
    dataset = make_dataset(8)
    gate = threading.Event()
    holder: dict[str, EvalRun] = {}

    class GatedTarget:
        name = "gated"

        def run(self, case):
            if case.id != "c0":
                gate.wait(timeout=5.0)
            return Trace(output=case.id)

    def on_progress(run, result):
        holder.setdefault("run", run)
        runner.cancel(run.id)
        gate.set()

    run = runner.run(dataset, GatedTarget(), metrics=[ScriptedMetric()],
                     max_workers=2, on_progress=on_progress)

    assert run.status == "cancelled"
    assert 0 < len(run.results) < 8            # some ran, the rest never dispatched
    assert run.completed == len(run.results)
    assert all(r.scores for r in run.results)  # partials are kept, not discarded
    stored = store.get_run(run.id)
    assert stored.status == "cancelled"
    assert len(stored.results) == len(run.results)
    assert runner.is_running(run.id) is False


def test_cancel_before_dispatch_is_honoured(runner):
    """The API persists a run and returns its id before a worker picks it up;
    a cancel arriving in that window must not be lost."""
    pending = EvalRun(id="run_queued", dataset_id="ds_1")
    assert runner.cancel(pending.id) is True

    run = runner.run(make_dataset(3), ScriptedTarget(), run=pending,
                     metrics=[ScriptedMetric()])

    assert run.id == "run_queued"
    assert run.status == "cancelled"
    assert run.results == []


def test_adopts_a_preregistered_run(runner, store):
    pending = EvalRun(id="run_fixed", dataset_id="ds_1", dataset_name="demo")
    store.save_run(pending)

    run = runner.run(make_dataset(2), ScriptedTarget(), run=pending,
                     metrics=[ScriptedMetric(threshold=0.5)],
                     thresholds={"correctness": 0.5, "relevance": 0.55})

    assert run is pending and run.id == "run_fixed"
    assert run.status == "completed" and run.completed == 2
    assert run.thresholds["correctness"] == 0.5     # explicit beats the default
    assert run.thresholds["relevance"] == 0.55
    assert run.summary_for("correctness").threshold == 0.5
    assert store.get_run("run_fixed").completed == 2


def test_progress_events_are_published_once_per_case(runner, bus):
    frames: list[dict] = []
    bus.subscribe("*", frames.append)

    run = runner.run(make_dataset(5), ScriptedTarget(), metrics=[ScriptedMetric()])

    case_frames = [f for f in frames if f["topic"] == "eval.case.finished"]
    assert len(case_frames) == 5
    assert {f["case_id"] for f in case_frames} == {f"c{i}" for i in range(5)}
    assert [f["type"] for f in case_frames] == ["case"] * 5
    # Every frame is addressable and switchable without a topic table.
    assert all(f["run_id"] == run.id and f.get("type") for f in frames)
    assert [f["topic"] for f in frames][0] == "eval.started"
    assert [f["topic"] for f in frames][-1] == "eval.completed"


def test_on_progress_accepts_a_single_argument_callback(runner):
    seen: list[int] = []
    runner.run(make_dataset(3), ScriptedTarget(), metrics=[ScriptedMetric()],
               on_progress=lambda run: seen.append(run.completed))
    assert seen == [1, 2, 3]


def test_on_progress_failure_does_not_break_the_run(runner):
    def broken(run, result):
        raise RuntimeError("UI blew up")

    run = runner.run(make_dataset(2), ScriptedTarget(), metrics=[ScriptedMetric()],
                     on_progress=broken)
    assert run.status == "completed" and run.completed == 2


# --------------------------------------------------------------------------
# Comparison and gating
# --------------------------------------------------------------------------

def _two_runs(runner, scores_a, scores_b):
    dataset = make_dataset(3)
    a = runner.run(dataset, ScriptedTarget(), metrics=[ScriptedMetric(scores=scores_a)])
    b = runner.run(dataset, ScriptedTarget(), metrics=[ScriptedMetric(scores=scores_b)])
    return a, b


def test_compare_reports_case_level_flips(runner):
    a, b = _two_runs(runner,
                     {"c0": 1.0, "c1": 0.9, "c2": 0.2},
                     {"c0": 1.0, "c1": 0.3, "c2": 0.95})

    diff = runner.compare(a, b)

    assert [r["case_id"] for r in diff["regressed"]] == ["c1"]
    assert diff["regressed"][0]["metric"] == "correctness"
    assert diff["regressed"][0]["score_a"] == pytest.approx(0.9)
    assert diff["regressed"][0]["score_b"] == pytest.approx(0.3)
    assert [i["case_id"] for i in diff["improved"]] == ["c2"]
    assert diff["only_in_a"] == [] and diff["only_in_b"] == []
    assert diff["run_a"]["id"] == a.id and diff["run_b"]["target"] == "fake"

    metric = next(m for m in diff["metrics"] if m["name"] == "correctness")
    # Deltas are B minus A: positive means B improved.
    assert metric["delta"] == pytest.approx(metric["mean_b"] - metric["mean_a"])
    assert metric["pass_rate_delta"] == pytest.approx(0.0)


def test_compare_of_identical_runs_reports_no_flips(runner):
    scores = {"c0": 1.0, "c1": 0.8, "c2": 0.9}
    a, b = _two_runs(runner, scores, scores)

    diff = runner.compare(a, b)

    assert diff["regressed"] == []
    assert diff["improved"] == []
    assert all(m["delta"] == 0 for m in diff["metrics"])


def test_compare_reports_cases_present_on_only_one_side(runner):
    a = runner.run(make_dataset(3), ScriptedTarget(), metrics=[ScriptedMetric()])
    b = runner.run(make_dataset(2), ScriptedTarget(), metrics=[ScriptedMetric()])

    diff = runner.compare(a, b)

    assert diff["only_in_a"] == ["c2"]          # a shrinking suite cannot hide
    assert diff["only_in_b"] == []


def test_compare_accepts_run_ids_from_the_store(runner, store):
    a, b = _two_runs(runner, {"c1": 0.9}, {"c1": 0.1})
    diff = runner.compare(a.id, b.id)
    assert [r["case_id"] for r in diff["regressed"]] == ["c1"]


def test_gate_fails_when_a_metric_breaches_its_threshold(runner):
    run = runner.run(make_dataset(3), ScriptedTarget(),
                     metrics=[ScriptedMetric(default=0.2)])

    verdict = runner.gate(run, {"correctness": 0.7})

    assert verdict["passed"] is False
    assert verdict["breached_metrics"] == ["correctness"]
    assert verdict["breaches"][0]["value"] == pytest.approx(0.2)


def test_gate_passes_a_healthy_run_and_fails_on_execution_errors(runner):
    healthy = runner.run(make_dataset(3), ScriptedTarget(),
                         metrics=[ScriptedMetric(default=0.95)])
    assert runner.gate(healthy)["passed"] is True

    broken = runner.run(make_dataset(3), ScriptedTarget(fail_ids={"c2"}),
                        metrics=[ScriptedMetric(default=0.95)])
    verdict = runner.gate(broken)
    assert verdict["passed"] is False
    assert verdict["errored_cases"] == ["c2"]


def test_gate_does_not_breach_on_an_unmeasured_metric(runner):
    run = runner.run(make_dataset(2), ScriptedTarget(),
                     metrics=[SkippingMetric(name="relevance", skip_ids={"c0", "c1"})])

    verdict = runner.gate(run)

    assert verdict["passed"] is True            # an outage is not a regression
    assert verdict["unmeasured"] == ["relevance"]


# --------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------

def test_store_round_trips_a_dataset(store):
    dataset = make_dataset(3)
    store.save_dataset(dataset)

    loaded = store.get_dataset("ds_1")
    assert [c.id for c in loaded.cases] == ["c0", "c1", "c2"]
    assert loaded.cases[0].expected_output == "answer 0"
    assert loaded.version == 3

    rows = store.list_datasets()
    assert rows[0]["cases"] == 3 and "cases" in rows[0]
    assert isinstance(rows[0]["cases"], int)    # a count, not the payload
    store.save_dataset(dataset, bump_version=True)
    assert store.get_dataset("ds_1").version == 4
    assert store.delete_dataset("ds_1") is True
    assert store.get_dataset("ds_1") is None


def test_list_runs_returns_summaries_without_traces_but_get_run_has_them(runner, store):
    run = runner.run(make_dataset(3), ScriptedTarget(), metrics=[ScriptedMetric()])

    rows = store.list_runs()
    assert len(rows) == 1
    assert "results" not in rows[0]
    assert rows[0]["id"] == run.id and rows[0]["status"] == "completed"
    assert rows[0]["total"] == 3 and rows[0]["pass_rate"] == pytest.approx(1.0)
    assert rows[0]["summaries"][0]["name"] == "correctness"

    full = store.get_run(run.id)
    assert len(full.results) == 3
    assert full.results[0].trace.output.startswith("answer:")
    assert full.results[0].scores[0].name == "correctness"


def test_list_runs_filters_by_dataset_newest_first_and_honours_limit(runner, store):
    other = Dataset(id="ds_other", name="other",
                    cases=[EvalCase(id="x0", input="q")])
    first = runner.run(make_dataset(1), ScriptedTarget(), metrics=[ScriptedMetric()])
    time.sleep(0.01)
    second = runner.run(make_dataset(1), ScriptedTarget(), metrics=[ScriptedMetric()])
    runner.run(other, ScriptedTarget(), metrics=[ScriptedMetric()])

    for_ds1 = store.list_runs(dataset_id="ds_1")
    assert [r["id"] for r in for_ds1] == [second.id, first.id]
    assert [r["id"] for r in store.list_runs(dataset_id="ds_1", limit=1)] == [second.id]
    assert len(store.list_runs()) == 3

    assert store.delete_run(first.id) is True
    assert store.get_run(first.id) is None
    assert [r["id"] for r in store.list_runs(dataset_id="ds_1")] == [second.id]


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------

def test_callable_target_coerces_str_and_dict():
    text = CallableTarget("plain", lambda case: f"hello {case.input}")
    trace = text.run(EvalCase(id="c0", input="world"))
    assert trace.output == "hello world"
    assert trace.latency_ms >= 0.0

    structured = CallableTarget("structured", lambda case: {
        "output": "hi", "tool_calls": [{"name": "search_code", "args": {"query": "x"}}],
        "context": [{"text": "passage", "title": "Doc"}]})
    trace = structured.run(EvalCase(id="c1", input="q"))
    assert trace.output == "hi"
    assert trace.tool_calls[0].name == "search_code"
    assert trace.tool_calls[0].args == {"query": "x"}
    assert trace.context[0].title == "Doc"

    passthrough = CallableTarget("trace", lambda case: Trace(output="given"))
    assert passthrough.run(EvalCase(id="c2")).output == "given"


def test_target_exception_becomes_a_trace_error_not_a_raise():
    def explode(case):
        raise TimeoutError("provider timed out")

    trace = CallableTarget("boom", explode).run(EvalCase(id="c0", input="q"))

    assert trace.error == "TimeoutError: provider timed out"
    assert trace.output == ""
    assert trace.latency_ms >= 0.0


class FakeAnswers:
    def __init__(self, answer: GroundedAnswer):
        self.answer = answer
        self.calls: list[dict] = []

    def ask(self, query, *, scopes=None, k=6):
        self.calls.append({"query": query, "scopes": scopes, "k": k})
        return self.answer


def _source(n=1, cited=True, verified=True):
    return AnswerSource(n=n, id="e1", chunk_id=f"e1#{n}", scope="team",
                        title="Runbook", section="Restarts",
                        url="https://docs.example/runbook", excerpt="Restart the worker.",
                        score=0.81, cited=cited, quote="Restart the worker.",
                        quote_verified=verified)


def test_knowledge_answer_target_maps_sources_onto_context():
    answers = FakeAnswers(GroundedAnswer(
        query="how do I restart?", answer="Restart the worker [1].", answered=True,
        sources=[_source(1), _source(2, cited=False, verified=False)],
        strategy={"reranker": "none"}))
    target = KnowledgeAnswerTarget(answers, scopes=["team"], k=4)

    trace = target.run(EvalCase(id="c0", input="how do I restart?"))

    assert trace.error == ""
    assert trace.output == "Restart the worker [1]."
    assert [c.chunk_id for c in trace.context] == ["e1#1", "e1#2"]
    assert trace.context[0].text == "Restart the worker."
    assert trace.context[0].url == "https://docs.example/runbook"
    assert trace.context[0].section == "Restarts"
    assert trace.context[0].score == pytest.approx(0.81)
    assert trace.extra["answered"] is True
    assert trace.extra["cited"] == [1]
    assert trace.extra["verified_quotes"] == 1
    assert answers.calls == [{"query": "how do I restart?", "scopes": ["team"], "k": 4}]
    assert target.describe() == {"name": "knowledge_answer", "scopes": ["team"], "k": 4}


def test_knowledge_answer_target_keeps_the_abstention_text_as_output():
    """The hallucination metric has to be able to read the refusal — an
    abstention blanked to "" is indistinguishable from a crash."""
    answers = FakeAnswers(GroundedAnswer(
        query="q", answer="The knowledge base does not cover payroll.",
        answered=False, sources=[_source(1, cited=False, verified=False)]))

    trace = KnowledgeAnswerTarget(answers).run(EvalCase(id="c0", input="q"))

    assert trace.output == "The knowledge base does not cover payroll."
    assert trace.extra["answered"] is False
    assert trace.error == ""


def test_knowledge_retrieval_target_fills_context_and_leaves_output_empty():
    class FakeKnowledge:
        def search_chunks(self, query, scopes=None, k=6):
            return [{"chunk_id": "e1#0", "text": "full expanded body",
                     "excerpt": "cut", "title": "Doc", "section": "Intro",
                     "score": 0.7, "source": {"url": "https://x/y"}}]

    trace = KnowledgeRetrievalTarget(FakeKnowledge(), k=3).run(
        EvalCase(id="c0", input="q"))

    assert trace.output == ""
    assert len(trace.context) == 1
    assert trace.context[0].text == "full expanded body"   # not the display cut
    assert trace.context[0].url == "https://x/y"
    assert trace.extra["hits"] == 1


def test_chat_agent_target_captures_tool_calls_from_the_step_feed():
    class FakeChat:
        """Mimics ConversationManager's observable surface only."""

        def __init__(self):
            self.bus = EventBus()
            self.sent: list[tuple[str, str]] = []
            self._steps: dict[str, list[dict]] = {}

        def create(self, repo_id, title=""):
            return {"id": "conv1", "repo_id": repo_id}

        def send(self, conversation_id, text, repo_id=None):
            self.sent.append((conversation_id, text))
            for detail, kind in [("asking the model…", "model"),
                                 ("running tool search_code(auth)…", "tool"),
                                 ("search_code returned 3 snippets", "tool_result"),
                                 ("running tool read_file(app/main.py)…", "tool")]:
                self._steps.setdefault(conversation_id, []).append(
                    {"detail": detail, "kind": kind, "ts": time.time()})
                self.bus.publish("chat.progress", conversation_id=conversation_id,
                                 detail=detail, kind=kind)
            return {"conversation_id": conversation_id, "reply": "Auth lives in app/main.py."}

        def history(self, conversation_id, limit=100):
            return [{"role": "user", "content": "q", "steps": []},
                    {"role": "assistant", "content": "a",
                     "steps": self._steps.get(conversation_id, [])}]

    chat = FakeChat()
    trace = ChatAgentTarget(chat, repo_id="repo1").run(EvalCase(id="c0", input="where is auth?"))

    assert trace.output == "Auth lives in app/main.py."
    assert [t.name for t in trace.tool_calls] == ["search_code", "read_file"]
    assert trace.tool_calls[0].result == "search_code returned 3 snippets"
    # Args are not observable from outside chat.py — see the target's docstring.
    assert trace.tool_calls[0].args == {}
    assert trace.extra["tool_args_observable"] is False
    assert trace.extra["tool_arg_hints"][0] == "auth"
    assert chat.sent == [("conv1", "where is auth?")]


def test_chat_agent_target_falls_back_to_the_bus_when_history_is_empty():
    class BusOnlyChat:
        def __init__(self):
            self.bus = EventBus()

        def create(self, repo_id, title=""):
            return {"id": "conv2"}

        def send(self, conversation_id, text, repo_id=None):
            self.bus.publish("chat.progress", conversation_id="other-conversation",
                             detail="running tool leaked(x)…", kind="tool")
            self.bus.publish("chat.progress", conversation_id=conversation_id,
                             detail="running tool neighbors(node42)…", kind="tool")
            return {"reply": "done"}

        def history(self, conversation_id, limit=100):
            return []

    trace = ChatAgentTarget(BusOnlyChat()).run(EvalCase(id="c0", input="q"))

    # Filtered by conversation: a parallel case's steps never leak into this one.
    assert [t.name for t in trace.tool_calls] == ["neighbors"]


def test_chat_agent_target_reports_a_failed_turn_as_a_trace_error():
    class BrokenChat:
        bus = None

        def create(self, repo_id, title=""):
            return {"id": "conv3"}

        def send(self, conversation_id, text, repo_id=None):
            raise RuntimeError("model unavailable")

        def history(self, conversation_id, limit=100):
            return []

    trace = ChatAgentTarget(BrokenChat()).run(EvalCase(id="c0", input="q"))
    assert trace.error == "RuntimeError: model unavailable"


def test_create_target_resolves_names_and_rejects_unknown_ones():
    class FakeContainer:
        answers = FakeAnswers(GroundedAnswer(query="", answer="", answered=False))
        knowledge = object()
        chat = object()
        bus = EventBus()

    container = FakeContainer()
    assert isinstance(create_target("knowledge_answer", container, k=3),
                      KnowledgeAnswerTarget)
    assert isinstance(create_target("knowledge_retrieval", container, scopes=["org"]),
                      KnowledgeRetrievalTarget)
    assert isinstance(create_target("chat_agent", container, repo_id="r1"),
                      ChatAgentTarget)
    with pytest.raises(ValueError, match="unknown eval target"):
        create_target("nope", container)


def test_targets_are_usable_through_the_runner(runner):
    """The protocol is duck-typed, so a plain function is a first-class target."""
    dataset = make_dataset(2)
    target = CallableTarget("echo", lambda case: f"answer:{case.id}")

    class EchoMetric:
        name = "correctness"
        threshold = 0.7

        def evaluate(self, case, trace):
            hit = trace.output == f"answer:{case.id}"
            return MetricScore(name=self.name, score=1.0 if hit else 0.0, passed=hit,
                               threshold=self.threshold)

    run = runner.run(dataset, target, metrics=[EchoMetric()])
    assert run.pass_rate == pytest.approx(1.0)
    assert run.target == "echo"
