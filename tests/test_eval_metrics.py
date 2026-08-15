"""Metric and statistics behaviour, fully offline.

Every judge here is a fake that records its calls, which lets these tests assert
the thing that is hardest to see from a score alone: *whether a model was asked
at all*. Two of the design's load-bearing claims are only claims until that is
checked — that the deterministic paths short-circuit before any spend, and that
a judge outage produces a skip rather than a zero. Both are tested by call count.

The other recurring theme is that a metric never raises. Judges here return
garbage, raise `JudgeError`, and raise entirely unrelated exceptions; in every
case the metric must come back with `skipped=True` and an error to read.
"""

from __future__ import annotations

import pytest

from codeforge.eval.metrics import (ContextRelevanceMetric, CorrectnessMetric,
                                    HallucinationMetric, JudgeError, RelevanceMetric,
                                    ToolCorrectnessMetric, build_metrics)
from codeforge.eval.stats import (mean, median, percentile, stdev, summarize,
                                  wilson_interval)
from codeforge.eval.types import (CONTEXT_RELEVANCE, CORRECTNESS, DEFAULT_THRESHOLDS,
                                  HALLUCINATION, RELEVANCE, TOOL_CORRECTNESS,
                                  RetrievedChunk, ToolCall, Trace)
# Aliased: pytest tries to collect any module-level name starting with "Test"
# and warns when it cannot, which would put a permanent warning on this suite.
from codeforge.eval.types import TestCase as EvalCase


# ---------------- fakes -----------------------------------------------------

class FakeJudge:
    """Canned judge that records every call.

    The call log is the point: a test asserting `judge.calls == []` is asserting
    that a deterministic path did its job, which no assertion on the score can
    show.
    """

    def __init__(self, *responses, available: bool = True, name: str = "fake"):
        self.available = available
        self.name = name
        self.calls: list[dict] = []
        self._responses = list(responses) or [{}]

    def score(self, *, task: str, prompt: str, max_tokens: int = 1024) -> dict:
        self.calls.append({"task": task, "prompt": prompt, "max_tokens": max_tokens})
        # The last canned response repeats, so a test that only cares about one
        # call does not have to predict how many happen.
        r = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(r, Exception):
            raise r
        return r

    @property
    def prompt(self) -> str:
        return self.calls[-1]["prompt"]


class RaisingJudge:
    """Available, but every call fails — the outage case."""

    def __init__(self, exc: Exception | None = None, name: str = "raiser"):
        self.available = True
        self.name = name
        self.calls: list[dict] = []
        self._exc = exc or JudgeError("upstream 503")

    def score(self, *, task: str, prompt: str, max_tokens: int = 1024) -> dict:
        self.calls.append({"task": task, "prompt": prompt})
        raise self._exc


def case(**kw) -> EvalCase:
    kw.setdefault("input", "What is the rate limit?")
    return EvalCase(**kw)


def trace(output: str = "", tools=None, context=None) -> Trace:
    return Trace(output=output,
                 tool_calls=[ToolCall(name=n, args=a) for n, a in (tools or [])],
                 context=[RetrievedChunk(text=t, title=f"doc {i}")
                          for i, t in enumerate(context or [], start=1)])


# ---------------- stats: wilson --------------------------------------------

def test_wilson_with_no_observations_admits_it_knows_nothing():
    assert wilson_interval(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize("k,n", [(0, 10), (5, 10), (10, 10), (1, 3), (19, 20), (200, 400)])
def test_wilson_bounds_stay_inside_zero_one_and_ordered(k, n):
    low, high = wilson_interval(k, n)
    assert 0.0 <= low <= high <= 1.0
    assert low <= k / n <= high


def test_wilson_stays_wide_at_the_edges_where_the_normal_approximation_collapses():
    """The reason this function exists: `p ± z·sqrt(p(1-p)/n)` is exactly 0 wide
    at 0/10 and 10/10, which claims certainty from ten observations."""
    low, high = wilson_interval(10, 10)
    assert high == 1.0
    assert 0.6 < low < 0.8                      # ten passes ≠ proof of perfection

    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert 0.2 < high < 0.4


def test_wilson_narrows_as_n_grows():
    small = wilson_interval(5, 10)
    large = wilson_interval(500, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0])


# ---------------- stats: the rest -------------------------------------------

def test_summary_functions_are_safe_on_empty_input():
    assert mean([]) == median([]) == stdev([]) == percentile([], 50) == 0.0


def test_stdev_is_the_sample_form_and_zero_below_two_points():
    assert stdev([4.2]) == 0.0
    assert stdev([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(2.13809, abs=1e-4)


def test_mean_and_median_diverge_on_a_lumpy_distribution():
    scores = [1.0, 1.0, 1.0, 1.0, 0.0]
    assert mean(scores) == pytest.approx(0.8)
    assert median(scores) == 1.0


def test_percentile_interpolates_between_ranks():
    assert percentile([0.0, 10.0], 50) == pytest.approx(5.0)
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4], 10) == pytest.approx(1.3)
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4


def test_percentile_clamps_out_of_range_p_instead_of_raising():
    assert percentile([1, 2, 3], -5) == 1
    assert percentile([1, 2, 3], 500) == 3
    assert percentile([7], 90) == 7


def test_summarize_excludes_skips_from_the_maths_but_still_reports_them():
    s = summarize(CORRECTNESS, [1.0, 1.0, 0.4, 0.0], [True, True, False, False],
                  0.7, skipped=3)
    assert s.name == CORRECTNESS
    assert s.n == 4 and s.skipped == 3
    assert s.mean == pytest.approx(0.6)
    assert s.pass_rate == pytest.approx(0.5)
    assert s.pass_rate_low < 0.5 < s.pass_rate_high
    assert s.threshold == 0.7
    assert s.p10 <= s.median <= s.p90


def test_summarize_of_an_all_skipped_metric_is_zeroed_not_crashed():
    s = summarize(HALLUCINATION, [], [], 0.9, skipped=12)
    assert s.n == 0 and s.skipped == 12 and s.pass_rate == 0.0
    assert (s.pass_rate_low, s.pass_rate_high) == (0.0, 1.0)


# ---------------- tool correctness ------------------------------------------

def test_tool_correctness_exact_match_scores_one_and_passes_a_099_threshold():
    m = ToolCorrectnessMetric()
    got = m.evaluate(case(expected_tools=["search", "read_file"]),
                     trace(tools=[("search", {}), ("read_file", {})]))
    assert got.score == 1.0 and got.passed and not got.skipped
    assert got.details["missing"] == [] and got.details["unexpected"] == []


def test_tool_correctness_names_the_missing_tool():
    m = ToolCorrectnessMetric()
    got = m.evaluate(case(expected_tools=["search", "read_file"]),
                     trace(tools=[("search", {})]))
    assert got.score < 1.0 and not got.passed
    assert got.details["missing"] == ["read_file"]
    assert "read_file" in got.reason


def test_tool_correctness_names_the_unexpected_tool_unless_extras_are_allowed():
    c = case(expected_tools=["search"])
    t = trace(tools=[("search", {}), ("delete_repo", {})])

    strict = ToolCorrectnessMetric().evaluate(c, t)
    assert strict.score < 1.0
    assert strict.details["unexpected"] == ["delete_repo"]
    assert "delete_repo" in strict.reason

    lenient = ToolCorrectnessMetric(allow_extra_calls=True).evaluate(c, t)
    assert lenient.score == 1.0 and lenient.passed
    assert lenient.details["unexpected"] == []


def test_tool_correctness_order_is_partial_credit_and_optional():
    c = case(expected_tools=["search", "read_file", "write_file"])
    t = trace(tools=[("read_file", {}), ("search", {}), ("write_file", {})])

    ordered = ToolCorrectnessMetric(order_sensitive=True).evaluate(c, t)
    assert 0.5 < ordered.score < 1.0            # everything called, sequence wrong
    assert ordered.details["out_of_order"]
    assert ordered.details["missing"] == []
    assert "out of order" in ordered.reason

    unordered = ToolCorrectnessMetric(order_sensitive=False).evaluate(c, t)
    assert unordered.score == 1.0 and unordered.passed
    assert unordered.details["out_of_order"] == []


def test_tool_correctness_never_reports_an_uncalled_tool_as_out_of_order():
    """A tool that never ran is already in `missing`; naming it twice sends the
    reader hunting for a sequencing bug that does not exist."""
    got = ToolCorrectnessMetric().evaluate(
        case(expected_tools=["a", "b", "c"]), trace(tools=[("a", {}), ("c", {})]))
    assert got.details["missing"] == ["b"]
    assert "b" not in got.details["out_of_order"]


def test_tool_correctness_arg_match_is_partial_so_unrelated_args_do_not_break_it():
    m = ToolCorrectnessMetric()
    got = m.evaluate(
        case(expected_tools=["search"], expected_tool_args={"search": {"query": "billing"}}),
        trace(tools=[("search", {"query": "billing", "limit": 20, "rerank": True})]))
    assert got.score == 1.0 and got.passed
    assert got.details["arg_mismatches"] == []


def test_tool_correctness_arg_comparison_is_structural_not_string():
    """Dict key order, int/float width and scalar-list order all differ between
    a fixture and a live agent without anything being wrong."""
    got = ToolCorrectnessMetric().evaluate(
        case(expected_tools=["read"],
             expected_tool_args={"read": {"paths": ["b.py", "a.py"], "limit": 10,
                                          "opts": {"deep": True}}}),
        trace(tools=[("read", {"paths": ["a.py", "b.py"], "limit": 10.0,
                               "opts": {"deep": True, "cache": "warm"}})]))
    assert got.score == 1.0


def test_tool_correctness_arg_mismatch_details_carry_expected_and_actual():
    got = ToolCorrectnessMetric().evaluate(
        case(expected_tools=["search"], expected_tool_args={"search": {"query": "billing"}}),
        trace(tools=[("search", {"query": "pricing"})]))
    assert got.score == pytest.approx(0.5)      # names right, args wrong
    (bad,) = got.details["arg_mismatches"]
    assert bad["tool"] == "search" and bad["key"] == "query"
    assert bad["expected"] == "billing" and bad["actual"] == "pricing"
    assert "billing" in got.reason and "pricing" in got.reason


def test_tool_correctness_distinguishes_an_absent_arg_from_a_none_arg():
    got = ToolCorrectnessMetric().evaluate(
        case(expected_tools=["search"], expected_tool_args={"search": {"scope": "docs"}}),
        trace(tools=[("search", {"query": "x"})]))
    (bad,) = got.details["arg_mismatches"]
    assert bad["why"] == "argument absent" and bad["actual"] is None


def test_tool_correctness_does_not_treat_true_as_one():
    got = ToolCorrectnessMetric().evaluate(
        case(expected_tools=["run"], expected_tool_args={"run": {"dry_run": True}}),
        trace(tools=[("run", {"dry_run": 1})]))
    assert got.details["arg_mismatches"]


def test_tool_correctness_scores_the_best_of_several_calls_to_one_tool():
    """A retrying agent calls the same tool twice; failing it on attempt one
    would report a bug that the second call already fixed."""
    got = ToolCorrectnessMetric(allow_extra_calls=True).evaluate(
        case(expected_tools=["search"], expected_tool_args={"search": {"query": "billing"}}),
        trace(tools=[("search", {"query": "bilingual"}), ("search", {"query": "billing"})]))
    assert got.score == 1.0


def test_tool_correctness_reports_a_tool_that_was_never_called_for_its_args():
    got = ToolCorrectnessMetric().evaluate(
        case(expected_tools=["search"], expected_tool_args={"search": {"query": "x"}}),
        trace(tools=[]))
    assert got.score == 0.0
    assert got.details["arg_mismatches"][0]["why"] == "tool was never called"


def test_tool_correctness_with_no_expectations_is_skipped_not_passed():
    got = ToolCorrectnessMetric().evaluate(case(), trace(tools=[("search", {})]))
    assert got.skipped and not got.passed
    assert "no tool expectations" in got.reason


def test_tool_correctness_works_from_expected_args_alone():
    got = ToolCorrectnessMetric().evaluate(
        case(expected_tool_args={"search": {"query": "x"}}),
        trace(tools=[("search", {"query": "x"})]))
    assert not got.skipped and got.score == 1.0


def test_tool_correctness_costs_no_judge_call_ever():
    judge = FakeJudge({"score": 10})
    ToolCorrectnessMetric(judge=judge).evaluate(
        case(expected_tools=["search"]), trace(tools=[("search", {})]))
    assert judge.calls == []


# ---------------- correctness -----------------------------------------------

def test_correctness_exact_match_short_circuits_without_asking_the_judge():
    judge = FakeJudge({"score": 3})
    got = CorrectnessMetric(judge=judge).evaluate(
        case(expected_output="The limit is 500 requests per minute."),
        trace(output="the limit is  500 requests per minute"))
    assert got.score == 1.0 and got.passed
    assert judge.calls == [], "normalised exact match must never cost a model call"


def test_correctness_numeric_match_tolerates_float_noise_and_surrounding_prose():
    judge = FakeJudge({"score": 0})
    m = CorrectnessMetric(judge=judge)
    assert m.evaluate(case(expected_output="42"), trace(output="The answer is 42.")).score == 1.0
    assert m.evaluate(case(expected_output="3.14159"),
                      trace(output="3.1415900001")).score == 1.0
    assert judge.calls == []


def test_correctness_numeric_mismatch_is_zero_without_a_judge_call():
    judge = FakeJudge({"score": 9})
    got = CorrectnessMetric(judge=judge).evaluate(
        case(expected_output="42"), trace(output="The answer is 41."))
    assert got.score == 0.0 and not got.skipped
    assert judge.calls == []


def test_correctness_falls_through_to_the_judge_when_two_numbers_are_ambiguous():
    judge = FakeJudge({"score": 7, "reason": "close enough"})
    got = CorrectnessMetric(judge=judge).evaluate(
        case(expected_output="Ship 3 units by the 5th"),
        trace(output="Deliver 3 boxes before the 5th of the month"))
    assert len(judge.calls) == 1
    assert got.score == pytest.approx(0.7)


def test_correctness_judge_path_normalises_ten_to_one_and_keeps_the_evidence():
    judge = FakeJudge({"score": 8, "reason": "same facts, different order",
                       "missing_facts": []})
    got = CorrectnessMetric(judge=judge).evaluate(
        case(input="What are the tiers?", expected_output="Free, Pro and Enterprise."),
        trace(output="There are three tiers: Enterprise, Pro, and Free."))
    assert got.score == pytest.approx(0.8) and got.passed
    assert got.reason == "same facts, different order"
    assert got.details["judge"] == "fake"
    assert got.details["judge_raw"]["score"] == 8
    assert "Free, Pro and Enterprise." in judge.prompt
    assert judge.calls[0]["task"] == CORRECTNESS


def test_correctness_clamps_a_judge_that_returns_an_out_of_range_score():
    got = CorrectnessMetric(judge=FakeJudge({"score": 47})).evaluate(
        case(expected_output="a long reference answer"), trace(output="something else"))
    assert got.score == 1.0


def test_correctness_without_a_reference_answer_is_skipped():
    got = CorrectnessMetric(judge=FakeJudge({"score": 9})).evaluate(
        case(), trace(output="anything"))
    assert got.skipped and "no reference" in got.reason


def test_correctness_with_an_unavailable_judge_is_skipped_not_zero():
    """An outage must not be indistinguishable from a regression."""
    judge = FakeJudge({"score": 9}, available=False, name="noop")
    got = CorrectnessMetric(judge=judge).evaluate(
        case(expected_output="a discursive reference answer"),
        trace(output="a different discursive answer"))
    assert got.skipped and got.score == 0.0 and not got.passed
    assert judge.calls == []


def test_correctness_with_no_judge_at_all_is_skipped():
    got = CorrectnessMetric().evaluate(
        case(expected_output="a discursive reference answer"),
        trace(output="a different discursive answer"))
    assert got.skipped


def test_correctness_skips_an_empty_output_rather_than_scoring_it_zero():
    """An absent answer is an absent measurement. The failure is already
    recorded once on the case, and a retrieval-only target has no prose by
    design — scoring it 0.0 would report a quality regression in a system that
    was never asked to generate. Nothing is hidden: a case whose metrics all
    skip does not pass."""
    judge = FakeJudge({"score": 9})
    got = CorrectnessMetric(judge=judge).evaluate(
        case(expected_output="Free, Pro and Enterprise."), trace(output="   "))
    assert got.skipped and not got.passed and judge.calls == []
    assert "no output" in got.reason


def test_correctness_carries_the_target_error_into_the_skip():
    got = CorrectnessMetric().evaluate(
        case(expected_output="Free, Pro and Enterprise."),
        Trace(output="", error="provider timeout"))
    assert got.skipped and got.error == "provider timeout"
    assert "provider timeout" in got.reason


# ---------------- relevance --------------------------------------------------

def test_relevance_judge_path():
    judge = FakeJudge({"score": 9, "reason": "answers the question asked",
                       "unaddressed": []})
    got = RelevanceMetric(judge=judge).evaluate(
        case(input="What is the rate limit?"), trace(output="It is 500 rpm."))
    assert got.score == pytest.approx(0.9) and got.passed
    assert got.details["unaddressed"] == []
    assert len(judge.calls) == 1


def test_relevance_switches_rubric_when_abstention_is_the_expected_behaviour():
    """A refusal graded on the normal rubric looks evasive; on an unanswerable
    question it is the target behaviour, so the prompt has to change."""
    normal = FakeJudge({"score": 2})
    RelevanceMetric(judge=normal).evaluate(
        case(input="What is Q3 revenue?"), trace(output="I don't have that."))

    abstain = FakeJudge({"score": 10, "reason": "declined and said what is missing",
                         "abstained": True})
    got = RelevanceMetric(judge=abstain).evaluate(
        case(input="What is Q3 revenue?", expect_abstention=True),
        trace(output="I don't have that information; the docs do not cover revenue."))

    assert got.score == 1.0 and got.passed
    assert got.details["expect_abstention"] is True
    assert "decline" in abstain.prompt.lower()
    assert abstain.prompt != normal.prompt


def test_relevance_skips_an_empty_output_without_a_judge_call():
    """Same rule as correctness, and deliberately the same rule: two metrics
    disagreeing about what an empty output means would make the run summary
    unreadable."""
    judge = FakeJudge({"score": 9})
    got = RelevanceMetric(judge=judge).evaluate(case(), trace(output=""))
    assert got.skipped and not got.passed and judge.calls == []


def test_relevance_without_an_input_is_skipped():
    got = RelevanceMetric(judge=FakeJudge({"score": 9})).evaluate(
        EvalCase(input=""), trace(output="something"))
    assert got.skipped


# ---------------- hallucination / groundedness -------------------------------

_CTX = ["The rate limit is 500 requests per minute on the Pro plan.",
        "Enterprise customers can request a higher limit."]


def test_groundedness_is_supported_over_checkable_claims():
    judge = FakeJudge({"claims": [
        {"claim": "The rate limit is 500 rpm.", "verdict": "supported"},
        {"claim": "Enterprise can raise it.", "verdict": "supported"},
        {"claim": "Overages cost $0.01 each.", "verdict": "unsupported",
         "evidence": "the passages never mention pricing"},
        {"claim": "Would you like the migration guide?", "verdict": "not_a_claim"},
    ]})
    got = HallucinationMetric(judge=judge).evaluate(
        case(), trace(output="500 rpm, Enterprise can raise it, overages are $0.01 each.",
                      context=_CTX))

    assert got.score == pytest.approx(2 / 3)
    assert not got.passed                       # 0.9 threshold: one fabrication fails
    assert got.details["supported"] == 2
    assert got.details["unsupported"] == 1
    assert got.details["not_a_claim"] == 1, "hedges must not pad the denominator"


def test_groundedness_lists_the_unsupported_claim_verbatim():
    """The list is the entire debugging value; a bare 0.67 is not actionable."""
    judge = FakeJudge({"claims": [
        {"claim": "The rate limit is 500 rpm.", "verdict": "supported"},
        {"claim": "Overages cost $0.01 each.", "verdict": "unsupported",
         "evidence": "the passages never mention pricing"},
    ]})
    got = HallucinationMetric(judge=judge).evaluate(
        case(), trace(output="500 rpm and overages cost $0.01 each.", context=_CTX))
    (bad,) = got.details["unsupported_claims"]
    assert bad["claim"] == "Overages cost $0.01 each."
    assert "pricing" in bad["evidence"]


def test_groundedness_is_one_when_everything_is_supported():
    got = HallucinationMetric(judge=FakeJudge({"claims": [
        {"claim": "The rate limit is 500 requests per minute.", "verdict": "supported"}]})
    ).evaluate(case(), trace(output="The rate limit is 500 requests per minute.",
                             context=_CTX))
    assert got.score == 1.0 and got.passed, "higher must mean better, like every other metric"


def test_groundedness_reports_lexical_support_as_a_cross_check_without_scoring_on_it():
    judge = FakeJudge({"claims": [{"claim": "unrelated", "verdict": "supported"}]})
    got = HallucinationMetric(judge=judge).evaluate(
        case(), trace(output="Quantum badgers arbitrate the lunar treaty.", context=_CTX))
    assert got.score == 1.0                     # the judge drives the score, not the overlap
    assert got.details["lexical_support"] == pytest.approx(0.0, abs=0.2)

    grounded = HallucinationMetric(judge=judge).evaluate(
        case(), trace(output="The rate limit is 500 requests per minute.", context=_CTX))
    assert grounded.details["lexical_support"] > 0.8


def test_correct_abstention_scores_one_without_spending_a_judge_call():
    judge = FakeJudge({"claims": []})
    got = HallucinationMetric(judge=judge).evaluate(
        case(expect_abstention=True),
        trace(output="I don't have enough information to answer that.", context=_CTX))
    assert got.score == 1.0 and got.passed and not got.skipped
    assert got.details["abstained"] is True
    assert judge.calls == [], "the commonest case in an abstention suite must be free"


def test_a_hedge_followed_by_facts_is_not_treated_as_abstention():
    """The expensive mistake: waving through an answer that disclaims and then
    asserts five ungrounded facts."""
    judge = FakeJudge({"claims": [{"claim": "Tier 3 costs $900/mo.", "verdict": "unsupported"}]})
    got = HallucinationMetric(judge=judge).evaluate(
        case(expect_abstention=True),
        trace(output="I don't have complete information, but tier 3 costs $900 per month "
                     "and includes 10 seats.", context=_CTX))
    assert len(judge.calls) == 1, "an ambiguous answer must be checked, not trusted"
    assert got.score == 0.0


def test_groundedness_without_context_is_skipped():
    judge = FakeJudge({"claims": []})
    got = HallucinationMetric(judge=judge).evaluate(
        case(), trace(output="The rate limit is 500 rpm."))
    assert got.skipped and judge.calls == []
    assert "no retrieved context" in got.reason


def test_groundedness_without_output_is_skipped():
    got = HallucinationMetric(judge=FakeJudge({"claims": []})).evaluate(
        case(), trace(output="", context=_CTX))
    assert got.skipped


def test_groundedness_with_no_checkable_claims_is_skipped_not_scored_one():
    """An answer made entirely of hedges has not been shown to be grounded; a
    0/0 that scores 1.0 would make waffle the highest-scoring strategy."""
    judge = FakeJudge({"claims": [
        {"claim": "Can you tell me more?", "verdict": "not_a_claim"},
        {"claim": "Happy to help.", "verdict": "not_a_claim"}]})
    got = HallucinationMetric(judge=judge).evaluate(
        case(), trace(output="Happy to help. Can you tell me more?", context=_CTX))
    assert got.skipped and got.details["not_a_claim"] == 2


def test_groundedness_prompt_carries_the_retrieved_passages():
    judge = FakeJudge({"claims": [{"claim": "x", "verdict": "supported"}]})
    HallucinationMetric(judge=judge).evaluate(
        case(), trace(output="500 rpm", context=_CTX))
    assert "500 requests per minute" in judge.prompt
    assert judge.calls[0]["task"] == HALLUCINATION


# ---------------- context relevance ------------------------------------------

def test_context_relevance_scores_every_chunk_in_a_single_judge_call():
    judge = FakeJudge({"chunks": [{"index": 1, "relevant": True},
                                  {"index": 2, "relevant": False, "reason": "wrong topic"},
                                  {"index": 3, "relevant": True}]})
    got = ContextRelevanceMetric(judge=judge).evaluate(
        case(), trace(context=["a", "b", "c"]))
    assert len(judge.calls) == 1, "one call per chunk would cost more than the system"
    assert got.score == pytest.approx(2 / 3) and got.passed
    assert got.details["relevant"] == 2 and got.details["retrieved"] == 3
    assert [c["index"] for c in got.details["irrelevant"]] == [2]


def test_context_relevance_counts_ungraded_chunks_against_the_score():
    """Scoring over the judge's own subset would let it inflate itself by
    quietly dropping the passages it did not want to defend."""
    judge = FakeJudge({"chunks": [{"index": 1, "relevant": True}]})
    got = ContextRelevanceMetric(judge=judge).evaluate(
        case(), trace(context=["a", "b", "c", "d"]))
    assert got.score == pytest.approx(0.25)
    assert got.details["ungraded"] == 3


def test_context_relevance_without_context_is_skipped():
    judge = FakeJudge({"chunks": []})
    got = ContextRelevanceMetric(judge=judge).evaluate(case(), trace(context=[]))
    assert got.skipped and judge.calls == []


def test_context_relevance_with_no_usable_verdicts_is_skipped_with_an_error():
    got = ContextRelevanceMetric(judge=FakeJudge({"chunks": []})).evaluate(
        case(), trace(context=["a"]))
    assert got.skipped and got.error


# ---------------- failure containment ----------------------------------------

@pytest.mark.parametrize("metric_cls", [CorrectnessMetric, RelevanceMetric,
                                        HallucinationMetric, ContextRelevanceMetric])
def test_a_judge_error_becomes_a_skip_and_never_escapes(metric_cls):
    judge = RaisingJudge(JudgeError("upstream 503"))
    got = metric_cls(judge=judge).evaluate(
        case(expected_output="a discursive reference answer"),
        trace(output="a different discursive answer", context=_CTX))
    assert got.skipped and not got.passed and got.score == 0.0
    assert "503" in got.error
    assert "judge failed" in got.reason


@pytest.mark.parametrize("metric_cls", [CorrectnessMetric, RelevanceMetric,
                                        HallucinationMetric, ContextRelevanceMetric])
def test_an_unexpected_exception_also_becomes_a_skip(metric_cls):
    """A run over 200 cases must not die on case 37 because a provider client
    raised something nobody anticipated."""
    got = metric_cls(judge=RaisingJudge(RuntimeError("socket closed"))).evaluate(
        case(expected_output="a discursive reference answer"),
        trace(output="a different discursive answer", context=_CTX))
    assert got.skipped and "RuntimeError" in got.error


@pytest.mark.parametrize("payload", [{}, {"score": "excellent"}, {"score": None},
                                     {"score": True}, ["not", "a", "dict"], None])
def test_a_malformed_judge_payload_is_a_skip_not_an_invented_zero(payload):
    got = CorrectnessMetric(judge=FakeJudge(payload)).evaluate(
        case(expected_output="a discursive reference answer"),
        trace(output="a different discursive answer"))
    assert got.skipped and got.error and got.score == 0.0


def test_groundedness_survives_junk_inside_the_claims_list():
    judge = FakeJudge({"claims": ["a bare string", None,
                                  {"claim": "ok", "verdict": "supported"},
                                  {"claim": "no verdict key"}]})
    got = HallucinationMetric(judge=judge).evaluate(
        case(), trace(output="something", context=_CTX))
    assert got.score == 1.0                     # one supported, junk ignored
    assert got.details["not_a_claim"] == 1


# ---------------- factory -----------------------------------------------------

def test_build_metrics_defaults_to_every_metric_at_the_default_thresholds():
    metrics = build_metrics()
    assert {m.name for m in metrics} == set(DEFAULT_THRESHOLDS)
    for m in metrics:
        assert m.threshold == DEFAULT_THRESHOLDS[m.name]


def test_build_metrics_honours_order_selection_and_threshold_overrides():
    metrics = build_metrics([RELEVANCE, TOOL_CORRECTNESS], {RELEVANCE: 0.42})
    assert [m.name for m in metrics] == [RELEVANCE, TOOL_CORRECTNESS]
    assert metrics[0].threshold == 0.42
    assert metrics[1].threshold == DEFAULT_THRESHOLDS[TOOL_CORRECTNESS]


def test_build_metrics_forwards_options_and_the_judge():
    judge = FakeJudge({"score": 5})
    metrics = build_metrics([TOOL_CORRECTNESS, CORRECTNESS], judge=judge,
                            order_sensitive=False, allow_extra_calls=True)
    assert metrics[0].order_sensitive is False and metrics[0].allow_extra_calls is True
    assert all(m.judge is judge for m in metrics)


def test_build_metrics_rejects_an_unknown_name_instead_of_silently_dropping_it():
    """A typo that drops a metric produces a green run that measured less than
    it claimed to — the worst failure available to a tool built to be believed."""
    with pytest.raises(ValueError, match="unknown metric"):
        build_metrics([CORRECTNESS, "relevence"])


def test_only_tool_correctness_is_free():
    by_name = {m.name: m for m in build_metrics()}
    assert by_name[TOOL_CORRECTNESS].uses_judge is False
    assert all(by_name[n].uses_judge for n in
               (CORRECTNESS, RELEVANCE, HALLUCINATION, CONTEXT_RELEVANCE))


# ---------------- context budgeting (regression) -----------------------------
# These pin a bug found by running the framework against a real corpus: every
# context chunk was clipped to a fixed 1200 characters before reaching the
# judge, but retrieved chunks arrive neighbour-expanded and routinely exceed
# that. The groundedness judge was shown roughly half the evidence the answer
# had actually been generated from, and duly reported supported claims as
# unsupported — a false hallucination report on exactly the long passages most
# likely to carry the answer.

from codeforge.eval.metrics import (MAX_CHUNK_CHARS, MAX_CONTEXT_CHARS,
                                    _context_block)


def _chunk(text, title="t"):
    return RetrievedChunk(text=text, title=title)


def test_a_realistic_chunk_reaches_the_judge_whole():
    """A 2.1k-character passage — the size that triggered the bug — must not
    be clipped when the context is small enough to afford it."""
    passage = "Day 2 covers Dataflow internals. " + ("filler sentence. " * 120)
    assert len(passage) > MAX_CHUNK_CHARS

    block, truncated = _context_block([_chunk(passage)])
    assert truncated == 0
    assert "…[truncated]" not in block
    assert passage.strip() in block


def test_budget_is_shared_not_applied_per_chunk():
    chunks = [_chunk("x" * 3000) for _ in range(4)]
    block, truncated = _context_block(chunks)
    # 24000 // 4 = 6000 per chunk, so 3000-char passages all survive whole.
    assert truncated == 0
    assert len(block) <= MAX_CONTEXT_CHARS + 200      # headers add a little


def test_many_chunks_degrade_to_the_floor_and_report_truncation():
    chunks = [_chunk("y" * 5000) for _ in range(30)]
    block, truncated = _context_block(chunks)
    assert truncated == 30
    # The floor deliberately wins over the shared budget: a passage clipped
    # below it is too mutilated to judge against, so the prompt is allowed to
    # exceed MAX_CONTEXT_CHARS rather than the evidence being destroyed. What
    # must hold is that it stays bounded by the floor, not that it fits.
    assert len(block) <= 30 * (MAX_CHUNK_CHARS + 200)
    assert "…[truncated]" in block


def test_truncation_is_reported_in_groundedness_details():
    """A clipped passage makes an 'unsupported' verdict potentially an artefact,
    so the report must say clipping happened rather than hide it."""
    judge = FakeJudge({"claims": [
        {"claim": "a", "verdict": "supported"},
        {"claim": "b", "verdict": "unsupported", "evidence": ""},
    ]})
    metric = HallucinationMetric(judge=judge, threshold=0.9)
    trace = Trace(output="a and b.",
                  context=[_chunk("z" * 5000) for _ in range(30)])
    score = metric.evaluate(EvalCase(input="q"), trace)

    assert score.details["context_truncated"] == 30


def test_no_truncation_reported_when_everything_fits():
    judge = FakeJudge({"claims": [{"claim": "a", "verdict": "supported"}]})
    metric = HallucinationMetric(judge=judge, threshold=0.9)
    trace = Trace(output="a.", context=[_chunk("short passage")])
    score = metric.evaluate(EvalCase(input="q"), trace)

    assert score.details["context_truncated"] == 0
    assert score.score == 1.0


def test_empty_context_block_is_safe():
    assert _context_block([]) == ("", 0)
