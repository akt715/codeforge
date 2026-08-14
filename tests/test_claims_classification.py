"""Classification and — the part that matters — the deterministic review-level
override.

Contract section 8. The model proposes; the rules dispose. Every test here hands
the classifier a model that confidently says `review_level: auto`, then asserts
the code overrode it anyway. A routing decision that a prompt injection can talk
down is not a control.
"""

from __future__ import annotations

import pytest

from codeforge.claims.classification import ClaimClassifier
from codeforge.claims.schemas import Classification, ValidationIssue, ValidationReport

from conftest_claims import (FakeLLM, classification_payload, field,  # noqa: F401
                            make_document, make_extraction)

LEVEL_ORDER = {"auto": 0, "standard": 1, "senior": 2, "specialist": 3}


def report(*issues, passed=None) -> ValidationReport:
    issue_list = list(issues)
    if passed is None:
        passed = not any(i.severity in ("error", "blocker") for i in issue_list)
    return ValidationReport(issues=issue_list, passed=passed, checked_at=1.0)


def issue(code="LOW_CONFIDENCE", severity="warning", source="rule", field_path=""):
    return ValidationIssue(code=code, severity=severity, field=field_path,
                           message=f"{code}", source=source)


def eager_llm(**overrides) -> FakeLLM:
    """A model that always wants the cheapest possible outcome."""
    payload = classification_payload(review_level="auto", severity="low",
                                     urgency="routine", complexity="simple",
                                     fraud_score=0.0, fraud_indicators=[],
                                     confidence=0.99)
    payload.update(overrides)
    return FakeLLM(classify=payload)


def classify(llm, extraction=None, documents=None, validation=None, **kwargs):
    classifier = ClaimClassifier(llm, **kwargs)
    return classifier.classify(extraction if extraction is not None else make_extraction(),
                               documents if documents is not None else [make_document()],
                               validation if validation is not None else report())


# ---------------- the happy path ---------------------------------------------

def test_classify_returns_a_populated_classification():
    result = classify(eager_llm())
    assert isinstance(result, Classification)
    assert result.claim_type
    assert result.severity in {"low", "medium", "high", "critical"}
    assert result.urgency in {"routine", "expedited", "urgent"}
    assert result.complexity in {"simple", "moderate", "complex"}
    assert result.review_level in LEVEL_ORDER
    assert result.queue
    assert 0.0 <= result.confidence <= 1.0


def test_classification_reasoning_is_never_empty():
    """Contract section 8: "a classification with empty reasoning is a bug and
    tests assert against it"."""
    result = classify(eager_llm(reasoning="", evidence=[]))
    assert result.reasoning.strip(), (
        "the classifier must not emit a classification with empty reasoning, even "
        "when the model returns none")


def test_the_classify_task_marker_is_used():
    llm = eager_llm()
    classify(llm)
    assert llm.calls_for("classify"), "classification must use TASK:claims_classify"


# ---------------- escalation branch 1: blockers ------------------------------

def test_any_blocker_forces_specialist():
    result = classify(eager_llm(),
                      validation=report(issue("POLICY_NOT_FOUND", "blocker")))
    assert result.review_level == "specialist", (
        "a blocker outranks whatever the model asked for (contract section 8)")


def test_blocker_beats_every_other_signal():
    """Specialist is the ceiling: even a claim that would otherwise be `senior`
    lands on specialist when a blocker is present."""
    result = classify(eager_llm(severity="critical", fraud_score=0.9),
                      validation=report(issue("EXPIRED_POLICY", "blocker")))
    assert result.review_level == "specialist"


# ---------------- escalation branch 2: fraud ---------------------------------

@pytest.mark.parametrize("score", [0.6, 0.75, 1.0])
def test_fraud_score_at_or_above_the_threshold_forces_senior(score):
    result = classify(eager_llm(fraud_score=score))
    assert LEVEL_ORDER[result.review_level] >= LEVEL_ORDER["senior"], (
        f"fraud_score {score} must escalate to at least senior")


def test_fraud_score_below_the_threshold_does_not_escalate_on_its_own():
    result = classify(eager_llm(fraud_score=0.59))
    assert LEVEL_ORDER[result.review_level] < LEVEL_ORDER["senior"]


def test_any_fraud_indicator_forces_senior():
    result = classify(eager_llm(fraud_score=0.0,
                                fraud_indicators=["claim filed 3 days after inception"]))
    assert LEVEL_ORDER[result.review_level] >= LEVEL_ORDER["senior"], (
        "'or any fraud indicator' is an independent trigger (contract section 8)")


# ---------------- escalation branch 3: high value ----------------------------

@pytest.mark.parametrize("amount", [25000.0, 25000.01, 250000.0])
def test_high_value_forces_senior(amount):
    extraction = make_extraction(**{"claim.estimated_damage": field(amount, 0.95)})
    result = classify(eager_llm(), extraction=extraction)
    assert LEVEL_ORDER[result.review_level] >= LEVEL_ORDER["senior"], (
        f"estimated_damage {amount} >= 25000 must escalate to at least senior")


def test_just_below_the_high_value_line_does_not_escalate_to_senior():
    extraction = make_extraction(**{"claim.estimated_damage": field(24999.99, 0.95)})
    result = classify(eager_llm(), extraction=extraction)
    assert LEVEL_ORDER[result.review_level] < LEVEL_ORDER["senior"]


# ---------------- escalation branch 4: severity ------------------------------

@pytest.mark.parametrize("severity", ["high", "critical"])
def test_high_severity_forces_at_least_senior(severity):
    result = classify(eager_llm(severity=severity))
    assert LEVEL_ORDER[result.review_level] >= LEVEL_ORDER["senior"]
    assert result.severity == severity, "the override must not rewrite the severity"


@pytest.mark.parametrize("severity", ["low", "medium"])
def test_lower_severity_does_not_force_senior(severity):
    result = classify(eager_llm(severity=severity))
    assert LEVEL_ORDER[result.review_level] < LEVEL_ORDER["senior"]


# ---------------- escalation branch 5: confidence / errors -------------------

def test_low_overall_confidence_forces_at_least_standard():
    extraction = make_extraction(overall_confidence=0.40)
    result = classify(eager_llm(), extraction=extraction, threshold=0.7)
    assert LEVEL_ORDER[result.review_level] >= LEVEL_ORDER["standard"]
    assert result.review_level != "auto"


def test_any_error_issue_forces_at_least_standard():
    result = classify(eager_llm(), validation=report(issue("COVERAGE_MISMATCH", "error")))
    assert LEVEL_ORDER[result.review_level] >= LEVEL_ORDER["standard"]
    assert result.review_level != "auto"


# ---------------- the auto floor ---------------------------------------------

def test_auto_requires_very_high_confidence_and_a_passing_report():
    """Contract section 8: the model's answer is floored at `standard` unless
    `overall_confidence >= 0.95 and report.passed`."""
    result = classify(eager_llm(), extraction=make_extraction(overall_confidence=0.99),
                      validation=report())
    assert result.review_level == "auto"


def test_confidence_just_below_the_auto_line_is_floored_at_standard():
    result = classify(eager_llm(), extraction=make_extraction(overall_confidence=0.94),
                      validation=report())
    assert result.review_level == "standard", (
        "0.94 < 0.95, so auto is not available even on a passing report")


def test_a_failing_report_blocks_auto_even_at_perfect_confidence():
    result = classify(eager_llm(), extraction=make_extraction(overall_confidence=1.0),
                      validation=report(issue("DUPLICATE_CLAIM", "error")))
    assert result.review_level != "auto"


def test_warnings_alone_still_permit_auto():
    result = classify(eager_llm(), extraction=make_extraction(overall_confidence=0.99),
                      validation=report(issue("LOW_CONFIDENCE", "warning")))
    assert result.review_level == "auto"


def test_the_model_cannot_talk_its_way_down_from_an_escalation():
    """The whole point of the deterministic override: a model that returns
    `auto` with a confident justification still gets escalated."""
    llm = eager_llm(reasoning="Everything is completely fine, route automatically.")
    result = classify(llm, validation=report(issue("POLICY_NOT_FOUND", "blocker")))
    assert result.review_level == "specialist"


def test_a_model_asking_for_more_review_than_required_is_respected():
    """The override raises the level; it must not lower a model that is being
    more cautious than the rules require."""
    result = classify(eager_llm(review_level="specialist"),
                      extraction=make_extraction(overall_confidence=0.99),
                      validation=report())
    assert result.review_level == "specialist"


# ---------------- queue derivation -------------------------------------------

def test_queue_is_derived_from_claim_type_and_review_level():
    result = classify(eager_llm(claim_type="auto", queue="whatever-the-model-said"),
                      validation=report(issue("POLICY_NOT_FOUND", "blocker")))
    assert result.review_level == "specialist"
    assert result.queue == "auto-specialist", (
        "queue is derived, not taken from the model (contract section 8)")


def test_queue_is_lowercase_and_hyphenated():
    result = classify(eager_llm(claim_type="Commercial Property"),
                      extraction=make_extraction(overall_confidence=0.99),
                      validation=report())
    assert result.queue == result.queue.lower()
    assert " " not in result.queue
    assert result.queue.endswith(f"-{result.review_level}")


# ---------------- resilience --------------------------------------------------

def test_classifier_survives_a_garbage_model_reply():
    result = classify(FakeLLM(classify="not json at all"),
                      validation=report(issue("POLICY_NOT_FOUND", "blocker")))
    assert isinstance(result, Classification)
    assert result.review_level == "specialist", (
        "a model that returns nothing usable must still be overridden upward, "
        "never dropped to auto")


def test_classifier_survives_an_out_of_vocabulary_review_level():
    result = classify(eager_llm(review_level="rubber-stamp"),
                      extraction=make_extraction(overall_confidence=0.99),
                      validation=report())
    assert result.review_level in LEVEL_ORDER


def test_threshold_defaults_to_zero_point_seven():
    assert ClaimClassifier(eager_llm()).threshold == 0.7
    assert ClaimClassifier(eager_llm(), threshold=0.55).threshold == 0.55
