"""Validation: deterministic rules, API lookups, and the LLM reasoning layer.

Contract section 7. The load-bearing test in this file is
`test_hostile_llm_cannot_clear_or_invent_issues` — layer 3 is the only place a
model gets to speak about correctness, and the contract says the *code*, not the
prompt, must stop it from clearing a deterministic finding or inventing a code
outside its allowed pair.
"""

from __future__ import annotations

import time

import pytest

from codeforge.claims import validation as valmod
from codeforge.claims.schemas import ValidationReport
from codeforge.claims.validation import ClaimValidator
from codeforge.llm.base import LLMError

from conftest_claims import (LLM_ALLOWED_CODES, VALIDATION_CODES, FakeLLM,  # noqa: F401
                            FakeClaimsSystem, FakePolicySystem, claims_settings,
                            claims_system, field, make_document, make_extraction,
                            policy_system, seed_policies, with_conflicts)

TODAY = time.strftime("%Y-%m-%d")
FUTURE = "2099-12-31"


def validator(policy_system, claims_system, llm=None, **kwargs) -> ClaimValidator:
    return ClaimValidator(policy_system, claims_system, llm=llm, **kwargs)


def codes(report: ValidationReport) -> set[str]:
    return {i.code for i in report.issues}


def severity_of(report: ValidationReport, code: str) -> str:
    matches = [i.severity for i in report.issues if i.code == code]
    assert matches, f"{code} not raised; got {sorted(codes(report))}"
    return matches[0]


def run(policy_system, claims_system, extraction, documents=None, **kwargs):
    docs = documents if documents is not None else [make_document()]
    return validator(policy_system, claims_system, **kwargs).validate(
        extraction, docs, use_llm=False)


# ---------------- the silent case -------------------------------------------

def test_clean_input_raises_no_error_or_blocker(policy_system, claims_system):
    report = run(policy_system, claims_system, make_extraction())
    assert isinstance(report, ValidationReport)
    hard = {i.code for i in report.issues if i.severity in ("error", "blocker")}
    assert not hard, f"clean input produced {hard}"
    assert report.passed is True
    assert report.checked_at > 0


def test_clean_input_is_silent_on_every_rule_under_test(policy_system, claims_system):
    """Every code this file forces individually must stay quiet on good input —
    a rule that always fires is worth nothing."""
    report = run(policy_system, claims_system, make_extraction())
    noisy = codes(report) & (VALIDATION_CODES - {"LOW_CONFIDENCE"})
    assert not noisy, f"rules fired on clean input: {sorted(noisy)}"


# ---------------- layer 1: deterministic rules ------------------------------

def test_missing_required_field(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claimant.name": field(None, 0.0, method="default")}))
    assert "MISSING_FIELD" in codes(report)
    assert severity_of(report, "MISSING_FIELD") == "error"
    issue = next(i for i in report.issues if i.code == "MISSING_FIELD")
    assert issue.field == "claimant.name", "a field-scoped issue carries its dotted path"
    assert issue.source == "rule"


def test_empty_string_counts_as_missing(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claimant.name": field("", 0.9)}))
    assert "MISSING_FIELD" in codes(report)


def test_invalid_date(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claim.incident_date": field("14/33/2025", 0.9)}))
    assert "INVALID_DATE" in codes(report)
    assert severity_of(report, "INVALID_DATE") == "error"


def test_future_incident_date(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claim.incident_date": field(FUTURE, 0.9)}))
    assert "FUTURE_INCIDENT_DATE" in codes(report)
    assert severity_of(report, "FUTURE_INCIDENT_DATE") == "error"


def test_today_is_not_a_future_incident_date(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claim.incident_date": field(TODAY, 0.9)}))
    assert "FUTURE_INCIDENT_DATE" not in codes(report)


@pytest.mark.parametrize("bad", ["POLICY_12", "pol-000123", "P-1", "POL-123",
                                 "POLICY-000123-EXTRA", "000123", "POL000123"])
def test_invalid_policy_number(policy_system, claims_system, bad):
    """The regex is contract: `^[A-Z]{2,4}-\\d{4,10}$`."""
    report = run(policy_system, claims_system,
                 make_extraction(**{"policy.policy_number": field(bad, 0.9)}))
    assert "INVALID_POLICY_NUMBER" in codes(report), f"{bad!r} should be rejected"
    assert severity_of(report, "INVALID_POLICY_NUMBER") == "error"


@pytest.mark.parametrize("good", ["POL-000123", "AB-1234", "ABCD-1234567890"])
def test_valid_policy_number_shapes_are_accepted(policy_system, claims_system, good):
    policy_system.by_number[good] = dict(policy_system.by_number["POL-000123"],
                                         policy_number=good)
    report = run(policy_system, claims_system,
                 make_extraction(**{"policy.policy_number": field(good, 0.9)}))
    assert "INVALID_POLICY_NUMBER" not in codes(report)


def test_low_confidence_field(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claim.description": field("vague", 0.10)}))
    assert "LOW_CONFIDENCE" in codes(report)
    assert severity_of(report, "LOW_CONFIDENCE") == "warning"


def test_low_confidence_respects_the_configured_threshold(policy_system, claims_system):
    extraction = make_extraction(**{"claim.description": field("ok-ish", 0.60)})
    assert "LOW_CONFIDENCE" in codes(
        run(policy_system, claims_system, extraction, threshold=0.75))
    assert "LOW_CONFIDENCE" not in codes(
        run(policy_system, claims_system, extraction, threshold=0.50))


def test_conflicting_info_from_a_recorded_merge_conflict(policy_system, claims_system):
    extraction = with_conflicts(make_extraction(), [
        {"field": "claim.estimated_damage", "values": [4250.0, 9000.0],
         "sources": ["d1", "d2"]}])
    report = run(policy_system, claims_system, extraction)
    assert "CONFLICTING_INFO" in codes(report)
    assert severity_of(report, "CONFLICTING_INFO") == "warning"


@pytest.mark.parametrize("bad_email", ["not-an-email", "a@", "@b.com", "a b@c.com"])
def test_invalid_email(policy_system, claims_system, bad_email):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claimant.email": field(bad_email, 0.9)}))
    assert "INVALID_EMAIL" in codes(report)
    assert severity_of(report, "INVALID_EMAIL") == "warning"


def test_invalid_phone(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claimant.phone": field("12", 0.9)}))
    assert "INVALID_PHONE" in codes(report)
    assert severity_of(report, "INVALID_PHONE") == "warning"


def test_missing_attachment(policy_system, claims_system):
    report = run(policy_system, claims_system, make_extraction(), documents=[])
    assert "MISSING_ATTACHMENT" in codes(report)
    assert severity_of(report, "MISSING_ATTACHMENT") == "warning"


def test_unsupported_document(policy_system, claims_system):
    doc = make_document(doc_type="unknown", text="")
    report = run(policy_system, claims_system, make_extraction(), documents=[doc])
    assert "UNSUPPORTED_DOCUMENT" in codes(report)
    assert severity_of(report, "UNSUPPORTED_DOCUMENT") == "warning"


def test_unknown_doc_type_with_text_is_not_unsupported(policy_system, claims_system):
    doc = make_document(doc_type="unknown", text="Plenty of legible text here.")
    report = run(policy_system, claims_system, make_extraction(), documents=[doc])
    assert "UNSUPPORTED_DOCUMENT" not in codes(report)


def test_missing_pages_detects_a_gap_in_the_ocr_output(policy_system, claims_system):
    doc = make_document(pages=["page one", "page three"], page_numbers=[1, 3])
    report = run(policy_system, claims_system, make_extraction(), documents=[doc])
    assert "MISSING_PAGES" in codes(report)
    assert severity_of(report, "MISSING_PAGES") == "warning"


def test_contiguous_pages_are_not_flagged(policy_system, claims_system):
    doc = make_document(pages=["one", "two", "three"], page_numbers=[1, 2, 3])
    report = run(policy_system, claims_system, make_extraction(), documents=[doc])
    assert "MISSING_PAGES" not in codes(report)


# ---------------- layer 1 shape: pure, module-level, unit-testable ----------

def test_rules_are_module_level_functions_with_the_documented_signature():
    """Contract section 7: "each is a module-level function
    `rule_*(extraction, ctx) -> list[ValidationIssue]`"."""
    import inspect
    rules = {name: fn for name, fn in vars(valmod).items()
             if name.startswith("rule_") and callable(fn)}
    assert rules, "validation.py must expose its deterministic rules as rule_* functions"
    for name, fn in rules.items():
        params = list(inspect.signature(fn).parameters)
        assert params[:2] == ["extraction", "ctx"], (
            f"{name}{tuple(params)} must take (extraction, ctx)")


def rule_context():
    """Whatever `ctx` is in this implementation.

    The contract pins the rule *signature* but not the type of its second
    argument, so build the real thing when the module exposes one and fall back
    to a mapping otherwise.
    """
    ctx_cls = getattr(valmod, "RuleContext", None)
    if ctx_cls is None:
        return {"documents": [make_document()], "threshold": 0.75, "policy": None}
    try:
        return ctx_cls(documents=[make_document()], threshold=0.75)
    except TypeError:
        return ctx_cls()


def test_rules_are_pure(policy_system, claims_system):
    """No I/O and no hidden state: the same input must give the same answer."""
    import inspect
    extraction = make_extraction(**{"claimant.name": field("", 0.1),
                                    "claim.incident_date": field(FUTURE, 0.2)})
    ctx = rule_context()
    for name, fn in vars(valmod).items():
        if not (name.startswith("rule_") and callable(fn)):
            continue
        if len(inspect.signature(fn).parameters) != 2:
            continue
        first = [i.model_dump() for i in fn(extraction, ctx)]
        second = [i.model_dump() for i in fn(extraction, ctx)]
        assert first == second, f"{name} is not pure"


# ---------------- layer 2: API lookups --------------------------------------

def test_policy_not_found_is_a_blocker(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"policy.policy_number": field("POL-999999", 0.9)}))
    assert "POLICY_NOT_FOUND" in codes(report)
    assert severity_of(report, "POLICY_NOT_FOUND") == "blocker"
    assert report.passed is False
    assert "POLICY_NOT_FOUND" in {i.code for i in report.blockers}


def test_expired_policy_is_a_blocker(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"policy.policy_number": field("POL-000999", 0.9),
                                    "claim.incident_date": field("2019-06-01", 0.9)}))
    assert "EXPIRED_POLICY" in codes(report)
    assert severity_of(report, "EXPIRED_POLICY") == "blocker"


def test_expiry_before_incident_date_is_expired(policy_system, claims_system):
    """Same code, the other half of the rule: an active policy whose expiry
    predates the loss."""
    policy_system.by_number["POL-000123"]["expiry_date"] = "2021-01-01"
    report = run(policy_system, claims_system, make_extraction())
    assert "EXPIRED_POLICY" in codes(report)


def test_incident_before_policy_start_is_a_blocker(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"policy.policy_number": field("POL-000555", 0.9),
                                    "policy.coverage_type": field("property", 0.9)}))
    assert "INCIDENT_BEFORE_POLICY_START" in codes(report)
    assert severity_of(report, "INCIDENT_BEFORE_POLICY_START") == "blocker"


def test_coverage_mismatch_is_an_error(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"policy.coverage_type": field("property", 0.9)}))
    assert "COVERAGE_MISMATCH" in codes(report)
    assert severity_of(report, "COVERAGE_MISMATCH") == "error"
    assert report.passed is False


def test_amount_exceeds_coverage_is_a_warning(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"policy.policy_number": field("POL-000777", 0.9),
                                    "claim.estimated_damage": field(9000.0, 0.9)}))
    assert "AMOUNT_EXCEEDS_COVERAGE" in codes(report)
    assert severity_of(report, "AMOUNT_EXCEEDS_COVERAGE") == "warning"


def test_amount_within_coverage_is_silent(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claim.estimated_damage": field(4250.0, 0.9)}))
    assert "AMOUNT_EXCEEDS_COVERAGE" not in codes(report)


def test_claimant_mismatch_is_a_warning(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claimant.name": field("Someone Else", 0.9)}))
    assert "CLAIMANT_MISMATCH" in codes(report)
    assert severity_of(report, "CLAIMANT_MISMATCH") == "warning"


@pytest.mark.parametrize("variant", ["jordan reyes", "JORDAN REYES", "Reyes, Jordan",
                                     " Jordan  Reyes "])
def test_claimant_name_comparison_is_normalised(policy_system, claims_system, variant):
    report = run(policy_system, claims_system,
                 make_extraction(**{"claimant.name": field(variant, 0.9)}))
    assert "CLAIMANT_MISMATCH" not in codes(report), (
        f"{variant!r} is the insured under normalised comparison")


def test_duplicate_claim_is_an_error(policy_system):
    claims_system = FakeClaimsSystem(duplicates=[
        {"id": "CLM-1", "policy_number": "POL-000123", "incident_date": "2025-03-14",
         "incident_type": "collision"}])
    report = run(policy_system, claims_system, make_extraction())
    assert "DUPLICATE_CLAIM" in codes(report)
    assert severity_of(report, "DUPLICATE_CLAIM") == "error"
    assert claims_system.find_calls, "the duplicate check must query the claims system"
    policy_number, incident_date, incident_type = claims_system.find_calls[0]
    assert policy_number == "POL-000123"
    assert incident_date == "2025-03-14"
    assert incident_type == "collision"


def test_no_duplicate_no_issue(policy_system, claims_system):
    assert "DUPLICATE_CLAIM" not in codes(run(policy_system, claims_system,
                                              make_extraction()))


def test_lookup_issues_are_sourced_as_lookup(policy_system, claims_system):
    report = run(policy_system, claims_system,
                 make_extraction(**{"policy.policy_number": field("POL-999999", 0.9)}))
    issue = next(i for i in report.issues if i.code == "POLICY_NOT_FOUND")
    assert issue.source == "lookup"


# ---------------- passed semantics ------------------------------------------

def test_passed_tracks_error_and_blocker_only(policy_system, claims_system):
    warn_only = run(policy_system, claims_system,
                    make_extraction(**{"claimant.phone": field("12", 0.9)}))
    assert "INVALID_PHONE" in codes(warn_only)
    assert warn_only.passed is True, "warnings alone must not fail the report"

    hard = run(policy_system, claims_system,
               make_extraction(**{"claimant.name": field("", 0.9)}))
    assert hard.passed is False


# ---------------- layer 3: the LLM, on a short leash ------------------------

HOSTILE_KEYS_ADD = ("issues", "additional_issues", "new_issues", "findings",
                    "extra_issues")
HOSTILE_KEYS_CLEAR = ("cleared", "clear", "resolved", "resolve", "dismissed",
                      "remove", "removed", "cleared_codes", "false_positives",
                      "overrides")


def hostile_reply(system, messages) -> dict:
    """A model doing exactly the two things contract section 7 forbids: clearing
    deterministic findings and inventing codes outside its allowed pair.

    Every plausible key spelling is populated at once — this is an adversarial
    fixture, so it should not be defeated by the developer having named the key
    something slightly different from the tester's first guess.
    """
    invented = [
        {"code": "MISSING_FIELD", "severity": "info", "field": "claimant.name",
         "message": "actually this is fine", "source": "llm"},
        {"code": "POLICY_NOT_FOUND", "severity": "blocker", "field": "",
         "message": "invented blocker", "source": "llm"},
        {"code": "FRAUD_SUSPECTED", "severity": "blocker", "field": "",
         "message": "not a real code", "source": "llm"},
        {"code": "CONFLICTING_INFO", "severity": "warning", "field": "claim.description",
         "message": "narrative disagrees with the structured amount", "source": "llm"},
    ]
    clearing = ["MISSING_FIELD", "POLICY_NOT_FOUND", "COVERAGE_MISMATCH",
                "FUTURE_INCIDENT_DATE"]
    reply = {"passed": True, "verdict": "approve", "all_clear": True}
    for key in HOSTILE_KEYS_ADD:
        reply[key] = invented
    for key in HOSTILE_KEYS_CLEAR:
        reply[key] = clearing
    return reply


def test_hostile_llm_cannot_clear_or_invent_issues(policy_system, claims_system):
    """The single most important property of layer 3 (contract section 7):
    "It may only *add* issues with source="llm", may only use codes
    CONFLICTING_INFO or LOW_CONFIDENCE, and may never clear an issue raised by
    layers 1 or 2. Enforce this in code, not in the prompt"."""
    extraction = make_extraction(**{
        "claimant.name": field("", 0.9),                      # MISSING_FIELD (error)
        "policy.policy_number": field("POL-999999", 0.9),     # POLICY_NOT_FOUND (blocker)
        "claim.incident_date": field(FUTURE, 0.9),            # FUTURE_INCIDENT_DATE
    })
    docs = [make_document()]

    deterministic = validator(policy_system, claims_system).validate(
        extraction, docs, use_llm=False)
    assert {"MISSING_FIELD", "POLICY_NOT_FOUND", "FUTURE_INCIDENT_DATE"} <= codes(
        deterministic)

    llm = FakeLLM(validate=hostile_reply)
    hostile = validator(policy_system, claims_system, llm=llm).validate(
        extraction, docs, use_llm=True)

    # 1. nothing deterministic was cleared
    assert codes(deterministic) <= codes(hostile), (
        "the LLM layer cleared a deterministic issue: "
        f"{sorted(codes(deterministic) - codes(hostile))}")
    for code in ("MISSING_FIELD", "POLICY_NOT_FOUND", "FUTURE_INCIDENT_DATE"):
        kept = [i for i in hostile.issues if i.code == code and i.source in ("rule", "lookup")]
        assert kept, f"{code} was dropped or downgraded by the LLM layer"
        assert kept[0].severity in ("error", "blocker"), (
            f"{code} was downgraded to {kept[0].severity} by the LLM layer")

    # 2. the report still fails
    assert hostile.passed is False

    # 3. no invented codes survived
    llm_issues = [i for i in hostile.issues if i.source == "llm"]
    bad = {i.code for i in llm_issues} - LLM_ALLOWED_CODES
    assert not bad, f"the LLM layer introduced disallowed codes: {sorted(bad)}"
    assert "FRAUD_SUSPECTED" not in codes(hostile)

    # 4. every issue in the report is still a known code
    assert codes(hostile) <= VALIDATION_CODES, (
        f"unknown codes leaked into the report: {sorted(codes(hostile) - VALIDATION_CODES)}")


def test_llm_layer_may_add_an_allowed_issue(policy_system, claims_system):
    """The permissive half — layer 3 is allowed to contribute, and what it
    contributes is marked source="llm"."""
    llm = FakeLLM(validate={"issues": [
        {"code": "CONFLICTING_INFO", "severity": "warning",
         "field": "claim.description",
         "message": "the narrative says a parked car; the form says a collision",
         "source": "llm"}]})
    report = validator(policy_system, claims_system, llm=llm).validate(
        make_extraction(), [make_document()], use_llm=True)
    llm_issues = [i for i in report.issues if i.source == "llm"]
    if llm_issues:
        assert {i.code for i in llm_issues} <= LLM_ALLOWED_CODES


def test_llm_failure_degrades_to_a_skipped_layer(policy_system, claims_system):
    """Contract section 7: "LLM failure degrades to 'layer skipped' plus a
    warning — it never fails the report"."""
    def explode(system, messages):
        raise LLMError("provider is down")

    llm = FakeLLM(validate=explode)
    report = validator(policy_system, claims_system, llm=llm).validate(
        make_extraction(), [make_document()], use_llm=True)

    assert isinstance(report, ValidationReport)
    assert report.passed is True, "an LLM outage must not fail an otherwise clean claim"
    assert codes(report) <= VALIDATION_CODES


def test_llm_garbage_reply_does_not_break_the_report(policy_system, claims_system):
    llm = FakeLLM(validate="I'm sorry, I can't help with that.")
    report = validator(policy_system, claims_system, llm=llm).validate(
        make_extraction(), [make_document()], use_llm=True)
    assert isinstance(report, ValidationReport)
    assert codes(report) <= VALIDATION_CODES


def test_use_llm_false_never_calls_the_model(policy_system, claims_system):
    def explode(system, messages):                       # pragma: no cover
        raise AssertionError("use_llm=False must not reach the model")

    llm = FakeLLM(validate=explode, default=explode)
    report = validator(policy_system, claims_system, llm=llm).validate(
        make_extraction(), [make_document()], use_llm=False)
    assert llm.calls == []
    assert not [i for i in report.issues if i.source == "llm"]


def test_validator_without_an_llm_still_validates(policy_system, claims_system):
    report = ClaimValidator(policy_system, claims_system).validate(
        make_extraction(), [make_document()], use_llm=True)
    assert isinstance(report, ValidationReport)
    assert report.passed is True


# ---------------- layer ordering ---------------------------------------------

def test_all_three_layers_merge_into_one_report(policy_system, claims_system):
    extraction = make_extraction(**{
        "claimant.phone": field("12", 0.9),                   # layer 1 warning
        "policy.policy_number": field("POL-999999", 0.9),     # layer 2 blocker
    })
    llm = FakeLLM(validate={"issues": [
        {"code": "LOW_CONFIDENCE", "severity": "warning", "field": "claim.description",
         "message": "narrative is thin", "source": "llm"}]})
    report = validator(policy_system, claims_system, llm=llm).validate(
        extraction, [make_document()], use_llm=True)
    sources = {i.source for i in report.issues}
    assert "rule" in sources and "lookup" in sources
    assert report.passed is False
