"""Multi-stage extraction: per-document LLM calls, field-level merge with
precedence and conflict detection, self-validation, coercion, and the
alternative-prompt retry.

Contract section 6. The LLM is a fake or a patched MockProvider throughout —
assertions are on *structure and behaviour* (which fields won, what the
confidence arithmetic produced, which prompt version was recorded), never on
generated prose.
"""

from __future__ import annotations

import pytest

from codeforge.claims.extraction import ClaimExtractor
from codeforge.claims.schemas import ClaimExtraction
from codeforge.llm.base import LLMError

from conftest_claims import (REQUIRED_FIELDS, MockPatchLLM, claims_settings,  # noqa: F401
                            clean_submission, clean_submission_data,
                            find_field_nodes, make_document, patch_field, set_key,
                            build_submission, messy_submission,
                            messy_submission_data)


def extractor(llm, **kwargs) -> ClaimExtractor:
    return ClaimExtractor(llm, **kwargs)


@pytest.fixture
def bare_submission(clean_submission_data):
    """A submission with no free text of its own.

    Merge and confidence arithmetic is asserted against this rather than the
    full fixture so the only inputs are the documents the test hands over —
    otherwise an implementation that also extracts from `subject`/`body`
    contributes a third, unpatched set of values and the arithmetic under test
    is no longer observable.
    """
    return build_submission({**clean_submission_data, "subject": "", "body": "",
                             "documents": []})


ACORD_TEXT = ("ACORD LOSS NOTICE\nPolicy Number: POL-000123\nInsured: Jordan Reyes\n"
              "Date of Loss: 2025-03-14\nEstimated Damage: $4,250.00\n")
EMAIL_TEXT = ("From: jordan@example.com\nSubject: my claim\n"
              "Policy POL-000123, loss on 2025-03-14, about $9,000.00 of damage.\n")


# ---------------- stage 1: one LLM call per document ------------------------

def test_extract_makes_one_extract_call_per_document(claims_settings, clean_submission):
    llm = MockPatchLLM(claims_settings)
    docs = [make_document(doc_id="d1", text=ACORD_TEXT),
            make_document(doc_id="d2", filename="thread.eml", doc_type="email",
                          text=EMAIL_TEXT)]
    result = extractor(llm).extract(clean_submission, docs)

    assert isinstance(result, ClaimExtraction)
    calls = llm.calls_for("extract")
    for call in calls:
        assert "TASK:claims_extract" in call["system"]
    for doc in docs:
        matched = [c for c in calls if doc.filename in c["user"]]
        assert len(matched) == 1, f"{doc.filename} got {len(matched)} extract calls"
    assert len(calls) == len(docs), (
        "contract section 6 stage 1: one TASK:claims_extract call per document. "
        f"{len(calls)} calls were made for {len(docs)} documents — the extra "
        "pass appears to be over the submission's own subject/body, which is a "
        "reasonable idea but is not in the contract (and costs a model call per "
        "claim). Either amend section 6 or drop the pass.")


def test_extract_runs_a_self_validation_pass(claims_settings, clean_submission):
    llm = MockPatchLLM(claims_settings)
    extractor(llm).extract(clean_submission, [make_document(text=ACORD_TEXT)])
    assert llm.calls_for("verify"), (
        "contract section 6 stage 3: a second TASK:claims_verify call must check "
        "each field against the source text")


def test_extract_with_no_documents_still_returns_an_extraction(claims_settings,
                                                               clean_submission):
    result = extractor(MockPatchLLM(claims_settings)).extract(clean_submission, [])
    assert isinstance(result, ClaimExtraction)
    assert 0.0 <= result.overall_confidence <= 1.0


# ---------------- stage 2: merge ---------------------------------------------

def _extract_patch(by_doc: dict):
    """Per-document patch keyed on a marker appearing in the user prompt."""
    def patch(payload, system, messages):
        user = messages[-1]["content"] if messages else ""
        for marker, edits in by_doc.items():
            if marker in user:
                for name, spec in edits.items():
                    patch_field(payload, name, **spec)
                break
        return payload
    return patch


def test_merge_highest_confidence_wins(claims_settings, bare_submission):
    llm = MockPatchLLM(claims_settings, patches={"extract": _extract_patch({
        "ACORD": {"policy_number": {"value": "POL-000123", "confidence": 0.55}},
        "From: jordan": {"policy_number": {"value": "POL-000999", "confidence": 0.95}},
    })})
    docs = [make_document(doc_id="d1", text=ACORD_TEXT, doc_type="acord_form"),
            make_document(doc_id="d2", filename="t.eml", text=EMAIL_TEXT,
                          doc_type="email")]
    result = extractor(llm).extract(bare_submission, docs)
    assert result.policy.policy_number.value == "POL-000999", (
        "contract section 6 stage 2: highest confidence wins the merge")


def test_merge_ties_break_on_document_priority(claims_settings, bare_submission):
    """acord_form > claim_form > police_report > invoice/repair_estimate > email
    > unknown (contract section 6 stage 2)."""
    llm = MockPatchLLM(claims_settings, patches={"extract": _extract_patch({
        "ACORD": {"policy_number": {"value": "POL-000123", "confidence": 0.80}},
        "From: jordan": {"policy_number": {"value": "POL-000999", "confidence": 0.80}},
    })})
    docs = [make_document(doc_id="d2", filename="t.eml", text=EMAIL_TEXT,
                          doc_type="email"),                      # listed first
            make_document(doc_id="d1", text=ACORD_TEXT, doc_type="acord_form")]
    result = extractor(llm).extract(bare_submission, docs)
    assert result.policy.policy_number.value == "POL-000123", (
        "an equal-confidence tie must go to the higher-priority document type, "
        "not to input order")


def test_merge_records_a_conflict_between_two_high_confidence_sources(
        claims_settings, bare_submission):
    llm = MockPatchLLM(claims_settings, patches={"extract": _extract_patch({
        "ACORD": {"estimated_damage": {"value": 4250.0, "confidence": 0.93}},
        "From: jordan": {"estimated_damage": {"value": 9000.0, "confidence": 0.91}},
    })})
    docs = [make_document(doc_id="d1", text=ACORD_TEXT, doc_type="acord_form"),
            make_document(doc_id="d2", filename="t.eml", text=EMAIL_TEXT,
                          doc_type="email")]
    result = extractor(llm).extract(bare_submission, docs)

    conflicts = getattr(result, "conflicts", None)
    assert conflicts, ("contract section 6 stage 2: a disagreement between two "
                       "high-confidence sources must be recorded on the "
                       "extraction's `conflicts` list")
    blob = repr(conflicts)
    assert "estimated_damage" in blob


def test_merge_does_not_flag_a_conflict_when_sources_agree(claims_settings,
                                                           bare_submission):
    llm = MockPatchLLM(claims_settings, patches={"extract": _extract_patch({
        "ACORD": {"estimated_damage": {"value": 4250.0, "confidence": 0.93}},
        "From: jordan": {"estimated_damage": {"value": 4250.0, "confidence": 0.91}},
    })})
    docs = [make_document(doc_id="d1", text=ACORD_TEXT, doc_type="acord_form"),
            make_document(doc_id="d2", filename="t.eml", text=EMAIL_TEXT,
                          doc_type="email")]
    result = extractor(llm).extract(bare_submission, docs)
    conflicts = getattr(result, "conflicts", []) or []
    assert not any("estimated_damage" in repr(c) for c in conflicts)


def test_merged_field_keeps_the_winning_document_as_its_source(claims_settings,
                                                               bare_submission):
    llm = MockPatchLLM(claims_settings, patches={"extract": _extract_patch({
        "ACORD": {"policy_number": {"value": "POL-000123", "confidence": 0.99}},
        "From: jordan": {"policy_number": {"value": "POL-000999", "confidence": 0.10}},
    })})
    docs = [make_document(doc_id="d1", text=ACORD_TEXT, doc_type="acord_form"),
            make_document(doc_id="d2", filename="t.eml", text=EMAIL_TEXT,
                          doc_type="email")]
    result = extractor(llm).extract(bare_submission, docs)
    assert result.policy.policy_number.source_doc == "d1", (
        "provenance must follow the value that won the merge (contract 3.1)")


# ---------------- confidence arithmetic --------------------------------------

def test_confidence_is_scaled_by_source_document_quality(claims_settings,
                                                          bare_submission):
    """Contract section 6: per-field confidence is multiplied by
    `0.5 + 0.5 * doc.confidence`."""
    llm = MockPatchLLM(claims_settings, patches={
        "extract": _extract_patch({"ACORD": {
            "policy_number": {"value": "POL-000123", "confidence": 1.0}}}),
    })
    poor = make_document(doc_id="d1", text=ACORD_TEXT, confidence=0.0)
    result = extractor(llm).extract(bare_submission, [poor])
    assert result.policy.policy_number.confidence == pytest.approx(0.5, abs=0.02), (
        "a document with OCR confidence 0.0 must halve the field confidence")


def test_confidence_from_a_perfect_document_is_unscaled(claims_settings,
                                                         bare_submission):
    llm = MockPatchLLM(claims_settings, patches={
        "extract": _extract_patch({"ACORD": {
            "policy_number": {"value": "POL-000123", "confidence": 0.8}}}),
        # keep self-validation from second-guessing the value under test
        "verify": lambda payload, system, messages: payload,
    })
    doc = make_document(doc_id="d1", text=ACORD_TEXT, confidence=1.0)
    result = extractor(llm).extract(bare_submission, [doc])
    assert result.policy.policy_number.confidence == pytest.approx(0.8, abs=0.02)


def test_a_rejected_self_validation_verdict_halves_confidence(claims_settings,
                                                               bare_submission):
    """Contract section 6 stage 3: "a rejected field has its confidence
    multiplied by 0.5"."""
    baseline_llm = MockPatchLLM(claims_settings, patches={
        "extract": _extract_patch({"ACORD": {
            "policy_number": {"value": "POL-000123", "confidence": 0.9}}})})
    doc = make_document(doc_id="d1", text=ACORD_TEXT, confidence=1.0)
    baseline = extractor(baseline_llm).extract(bare_submission, [doc])

    def reject_policy_number(payload, system, messages):
        verdicts = {"policy.policy_number": {"verdict": "rejected", "ok": False,
                                             "supported": False,
                                             "reason": "not found in source text"}}
        return {"fields": verdicts, "verdicts": verdicts}

    rejecting = MockPatchLLM(claims_settings, patches={
        "extract": _extract_patch({"ACORD": {
            "policy_number": {"value": "POL-000123", "confidence": 0.9}}}),
        "verify": reject_policy_number})
    rejected = extractor(rejecting).extract(bare_submission, [doc])

    assert rejected.policy.policy_number.confidence == pytest.approx(
        baseline.policy.policy_number.confidence * 0.5, abs=0.02)


def test_confidence_is_clamped_even_when_the_model_overshoots(claims_settings,
                                                               bare_submission):
    llm = MockPatchLLM(claims_settings, patches={
        "extract": _extract_patch({"ACORD": {
            "policy_number": {"value": "POL-000123", "confidence": 4.2}}})})
    result = extractor(llm).extract(bare_submission,
                                    [make_document(doc_id="d1", text=ACORD_TEXT)])
    for path, fld in result.fields().items():
        assert 0.0 <= fld.confidence <= 1.0, f"{path} escaped the [0,1] clamp"


def test_overall_confidence_is_the_minimum_over_required_fields(claims_settings,
                                                                 bare_submission):
    llm = MockPatchLLM(claims_settings, patches={
        "extract": _extract_patch({"ACORD": {
            "policy_number": {"value": "POL-000123", "confidence": 0.9},
            "incident_type": {"value": "collision", "confidence": 0.8},
            "incident_date": {"value": "2025-03-14", "confidence": 0.4},
            "name": {"value": "Jordan Reyes", "confidence": 0.7},
            # a non-required field left far below the minimum must NOT drag it down
            "description": {"value": "rear-ended", "confidence": 0.05},
        }})})
    doc = make_document(doc_id="d1", text=ACORD_TEXT, confidence=1.0)
    result = extractor(llm).extract(bare_submission, [doc])

    required = [result.fields()[p].confidence for p in REQUIRED_FIELDS]
    assert result.overall_confidence == pytest.approx(min(required), abs=0.02), (
        "overall_confidence is the minimum over "
        f"{REQUIRED_FIELDS} (contract section 6)")


# ---------------- stage 4: coercion ------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("2025-03-14", "2025-03-14"),
    ("03/14/2025", "2025-03-14"),
    ("14 March 2025", "2025-03-14"),
    ("March 14, 2025", "2025-03-14"),
])
def test_normalize_date_produces_iso_8601(raw, expected):
    from codeforge.claims.extraction import normalize_date
    assert normalize_date(raw) == expected


def test_normalize_date_returns_empty_for_nonsense():
    from codeforge.claims.extraction import normalize_date
    for junk in ("", "sometime last spring", "not a date"):
        assert normalize_date(junk) in ("", None)


@pytest.mark.parametrize("raw,expected", [
    ("$4,250.00", 4250.0),
    ("4250", 4250.0),
    ("4,250.50", 4250.5),
    ("USD 4250.00", 4250.0),
    (4250.0, 4250.0),
])
def test_parse_amount_handles_currency_strings(raw, expected):
    from codeforge.claims.extraction import parse_amount
    assert parse_amount(raw) == pytest.approx(expected)


def test_parse_amount_returns_none_for_nonsense():
    from codeforge.claims.extraction import parse_amount
    for junk in ("", "a lot", "n/a"):
        assert parse_amount(junk) is None


def test_uncoercible_value_keeps_value_none(claims_settings, bare_submission):
    """Contract section 6 stage 4: "A value that cannot be coerced keeps
    value=None"."""
    llm = MockPatchLLM(claims_settings, patches={
        "extract": _extract_patch({"ACORD": {
            "incident_date": {"value": "sometime last spring", "confidence": 0.9},
            "estimated_damage": {"value": "quite a lot", "confidence": 0.9}}})})
    result = extractor(llm).extract(bare_submission,
                                    [make_document(doc_id="d1", text=ACORD_TEXT)])
    assert result.claim.incident_date.value in (None, "")
    assert result.claim.estimated_damage.value is None


def test_dates_are_normalised_through_the_pipeline(claims_settings, bare_submission):
    llm = MockPatchLLM(claims_settings, patches={
        "extract": _extract_patch({"ACORD": {
            "incident_date": {"value": "03/14/2025", "confidence": 0.9}}})})
    result = extractor(llm).extract(bare_submission,
                                    [make_document(doc_id="d1", text=ACORD_TEXT)])
    assert result.claim.incident_date.value == "2025-03-14"


def test_amounts_are_coerced_to_float(claims_settings, bare_submission):
    llm = MockPatchLLM(claims_settings, patches={
        "extract": _extract_patch({"ACORD": {
            "estimated_damage": {"value": "$4,250.00", "confidence": 0.9}}})})
    result = extractor(llm).extract(bare_submission,
                                    [make_document(doc_id="d1", text=ACORD_TEXT)])
    assert isinstance(result.claim.estimated_damage.value, float)
    assert result.claim.estimated_damage.value == pytest.approx(4250.0)


# ---------------- stage 5: retry with the stricter prompt --------------------

def test_prompt_version_is_v1_on_a_clean_first_pass(claims_settings, clean_submission):
    result = extractor(MockPatchLLM(claims_settings)).extract(
        clean_submission, [make_document(doc_id="d1", text=ACORD_TEXT)])
    assert result.prompt_version == "claims_extract@v1"


def test_llm_error_triggers_one_retry_with_the_strict_prompt(claims_settings,
                                                              clean_submission):
    """Contract section 6 stage 5: on LLMError or schema failure, retry once with
    a stricter prompt and record `claims_extract@v2-strict`."""
    llm = MockPatchLLM(
        claims_settings,
        fail={"extract": lambda n: LLMError("model unavailable") if n == 1 else None})
    result = extractor(llm).extract(clean_submission,
                                    [make_document(doc_id="d1", text=ACORD_TEXT)])
    assert result.prompt_version == "claims_extract@v2-strict"
    assert len(llm.calls_for("extract")) >= 2


def test_schema_failure_also_triggers_the_strict_retry(claims_settings,
                                                        clean_submission):
    """`complete_json` surfaces an unparseable reply as LLMError("model did not
    return valid JSON"); that is a schema failure and must take the same v2
    branch as a transport failure."""
    llm = MockPatchLLM(
        claims_settings,
        fail={"extract": lambda n: LLMError("model did not return valid JSON")
              if n == 1 else None})
    result = extractor(llm).extract(clean_submission,
                                    [make_document(doc_id="d1", text=ACORD_TEXT)])
    assert result.prompt_version == "claims_extract@v2-strict"


def test_the_model_name_is_recorded_on_the_extraction(claims_settings,
                                                       clean_submission):
    result = extractor(MockPatchLLM(claims_settings)).extract(
        clean_submission, [make_document(doc_id="d1", text=ACORD_TEXT)])
    assert result.model, "every extraction records the model that produced it"


def test_threshold_is_configurable(claims_settings, clean_submission):
    extract = ClaimExtractor(MockPatchLLM(claims_settings), threshold=0.42)
    assert extract.threshold == 0.42
    assert ClaimExtractor(MockPatchLLM(claims_settings)).threshold == 0.75


# ---------------- the messy fixture end to end -------------------------------

def test_messy_submission_yields_low_confidence_or_missing_required_fields(
        claims_settings, messy_submission):
    """The deliberately broken fixture must not silently produce a confident
    extraction — that is the failure mode the whole review layer exists for."""
    llm = MockPatchLLM(claims_settings)
    docs = [make_document(doc_id="d1", filename=d.filename,
                          text=d.content.decode(), doc_type="unknown", confidence=0.4)
            for d in messy_submission.documents]
    result = extractor(llm).extract(messy_submission, docs)
    assert result.overall_confidence < 0.95
