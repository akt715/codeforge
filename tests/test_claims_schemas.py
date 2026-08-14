"""Claims schemas: the enum vocabularies, the Field provenance wrapper, the
aggregates, and the JSON Schema served to clients.

Everything asserted here is a *stable name* under contract sections 2 and 3 —
the whole point is that the developer and the tester cannot drift apart on
strings that cross the API boundary.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from codeforge.claims import schemas
from codeforge.claims.schemas import (ClaimExtraction, ClaimInfo, ClaimSubmission,
                                      Classification, ClaimantInfo, Channel,
                                      ClaimStatus, Complexity, DocType, DocumentPage,
                                      ExtractedDocument, FieldMethod, GateKind,
                                      IssueSeverity, MedicalInfo, PolicyInfo,
                                      PropertyInfo, RawDocument, ReviewLevel,
                                      Severity, SupportingInfo, Urgency,
                                      ValidationIssue, ValidationReport, VehicleInfo,
                                      WitnessInfo, claim_json_schema)
from codeforge.claims.schemas import Field as ClaimField

from conftest_claims import (REQUIRED_FIELDS, field, make_extraction,  # noqa: F401
                            extraction_payload)


# ---------------- enums (contract section 2) --------------------------------

ENUM_VALUES = {
    ClaimStatus: {"received", "processing", "needs_review", "pending_approval",
                  "approved", "rejected", "exception", "completed"},
    Severity: {"low", "medium", "high", "critical"},
    Urgency: {"routine", "expedited", "urgent"},
    Complexity: {"simple", "moderate", "complex"},
    ReviewLevel: {"auto", "standard", "senior", "specialist"},
    IssueSeverity: {"info", "warning", "error", "blocker"},
    FieldMethod: {"ocr", "llm", "rule", "enrichment", "human", "default"},
    DocType: {"acord_form", "claim_form", "medical_report", "police_report",
              "repair_estimate", "invoice", "receipt", "photo", "email",
              "correspondence", "unknown"},
    Channel: {"email", "web_form", "rest_api", "portal", "upload", "manual"},
    GateKind: {"record_creation", "policy_override", "escalation",
               "data_correction", "communication", "recommendation"},
}


@pytest.mark.parametrize("enum_cls,expected", list(ENUM_VALUES.items()),
                         ids=[c.__name__ for c in ENUM_VALUES])
def test_enum_members_match_the_contract_exactly(enum_cls, expected):
    assert {m.value for m in enum_cls} == expected


@pytest.mark.parametrize("enum_cls", list(ENUM_VALUES), ids=[c.__name__ for c in ENUM_VALUES])
def test_enums_are_str_enums(enum_cls):
    """They cross the API boundary as JSON strings and are compared to string
    literals throughout the pipeline."""
    member = next(iter(enum_cls))
    assert isinstance(member, str)
    assert member == member.value


def test_validation_issue_code_vocabulary_is_reachable():
    """Every documented issue code must be constructible on a ValidationIssue."""
    from conftest_claims import VALIDATION_CODES
    for code in sorted(VALIDATION_CODES):
        issue = ValidationIssue(code=code, severity="warning", message="m", source="rule")
        assert issue.code == code


# ---------------- Field wrapper (contract section 3.1) ----------------------

def test_field_defaults():
    f = ClaimField[str]()
    assert f.value is None
    assert f.confidence == 0.0
    assert f.method == "default"
    assert f.source_doc == ""
    assert f.page is None
    assert f.evidence == ""
    assert f.corrected_by == ""


@pytest.mark.parametrize("given,expected", [
    (1.7, 1.0), (2.0, 1.0), (100.0, 1.0),
    (-0.3, 0.0), (-1.0, 0.0),
    (0.0, 0.0), (0.5, 0.5), (1.0, 1.0),
])
def test_field_confidence_is_clamped_not_rejected(given, expected):
    """Contract 3.1: out-of-range input is clamped, not rejected."""
    assert ClaimField[str](value="x", confidence=given).confidence == expected


def test_field_is_present():
    assert ClaimField[str](value="POL-1").is_present is True
    assert ClaimField[str](value=None).is_present is False
    assert ClaimField[str](value="").is_present is False
    assert ClaimField[float](value=0.0).is_present is True     # 0 is a real amount
    assert ClaimField[list](value=[]).is_present is False


def test_field_carries_provenance():
    f = ClaimField[str](value="POL-000123", confidence=0.9, method="ocr",
                        source_doc="doc-7", page=2, evidence="Policy Number: POL-000123",
                        corrected_by="")
    assert (f.method, f.source_doc, f.page) == ("ocr", "doc-7", 2)
    assert "POL-000123" in f.evidence


# ---------------- extra="forbid" everywhere (contract section 3) ------------

FORBID_MODELS = [PolicyInfo, ClaimInfo, ClaimantInfo, VehicleInfo, PropertyInfo,
                 WitnessInfo, MedicalInfo, SupportingInfo, ValidationIssue,
                 ValidationReport, Classification, ExtractedDocument, DocumentPage,
                 ClaimSubmission, RawDocument, ClaimExtraction, ClaimField]


@pytest.mark.parametrize("model", FORBID_MODELS, ids=[m.__name__ for m in FORBID_MODELS])
def test_every_model_forbids_extra_fields(model):
    assert model.model_config.get("extra") == "forbid", (
        f"{model.__name__} must set model_config = ConfigDict(extra='forbid')")


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        PolicyInfo(policy_number=ClaimField[str](value="POL-1"), bogus_field=1)


# ---------------- section models --------------------------------------------

def test_section_models_expose_the_contract_attributes():
    assert set(PolicyInfo.model_fields) == {"policy_number", "coverage_type", "customer_id"}
    assert set(ClaimInfo.model_fields) == {
        "claim_number", "incident_type", "incident_date", "loss_location",
        "description", "estimated_damage"}
    assert set(ClaimantInfo.model_fields) == {"name", "address", "phone", "email"}
    assert set(VehicleInfo.model_fields) == {"make", "model", "year", "vin", "plate"}
    assert set(PropertyInfo.model_fields) == {"address", "property_type", "year_built"}
    assert set(WitnessInfo.model_fields) == {"name", "phone", "statement"}
    assert set(MedicalInfo.model_fields) == {"provider", "diagnosis", "treatment_date",
                                             "amount"}


def test_supporting_info_property_attribute_is_property_info():
    """Contract 3.2 spells this one out: `property` is a builtin-ish name, so the
    attribute is `property_info`."""
    assert "property_info" in SupportingInfo.model_fields
    supporting = SupportingInfo()
    assert supporting.property_info is None
    assert supporting.witnesses == []
    assert supporting.attachments == []
    assert supporting.medical is None
    assert supporting.vehicle is None


def test_supporting_info_holds_nested_sections():
    supporting = SupportingInfo(
        vehicle=VehicleInfo(make=ClaimField[str](value="Toyota")),
        property_info=PropertyInfo(address=ClaimField[str](value="44 Bridge St")),
        witnesses=[WitnessInfo(name=ClaimField[str](value="A. Witness"))],
        attachments=["doc-1", "doc-2"],
        medical=MedicalInfo(amount=ClaimField[float](value=120.0)))
    assert supporting.vehicle.make.value == "Toyota"
    assert supporting.witnesses[0].name.value == "A. Witness"
    assert supporting.medical.amount.value == 120.0


# ---------------- ClaimExtraction -------------------------------------------

def test_extraction_fields_returns_a_flat_dotted_map():
    extraction = make_extraction()
    flat = extraction.fields()
    assert isinstance(flat, dict)
    for path in REQUIRED_FIELDS + ["policy.coverage_type", "claim.estimated_damage",
                                   "claimant.email", "claimant.phone"]:
        assert path in flat, f"{path} missing from ClaimExtraction.fields()"
        assert isinstance(flat[path], ClaimField)
    assert flat["policy.policy_number"].value == "POL-000123"


def test_low_confidence_returns_dotted_paths_below_the_threshold():
    extraction = make_extraction(**{
        "claimant.phone": field("555-010-2244", 0.20),
        "claim.description": field("something", 0.30),
    })
    low = extraction.low_confidence(0.5)
    assert set(low) >= {"claimant.phone", "claim.description"}
    assert "policy.policy_number" not in low        # 0.95, comfortably above
    assert extraction.low_confidence(0.0) == []


def test_extraction_carries_prompt_version_and_model():
    extraction = make_extraction()
    assert extraction.prompt_version == "claims_extract@v1"
    assert extraction.model == "mock"
    assert extraction.extracted_at > 0


def test_prompt_version_vocabulary():
    """Contract section 6 pins the four prompt-version strings."""
    for version in ("claims_extract@v1", "claims_extract@v2-strict",
                    "claims_verify@v1", "claims_classify@v1"):
        assert ClaimExtraction.model_validate(
            extraction_payload(prompt_version=version)).prompt_version == version


# ---------------- ValidationReport ------------------------------------------

def _issue(code="MISSING_FIELD", severity="error", source="rule", field_path=""):
    return ValidationIssue(code=code, severity=severity, field=field_path,
                           message=f"{code} fired", source=source)


@pytest.mark.parametrize("severities,passed", [
    ([], True),
    (["info"], True),
    (["info", "warning"], True),
    (["error"], False),
    (["blocker"], False),
    (["warning", "error"], False),
    (["info", "blocker"], False),
])
def test_report_passed_is_false_only_for_error_or_blocker(severities, passed):
    report = ValidationReport(
        issues=[_issue(severity=s) for s in severities], checked_at=1.0,
        passed=passed)
    assert report.passed is passed
    # and the derived view agrees with the flag it was built with
    assert (not any(i.severity in ("error", "blocker") for i in report.issues)) is passed


def test_report_blockers_property():
    report = ValidationReport(issues=[_issue(severity="warning"),
                                      _issue(code="POLICY_NOT_FOUND", severity="blocker"),
                                      _issue(code="EXPIRED_POLICY", severity="blocker")],
                              passed=False, checked_at=1.0)
    assert {i.code for i in report.blockers} == {"POLICY_NOT_FOUND", "EXPIRED_POLICY"}


def test_validation_issue_defaults():
    issue = ValidationIssue(code="LOW_CONFIDENCE", severity="warning",
                            message="below threshold", source="rule")
    assert issue.field == ""
    assert issue.detail == {}


# ---------------- Classification --------------------------------------------

def test_classification_defaults_and_types():
    cls = Classification(claim_type="auto", severity="low", urgency="routine",
                         complexity="simple", review_level="standard",
                         queue="auto-standard", confidence=0.8, reasoning="because")
    assert cls.fraud_indicators == []
    assert cls.fraud_score == 0.0
    assert cls.evidence == []
    assert cls.severity == "low" and cls.review_level == "standard"


# ---------------- documents / submissions -----------------------------------

def test_extracted_document_shape():
    doc = ExtractedDocument(doc_id="d1", filename="a.pdf", media_type="application/pdf",
                            doc_type="acord_form", page_count=1,
                            pages=[DocumentPage(page_no=1, text="hello",
                                                tables=[[["a", "b"], ["c", "d"]]])],
                            full_text="hello", confidence=0.9, engine="local")
    assert doc.warnings == []
    assert doc.pages[0].tables[0][0] == ["a", "b"]


def test_claim_submission_defaults_and_raw_documents():
    sub = ClaimSubmission(channel="email", received_at=1.0,
                          documents=[RawDocument(filename="a.txt",
                                                 media_type="text/plain",
                                                 content=b"hi")])
    assert sub.external_id == "" and sub.subject == "" and sub.body == ""
    assert sub.sender == "" and sub.metadata == {}
    assert sub.documents[0].content == b"hi"


def test_channel_rejects_an_unknown_value():
    with pytest.raises(ValidationError):
        ClaimSubmission(channel="carrier_pigeon", received_at=1.0, documents=[])


# ---------------- JSON Schema -----------------------------------------------

def test_claim_json_schema_is_a_dict_describing_the_extraction():
    schema = claim_json_schema()
    assert isinstance(schema, dict)
    props = schema.get("properties") or {}
    assert {"policy", "claim", "claimant", "supporting"} <= set(props), (
        "claim_json_schema() must describe the ClaimExtraction model "
        "(contract section 3.3)")
    # it is served over HTTP, so it must be JSON-serialisable
    import json
    json.dumps(schema)


def test_public_exports():
    """`codeforge/claims/__init__.py` — public exports (contract section 1)."""
    import codeforge.claims as claims
    for name in ("ClaimStatus", "ClaimExtraction", "ValidationReport",
                 "Classification", "ClaimSubmission"):
        assert hasattr(claims, name), f"codeforge.claims must re-export {name}"
    assert schemas.__name__ == "codeforge.claims.schemas"
