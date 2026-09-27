"""Claim data model: enums, the provenance-carrying `Field` wrapper, the
extraction/validation/classification aggregates, and the JSON Schema served to
clients.

The one idea the rest of the module is built on: **no extracted value is ever a
bare Python value.** Everything the model, OCR or a reviewer produces arrives
wrapped in `Field`, carrying the confidence, the method that produced it, the
document and page it came from, and the verbatim snippet that supports it. An
adjuster reviewing a machine-read claim has to be able to answer "why does it
say $8,400?" without opening the PDF, and a pipeline that stores `8400.0` can
never answer that question afterwards.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, field_validator, model_validator
# The `Field` name in this module is the provenance wrapper below, which is the
# name the whole codebase reads against. Pydantic's own field-descriptor helper
# is therefore aliased rather than the other way round.
from pydantic import Field as PydField

T = TypeVar("T")


class _ValueEnum(str, Enum):
    """A `str` enum that renders as its value everywhere.

    Python 3.11 changed `format()` for mixed-in enums: `f"{ReviewLevel.AUTO}"`
    is `"auto"` on 3.10 but `"ReviewLevel.AUTO"` on 3.11+. Queue names, log
    lines and exception details in this module are built with f-strings, so on
    a modern interpreter they silently leaked the class name (a queue called
    `commercial-property-ReviewLevel.AUTO` routes nowhere). Pinning `__str__`
    and `__format__` to `str`'s own implementations is exactly what 3.11's
    `StrEnum` does, and keeps the behaviour identical on 3.10.
    """

    __str__ = str.__str__
    __format__ = str.__format__


class ClaimStatus(_ValueEnum):
    RECEIVED = "received"
    PROCESSING = "processing"
    NEEDS_REVIEW = "needs_review"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXCEPTION = "exception"
    COMPLETED = "completed"


class Severity(_ValueEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Urgency(_ValueEnum):
    ROUTINE = "routine"
    EXPEDITED = "expedited"
    URGENT = "urgent"


class Complexity(_ValueEnum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class ReviewLevel(_ValueEnum):
    AUTO = "auto"
    STANDARD = "standard"
    SENIOR = "senior"
    SPECIALIST = "specialist"


class IssueSeverity(_ValueEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    BLOCKER = "blocker"


class FieldMethod(_ValueEnum):
    OCR = "ocr"
    LLM = "llm"
    RULE = "rule"
    ENRICHMENT = "enrichment"
    HUMAN = "human"
    DEFAULT = "default"


class DocType(_ValueEnum):
    ACORD_FORM = "acord_form"
    CLAIM_FORM = "claim_form"
    MEDICAL_REPORT = "medical_report"
    POLICE_REPORT = "police_report"
    REPAIR_ESTIMATE = "repair_estimate"
    INVOICE = "invoice"
    RECEIPT = "receipt"
    PHOTO = "photo"
    EMAIL = "email"
    CORRESPONDENCE = "correspondence"
    UNKNOWN = "unknown"


class Channel(_ValueEnum):
    EMAIL = "email"
    WEB_FORM = "web_form"
    REST_API = "rest_api"
    PORTAL = "portal"
    UPLOAD = "upload"
    MANUAL = "manual"


class GateKind(_ValueEnum):
    RECORD_CREATION = "record_creation"
    POLICY_OVERRIDE = "policy_override"
    ESCALATION = "escalation"
    DATA_CORRECTION = "data_correction"
    COMMUNICATION = "communication"
    RECOMMENDATION = "recommendation"


#: Ordered worst-last, so `max(..., key=SEVERITY_ORDER.get)` picks the winner
#: and a report can be reduced to "did anything land at error or above".
SEVERITY_ORDER = {IssueSeverity.INFO: 0, IssueSeverity.WARNING: 1,
                  IssueSeverity.ERROR: 2, IssueSeverity.BLOCKER: 3}

#: Escalation ladder for review levels. `classification` only ever moves a claim
#: *up* this list, never down — see `ClaimClassifier.classify`.
REVIEW_ORDER = {ReviewLevel.AUTO: 0, ReviewLevel.STANDARD: 1,
                ReviewLevel.SENIOR: 2, ReviewLevel.SPECIALIST: 3}

#: Every code `ValidationIssue.code` may carry. Kept as a frozenset rather than
#: an enum because the LLM layer is filtered against it at runtime (a model that
#: invents `POLICY_LOOKS_ODD` must be dropped, not crash the report).
ISSUE_CODES = frozenset({
    "MISSING_FIELD", "INVALID_DATE",
    "INVALID_POLICY_NUMBER", "DUPLICATE_CLAIM",
    "CONFLICTING_INFO", "LOW_CONFIDENCE",
    "MISSING_ATTACHMENT", "UNSUPPORTED_DOCUMENT",
    "EXPIRED_POLICY", "POLICY_NOT_FOUND",
    "COVERAGE_MISMATCH", "FUTURE_INCIDENT_DATE",
    "INCIDENT_BEFORE_POLICY_START", "AMOUNT_EXCEEDS_COVERAGE",
    "CLAIMANT_MISMATCH", "INVALID_EMAIL",
    "INVALID_PHONE", "MISSING_PAGES",
})

#: Codes the LLM validation layer is permitted to raise. Anything else it
#: returns is discarded — see `ClaimValidator._llm_layer`.
LLM_ISSUE_CODES = frozenset({"CONFLICTING_INFO", "LOW_CONFIDENCE"})

EXCEPTION_CODES = frozenset({
    "OCR_FAILURE", "MISSING_PAGES", "API_FAILURE",
    "LOW_CONFIDENCE", "SCHEMA_VALIDATION", "LLM_FAILURE",
    "TIMEOUT", "RATE_LIMIT", "UNSUPPORTED_FORMAT",
    "ENRICHMENT_FAILURE", "UNKNOWN",
})

#: Pipeline stages in execution order. `ClaimAudit.stage` is one of these, and
#: `process(from_stage=...)` resumes by slicing this tuple.
PIPELINE_STAGES = ("intake", "classify_documents", "ocr", "extract",
                   "self_validate", "enrich", "validate", "classify",
                   "route", "gate", "commit")

#: The four fields a claim cannot be processed without. `overall_confidence` is
#: the minimum over these, so a claim is only as trustworthy as its weakest
#: identifying fact.
REQUIRED_FIELDS = ("policy.policy_number", "claim.incident_type",
                   "claim.incident_date", "claimant.name")


class Field(BaseModel, Generic[T]):
    """One extracted value plus everything needed to defend it.

    `confidence` is clamped rather than rejected: it arrives from a language
    model that will occasionally emit `1.2` or `95` (meaning percent), and
    failing the whole extraction over a badly scaled number would turn a
    cosmetic model error into a lost claim.
    """

    model_config = ConfigDict(extra="forbid")

    value: T | None = None
    confidence: float = 0.0
    method: FieldMethod = FieldMethod.DEFAULT
    source_doc: str = ""
    page: int | None = None
    evidence: str = ""
    corrected_by: str = ""

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, value: object) -> float:
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.0
        return min(1.0, max(0.0, number))

    @property
    def is_present(self) -> bool:
        return self.value not in (None, "", [])


def _str_field() -> Field[str]:
    return Field[str]()


def _float_field() -> Field[float]:
    return Field[float]()


class PolicyInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_number: Field[str] = PydField(default_factory=_str_field)
    coverage_type: Field[str] = PydField(default_factory=_str_field)
    customer_id: Field[str] = PydField(default_factory=_str_field)


class ClaimInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_number: Field[str] = PydField(default_factory=_str_field)
    incident_type: Field[str] = PydField(default_factory=_str_field)
    #: ISO-8601 (YYYY-MM-DD), or "" when unknown. Never a locale-formatted
    #: string: everything downstream compares it against policy dates.
    incident_date: Field[str] = PydField(default_factory=_str_field)
    loss_location: Field[str] = PydField(default_factory=_str_field)
    description: Field[str] = PydField(default_factory=_str_field)
    estimated_damage: Field[float] = PydField(default_factory=_float_field)


class ClaimantInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Field[str] = PydField(default_factory=_str_field)
    address: Field[str] = PydField(default_factory=_str_field)
    phone: Field[str] = PydField(default_factory=_str_field)
    email: Field[str] = PydField(default_factory=_str_field)


class VehicleInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    make: Field[str] = PydField(default_factory=_str_field)
    model: Field[str] = PydField(default_factory=_str_field)
    year: Field[str] = PydField(default_factory=_str_field)
    vin: Field[str] = PydField(default_factory=_str_field)
    plate: Field[str] = PydField(default_factory=_str_field)


class PropertyInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    address: Field[str] = PydField(default_factory=_str_field)
    property_type: Field[str] = PydField(default_factory=_str_field)
    year_built: Field[str] = PydField(default_factory=_str_field)


class WitnessInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Field[str] = PydField(default_factory=_str_field)
    phone: Field[str] = PydField(default_factory=_str_field)
    statement: Field[str] = PydField(default_factory=_str_field)


class MedicalInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Field[str] = PydField(default_factory=_str_field)
    diagnosis: Field[str] = PydField(default_factory=_str_field)
    treatment_date: Field[str] = PydField(default_factory=_str_field)
    amount: Field[float] = PydField(default_factory=_float_field)


class SupportingInfo(BaseModel):
    """Loss-type-specific detail. Every section is optional and stays `None`
    when the claim has nothing of that kind, so an auto claim does not carry an
    empty property block that validation then has to special-case."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    vehicle: VehicleInfo | None = None
    #: `property` is a builtin and shadows the decorator inside model bodies,
    #: so the attribute is `property_info`; the JSON key is aliased back to
    #: `property` for the API contract. `populate_by_name` above means both
    #: spellings are accepted on the way in.
    property_info: PropertyInfo | None = PydField(default=None, alias="property")
    witnesses: list[WitnessInfo] = PydField(default_factory=list)
    attachments: list[str] = PydField(default_factory=list)
    medical: MedicalInfo | None = None


class ClaimExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: PolicyInfo = PydField(default_factory=PolicyInfo)
    claim: ClaimInfo = PydField(default_factory=ClaimInfo)
    claimant: ClaimantInfo = PydField(default_factory=ClaimantInfo)
    supporting: SupportingInfo = PydField(default_factory=SupportingInfo)
    overall_confidence: float = 0.0
    prompt_version: str = ""
    model: str = ""
    extracted_at: float = PydField(default_factory=time.time)
    #: Field-level disagreements found while merging documents, as
    #: `{"field", "values", "message"}`. Plain dicts rather than a model
    #: because they are produced by the merge, consumed by exactly one
    #: validation rule, and round-trip through the extraction JSON blob.
    conflicts: list[dict] = PydField(default_factory=list)
    #: Dotted path -> issue code for values the coercion stage could not parse
    #: (`INVALID_DATE`, `INVALID_AMOUNT`). The value itself is left `None` —
    #: a half-parsed date is worse than a missing one.
    coercion_errors: dict[str, str] = PydField(default_factory=dict)

    def fields(self) -> dict[str, Field]:
        """Flat dotted map of every `Field` on the extraction.

        Built by walking the model rather than from a hand-written list, so a
        section gaining a field does not silently drop out of confidence
        scoring and low-confidence reporting.
        """
        out: dict[str, Field] = {}

        def walk(prefix: str, model: BaseModel) -> None:
            for name in type(model).model_fields:
                attr = getattr(model, name)
                path = f"{prefix}.{name}" if prefix else name
                if isinstance(attr, Field):
                    out[path] = attr
                elif isinstance(attr, BaseModel):
                    walk(path, attr)
                elif isinstance(attr, list):
                    for idx, item in enumerate(attr):
                        if isinstance(item, BaseModel):
                            walk(f"{path}.{idx}", item)

        for section in ("policy", "claim", "claimant", "supporting"):
            walk(section, getattr(self, section))
        return out

    def low_confidence(self, threshold: float) -> list[str]:
        """Dotted paths of *present* values scoring below `threshold`.

        Absent fields are excluded deliberately. They sit at confidence 0.0 by
        construction, so including them would raise a LOW_CONFIDENCE warning for
        every optional field on every claim — drowning the real signal in noise
        for something `MISSING_FIELD` already reports precisely.
        """
        return sorted(path for path, field in self.fields().items()
                      if field.is_present and field.confidence < threshold)

    def compute_overall_confidence(self) -> float:
        """Minimum confidence across `REQUIRED_FIELDS`. A claim is exactly as
        trustworthy as the least certain fact needed to act on it."""
        fields = self.fields()
        scores = [fields[path].confidence for path in REQUIRED_FIELDS if path in fields]
        return min(scores) if scores else 0.0


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    severity: IssueSeverity
    field: str = ""
    message: str
    detail: dict = PydField(default_factory=dict)
    source: str = "rule"          # rule | lookup | llm


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issues: list[ValidationIssue] = PydField(default_factory=list)
    passed: bool = True
    checked_at: float = PydField(default_factory=time.time)

    @model_validator(mode="after")
    def _derive_passed(self) -> ValidationReport:
        """`passed` is derived, never asserted by the caller. Letting a caller
        set it independently of `issues` is how a report with a blocker ends up
        marked clean."""
        blocking = {IssueSeverity.ERROR, IssueSeverity.BLOCKER}
        self.passed = not any(i.severity in blocking for i in self.issues)
        return self

    @property
    def blockers(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == IssueSeverity.BLOCKER]

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues
                if i.severity in (IssueSeverity.ERROR, IssueSeverity.BLOCKER)]

    def codes(self) -> set[str]:
        return {i.code for i in self.issues}


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_type: str = "unknown"
    severity: Severity = Severity.MEDIUM
    urgency: Urgency = Urgency.ROUTINE
    complexity: Complexity = Complexity.MODERATE
    fraud_indicators: list[str] = PydField(default_factory=list)
    fraud_score: float = 0.0
    review_level: ReviewLevel = ReviewLevel.STANDARD
    queue: str = ""
    confidence: float = 0.0
    reasoning: str = ""
    evidence: list[str] = PydField(default_factory=list)


class DocumentPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_no: int
    text: str = ""
    #: Row-major cells: `tables[t][row][col]`. Layout-aware cloud engines return
    #: real table structure and losing it would flatten a repair estimate's line
    #: items into an unparseable run of numbers.
    tables: list[list[list[str]]] = PydField(default_factory=list)


class ExtractedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str = ""
    media_type: str = ""
    doc_type: DocType = DocType.UNKNOWN
    page_count: int = 0
    pages: list[DocumentPage] = PydField(default_factory=list)
    full_text: str = ""
    confidence: float = 0.0
    engine: str = ""
    warnings: list[str] = PydField(default_factory=list)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, value: object) -> float:
        try:
            return min(1.0, max(0.0, float(value)))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.0


class RawDocument(BaseModel):
    """An attachment exactly as it arrived, before any parsing."""

    model_config = ConfigDict(extra="forbid")

    filename: str = ""
    media_type: str = ""
    content: bytes = b""


class ClaimSubmission(BaseModel):
    """Normalised intake payload — the one shape every channel converges on."""

    model_config = ConfigDict(extra="forbid")

    channel: Channel = Channel.REST_API
    external_id: str = ""
    subject: str = ""
    body: str = ""
    sender: str = ""
    received_at: float = PydField(default_factory=time.time)
    documents: list[RawDocument] = PydField(default_factory=list)
    metadata: dict = PydField(default_factory=dict)


class ClaimException(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    stage: str
    message: str = ""
    detail: dict = PydField(default_factory=dict)
    attempts: int = 0
    status: str = "open"          # open | resolved


class ClaimAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str
    action: str = ""
    actor: str = "system"
    model: str = ""
    prompt_version: str = ""
    confidence: float = 0.0
    detail: dict = PydField(default_factory=dict)
    duration_ms: int = 0


def claim_json_schema() -> dict:
    """JSON Schema for the extraction model, served by `GET /api/claims/schema`.

    A UI that renders a correction form needs to know the field tree and each
    field's type without hard-coding it; this is that contract, generated from
    the models so it cannot drift from them.
    """
    return ClaimExtraction.model_json_schema()
