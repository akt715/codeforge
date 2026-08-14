"""Claim triage: type, severity, urgency, complexity, fraud signal, routing.

A language model is good at reading a narrative and saying "this is a
rear-end collision, moderate severity, straightforward". It is not something an
insurer should let decide, unsupervised, that a claim with a coverage blocker
and a $40,000 estimate can be auto-approved. So this module does both: the
model produces the assessment, and a table of deterministic rules then forces
`review_level` **upward** — never downward — before the result is stored.

That direction is the whole design. Every override can only escalate, so a
model that is wrong in the dangerous direction (too confident, too permissive)
is corrected, while a model that is wrong in the safe direction (over-cautious)
is left alone. `auto` is reachable only through a narrow, explicit gate:
near-perfect extraction confidence and a completely clean validation report.

`reasoning` is mandatory in practice — a routing decision an adjuster cannot
interrogate is not a decision, it is an oracle — so when the model supplies
none, the deterministic override writes its own.
"""

from __future__ import annotations

import logging
import re

from codeforge.claims.extraction import PROMPT_CLASSIFY_V1
from codeforge.claims.schemas import (REVIEW_ORDER, Classification, ClaimExtraction, Complexity,
                                      ExtractedDocument, ReviewLevel, Severity, Urgency,
                                      ValidationReport)
from codeforge.llm.base import LLMError

log = logging.getLogger("codeforge.claims.classification")

#: Estimated damage at or above which a human of seniority always looks. Chosen
#: to sit below typical delegated-authority limits rather than at them: the
#: point is that the escalation fires *before* the money matters, not as the
#: last line of defence.
AMOUNT_ESCALATION = 25_000.0
#: Fraud score at or above which the claim goes to a senior handler regardless
#: of everything else the model concluded.
FRAUD_ESCALATION = 0.6

SYSTEM_CLASSIFY = """TASK:claims_classify
You triage an insurance claim for routing to the right handler.

Return ONLY:
{"claim_type": "<auto|property|liability|medical|theft|weather|other>",
 "severity": "low|medium|high|critical",
 "urgency": "routine|expedited|urgent",
 "complexity": "simple|moderate|complex",
 "fraud_indicators": ["<short phrase>", ...],
 "fraud_score": <0.0-1.0>,
 "review_level": "auto|standard|senior|specialist",
 "confidence": <0.0-1.0>,
 "reasoning": "<two or three sentences explaining the routing>",
 "evidence": ["<verbatim snippet supporting the assessment>", ...]}

Judge severity on the loss, urgency on whether a person is exposed to ongoing
harm or cost, complexity on how much investigation the claim needs. List a
fraud indicator only when something specific in the material supports it —
an unsupported suspicion is worse than none. `reasoning` is mandatory."""


class ClaimClassifier:
    def __init__(self, llm, threshold: float = 0.7):
        self.llm = llm
        self.threshold = threshold

    def classify(self, extraction: ClaimExtraction, documents: list[ExtractedDocument],
                 validation: ValidationReport) -> Classification:
        assessment = self._ask_model(extraction, documents, validation)
        return self._apply_overrides(assessment, extraction, validation)

    # --- model -----------------------------------------------------------
    def _ask_model(self, extraction: ClaimExtraction, documents: list[ExtractedDocument],
                   validation: ValidationReport) -> Classification:
        fields = {path: f.value for path, f in extraction.fields().items() if f.is_present}
        summary = {
            "fields": fields,
            "overall_confidence": extraction.overall_confidence,
            "issues": [{"code": i.code, "severity": i.severity.value, "field": i.field}
                       for i in validation.issues],
            "documents": [{"type": d.doc_type.value, "pages": d.page_count,
                           "confidence": d.confidence} for d in documents],
        }
        narrative = "\n\n".join(d.full_text[:3000] for d in documents)[:12000]
        try:
            payload = self.llm.complete_json(
                SYSTEM_CLASSIFY,
                [{"role": "user", "content": f"Claim:\n{summary}\n\nNarrative:\n{narrative}"}])
        except (LLMError, ValueError) as exc:
            # A failed triage call must not fail the claim. An empty assessment
            # falls through the override table and lands at `standard` — the
            # safe default — with reasoning that says exactly what happened.
            log.warning("classification model call failed, falling back to rules: %s", exc)
            return Classification(claim_type=_default_claim_type(extraction),
                                  reasoning="", confidence=0.0)
        return _assessment_from(payload, extraction)

    # --- deterministic override ------------------------------------------
    def _apply_overrides(self, assessment: Classification, extraction: ClaimExtraction,
                         validation: ValidationReport) -> Classification:
        reasons: list[str] = []
        floor = ReviewLevel.AUTO

        clean_and_certain = (extraction.overall_confidence >= 0.95 and validation.passed)
        if not clean_and_certain:
            floor = ReviewLevel.STANDARD
            reasons.append("auto-approval requires overall confidence >= 0.95 and a clean "
                           "validation report")

        if extraction.overall_confidence < self.threshold:
            floor = _raise_to(floor, ReviewLevel.STANDARD)
            reasons.append(f"extraction confidence {extraction.overall_confidence:.2f} is "
                           f"below the {self.threshold:.2f} threshold")
        if validation.errors:
            floor = _raise_to(floor, ReviewLevel.STANDARD)
            reasons.append(f"{len(validation.errors)} validation error(s): "
                           f"{', '.join(sorted({i.code for i in validation.errors}))}")

        if assessment.severity in (Severity.HIGH, Severity.CRITICAL):
            floor = _raise_to(floor, ReviewLevel.SENIOR)
            reasons.append(f"severity is {assessment.severity.value}")

        damage = extraction.fields().get("claim.estimated_damage")
        amount = float(damage.value) if damage is not None and damage.is_present else 0.0
        if amount >= AMOUNT_ESCALATION:
            floor = _raise_to(floor, ReviewLevel.SENIOR)
            reasons.append(f"estimated damage {amount:,.2f} is at or above the "
                           f"{AMOUNT_ESCALATION:,.0f} senior-review threshold")

        if assessment.fraud_score >= FRAUD_ESCALATION or assessment.fraud_indicators:
            floor = _raise_to(floor, ReviewLevel.SENIOR)
            reasons.append(f"fraud signal present (score {assessment.fraud_score:.2f}, "
                           f"{len(assessment.fraud_indicators)} indicator(s))")

        # Checked last and set absolutely: a blocker means the claim cannot
        # proceed on the facts available, which is a specialist's problem
        # whatever else the model concluded.
        if validation.blockers:
            floor = ReviewLevel.SPECIALIST
            reasons.append(f"blocking issue(s): "
                           f"{', '.join(sorted({i.code for i in validation.blockers}))}")

        review_level = _raise_to(assessment.review_level, floor)
        escalated = REVIEW_ORDER[review_level] > REVIEW_ORDER[assessment.review_level]

        reasoning = assessment.reasoning.strip()
        if escalated or not reasoning:
            override = ("Routing escalated to "
                        f"{review_level.value} because: " + "; ".join(reasons) + ".")
            reasoning = f"{reasoning} {override}".strip() if reasoning else override
        if not reasoning:
            reasoning = (f"Routed to {review_level.value} review by the default policy; "
                         "the model returned no assessment.")

        claim_type = assessment.claim_type or _default_claim_type(extraction)
        return assessment.model_copy(update={
            "claim_type": claim_type,
            "review_level": review_level,
            "queue": queue_for(claim_type, review_level),
            "reasoning": reasoning,
        })


def _raise_to(current: ReviewLevel, floor: ReviewLevel) -> ReviewLevel:
    return floor if REVIEW_ORDER[floor] > REVIEW_ORDER[current] else current


def queue_for(claim_type: str, review_level: ReviewLevel) -> str:
    """`f"{claim_type}-{review_level}"`, slugified. Queue names end up in
    dashboards and routing rules, so they must be stable and URL-safe rather
    than whatever the model happened to capitalise."""
    slug = re.sub(r"[^a-z0-9]+", "-", f"{claim_type}-{review_level.value}".lower())
    return slug.strip("-") or "unknown-standard"


def _default_claim_type(extraction: ClaimExtraction) -> str:
    """Fall back to what the claim itself says when the model offers nothing."""
    fields = extraction.fields()
    for path in ("policy.coverage_type", "claim.incident_type"):
        value = fields.get(path)
        if value is not None and value.is_present:
            return re.sub(r"[^a-z0-9]+", "_", str(value.value).lower()).strip("_") or "unknown"
    return "unknown"


def _assessment_from(payload, extraction: ClaimExtraction) -> Classification:
    """Model JSON → `Classification`, coercing every enum defensively.

    An unrecognised enum value falls back to the *cautious* end of its scale
    (medium severity, moderate complexity, standard review) rather than raising:
    a typo in one field should not discard a usable assessment of the other
    nine, and every fallback here is a value that leads to more human
    attention, not less.
    """
    if not isinstance(payload, dict):
        payload = {}
    return Classification(
        claim_type=str(payload.get("claim_type") or _default_claim_type(extraction)),
        severity=_enum(Severity, payload.get("severity"), Severity.MEDIUM),
        urgency=_enum(Urgency, payload.get("urgency"), Urgency.ROUTINE),
        complexity=_enum(Complexity, payload.get("complexity"), Complexity.MODERATE),
        fraud_indicators=[str(x) for x in (payload.get("fraud_indicators") or [])
                          if str(x).strip()],
        fraud_score=_ratio(payload.get("fraud_score")),
        review_level=_enum(ReviewLevel, payload.get("review_level"), ReviewLevel.STANDARD),
        confidence=_ratio(payload.get("confidence")),
        reasoning=str(payload.get("reasoning") or "").strip(),
        evidence=[str(x) for x in (payload.get("evidence") or []) if str(x).strip()][:10])


def _enum(enum_cls, value, default):
    try:
        return enum_cls(str(value).lower())
    except (ValueError, AttributeError):
        return default


def _ratio(value) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


__all__ = ["AMOUNT_ESCALATION", "FRAUD_ESCALATION", "PROMPT_CLASSIFY_V1",
           "SYSTEM_CLASSIFY", "ClaimClassifier", "queue_for"]
