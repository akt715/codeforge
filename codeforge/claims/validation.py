"""Three-layer validation: deterministic rules, system-of-record lookups, LLM.

The layering is a trust hierarchy, not just an ordering.

**Layer 1 is pure.** Every rule is a module-level `rule_*(extraction, ctx)`
function with no I/O, no clock of its own (the clock arrives on `ctx`) and no
dependency on the others. That makes each one unit-testable in isolation, and
it makes the answer to "why was this claim flagged?" a single readable
function rather than a trace through a service.

**Layer 2 talks to the systems of record**, and its issues outrank layer 1's
because they are facts about the book of business rather than facts about a
document. It draws a hard line between "policy does not exist" (a blocker on
the claim) and "policy system did not answer" (an `EnrichmentError` that
becomes a pipeline exception for an operator). Collapsing those two would mean
rejecting valid claims during an outage.

**Layer 3 is advisory only, and is constrained in code.** The model may add
issues; it may not clear one. It may use `CONFLICTING_INFO` and
`LOW_CONFIDENCE`; nothing else survives the filter. This is enforced by
`_llm_layer` discarding anything outside those bounds rather than by asking the
prompt to behave — a prompt is a request, and the safety property here has to
hold even when the model ignores it. If the model fails entirely, the layer is
skipped with a warning; it can never fail the report.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date

from codeforge.claims.enrichment import ClaimsSystem, PolicySystem
from codeforge.claims.extraction import normalize_date
from codeforge.claims.schemas import (LLM_ISSUE_CODES, REQUIRED_FIELDS, ClaimExtraction,
                                      ExtractedDocument, IssueSeverity, ValidationIssue,
                                      ValidationReport)
from codeforge.llm.base import LLMError

log = logging.getLogger("codeforge.claims.validation")

POLICY_NUMBER_RE = re.compile(r"^[A-Z]{2,4}-\d{4,10}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s.]+(\.[^@\s.]+)+$")
#: Digits only, after stripping formatting. 7 is the shortest real subscriber
#: number, 15 the E.164 maximum.
_PHONE_DIGITS = (7, 15)

SYSTEM_VALIDATE = """TASK:claims_validate
You check an insurance claim's free-text narrative against its structured
fields and report inconsistencies between them.

Return ONLY:
{"issues": [{"code": "CONFLICTING_INFO"|"LOW_CONFIDENCE", "field": "<dotted.path>",
"message": "<one sentence>", "severity": "info"|"warning"}]}

You may ONLY report these two codes. Report an issue when the narrative
describes something the structured fields contradict (a different date, a
different vehicle, a different kind of loss), or when the narrative is too
vague to support a field that claims high confidence. Report nothing if the
narrative and the fields agree. Never state that a claim is valid."""


@dataclass
class RuleContext:
    """Everything a deterministic rule may read.

    `today` is injected rather than read from the clock so that
    `rule_future_incident_date` is testable without freezing time, and so a
    backfill run can validate historic claims against the date they arrived.
    """

    documents: list[ExtractedDocument] = field(default_factory=list)
    threshold: float = 0.75
    today: date = field(default_factory=date.today)
    #: The policy record, when layer 2 already fetched it. Rules must treat
    #: `None` as "unknown", never as "not found".
    policy: dict | None = None


def _issue(code: str, severity: IssueSeverity, message: str, *, field: str = "",
           source: str = "rule", **detail) -> ValidationIssue:
    return ValidationIssue(code=code, severity=severity, field=field, message=message,
                           detail=detail, source=source)


# --------------------------------------------------------------------------
# layer 1 — deterministic rules
# --------------------------------------------------------------------------

def rule_required_fields(extraction: ClaimExtraction, ctx: RuleContext) -> list[ValidationIssue]:
    """A claim without these four cannot be matched to a policy at all."""
    fields = extraction.fields()
    return [_issue("MISSING_FIELD", IssueSeverity.ERROR,
                   f"required field {path} is missing", field=path)
            for path in REQUIRED_FIELDS
            if path not in fields or not fields[path].is_present]


def rule_invalid_date(extraction: ClaimExtraction, ctx: RuleContext) -> list[ValidationIssue]:
    """Dates that are present but not ISO-8601, or that the extractor already
    failed to coerce."""
    issues: list[ValidationIssue] = []
    for path, code in extraction.coercion_errors.items():
        if code == "INVALID_DATE":
            issues.append(_issue("INVALID_DATE", IssueSeverity.ERROR,
                                 f"{path} could not be read as a date", field=path))
    seen = {i.field for i in issues}
    for path in ("claim.incident_date", "supporting.medical.treatment_date"):
        target = extraction.fields().get(path)
        if path in seen or target is None or not target.is_present:
            continue
        if not normalize_date(target.value):
            issues.append(_issue("INVALID_DATE", IssueSeverity.ERROR,
                                 f"{path} is not a valid date: {target.value!r}",
                                 field=path, value=str(target.value)))
    return issues


def rule_future_incident_date(extraction: ClaimExtraction,
                              ctx: RuleContext) -> list[ValidationIssue]:
    incident = extraction.fields().get("claim.incident_date")
    if incident is None or not incident.is_present:
        return []
    parsed = _as_date(incident.value)
    if parsed and parsed > ctx.today:
        return [_issue("FUTURE_INCIDENT_DATE", IssueSeverity.ERROR,
                       f"incident date {parsed.isoformat()} is in the future",
                       field="claim.incident_date", incident_date=parsed.isoformat())]
    return []


def rule_policy_number_format(extraction: ClaimExtraction,
                              ctx: RuleContext) -> list[ValidationIssue]:
    number = extraction.fields().get("policy.policy_number")
    if number is None or not number.is_present:
        return []                      # absence is MISSING_FIELD's job, not this rule's
    # Deliberately NOT upper-cased. The contract regex is case-sensitive, and
    # the policy lookup (layer 2) queries the raw value: normalising here made
    # `pol-000123` pass the format rule and then fail as POLICY_NOT_FOUND — a
    # blocker claiming a policy that exists does not, instead of the accurate
    # "this number is malformed".
    text = str(number.value).strip()
    if not POLICY_NUMBER_RE.match(text):
        return [_issue("INVALID_POLICY_NUMBER", IssueSeverity.ERROR,
                       f"policy number {text!r} does not match the expected format "
                       f"(two to four letters, a hyphen, four to ten digits)",
                       field="policy.policy_number", value=text)]
    return []


def rule_low_confidence(extraction: ClaimExtraction, ctx: RuleContext) -> list[ValidationIssue]:
    fields = extraction.fields()
    return [_issue("LOW_CONFIDENCE", IssueSeverity.WARNING,
                   f"{path} was extracted with low confidence "
                   f"({fields[path].confidence:.2f} < {ctx.threshold:.2f})",
                   field=path, confidence=fields[path].confidence, threshold=ctx.threshold)
            for path in extraction.low_confidence(ctx.threshold)]


def rule_conflicts(extraction: ClaimExtraction, ctx: RuleContext) -> list[ValidationIssue]:
    """Disagreements the merge stage recorded between two confident sources."""
    return [_issue("CONFLICTING_INFO", IssueSeverity.WARNING,
                   str(conflict.get("message") or f"sources disagree on "
                       f"{conflict.get('field', 'a field')}"),
                   field=str(conflict.get("field", "")),
                   values=list(conflict.get("values", [])),
                   sources=list(conflict.get("sources", [])))
            for conflict in extraction.conflicts]


def rule_email_format(extraction: ClaimExtraction, ctx: RuleContext) -> list[ValidationIssue]:
    email = extraction.fields().get("claimant.email")
    if email is None or not email.is_present:
        return []
    text = str(email.value).strip()
    if not EMAIL_RE.match(text):
        return [_issue("INVALID_EMAIL", IssueSeverity.WARNING,
                       f"claimant email {text!r} is not a valid address",
                       field="claimant.email")]
    return []


def rule_phone_format(extraction: ClaimExtraction, ctx: RuleContext) -> list[ValidationIssue]:
    phone = extraction.fields().get("claimant.phone")
    if phone is None or not phone.is_present:
        return []
    digits = re.sub(r"\D", "", str(phone.value))
    low, high = _PHONE_DIGITS
    if not low <= len(digits) <= high:
        return [_issue("INVALID_PHONE", IssueSeverity.WARNING,
                       f"claimant phone {phone.value!r} has {len(digits)} digits; "
                       f"expected {low}-{high}", field="claimant.phone")]
    return []


def rule_missing_attachment(extraction: ClaimExtraction,
                            ctx: RuleContext) -> list[ValidationIssue]:
    """A claim with no supporting document at all.

    Not an error: a phone-reported loss legitimately arrives bare and the
    documents follow. It is a warning because it changes what an adjuster can
    actually verify.
    """
    if ctx.documents:
        return []
    return [_issue("MISSING_ATTACHMENT", IssueSeverity.WARNING,
                   "no supporting documents were submitted with this claim")]


def rule_unsupported_documents(extraction: ClaimExtraction,
                               ctx: RuleContext) -> list[ValidationIssue]:
    """Attachments the document layer could neither classify nor read.

    Both conditions together, deliberately: an unclassified document we *could*
    read is fine (extraction still gets its text), and a classified document
    that came back empty is a `MISSING_PAGES`/OCR problem, not an unsupported
    format.
    """
    return [_issue("UNSUPPORTED_DOCUMENT", IssueSeverity.WARNING,
                   f"{doc.filename or doc.doc_id} could not be read or classified",
                   doc_id=doc.doc_id, filename=doc.filename,
                   warnings=list(doc.warnings))
            for doc in ctx.documents
            if doc.doc_type.value == "unknown" and not doc.full_text.strip()]


def rule_missing_pages(extraction: ClaimExtraction, ctx: RuleContext) -> list[ValidationIssue]:
    """Gaps in a document's page sequence, or pages the reader lost.

    Three signals, because the engines report the loss differently: a page
    number that skips, a `page_count` larger than the pages actually returned,
    and an explicit MISSING_PAGES warning from the adapter.
    """
    issues: list[ValidationIssue] = []
    for doc in ctx.documents:
        numbers = sorted(p.page_no for p in doc.pages)
        gaps = [n for n in range(1, (numbers[-1] if numbers else 0) + 1) if n not in numbers]
        explicit = [w for w in doc.warnings if w.startswith("MISSING_PAGES")]
        if gaps or doc.page_count > len(doc.pages) or explicit:
            issues.append(_issue(
                "MISSING_PAGES", IssueSeverity.WARNING,
                f"{doc.filename or doc.doc_id} is missing page content "
                f"({len(doc.pages)} of {doc.page_count} pages readable)",
                doc_id=doc.doc_id, gaps=gaps, warnings=explicit))
    return issues


#: The layer-1 registry. Iterating this is what makes "every rule ran" a
#: property of the code rather than of somebody remembering to add a call.
RULES = (
    rule_required_fields,
    rule_invalid_date,
    rule_future_incident_date,
    rule_policy_number_format,
    rule_low_confidence,
    rule_conflicts,
    rule_email_format,
    rule_phone_format,
    rule_missing_attachment,
    rule_unsupported_documents,
    rule_missing_pages,
)


# --------------------------------------------------------------------------
# validator
# --------------------------------------------------------------------------

class ClaimValidator:
    def __init__(self, policy_system: PolicySystem, claims_system: ClaimsSystem,
                 llm=None, threshold: float = 0.75, duplicate_window_days: int = 30):
        self.policy_system = policy_system
        self.claims_system = claims_system
        self.llm = llm
        self.threshold = threshold
        self.duplicate_window_days = duplicate_window_days

    def validate(self, extraction: ClaimExtraction, documents: list[ExtractedDocument],
                 *, use_llm: bool = True, today: date | None = None) -> ValidationReport:
        ctx = RuleContext(documents=list(documents), threshold=self.threshold,
                          today=today or date.today())
        issues: list[ValidationIssue] = []
        for rule in RULES:
            issues.extend(rule(extraction, ctx))

        policy = self._policy_for(extraction)
        ctx.policy = policy
        issues.extend(self._lookup_layer(extraction, policy))

        # Appended, never merged over: the LLM layer's output is added to what
        # layers 1 and 2 already decided, so no model response can retract one.
        if use_llm and self.llm is not None:
            issues.extend(self._llm_layer(extraction, documents))
        return ValidationReport(issues=_dedupe(issues))

    # --- layer 2 ---------------------------------------------------------
    def _policy_for(self, extraction: ClaimExtraction) -> dict | None:
        number = extraction.fields().get("policy.policy_number")
        if number is None or not number.is_present:
            return None
        return self.policy_system.lookup_policy(str(number.value))

    def _lookup_layer(self, extraction: ClaimExtraction,
                      policy: dict | None) -> list[ValidationIssue]:
        fields = extraction.fields()
        number_field = fields.get("policy.policy_number")
        if number_field is None or not number_field.is_present:
            return []                  # nothing to look up; MISSING_FIELD covers it
        number = str(number_field.value)
        issues: list[ValidationIssue] = []

        if policy is None:
            return [_issue("POLICY_NOT_FOUND", IssueSeverity.BLOCKER,
                           f"policy {number} does not exist in the policy system",
                           field="policy.policy_number", source="lookup",
                           policy_number=number)]

        incident_field = fields.get("claim.incident_date")
        incident = _as_date(incident_field.value if incident_field else "")
        status = str(policy.get("status", "")).lower()
        expiry = _as_date(policy.get("expiry_date", ""))
        effective = _as_date(policy.get("effective_date", ""))

        if status and status != "active":
            issues.append(_issue("EXPIRED_POLICY", IssueSeverity.BLOCKER,
                                 f"policy {number} is {status}, not active",
                                 field="policy.policy_number", source="lookup",
                                 status=status))
        elif incident and expiry and expiry < incident:
            issues.append(_issue("EXPIRED_POLICY", IssueSeverity.BLOCKER,
                                 f"policy {number} expired on {expiry.isoformat()}, "
                                 f"before the incident on {incident.isoformat()}",
                                 field="policy.policy_number", source="lookup",
                                 expiry_date=expiry.isoformat()))
        if incident and effective and incident < effective:
            issues.append(_issue("INCIDENT_BEFORE_POLICY_START", IssueSeverity.BLOCKER,
                                 f"incident on {incident.isoformat()} predates policy "
                                 f"inception on {effective.isoformat()}",
                                 field="claim.incident_date", source="lookup",
                                 effective_date=effective.isoformat()))

        coverage = fields.get("policy.coverage_type")
        policy_coverage = str(policy.get("coverage_type", "")).strip().lower()
        if coverage is not None and coverage.is_present and policy_coverage:
            if str(coverage.value).strip().lower() != policy_coverage:
                issues.append(_issue("COVERAGE_MISMATCH", IssueSeverity.ERROR,
                                     f"claim is for {coverage.value!r} cover but policy "
                                     f"{number} is {policy_coverage!r}",
                                     field="policy.coverage_type", source="lookup",
                                     policy_coverage=policy_coverage))

        damage = fields.get("claim.estimated_damage")
        limit = policy.get("coverage_limit")
        if damage is not None and damage.is_present and isinstance(limit, (int, float)):
            if float(damage.value) > float(limit):
                issues.append(_issue("AMOUNT_EXCEEDS_COVERAGE", IssueSeverity.WARNING,
                                     f"estimated damage {float(damage.value):,.2f} exceeds "
                                     f"the policy limit of {float(limit):,.2f}",
                                     field="claim.estimated_damage", source="lookup",
                                     coverage_limit=float(limit)))

        claimant = fields.get("claimant.name")
        insured = str(policy.get("insured_name", ""))
        if claimant is not None and claimant.is_present and insured:
            if not _names_match(str(claimant.value), insured):
                issues.append(_issue("CLAIMANT_MISMATCH", IssueSeverity.WARNING,
                                     f"claimant {claimant.value!r} does not match the "
                                     f"insured {insured!r}", field="claimant.name",
                                     source="lookup", insured_name=insured))

        issues.extend(self._duplicate_check(extraction, number))
        return issues

    def _duplicate_check(self, extraction: ClaimExtraction, number: str) -> list[ValidationIssue]:
        fields = extraction.fields()
        incident_date = str(fields["claim.incident_date"].value or "") \
            if "claim.incident_date" in fields else ""
        incident_type = str(fields["claim.incident_type"].value or "") \
            if "claim.incident_type" in fields else ""
        duplicates = self.claims_system.find_duplicates(number, incident_date, incident_type)
        if not duplicates:
            return []
        return [_issue("DUPLICATE_CLAIM", IssueSeverity.ERROR,
                       f"{len(duplicates)} existing claim(s) match this policy, incident "
                       f"date and type within {self.duplicate_window_days} days",
                       field="policy.policy_number", source="lookup",
                       matches=[str(d.get("claim_number") or d.get("id") or "")
                                for d in duplicates][:5])]

    # --- layer 3 ---------------------------------------------------------
    def _llm_layer(self, extraction: ClaimExtraction,
                   documents: list[ExtractedDocument]) -> list[ValidationIssue]:
        """Narrative-vs-structured consistency, filtered down to what the model
        is permitted to say.

        The filter is the safety property: the model's output is intersected
        with `LLM_ISSUE_CODES` and forced to `source="llm"`, and the caller
        appends the result to layers 1 and 2 rather than merging over them, so
        there is no code path by which a model response can clear an issue a
        rule or a lookup raised.
        """
        narrative = "\n\n".join(
            [str(extraction.fields()["claim.description"].value or "")
             if "claim.description" in extraction.fields() else ""]
            + [doc.full_text[:4000] for doc in documents])[:16000]
        if not narrative.strip():
            return []
        structured = {path: field.value for path, field in extraction.fields().items()
                      if field.is_present}
        try:
            payload = self.llm.complete_json(
                SYSTEM_VALIDATE,
                [{"role": "user",
                  "content": f"Structured fields:\n{structured}\n\nNarrative:\n{narrative}"}])
        except (LLMError, ValueError) as exc:
            log.warning("LLM validation layer skipped: %s", exc)
            return [_issue("LOW_CONFIDENCE", IssueSeverity.WARNING,
                           "the LLM consistency check could not run; this claim was "
                           "validated by deterministic rules and lookups only",
                           source="llm", reason=str(exc)[:200])]

        raw = payload.get("issues") if isinstance(payload, dict) else payload
        if not isinstance(raw, list):
            return []
        out: list[ValidationIssue] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            code = str(entry.get("code", "")).upper()
            if code not in LLM_ISSUE_CODES:
                log.debug("discarding LLM issue with disallowed code %r", code)
                continue
            severity = _llm_severity(entry.get("severity"))
            message = str(entry.get("message") or "").strip()
            if not message:
                continue
            out.append(_issue(code, severity, message,
                              field=str(entry.get("field") or ""), source="llm"))
        return out


def _llm_severity(value) -> IssueSeverity:
    """The model may not escalate past `warning`. Letting it choose `blocker`
    would hand a language model the power to stop a claim on its own say-so —
    that decision belongs to the deterministic layers."""
    try:
        severity = IssueSeverity(str(value or "warning").lower())
    except ValueError:
        return IssueSeverity.WARNING
    return severity if severity in (IssueSeverity.INFO, IssueSeverity.WARNING) \
        else IssueSeverity.WARNING


def _dedupe(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    """One issue per (code, field). Earlier layers win, so a rule-sourced
    LOW_CONFIDENCE with a real threshold in its detail is not replaced by the
    model's vaguer restatement of the same thing."""
    seen: set[tuple[str, str]] = set()
    out: list[ValidationIssue] = []
    for issue in issues:
        key = (issue.code, issue.field)
        if key in seen:
            continue
        seen.add(key)
        out.append(issue)
    return out


def _as_date(value) -> date | None:
    iso = normalize_date(value)
    if not iso:
        return None
    try:
        return date.fromisoformat(iso)
    except ValueError:
        return None


def _names_match(left: str, right: str) -> bool:
    """Normalised name comparison.

    Deliberately loose: word-set equality after stripping case, punctuation and
    honorifics, so "Reyes, Jordan" and "Mr Jordan Reyes" match. A stricter
    comparison produces a CLAIMANT_MISMATCH warning on most legitimate claims,
    which trains adjusters to ignore the warning — the worst possible outcome
    for a fraud signal.
    """
    def tokens(name: str) -> set[str]:
        cleaned = re.sub(r"[^a-z\s]", " ", name.lower())
        drop = {"mr", "mrs", "ms", "miss", "dr", "prof", "jr", "sr"}
        return {t for t in cleaned.split() if t and t not in drop}

    a, b = tokens(left), tokens(right)
    if not a or not b:
        return True                    # nothing to compare is not a mismatch
    return bool(a & b) and (a <= b or b <= a)


def validation_error_codes(report: ValidationReport) -> set[str]:
    return {i.code for i in report.errors}
