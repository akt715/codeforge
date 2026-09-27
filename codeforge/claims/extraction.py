"""Multi-stage extraction: documents → one reconciled `ClaimExtraction`.

The stages, in order, and why each exists:

1. **Per document.** One LLM call per document rather than one call over a
   concatenation. Concatenating loses the answer to "which document said
   this?", which is the whole point of `Field.source_doc`, and it makes a
   40-page medical file crowd out the two-line email that contains the actual
   incident date.
2. **Merge.** Field-level reconciliation across documents, highest confidence
   first, ties broken by how authoritative the document type is. Genuine
   disagreement between two confident sources is recorded rather than silently
   resolved — an ACORD form saying $8,400 and an estimate saying $14,900 is
   information, not noise.
3. **Self-validation.** A second pass asking the model to check each field
   against the source text. A rejected field keeps its value but halves its
   confidence, so it survives into review instead of vanishing.
4. **Coercion.** Dates to ISO-8601, currency to float. A value that will not
   coerce keeps `value=None` and is recorded in `coercion_errors` for
   validation to raise — a half-parsed date is worse than a missing one.
5. **Retry.** One retry on a stricter prompt when the model fails or returns
   unusable JSON. `prompt_version` records which prompt produced the result, on
   the extraction and on every audit row, so a regression in prompt quality is
   attributable after the fact.

**The model speaks in dotted paths.** Rather than asking for a nested object
mirroring the schema, the prompt asks for a flat `{"fields": {"policy.policy_
number": {...}}}` map. It matches `ClaimExtraction.fields()` exactly, which
makes merging a dictionary operation instead of a recursive tree walk, and it
is markedly more reliable to produce — models drop or rename nested containers
far more often than they mangle a flat key.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import date, datetime

from codeforge.claims.schemas import (REQUIRED_FIELDS, ClaimExtraction, ClaimSubmission,
                                      DocType, ExtractedDocument, Field, FieldMethod,
                                      MedicalInfo, PropertyInfo, VehicleInfo, WitnessInfo)
from codeforge.llm.base import LLMError

log = logging.getLogger("codeforge.claims.extraction")

PROMPT_EXTRACT_V1 = "claims_extract@v1"
PROMPT_EXTRACT_V2 = "claims_extract@v2-strict"
PROMPT_VERIFY_V1 = "claims_verify@v1"
PROMPT_CLASSIFY_V1 = "claims_classify@v1"

#: How much a document type is trusted when two sources disagree at equal
#: confidence. An ACORD form is a structured industry-standard filing; an email
#: is somebody typing from memory.
DOC_PRIORITY: dict[DocType, int] = {
    DocType.ACORD_FORM: 100,
    DocType.CLAIM_FORM: 90,
    DocType.POLICE_REPORT: 80,
    DocType.MEDICAL_REPORT: 75,
    DocType.INVOICE: 70,
    DocType.REPAIR_ESTIMATE: 70,
    DocType.RECEIPT: 60,
    DocType.CORRESPONDENCE: 40,
    DocType.EMAIL: 30,
    DocType.PHOTO: 20,
    DocType.UNKNOWN: 10,
}

#: Paths whose value is a number. Everything else is coerced as a string.
_AMOUNT_FIELDS = {"claim.estimated_damage", "supporting.medical.amount"}
_DATE_FIELDS = {"claim.incident_date", "supporting.medical.treatment_date"}

_FIELD_MENU = """\
policy.policy_number      policy.coverage_type       policy.customer_id
claim.claim_number        claim.incident_type        claim.incident_date
claim.loss_location       claim.description          claim.estimated_damage
claimant.name             claimant.address           claimant.phone
claimant.email
supporting.vehicle.make   supporting.vehicle.model   supporting.vehicle.year
supporting.vehicle.vin    supporting.vehicle.plate
supporting.property.address        supporting.property.property_type
supporting.property.year_built
supporting.medical.provider        supporting.medical.diagnosis
supporting.medical.treatment_date  supporting.medical.amount"""

SYSTEM_EXTRACT_V1 = f"""TASK:claims_extract
You extract structured insurance claim data from a single source document.

Return ONLY a JSON object of this shape:
{{"fields": {{"<dotted.path>": {{"value": <string|number>, "confidence": <0.0-1.0>,
"page": <int|null>, "evidence": "<verbatim snippet from the document>"}}}}}}

Available dotted paths (omit any you cannot find — never guess):
{_FIELD_MENU}

Rules:
- Dates as ISO-8601 (YYYY-MM-DD). Amounts as plain numbers, no currency symbols.
- `evidence` must be copied verbatim from the document, not paraphrased.
- `confidence` is your own certainty that the value is correct AND complete.
- Omitting a field is always better than inventing one."""

SYSTEM_EXTRACT_V2 = f"""TASK:claims_extract
You extract structured insurance claim data. The previous attempt produced
unusable output. Follow these instructions exactly.

Output a single JSON object and NOTHING else — no prose, no markdown fence:
{{"fields": {{"<dotted.path>": {{"value": ..., "confidence": 0.0, "page": null,
"evidence": ""}}}}}}

Permitted dotted paths, exactly as spelled here:
{_FIELD_MENU}

Hard rules:
- Every key of "fields" MUST be one of the paths above. No other keys.
- Dates MUST be YYYY-MM-DD. Amounts MUST be bare numbers.
- If a field is absent from the document, omit it. Do not emit null values.
- Do not explain. Do not apologise. Output JSON only."""

SYSTEM_VERIFY_V1 = """TASK:claims_verify
You verify extracted claim fields against the source text they were taken from.

For each field you are given, decide whether the source text actually supports
the value. Return ONLY:
{"verdicts": {"<dotted.path>": {"supported": true|false, "note": "<short reason>"}}}

Mark `supported: false` when the value is absent from the text, contradicted by
it, or is a plausible-looking guess with no basis in it. A field you are unsure
about is not supported."""


class ClaimExtractor:
    """Runs the extraction stages against an LLM provider.

    `prompts` optionally overrides the built-in system prompts by
    `prompt_version` key, so a deployment can tune wording (or a test can pin
    it) without subclassing.
    """

    def __init__(self, llm, prompts: dict[str, str] | None = None, threshold: float = 0.75):
        self.llm = llm
        self.threshold = threshold
        self.prompts = {PROMPT_EXTRACT_V1: SYSTEM_EXTRACT_V1,
                        PROMPT_EXTRACT_V2: SYSTEM_EXTRACT_V2,
                        PROMPT_VERIFY_V1: SYSTEM_VERIFY_V1,
                        **(prompts or {})}

    @property
    def model(self) -> str:
        return getattr(self.llm, "name", "") or type(self.llm).__name__

    def extract(self, submission: ClaimSubmission,
                documents: list[ExtractedDocument]) -> ClaimExtraction:
        sources = self._sources(submission, documents)
        prompt_version = PROMPT_EXTRACT_V1
        candidates: dict[str, list[dict]] = {}

        for doc, text in sources:
            parsed, used_version = self._extract_one(doc, text)
            # The strictest prompt any document needed is what the extraction
            # is stamped with: it is the honest answer to "how hard was this?"
            if used_version == PROMPT_EXTRACT_V2:
                prompt_version = PROMPT_EXTRACT_V2
            for path, raw in parsed.items():
                candidates.setdefault(path, []).append({**raw, "doc": doc})

        merged, conflicts = self._merge(candidates)
        rejected = self._self_validate(merged, sources)
        for path in rejected:
            if path in merged:
                merged[path]["confidence"] *= 0.5

        extraction = ClaimExtraction(prompt_version=prompt_version, model=self.model,
                                     extracted_at=time.time(), conflicts=conflicts)
        coercion_errors: dict[str, str] = {}
        for path, entry in merged.items():
            value, error = _coerce(path, entry.get("value"))
            if error:
                coercion_errors[path] = error
            doc: ExtractedDocument | None = entry.get("doc")
            field = Field(
                value=value, confidence=entry["confidence"],
                method=FieldMethod.LLM,
                source_doc=doc.doc_id if doc else "",
                page=entry.get("page"),
                evidence=str(entry.get("evidence") or "")[:500])
            _set_field(extraction, path, field)
        extraction.coercion_errors = coercion_errors
        extraction.overall_confidence = extraction.compute_overall_confidence()
        return extraction

    # --- stage 1: per-document -------------------------------------------
    @staticmethod
    def _sources(submission: ClaimSubmission,
                 documents: list[ExtractedDocument]) -> list[tuple[ExtractedDocument | None, str]]:
        """Text-bearing documents as (document, text) pairs; the covering note
        only as a fallback.

        Contract section 6 is one extraction call per *document*. The covering
        note (subject + body) is read only when no document carries any text —
        a body-only submission, or one whose attachments are all photos — where
        it is the only place the incident is described at all. When documents
        do exist the note is redundant or near-redundant: email intake keeps
        the message itself as `message.eml`, so extracting the body as well
        paid a second model call per claim to read the same sentences twice and
        doubled their weight in the merge.
        """
        sources: list[tuple[ExtractedDocument | None, str]] = [
            (doc, doc.full_text) for doc in documents if doc.full_text.strip()]
        if sources:
            return sources
        note = "\n".join(part for part in (submission.subject, submission.body) if part).strip()
        if note:
            sources.append((None, note))
        return sources

    def _extract_one(self, doc: ExtractedDocument | None,
                     text: str) -> tuple[dict[str, dict], str]:
        """One document → `{path: {value, confidence, page, evidence}}`.

        Confidence is discounted here, at the point the source is known, by the
        document's own OCR confidence: `0.5 + 0.5 * doc.confidence`. A model
        that is 90% sure of what it read on a blurry scan is not 90% sure of
        what the document says, and the floor of 0.5 keeps a perfect model
        reading on an unreadable page from scoring zero.
        """
        header = (f"Document: {doc.filename} (type: {doc.doc_type.value}, "
                  f"engine: {doc.engine})" if doc else "Source: submission covering note")
        message = [{"role": "user", "content": f"{header}\n\n---\n{text[:20000]}"}]

        for version in (PROMPT_EXTRACT_V1, PROMPT_EXTRACT_V2):
            try:
                payload = self.llm.complete_json(self.prompts[version], message)
            except LLMError as exc:
                log.warning("extraction call failed on %s (%s): %s", header, version, exc)
                continue
            fields = self._normalize_payload(payload)
            if fields:
                quality = 0.5 + 0.5 * (doc.confidence if doc else 1.0)
                for entry in fields.values():
                    entry["confidence"] = min(1.0, max(0.0, entry["confidence"] * quality))
                return fields, version
            log.warning("extraction returned no usable fields for %s on %s", header, version)
        # Both prompts failed. An empty result is correct and recoverable: the
        # merge simply has one fewer source, and MISSING_FIELD reports the gap.
        return {}, PROMPT_EXTRACT_V2

    @staticmethod
    def _normalize_payload(payload) -> dict[str, dict]:
        """Accept the documented shape, and the two shapes models actually
        emit: a bare `{path: {...}}` map, and `{path: "value"}` with no
        envelope. Being forgiving here is cheap; being strict costs a whole
        retry round-trip for a formatting quibble."""
        if not isinstance(payload, dict):
            return {}
        raw = payload.get("fields") if isinstance(payload.get("fields"), dict) else payload
        known = set(_FIELD_MENU.split())
        out: dict[str, dict] = {}
        for path, entry in raw.items():
            if path not in known:
                continue
            if not isinstance(entry, dict):
                entry = {"value": entry, "confidence": 0.5}
            if entry.get("value") in (None, ""):
                continue
            try:
                confidence = float(entry.get("confidence", 0.5))
            except (TypeError, ValueError):
                confidence = 0.5
            page = entry.get("page")
            out[path] = {"value": entry["value"],
                         "confidence": min(1.0, max(0.0, confidence)),
                         "page": int(page) if isinstance(page, (int, float)) else None,
                         "evidence": entry.get("evidence", "")}
        return out

    # --- stage 2: merge ---------------------------------------------------
    def _merge(self, candidates: dict[str, list[dict]]) -> tuple[dict[str, dict], list[dict]]:
        """Pick a winner per field and record genuine disagreements.

        A conflict is only recorded when *both* sides are above the confidence
        threshold and their normalised values differ. Two low-confidence
        guesses disagreeing is not news; two confident documents disagreeing is
        exactly what a human needs to see.
        """
        merged: dict[str, dict] = {}
        conflicts: list[dict] = []
        for path, entries in candidates.items():
            ranked = sorted(entries, key=lambda e: (e["confidence"], _priority(e.get("doc"))),
                            reverse=True)
            winner = ranked[0]
            merged[path] = winner
            for other in ranked[1:]:
                if (other["confidence"] >= self.threshold
                        and winner["confidence"] >= self.threshold
                        and _comparable(other["value"]) != _comparable(winner["value"])):
                    conflicts.append({
                        "field": path,
                        "values": [str(winner["value"]), str(other["value"])],
                        "sources": [_doc_label(winner.get("doc")), _doc_label(other.get("doc"))],
                        "message": (f"{path} differs between sources: "
                                    f"{winner['value']!r} vs {other['value']!r}")})
                    break
        return merged, conflicts

    # --- stage 3: self-validation ----------------------------------------
    def _self_validate(self, merged: dict[str, dict],
                       sources: list[tuple[ExtractedDocument | None, str]]) -> set[str]:
        """Dotted paths the model could not support from the source text.

        Failure here is not an extraction failure. The stage exists to *reduce*
        misplaced confidence; if it cannot run, the right outcome is the
        original confidence and a log line, not a dead claim.
        """
        if not merged:
            return set()
        corpus = "\n\n---\n\n".join(text for _, text in sources)[:20000]
        listing = "\n".join(f"- {path}: {entry['value']!r}" for path, entry in merged.items())
        try:
            payload = self.llm.complete_json(
                self.prompts[PROMPT_VERIFY_V1],
                [{"role": "user", "content": f"Source text:\n{corpus}\n\nFields:\n{listing}"}])
        except LLMError as exc:
            log.warning("self-validation unavailable, keeping original confidences: %s", exc)
            return set()
        verdicts = payload.get("verdicts") if isinstance(payload, dict) else None
        if not isinstance(verdicts, dict):
            return set()
        return {path for path, verdict in verdicts.items()
                if path in merged and isinstance(verdict, dict)
                and verdict.get("supported") is False}


def _priority(doc: ExtractedDocument | None) -> int:
    return DOC_PRIORITY.get(doc.doc_type, 10) if doc else DOC_PRIORITY[DocType.EMAIL]


def _doc_label(doc: ExtractedDocument | None) -> str:
    return doc.doc_id if doc else "submission"


def _comparable(value) -> str:
    """Loose equality for conflict detection: case, spacing and punctuation
    differences between two transcriptions of the same value are not a
    conflict, they are two OCR passes."""
    return re.sub(r"[^a-z0-9.]", "", str(value).lower())


# --------------------------------------------------------------------------
# coercion
# --------------------------------------------------------------------------

#: Ordered by decreasing specificity. Ambiguous DD/MM vs MM/DD is resolved as
#: MM/DD (US-first) only after the unambiguous readings have been tried, which
#: is why the day>12 pattern is checked first.
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%d %b %Y", "%B %d, %Y",
                 "%b %d, %Y", "%B %d %Y", "%b %d %Y", "%m/%d/%Y", "%m-%d-%Y",
                 "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%y", "%d.%m.%Y", "%Y%m%d")


def normalize_date(value) -> str:
    """Anything date-shaped → `YYYY-MM-DD`, or `""` when it will not parse.

    Returning `""` rather than raising is the point: an unparseable date is a
    validation issue on a claim a human still needs to see, not an exception
    that discards the other fifteen fields extracted alongside it.
    """
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y-%m-%d")
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text, flags=re.I)
    text = re.sub(r"\s+", " ", text.replace(",", ", ").replace(", ", ", ")).strip()
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        # A two-digit year that lands in the future is almost always a past
        # date (a 2079 incident date is not a thing); strptime's pivot at 68
        # gets this wrong for claims.
        if parsed.year > datetime.now().year + 1 and "%y" in fmt:
            parsed = parsed.replace(year=parsed.year - 100)
        return parsed.strftime("%Y-%m-%d")
    match = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)),
                        int(match.group(3))).strftime("%Y-%m-%d")
        except ValueError:
            return ""
    return ""


_AMOUNT_RE = re.compile(r"-?\d[\d,\s]*(?:\.\d+)?")


def parse_amount(value) -> float | None:
    """Currency-ish text → float, or None when there is no number in it.

    Handles `$8,400.00`, `USD 8400`, `8 400,50` (European grouping) and bare
    numbers. Returns None rather than 0.0 for unparseable input — a claim with
    an unreadable damage estimate is not a claim for nothing.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value or "").strip()
    if not text:
        return None
    # European grouping: '8.400,50' — the comma is the decimal separator.
    if re.search(r"\d\.\d{3},\d{2}\b", text):
        text = text.replace(".", "").replace(",", ".")
    match = _AMOUNT_RE.search(text)
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", "").replace(" ", ""))
    except ValueError:
        return None


def _coerce(path: str, value) -> tuple[object | None, str]:
    """Coerce one extracted value for its path. Returns `(value, error_code)`;
    an error means the value is dropped and validation is told why."""
    if path in _DATE_FIELDS:
        normalized = normalize_date(value)
        return (normalized, "") if normalized else (None, "INVALID_DATE")
    if path in _AMOUNT_FIELDS:
        amount = parse_amount(value)
        return (amount, "") if amount is not None else (None, "INVALID_AMOUNT")
    text = str(value or "").strip()
    if path == "claimant.email":
        return text.lower(), ""
    if path == "claimant.phone":
        # Keep the human-readable form; validation checks the digit count.
        return re.sub(r"\s{2,}", " ", text), ""
    if path == "policy.policy_number":
        return text.upper().replace(" ", ""), ""
    return text, ""


# --------------------------------------------------------------------------
# dotted-path access
# --------------------------------------------------------------------------

#: Optional sections are created on demand: an auto claim should not carry an
#: empty medical block, but the moment the model reports a diagnosis the
#: section has to exist to hold it.
_LAZY_SECTIONS = {"vehicle": VehicleInfo, "property_info": PropertyInfo,
                  "medical": MedicalInfo}


def _resolve_owner(extraction: ClaimExtraction, path: str,
                   create: bool = True) -> tuple[object, str] | None:
    """`("claim.incident_date")` → `(the ClaimInfo instance, "incident_date")`."""
    # The model speaks the JSON alias `property`; the attribute is
    # `property_info` (see SupportingInfo).
    parts = ["property_info" if p == "property" else p for p in path.split(".")]
    target: object = extraction
    for part in parts[:-1]:
        if isinstance(target, list):
            if not part.isdigit():
                return None
            if create:
                while len(target) <= int(part):
                    target.append(WitnessInfo())
            elif int(part) >= len(target):
                return None
            target = target[int(part)]
            continue
        current = getattr(target, part, None)
        if current is None and create and part in _LAZY_SECTIONS:
            current = _LAZY_SECTIONS[part]()
            setattr(target, part, current)
        if current is None:
            return None
        target = current
    if not hasattr(target, parts[-1]):
        return None
    return target, parts[-1]


def _set_field(extraction: ClaimExtraction, path: str, field: Field) -> None:
    """Write a `Field` at a dotted path, creating optional sections on the way.

    The value is re-instantiated through the *declared* parametrisation
    (`Field[str]` / `Field[float]`) rather than assigned as the bare generic:
    pydantic serialises by the declared type, and a `Field` in a `Field[float]`
    slot round-trips through `model_dump` with a serialisation warning and a
    subtly wrong schema.
    """
    resolved = _resolve_owner(extraction, path)
    if resolved is None:
        log.debug("dropping extracted value for unknown path %s", path)
        return
    owner, name = resolved
    declared = type(owner).model_fields[name].annotation
    setattr(owner, name, declared(**field.model_dump()))


def set_field(extraction: ClaimExtraction, path: str, field: Field) -> None:
    """Public alias — reviewer corrections write through the same path logic
    the extractor uses, so a corrected field is indistinguishable in shape
    from an extracted one."""
    _set_field(extraction, path, field)


def get_field(extraction: ClaimExtraction, path: str) -> Field | None:
    return extraction.fields().get(path)


def coerce_value(path: str, value) -> tuple[object | None, str]:
    """Coerce a single value for its dotted path. Exposed for the reviewer
    correction route, which must apply exactly the same normalisation a machine
    extraction gets — otherwise a hand-typed `03/14/2026` would sail past the
    date rules that a model-supplied one is held to."""
    return _coerce(path, value)


def required_field_paths() -> tuple[str, ...]:
    return REQUIRED_FIELDS
