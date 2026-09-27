"""Stage orchestration: intake → … → gate, with audit, retries and exceptions.

Every stage runs inside `_stage`, which is the only place that writes to the
audit trail and the only place that turns a raised exception into a
`claim_exceptions` row. Centralising it is what makes "there is an audit row
for every stage of every run, successful or not" a structural property rather
than a convention eleven call sites have to remember.

**`commit` is not part of `process`.** `process` runs the automated stages and
stops at `gate`; writing to the insurer's systems of record is a separate,
explicitly-invoked call that refuses to run without a recorded human approval.
That separation is deliberate — an approval gate that the same loop can walk
straight through is a speed bump, not a control. `ClaimsPipeline.commit` reads
`claim_approvals` from the database on every call and raises `ApprovalRequired`
otherwise; there is no flag, no argument and no configuration that bypasses it.

Retries apply to the four stages that talk to something outside the process
(`ocr`, `extract`, `enrich`, `classify`) and only for errors that could
plausibly succeed on a second attempt. A pydantic `ValidationError` is not one
of those — retrying a schema failure just spends money three times to fail
identically — so it goes straight to an exception row.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Callable

import httpx
from pydantic import ValidationError as PydanticValidationError

from codeforge.claims.enrichment import EnrichmentError, EnrichmentServices
from codeforge.claims.schemas import (PIPELINE_STAGES, Channel, ClaimExtraction, ClaimStatus,
                                      ClaimSubmission, Classification, DocumentPage, DocType,
                                      ExtractedDocument, GateKind, RawDocument, ReviewLevel,
                                      ValidationIssue, ValidationReport)
from codeforge.claims.store import ClaimStore
from codeforge.llm.base import LLMError
from codeforge.security import redact_pii

log = logging.getLogger("codeforge.claims.pipeline")

#: The detail string surfaced as HTTP 409 when someone tries to commit an
#: unapproved claim. Fixed text because it is part of the API contract.
COMMIT_DENIED = "claim requires human approval before writing to downstream systems"

#: Stages `process` executes. `commit` is deliberately excluded — see the
#: module docstring.
AUTOMATED_STAGES = tuple(s for s in PIPELINE_STAGES if s != "commit")

#: Stages permitted to retry. Everything else is deterministic local work where
#: a retry can only produce the same answer.
RETRYABLE_STAGES = frozenset({"ocr", "extract", "enrich", "classify"})


class ApprovalRequired(RuntimeError):
    """`commit` was called on a claim with no recorded human approval.

    Surfaced as HTTP 409 by `routes.py`. This is the module's central safety
    property; if you find yourself wanting to catch this and continue, the bug
    is upstream.
    """


class StageFailure(RuntimeError):
    """A stage exhausted its retries. Carries the filed exception row so the
    caller can point an operator straight at it."""

    def __init__(self, stage: str, code: str, exception_id: str, message: str = ""):
        super().__init__(message or f"stage {stage} failed with {code}")
        self.stage = stage
        self.code = code
        self.exception_id = exception_id


def exception_code_for(exc: BaseException, stage: str) -> str:
    """Map a raised exception onto a `claim_exceptions.code`.

    Order matters: `EnrichmentError` carries its own code and wins, and the
    HTTP 429 check comes before the generic HTTP branch so a rate limit is
    never mislabelled as a plain API failure — the two have completely
    different remediations (wait vs. investigate).
    """
    if isinstance(exc, EnrichmentError):
        return exc.code
    if isinstance(exc, TimeoutError):
        return "TIMEOUT"
    if isinstance(exc, httpx.TimeoutException):
        return "TIMEOUT"
    if isinstance(exc, httpx.HTTPStatusError):
        return "RATE_LIMIT" if exc.response.status_code == 429 else "API_FAILURE"
    if isinstance(exc, httpx.HTTPError):
        return "API_FAILURE"
    if isinstance(exc, PydanticValidationError):
        return "SCHEMA_VALIDATION"
    if isinstance(exc, LLMError):
        return "LLM_FAILURE"
    if stage in ("ocr", "classify_documents"):
        return "OCR_FAILURE"
    return "UNKNOWN"


def _is_transient(exc: BaseException) -> bool:
    """Whether a second attempt could plausibly succeed."""
    if isinstance(exc, PydanticValidationError):
        return False
    return isinstance(exc, (TimeoutError, LLMError, EnrichmentError, httpx.HTTPError, OSError))


class ClaimsPipeline:
    def __init__(self, store: ClaimStore, doc_ai, extractor, validator, classifier,
                 enrichment: EnrichmentServices, events, settings):
        self.store = store
        self.doc_ai = doc_ai
        self.extractor = extractor
        self.validator = validator
        self.classifier = classifier
        self.enrichment = enrichment
        self.events = events
        self.settings = settings

    @property
    def retry_attempts(self) -> int:
        return max(1, int(getattr(self.settings, "claims_retry_attempts", 3) or 3))

    @property
    def retry_base_s(self) -> float:
        return float(getattr(self.settings, "claims_retry_base_s", 1.0) or 0.0)

    @property
    def threshold(self) -> float:
        return float(getattr(self.settings, "claims_confidence_threshold", 0.75) or 0.75)

    @property
    def auto_threshold(self) -> float:
        return float(getattr(self.settings, "claims_auto_approve_threshold", 0.95) or 0.95)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def process(self, claim_id: str, *, from_stage: str = "",
                submission: ClaimSubmission | None = None) -> dict:
        """Run the automated stages for a claim and return its final state.

        `submission` is supplied on the first pass (the raw bytes only exist in
        memory — nothing persists attachment payloads). A reprocess without it
        reconstructs what it can from `claim_documents`, which is enough for
        every stage from `extract` onward; a reprocess from `ocr` without the
        original bytes re-uses the stored text and says so on the audit row,
        rather than pretending it re-read the scan.
        """
        claim = self.store.get_claim(claim_id)
        if claim is None:
            raise KeyError(f"claim {claim_id} not found")

        start_index = self._start_index(from_stage)
        state = self._resume_state(claim, start_index, submission)
        self.store.update_claim(claim_id, status=ClaimStatus.PROCESSING.value)

        try:
            for stage in AUTOMATED_STAGES[start_index:]:
                getattr(self, f"_stage_{stage}")(claim_id, state)
        except StageFailure as failure:
            log.warning("claim %s stopped at stage %s (%s)", claim_id, failure.stage,
                        failure.code)
            return {**(self.store.get_claim(claim_id) or {}),
                    "stopped_at": failure.stage, "exception_code": failure.code,
                    "exception_id": failure.exception_id}
        return self.store.get_claim(claim_id) or {}

    def commit(self, claim_id: str, actor: str = "") -> dict:
        """Write the claim to the systems of record. **Requires an approval.**

        The check is a database read of `claim_approvals`, performed here on
        every call rather than trusted from the claim's status column, because
        a status is something a bug can set and an approval row is something a
        human had to create.
        """
        claim = self.store.get_claim(claim_id)
        if claim is None:
            raise KeyError(f"claim {claim_id} not found")
        gate = GateKind.RECORD_CREATION.value
        if not self.store.has_approval(claim_id, gate):
            # Audited in the same vocabulary as every other stage failure
            # (`action="failed"` + a code), so a query for failed commits — the
            # thing a compliance reviewer actually runs — finds the attempt.
            self.store.record_audit(claim_id, stage="commit", action="failed",
                                    actor=actor or "system",
                                    detail={"reason": COMMIT_DENIED, "gate": gate,
                                            "code": "APPROVAL_REQUIRED"})
            raise ApprovalRequired(COMMIT_DENIED)

        approval = self.store.approval_for(claim_id, gate) or {}
        state = self._resume_state(claim, AUTOMATED_STAGES.index("validate"), None)
        with self._stage(claim_id, "commit", actor=actor or "system") as record:
            extraction = state.get("extraction")
            payload = _commit_payload(claim, extraction)
            created = self.enrichment.claims.create_claim(payload)
            references = [self.enrichment.documents.store_document(claim_id, doc)
                          for doc in state.get("documents", [])]
            record["detail"] = {"claim_number": created.get("claim_number", ""),
                                "documents": len(references),
                                "approved_by": approval.get("actor", ""),
                                "approval_id": approval.get("id", "")}
            record["action"] = "committed"

        self.store.update_claim(claim_id, status=ClaimStatus.COMPLETED.value,
                                claim_number=created.get("claim_number", ""))
        self.events.publish("claim.committed", claim_id=claim_id,
                            claim_number=created.get("claim_number", ""),
                            actor=actor, approval_id=approval.get("id", ""))
        return {**(self.store.get_claim(claim_id) or {}), "record": created,
                "documents": references}

    # ------------------------------------------------------------------
    # stage machinery
    # ------------------------------------------------------------------
    @contextmanager
    def _stage(self, claim_id: str, name: str, *, actor: str = "system"):
        """Time a stage, audit it either way, and file an exception on failure.

        The `record` dict yielded to the body is how a stage contributes what
        only it knows — which model ran, which prompt version, what confidence
        came out — to the audit row. Everything else (timing, actor, the
        failure path) is handled here so no stage can forget it.
        """
        record: dict = {"action": "ok", "model": "", "prompt_version": "",
                        "confidence": 0.0, "detail": {}}
        started = time.perf_counter()
        try:
            yield record
        except Exception as exc:                       # noqa: BLE001 — every failure is filed
            duration_ms = int((time.perf_counter() - started) * 1000)
            code = exception_code_for(exc, name)
            detail = {**record["detail"], "error": f"{type(exc).__name__}: {exc}"[:1000],
                      "code": code}
            self._audit(claim_id, name, action="failed", actor=actor, model=record["model"],
                        prompt_version=record["prompt_version"],
                        confidence=record["confidence"], detail=detail,
                        duration_ms=duration_ms)
            row = self.store.open_exception(
                claim_id, code=code, stage=name, message=str(exc),
                detail=self._redact(detail),
                attempts=int(record["detail"].get("attempts", 1)))
            self.store.update_claim(claim_id, status=ClaimStatus.EXCEPTION.value)
            self.events.publish("claim.exception", claim_id=claim_id, stage=name,
                                code=code, exception_id=row["id"])
            raise StageFailure(name, code, row["id"], str(exc)) from exc
        duration_ms = int((time.perf_counter() - started) * 1000)
        self._audit(claim_id, name, action=record["action"], actor=actor,
                    model=record["model"], prompt_version=record["prompt_version"],
                    confidence=record["confidence"], detail=record["detail"],
                    duration_ms=duration_ms)
        self.events.publish("claim.stage", claim_id=claim_id, stage=name,
                            action=record["action"], duration_ms=duration_ms)

    def _run(self, claim_id: str, name: str, body: Callable[[dict], object]):
        """Execute one stage, retrying it when the stage is retryable and the
        failure is the kind a retry could fix."""
        with self._stage(claim_id, name) as record:
            if name not in RETRYABLE_STAGES:
                return body(record)
            attempts = self.retry_attempts
            for attempt in range(attempts):
                try:
                    result = body(record)
                except Exception as exc:               # noqa: BLE001 — re-raised below
                    record["detail"]["attempts"] = attempt + 1
                    if attempt == attempts - 1 or not _is_transient(exc):
                        raise
                    delay = self.retry_base_s * (2 ** attempt)
                    log.info("claim %s stage %s attempt %d failed (%s); retrying in %.2fs",
                             claim_id, name, attempt + 1, exc, delay)
                    if delay:
                        time.sleep(delay)
                else:
                    record["detail"]["attempts"] = attempt + 1
                    return result
            raise AssertionError("unreachable")        # pragma: no cover

    def _audit(self, claim_id: str, stage: str, **kwargs) -> None:
        kwargs["detail"] = self._redact(kwargs.get("detail") or {})
        self.store.record_audit(claim_id, stage=stage, **kwargs)

    def _redact(self, detail: dict) -> dict:
        """Mask PII in anything heading for the audit trail.

        The audit trail is the most widely-read table in the module — support,
        compliance and the UI all page through it — and it is the one place a
        claimant's email or phone number would otherwise be copied out of the
        claim into a record with a much longer retention.
        """
        if not getattr(self.settings, "claims_pii_redaction", True):
            return detail
        return {k: (redact_pii(v) if isinstance(v, str) else v) for k, v in detail.items()}

    @staticmethod
    def _start_index(from_stage: str) -> int:
        if not from_stage:
            return 0
        if from_stage not in AUTOMATED_STAGES:
            raise ValueError(f"unknown stage {from_stage!r}; known: {list(AUTOMATED_STAGES)}")
        return AUTOMATED_STAGES.index(from_stage)

    def _resume_state(self, claim: dict, start_index: int,
                      submission: ClaimSubmission | None) -> dict:
        """Rebuild whatever earlier stages would have produced.

        Only what the requested restart point actually needs is loaded, so a
        reprocess from `validate` does not pay for rehydrating documents it
        will not look at.
        """
        claim_id = claim["id"]
        state: dict = {"claim": claim, "submission": submission, "documents": [],
                       "raw_documents": list(submission.documents) if submission else []}
        if submission is None:
            # A reprocess — including a full one from `intake`, which used to
            # return here with `submission=None` and no documents, so every
            # stage downstream of OCR ran against nothing and the first one to
            # touch the submission died with an AttributeError filed as UNKNOWN.
            state["submission"] = ClaimSubmission(
                channel=_channel_or_default(claim.get("channel")),
                external_id=claim.get("external_id") or "",
                body=claim.get("submitted_body") or "",
                received_at=float(claim.get("created_at") or time.time()))
        if start_index == 0 and submission is not None:
            return state                   # first pass: OCR produces the documents
        state["documents"] = [_document_from_row(row)
                              for row in self.store.list_documents(claim_id)]
        if start_index == 0:
            return state
        if start_index > AUTOMATED_STAGES.index("extract"):
            state["extraction"] = self.store.load_extraction(claim_id)
        if start_index > AUTOMATED_STAGES.index("validate"):
            state["validation"] = _report_from_rows(self.store.list_issues(claim_id))
        if start_index > AUTOMATED_STAGES.index("classify"):
            stored = self.store.latest_classification(claim_id)
            if stored:
                state["classification"] = Classification.model_validate(stored["payload"])
        return state

    # ------------------------------------------------------------------
    # stages
    # ------------------------------------------------------------------
    def _stage_intake(self, claim_id: str, state: dict) -> None:
        def body(record: dict) -> None:
            submission: ClaimSubmission | None = state.get("submission")
            documents = state.get("raw_documents") or []
            record["detail"] = {
                "channel": submission.channel.value if submission else "",
                "sender": submission.sender if submission else "",
                "documents": len(documents),
                # Hashes, never bytes — contract §14.
                "document_hashes": [_hash(d) for d in documents][:20],
            }
        self._run(claim_id, "intake", body)
        self.events.publish("claim.received", claim_id=claim_id,
                            channel=(state["submission"].channel.value
                                     if state.get("submission") else ""))

    def _stage_classify_documents(self, claim_id: str, state: dict) -> None:
        """Cheap keyword classification of every attachment before OCR.

        Runs first because it is free and it changes what OCR has to do: a
        photo needs an image pipeline, an .eml needs no OCR at all, and knowing
        which document is the ACORD form decides merge precedence later.
        """
        from codeforge.claims.documents import classify_document

        def body(record: dict) -> None:
            raw: list[RawDocument] = state.get("raw_documents") or []
            types = {d.filename: classify_document(d.filename, "").value for d in raw}
            state["doc_type_hints"] = types
            record["detail"] = {"types": types}
        self._run(claim_id, "classify_documents", body)

    def _stage_ocr(self, claim_id: str, state: dict) -> None:
        def body(record: dict) -> None:
            raw: list[RawDocument] = state.get("raw_documents") or []
            if not raw and state.get("documents"):
                # Original bytes are not retained, so a reprocess re-reads the
                # stored text through the same engine. That keeps the stage real
                # (a broken reader surfaces as OCR_FAILURE on a reprocess, not
                # as a silent skip) while everything the first pass learned from
                # the actual bytes — type, page count and above all confidence,
                # which clean stored text would otherwise inflate — is kept.
                reread = []
                for doc in state["documents"]:
                    again = self.doc_ai.analyze(doc.full_text.encode("utf-8"),
                                                f"{doc.filename or 'document'}.txt",
                                                "text/plain")
                    reread.append(doc.model_copy(update={
                        "full_text": again.full_text or doc.full_text,
                        "pages": again.pages or doc.pages}))
                state["documents"] = reread
                record["action"] = "reused-stored-text"
                record["detail"] = {"documents": len(reread),
                                    "note": "original bytes are not retained; reprocessing "
                                            "re-read the stored document text"}
                return
            documents = [self.doc_ai.analyze(d.content, d.filename, d.media_type)
                         for d in raw]
            state["documents"] = documents
            self.store.save_documents(claim_id, documents)
            record["detail"] = {
                "engine": getattr(self.doc_ai, "name", ""),
                "documents": [{"filename": d.filename, "type": d.doc_type.value,
                               "pages": d.page_count, "confidence": d.confidence,
                               "warnings": d.warnings} for d in documents]}
            record["confidence"] = (min((d.confidence for d in documents), default=0.0))
        self._run(claim_id, "ocr", body)

    def _stage_extract(self, claim_id: str, state: dict) -> None:
        def body(record: dict) -> None:
            extraction = self.extractor.extract(state["submission"], state["documents"])
            state["extraction"] = extraction
            saved = self.store.save_extraction(claim_id, extraction)
            state["extraction_id"] = saved["id"]
            record["model"] = extraction.model
            record["prompt_version"] = extraction.prompt_version
            record["confidence"] = extraction.overall_confidence
            record["detail"] = {"version": saved["version"],
                                "fields": len([f for f in extraction.fields().values()
                                               if f.is_present]),
                                "conflicts": len(extraction.conflicts)}
        self._run(claim_id, "extract", body)

    def _stage_self_validate(self, claim_id: str, state: dict) -> None:
        """Record which fields the extraction is not confident about.

        The model-side self-check happens inside `ClaimExtractor.extract` (it
        needs the source text, which does not survive the stage boundary). What
        belongs here is the *consequence*: an explicit, auditable statement of
        which fields fell below the threshold and what the claim's overall
        confidence therefore is. Without this row, "why did this go to a
        senior?" is unanswerable a week later.
        """
        def body(record: dict) -> None:
            extraction: ClaimExtraction = state["extraction"]
            weak = extraction.low_confidence(self.threshold)
            record["confidence"] = extraction.overall_confidence
            record["prompt_version"] = extraction.prompt_version
            record["model"] = extraction.model
            record["detail"] = {"threshold": self.threshold, "low_confidence_fields": weak,
                                "coercion_errors": extraction.coercion_errors}
            record["action"] = "ok" if not weak else "flagged"
        self._run(claim_id, "self_validate", body)

    def _stage_enrich(self, claim_id: str, state: dict) -> None:
        def body(record: dict) -> None:
            extraction: ClaimExtraction = state["extraction"]
            fields = extraction.fields()
            number = fields.get("policy.policy_number")
            policy = (self.enrichment.lookup_policy(str(number.value))
                      if number is not None and number.is_present else None)
            state["policy"] = policy
            customer = None
            if policy and policy.get("customer_id"):
                customer = self.enrichment.lookup_customer(
                    customer_id=str(policy["customer_id"]))
            state["customer"] = customer
            record["detail"] = {"policy_found": policy is not None,
                                "customer_found": customer is not None,
                                "coverage_type": (policy or {}).get("coverage_type", "")}
        self._run(claim_id, "enrich", body)

    def _stage_validate(self, claim_id: str, state: dict) -> None:
        def body(record: dict) -> None:
            report = self.validator.validate(state["extraction"], state["documents"])
            state["validation"] = report
            self.store.save_issues(claim_id, state.get("extraction_id", ""), report.issues)
            record["detail"] = {"passed": report.passed,
                                "issues": [{"code": i.code, "severity": i.severity.value,
                                            "field": i.field} for i in report.issues],
                                "blockers": len(report.blockers)}
            record["action"] = "ok" if report.passed else "flagged"
        self._run(claim_id, "validate", body)

    def _stage_classify(self, claim_id: str, state: dict) -> None:
        def body(record: dict) -> None:
            classification = self.classifier.classify(
                state["extraction"], state["documents"], state["validation"])
            state["classification"] = classification
            self.store.save_classification(claim_id, classification)
            record["model"] = state["extraction"].model
            record["prompt_version"] = "claims_classify@v1"
            record["confidence"] = classification.confidence
            record["detail"] = {"claim_type": classification.claim_type,
                                "severity": classification.severity.value,
                                "review_level": classification.review_level.value,
                                "queue": classification.queue,
                                "fraud_score": classification.fraud_score,
                                "reasoning": classification.reasoning}
        self._run(claim_id, "classify", body)

    def _stage_route(self, claim_id: str, state: dict) -> None:
        """Denormalise the routing decision onto the claim row.

        The searchable columns (`review_level`, `queue`, `policy_number`,
        `claimant_name`, …) are copies of values that already exist in the
        extraction and classification blobs. Copying them is what makes the
        work-queue list view a single indexed query instead of a JSON scan over
        every claim in the book.
        """
        def body(record: dict) -> None:
            extraction: ClaimExtraction = state["extraction"]
            classification: Classification = state["classification"]
            fields = extraction.fields()

            def value(path: str, default=""):
                target = fields.get(path)
                return target.value if target is not None and target.is_present else default

            self.store.update_claim(
                claim_id,
                review_level=classification.review_level.value,
                queue=classification.queue,
                policy_number=str(value("policy.policy_number")),
                claim_number=str(value("claim.claim_number")),
                claimant_name=str(value("claimant.name")),
                incident_date=str(value("claim.incident_date")),
                incident_type=str(value("claim.incident_type")),
                estimated_damage=float(value("claim.estimated_damage", 0.0) or 0.0),
                overall_confidence=extraction.overall_confidence)
            record["detail"] = {"queue": classification.queue,
                                "review_level": classification.review_level.value}
        self._run(claim_id, "route", body)

    def _stage_gate(self, claim_id: str, state: dict) -> None:
        """Decide whether a human has to look at this claim, and open the gate.

        Auto-approval is the narrow case, not the default: it needs a
        classification that survived every escalation rule at `auto` AND a
        validation report with no errors or blockers. Anything else opens a
        `record_creation` approval and parks the claim.
        """
        def body(record: dict) -> None:
            classification: Classification = state["classification"]
            report: ValidationReport = state["validation"]
            needs_human = (classification.review_level != ReviewLevel.AUTO
                           or not report.passed)
            if needs_human:
                # The claim's status is the queue. Nothing is written to
                # `claim_approvals` here: that table holds decisions a human
                # made, and "the pipeline created a row in the approvals table"
                # is one careless `status` default away from "the pipeline
                # approved its own claim" (contract section 10).
                self.store.update_claim(claim_id, status=ClaimStatus.PENDING_APPROVAL.value)
                record["detail"] = {"gate": GateKind.RECORD_CREATION.value,
                                    "review_level": classification.review_level.value,
                                    "validation_passed": report.passed}
                record["action"] = "awaiting_approval"
            else:
                self.store.update_claim(claim_id, status=ClaimStatus.APPROVED.value)
                record["detail"] = {"auto_approved": True,
                                    "overall_confidence": state["extraction"].overall_confidence}
                record["action"] = "auto_approved"
            state["needs_human"] = needs_human
        self._run(claim_id, "gate", body)

        if state.get("needs_human"):
            self.events.publish("claim.needs_review", claim_id=claim_id,
                                queue=state["classification"].queue,
                                review_level=state["classification"].review_level.value)
        else:
            self.events.publish("claim.approved", claim_id=claim_id, actor="system",
                                auto=True)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _hash(document: RawDocument) -> str:
    from codeforge.claims.intake import document_hash
    return document_hash(document)


def _channel_or_default(value) -> Channel:
    try:
        return Channel(value)
    except ValueError:
        return Channel.REST_API


def _document_from_row(row: dict) -> ExtractedDocument:
    """Rehydrate a stored document. Page structure is not persisted (only the
    concatenated text is), so a reprocessed document has one synthetic page —
    which is why `MISSING_PAGES` is evaluated on the first pass, not on a
    reprocess."""
    try:
        doc_type = DocType(row.get("doc_type") or "unknown")
    except ValueError:
        doc_type = DocType.UNKNOWN
    text = row.get("text") or ""
    return ExtractedDocument(
        doc_id=row["id"], filename=row.get("filename") or "",
        media_type=row.get("media_type") or "", doc_type=doc_type,
        page_count=int(row.get("page_count") or 0),
        pages=[DocumentPage(page_no=1, text=text)] if text else [],
        full_text=text, confidence=float(row.get("confidence") or 0.0),
        engine=row.get("engine") or "", warnings=list(row.get("warnings") or []))


def _report_from_rows(rows: list[dict]) -> ValidationReport:
    return ValidationReport(issues=[
        ValidationIssue(code=r["code"], severity=r["severity"], field=r.get("field") or "",
                        message=r.get("message") or "", detail=r.get("detail") or {},
                        source=r.get("source") or "rule")
        for r in rows])


def _commit_payload(claim: dict, extraction: ClaimExtraction | None) -> dict:
    """What actually gets written to the book of record.

    Built from the *claim row* rather than the extraction blob wherever
    possible: those columns are what a human approved when they looked at the
    claim detail screen, so they are what should be written.
    """
    payload = {
        "source_claim_id": claim["id"],
        "policy_number": claim.get("policy_number") or "",
        "claim_number": claim.get("claim_number") or "",
        "claimant_name": claim.get("claimant_name") or "",
        "incident_date": claim.get("incident_date") or "",
        "incident_type": claim.get("incident_type") or "",
        "estimated_damage": float(claim.get("estimated_damage") or 0.0),
        "channel": claim.get("channel") or "",
    }
    if extraction is not None:
        payload["extraction"] = extraction.model_dump(mode="json")
    return payload
