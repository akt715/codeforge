"""`ClaimsService` — the facade the API and the container talk to.

Routes contain no logic; everything they need is a method here, which is what
keeps the HTTP layer swappable (SDK, CLI, a queue consumer) and the business
rules testable without a web server.

The one piece of policy that lives at this level rather than in the pipeline is
**what an approval means**. Recording an approval and writing to the systems of
record are separate calls: `approve()` records the human decision, `commit()`
acts on it, and `commit()` re-reads the approval from the database rather than
trusting that `approve()` just ran. Fusing them would make the approval a
formality — the same code path that asks for permission would grant it.
"""

from __future__ import annotations

import logging
import threading

from codeforge.claims.extraction import coerce_value
from codeforge.claims.intake import ClaimIntake, IntakeError
from codeforge.claims.pipeline import ApprovalRequired, ClaimsPipeline, StageFailure
from codeforge.claims.schemas import (ClaimExtraction, ClaimStatus, Field, FieldMethod,
                                      GateKind, claim_json_schema)
from codeforge.claims.store import ClaimStore

log = logging.getLogger("codeforge.claims.service")


class ClaimsService:
    def __init__(self, store: ClaimStore, intake: ClaimIntake, pipeline: ClaimsPipeline,
                 validator, events, settings):
        self.store = store
        self.intake = intake
        self.pipeline = pipeline
        self.validator = validator
        self.events = events
        self.settings = settings

    # ---------------- intake --------------------------------------------
    def create(self, payload: dict, *, sync: bool = False) -> dict:
        """Register a claim and process it.

        Asynchronous by default: intake has to acknowledge quickly (an SMTP
        gateway or a broker's HTTP client is waiting), and the pipeline's own
        state machine — persisted at every stage — is what makes the work
        resumable rather than the caller holding the connection open. `sync`
        is for tests and the CLI, where a deterministic result matters more
        than latency.
        """
        submission = self.intake.normalize(payload)
        claim = self.store.create_claim(
            channel=submission.channel.value, external_id=submission.external_id,
            body=submission.body)
        claim_id = claim["id"]
        if sync:
            self.pipeline.process(claim_id, submission=submission)
            return self.detail(claim_id)
        threading.Thread(target=self._process_quietly, args=(claim_id, submission),
                         daemon=True, name=f"claims-{claim_id}").start()
        return self.detail(claim_id)

    def create_from_upload(self, files: list[tuple[str, bytes]], *, subject: str = "",
                           body: str = "", sender: str = "", sync: bool = False) -> dict:
        submission = self.intake.from_upload(files, subject=subject, body=body, sender=sender)
        return self.create(_payload_from(submission), sync=sync)

    def _process_quietly(self, claim_id: str, submission) -> None:
        """Background worker. Every failure the pipeline knows about is already
        a `claim_exceptions` row by the time it reaches here; this only exists
        so an unexpected one does not die silently in a daemon thread."""
        try:
            self.pipeline.process(claim_id, submission=submission)
        except Exception:                              # noqa: BLE001 — see docstring
            log.exception("background processing of claim %s failed", claim_id)

    # ---------------- reads ---------------------------------------------
    def detail(self, claim_id: str) -> dict:
        claim = self.store.get_claim(claim_id)
        if claim is None:
            raise KeyError(f"claim {claim_id} not found")
        extraction = self.store.latest_extraction(claim_id)
        classification = self.store.latest_classification(claim_id)
        return {
            "claim": claim,
            "extraction": _extraction_view(extraction),
            "issues": self.store.list_issues(claim_id),
            "classification": (classification or {}).get("payload"),
            "documents": self.store.list_documents(claim_id),
            "approvals": self.store.list_approvals(claim_id),
            "comments": self.store.list_comments(claim_id),
            "exceptions": self.store.list_exceptions(claim_id=claim_id),
        }

    def list(self, **filters) -> list[dict]:
        return self.store.list_claims(**filters)

    def audit(self, claim_id: str, limit: int = 200) -> list[dict]:
        if self.store.get_claim(claim_id) is None:
            raise KeyError(f"claim {claim_id} not found")
        return self.store.list_audit(claim_id, limit=limit)

    def stats(self) -> dict:
        return self.store.stats()

    @staticmethod
    def schema() -> dict:
        return claim_json_schema()

    # ---------------- reprocessing --------------------------------------
    def reprocess(self, claim_id: str, from_stage: str = "") -> dict:
        if self.store.get_claim(claim_id) is None:
            raise KeyError(f"claim {claim_id} not found")
        self.pipeline.process(claim_id, from_stage=from_stage)
        return self.detail(claim_id)

    def retry_exception(self, exception_id: str) -> dict:
        """Re-run a parked claim from the stage that failed."""
        exception = self.store.get_exception(exception_id)
        if exception is None:
            raise KeyError(f"exception {exception_id} not found")
        result = self.pipeline.process(exception["claim_id"], from_stage=exception["stage"])
        # Resolved only on a clean run: an exception that closes itself while
        # the claim is still broken is how a work queue silently empties.
        if not result.get("stopped_at"):
            self.store.resolve_exception(exception_id)
        return {"exception": self.store.get_exception(exception_id),
                "claim": self.store.get_claim(exception["claim_id"])}

    def exceptions(self, status: str = "", limit: int = 100) -> list[dict]:
        return self.store.list_exceptions(status=status, limit=limit)

    # ---------------- human corrections ---------------------------------
    def correct_fields(self, claim_id: str, fields: dict[str, object], *, actor: str,
                       note: str = "") -> dict:
        """Apply reviewer corrections as a NEW extraction version.

        Version N is never touched. That is the whole audit story: what the
        machine read, what the human changed it to, and who changed it, are
        three facts that stay simultaneously true and independently readable.

        Corrections go through the same coercion the extractor uses, so a
        hand-typed `03/14/2026` is normalised — and rejected — on exactly the
        same terms a model-supplied one would be.
        """
        extraction = self.store.load_extraction(claim_id)
        if extraction is None:
            raise KeyError(f"claim {claim_id} has no extraction to correct")
        if not fields:
            raise ValueError("no fields provided")

        from codeforge.claims.extraction import set_field

        applied, rejected = {}, {}
        for path, raw in fields.items():
            value, error = coerce_value(path, raw)
            if error:
                rejected[path] = error
                continue
            set_field(extraction, path,
                      Field(value=value, confidence=1.0, method=FieldMethod.HUMAN,
                            corrected_by=actor, evidence=note[:500]))
            applied[path] = value
        if not applied:
            raise ValueError(f"no field could be applied: {rejected}")

        extraction.overall_confidence = extraction.compute_overall_confidence()
        saved = self.store.save_extraction(claim_id, extraction)

        documents = [_doc(row) for row in self.store.list_documents(claim_id)]
        report = self.validator.validate(extraction, documents)
        self.store.save_issues(claim_id, saved["id"], report.issues)
        self._sync_columns(claim_id, extraction)
        self.store.record_audit(
            claim_id, stage="extract", action="corrected", actor=actor,
            prompt_version="human", confidence=extraction.overall_confidence,
            detail={"version": saved["version"], "fields": list(applied),
                    "rejected": rejected, "note": note})
        return {**self.detail(claim_id), "version": saved["version"],
                "rejected": rejected}

    def _sync_columns(self, claim_id: str, extraction: ClaimExtraction) -> None:
        fields = extraction.fields()

        def value(path: str, default=""):
            target = fields.get(path)
            return target.value if target is not None and target.is_present else default

        self.store.update_claim(
            claim_id, policy_number=str(value("policy.policy_number")),
            claimant_name=str(value("claimant.name")),
            incident_date=str(value("claim.incident_date")),
            incident_type=str(value("claim.incident_type")),
            estimated_damage=float(value("claim.estimated_damage", 0.0) or 0.0),
            overall_confidence=extraction.overall_confidence)

    def comment(self, claim_id: str, actor: str, body: str) -> dict:
        if self.store.get_claim(claim_id) is None:
            raise KeyError(f"claim {claim_id} not found")
        if not body.strip():
            raise ValueError("comment body is required")
        return self.store.add_comment(claim_id, actor, body)

    # ---------------- approvals -----------------------------------------
    def approve(self, claim_id: str, *, gate: str = "", actor: str, note: str = "") -> dict:
        """Record a human approval. Does NOT write to downstream systems — see
        `commit`."""
        gate = gate or GateKind.RECORD_CREATION.value
        if self.store.get_claim(claim_id) is None:
            raise KeyError(f"claim {claim_id} not found")
        approval = self.store.decide_approval(claim_id, gate, status="approved",
                                              actor=actor, note=note)
        self.store.update_claim(claim_id, status=ClaimStatus.APPROVED.value)
        self.store.record_audit(claim_id, stage="gate", action="approved", actor=actor,
                                detail={"gate": gate, "note": note,
                                        "approval_id": approval["id"]})
        self.events.publish("claim.approved", claim_id=claim_id, gate=gate, actor=actor)
        return {"approval": approval, "claim": self.store.get_claim(claim_id)}

    def reject(self, claim_id: str, *, gate: str = "", actor: str, reason: str = "") -> dict:
        gate = gate or GateKind.RECORD_CREATION.value
        if self.store.get_claim(claim_id) is None:
            raise KeyError(f"claim {claim_id} not found")
        approval = self.store.decide_approval(claim_id, gate, status="rejected",
                                              actor=actor, note=reason)
        self.store.update_claim(claim_id, status=ClaimStatus.REJECTED.value)
        self.store.record_audit(claim_id, stage="gate", action="rejected", actor=actor,
                                detail={"gate": gate, "reason": reason,
                                        "approval_id": approval["id"]})
        self.events.publish("claim.rejected", claim_id=claim_id, gate=gate, actor=actor,
                            reason=reason)
        return {"approval": approval, "claim": self.store.get_claim(claim_id)}

    def commit(self, claim_id: str, actor: str = "") -> dict:
        """Write the claim to the systems of record.

        Raises `ApprovalRequired` when no approved `record_creation` row
        exists. This method does not check that itself — `pipeline.commit`
        does, from the database — so there is exactly one implementation of the
        rule and no way to reach the write past it.
        """
        return self.pipeline.commit(claim_id, actor=actor)


def _extraction_view(row: dict | None) -> dict | None:
    if row is None:
        return None
    import json
    payload = row.get("payload")
    try:
        parsed = json.loads(payload) if isinstance(payload, str) else payload
    except (json.JSONDecodeError, TypeError):
        parsed = None
    return {"id": row["id"], "version": row["version"], "model": row.get("model"),
            "prompt_version": row.get("prompt_version"),
            "overall_confidence": row.get("overall_confidence"),
            "created_at": row.get("created_at"), "payload": parsed}


def _doc(row: dict):
    from codeforge.claims.pipeline import _document_from_row
    return _document_from_row(row)


def _payload_from(submission) -> dict:
    return {"channel": submission.channel, "subject": submission.subject,
            "body": submission.body, "sender": submission.sender,
            "external_id": submission.external_id,
            "documents": [{"filename": d.filename, "media_type": d.media_type,
                           "content": d.content} for d in submission.documents]}


__all__ = ["ApprovalRequired", "ClaimsService", "IntakeError", "StageFailure"]
