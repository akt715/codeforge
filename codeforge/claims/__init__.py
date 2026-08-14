"""Insurance claims intake & workflow automation.

An end-to-end claims pipeline built on the platform's existing services
(Database, LLM provider, EventBus, audit, RBAC) rather than a parallel stack:

    intake → classify_documents → ocr → extract → self_validate →
    enrich → validate → classify → route → gate  [→ commit]

`commit` is outside the automated run on purpose. It is the only stage that
writes to the insurer's systems of record, and it refuses to execute without a
recorded human approval — see `pipeline.ClaimsPipeline.commit`.

Everything runs offline with `llm_provider="mock"` and no optional
dependencies; cloud document-AI adapters and REST systems of record are opt-in
and degrade to the local/in-memory implementations when unconfigured.
"""

from __future__ import annotations

from codeforge.claims.classification import ClaimClassifier, queue_for
from codeforge.claims.documents import (DocumentAIAdapter, LocalDocumentAI, classify_document,
                                        create_document_ai, expand_archives,
                                        register_document_ai)
from codeforge.claims.enrichment import (ClaimsSystem, CustomerSystem, DocumentSystem,
                                         EnrichmentError, EnrichmentServices, PolicySystem,
                                         call_with_retry, create_enrichment)
from codeforge.claims.extraction import ClaimExtractor, normalize_date, parse_amount
from codeforge.claims.intake import ClaimIntake, IntakeError
from codeforge.claims.pipeline import (COMMIT_DENIED, ApprovalRequired, ClaimsPipeline,
                                       StageFailure)
from codeforge.claims.routes import register_claims_routes
from codeforge.claims.schemas import (EXCEPTION_CODES, ISSUE_CODES, PIPELINE_STAGES,
                                      Channel, ClaimExtraction, ClaimStatus, ClaimSubmission,
                                      Classification, Complexity, DocType, ExtractedDocument,
                                      Field, FieldMethod, GateKind, IssueSeverity, RawDocument,
                                      ReviewLevel, Severity, Urgency, ValidationIssue,
                                      ValidationReport, claim_json_schema)
from codeforge.claims.service import ClaimsService
from codeforge.claims.store import ClaimStore
from codeforge.claims.validation import RULES, ClaimValidator, RuleContext

__all__ = [
    "COMMIT_DENIED", "EXCEPTION_CODES", "ISSUE_CODES", "PIPELINE_STAGES", "RULES",
    "ApprovalRequired", "Channel", "ClaimClassifier", "ClaimExtraction", "ClaimExtractor",
    "ClaimIntake", "ClaimStatus", "ClaimStore", "ClaimSubmission", "ClaimValidator",
    "ClaimsPipeline", "ClaimsService", "ClaimsSystem", "Classification", "Complexity",
    "CustomerSystem", "DocType", "DocumentAIAdapter", "DocumentSystem", "EnrichmentError",
    "EnrichmentServices", "ExtractedDocument", "Field", "FieldMethod", "GateKind",
    "IntakeError", "IssueSeverity", "LocalDocumentAI", "PolicySystem", "RawDocument",
    "ReviewLevel", "RuleContext", "Severity", "StageFailure", "Urgency", "ValidationIssue",
    "ValidationReport", "call_with_retry", "claim_json_schema", "classify_document",
    "create_document_ai", "create_enrichment", "expand_archives", "normalize_date",
    "parse_amount", "queue_for", "register_claims_routes", "register_document_ai",
]
