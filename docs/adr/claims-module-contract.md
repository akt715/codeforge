# Claims Intake Module — Implementation Contract

**Status:** authoritative. The developer agent implements against this; the tester agent
writes tests against this. Neither may unilaterally change a name defined here — a change
must be recorded in "Contract amendments" at the bottom with a reason.

The module is `codeforge/claims/`. It reuses CodeForge platform services (Database,
LLM provider, DocumentStore, EventBus, ApprovalTokens, audit) rather than duplicating them.

---

## 1. Module layout

```
codeforge/claims/
  __init__.py          public exports
  schemas.py           Pydantic v2 models + JSON Schema
  documents.py         DocumentAI adapter interface, registry, built-in adapters
  intake.py            multi-channel intake + normalisation + ZIP expansion
  extraction.py        multi-stage LLM extraction with confidence scoring
  validation.py        deterministic rules + API lookups + LLM reasoning
  classification.py    claim type / severity / urgency / complexity / fraud / routing
  enrichment.py        internal system adapters (policy, customer, claims, DMS)
  store.py             SQLite persistence for all claims tables
  pipeline.py          stage orchestration, retries, exception capture, audit
  service.py           ClaimsService facade consumed by API + container
  routes.py            register_claims_routes(app, container, dep)
```

---

## 2. Enums and stable string constants

Tests assert on these exact strings. They are `str` enums in `schemas.py`.

```python
ClaimStatus   = received | processing | needs_review | pending_approval |
                approved | rejected | exception | completed
Severity      = low | medium | high | critical
Urgency       = routine | expedited | urgent
Complexity    = simple | moderate | complex
ReviewLevel   = auto | standard | senior | specialist
IssueSeverity = info | warning | error | blocker
FieldMethod   = ocr | llm | rule | enrichment | human | default
DocType       = acord_form | claim_form | medical_report | police_report |
                repair_estimate | invoice | receipt | photo | email |
                correspondence | unknown
Channel       = email | web_form | rest_api | portal | upload | manual
GateKind      = record_creation | policy_override | escalation |
                data_correction | communication | recommendation
```

### Validation issue codes (`ValidationIssue.code`)

```
MISSING_FIELD                 INVALID_DATE
INVALID_POLICY_NUMBER         DUPLICATE_CLAIM
CONFLICTING_INFO              LOW_CONFIDENCE
MISSING_ATTACHMENT            UNSUPPORTED_DOCUMENT
EXPIRED_POLICY                POLICY_NOT_FOUND
COVERAGE_MISMATCH             FUTURE_INCIDENT_DATE
INCIDENT_BEFORE_POLICY_START  AMOUNT_EXCEEDS_COVERAGE
CLAIMANT_MISMATCH             INVALID_EMAIL
INVALID_PHONE                 MISSING_PAGES
```

### Exception codes (`ClaimException.code`)

```
OCR_FAILURE            MISSING_PAGES          API_FAILURE
LOW_CONFIDENCE         SCHEMA_VALIDATION      LLM_FAILURE
TIMEOUT                RATE_LIMIT             UNSUPPORTED_FORMAT
ENRICHMENT_FAILURE     UNKNOWN
```

### Pipeline stage names (`ClaimAudit.stage`, ordered)

```
intake → classify_documents → ocr → extract → self_validate →
enrich → validate → classify → route → gate → commit
```

---

## 3. Schemas (`codeforge/claims/schemas.py`)

Pydantic v2, `model_config = ConfigDict(extra="forbid")` on every model.

### 3.1 Field wrapper — every extracted value carries provenance

```python
class Field(BaseModel, Generic[T]):
    value: T | None = None
    confidence: float = 0.0          # 0.0–1.0, clamped by validator
    method: FieldMethod = "default"
    source_doc: str = ""             # document id the value came from
    page: int | None = None
    evidence: str = ""               # verbatim snippet supporting the value
    corrected_by: str = ""           # actor id when method == "human"
```

`Field.confidence` MUST be clamped to `[0.0, 1.0]`; out-of-range input is clamped, not
rejected. `Field.is_present` property → `value not in (None, "", [])`.

### 3.2 Section models

```python
class PolicyInfo:      policy_number, coverage_type, customer_id            # all Field[str]
class ClaimInfo:       claim_number: Field[str], incident_type: Field[str],
                       incident_date: Field[str]   # ISO-8601 date, "" when unknown
                       loss_location: Field[str], description: Field[str],
                       estimated_damage: Field[float]
class ClaimantInfo:    name, address, phone, email                          # all Field[str]
class VehicleInfo:     make, model, year, vin, plate                        # all Field[str]
class PropertyInfo:    address, property_type, year_built                   # all Field[str]
class WitnessInfo:     name, phone, statement                               # all Field[str]
class MedicalInfo:     provider, diagnosis, treatment_date, amount          # Field[str]/Field[float]
class SupportingInfo:  vehicle: VehicleInfo | None
                       property: PropertyInfo | None       # attribute name `property_info`
                       witnesses: list[WitnessInfo] = []
                       attachments: list[str] = []
                       medical: MedicalInfo | None
```

### 3.3 Aggregates

```python
class ClaimExtraction:
    policy: PolicyInfo
    claim: ClaimInfo
    claimant: ClaimantInfo
    supporting: SupportingInfo
    overall_confidence: float        # min of required-field confidences
    prompt_version: str
    model: str
    extracted_at: float

    def fields(self) -> dict[str, Field]   # flat dotted map: "policy.policy_number" → Field
    def low_confidence(self, threshold: float) -> list[str]   # dotted paths below threshold

class ValidationIssue:
    code: str                # from the list above
    severity: IssueSeverity
    field: str = ""          # dotted path when field-scoped
    message: str
    detail: dict = {}
    source: str              # "rule" | "lookup" | "llm"

class ValidationReport:
    issues: list[ValidationIssue]
    passed: bool             # no issue with severity error|blocker
    checked_at: float
    @property blockers -> list[ValidationIssue]

class Classification:
    claim_type: str
    severity: Severity
    urgency: Urgency
    complexity: Complexity
    fraud_indicators: list[str] = []
    fraud_score: float = 0.0
    review_level: ReviewLevel
    queue: str
    confidence: float
    reasoning: str
    evidence: list[str] = []

class ExtractedDocument:                  # output of the DocumentAI layer
    doc_id: str
    filename: str
    media_type: str
    doc_type: DocType
    page_count: int
    pages: list[DocumentPage]             # {page_no, text, tables: list[list[list[str]]]}
    full_text: str
    confidence: float
    engine: str                           # adapter name
    warnings: list[str] = []

class ClaimSubmission:                    # normalised intake payload
    channel: Channel
    external_id: str = ""
    subject: str = ""
    body: str = ""
    sender: str = ""
    received_at: float
    documents: list[RawDocument]          # {filename, media_type, content: bytes}
    metadata: dict = {}
```

`claim_json_schema()` in `schemas.py` returns the JSON Schema dict served by
`GET /api/claims/schema`.

---

## 4. Document AI layer (`documents.py`)

```python
class DocumentAIAdapter(ABC):
    name: str
    def analyze(self, content: bytes, filename: str, media_type: str = "") -> ExtractedDocument
    def available(self) -> bool          # False when creds/deps missing

register_document_ai(name, factory)
create_document_ai(settings) -> DocumentAIAdapter
```

Built-in adapters, registered at import:

| name       | behaviour |
|------------|-----------|
| `local`    | **default.** pypdf for text PDFs, pytesseract when installed and the PDF has no text layer, plain-text/`.eml` decoding, image files → OCR or an empty doc with an `OCR_UNAVAILABLE` warning. Never raises on a missing optional dep — it degrades and records a warning. |
| `azure`    | Azure AI Document Intelligence `prebuilt-layout` over REST via httpx. `available()` False without `claims_azure_endpoint`/`claims_azure_key`. |
| `google`   | Google Document AI processor over REST. |
| `textract` | AWS Textract `AnalyzeDocument`. |

Cloud adapters MUST NOT be invoked in tests; `create_document_ai` falls back to `local`
when the configured adapter reports `available() is False`, logging a warning.

`classify_document(filename, text) -> DocType` is a deterministic keyword/heuristic
classifier used before OCR routing; it never calls an LLM.

`expand_archives(docs) -> list[RawDocument]` recursively expands ZIPs (depth limit 3,
total-size limit 200 MB, rejects path traversal entries).

---

## 5. Enrichment adapters (`enrichment.py`)

```python
class PolicySystem(ABC):
    def lookup_policy(self, policy_number: str) -> dict | None
class CustomerSystem(ABC):
    def lookup_customer(self, customer_id: str = "", email: str = "") -> dict | None
class ClaimsSystem(ABC):
    def find_duplicates(self, policy_number: str, incident_date: str,
                        incident_type: str) -> list[dict]
    def create_claim(self, payload: dict) -> dict          # gated — approval required
class DocumentSystem(ABC):
    def store_document(self, claim_id: str, doc: ExtractedDocument) -> str
```

Default implementations are in-memory (`InMemoryPolicySystem`, etc.) seeded from
`data/claims_seed.json` if present, else from a small built-in fixture. A policy record is:

```json
{"policy_number": "POL-000123", "customer_id": "CUS-9001", "coverage_type": "auto",
 "status": "active", "effective_date": "2025-01-01", "expiry_date": "2027-01-01",
 "coverage_limit": 50000.0, "deductible": 500.0,
 "insured_name": "Jordan Reyes", "email": "jordan@example.com"}
```

A `RestPolicySystem` etc. wrap a base URL + bearer token via httpx for real deployments.
Every adapter call goes through `enrichment.call_with_retry(fn, attempts=3)` which raises
`EnrichmentError` carrying `code="API_FAILURE"` after exhausting retries.

---

## 6. Extraction (`extraction.py`)

`ClaimExtractor(llm, prompts=None, threshold=0.75)`

```python
def extract(self, submission, documents: list[ExtractedDocument]) -> ClaimExtraction
```

Multi-stage, in this order:

1. **Per-document extraction** — one LLM call per document with `TASK:claims_extract` in
   the system prompt, JSON-only response, parsed with `llm.complete_json`. The
   submission's covering note (subject + body) is extracted only as a *fallback*, when no
   document carries any text (a body-only submission, or photos only). Email intake keeps
   the message itself as `message.eml`, so the body is never lost when documents exist.
2. **Merge** — field-level reconciliation across documents. Highest confidence wins;
   ties broken by document priority (`acord_form` > `claim_form` > `police_report` >
   `invoice`/`repair_estimate` > `email` > `unknown`). Disagreement between two
   high-confidence sources records a `CONFLICTING_INFO` candidate on the extraction's
   `conflicts` list for validation to raise.
3. **Self-validation** — a second `TASK:claims_verify` call asked to check each field
   against the source text and return per-field verdicts; a rejected field has its
   confidence multiplied by 0.5.
4. **Schema coercion** — dates normalised to ISO-8601 via `normalize_date`, currency
   strings to float via `parse_amount`, phone/email trimmed. A value that cannot be
   coerced keeps `value=None` and gains an `INVALID_*` marker for validation.
5. **Retry with alternative prompt** — on `LLMError` or schema failure, one retry with a
   stricter, more explicit prompt (`prompt_version` records which was used).

`prompt_version` strings are `claims_extract@v1` / `claims_extract@v2-strict` /
`claims_verify@v1` / `claims_classify@v1`. They are stored on every extraction and audit row.

**Confidence scoring.** Per-field confidence is the model's self-reported score, multiplied
by a source-quality factor: OCR confidence of the originating document (`0.5 + 0.5 * doc.confidence`),
and multiplied by 0.5 again if self-validation rejected the field. `overall_confidence` is
the minimum over required fields (`policy.policy_number`, `claim.incident_type`,
`claim.incident_date`, `claimant.name`).

---

## 7. Validation (`validation.py`)

`ClaimValidator(policy_system, claims_system, llm=None, threshold=0.75)`

```python
def validate(self, extraction, documents, *, use_llm: bool = True) -> ValidationReport
```

Three layers, always run in this order, all results merged:

**Layer 1 — deterministic rules** (no I/O, must be pure and individually unit-testable;
each is a module-level function `rule_*(extraction, ctx) -> list[ValidationIssue]`):

| rule | code | severity |
|---|---|---|
| required field empty | `MISSING_FIELD` | error |
| unparseable/ill-formed date | `INVALID_DATE` | error |
| incident date in the future | `FUTURE_INCIDENT_DATE` | error |
| policy number fails `^[A-Z]{2,4}-\d{4,10}$` | `INVALID_POLICY_NUMBER` | error |
| field confidence < threshold | `LOW_CONFIDENCE` | warning |
| merge conflict recorded | `CONFLICTING_INFO` | warning |
| malformed email / phone | `INVALID_EMAIL` / `INVALID_PHONE` | warning |
| no document attached | `MISSING_ATTACHMENT` | warning |
| document with `doc_type == unknown` and empty text | `UNSUPPORTED_DOCUMENT` | warning |
| page gap detected in OCR output | `MISSING_PAGES` | warning |

**Layer 2 — API lookups** (against `PolicySystem` / `ClaimsSystem`):

| check | code | severity |
|---|---|---|
| policy not found | `POLICY_NOT_FOUND` | blocker |
| policy `status != active` or expiry < incident date | `EXPIRED_POLICY` | blocker |
| incident date < policy effective date | `INCIDENT_BEFORE_POLICY_START` | blocker |
| extracted coverage_type ≠ policy coverage_type | `COVERAGE_MISMATCH` | error |
| estimated_damage > coverage_limit | `AMOUNT_EXCEEDS_COVERAGE` | warning |
| claimant name ≉ insured name (normalised compare) | `CLAIMANT_MISMATCH` | warning |
| duplicate found (same policy + incident date + type within 30 days) | `DUPLICATE_CLAIM` | error |

**Layer 3 — LLM reasoning** (`TASK:claims_validate`): narrative-vs-structured consistency
only. It may only *add* issues with `source="llm"`, may only use codes `CONFLICTING_INFO`
or `LOW_CONFIDENCE`, and may never clear an issue raised by layers 1 or 2. Enforce this in
code, not in the prompt. LLM failure degrades to "layer skipped" plus a warning — it never
fails the report.

`report.passed` is True only when no issue has severity `error` or `blocker`.

---

## 8. Classification (`classification.py`)

`ClaimClassifier(llm, threshold=0.7)` → `classify(extraction, documents, validation) -> Classification`

LLM call with `TASK:claims_classify`, then **deterministic override**: regardless of what
the model returns, `review_level` is forced upward by rules —

- any `blocker` issue → `specialist`
- `fraud_score >= 0.6` or any fraud indicator → `senior`
- `estimated_damage >= 25000` → `senior`
- `severity in (high, critical)` → at least `senior`
- `overall_confidence < threshold` or any `error` issue → at least `standard`
- otherwise the model's value, floored at `standard` unless
  `overall_confidence >= 0.95 and report.passed` (only then may it be `auto`)

`queue` is derived: `f"{claim_type}-{review_level}"` lowercased, hyphenated.
Every classification carries `confidence`, `reasoning` and `evidence` — a classification
with empty `reasoning` is a bug and tests assert against it.

---

## 9. Persistence (`store.py`)

New tables appended to `codeforge/db.py` `SCHEMA` (all `CREATE TABLE IF NOT EXISTS`, so
existing databases migrate by opening):

```sql
claims(id TEXT PK, external_id, channel, status, review_level, queue,
       policy_number, claim_number, claimant_name, incident_date, incident_type,
       estimated_damage REAL, overall_confidence REAL, assigned_to,
       created_at REAL, updated_at REAL, submitted_body TEXT)
claim_documents(id TEXT PK, claim_id FK, filename, media_type, doc_type,
                page_count INT, confidence REAL, engine, text TEXT,
                warnings TEXT, created_at REAL)
claim_extractions(id TEXT PK, claim_id FK, version INT, payload TEXT,
                  overall_confidence REAL, prompt_version, model, created_at REAL)
claim_issues(id TEXT PK, claim_id FK, extraction_id, code, severity, field,
             message, detail TEXT, source, resolved INT DEFAULT 0, created_at REAL)
claim_classifications(id TEXT PK, claim_id FK, payload TEXT, created_at REAL)
claim_approvals(id TEXT PK, claim_id FK, gate, status, actor, note,
                requested_at REAL, decided_at REAL)
claim_exceptions(id TEXT PK, claim_id FK, code, stage, message, detail TEXT,
                 attempts INT DEFAULT 0, status, created_at REAL, resolved_at REAL)
claim_audit(id TEXT PK, claim_id FK, stage, action, actor, model, prompt_version,
            confidence REAL, detail TEXT, duration_ms INT, created_at REAL)
claim_comments(id TEXT PK, claim_id FK, actor, body, created_at REAL)
```

Indexes on `claims(status)`, `claims(policy_number)`, `claim_audit(claim_id, created_at)`,
`claim_exceptions(status)`, `claim_issues(claim_id)`.

`ClaimStore` exposes typed methods (`create_claim`, `get_claim`, `list_claims`,
`save_extraction`, `save_issues`, `record_audit`, `open_exception`, `resolve_exception`,
`search_audit`, …). Extraction versions are **append-only** — a reviewer correction writes
a new version, never an UPDATE. This is the rollback mechanism.

---

## 10. Pipeline (`pipeline.py`)

`ClaimsPipeline(store, doc_ai, extractor, validator, classifier, enrichment, events, settings)`

```python
def process(self, claim_id: str, *, from_stage: str = "") -> dict
```

- Each stage is wrapped by `_stage(claim_id, name)` — a context manager that times the
  stage, writes a `claim_audit` row on both success and failure, and converts any raised
  exception into a `claim_exceptions` row with the mapped code plus `ClaimStatus.exception`.
- Retryable stages (`ocr`, `extract`, `enrich`, `classify`) retry up to 3 times with
  exponential backoff (0.1s base in tests via `settings.claims_retry_base_s`).
- `TimeoutError` → `TIMEOUT`; HTTP 429 → `RATE_LIMIT`; `LLMError` → `LLM_FAILURE`;
  `ValidationError` (pydantic) → `SCHEMA_VALIDATION`; `EnrichmentError` → its own code.
- After `route`, the claim lands in `pending_approval` if `review_level != auto` or the
  validation report has any error/blocker; otherwise `approved`.
- **`commit` never runs without a recorded human approval.** `pipeline.commit(claim_id, actor)`
  asserts an approved `claim_approvals` row for gate `record_creation` and raises
  `ApprovalRequired` otherwise. This is the single most important invariant in the module.

Events published on the EventBus: `claim.received`, `claim.stage`, `claim.needs_review`,
`claim.exception`, `claim.approved`, `claim.rejected`, `claim.committed`.

---

## 11. Service + API (`service.py`, `routes.py`)

`register_claims_routes(app, c, dep)` is called from `create_app` after the flow routes.
All routes carry `dependencies=dep`. Mutating routes require the `operator` role and are
already covered by the existing audit middleware.

| method | path | notes |
|---|---|---|
| POST | `/api/claims` | JSON `{channel, subject, body, sender, external_id, documents:[{filename, media_type, content_b64}]}` → 201 with the claim. Processing runs in the background; `?sync=true` processes inline (tests use this). |
| POST | `/api/claims/upload` | multipart file upload, same result |
| GET | `/api/claims` | filters `status`, `review_level`, `queue`, `q`, `limit`, `offset` |
| GET | `/api/claims/{id}` | full detail: claim, latest extraction, issues, classification, documents, approvals, comments |
| GET | `/api/claims/{id}/audit` | audit trail, newest first |
| POST | `/api/claims/{id}/reprocess` | body `{from_stage}` |
| PATCH | `/api/claims/{id}/fields` | body `{fields: {"policy.policy_number": "POL-1"}, note}` → writes a NEW extraction version with `method="human"`, `corrected_by=actor`, `confidence=1.0`; re-runs validation |
| POST | `/api/claims/{id}/approve` | body `{gate, note}` |
| POST | `/api/claims/{id}/reject` | body `{gate, reason}` |
| POST | `/api/claims/{id}/comment` | body `{body}` |
| GET | `/api/claims/exceptions` | filter `status=open\|resolved` |
| POST | `/api/claims/exceptions/{eid}/retry` | re-runs from the failing stage |
| GET | `/api/claims/stats` | counters for the dashboard |
| GET | `/api/claims/schema` | JSON Schema for the extraction model |

Route ordering matters: `/api/claims/exceptions`, `/api/claims/stats` and
`/api/claims/schema` MUST be registered **before** `/api/claims/{claim_id}` or FastAPI
will match them as an id.

Errors: unknown claim → 404. Commit without approval → 409 with detail
`"claim requires human approval before writing to downstream systems"`.

---

## 12. Settings (`codeforge/config.py`)

Added to `Settings`, all with safe defaults so nothing new is required to boot:

```
claims_document_ai: str = "local"
claims_confidence_threshold: float = 0.75
claims_auto_approve_threshold: float = 0.95
claims_retry_attempts: int = 3
claims_retry_base_s: float = 1.0
claims_duplicate_window_days: int = 30
claims_azure_endpoint / claims_azure_key       (secret)
claims_google_processor / claims_google_key    (secret)
claims_policy_api_url / claims_policy_api_token (secret)
claims_pii_redaction: bool = True
```

Secret-named fields must be added to `SECRET_FIELDS` so they redact in `/api/settings`.

---

## 13. Mock LLM support

`MockProvider.complete` in `codeforge/llm/providers.py` gains deterministic branches for
`TASK:claims_extract`, `TASK:claims_verify`, `TASK:claims_validate`, `TASK:claims_classify`,
returning schema-valid JSON derived from the user text (regex-scrape a policy number,
a date, an amount from the prompt so the mock output actually tracks its input). This keeps
the whole module runnable and testable with zero keys and zero network, consistent with the
rest of CodeForge.

---

## 14. Security and PII

- `security.redact_pii(text)` — masks emails, phone numbers, SSN-like patterns, and card
  numbers. Applied to audit `detail` blobs and to any log line, gated on
  `settings.claims_pii_redaction`.
- Document bytes are never written to the audit trail; only doc ids and hashes.
- Existing RBAC applies unchanged: GET requires `viewer`, mutations require `operator`.
  Approvals additionally record the acting identity from `request.state.actor`.

---

## 15. Test suite ownership (tester agent)

The tester agent owns `tests/` exclusively and must not edit `codeforge/`. Files:

```
tests/conftest_claims.py        shared claims fixtures (imported by the test modules)
tests/test_claims_schemas.py
tests/test_claims_documents.py
tests/test_claims_extraction.py
tests/test_claims_validation.py
tests/test_claims_classification.py
tests/test_claims_pipeline.py
tests/test_claims_api.py
tests/test_claims_security_audit.py
tests/fixtures/claims/*.json    seed policies, sample submissions
```

Required coverage, at minimum:

- every validation rule fires on a crafted bad input and stays silent on a good one
- confidence clamping, merge precedence, conflict detection
- review-level escalation overrides beat the model's own answer in each escalation branch
- `commit` without an approval raises / returns 409 — assert this from both the service
  layer and the HTTP layer
- a reviewer correction creates a new extraction version and leaves version 1 intact
- each exception code is reachable: force OCR failure, LLM failure, timeout, rate limit,
  schema failure, enrichment failure
- ZIP expansion rejects path traversal and respects the depth limit
- audit rows exist for every stage of a successful run, and carry prompt_version + model
- API: list filters, 404s, route-ordering (`/api/claims/stats` is not read as an id)
- PII redaction masks an email in an audit detail blob

Tests must run offline with `llm_provider="mock"` and complete quickly — no sleeps beyond
the retry base override.

---

## Contract amendments

_(append here: date, who, what changed, why)_
