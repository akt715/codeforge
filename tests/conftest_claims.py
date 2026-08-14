"""Shared fixtures and doubles for the Insurance Claims Intake suite.

This module is *imported*, not auto-discovered — pytest only auto-loads files
literally named ``conftest.py``. Each ``tests/test_claims_*.py`` pulls the
fixtures it needs into its own namespace::

    from conftest_claims import claims_client, clean_submission   # noqa: F401

The bare module name resolves because ``tests/`` has no ``__init__.py``, so
pytest's default (prepend) import mode puts that directory on ``sys.path``.

Everything here honours the house rules in ``tests/conftest.py``: offline only,
``llm_provider="mock"`` or an explicit fake, sqlite backends, ``tmp_path`` data
dirs, and no sleeps beyond the ``claims_retry_base_s`` override. The autouse
``_no_real_network_calls`` fixture in ``tests/conftest.py`` still applies.

Every name used here comes from ``docs/adr/claims-module-contract.md``. Where
the contract is silent about a constructor or an attribute we build our own
double against the documented ABC, or read the documented SQL tables directly,
rather than guessing at an implementation detail.
"""

from __future__ import annotations

import base64
import io
import json
import time
import uuid
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from codeforge.api.app import create_app
from codeforge.config import Settings
from codeforge.container import Container
from codeforge.llm.base import LLMProvider

from codeforge.claims import enrichment as claims_enrichment
from codeforge.claims.schemas import (ClaimExtraction, ClaimSubmission,
                                      DocumentPage, ExtractedDocument, RawDocument)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "claims"

# The ordered pipeline stages, contract section 2.
STAGES = ["intake", "classify_documents", "ocr", "extract", "self_validate",
          "enrich", "validate", "classify", "route", "gate", "commit"]

# Contract section 2 — every validation issue code.
VALIDATION_CODES = {
    "MISSING_FIELD", "INVALID_DATE", "INVALID_POLICY_NUMBER", "DUPLICATE_CLAIM",
    "CONFLICTING_INFO", "LOW_CONFIDENCE", "MISSING_ATTACHMENT",
    "UNSUPPORTED_DOCUMENT", "EXPIRED_POLICY", "POLICY_NOT_FOUND",
    "COVERAGE_MISMATCH", "FUTURE_INCIDENT_DATE", "INCIDENT_BEFORE_POLICY_START",
    "AMOUNT_EXCEEDS_COVERAGE", "CLAIMANT_MISMATCH", "INVALID_EMAIL",
    "INVALID_PHONE", "MISSING_PAGES",
}

# Contract section 2 — every exception code.
EXCEPTION_CODES = {
    "OCR_FAILURE", "MISSING_PAGES", "API_FAILURE", "LOW_CONFIDENCE",
    "SCHEMA_VALIDATION", "LLM_FAILURE", "TIMEOUT", "RATE_LIMIT",
    "UNSUPPORTED_FORMAT", "ENRICHMENT_FAILURE", "UNKNOWN",
}

# Contract section 7, layer 3: the only codes the LLM layer may introduce.
LLM_ALLOWED_CODES = {"CONFLICTING_INFO", "LOW_CONFIDENCE"}

REQUIRED_FIELDS = ["policy.policy_number", "claim.incident_type",
                   "claim.incident_date", "claimant.name"]


# --------------------------------------------------------------------------
# settings / container / client
# --------------------------------------------------------------------------

@pytest.fixture
def claims_settings(tmp_path: Path) -> Settings:
    """Offline settings with the claims knobs turned down for speed.

    `claims_retry_base_s` is the ONLY thing in this suite allowed to sleep, and
    at 0.01s three retries cost ~30ms.
    """
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        graph_backend="sqlite",
        vector_backend="sqlite",
        embedding_provider="local",
        llm_provider="mock",
        sync_interval_minutes=0,
        claims_document_ai="local",
        claims_retry_base_s=0.01,
        claims_retry_attempts=3,
        claims_confidence_threshold=0.75,
        claims_auto_approve_threshold=0.95,
        claims_duplicate_window_days=30,
        claims_pii_redaction=True,
    )


@pytest.fixture
def claims_container(claims_settings: Settings) -> Container:
    return Container(claims_settings)


@pytest.fixture
def claims_client(claims_container: Container) -> TestClient:
    return TestClient(create_app(claims_container))


def claims_service(container: Container):
    """The ClaimsService facade off the container (contract section 11:
    "ClaimsService facade consumed by API + container")."""
    svc = getattr(container, "claims", None)
    if svc is None:
        pytest.fail("Container must expose the claims facade as `container.claims` "
                    "(contract section 11: ClaimsService is consumed by API + container)")
    return svc


def claims_pipeline(container: Container):
    """The ClaimsPipeline behind the service — where `commit` lives."""
    svc = claims_service(container)
    pipeline = getattr(svc, "pipeline", None) or getattr(container, "claims_pipeline", None)
    if pipeline is None or not hasattr(pipeline, "commit"):
        pytest.fail("the claims service must expose its ClaimsPipeline (contract section 10 "
                    "defines pipeline.commit(claim_id, actor)); looked for "
                    "container.claims.pipeline and container.claims_pipeline")
    return pipeline


def claims_store(container: Container):
    svc = claims_service(container)
    store = getattr(svc, "store", None) or getattr(container, "claim_store", None)
    if store is None:
        pytest.fail("the claims service must expose its ClaimStore (contract section 9)")
    return store


# --------------------------------------------------------------------------
# raw SQL helpers — the claims tables are contract (section 9), so asserting
# against them directly is more faithful than guessing ClaimStore signatures.
# --------------------------------------------------------------------------

def audit_rows(container: Container, claim_id: str) -> list[dict]:
    rows = container.db.query(
        "SELECT * FROM claim_audit WHERE claim_id = ? ORDER BY created_at ASC", (claim_id,))
    return [dict(r) for r in rows]


def exception_rows(container: Container, claim_id: str = "") -> list[dict]:
    if claim_id:
        rows = container.db.query(
            "SELECT * FROM claim_exceptions WHERE claim_id = ? ORDER BY created_at ASC",
            (claim_id,))
    else:
        rows = container.db.query("SELECT * FROM claim_exceptions ORDER BY created_at ASC")
    return [dict(r) for r in rows]


def extraction_rows(container: Container, claim_id: str) -> list[dict]:
    rows = container.db.query(
        "SELECT * FROM claim_extractions WHERE claim_id = ? ORDER BY version ASC", (claim_id,))
    return [dict(r) for r in rows]


def issue_rows(container: Container, claim_id: str) -> list[dict]:
    rows = container.db.query(
        "SELECT * FROM claim_issues WHERE claim_id = ?", (claim_id,))
    return [dict(r) for r in rows]


def claim_row(container: Container, claim_id: str) -> dict:
    row = container.db.query_one("SELECT * FROM claims WHERE id = ?", (claim_id,))
    assert row is not None, f"no claims row for {claim_id}"
    return dict(row)


def insert_approval(container: Container, claim_id: str, *, gate: str = "record_creation",
                    status: str = "approved", actor: str = "reviewer-1",
                    note: str = "looks right") -> str:
    """Write a claim_approvals row directly (contract section 9 defines the table).

    Used to prove the *positive* half of the commit invariant without routing
    through whatever approve() happens to be called.
    """
    approval_id = uuid.uuid4().hex[:12]
    now = time.time()
    container.db.execute(
        "INSERT INTO claim_approvals (id, claim_id, gate, status, actor, note, "
        "requested_at, decided_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (approval_id, claim_id, gate, status, actor, note, now, now))
    return approval_id


# --------------------------------------------------------------------------
# fixture data
# --------------------------------------------------------------------------

def _load(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text())


@pytest.fixture
def seed_policies() -> list[dict]:
    return _load("policies.json")["policies"]


@pytest.fixture
def clean_submission_data() -> dict:
    return _load("submission_clean.json")


@pytest.fixture
def messy_submission_data() -> dict:
    return _load("submission_messy.json")


def build_submission(data: dict) -> ClaimSubmission:
    """A ClaimSubmission from one of the JSON fixtures."""
    return ClaimSubmission(
        channel=data["channel"],
        external_id=data.get("external_id", ""),
        subject=data.get("subject", ""),
        body=data.get("body", ""),
        sender=data.get("sender", ""),
        received_at=time.time(),
        documents=[RawDocument(filename=d["filename"], media_type=d["media_type"],
                               content=d["text"].encode())
                   for d in data.get("documents", [])],
        metadata=data.get("metadata", {}),
    )


def api_payload(data: dict) -> dict:
    """The same fixture shaped for `POST /api/claims` (contract section 11)."""
    return {
        "channel": data["channel"],
        "subject": data.get("subject", ""),
        "body": data.get("body", ""),
        "sender": data.get("sender", ""),
        "external_id": data.get("external_id", ""),
        "documents": [
            {"filename": d["filename"], "media_type": d["media_type"],
             "content_b64": base64.b64encode(d["text"].encode()).decode()}
            for d in data.get("documents", [])],
    }


@pytest.fixture
def clean_submission(clean_submission_data) -> ClaimSubmission:
    return build_submission(clean_submission_data)


@pytest.fixture
def messy_submission(messy_submission_data) -> ClaimSubmission:
    return build_submission(messy_submission_data)


def claim_of(body: dict) -> dict:
    """The claim record out of a response body.

    Contract section 11 says POST /api/claims returns "201 with the claim"
    without saying whether that is the flat claim row or the same detail
    envelope GET /{id} returns; both readings are defensible, so callers that do
    not care go through here. `test_post_claim_response_shape` is the one place
    that looks at the question directly.
    """
    if isinstance(body, dict) and "claim" in body and isinstance(body["claim"], dict):
        return body["claim"]
    return body


def submit(client: TestClient, data: dict, **params) -> dict:
    """POST a fixture submission synchronously and return the created claim."""
    resp = client.post("/api/claims", json=api_payload(data),
                       params={"sync": "true", **params})
    assert resp.status_code == 201, resp.text
    claim = claim_of(resp.json())
    assert claim.get("id"), f"the created claim has no id: {resp.text[:300]}"
    return claim


# --------------------------------------------------------------------------
# document + extraction builders
# --------------------------------------------------------------------------

def make_document(*, doc_id: str = "doc-1", filename: str = "acord.pdf",
                  media_type: str = "application/pdf", doc_type: str = "acord_form",
                  text: str = "Policy Number: POL-000123", pages: list[str] | None = None,
                  confidence: float = 1.0, engine: str = "local",
                  warnings: list[str] | None = None,
                  page_numbers: list[int] | None = None) -> ExtractedDocument:
    """An ExtractedDocument as the DocumentAI layer would emit it."""
    texts = pages if pages is not None else [text]
    numbers = page_numbers or list(range(1, len(texts) + 1))
    return ExtractedDocument(
        doc_id=doc_id, filename=filename, media_type=media_type, doc_type=doc_type,
        page_count=len(texts),
        pages=[DocumentPage(page_no=n, text=t, tables=[])
               for n, t in zip(numbers, texts)],
        full_text="\n".join(texts), confidence=confidence, engine=engine,
        warnings=list(warnings or []),
    )


def field(value, confidence: float = 0.9, method: str = "llm",
          source_doc: str = "doc-1", page: int | None = 1,
          evidence: str = "", corrected_by: str = "") -> dict:
    """A `Field` payload (contract section 3.1)."""
    return {"value": value, "confidence": confidence, "method": method,
            "source_doc": source_doc, "page": page,
            "evidence": evidence or (str(value) if value is not None else ""),
            "corrected_by": corrected_by}


def extraction_payload(**overrides) -> dict:
    """A complete, internally consistent ClaimExtraction payload.

    Keyword overrides are dotted paths onto the field map, e.g.
    ``extraction_payload(**{"claim.incident_date": field("2099-01-01")})``.
    Non-dotted keys set top-level attributes (`overall_confidence`, `model`, ...).
    """
    payload = {
        "policy": {
            "policy_number": field("POL-000123", 0.95),
            "coverage_type": field("auto", 0.9),
            "customer_id": field("CUS-9001", 0.9),
        },
        "claim": {
            "claim_number": field("", 0.9),
            "incident_type": field("collision", 0.92),
            "incident_date": field("2025-03-14", 0.93),
            "loss_location": field("44 Bridge Street, Portland", 0.88),
            "description": field("Vehicle was rear-ended while stationary.", 0.85),
            "estimated_damage": field(4250.0, 0.9),
        },
        "claimant": {
            "name": field("Jordan Reyes", 0.94),
            "address": field("44 Bridge Street, Portland", 0.8),
            "phone": field("555-010-2244", 0.85),
            "email": field("jordan@example.com", 0.9),
        },
        "supporting": {
            "vehicle": None,
            "property_info": None,
            "witnesses": [],
            "attachments": ["doc-1"],
            "medical": None,
        },
        "overall_confidence": 0.92,
        "prompt_version": "claims_extract@v1",
        "model": "mock",
        "extracted_at": time.time(),
    }
    for key, value in overrides.items():
        if "." in key:
            section, name = key.split(".", 1)
            payload[section][name] = value
        else:
            payload[key] = value
    return payload


def make_extraction(**overrides) -> ClaimExtraction:
    return ClaimExtraction.model_validate(extraction_payload(**overrides))


def with_conflicts(extraction: ClaimExtraction, conflicts: list) -> ClaimExtraction:
    """Attach merge conflicts (contract section 6: "the extraction's `conflicts`
    list for validation to raise").

    Note: `conflicts` is described in section 6 but absent from the section 3.3
    field list — this turns that inconsistency into a readable failure instead of
    an AttributeError deep inside a test.
    """
    try:
        extraction.conflicts = conflicts
    except (ValueError, AttributeError) as exc:      # pydantic rejects unknown attrs
        pytest.fail("ClaimExtraction must carry a `conflicts` list (contract section 6, "
                    f"referenced by the CONFLICTING_INFO rule in section 7): {exc}")
    return extraction


@pytest.fixture
def clean_extraction() -> ClaimExtraction:
    return make_extraction()


@pytest.fixture
def clean_documents() -> list[ExtractedDocument]:
    return [make_document(text="Policy Number: POL-000123\nDate of Loss: 2025-03-14\n"
                               "Insured: Jordan Reyes\nEstimated Damage: $4,250.00")]


# --------------------------------------------------------------------------
# enrichment doubles — built against the documented ABCs (contract section 5)
# --------------------------------------------------------------------------

class FakePolicySystem(claims_enrichment.PolicySystem):
    def __init__(self, policies: list[dict] | None = None):
        self.by_number = {p["policy_number"]: p for p in (policies or [])}
        self.calls: list[str] = []

    def lookup_policy(self, policy_number: str):
        self.calls.append(policy_number)
        return self.by_number.get(policy_number)


class FakeCustomerSystem(claims_enrichment.CustomerSystem):
    def __init__(self, customers: list[dict] | None = None):
        self.customers = list(customers or [])

    def lookup_customer(self, customer_id: str = "", email: str = ""):
        for cust in self.customers:
            if (customer_id and cust.get("customer_id") == customer_id) or (
                    email and cust.get("email") == email):
                return cust
        return None


class FakeClaimsSystem(claims_enrichment.ClaimsSystem):
    def __init__(self, duplicates: list[dict] | None = None):
        self.duplicates = list(duplicates or [])
        self.created: list[dict] = []
        self.find_calls: list[tuple] = []

    def find_duplicates(self, policy_number: str, incident_date: str, incident_type: str):
        self.find_calls.append((policy_number, incident_date, incident_type))
        return list(self.duplicates)

    def create_claim(self, payload: dict) -> dict:
        self.created.append(payload)
        return {"id": f"EXT-{len(self.created):04d}", **payload}


class FakeDocumentSystem(claims_enrichment.DocumentSystem):
    def __init__(self):
        self.stored: list[tuple[str, str]] = []

    def store_document(self, claim_id: str, doc) -> str:
        self.stored.append((claim_id, doc.doc_id))
        return f"dms://{claim_id}/{doc.doc_id}"


@pytest.fixture
def policy_system(seed_policies) -> FakePolicySystem:
    return FakePolicySystem(seed_policies)


@pytest.fixture
def claims_system() -> FakeClaimsSystem:
    return FakeClaimsSystem()


# --------------------------------------------------------------------------
# LLM doubles
# --------------------------------------------------------------------------

TASK_MARKERS = {
    "extract": "TASK:claims_extract",
    "verify": "TASK:claims_verify",
    "validate": "TASK:claims_validate",
    "classify": "TASK:claims_classify",
}


def task_of(system: str) -> str:
    """Which claims task a system prompt is asking for, or "" for none."""
    for name, marker in TASK_MARKERS.items():
        if marker in system:
            return name
    return ""


class FakeLLM(LLMProvider):
    """A provider whose reply per claims task is fully under test control.

    Handlers may be a dict/list (returned as JSON), a string (returned raw), or
    a callable ``(system, messages) -> dict | str`` — raise from the callable to
    simulate a provider failure. `complete_json` is inherited from LLMProvider,
    so parsing behaviour matches the real providers exactly.
    """

    name = "fake"

    def __init__(self, **handlers):
        self.handlers = handlers
        self.calls: list[dict] = []

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                 conversation_id: str = "") -> str:
        task = task_of(system)
        user = messages[-1]["content"] if messages else ""
        self.calls.append({"task": task, "system": system, "user": user,
                           "messages": list(messages)})
        handler = self.handlers.get(task, self.handlers.get("default"))
        if handler is None:
            return json.dumps({})
        value = handler(system, messages) if callable(handler) else handler
        return value if isinstance(value, str) else json.dumps(value)

    def calls_for(self, task: str) -> list[dict]:
        return [c for c in self.calls if c["task"] == task]


class RecordingLLM(LLMProvider):
    """Wraps another provider and records every call, changing nothing."""

    name = "recording"

    def __init__(self, inner: LLMProvider):
        self.inner = inner
        self.calls: list[dict] = []

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                 conversation_id: str = "") -> str:
        reply = self.inner.complete(system, messages, max_tokens=max_tokens,
                                    temperature=temperature,
                                    conversation_id=conversation_id)
        self.calls.append({"task": task_of(system), "system": system,
                           "user": messages[-1]["content"] if messages else "",
                           "reply": reply})
        return reply

    def calls_for(self, task: str) -> list[dict]:
        return [c for c in self.calls if c["task"] == task]


_UNSET = object()


def find_field_nodes(payload, name: str) -> list[tuple]:
    """Every node in a model reply that represents the field `name`.

    Returns ``(container, key)`` pairs. `name` may be a dotted path
    ("policy.policy_number") or a leaf name ("policy_number"); both the nested
    layout and a flat dotted-key layout are matched, because contract section 6
    mandates the *content* of the extraction reply without pinning its JSON
    shape. Shape-agnostic on purpose: these tests are about merge precedence and
    confidence arithmetic, not about a key spelling nobody wrote down.
    """
    leaf = name.rsplit(".", 1)[-1]
    found: list[tuple] = []

    def matches(key: str) -> bool:
        return isinstance(key, str) and (key == name or key.rsplit(".", 1)[-1] == leaf)

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if matches(key):
                    found.append((node, key))
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return found


#: leaf name -> the dotted path it lives at (contract section 3.2).
FIELD_PATHS = {
    "policy_number": "policy.policy_number", "coverage_type": "policy.coverage_type",
    "customer_id": "policy.customer_id",
    "claim_number": "claim.claim_number", "incident_type": "claim.incident_type",
    "incident_date": "claim.incident_date", "loss_location": "claim.loss_location",
    "description": "claim.description", "estimated_damage": "claim.estimated_damage",
    "name": "claimant.name", "address": "claimant.address",
    "phone": "claimant.phone", "email": "claimant.email",
}


def _insert_field(payload: dict, name: str) -> tuple:
    """Add a field the model reply did not mention, in whatever layout it uses."""
    dotted = name if "." in name else FIELD_PATHS.get(name, name)
    leaf = dotted.rsplit(".", 1)[-1]
    # a flat dotted map somewhere in the reply (e.g. {"fields": {"policy.x": ...}})
    for holder in [payload, *[v for v in payload.values() if isinstance(v, dict)]]:
        keys = [k for k in holder if isinstance(k, str)]
        if keys and all("." in k for k in keys):
            holder[dotted] = {"value": None, "confidence": 0.0}
            return holder, dotted
    section = dotted.split(".", 1)[0] if "." in dotted else ""
    if section:
        holder = payload.setdefault(section, {})
        if isinstance(holder, dict):
            holder[leaf] = {"value": None, "confidence": 0.0}
            return holder, leaf
    payload[dotted] = {"value": None, "confidence": 0.0}
    return payload, dotted


def patch_field(payload: dict, name: str, *, value=_UNSET, confidence=_UNSET) -> dict:
    """Set a field's value/confidence in a model reply, whatever shape it uses."""
    nodes = find_field_nodes(payload, name) or [_insert_field(payload, name)]
    for container, key in nodes:
        node = container[key]
        if isinstance(node, dict):
            if value is not _UNSET:
                node["value"] = value
            if confidence is not _UNSET:
                node["confidence"] = confidence
        elif value is not _UNSET:
            container[key] = value
    return payload


def set_key(payload: dict, key: str, value) -> dict:
    """Set a plain (non-Field) key anywhere it appears, else at the top level."""
    nodes = find_field_nodes(payload, key)
    if not nodes:
        payload[key] = value
        return payload
    for container, found_key in nodes:
        container[found_key] = value
    return payload


class MockPatchLLM(LLMProvider):
    """The real MockProvider, with per-task hooks over its reply.

    Contract section 13 makes `MockProvider` the reference implementation of the
    claims task replies, so deriving from it keeps these tests honest about the
    *shape* while still letting a test dictate the handful of values it is
    actually asserting on. `patches` maps a task name ("extract", "verify",
    "validate", "classify") to ``callable(payload, system, messages) -> payload``.
    `fail` maps a task to an exception (or a callable taking the 1-based call
    count and returning an exception or None) raised instead of replying.
    """

    name = "mock-patch"

    def __init__(self, settings=None, patches: dict | None = None,
                 fail: dict | None = None, replace: dict | None = None):
        from codeforge.llm.providers import MockProvider
        self.inner = MockProvider(settings)
        self.patches = patches or {}
        self.fail = fail or {}
        self.replace = replace or {}
        self.calls: list[dict] = []

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                 conversation_id: str = "") -> str:
        from codeforge.llm.base import extract_json
        task = task_of(system)
        user = messages[-1]["content"] if messages else ""
        self.calls.append({"task": task, "system": system, "user": user})
        count = len(self.calls_for(task))

        failure = self.fail.get(task)
        if failure is not None:
            exc = failure(count) if callable(failure) else failure
            if exc is not None:
                raise exc

        replacement = self.replace.get(task)
        if replacement is not None:
            value = (replacement(system, messages) if callable(replacement)
                     else replacement)
            return value if isinstance(value, str) else json.dumps(value)

        text = self.inner.complete(system, messages, max_tokens=max_tokens,
                                   temperature=temperature)
        patch = self.patches.get(task)
        if patch is None:
            return text
        try:
            payload = extract_json(text)
        except ValueError:
            return text
        return json.dumps(patch(payload, system, messages))

    def calls_for(self, task: str) -> list[dict]:
        return [c for c in self.calls if c["task"] == task]


def classification_payload(**overrides) -> dict:
    """What a well-behaved model returns for TASK:claims_classify."""
    payload = {
        "claim_type": "auto",
        "severity": "low",
        "urgency": "routine",
        "complexity": "simple",
        "fraud_indicators": [],
        "fraud_score": 0.0,
        "review_level": "auto",
        "queue": "auto-auto",
        "confidence": 0.9,
        "reasoning": "Single-vehicle collision, documentation consistent.",
        "evidence": ["ACORD form matches the narrative"],
    }
    payload.update(overrides)
    return payload


# --------------------------------------------------------------------------
# binary builders — no committed binaries anywhere in this suite
# --------------------------------------------------------------------------

def make_pdf_bytes(pages: list[str]) -> bytes:
    """A minimal but genuinely valid PDF carrying a real text layer.

    Built byte by byte (correct xref table and all) so the suite commits no
    binary fixtures. Callers that need the *reader* side should
    ``pytest.importorskip("pypdf")`` first — see `real_pdf` below.
    """
    objects: list[bytes] = [b"", b""]           # 1 = catalog, 2 = page tree

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_num = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    kids: list[int] = []
    for text in pages:
        escaped = (text.replace("\\", r"\\").replace("(", r"\(")
                   .replace(")", r"\)"))
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1", "replace")
        content_num = add(b"<< /Length %d >>\nstream\n" % len(stream)
                          + stream + b"\nendstream")
        kids.append(add(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
            % (font_num, content_num)))

    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = (b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % k for k in kids)
                  + b"] /Count %d >>" % len(kids))

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % num + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += (b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objects) + 1, xref_at))
    return bytes(out)


@pytest.fixture
def real_pdf() -> bytes:
    """A two-page PDF with extractable text — skipped cleanly without pypdf."""
    pypdf = pytest.importorskip("pypdf", reason="pypdf is needed to read PDFs back")
    data = make_pdf_bytes(["Policy Number POL-000123 Date of Loss 2025-03-14",
                           "Estimated Damage 4250.00 Insured Jordan Reyes"])
    reader = pypdf.PdfReader(io.BytesIO(data))
    assert len(reader.pages) == 2, "the generated PDF is not readable — fix the builder"
    assert "POL-000123" in (reader.pages[0].extract_text() or "")
    return data


def make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


def make_oversized_zip(total_bytes: int = 210 * 1024 * 1024) -> bytes:
    """A zip whose *uncompressed* payload blows past the 200 MB limit while the
    archive itself stays a few hundred kilobytes (zeros deflate to nothing)."""
    buf = io.BytesIO()
    chunk = b"\0" * (4 * 1024 * 1024)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        with zf.open("huge.txt", "w") as handle:
            written = 0
            while written < total_bytes:
                handle.write(chunk)
                written += len(chunk)
    return buf.getvalue()


def raw_doc(filename: str, content: bytes, media_type: str = "") -> RawDocument:
    if not media_type:
        media_type = ("application/zip" if filename.endswith(".zip")
                      else "application/pdf" if filename.endswith(".pdf")
                      else "text/plain")
    return RawDocument(filename=filename, media_type=media_type, content=content)
