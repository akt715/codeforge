"""Pipeline orchestration: staged audit, exception capture and mapping, retries,
events, append-only extraction versions — and the commit invariant.

Contract section 10. `test_commit_*` below is the single most important group in
the whole suite: a claims system that can write to a downstream policy
administration system without a recorded human decision is the failure that
ends up in a regulator's letter, not in a bug tracker.
"""

from __future__ import annotations

import time

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from codeforge.claims import enrichment as claims_enrichment
from codeforge.llm.base import LLMError

from conftest_claims import (STAGES, audit_rows, claim_row, claims_client,  # noqa: F401
                            claims_container, claims_pipeline, claims_service,
                            claims_settings, claims_store, clean_submission_data,
                            exception_rows, extraction_rows, insert_approval,
                            issue_rows, messy_submission_data, submit)

# `ApprovalRequired` is raised by pipeline.commit (contract section 10).
try:
    from codeforge.claims import ApprovalRequired
except ImportError:                                    # pragma: no cover
    from codeforge.claims.pipeline import ApprovalRequired

try:
    from codeforge.claims import EnrichmentError
except ImportError:                                    # pragma: no cover
    from codeforge.claims.enrichment import EnrichmentError


# ---------------- helpers -----------------------------------------------------

class _Probe(BaseModel):
    number: int


def pydantic_error() -> ValidationError:
    try:
        _Probe(number="not a number")
    except ValidationError as exc:
        return exc
    raise AssertionError("unreachable")                 # pragma: no cover


def rate_limit_error() -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://policy.example.com/v1/policies")
    return httpx.HTTPStatusError("429 Too Many Requests", request=request,
                                 response=httpx.Response(429, request=request))


def enrichment_error(code: str, message: str = "downstream refused") -> Exception:
    """`EnrichmentError` carrying a code — the constructor shape is not pinned by
    the contract, so accept any of the reasonable spellings."""
    for build in (lambda: EnrichmentError(message, code=code),
                  lambda: EnrichmentError(code=code, message=message),
                  lambda: EnrichmentError(code)):
        try:
            exc = build()
        except TypeError:
            continue
        if getattr(exc, "code", None) != code:
            exc.code = code
        return exc
    exc = EnrichmentError(message)                       # pragma: no cover
    exc.code = code
    return exc


def collaborator(pipeline, *names):
    for name in names:
        target = getattr(pipeline, name, None)
        if target is not None:
            return name, target
    pytest.fail(f"ClaimsPipeline must expose one of {names} "
                "(contract section 10 names the constructor arguments)")


class Raiser:
    """Callable that raises `exc` for the first `times` calls, then delegates."""

    def __init__(self, exc, inner=None, times: int = 10 ** 6):
        self.exc = exc
        self.inner = inner
        self.times = times
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls <= self.times:
            raise self.exc
        return self.inner(*args, **kwargs)


def break_stage(pipeline, attr_names, method: str, exc, times: int = 10 ** 6) -> Raiser:
    name, target = collaborator(pipeline, *attr_names)
    inner = getattr(target, method)
    raiser = Raiser(exc, inner=inner, times=times)
    setattr(target, method, raiser)
    return raiser


@pytest.fixture
def processed_claim(claims_client, clean_submission_data) -> dict:
    """A clean submission taken all the way through `process` synchronously."""
    return submit(claims_client, clean_submission_data)


# ---------------- happy-path audit trail --------------------------------------

def test_every_stage_writes_an_audit_row(claims_container, processed_claim):
    rows = audit_rows(claims_container, processed_claim["id"])
    assert rows, "a processed claim must leave an audit trail"
    seen = {r["stage"] for r in rows}
    # `commit` only runs after a human approval, so it is excluded here and
    # asserted separately in test_commit_succeeds_once_an_approval_exists.
    expected = set(STAGES) - {"commit"}
    missing = expected - seen
    assert not missing, f"no claim_audit row for stage(s): {sorted(missing)}"
    unknown = seen - set(STAGES)
    assert not unknown, f"audit rows use stage names outside the contract: {sorted(unknown)}"


def test_audit_rows_are_ordered_and_timed(claims_container, processed_claim):
    rows = audit_rows(claims_container, processed_claim["id"])
    positions = {}
    for row in rows:
        positions.setdefault(row["stage"], STAGES.index(row["stage"]))
    ordered = [positions[s] for s in
               [r["stage"] for r in rows if r["stage"] in positions]]
    assert ordered == sorted(ordered), (
        f"audit rows are out of pipeline order: {[r['stage'] for r in rows]}")
    for row in rows:
        assert row["duration_ms"] is not None
        assert row["created_at"] > 0
        assert row["action"]


def test_llm_stages_record_prompt_version_and_model(claims_container, processed_claim):
    """Contract section 6: "They are stored on every extraction and audit row"."""
    rows = audit_rows(claims_container, processed_claim["id"])
    llm_rows = [r for r in rows if r["stage"] in ("extract", "self_validate", "classify")]
    assert llm_rows, "the LLM-backed stages must be audited"
    for row in llm_rows:
        assert row["prompt_version"], f"{row['stage']} audit row has no prompt_version"
        assert row["model"], f"{row['stage']} audit row has no model"
        assert row["prompt_version"].startswith("claims_"), row["prompt_version"]


def test_extraction_row_records_prompt_version_and_model(claims_container,
                                                         processed_claim):
    rows = extraction_rows(claims_container, processed_claim["id"])
    assert rows, "processing must persist an extraction"
    assert rows[0]["version"] == 1
    assert rows[0]["prompt_version"]
    assert rows[0]["model"]
    assert rows[0]["payload"]


def test_claim_row_is_denormalised_for_the_dashboard(claims_container,
                                                     processed_claim):
    row = claim_row(claims_container, processed_claim["id"])
    assert row["status"] in {"received", "processing", "needs_review",
                             "pending_approval", "approved", "rejected",
                             "exception", "completed"}
    assert row["channel"] == "email"
    assert row["external_id"] == "EML-1001"
    assert row["created_at"] and row["updated_at"]
    assert row["review_level"] in {"auto", "standard", "senior", "specialist"}


def test_documents_are_persisted(claims_container, processed_claim):
    rows = claims_container.db.query(
        "SELECT * FROM claim_documents WHERE claim_id = ?", (processed_claim["id"],))
    assert rows, "the OCR stage must persist its ExtractedDocuments"
    assert dict(rows[0])["engine"] == "local"


# ---------------- events -------------------------------------------------------

def test_pipeline_publishes_claim_events(claims_container, processed_claim):
    topics = {e["topic"] for e in claims_container.bus.recent(topic_prefix="claim.",
                                                              limit=500)}
    assert "claim.received" in topics
    assert "claim.stage" in topics
    assert topics & {"claim.needs_review", "claim.approved"}, (
        f"the run must announce its outcome; saw {sorted(topics)}")
    assert topics <= {"claim.received", "claim.stage", "claim.needs_review",
                      "claim.exception", "claim.approved", "claim.rejected",
                      "claim.committed"}


# ---------------- routing outcome ---------------------------------------------

def test_a_claim_needing_review_lands_in_pending_approval(claims_client,
                                                          claims_container,
                                                          messy_submission_data):
    """Contract section 10: after `route`, anything that is not `auto` — or that
    has any error/blocker — is `pending_approval`."""
    claim = submit(claims_client, messy_submission_data)
    row = claim_row(claims_container, claim["id"])
    assert row["status"] in ("pending_approval", "needs_review", "exception"), row["status"]
    assert row["status"] != "approved"
    assert row["review_level"] != "auto"


# ---------------- exception capture + code mapping ----------------------------

EXTRACT_CASES = [
    (TimeoutError("stage timed out"), "TIMEOUT"),
    (LLMError("provider is down"), "LLM_FAILURE"),
    (rate_limit_error(), "RATE_LIMIT"),
    (pydantic_error(), "SCHEMA_VALIDATION"),
]


@pytest.mark.parametrize("exc,expected", EXTRACT_CASES,
                         ids=[c[1] for c in EXTRACT_CASES])
def test_exception_codes_are_mapped_from_the_raised_type(claims_container,
                                                         processed_claim, exc, expected):
    """Contract section 10: TimeoutError -> TIMEOUT; HTTP 429 -> RATE_LIMIT;
    LLMError -> LLM_FAILURE; pydantic ValidationError -> SCHEMA_VALIDATION."""
    pipeline = claims_pipeline(claims_container)
    break_stage(pipeline, ("extractor",), "extract", exc)

    claims_container.db.execute("DELETE FROM claim_exceptions WHERE claim_id = ?",
                                (processed_claim["id"],))
    try:
        pipeline.process(processed_claim["id"])
    except Exception:                                   # pragma: no cover
        pytest.fail("a stage failure must be captured as a claim_exceptions row, "
                    "not propagated out of process()")

    rows = exception_rows(claims_container, processed_claim["id"])
    assert rows, "the failing stage must open a claim_exceptions row"
    assert rows[-1]["code"] == expected, (
        f"expected {expected}, got {rows[-1]['code']}")
    assert rows[-1]["stage"] == "extract"
    assert claim_row(claims_container, processed_claim["id"])["status"] == "exception"


def test_ocr_failure_is_reachable(claims_container, processed_claim):
    pipeline = claims_pipeline(claims_container)
    break_stage(pipeline, ("doc_ai", "document_ai", "documents"), "analyze",
                RuntimeError("the OCR engine segfaulted"))
    claims_container.db.execute("DELETE FROM claim_exceptions WHERE claim_id = ?",
                                (processed_claim["id"],))
    pipeline.process(processed_claim["id"])
    rows = exception_rows(claims_container, processed_claim["id"])
    assert rows and rows[-1]["code"] == "OCR_FAILURE"
    assert rows[-1]["stage"] == "ocr"


@pytest.mark.parametrize("code", ["ENRICHMENT_FAILURE", "API_FAILURE"])
def test_enrichment_error_keeps_its_own_code(claims_container, processed_claim, code):
    """Contract section 10: "EnrichmentError -> its own code"."""
    pipeline = claims_pipeline(claims_container)
    name, target = collaborator(pipeline, "enrichment", "enrich", "systems")

    class Exploding:
        def __getattr__(self, item):
            def boom(*args, **kwargs):
                raise enrichment_error(code)
            return boom

    setattr(pipeline, name, Exploding())
    claims_container.db.execute("DELETE FROM claim_exceptions WHERE claim_id = ?",
                                (processed_claim["id"],))
    pipeline.process(processed_claim["id"], from_stage="enrich")
    rows = exception_rows(claims_container, processed_claim["id"])
    assert rows, "an enrichment failure must open an exception row"
    assert rows[-1]["code"] == code


def test_unmapped_error_becomes_unknown(claims_container, processed_claim):
    pipeline = claims_pipeline(claims_container)
    break_stage(pipeline, ("classifier",), "classify",
                ZeroDivisionError("something nobody anticipated"))
    claims_container.db.execute("DELETE FROM claim_exceptions WHERE claim_id = ?",
                                (processed_claim["id"],))
    pipeline.process(processed_claim["id"])
    rows = exception_rows(claims_container, processed_claim["id"])
    assert rows and rows[-1]["code"] == "UNKNOWN"


def test_exception_row_carries_stage_message_and_status(claims_container,
                                                        processed_claim):
    pipeline = claims_pipeline(claims_container)
    break_stage(pipeline, ("extractor",), "extract", LLMError("provider is down"))
    pipeline.process(processed_claim["id"])
    row = exception_rows(claims_container, processed_claim["id"])[-1]
    assert row["stage"] == "extract"
    assert row["message"]
    assert row["status"] == "open"
    assert row["created_at"] > 0
    assert row["resolved_at"] in (None, 0)


def test_a_failed_stage_still_writes_its_audit_row(claims_container, processed_claim):
    """Contract section 10: `_stage` "writes a claim_audit row on both success and
    failure"."""
    pipeline = claims_pipeline(claims_container)
    before = len([r for r in audit_rows(claims_container, processed_claim["id"])
                  if r["stage"] == "extract"])
    break_stage(pipeline, ("extractor",), "extract", LLMError("down"))
    pipeline.process(processed_claim["id"])
    after = [r for r in audit_rows(claims_container, processed_claim["id"])
             if r["stage"] == "extract"]
    assert len(after) > before, "the failing stage must still be audited"


def test_exception_publishes_claim_exception_event(claims_container, processed_claim):
    pipeline = claims_pipeline(claims_container)
    break_stage(pipeline, ("extractor",), "extract", LLMError("down"))
    pipeline.process(processed_claim["id"])
    topics = {e["topic"] for e in claims_container.bus.recent(topic_prefix="claim.",
                                                              limit=500)}
    assert "claim.exception" in topics


# ---------------- retries ------------------------------------------------------

def test_a_retryable_stage_retries_and_recovers(claims_container, processed_claim):
    """`extract` is retryable: two transient failures then success must not open
    an exception (contract section 10)."""
    pipeline = claims_pipeline(claims_container)
    claims_container.db.execute("DELETE FROM claim_exceptions WHERE claim_id = ?",
                                (processed_claim["id"],))
    raiser = break_stage(pipeline, ("extractor",), "extract",
                         LLMError("transient"), times=2)

    started = time.time()
    pipeline.process(processed_claim["id"])
    elapsed = time.time() - started

    assert raiser.calls == 3, f"expected 3 attempts, saw {raiser.calls}"
    assert not exception_rows(claims_container, processed_claim["id"]), (
        "a stage that recovered within its retry budget must not open an exception")
    assert elapsed < 5, (
        f"retry backoff took {elapsed:.1f}s — claims_retry_base_s is not being honoured")


def test_retries_are_exhausted_before_the_exception_is_opened(claims_container,
                                                              processed_claim):
    pipeline = claims_pipeline(claims_container)
    claims_container.db.execute("DELETE FROM claim_exceptions WHERE claim_id = ?",
                                (processed_claim["id"],))
    raiser = break_stage(pipeline, ("extractor",), "extract", LLMError("permanent"))
    pipeline.process(processed_claim["id"])

    assert raiser.calls == 3, f"expected 3 attempts before giving up, saw {raiser.calls}"
    row = exception_rows(claims_container, processed_claim["id"])[-1]
    assert row["attempts"] == 3, f"the exception row must record the attempts: {row}"


def test_a_non_retryable_stage_is_attempted_once(claims_container, processed_claim):
    """`validate` is not in the retryable set (ocr, extract, enrich, classify)."""
    pipeline = claims_pipeline(claims_container)
    raiser = break_stage(pipeline, ("validator",), "validate", RuntimeError("boom"))
    pipeline.process(processed_claim["id"], from_stage="validate")
    assert raiser.calls == 1, (
        f"validate is not retryable but was attempted {raiser.calls} times")


# ---------------- from_stage ---------------------------------------------------

def test_from_stage_skips_the_earlier_stages(claims_container, processed_claim):
    pipeline = claims_pipeline(claims_container)
    raiser = break_stage(pipeline, ("extractor",), "extract",
                         AssertionError("extract must not run"))
    pipeline.process(processed_claim["id"], from_stage="classify")
    assert raiser.calls == 0, "from_stage='classify' must not re-run extract"


def test_from_stage_records_only_the_stages_it_ran(claims_container, processed_claim):
    pipeline = claims_pipeline(claims_container)
    before = len(audit_rows(claims_container, processed_claim["id"]))
    pipeline.process(processed_claim["id"], from_stage="route")
    new = audit_rows(claims_container, processed_claim["id"])[before:]
    stages = {r["stage"] for r in new}
    assert stages, "reprocessing must audit what it ran"
    assert not (stages & {"intake", "ocr", "extract"}), (
        f"from_stage='route' re-ran earlier stages: {sorted(stages)}")


# ---------------- append-only extractions (the rollback mechanism) ------------

def test_extraction_versions_are_append_only(claims_container, processed_claim):
    """Contract section 9: "Extraction versions are append-only — a reviewer
    correction writes a new version, never an UPDATE. This is the rollback
    mechanism"."""
    before = extraction_rows(claims_container, processed_claim["id"])
    assert before and before[0]["version"] == 1
    original = dict(before[0])

    claims_pipeline(claims_container).process(processed_claim["id"], from_stage="extract")

    after = extraction_rows(claims_container, processed_claim["id"])
    v1 = next(r for r in after if r["version"] == 1)
    assert v1["payload"] == original["payload"], "version 1 was mutated in place"
    assert v1["created_at"] == original["created_at"]
    assert v1["prompt_version"] == original["prompt_version"]
    versions = [r["version"] for r in after]
    assert len(versions) == len(set(versions)), f"duplicate versions: {versions}"
    assert versions == sorted(versions)


# ---------------- COMMIT: the invariant ---------------------------------------

def test_commit_without_an_approval_raises(claims_container, processed_claim):
    """Contract section 10: "`commit` never runs without a recorded human
    approval"."""
    pipeline = claims_pipeline(claims_container)
    assert not claims_container.db.query(
        "SELECT 1 FROM claim_approvals WHERE claim_id = ?", (processed_claim["id"],)), (
        "processing must not manufacture its own approval")

    with pytest.raises(ApprovalRequired):
        pipeline.commit(processed_claim["id"], "tester")

    assert claim_row(claims_container, processed_claim["id"])["status"] != "completed"
    committed = [r for r in audit_rows(claims_container, processed_claim["id"])
                 if r["stage"] == "commit" and "fail" not in (r["action"] or "").lower()]
    assert not committed, "commit must not have run"


@pytest.mark.parametrize("gate,status", [
    ("record_creation", "pending"),
    ("record_creation", "rejected"),
    ("escalation", "approved"),          # right decision, wrong gate
    ("data_correction", "approved"),
    ("communication", "approved"),
])
def test_commit_rejects_an_approval_that_is_not_an_approved_record_creation(
        claims_container, processed_claim, gate, status):
    insert_approval(claims_container, processed_claim["id"], gate=gate, status=status)
    with pytest.raises(ApprovalRequired):
        claims_pipeline(claims_container).commit(processed_claim["id"], "tester")


def test_commit_succeeds_once_an_approval_exists(claims_container, processed_claim):
    """The negative case is only half the invariant — an approval a human really
    did record must actually unblock the write."""
    pipeline = claims_pipeline(claims_container)
    with pytest.raises(ApprovalRequired):
        pipeline.commit(processed_claim["id"], "tester")

    insert_approval(claims_container, processed_claim["id"], gate="record_creation",
                    status="approved", actor="reviewer-1")

    result = pipeline.commit(processed_claim["id"], "reviewer-1")
    assert result is not None

    row = claim_row(claims_container, processed_claim["id"])
    assert row["status"] == "completed", f"status after commit: {row['status']}"

    stages = {r["stage"] for r in audit_rows(claims_container, processed_claim["id"])}
    assert "commit" in stages, "the commit must be audited"

    topics = {e["topic"] for e in claims_container.bus.recent(topic_prefix="claim.",
                                                              limit=500)}
    assert "claim.committed" in topics


def test_commit_is_audited_with_the_acting_identity(claims_container, processed_claim):
    insert_approval(claims_container, processed_claim["id"])
    claims_pipeline(claims_container).commit(processed_claim["id"], "reviewer-9")
    commit_rows = [r for r in audit_rows(claims_container, processed_claim["id"])
                   if r["stage"] == "commit"]
    assert commit_rows
    assert any(r["actor"] == "reviewer-9" for r in commit_rows), (
        "the commit audit row must record who authorised it")


def test_commit_on_an_unknown_claim_does_not_write_anything(claims_container):
    pipeline = claims_pipeline(claims_container)
    with pytest.raises((KeyError, ApprovalRequired, ValueError)):
        pipeline.commit("no-such-claim", "tester")


# ---------------- enrichment retry helper -------------------------------------

def test_call_with_retry_raises_api_failure_after_exhausting_attempts():
    """Contract section 5: `call_with_retry(fn, attempts=3)` raises
    `EnrichmentError` carrying `code="API_FAILURE"`."""
    calls = {"n": 0}

    def always_fails():
        calls["n"] += 1
        raise ConnectionError("policy API unreachable")

    with pytest.raises(EnrichmentError) as excinfo:
        claims_enrichment.call_with_retry(always_fails, attempts=3)
    assert getattr(excinfo.value, "code", None) == "API_FAILURE"
    assert calls["n"] == 3


def test_call_with_retry_returns_on_recovery():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("transient")
        return {"policy_number": "POL-000123"}

    assert claims_enrichment.call_with_retry(flaky, attempts=3)["policy_number"] == \
        "POL-000123"
    assert calls["n"] == 3


def test_call_with_retry_passes_a_first_time_result_straight_through():
    assert claims_enrichment.call_with_retry(lambda: 42) == 42


# ---------------- store surface -----------------------------------------------

def test_store_exposes_the_documented_methods(claims_container):
    store = claims_store(claims_container)
    for name in ("create_claim", "get_claim", "list_claims", "save_extraction",
                 "save_issues", "record_audit", "open_exception", "resolve_exception",
                 "search_audit"):
        assert callable(getattr(store, name, None)), (
            f"ClaimStore must expose {name}() (contract section 9)")


def test_claims_tables_and_indexes_exist(claims_container):
    tables = {r["name"] for r in claims_container.db.query(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    expected = {"claims", "claim_documents", "claim_extractions", "claim_issues",
                "claim_classifications", "claim_approvals", "claim_exceptions",
                "claim_audit", "claim_comments"}
    assert expected <= tables, f"missing claims tables: {sorted(expected - tables)}"

    indexed = {(r["tbl_name"]) for r in claims_container.db.query(
        "SELECT tbl_name FROM sqlite_master WHERE type='index'")}
    for table in ("claims", "claim_audit", "claim_exceptions", "claim_issues"):
        assert table in indexed, f"contract section 9 requires an index on {table}"


def test_issues_are_persisted_for_a_messy_claim(claims_client, claims_container,
                                                messy_submission_data):
    claim = submit(claims_client, messy_submission_data)
    rows = issue_rows(claims_container, claim["id"])
    assert rows, "a messy submission must persist its validation issues"
    for row in rows:
        assert row["source"] in ("rule", "lookup", "llm")
        assert row["severity"] in ("info", "warning", "error", "blocker")
        assert row["resolved"] == 0
