"""The claims REST surface: intake, listing and filters, detail, corrections,
approvals, exceptions, and route ordering.

Contract section 11. Two things get the sharpest tests: the 409 on commit
without an approval (the HTTP half of the section 10 invariant), and route
ordering — `/api/claims/stats` swallowed by `/api/claims/{claim_id}` is the
classic FastAPI registration bug and it fails silently as a 404 or, worse, as a
successful lookup of a claim called "stats".
"""

from __future__ import annotations

import pytest

from conftest_claims import (api_payload, claim_of, claims_client,  # noqa: F401
                            claims_container, claims_settings, clean_submission_data,
                            extraction_rows, insert_approval, messy_submission_data,
                            submit)

COMMIT_409_DETAIL = "claim requires human approval before writing to downstream systems"


def extraction_of(detail: dict) -> dict:
    """The extraction's section map out of a detail body.

    The contract says the detail carries the "latest extraction" without saying
    whether the version metadata wraps the sections or sits beside them.
    """
    extraction = detail["extraction"]
    assert extraction, "the detail must carry the latest extraction"
    return extraction.get("payload", extraction)


# ---------------- intake -------------------------------------------------------

def test_post_claim_returns_201_with_the_claim(claims_client, clean_submission_data):
    resp = claims_client.post("/api/claims", json=api_payload(clean_submission_data),
                              params={"sync": "true"})
    assert resp.status_code == 201, resp.text
    body = claim_of(resp.json())
    assert body["id"]
    assert body["channel"] == "email"
    assert body["external_id"] == "EML-1001"
    assert body["status"] in {"received", "processing", "needs_review",
                              "pending_approval", "approved", "rejected",
                              "exception", "completed"}
    assert body["review_level"] in {"auto", "standard", "senior", "specialist"}


def test_sync_processing_completes_before_the_response(claims_client,
                                                       clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    detail = claims_client.get(f"/api/claims/{claim['id']}").json()
    assert detail["extraction"], "?sync=true must finish processing inline"


def test_post_claim_rejects_an_unknown_channel(claims_client, clean_submission_data):
    payload = api_payload(clean_submission_data) | {"channel": "carrier_pigeon"}
    assert claims_client.post("/api/claims", json=payload).status_code == 422


def test_upload_route_accepts_multipart(claims_client):
    files = [("files", ("acord.txt", b"Policy Number: POL-000123\n", "text/plain"))]
    resp = claims_client.post("/api/claims/upload", files=files,
                              data={"channel": "upload"}, params={"sync": "true"})
    assert resp.status_code in (200, 201), resp.text
    assert claim_of(resp.json())["id"]


def test_base64_documents_are_decoded(claims_client, claims_container,
                                      clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    rows = claims_container.db.query(
        "SELECT * FROM claim_documents WHERE claim_id = ?", (claim["id"],))
    assert rows, "the posted document must be stored"
    assert "POL-000123" in (dict(rows[0])["text"] or "")


# ---------------- listing + filters -------------------------------------------

def test_list_claims_returns_what_was_created(claims_client, clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    listed = claims_client.get("/api/claims").json()
    rows = listed["items"] if isinstance(listed, dict) else listed
    assert any(r["id"] == claim["id"] for r in rows)


def _rows(response):
    body = response.json()
    return body["items"] if isinstance(body, dict) else body


def test_status_filter(claims_client, clean_submission_data, messy_submission_data):
    submit(claims_client, clean_submission_data)
    messy = submit(claims_client, messy_submission_data)
    status = claims_client.get(f"/api/claims/{messy['id']}").json()["claim"]["status"]
    rows = _rows(claims_client.get("/api/claims", params={"status": status}))
    assert rows
    assert {r["status"] for r in rows} == {status}


def test_review_level_and_queue_filters(claims_client, messy_submission_data):
    claim = submit(claims_client, messy_submission_data)
    detail = claims_client.get(f"/api/claims/{claim['id']}").json()["claim"]

    rows = _rows(claims_client.get("/api/claims",
                                   params={"review_level": detail["review_level"]}))
    assert {r["review_level"] for r in rows} == {detail["review_level"]}

    rows = _rows(claims_client.get("/api/claims", params={"queue": detail["queue"]}))
    assert rows and {r["queue"] for r in rows} == {detail["queue"]}


def test_filters_that_match_nothing_return_an_empty_list(claims_client,
                                                         clean_submission_data):
    submit(claims_client, clean_submission_data)
    assert _rows(claims_client.get("/api/claims", params={"status": "rejected"})) == []
    assert _rows(claims_client.get("/api/claims",
                                   params={"queue": "no-such-queue"})) == []


def test_text_search_filter(claims_client, clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    rows = _rows(claims_client.get("/api/claims", params={"q": "POL-000123"}))
    assert any(r["id"] == claim["id"] for r in rows)
    assert _rows(claims_client.get("/api/claims", params={"q": "zzzz-no-match"})) == []


def test_limit_and_offset(claims_client, clean_submission_data, messy_submission_data):
    submit(claims_client, clean_submission_data)
    submit(claims_client, messy_submission_data)
    first = _rows(claims_client.get("/api/claims", params={"limit": 1}))
    assert len(first) == 1
    second = _rows(claims_client.get("/api/claims", params={"limit": 1, "offset": 1}))
    assert len(second) == 1
    assert first[0]["id"] != second[0]["id"]


# ---------------- detail -------------------------------------------------------

def test_detail_carries_every_documented_section(claims_client, clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    body = claims_client.get(f"/api/claims/{claim['id']}").json()
    for key in ("claim", "extraction", "issues", "classification", "documents",
                "approvals", "comments"):
        assert key in body, f"detail is missing '{key}' (contract section 11)"
    assert body["claim"]["id"] == claim["id"]
    assert isinstance(body["issues"], list)
    assert isinstance(body["documents"], list)
    assert isinstance(body["approvals"], list)
    assert isinstance(body["comments"], list)


def test_unknown_claim_is_404(claims_client):
    assert claims_client.get("/api/claims/does-not-exist").status_code == 404
    assert claims_client.get("/api/claims/does-not-exist/audit").status_code == 404
    assert claims_client.post("/api/claims/does-not-exist/comment",
                              json={"body": "hi"}).status_code == 404
    assert claims_client.post("/api/claims/does-not-exist/approve",
                              json={"gate": "record_creation"}).status_code == 404
    assert claims_client.patch("/api/claims/does-not-exist/fields",
                               json={"fields": {}}).status_code == 404


def test_audit_trail_is_newest_first(claims_client, clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    rows = claims_client.get(f"/api/claims/{claim['id']}/audit").json()
    rows = rows["items"] if isinstance(rows, dict) else rows
    assert rows
    stamps = [r["created_at"] for r in rows]
    assert stamps == sorted(stamps, reverse=True), "audit trail must be newest first"
    assert {"stage", "action", "actor"} <= set(rows[0])


# ---------------- route ordering ----------------------------------------------

STATIC_PATHS = ["/api/claims/stats", "/api/claims/schema", "/api/claims/exceptions"]


@pytest.mark.parametrize("path", STATIC_PATHS)
def test_static_subpaths_are_not_matched_as_a_claim_id(claims_client, path):
    """Contract section 11: these MUST be registered before
    `/api/claims/{claim_id}` or FastAPI matches them as an id."""
    resp = claims_client.get(path)
    assert resp.status_code == 200, (
        f"{path} returned {resp.status_code} — it is being swallowed by "
        "/api/claims/{claim_id}")
    body = resp.json()
    if isinstance(body, dict):
        assert "claim" not in body, f"{path} was resolved as a claim detail"


@pytest.mark.parametrize("path", STATIC_PATHS)
def test_static_subpaths_are_registered_before_the_id_route(claims_container, path):
    from codeforge.api.app import create_app
    app = create_app(claims_container)
    paths = [getattr(r, "path", "") for r in app.routes]
    assert path in paths, f"{path} is not registered"
    id_routes = [i for i, p in enumerate(paths)
                 if p.startswith("/api/claims/{") and p.count("/") == 3]
    assert id_routes, "/api/claims/{claim_id} is not registered"
    assert paths.index(path) < min(id_routes), (
        f"{path} is registered AFTER /api/claims/{{claim_id}} — it will be matched "
        "as an id")


def test_stats_returns_counters(claims_client, clean_submission_data):
    submit(claims_client, clean_submission_data)
    stats = claims_client.get("/api/claims/stats").json()
    assert isinstance(stats, dict) and stats
    numeric = [v for v in stats.values() if isinstance(v, (int, float))]
    nested = [v for v in stats.values() if isinstance(v, dict)]
    assert numeric or nested, f"stats carries no counters: {stats}"


def test_schema_route_serves_the_extraction_json_schema(claims_client):
    from codeforge.claims.schemas import claim_json_schema
    body = claims_client.get("/api/claims/schema").json()
    assert body == claim_json_schema()


def test_exceptions_route_filters_by_status(claims_client):
    assert claims_client.get("/api/claims/exceptions",
                             params={"status": "open"}).status_code == 200
    assert claims_client.get("/api/claims/exceptions",
                             params={"status": "resolved"}).status_code == 200


# ---------------- reviewer corrections (the rollback property) ----------------

def test_field_correction_creates_a_new_version_and_leaves_v1_intact(
        claims_client, claims_container, clean_submission_data):
    """Contract section 11: PATCH /fields "writes a NEW extraction version with
    method="human", corrected_by=actor, confidence=1.0"; section 9: versions are
    append-only, and that is the rollback mechanism."""
    claim = submit(claims_client, clean_submission_data)
    before = extraction_rows(claims_container, claim["id"])
    assert before and before[0]["version"] == 1
    v1_payload = before[0]["payload"]
    v1_created = before[0]["created_at"]

    resp = claims_client.patch(
        f"/api/claims/{claim['id']}/fields",
        json={"fields": {"policy.policy_number": "POL-000777"},
              "note": "read the fax again"})
    assert resp.status_code == 200, resp.text

    after = extraction_rows(claims_container, claim["id"])
    assert len(after) == len(before) + 1, "a correction must append a version"
    assert max(r["version"] for r in after) == max(r["version"] for r in before) + 1

    v1 = next(r for r in after if r["version"] == 1)
    assert v1["payload"] == v1_payload, "version 1 was rewritten — rollback is gone"
    assert v1["created_at"] == v1_created

    detail = claims_client.get(f"/api/claims/{claim['id']}").json()
    corrected = extraction_of(detail)["policy"]["policy_number"]
    assert corrected["value"] == "POL-000777"
    assert corrected["method"] == "human"
    assert corrected["confidence"] == 1.0
    assert corrected["corrected_by"], "the correcting actor must be recorded"


def test_field_correction_reruns_validation(claims_client, claims_container,
                                            clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    resp = claims_client.patch(
        f"/api/claims/{claim['id']}/fields",
        json={"fields": {"policy.policy_number": "NOT_A_POLICY"}, "note": "typo"})
    assert resp.status_code == 200, resp.text
    detail = claims_client.get(f"/api/claims/{claim['id']}").json()
    codes = {i["code"] for i in detail["issues"]}
    assert "INVALID_POLICY_NUMBER" in codes, (
        "a correction must re-run validation against the corrected value")


def test_two_corrections_produce_three_versions(claims_client, claims_container,
                                                clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    for value in ("POL-000777", "POL-000123"):
        assert claims_client.patch(
            f"/api/claims/{claim['id']}/fields",
            json={"fields": {"policy.policy_number": value}}).status_code == 200
    versions = [r["version"] for r in extraction_rows(claims_container, claim["id"])]
    assert versions == [1, 2, 3], versions


# ---------------- approvals, rejections, comments -----------------------------

def test_approve_records_an_approval(claims_client, claims_container,
                                     clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    resp = claims_client.post(f"/api/claims/{claim['id']}/approve",
                              json={"gate": "record_creation", "note": "verified"})
    assert resp.status_code in (200, 201), resp.text

    rows = [dict(r) for r in claims_container.db.query(
        "SELECT * FROM claim_approvals WHERE claim_id = ?", (claim["id"],))]
    assert rows, "approve must persist a claim_approvals row"
    assert rows[-1]["gate"] == "record_creation"
    assert rows[-1]["status"] == "approved"
    assert rows[-1]["actor"], "the approval must record who made it"
    assert rows[-1]["decided_at"]


def test_reject_records_a_rejection(claims_client, claims_container,
                                    clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    resp = claims_client.post(f"/api/claims/{claim['id']}/reject",
                              json={"gate": "record_creation",
                                    "reason": "policy number does not match the fax"})
    assert resp.status_code in (200, 201), resp.text
    rows = [dict(r) for r in claims_container.db.query(
        "SELECT * FROM claim_approvals WHERE claim_id = ?", (claim["id"],))]
    assert rows and rows[-1]["status"] == "rejected"


def test_comment_round_trip(claims_client, clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    resp = claims_client.post(f"/api/claims/{claim['id']}/comment",
                              json={"body": "called the insured, awaiting the estimate"})
    assert resp.status_code in (200, 201), resp.text
    detail = claims_client.get(f"/api/claims/{claim['id']}").json()
    assert any("awaiting the estimate" in c["body"] for c in detail["comments"])


# ---------------- commit over HTTP: 409 without an approval -------------------

def _commit_paths(container) -> list[str]:
    from codeforge.api.app import create_app
    app = create_app(container)
    return [getattr(r, "path", "") for r in app.routes
            if getattr(r, "path", "").startswith("/api/claims/")
            and getattr(r, "path", "").endswith("/commit")]


def test_a_commit_route_exists(claims_container):
    """Contract section 11 specifies the 409 for "commit without approval", which
    presupposes a route that attempts the commit."""
    paths = _commit_paths(claims_container)
    assert paths, ("no /api/claims/{id}/commit route is registered, so the "
                   "documented 409 (contract section 11) is unreachable over HTTP")


def test_commit_without_an_approval_is_409(claims_client, clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    resp = claims_client.post(f"/api/claims/{claim['id']}/commit", json={})
    assert resp.status_code == 409, (
        f"expected 409, got {resp.status_code}: {resp.text[:300]}")
    assert resp.json()["detail"] == COMMIT_409_DETAIL


def test_commit_succeeds_after_approval_over_http(claims_client, claims_container,
                                                  clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    assert claims_client.post(f"/api/claims/{claim['id']}/commit",
                              json={}).status_code == 409

    approve = claims_client.post(f"/api/claims/{claim['id']}/approve",
                                 json={"gate": "record_creation", "note": "ok"})
    assert approve.status_code in (200, 201), approve.text

    resp = claims_client.post(f"/api/claims/{claim['id']}/commit", json={})
    assert resp.status_code in (200, 201), resp.text
    detail = claims_client.get(f"/api/claims/{claim['id']}").json()
    assert detail["claim"]["status"] == "completed"


def test_commit_on_an_unknown_claim_is_404(claims_client):
    assert claims_client.post("/api/claims/nope/commit", json={}).status_code == 404


# ---------------- reprocess + exception retry ---------------------------------

def test_reprocess_accepts_a_from_stage(claims_client, claims_container,
                                        clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    before = len(claims_container.db.query(
        "SELECT 1 FROM claim_audit WHERE claim_id = ?", (claim["id"],)))
    resp = claims_client.post(f"/api/claims/{claim['id']}/reprocess",
                              json={"from_stage": "validate"})
    assert resp.status_code in (200, 202), resp.text
    after = len(claims_container.db.query(
        "SELECT 1 FROM claim_audit WHERE claim_id = ?", (claim["id"],)))
    assert after > before, "reprocess must actually run stages"


def test_exception_retry_reruns_from_the_failing_stage(claims_client, claims_container,
                                                       clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    claims_container.db.execute(
        "INSERT INTO claim_exceptions (id, claim_id, code, stage, message, detail, "
        "attempts, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("exc-test-1", claim["id"], "LLM_FAILURE", "extract", "provider was down",
         "{}", 3, "open", 1.0))

    listed = claims_client.get("/api/claims/exceptions", params={"status": "open"}).json()
    rows = listed["items"] if isinstance(listed, dict) else listed
    assert any(r["id"] == "exc-test-1" for r in rows)

    resp = claims_client.post("/api/claims/exceptions/exc-test-1/retry")
    assert resp.status_code in (200, 202), resp.text
    row = dict(claims_container.db.query_one(
        "SELECT * FROM claim_exceptions WHERE id = ?", ("exc-test-1",)))
    assert row["status"] == "resolved", "a successful retry must resolve the exception"


def test_exception_retry_on_an_unknown_id_is_404(claims_client):
    assert claims_client.post("/api/claims/exceptions/nope/retry").status_code == 404
