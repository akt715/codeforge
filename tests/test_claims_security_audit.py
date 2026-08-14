"""PII redaction, secret handling, RBAC and the audit trail for claims.

Contract sections 12 and 14. Claims payloads are the most personal data this
platform touches — names, addresses, phone numbers, medical providers — and the
audit trail is the one place they would otherwise be copied verbatim and kept
forever.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from codeforge.api.app import create_app
from codeforge.config import SECRET_FIELDS, Settings
from codeforge.container import Container
from codeforge.security import redact_pii

from conftest_claims import (audit_rows, claims_client, claims_container,  # noqa: F401
                            claims_settings, clean_submission_data,
                            messy_submission_data, submit)


# ---------------- redact_pii ---------------------------------------------------

@pytest.mark.parametrize("secret,text", [
    ("jordan@example.com", "Contact the insured at jordan@example.com about the claim."),
    ("555-010-2244", "Reachable on 555-010-2244 during business hours."),
    ("+1 (555) 010-2244", "Call +1 (555) 010-2244 before 5pm."),
    ("123-45-6789", "SSN 123-45-6789 supplied on the form."),
    ("4111111111111111", "Card 4111111111111111 was used for the deductible."),
    ("4111 1111 1111 1111", "Card 4111 1111 1111 1111 on file."),
])
def test_redact_pii_masks_the_documented_patterns(secret, text):
    masked = redact_pii(text)
    assert secret not in masked, f"redact_pii left {secret!r} in {masked!r}"
    assert masked != text


def test_redact_pii_keeps_the_surrounding_text_useful():
    masked = redact_pii("Claim POL-000123 filed by jordan@example.com on 2025-03-14.")
    assert "POL-000123" in masked, "redaction must not eat the policy number"
    assert "2025-03-14" in masked, "redaction must not eat the loss date"
    assert "jordan@example.com" not in masked


def test_redact_pii_is_idempotent():
    once = redact_pii("mail jordan@example.com")
    assert redact_pii(once) == once


def test_redact_pii_handles_empty_and_clean_input():
    assert redact_pii("") == ""
    clean = "Vehicle was rear-ended at a traffic light."
    assert redact_pii(clean) == clean


# ---------------- redaction on the audit trail ---------------------------------

def _audit_blob(container, claim_id: str) -> str:
    return "\n".join(json.dumps(dict(r), default=str)
                     for r in audit_rows(container, claim_id))


def test_audit_detail_blobs_are_redacted(claims_client, claims_container,
                                         clean_submission_data):
    """Contract section 14: redaction is "applied to audit `detail` blobs", gated
    on `settings.claims_pii_redaction` (default True)."""
    assert claims_container.settings.claims_pii_redaction is True
    claim = submit(claims_client, clean_submission_data)
    blob = _audit_blob(claims_container, claim["id"])
    assert blob, "the run must have written audit rows"
    assert "jordan@example.com" not in blob, (
        "an email address reached the claim_audit detail unredacted")
    assert "555-010-2244" not in blob


def test_redaction_can_be_switched_off(tmp_path, clean_submission_data):
    """The gate must be a real gate — otherwise "configurable" is a comment, not
    a behaviour."""
    settings = Settings(_env_file=None, data_dir=tmp_path / "data",
                        graph_backend="sqlite", vector_backend="sqlite",
                        embedding_provider="local", llm_provider="mock",
                        sync_interval_minutes=0, claims_retry_base_s=0.01,
                        claims_pii_redaction=False)
    container = Container(settings)
    client = TestClient(create_app(container))
    claim = submit(client, clean_submission_data)
    blob = _audit_blob(container, claim["id"])
    assert "jordan@example.com" in blob, (
        "with claims_pii_redaction=False the audit detail should carry the raw value; "
        "if this fails, the setting is being ignored")


def test_document_bytes_never_reach_the_audit_trail(claims_client, claims_container,
                                                    clean_submission_data):
    """Contract section 14: "Document bytes are never written to the audit trail;
    only doc ids and hashes"."""
    claim = submit(claims_client, clean_submission_data)
    blob = _audit_blob(claims_container, claim["id"])
    body = clean_submission_data["documents"][0]["text"]
    assert body not in blob, "the raw document text was copied into the audit trail"
    assert "ACORD 1 AUTOMOBILE LOSS NOTICE" not in blob
    import base64
    assert base64.b64encode(body.encode()).decode()[:40] not in blob


def test_audit_rows_never_carry_a_content_field(claims_container, claims_client,
                                                clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    for row in audit_rows(claims_container, claim["id"]):
        detail = row["detail"] or "{}"
        assert "content_b64" not in detail
        assert len(detail) < 20000, (
            f"stage {row['stage']} wrote a {len(detail)}-byte audit detail — "
            "document payloads do not belong in the audit trail")


# ---------------- settings + secrets -------------------------------------------

def test_claims_settings_have_safe_defaults():
    """Contract section 12: "all with safe defaults so nothing new is required to
    boot"."""
    s = Settings(_env_file=None)
    assert s.claims_document_ai == "local"
    assert s.claims_confidence_threshold == 0.75
    assert s.claims_auto_approve_threshold == 0.95
    assert s.claims_retry_attempts == 3
    assert s.claims_retry_base_s == 1.0
    assert s.claims_duplicate_window_days == 30
    assert s.claims_pii_redaction is True
    assert s.claims_azure_endpoint == ""
    assert s.claims_azure_key == ""
    assert s.claims_google_processor == ""
    assert s.claims_google_key == ""
    assert s.claims_policy_api_url == ""
    assert s.claims_policy_api_token == ""


@pytest.mark.parametrize("name", ["claims_azure_key", "claims_google_key",
                                  "claims_policy_api_token"])
def test_claims_secrets_are_declared_secret(name):
    assert name in SECRET_FIELDS, (
        f"{name} must be in SECRET_FIELDS so it redacts in /api/settings "
        "(contract section 12)")


def test_settings_endpoint_never_echoes_a_claims_secret(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path / "data",
                        graph_backend="sqlite", vector_backend="sqlite",
                        embedding_provider="local", llm_provider="mock",
                        sync_interval_minutes=0,
                        claims_azure_key="azure-super-secret",
                        claims_google_key="google-super-secret",
                        claims_policy_api_token="policy-super-secret")
    client = TestClient(create_app(Container(settings)))
    body = client.get("/api/settings").text
    for secret in ("azure-super-secret", "google-super-secret", "policy-super-secret"):
        assert secret not in body, f"{secret} leaked through /api/settings"


def test_settings_overrides_do_not_persist_claims_secrets_in_plaintext(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path / "data",
                        graph_backend="sqlite", vector_backend="sqlite",
                        embedding_provider="local", llm_provider="mock",
                        sync_interval_minutes=0,
                        claims_policy_api_token="policy-super-secret")
    Container(settings)
    for path in (tmp_path / "data").rglob("*.json"):
        assert "policy-super-secret" not in path.read_text(errors="replace"), (
            f"{path.name} stores a claims secret in plaintext")


# ---------------- RBAC ----------------------------------------------------------

@pytest.fixture
def rbac_client(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path / "data",
                        graph_backend="sqlite", vector_backend="sqlite",
                        embedding_provider="local", llm_provider="mock",
                        sync_interval_minutes=0, claims_retry_base_s=0.01,
                        auth_token="root-token")
    container = Container(settings)
    viewer = container.api_keys.create("viewer key", "viewer")["token"]
    operator = container.api_keys.create("operator key", "operator")["token"]
    client = TestClient(create_app(container))
    return client, container, viewer, operator


def test_claims_reads_require_viewer_and_writes_require_operator(rbac_client,
                                                                 clean_submission_data):
    """Contract section 14: "Existing RBAC applies unchanged: GET requires
    `viewer`, mutations require `operator`"."""
    from conftest_claims import api_payload
    client, _, viewer, operator = rbac_client

    assert client.get("/api/claims").status_code == 401
    assert client.get("/api/claims",
                      headers={"Authorization": f"Bearer {viewer}"}).status_code == 200

    body = api_payload(clean_submission_data)
    denied = client.post("/api/claims", json=body, params={"sync": "true"},
                         headers={"Authorization": f"Bearer {viewer}"})
    assert denied.status_code == 403, "a viewer must not be able to file a claim"

    allowed = client.post("/api/claims", json=body, params={"sync": "true"},
                          headers={"Authorization": f"Bearer {operator}"})
    assert allowed.status_code == 201, allowed.text


def test_approval_records_the_acting_identity(rbac_client, clean_submission_data):
    """Contract section 14: "Approvals additionally record the acting identity
    from `request.state.actor`"."""
    from conftest_claims import api_payload, claim_of
    client, container, _, operator = rbac_client
    auth = {"Authorization": f"Bearer {operator}"}
    claim = claim_of(client.post("/api/claims", json=api_payload(clean_submission_data),
                                 params={"sync": "true"}, headers=auth).json())

    resp = client.post(f"/api/claims/{claim['id']}/approve",
                       json={"gate": "record_creation", "note": "verified by hand"},
                       headers=auth)
    assert resp.status_code in (200, 201), resp.text
    row = dict(container.db.query_one(
        "SELECT * FROM claim_approvals WHERE claim_id = ? ORDER BY decided_at DESC",
        (claim["id"],)))
    assert row["actor"] == "operator key", (
        f"the approval recorded {row['actor']!r} rather than the authenticated key")


# ---------------- platform audit middleware ------------------------------------

def test_mutating_claims_calls_land_in_the_platform_audit_log(claims_client,
                                                              claims_container,
                                                              clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    claims_client.post(f"/api/claims/{claim['id']}/comment", json={"body": "noted"})
    actions = {e["action"] for e in claims_container.audit.list(limit=200)}
    assert "POST /api/claims" in actions
    assert any(a.startswith("POST /api/claims/") and a.endswith("/comment")
               for a in actions)


def test_reads_are_not_audited(claims_client, claims_container, clean_submission_data):
    claim = submit(claims_client, clean_submission_data)
    claims_client.get(f"/api/claims/{claim['id']}")
    actions = {e["action"] for e in claims_container.audit.list(limit=200)}
    assert not any(a.startswith("GET /api/claims") for a in actions)


# ---------------- the claim audit trail is queryable ---------------------------

def test_search_audit_finds_stage_rows(claims_client, claims_container,
                                       clean_submission_data):
    from conftest_claims import claims_store
    claim = submit(claims_client, clean_submission_data)
    store = claims_store(claims_container)
    rows = store.search_audit(claim_id=claim["id"])
    assert rows, "ClaimStore.search_audit must return the trail for a claim"
    assert {r["stage"] if isinstance(r, dict) else r.stage for r in rows} & {"extract"}
