"""The knowledge-assistant offer: onboarding a non-repo client (a company
whose product is documents, not code) by ingesting a folder into a knowledge
scope and minting a share link over it, in one `seed_client()` call.

Companion to tests/test_offers_branding_org.py, which covers the repo-shaped
offers and must keep passing unchanged — this file only exercises the new
`kind: "knowledge"` branch and the CLI surface added alongside it.
"""

from __future__ import annotations

import pytest

from codeforge.offers import OFFERS, seed_client


# ---------------- offer shape -------------------------------------------------

def test_knowledge_assistant_offer_is_registered_and_template_free():
    assert "knowledge-assistant" in OFFERS
    offer = OFFERS["knowledge-assistant"]
    assert offer["kind"] == "knowledge"
    # test_offer_templates_all_exist() in test_offers_branding_org.py iterates
    # offer["templates"] for every offer unconditionally — it must stay a
    # (possibly empty) tuple rather than absent.
    assert offer["templates"] == ()
    assert offer["schedule"] is None


# ---------------- seed_client() ------------------------------------------------

def test_seed_client_ingests_docs_and_mints_a_share(container, tmp_path):
    docs = tmp_path / "handbook"
    docs.mkdir()
    (docs / "leave-policy.md").write_text(
        "# Leave policy\n\nEmployees get 20 days of paid leave per year.\n")

    summary = seed_client(container, "knowledge-assistant", docs=str(docs))

    assert summary["offer"] == "knowledge-assistant"
    assert summary["kb_scope"] == "org"          # offer default
    assert summary["documents_added"] == 1
    assert summary["documents_unchanged"] == 0
    assert summary["delivers_report"] is False   # nothing on a clock
    assert summary["share_reused"] is False
    assert summary["share_id"]
    assert summary["share_url"].endswith(f"/s/{summary['share_url'].rsplit('/', 1)[-1]}")

    # the share is real and grants exactly the ingested scope
    live = [s for s in container.shares.list() if s["share_id"] == summary["share_id"]]
    assert len(live) == 1 and live[0]["kb_scope"] == "org" and not live[0]["revoked"]

    # the document is actually retrievable through the knowledge base
    hits = container.knowledge.search_chunks("leave policy", scopes=["org"], k=3)
    assert any("leave" in h["text"].lower() for h in hits)


def test_seed_client_knowledge_assistant_is_idempotent(container, tmp_path):
    docs = tmp_path / "handbook"
    docs.mkdir()
    (docs / "policy.md").write_text("Policy content that does not change.\n")

    first = seed_client(container, "knowledge-assistant", docs=str(docs))
    second = seed_client(container, "knowledge-assistant", docs=str(docs))

    # same default label -> the existing share is reused, not duplicated
    assert second["share_reused"] is True
    assert second["share_id"] == first["share_id"]
    assert len(container.shares.list()) == 1

    # the document itself was already indexed -> reported unchanged, not re-added
    assert second["documents_added"] == 0
    assert second["documents_unchanged"] == 1


def test_seed_client_knowledge_assistant_respects_kb_scope_and_brand(container, tmp_path):
    docs = tmp_path / "handbook"
    docs.mkdir()
    (docs / "notes.md").write_text("Team-only notes.\n")

    summary = seed_client(container, "knowledge-assistant", docs=str(docs),
                          kb_scope="team", brand="Acme Assistant")

    assert summary["kb_scope"] == "team"
    assert summary["brand"] == "Acme Assistant"
    assert container.settings.brand_name == "Acme Assistant"
    live = [s for s in container.shares.list() if s["share_id"] == summary["share_id"]][0]
    assert live["kb_scope"] == "team"


def test_seed_client_knowledge_assistant_requires_docs(container):
    with pytest.raises(ValueError, match="requires? .*document|needs a folder"):
        seed_client(container, "knowledge-assistant")


def test_seed_client_knowledge_assistant_rejects_unknown_scope(container, tmp_path):
    docs = tmp_path / "handbook"
    docs.mkdir()
    (docs / "x.md").write_text("x\n")
    with pytest.raises(ValueError, match="unknown knowledge scope"):
        seed_client(container, "knowledge-assistant", docs=str(docs), kb_scope="bogus")


def test_seed_client_knowledge_assistant_rejects_missing_folder(container, tmp_path):
    with pytest.raises(ValueError, match="not a directory"):
        seed_client(container, "knowledge-assistant", docs=str(tmp_path / "nope"))


# ---------------- repo-based offers unaffected ---------------------------------

def test_repo_offer_still_requires_a_repo(container):
    with pytest.raises(ValueError, match="needs a repository"):
        seed_client(container, "security-review")
