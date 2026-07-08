"""Phase-2 knowledge stores: scoped entries, semantic search, save-to-memory,
folder ingestion, and document-connector sync. All offline."""

from __future__ import annotations

import pytest

from codeforge.integrations.doc_connectors import html_to_text


# ---------------- service ---------------------------------------------------

def test_add_get_list_delete_roundtrip(container):
    kb = container.knowledge
    doc = kb.add("personal", "Deploy runbook",
                 "Deploys go through the blue/green pipeline.", tags=["ops"])
    assert doc["id"] and doc["scope"] == "personal" and doc["tags"] == ["ops"]

    assert kb.get("personal", doc["id"])["title"] == "Deploy runbook"
    assert [e["id"] for e in kb.list("personal")] == [doc["id"]]
    assert kb.list("org") == []

    assert kb.delete("personal", doc["id"]) is True
    assert kb.delete("personal", doc["id"]) is False
    # vectors cleaned up with the entry
    assert kb.search("blue/green pipeline", scopes=["personal"]) == []


def test_scope_validation(container):
    with pytest.raises(ValueError, match="unknown scope"):
        container.knowledge.add("global", "t", "c")
    with pytest.raises(ValueError, match="required"):
        container.knowledge.add("org", " ", "content")
    with pytest.raises(ValueError, match="unknown scope"):
        container.knowledge.search("q", scopes=["bogus"])


def test_search_ranks_relevant_entry_and_scopes(container):
    kb = container.knowledge
    kb.add("org", "Payment retries", "Payments are retried three times with backoff.")
    kb.add("team", "Logging policy", "All services log JSON to stdout.")

    hits = kb.search("payments are retried three times with backoff")
    assert hits and hits[0]["title"] == "Payment retries" and hits[0]["scope"] == "org"

    # scope filter excludes the other store
    assert all(h["scope"] == "team" for h in kb.search("logging", scopes=["team"]))

    ctx = kb.as_context("how are payments retried?")
    assert "[KB:org:Payment retries]" in ctx


def test_save_message_keeps_provenance_and_derives_title(container):
    doc = container.knowledge.save_message(
        "personal", "Auth flows through middleware.\nDetails below.",
        conversation_id="conv42")
    assert doc["title"] == "Auth flows through middleware."
    assert doc["tags"] == ["saved-response"]
    assert doc["source"]["type"] == "chat"
    assert doc["source"]["conversation_id"] == "conv42"


def test_chunking_long_content_creates_multiple_vectors(container):
    kb = container.knowledge
    long_text = "\n\n".join(f"Paragraph {i}: " + "lorem ipsum " * 40 for i in range(12))
    doc = kb.add("org", "Big design doc", long_text)
    assert len(doc["chunk_ids"]) > 1
    assert container.vectors.count("kb:org") == len(doc["chunk_ids"])


def test_ingest_folder_is_idempotent(container, tmp_path):
    docs = tmp_path / "docs"
    (docs / "nested").mkdir(parents=True)
    (docs / "guide.md").write_text("# Guide\n\nUse the CLI to deploy.")
    (docs / "nested" / "notes.txt").write_text("Rotate secrets quarterly.")
    (docs / "ignored.bin").write_bytes(b"\x00\x01")
    (docs / ".hidden").mkdir()
    (docs / ".hidden" / "skip.md").write_text("should not be ingested")

    result = container.knowledge.ingest_folder("org", str(docs))
    assert result["added"] == 2 and set(result["files"]) == {"guide.md", "nested/notes.txt"}

    # re-ingesting the same folder must not duplicate entries
    container.knowledge.ingest_folder("org", str(docs))
    assert len(container.knowledge.list("org")) == 2

    with pytest.raises(ValueError, match="not a directory"):
        container.knowledge.ingest_folder("org", str(docs / "missing"))


def test_sync_documents_upserts_by_external_id(container):
    kb = container.knowledge
    pages = [
        {"external_id": "confluence:1", "title": "Onboarding", "content": "Step one.",
         "url": "https://wiki/1"},
        {"external_id": "confluence:2", "title": "Oncall", "content": "Page the lead.",
         "url": "https://wiki/2"},
        {"external_id": "confluence:3", "title": "Empty", "content": "  ", "url": ""},
    ]
    first = kb.sync_documents("org", pages, connector="confluence")
    assert first["added"] == 2 and first["skipped"] == 1

    # unchanged pages are not rewritten; a changed one is updated in place
    pages[1]["content"] = "Page the secondary."
    second = kb.sync_documents("org", pages, connector="confluence")
    assert second["unchanged"] == 1 and second["updated"] == 1 and second["added"] == 0
    assert len(kb.list("org")) == 2

    updated = next(e for e in kb.list("org") if e["external_id"] == "confluence:2")
    assert updated["content"] == "Page the secondary."
    assert updated["source"]["url"] == "https://wiki/2"


def test_html_to_text_flattens_confluence_storage_format():
    text = html_to_text("<h1>Title</h1><p>First &amp; second</p>"
                        "<ul><li>one</li><li>two</li></ul><script>alert(1)</script>")
    assert "First & second" in text
    assert "one" in text and "two" in text
    assert "<" not in text and "alert" not in text


# ---------------- API --------------------------------------------------------

def test_knowledge_api_crud_and_search(client):
    r = client.post("/api/knowledge", json={
        "scope": "team", "title": "Style guide", "content": "Use ruff for linting.",
        "tags": ["style"]})
    assert r.status_code == 201, r.text
    entry = r.json()

    assert client.get("/api/knowledge/team").json()[0]["id"] == entry["id"]
    assert client.get(f"/api/knowledge/team/{entry['id']}").json()["title"] == "Style guide"
    assert client.get("/api/knowledge/bogus").status_code == 422
    assert client.get("/api/knowledge/team/nope").status_code == 404

    hits = client.post("/api/knowledge/search",
                       json={"query": "use ruff for linting"}).json()
    assert hits and hits[0]["id"] == entry["id"]

    assert client.delete(f"/api/knowledge/team/{entry['id']}").status_code == 200
    assert client.delete(f"/api/knowledge/team/{entry['id']}").status_code == 404


def test_knowledge_api_save_response(client):
    r = client.post("/api/knowledge/save-response", json={
        "content": "The scheduler runs every five minutes.",
        "conversation_id": "c1"})
    assert r.status_code == 201
    body = r.json()
    assert body["scope"] == "personal" and body["source"]["conversation_id"] == "c1"

    assert client.post("/api/knowledge/save-response",
                       json={"content": "x", "scope": "bad"}).status_code == 422


def test_knowledge_api_ingest_folder(client, tmp_path):
    folder = tmp_path / "kbdocs"
    folder.mkdir()
    (folder / "adr.md").write_text("# ADR\n\nWe chose SQLite for zero-dependency mode.")
    r = client.post("/api/knowledge/ingest-folder",
                    json={"scope": "org", "folder": str(folder)})
    assert r.status_code == 200 and r.json()["added"] == 1
    assert client.post("/api/knowledge/ingest-folder",
                       json={"scope": "org", "folder": str(folder / "no")}).status_code == 422


def test_knowledge_api_doc_connector_sync(client, container):
    class FakeConfluence:
        name = "confluence"

        def fetch(self, **options):
            assert options == {"space": "ENG"}
            return [{"external_id": "confluence:9", "title": "Runbook",
                     "content": "Restart with run.sh.", "url": "https://wiki/9"}]

    container.doc_connectors = [FakeConfluence()]
    r = client.post("/api/knowledge/sync/confluence",
                    json={"scope": "org", "options": {"space": "ENG"}})
    assert r.status_code == 200 and r.json()["added"] == 1

    hits = client.post("/api/knowledge/search", json={"query": "restart runbook"}).json()
    assert hits and hits[0]["source"]["type"] == "confluence"

    assert client.post("/api/knowledge/sync/notion", json={}).status_code == 404


def test_doc_connectors_in_catalog(client):
    cons = {x["id"]: x for x in client.get("/api/connectors").json()}
    assert cons["confluence"]["kind"] == "docs" and cons["confluence"]["configured"] is False
    assert cons["notion"]["kind"] == "docs"
    assert cons["local_docs"]["kind"] == "docs" and "ingest_folder" in cons["local_docs"]["capabilities"]


def test_chat_cites_knowledge_entries(client, container):
    container.knowledge.add("org", "Release policy",
                            "Releases ship on Tuesdays after review.")
    convo = client.post("/api/conversations", json={}).json()
    reply = client.post(f"/api/conversations/{convo['id']}/messages",
                        json={"text": "When do releases ship on Tuesdays?"}).json()["reply"]
    # mock chat provider echoes its prompt, which must contain the KB block
    assert "[KB:org:Release policy]" in reply
