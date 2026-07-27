"""Uploaded-document ingestion: `POST /api/knowledge/upload`.

The assertions worth keeping are the ones about *skips*. A file the server
declined to index is indistinguishable from one it indexed, right up until
somebody asks the assistant a question it should have been able to answer —
so every rejection path here is checked to come back named, with a reason.
"""

from __future__ import annotations

import codeforge.api.app as app_module


def _upload(client, name: str, data: bytes, scope: str = "personal"):
    return client.post("/api/knowledge/upload", data={"scope": scope},
                       files=[("files", (name, data, "application/octet-stream"))])


def test_upload_indexes_a_document_and_makes_it_searchable(client):
    body = _upload(client, "handbook.md",
                   b"# Leave policy\n\nStaff get 25 days of annual leave.\n").json()
    assert body["added"] == 1
    assert body["chunks"] >= 1
    assert body["skipped"] == []

    entries = client.get("/api/knowledge/personal").json()
    assert [e["title"] for e in entries] == ["handbook.md"]

    hits = client.post("/api/knowledge/search",
                       json={"query": "annual leave", "k": 5}).json()
    assert any("annual leave" in h["excerpt"] for h in hits)


def test_reupload_updates_rather_than_duplicating(client):
    _upload(client, "policy.md", b"# Policy\n\nOriginal text about expenses.\n")
    body = _upload(client, "policy.md", b"# Policy\n\nRevised text about expenses.\n").json()

    assert body["added"] == 1 and body["updated"] == 1
    entries = client.get("/api/knowledge/personal").json()
    assert len(entries) == 1                      # the name is the identity, not the temp path
    assert "Revised" in entries[0]["content"]


def test_unsupported_and_empty_files_are_named_with_a_reason(client):
    body = _upload(client, "diagram.psd", b"\x38BPS binary").json()
    assert body["added"] == 0
    assert body["skipped"][0]["name"] == "diagram.psd"
    assert "unsupported" in body["skipped"][0]["reason"]

    body = _upload(client, "blank.md", b"   \n\n").json()
    assert body["added"] == 0
    assert body["skipped"][0]["reason"] == "no extractable text"


def test_oversize_upload_is_refused_by_name(client, monkeypatch):
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 512)
    body = _upload(client, "huge.md", b"x" * 4096).json()

    assert body["added"] == 0
    assert body["skipped"][0]["name"] == "huge.md"
    assert "per-file limit" in body["skipped"][0]["reason"]


def test_upload_filename_cannot_escape_the_staging_directory(client, tmp_path):
    """A traversal filename must land in the temp dir under its basename."""
    body = _upload(client, "../../../etc/passwd.md", b"# Notes\n\ncontent\n").json()

    assert body["added"] == 1
    entries = client.get("/api/knowledge/personal").json()
    assert entries[0]["title"] == "passwd.md"      # basename only, no path


def test_unknown_scope_is_rejected(client):
    resp = _upload(client, "note.md", b"# Note\n\ntext\n", scope="everyone")
    assert resp.status_code == 422
    assert "everyone" in resp.json()["detail"]
