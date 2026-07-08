"""Phase-2 prompt library: templates + variables, immutable version history,
rollback, LLM test runs, import/export. All offline (mock provider)."""

from __future__ import annotations

import pytest

from codeforge.prompts import extract_variables, render_template


# ---------------- templating -------------------------------------------------

def test_extract_variables_dedupes_in_order():
    assert extract_variables("Review {{ file }} for {{issue}} in {{file}}") == [
        "file", "issue"]
    assert extract_variables("no placeholders") == []


def test_render_template_fills_and_validates():
    assert render_template("Fix {{bug}} in {{file}}",
                           {"bug": "NPE", "file": "app.py"}) == "Fix NPE in app.py"
    with pytest.raises(ValueError, match="missing variables: file"):
        render_template("Fix {{bug}} in {{file}}", {"bug": "NPE"})


# ---------------- library ----------------------------------------------------

def test_create_update_versions_and_rollback(container):
    lib = container.prompts
    p = lib.create("Code review", "Review {{file}} carefully.", category="review",
                   description="Standard review prompt", tags=["qa"])
    assert p["version"] == 1 and p["variables"] == ["file"]

    p2 = lib.update(p["id"], template="Review {{file}} for {{focus}}.",
                    change_note="added focus")
    assert p2["version"] == 2 and p2["variables"] == ["file", "focus"]

    versions = lib.versions(p["id"])
    assert [v["version"] for v in versions] == [2, 1]
    assert versions[1]["template"] == "Review {{file}} carefully."

    # rollback restores content as a NEW version — history stays intact
    p3 = lib.rollback(p["id"], 1)
    assert p3["version"] == 3
    assert p3["template"] == "Review {{file}} carefully."
    assert p3["change_note"] == "rollback to v1"
    assert [v["version"] for v in lib.versions(p["id"])] == [3, 2, 1]

    with pytest.raises(KeyError, match="no version 99"):
        lib.rollback(p["id"], 99)


def test_delete_removes_head_and_history(container):
    lib = container.prompts
    p = lib.create("Temp", "say {{word}}")
    lib.update(p["id"], template="shout {{word}}")
    lib.delete(p["id"])
    with pytest.raises(KeyError):
        lib.get(p["id"])
    assert lib.store.find("versions", filters={"prompt_id": p["id"]}) == []


def test_list_filters_by_category(container):
    lib = container.prompts
    lib.create("A", "a {{x}}", category="review")
    lib.create("B", "b", category="planning")
    assert {p["name"] for p in lib.list(category="review")} == {"A"}
    assert len(lib.list()) == 2


def test_prompt_test_runs_against_llm(container):
    lib = container.prompts
    p = lib.create("Explain", "Explain {{topic}} briefly.")
    result = lib.test(p["id"], {"topic": "caching"})
    assert result["rendered"] == "Explain caching briefly."
    assert result["reply"]                       # mock provider answered
    assert result["latency_ms"] >= 0


def test_import_export_bundle(container):
    lib = container.prompts
    lib.create("Exported", "hello {{name}}", category="demo")
    bundle = lib.export_bundle()
    assert bundle and bundle[0]["name"] == "Exported"

    outcome = lib.import_bundle(bundle + [{"bad": "row"}])
    assert outcome == {"imported": 1, "skipped": 1}
    assert len(lib.list()) == 2


# ---------------- API ---------------------------------------------------------

def test_prompts_api_crud_versioning_rollback(client):
    r = client.post("/api/prompts", json={
        "name": "PR description", "template": "Describe {{diff}} for reviewers.",
        "category": "pr", "tags": ["docs"]})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    assert r.json()["variables"] == ["diff"]

    assert client.get("/api/prompts").json()[0]["id"] == pid
    assert client.get("/api/prompts?category=pr").json() != []
    assert client.get("/api/prompts?category=other").json() == []
    assert client.get("/api/prompts/missing").status_code == 404

    r = client.put(f"/api/prompts/{pid}", json={
        "template": "Describe {{diff}} focusing on {{risk}}.", "change_note": "risk"})
    assert r.json()["version"] == 2

    versions = client.get(f"/api/prompts/{pid}/versions").json()
    assert [v["version"] for v in versions] == [2, 1]

    r = client.post(f"/api/prompts/{pid}/rollback", json={"version": 1})
    assert r.status_code == 200 and r.json()["version"] == 3

    assert client.delete(f"/api/prompts/{pid}").status_code == 200
    assert client.delete(f"/api/prompts/{pid}").status_code == 404


def test_prompts_api_render_and_test(client):
    pid = client.post("/api/prompts", json={
        "name": "Summarize", "template": "Summarize {{text}}."}).json()["id"]

    ok = client.post(f"/api/prompts/{pid}/render",
                     json={"variables": {"text": "the design doc"}})
    assert ok.json() == {"rendered": "Summarize the design doc."}

    missing = client.post(f"/api/prompts/{pid}/render", json={"variables": {}})
    assert missing.status_code == 422 and "missing variables" in missing.text

    run = client.post(f"/api/prompts/{pid}/test",
                      json={"variables": {"text": "the roadmap"}}).json()
    assert run["rendered"] == "Summarize the roadmap." and run["reply"]


def test_prompts_api_export_import(client):
    client.post("/api/prompts", json={"name": "Bundle me", "template": "t {{v}}"})
    bundle = client.get("/api/prompts/export").json()
    assert bundle[0]["name"] == "Bundle me"

    r = client.post("/api/prompts/import", json=bundle)
    assert r.json()["imported"] == 1
    assert len(client.get("/api/prompts").json()) == 2


def test_prompts_api_validation(client):
    assert client.post("/api/prompts",
                       json={"name": " ", "template": "x"}).status_code == 422
    assert client.put("/api/prompts/nope", json={"template": "x"}).status_code == 404
