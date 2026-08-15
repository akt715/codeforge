"""The knowledge RAG pipeline end to end: chunk metadata, hybrid search,
neighbour expansion, citations, reindexing, and the curriculum ingester.

Runs offline on the local hash embedder. That makes absolute retrieval quality
low, which is fine — these tests assert *mechanism* (the right chunk ids, the
right offsets, the right fallbacks), and `scripts/eval_retrieval.py` is where
quality gets measured.
"""

from __future__ import annotations

import json

import pytest

from codeforge.config import Settings
from codeforge.container import Container
from codeforge.ingestion.curriculum import (discover_lessons, lesson_files,
                                            parse_lesson_header, phase_titles,
                                            render_quiz, ingest_curriculum)

LESSON = """# Loss Functions

> Pick the wrong loss and your model optimizes the wrong thing.

**Type:** Build
**Languages:** Python, Julia
**Prerequisites:** Lesson 03.04 (Activation Functions)
**Time:** ~75 minutes

## Learning Objectives

- Implement MSE, binary cross-entropy and contrastive loss from scratch
- Explain why MSE fails for classification tasks

## The Problem

A model minimizing MSE on a classification problem confidently predicts 0.5 for
everything. It is minimizing loss and it is also useless. The loss function is
the only thing the model actually optimizes, not accuracy and not F1.

## Mean Squared Error

The default for regression. Square the difference, average over samples.

```python
def mse(y_pred, y_true):
    return ((y_pred - y_true) ** 2).mean()
```

Squaring penalizes large errors quadratically, which makes MSE very sensitive to
outliers in the training data.

## Contrastive Loss

InfoNCE defines the learning signal entirely when there are no labels at all.
Get it wrong and your embeddings collapse to a single point.
"""


@pytest.fixture
def hybrid_container(tmp_path):
    """Container on the hybrid backend — the configuration we ship for RAG."""
    return Container(Settings(
        _env_file=None, data_dir=tmp_path / "data", graph_backend="sqlite",
        vector_backend="sqlite-hybrid", embedding_provider="local",
        llm_provider="mock", sync_interval_minutes=0,
        knowledge_local_roots=str(tmp_path)))


# ---------------- chunk metadata -------------------------------------------
def test_add_stores_chunk_metadata_and_offsets(hybrid_container):
    kb = hybrid_container.knowledge
    doc = kb.add("org", "Lesson 03.05: Loss Functions", LESSON,
                 path="docs/en.md", extra_context="Phase 3 · Build · Python")
    assert doc["chunk_count"] >= 2
    assert len(doc["chunk_ids"]) == doc["chunk_count"]
    assert doc["embedder"] == kb.embedder.name

    for meta in doc["chunks"]:
        assert meta["start_char"] < meta["end_char"] <= len(LESSON) + 2
        assert meta["tokens"] > 0
        assert "citation" in meta
    # offsets are contiguous and ordered
    starts = [m["start_char"] for m in doc["chunks"]]
    assert starts == sorted(starts)


def test_chunk_ids_are_scoped_to_the_entry(hybrid_container):
    kb = hybrid_container.knowledge
    doc = kb.add("org", "T", LESSON, path="docs/en.md")
    assert all(cid.startswith(doc["id"] + "#c") for cid in doc["chunk_ids"])


# ---------------- search ----------------------------------------------------
def test_search_chunks_returns_chunk_level_hits_with_provenance(hybrid_container):
    kb = hybrid_container.knowledge
    kb.add("org", "Lesson 03.05: Loss Functions", LESSON, path="docs/en.md",
           extra_context="Phase 3 · Build · Python")
    hits = kb.search_chunks("why does MSE fail for classification", k=3)
    assert hits
    top = hits[0]
    for key in ("chunk_id", "citation", "section", "matched", "retrieval_score",
                "chunk_index", "text", "excerpt"):
        assert key in top
    assert top["matched"] in ("dense", "lexical", "both")
    assert top["id"] and top["chunk_id"].startswith(top["id"])


def test_search_chunks_finds_the_right_section(hybrid_container):
    kb = hybrid_container.knowledge
    kb.add("org", "Lesson 03.05: Loss Functions", LESSON, path="docs/en.md")
    hits = kb.search_chunks("InfoNCE embeddings collapse", k=3)
    assert any("Contrastive" in (h["section"] or "") or "InfoNCE" in h["text"]
               for h in hits)


def test_search_collapses_to_one_row_per_entry(hybrid_container):
    """`search()` is the legacy API shape and must keep it, even though the
    pipeline underneath is now chunk-level."""
    kb = hybrid_container.knowledge
    kb.add("org", "Loss", LESSON, path="docs/en.md")
    kb.add("org", "Backprop", "# Backprop\n\nThe chain rule moves gradients back.",
           path="docs/en.md")
    rows = kb.search("loss function gradients", k=5)
    assert len(rows) == len({r["id"] for r in rows})


def test_empty_query_returns_nothing(hybrid_container):
    assert hybrid_container.knowledge.search_chunks("   ") == []
    assert hybrid_container.knowledge.search("") == []


def test_scope_validation_still_raises(hybrid_container):
    with pytest.raises(ValueError, match="unknown scope"):
        hybrid_container.knowledge.search_chunks("q", scopes=["nope"])


def test_hybrid_can_be_disabled_at_runtime(hybrid_container):
    kb = hybrid_container.knowledge
    kb.add("org", "Loss", LESSON, path="docs/en.md")
    assert kb.hybrid_enabled is True
    kb.settings = kb.settings.model_copy(update={"retrieval_hybrid": False})
    assert kb.hybrid_enabled is False
    assert all(h["matched"] == "dense" for h in kb.search_chunks("MSE", k=3))


def test_dense_only_backend_reports_no_hybrid(container):
    """The plain `sqlite` backend has no BM25 leg; the service must notice
    rather than pass query text into a method that ignores it."""
    kb = container.knowledge
    assert kb.hybrid_enabled is False
    kb.add("org", "Loss", LESSON, path="docs/en.md")
    assert kb.search_chunks("MSE regression", k=2)


# ---------------- neighbour expansion & verbatim text ----------------------
def test_neighbor_expansion_widens_the_returned_span(hybrid_container):
    kb = hybrid_container.knowledge
    kb.add("org", "Loss", LESSON, path="docs/en.md")
    narrow = kb.search_chunks("MSE squared difference", k=1, expand=0)
    wide = kb.search_chunks("MSE squared difference", k=1, expand=2)
    assert narrow and wide
    assert len(wide[0]["text"]) >= len(narrow[0]["text"])


def test_returned_text_is_verbatim_source_without_the_context_prefix(hybrid_container):
    """The contextual prefix helps retrieval; it must not leak into quoted
    evidence, or the model starts citing text the document does not contain."""
    kb = hybrid_container.knowledge
    kb.add("org", "Lesson 03.05: Loss Functions", LESSON, path="docs/en.md",
           extra_context="Phase 3 · Build · Python")
    for hit in kb.search_chunks("mean squared error", k=3, expand=0):
        assert "Phase 3 · Build · Python" not in hit["text"]
        assert hit["text"].strip() in LESSON or hit["text"][:60].strip() in LESSON


def test_as_context_includes_citations_and_respects_the_budget(hybrid_container):
    kb = hybrid_container.knowledge
    kb.add("org", "Lesson 03.05: Loss Functions", LESSON, path="docs/en.md")
    block = kb.as_context("why does MSE fail", k=3, max_chars=900)
    assert block.startswith("[KB:org:")
    assert len(block) <= 900 + 200          # header of the last kept block
    assert kb.as_context("", k=3) == ""


def test_as_context_always_returns_something_when_budget_is_tiny(hybrid_container):
    kb = hybrid_container.knowledge
    kb.add("org", "Loss", LESSON, path="docs/en.md")
    assert kb.as_context("MSE", k=2, max_chars=50)


def test_as_context_hands_back_structured_citations_when_asked(hybrid_container):
    """The `[KB:...]` header is for the model; this list is for a UI that has to
    show a visitor where an answer came from."""
    kb = hybrid_container.knowledge
    kb.add("org", "Lesson 03.05: Loss Functions", LESSON, path="docs/en.md",
           source={"kind": "crawl", "url": "https://example.com/loss"})

    cites: list[dict] = []
    block = kb.as_context("why does MSE fail", k=3, citations=cites)

    assert cites and len(cites) == block.count("[KB:org:")
    for row in cites:
        assert set(row) == {"scope", "title", "section", "url", "id"}
        assert row["scope"] == "org"
        assert row["title"] == "Lesson 03.05: Loss Functions"
        assert row["url"] == "https://example.com/loss"
        assert row["id"]
        # Every citation names a chunk that is actually in the block.
        assert f"[KB:org:{row['title']}" in block


def test_as_context_citations_omit_chunks_the_budget_dropped(hybrid_container):
    """A source the model never saw must not be advertised as one it used."""
    kb = hybrid_container.knowledge
    kb.add("org", "Loss", LESSON, path="docs/en.md")

    full: list[dict] = []
    kb.as_context("MSE squared difference", k=3, citations=full)
    tiny: list[dict] = []
    kb.as_context("MSE squared difference", k=3, max_chars=50, citations=tiny)

    assert len(full) >= 1
    assert len(tiny) == 1               # the one truncated block that is returned


def test_as_context_citations_are_empty_for_a_manually_added_note(hybrid_container):
    """No crawl origin means no URL — expected, not a failure; the renderer
    shows those as unlinked."""
    kb = hybrid_container.knowledge
    kb.add("org", "Typed note", LESSON, path="docs/en.md")

    cites: list[dict] = []
    kb.as_context("MSE", k=2, citations=cites)

    assert cites and all(row["url"] == "" for row in cites)


def test_as_context_without_citations_is_unchanged(hybrid_container):
    """Purely additive: every existing caller passes nothing and sees nothing."""
    kb = hybrid_container.knowledge
    kb.add("org", "Loss", LESSON, path="docs/en.md")
    cites: list[dict] = []
    assert (kb.as_context("MSE", k=2)
            == kb.as_context("MSE", k=2, citations=cites))
    assert cites


# ---------------- upsert semantics -----------------------------------------
def test_unchanged_content_is_detected(hybrid_container):
    kb = hybrid_container.knowledge
    _, first = kb.upsert_external("org", "file:x", "T", LESSON, path="docs/en.md")
    _, second = kb.upsert_external("org", "file:x", "T", LESSON, path="docs/en.md")
    assert (first, second) == ("added", "unchanged")


def test_changed_content_reindexes_and_drops_old_chunks(hybrid_container):
    kb = hybrid_container.knowledge
    doc, _ = kb.upsert_external("org", "file:x", "T", LESSON, path="docs/en.md")
    old_ids = doc["chunk_ids"]
    doc2, outcome = kb.upsert_external("org", "file:x", "T", LESSON + "\n\n## New\n\nMore.",
                                       path="docs/en.md")
    assert outcome == "updated"
    assert set(old_ids).isdisjoint(doc2["chunk_ids"])
    assert kb.vectors.count("kb:org") == len(doc2["chunk_ids"])


def test_changed_embedder_forces_reindex_not_unchanged(hybrid_container):
    """Otherwise switching models reports 'unchanged' while leaving vectors from
    the previous model in the index — incompatible embeddings, silently mixed."""
    kb = hybrid_container.knowledge
    kb.upsert_external("org", "file:x", "T", LESSON, path="docs/en.md")
    kb.embedder.name = "some-other-model"
    _, outcome = kb.upsert_external("org", "file:x", "T", LESSON, path="docs/en.md")
    assert outcome == "updated"


def test_changed_context_forces_reindex(hybrid_container):
    kb = hybrid_container.knowledge
    kb.upsert_external("org", "file:x", "T", LESSON, path="docs/en.md",
                       extra_context="Phase 3")
    _, outcome = kb.upsert_external("org", "file:x", "T", LESSON, path="docs/en.md",
                                    extra_context="Phase 4")
    assert outcome == "updated"


def test_delete_cleans_up_chunks(hybrid_container):
    kb = hybrid_container.knowledge
    doc = kb.add("org", "T", LESSON, path="docs/en.md")
    assert kb.vectors.count("kb:org") == doc["chunk_count"]
    assert kb.delete("org", doc["id"]) is True
    assert kb.vectors.count("kb:org") == 0


# ---------------- reindex ---------------------------------------------------
def test_reindex_rebuilds_chunks_with_current_config(hybrid_container):
    kb = hybrid_container.knowledge
    doc = kb.add("org", "T", LESSON, path="docs/en.md")
    before = doc["chunk_count"]

    from codeforge.vector.chunking import ChunkConfig
    kb.chunk_config = ChunkConfig(target_tokens=80, max_tokens=150, overlap_tokens=10)
    stats = kb.reindex("org")

    assert stats["documents"] == 1 and stats["failed"] == 0
    after = kb.get("org", doc["id"])
    assert after["chunk_count"] > before
    assert kb.vectors.count("kb:org") == after["chunk_count"]
    assert kb.search_chunks("mean squared error", k=2)


def test_reindex_is_idempotent(hybrid_container):
    kb = hybrid_container.knowledge
    kb.add("org", "T", LESSON, path="docs/en.md")
    first = kb.reindex("org")
    second = kb.reindex("org")
    assert first["chunks"] == second["chunks"]


def test_reindex_validates_scope(hybrid_container):
    with pytest.raises(ValueError, match="unknown scope"):
        hybrid_container.knowledge.reindex("bogus")


# ---------------- describe --------------------------------------------------
def test_describe_retrieval_reports_the_active_stack(hybrid_container):
    d = hybrid_container.knowledge.describe_retrieval()
    assert d["hybrid"] is True
    assert d["reranker"] == "noop"           # mock LLM → reranking off
    assert d["vector_status"]["lexical"] == "fts5 bm25"
    assert d["chunking"]["target"] > 0
    json.dumps(d, default=str)               # must be API-serialisable


def test_reconfigure_retrieval_hot_applies(hybrid_container):
    out = hybrid_container.reconfigure_retrieval(retrieval_candidates=25,
                                                 chunk_target_tokens=256)
    assert set(out["applied"]) == {"retrieval_candidates", "chunk_target_tokens"}
    assert out["reindex_recommended"] is True
    assert hybrid_container.knowledge.chunk_config.target_tokens == 256
    assert hybrid_container.knowledge.describe_retrieval()["candidates"] == 25


def test_reconfigure_retrieval_rejects_bad_values(hybrid_container):
    with pytest.raises(ValueError, match="invalid rerank_provider"):
        hybrid_container.reconfigure_retrieval(rerank_provider="magic")
    with pytest.raises(ValueError, match="no retrieval fields"):
        hybrid_container.reconfigure_retrieval(llm_provider="anthropic")


# ---------------- code ingestion -------------------------------------------
def test_ingest_folder_can_include_code_with_context(hybrid_container, tmp_path):
    root = tmp_path / "corpus"
    (root / "code").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "en.md").write_text(LESSON)
    (root / "code" / "main.py").write_text(
        "def contrastive_loss(a, b, tau=0.07):\n"
        "    return -(a * b).sum() / tau\n")
    (root / "code" / "ignored.svg").write_text("<svg/>")

    def context_for(rel):
        return (f"Loss · {rel}", "Phase 3 · lesson 05", ["curriculum"], {"rel": rel})

    out = hybrid_container.knowledge.ingest_folder(
        "org", str(root), include_code=True, context_for=context_for)
    assert out["added"] == 2                 # md + py, not the svg

    hits = hybrid_container.knowledge.search_chunks("contrastive_loss tau", k=3)
    assert any(h["path"].endswith("main.py") for h in hits)
    assert any(h["metadata"].get("rel") for h in hits)


def test_ingest_folder_skips_code_by_default(hybrid_container, tmp_path):
    root = tmp_path / "c2"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nprose here.")
    (root / "b.py").write_text("def f():\n    return 1\n")
    assert hybrid_container.knowledge.ingest_folder("org", str(root))["added"] == 1


# ---------------- curriculum ingester --------------------------------------
def _fake_curriculum(tmp_path):
    root = tmp_path / "aiefs"
    phase = root / "phases" / "03-deep-learning-core"
    (phase).mkdir(parents=True)
    (phase / "README.md").write_text("# Phase 3: Deep Learning Core\n\nNeural nets.\n")
    lesson = phase / "05-loss-functions"
    (lesson / "docs").mkdir(parents=True)
    (lesson / "code").mkdir()
    (lesson / "outputs").mkdir()
    (lesson / "assets").mkdir()
    (lesson / "docs" / "en.md").write_text(LESSON)
    (lesson / "code" / "main.py").write_text("def mse(a, b):\n    return ((a-b)**2).mean()\n")
    (lesson / "outputs" / "prompt-loss-debugger.md").write_text("# Debugger\n\nAsk about NaNs.\n")
    (lesson / "assets" / "fig.svg").write_text("<svg/>")
    (lesson / ".gitkeep").write_text("")
    (lesson / "quiz.json").write_text(json.dumps([
        {"question": "What does the loss function represent?",
         "options": ["A count", "A differentiable measure of error", "The LR"],
         "correct": 1, "explanation": "It is the scalar the optimizer minimizes.",
         "stage": "pre"}]))
    (root / "README.md").write_text("# AI Engineering from Scratch\n\n503 lessons.\n")
    (root / "glossary").mkdir()
    (root / "glossary" / "terms.md").write_text("# Terms\n\n**Loss:** what you minimize.\n")
    return root


def test_discovery_parses_phases_lessons_and_headers(tmp_path):
    root = _fake_curriculum(tmp_path)
    assert phase_titles(root) == {"03": "Deep Learning Core"}
    lessons = discover_lessons(root)
    assert len(lessons) == 1
    lesson = lessons[0]
    assert lesson.ref == "03.05"
    assert lesson.title == "Loss Functions"
    assert lesson.kind == "Build"
    assert lesson.languages == "Python, Julia"
    assert "03.04" in lesson.prerequisites
    assert "Phase 3 (Deep Learning Core)" in lesson.context_line("lesson")
    assert lesson.metadata("lesson")["languages"] == ["Python", "Julia"]


def test_lesson_header_parsing_is_tolerant():
    assert parse_lesson_header("# T\n\n**Type:** Learn\n")["type"] == "Learn"
    assert parse_lesson_header("no header at all") == {}


def test_lesson_files_selects_text_and_skips_assets(tmp_path):
    lesson = discover_lessons(_fake_curriculum(tmp_path))[0]
    picked = {p.name: (role, kind) for p, role, kind in lesson_files(lesson)}
    assert picked["en.md"] == ("lesson", "prose")
    assert picked["main.py"] == ("reference code", "code")
    assert picked["quiz.json"] == ("quiz", "quiz")
    assert "fig.svg" not in picked and ".gitkeep" not in picked


def test_lesson_files_honours_exclusions(tmp_path):
    lesson = discover_lessons(_fake_curriculum(tmp_path))[0]
    names = {p.name for p, _r, _k in lesson_files(
        lesson, include_code=False, include_outputs=False, include_quiz=False)}
    assert names == {"en.md"}


def test_render_quiz_produces_retrievable_prose():
    from codeforge.ingestion.curriculum import Lesson
    from pathlib import Path
    lesson = Lesson("03", "dl", "Deep Learning Core", "05", "loss", "Loss Functions",
                    Path("."))
    out = render_quiz(json.dumps([
        {"question": "Why cross-entropy?", "options": ["a", "b"], "correct": 1,
         "explanation": "Because it punishes confident errors."}]), lesson)
    assert "Why cross-entropy?" in out
    assert "**Answer:** b" in out
    assert "punishes confident errors" in out
    assert render_quiz("{{not json", lesson) == ""
    assert render_quiz("[]", lesson) == ""


def test_ingest_curriculum_attaches_structure_and_is_rerunnable(hybrid_container, tmp_path):
    root = _fake_curriculum(tmp_path)
    kb = hybrid_container.knowledge

    report = ingest_curriculum(kb, root, scope="org").as_dict()
    assert report["lessons"] == 1
    assert report["added"] == report["documents"] and report["failed_count"] == 0
    assert set(report["by_role"]) >= {"lesson", "reference code", "quiz",
                                      "prompt artifact", "glossary"}

    entries = {e["metadata"].get("role"): e for e in kb.list("org", limit=100)}
    lesson_doc = entries["lesson"]
    assert lesson_doc["metadata"]["phase"] == 3
    assert lesson_doc["metadata"]["lesson_ref"] == "03.05"
    assert lesson_doc["source"]["url"].endswith("phases/03-deep-learning-core/"
                                                "05-loss-functions/docs/en.md")
    assert "phase-3" in lesson_doc["tags"] and "build" in lesson_doc["tags"]

    # the quiz's explanation is retrievable, which is what the eval harness needs
    hits = kb.search_chunks("what does the loss function represent", k=5)
    assert any(h["metadata"].get("role") == "quiz" for h in hits)

    # re-running changes nothing
    again = ingest_curriculum(kb, root, scope="org").as_dict()
    assert again["added"] == 0 and again["unchanged"] == again["documents"]


def test_ingest_curriculum_rejects_a_non_curriculum_directory(hybrid_container, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="phases"):
        ingest_curriculum(hybrid_container.knowledge, tmp_path / "empty")


# ---------------- API surface ----------------------------------------------
@pytest.fixture
def hybrid_client(hybrid_container):
    from fastapi.testclient import TestClient
    from codeforge.api.app import create_app
    return TestClient(create_app(hybrid_container))


def test_api_search_chunks_returns_hits_and_strategy(hybrid_client, hybrid_container):
    hybrid_container.knowledge.add("org", "Lesson 03.05: Loss Functions", LESSON,
                                   path="docs/en.md", extra_context="Phase 3 · Build")
    r = hybrid_client.post("/api/knowledge/search-chunks",
                           json={"query": "why does MSE fail for classification", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["strategy"]["hybrid"] is True
    assert body["hits"] and "citation" in body["hits"][0]
    assert body["hits"][0]["matched"] in ("dense", "lexical", "both")


def test_api_search_chunks_validates_input(hybrid_client):
    assert hybrid_client.post("/api/knowledge/search-chunks",
                              json={"query": "q", "scopes": ["bogus"]}).status_code == 422
    assert hybrid_client.post("/api/knowledge/search-chunks",
                              json={"query": "q", "k": 0}).status_code == 422


def test_api_retrieval_config_and_reindex(hybrid_client, hybrid_container):
    doc = hybrid_container.knowledge.add("org", "T", LESSON, path="docs/en.md")
    cfg = hybrid_client.get("/api/knowledge/retrieval").json()
    assert cfg["hybrid"] is True and cfg["dim"] > 0

    out = hybrid_client.post("/api/knowledge/reindex", json={"scope": "org"}).json()
    assert out["documents"] == 1 and out["failed"] == 0
    assert hybrid_container.knowledge.get("org", doc["id"])["chunk_count"] >= 1
    assert hybrid_client.post("/api/knowledge/reindex",
                              json={"scope": "nope"}).status_code == 422


def test_api_update_retrieval_settings_hot_applies(hybrid_client):
    r = hybrid_client.put("/api/settings/retrieval",
                          json={"retrieval_candidates": 30, "chunk_target_tokens": 384})
    assert r.status_code == 200
    body = r.json()
    assert body["reindex_recommended"] is True
    assert body["retrieval"]["candidates"] == 30
    assert body["settings"]["chunk_target_tokens"] == 384


def test_api_update_retrieval_rejects_bad_input(hybrid_client):
    assert hybrid_client.put("/api/settings/retrieval", json={}).status_code == 422
    assert hybrid_client.put("/api/settings/retrieval",
                             json={"rerank_provider": "magic"}).status_code == 422
    assert hybrid_client.put("/api/settings/retrieval",
                             json={"retrieval_candidates": 9999}).status_code == 422


def test_api_ingest_folder_include_code_flag(hybrid_client, tmp_path):
    root = tmp_path / "corp"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nprose.")
    (root / "b.py").write_text("def f():\n    return 1\n")
    plain = hybrid_client.post("/api/knowledge/ingest-folder",
                               json={"scope": "org", "folder": str(root)}).json()
    assert plain["added"] == 1
    withcode = hybrid_client.post(
        "/api/knowledge/ingest-folder",
        json={"scope": "team", "folder": str(root), "include_code": True}).json()
    assert withcode["added"] == 2


def test_settings_snapshot_exposes_retrieval(hybrid_client):
    snap = hybrid_client.get("/api/settings").json()
    assert snap["retrieval"]["hybrid"] is True
    assert "sqlite-hybrid" in snap["catalog"]["vector_backends"]
    assert "llm" in snap["catalog"]["rerank_providers"]


def test_sdk_surface_round_trip(tmp_path):
    """The new capabilities must be reachable from the in-process SDK, not just
    the HTTP API — that is how most callers use CodeForge."""
    from codeforge.sdk import CodingAgent
    agent = CodingAgent(Settings(
        _env_file=None, data_dir=tmp_path / "sdk", graph_backend="sqlite",
        vector_backend="sqlite-hybrid", embedding_provider="local",
        llm_provider="mock", sync_interval_minutes=0))

    assert agent.retrieval_config()["hybrid"] is True
    agent.remember(LESSON, scope="org", title="Lesson 03.05: Loss Functions")

    hits = agent.recall_chunks("mean squared error", k=3)
    assert hits and "citation" in hits[0]
    assert agent.recall("mean squared error", k=3)
    assert agent.reindex_knowledge("org")["documents"] >= 1


def test_sdk_ingest_curriculum(tmp_path):
    from codeforge.sdk import CodingAgent
    agent = CodingAgent(Settings(
        _env_file=None, data_dir=tmp_path / "sdk2", graph_backend="sqlite",
        vector_backend="sqlite-hybrid", embedding_provider="local",
        llm_provider="mock", sync_interval_minutes=0))
    report = agent.ingest_curriculum(str(_fake_curriculum(tmp_path)), scope="org")
    assert report["lessons"] == 1 and report["failed_count"] == 0
    assert agent.recall_chunks("what does the loss function represent", k=3)


def test_sdk_ingest_docs_include_code(tmp_path):
    from codeforge.sdk import CodingAgent
    agent = CodingAgent(Settings(
        _env_file=None, data_dir=tmp_path / "sdk3", vector_backend="sqlite-hybrid",
        embedding_provider="local", llm_provider="mock", sync_interval_minutes=0))
    root = tmp_path / "docs3"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nprose.")
    (root / "b.py").write_text("def helper():\n    return 1\n")
    assert agent.ingest_docs(str(root), scope="org")["added"] == 1
    assert agent.ingest_docs(str(root), scope="team", include_code=True)["added"] == 2


# ---------------- embedding configuration API (the settings UI) -------------
def test_api_embedding_test_probes_without_saving(hybrid_client, hybrid_container):
    """The UI's Test button. Embedding backends only change on restart, so a bad
    key or typo'd model id must be catchable *before* committing to one."""
    before = hybrid_container.settings.embedding_provider
    r = hybrid_client.post("/api/settings/embeddings/test", json={"provider": "local"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["dim"] > 0
    assert body["normalized"] is True and body["asymmetric"] is False
    assert hybrid_container.settings.embedding_provider == before   # nothing saved


def test_api_embedding_test_reports_failure_instead_of_raising(hybrid_client):
    """A missing key is a normal outcome to display, not a 500."""
    r = hybrid_client.post("/api/settings/embeddings/test", json={"provider": "gemini"})
    assert r.status_code == 200
    assert r.json()["ok"] is False and r.json()["error"]


def test_api_embedding_test_rejects_unknown_provider(hybrid_client):
    assert hybrid_client.post("/api/settings/embeddings/test",
                              json={"provider": "telepathy"}).status_code == 422


def test_api_embedding_credentials_apply_hot(hybrid_client, hybrid_container):
    """A key or rate-limit change does not touch the vector space, so it must not
    demand a restart."""
    r = hybrid_client.put("/api/settings/embeddings", json={"tpm": 12345})
    assert r.status_code == 200
    body = r.json()
    assert body["restart_required"] is False and body["reindex_required"] is False
    assert hybrid_container.settings.embedding_tpm == 12345


def test_api_embedding_space_change_is_staged_but_key_goes_live(hybrid_client):
    """Provider/model/dim invalidate stored vectors, so they wait for a restart.
    The key does not, and staging it would make the UI claim no key was saved
    immediately after the user saved one."""
    r = hybrid_client.put("/api/settings/embeddings",
                          json={"provider": "gemini", "model": "gemini-embedding-001",
                                "api_key": "test-key"})
    assert r.status_code == 200
    body = r.json()
    assert body["restart_required"] is True and body["reindex_required"] is True
    assert body["credentials_saved"] is True
    assert body["settings"]["gemini_key_set"] is True
    assert body["settings"]["pending_restart"]["embedding_provider"] == "gemini"
    # the running embedder is untouched until the restart
    assert body["settings"]["retrieval"]["embedder"].startswith("local-hash")


def test_api_embedding_update_requires_something_to_change(hybrid_client):
    assert hybrid_client.put("/api/settings/embeddings", json={}).status_code == 422


def test_api_embedding_update_validates_provider(hybrid_client):
    assert hybrid_client.put("/api/settings/embeddings",
                             json={"provider": "telepathy"}).status_code == 422


def test_rerank_model_override_is_configurable(hybrid_client, hybrid_container):
    """Reranking is classification and runs on every search, so it should be able
    to use a small cheap model rather than the platform's main one."""
    r = hybrid_client.put("/api/settings/retrieval",
                          json={"rerank_provider": "llm", "rerank_model": "claude-haiku-4-5"})
    assert r.status_code == 200
    assert hybrid_container.settings.rerank_model == "claude-haiku-4-5"
    assert r.json()["settings"]["rerank_model"] == "claude-haiku-4-5"


def test_rerank_model_reaches_the_reranker(tmp_path):
    from codeforge.vector.rerank import LLMReranker, RerankCandidate, create_reranker

    class Recorder:
        def __init__(self):
            self.kwargs = None

        def complete_json(self, system, messages, max_tokens=4096, **kw):
            self.kwargs = kw
            return [{"id": 1, "score": 9}, {"id": 2, "score": 1}]

    s = Settings(_env_file=None, data_dir=tmp_path, rerank_provider="llm",
                 llm_provider="anthropic", rerank_model="claude-haiku-4-5")
    llm = Recorder()
    rr = create_reranker(s, llm)
    assert isinstance(rr, LLMReranker) and rr.name == "llm:claude-haiku-4-5"
    rr.rerank("q", [RerankCandidate(id="a", text="x"), RerankCandidate(id="b", text="y")], k=2)
    assert llm.kwargs.get("model") == "claude-haiku-4-5"


def test_rerank_model_override_degrades_on_older_providers(tmp_path):
    """A provider whose complete_json predates the `model` kwarg must still work
    rather than break every search with a TypeError."""
    from codeforge.vector.rerank import LLMReranker, RerankCandidate

    class OldProvider:
        def complete_json(self, system, messages, max_tokens=4096):
            return [{"id": 1, "score": 9}, {"id": 2, "score": 2}]

    rr = LLMReranker(OldProvider(), model="some-model")
    out = rr.rerank("q", [RerankCandidate(id="a", text="x"),
                          RerankCandidate(id="b", text="y")], k=2)
    assert [r.id for r in out] == ["a", "b"]


def test_search_embeds_the_query_via_embed_query(hybrid_container):
    """Search must go through `embed_query`, not `embed`.

    Verified with an *asymmetric* stub that does not delegate, because a
    symmetric embedder's `embed_query` correctly falls through to `embed` — so
    counting calls on the local embedder cannot distinguish "routed properly"
    from "routed wrong". On a real asymmetric provider (Gemini, Voyage) getting
    this wrong is a silent accuracy loss with nothing in the logs.
    """
    from codeforge.vector.base import EmbeddingModel

    class SpyEmbedder(EmbeddingModel):
        name, dim = "spy", 16
        asymmetric = True

        def __init__(self):
            self.calls: list[str] = []

        def embed(self, texts):
            self.calls.append("document")
            return [[1.0] + [0.0] * 15 for _ in texts]

        def embed_query(self, texts):
            self.calls.append("query")
            return [[0.0, 1.0] + [0.0] * 14 for _ in texts]

    kb = hybrid_container.knowledge
    kb.add("org", "Loss", LESSON, path="docs/en.md")

    spy = SpyEmbedder()
    kb.embedder = spy
    kb.search_chunks("mean squared error", k=2)
    assert spy.calls == ["query"]


def test_retriever_also_embeds_queries_as_queries(hybrid_container):
    """The code-search path shares the same requirement as knowledge search."""
    from codeforge.vector.base import EmbeddingModel

    class SpyEmbedder(EmbeddingModel):
        name, dim = "spy", 16

        def __init__(self):
            self.calls: list[str] = []

        def embed(self, texts):
            self.calls.append("document")
            return [[1.0] + [0.0] * 15 for _ in texts]

        def embed_query(self, texts):
            self.calls.append("query")
            return [[0.0, 1.0] + [0.0] * 14 for _ in texts]

    spy = SpyEmbedder()
    hybrid_container.retriever.embedder = spy
    hybrid_container.retriever.retrieve("nonexistent-repo", "where is auth handled", k=3)
    assert spy.calls == ["query"]
