"""Office/PDF/HTML document ingestion and the scheduled kb_sync node.

Together these are what let CodeForge be pointed at a real company's document
folder: the extractors decide whether anything is indexed at all, and kb_sync
decides whether it stays current afterwards.
"""

from __future__ import annotations

import pytest

from codeforge.flows.library import get_template
from codeforge.flows.nodes import EXECUTORS, NODE_SPECS
from codeforge.knowledge import (DOC_EXTRACTORS, KnowledgeService,
                                MissingExtractor, _TextFromHTML)

docx = pytest.importorskip("docx")
openpyxl = pytest.importorskip("openpyxl")
pptx = pytest.importorskip("pptx")


# --------------------------------------------------------------------------
# extractors
# --------------------------------------------------------------------------

def _write_docx(path, paragraphs=(), table_rows=()):
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r, row in enumerate(table_rows):
            for col, val in enumerate(row):
                table.cell(r, col).text = val
    doc.save(str(path))
    return path


def test_docx_extraction_includes_table_cells(tmp_path):
    """Policy documents keep their real answers in tables — allowances,
    thresholds, escalation paths. Dropping tables loses what users ask about."""
    path = _write_docx(tmp_path / "policy.docx",
                       paragraphs=["Leave policy", "Applies to all staff."],
                       table_rows=[["Band", "Days"], ["Senior", "28"]])

    text = DOC_EXTRACTORS[".docx"](path)

    assert "Leave policy" in text
    assert "Applies to all staff." in text
    assert "Senior | 28" in text


def test_xlsx_extraction_labels_each_sheet_and_resolves_formulas(tmp_path):
    book = openpyxl.Workbook()
    book.active.title = "Rates"
    book.active.append(["Region", "Fee"])
    book.active.append(["EU", 250])
    second = book.create_sheet("Notes")
    second.append(["Reviewed annually"])
    path = tmp_path / "rates.xlsx"
    book.save(str(path))

    text = DOC_EXTRACTORS[".xlsx"](path)

    assert "## Rates" in text and "## Notes" in text
    assert "EU | 250" in text
    assert "Reviewed annually" in text


def test_pptx_extraction_is_per_slide(tmp_path):
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "Onboarding"
    path = tmp_path / "deck.pptx"
    deck.save(str(path))

    text = DOC_EXTRACTORS[".pptx"](path)

    assert "## Slide 1" in text
    assert "Onboarding" in text


@pytest.mark.parametrize("html, expected, absent", [
    ("<p>Hello</p><p>World</p>", "Hello", "<p>"),
    ("<style>a{color:red}</style><p>Body</p>", "Body", "color:red"),
    ("<script>alert(1)</script><p>Body</p>", "Body", "alert"),
    ("<div>Tom &amp; Jerry</div>", "Tom & Jerry", "&amp;"),
])
def test_html_extraction_strips_markup_and_noise(html, expected, absent):
    parser = _TextFromHTML()
    parser.feed(html)
    text = parser.text()

    assert expected in text
    assert absent not in text


def test_a_corrupt_document_is_skipped_not_raised(tmp_path):
    """Malformed files are data, not bugs — one bad document must not abort a
    10,000-file ingest."""
    bad = tmp_path / "broken.docx"
    bad.write_bytes(b"this is not a zip archive")

    assert KnowledgeService._read_document(bad, ".docx") is None


def test_missing_parser_raises_a_named_dependency(tmp_path, monkeypatch):
    monkeypatch.setitem(DOC_EXTRACTORS, ".xlsx",
                        lambda p: (_ for _ in ()).throw(MissingExtractor("openpyxl")))
    with pytest.raises(MissingExtractor) as caught:
        KnowledgeService._read_document(tmp_path / "x.xlsx", ".xlsx")
    assert caught.value.package == "openpyxl"


# --------------------------------------------------------------------------
# ingest_docs
# --------------------------------------------------------------------------

def test_ingest_docs_indexes_office_formats(container, tmp_path):
    _write_docx(tmp_path / "handbook.docx", paragraphs=["Expenses are reimbursed monthly."])
    book = openpyxl.Workbook()
    book.active.append(["Tier", "Limit"])
    book.active.append(["Standard", "500"])
    book.save(str(tmp_path / "limits.xlsx"))
    (tmp_path / "notes.md").write_text("# Notes\nSee the handbook.")

    result = container.knowledge.ingest_folder("org", tmp_path)

    assert result["added"] == 3
    assert sorted(result["files"]) == ["handbook.docx", "limits.xlsx", "notes.md"]
    assert result["missing_parsers"] == {}
    assert result["install_hint"] == ""


def test_ingest_docs_names_the_package_a_skipped_format_needs(container, tmp_path,
                                                             monkeypatch):
    """0 added over a folder of .docx is a missing dependency, not an empty
    folder. The result must say which, or onboarding a client silently indexes
    nothing."""
    monkeypatch.setitem(DOC_EXTRACTORS, ".docx",
                        lambda p: (_ for _ in ()).throw(MissingExtractor("python-docx")))
    _write_docx(tmp_path / "handbook.docx", paragraphs=["anything"])

    result = container.knowledge.ingest_folder("org", tmp_path)

    assert result["added"] == 0
    assert result["missing_parsers"] == {".docx": "python-docx"}
    assert result["install_hint"] == "pip install python-docx"
    assert "handbook.docx" in result["skipped"]


def test_ingested_office_content_is_retrievable(container, tmp_path):
    _write_docx(tmp_path / "handbook.docx",
                paragraphs=["Parental leave is sixteen weeks at full pay."])
    container.knowledge.ingest_folder("org", tmp_path)

    hits = container.knowledge.search_chunks("parental leave", scopes=["org"], k=3)

    assert hits, "ingested .docx content was not retrievable"
    assert "sixteen weeks" in " ".join(h["text"] for h in hits)


def test_csv_is_treated_as_a_document(container, tmp_path):
    (tmp_path / "vendors.csv").write_text("name,tier\nAcme,gold\n")

    result = container.knowledge.ingest_folder("org", tmp_path)

    assert result["added"] == 1


# --------------------------------------------------------------------------
# kb_sync node
# --------------------------------------------------------------------------

class _FakeConnector:
    name = "confluence"

    def __init__(self, docs=None, spy=None):
        self._docs = docs if docs is not None else []
        self._spy = spy if spy is not None else {}

    def fetch(self, **options):
        self._spy.update(options)
        return self._docs


def _services(container, connectors):
    svc = container.flow_runs.services
    svc.get_doc_connectors = lambda: connectors
    return svc


def _sync(svc, **config):
    """Invoke the kb_sync executor directly: (config, ctx, svc, node_def)."""
    return EXECUTORS["kb_sync"](config, {}, svc, {})


def _doc(page_id: str, title: str, content: str) -> dict:
    return {"external_id": f"confluence:{page_id}", "title": title,
            "content": content, "url": f"https://wiki/{page_id}"}


def test_kb_sync_is_registered_with_a_connector_picker():
    spec = NODE_SPECS["kb_sync"]
    connector = next(f for f in spec.fields if f["name"] == "connector")
    assert connector["source"] == "doc_connectors"
    assert connector["required"] is True


def test_kb_sync_upserts_and_reports_what_changed(container):
    conn = _FakeConnector([_doc("1", "Runbook", "Rollback is a DNS switch.")])
    svc = _services(container, [conn])

    first = _sync(svc, **{"connector": "confluence", "scope": "org"})
    assert (first["added"], first["updated"], first["changed"]) == (1, 0, 1)

    # Re-running an unchanged corpus is the normal weekly outcome.
    again = _sync(svc, **{"connector": "confluence", "scope": "org"})
    assert (again["added"], again["updated"], again["unchanged"]) == (0, 0, 1)
    assert again["changed"] == 0


def test_kb_sync_reflects_an_edited_document(container):
    """The whole point of scheduling this: an edited page must replace the
    version indexed at onboarding."""
    conn = _FakeConnector([_doc("1", "Runbook", "Rollback takes 90 seconds.")])
    svc = _services(container, [conn])
    _sync(svc, **{"connector": "confluence", "scope": "org"})

    conn._docs = [_doc("1", "Runbook", "Rollback now takes 20 seconds.")]
    result = _sync(svc, **{"connector": "confluence", "scope": "org"})

    assert result["updated"] == 1
    hits = container.knowledge.search_chunks("how long does rollback take",
                                             scopes=["org"], k=3)
    joined = " ".join(h["text"] for h in hits)
    assert "20 seconds" in joined
    assert "90 seconds" not in joined


def test_kb_sync_passes_fetch_options_through(container):
    spy: dict = {}
    svc = _services(container, [_FakeConnector([], spy=spy)])

    _sync(svc, connector="confluence", scope="org",
          options='{"space_key": "ENG"}')

    assert spy == {"space_key": "ENG"}


def test_kb_sync_rejects_an_unknown_connector_and_lists_what_exists(container):
    svc = _services(container, [_FakeConnector()])

    with pytest.raises(RuntimeError, match="notion.*not configured|not configured"):
        _sync(svc, **{"connector": "notion", "scope": "org"})

    try:
        _sync(svc, **{"connector": "notion"})
    except RuntimeError as exc:
        assert "confluence" in str(exc), "the error should name what IS available"


def test_kb_sync_rejects_malformed_fetch_options(container):
    svc = _services(container, [_FakeConnector()])

    with pytest.raises(RuntimeError, match="JSON object"):
        _sync(svc, **{"connector": "confluence", "options": "not json"})
    with pytest.raises(RuntimeError, match="JSON object"):
        _sync(svc, **{"connector": "confluence", "options": "[1,2]"})


def test_kb_sync_empty_fetch_passes_quietly_but_can_be_made_to_fail(container):
    """A silent zero-document sync is how a rotated credential goes unnoticed
    for a month, so it is opt-in strict."""
    svc = _services(container, [_FakeConnector([])])

    lenient = _sync(svc, **{"connector": "confluence"})
    assert lenient["result"] == "empty" and lenient["fetched"] == 0

    with pytest.raises(RuntimeError, match="no documents"):
        _sync(svc, **{"connector": "confluence", "fail_on_empty": "yes"})


def test_knowledge_refresh_template_is_installable_and_wired(container):
    template = get_template("knowledge-refresh")
    types = {n["type"] for n in template["nodes"]}
    assert "kb_sync" in types

    # The condition must compare a field kb_sync actually returns, using the
    # left/op/right form the condition node implements.
    cond = next(n for n in template["nodes"] if n["type"] == "condition")
    assert cond["config"] == {"left": "{{sync.changed}}", "op": "gte", "right": "1"}

    flow = container.flows.create(template["name"], template["nodes"],
                                 template["edges"])
    assert flow["id"]


def _run_refresh_flow(container, connector, wait=8.0):
    """Install and run the template through the real engine, returning the run."""
    import time

    from codeforge.flows.library import install_template

    _services(container, [connector])
    flow = install_template(container.flows, "knowledge-refresh")
    run = container.flow_runs.start(
        flow["id"], inputs={"connector": connector.name, "scope": "org"})
    deadline = time.time() + wait
    while time.time() < deadline:
        run = container.flow_runs.get(run["id"])
        if run["status"] not in ("running", "queued", "pending"):
            break
        time.sleep(0.1)
    return run


def test_refresh_flow_notifies_only_when_documents_changed(container):
    """End-to-end through the engine: the condition branch is the whole reason
    this template exists — an unchanged weekly sync must stay quiet, or the
    client learns to ignore the notification."""
    conn = _FakeConnector([_doc("1", "Runbook", "Rollback is a DNS switch.")])

    first = _run_refresh_flow(container, conn)
    states = first["node_states"]
    assert first["status"] == "completed", states
    assert states["sync"]["status"] == "done"
    assert states["notify"]["status"] == "done", "a new document should notify"

    # Same corpus again: nothing changed, so the notify branch must be skipped.
    again = _run_refresh_flow(container, conn)
    assert again["status"] == "completed"
    assert again["node_states"]["notify"]["status"] == "skipped"
    assert again["node_states"]["end"]["status"] == "done"


def test_refresh_flow_fails_loudly_on_an_unconfigured_connector(container):
    """What a real deployment hits first: a scheduled flow naming a connector
    whose credentials were never set (or were revoked). It must fail with a
    message naming the connector, not complete quietly having synced nothing."""
    import time

    from codeforge.flows.library import install_template

    _services(container, [])                     # nothing configured
    flow = install_template(container.flows, "knowledge-refresh")
    run = container.flow_runs.start(
        flow["id"], inputs={"connector": "confluence", "scope": "org"})

    deadline = time.time() + 8
    while time.time() < deadline:
        run = container.flow_runs.get(run["id"])
        if run["status"] not in ("running", "queued", "pending"):
            break
        time.sleep(0.1)

    assert run["status"] == "failed"
    assert "confluence" in run["node_states"]["sync"]["error"]
    assert run["node_states"]["notify"]["status"] != "done"
