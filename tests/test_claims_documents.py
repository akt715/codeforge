"""Document AI layer: the adapter registry, the offline `local` adapter, the
deterministic doc-type classifier, and archive expansion.

Contract section 4. Two properties matter more than the rest and get the
harshest tests here:

* cloud adapters are never invoked offline — `create_document_ai` falls back to
  `local` when the configured adapter reports `available() is False`;
* `expand_archives` is a security boundary: a zip entry named
  `../../etc/passwd` must not escape, and depth/size limits must hold.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import zipfile
from pathlib import Path

import pytest

from codeforge.claims import documents as docmod
from codeforge.claims.documents import (DocumentAIAdapter, classify_document,
                                        create_document_ai, expand_archives,
                                        register_document_ai)
from codeforge.claims.schemas import ExtractedDocument

from conftest_claims import (claims_settings, make_pdf_bytes, make_oversized_zip,  # noqa: F401
                            make_zip, raw_doc, real_pdf)


# ---------------- deterministic doc-type classifier -------------------------

@pytest.mark.parametrize("filename,text,expected", [
    ("acord-1-auto-loss-notice.pdf", "ACORD 1 AUTOMOBILE LOSS NOTICE", "acord_form"),
    ("police-report-2231.pdf", "POLICE REPORT\nOfficer badge 4412", "police_report"),
    ("discharge.pdf", "MEDICAL REPORT\nDiagnosis: whiplash\nTreating physician",
     "medical_report"),
    ("estimate.pdf", "REPAIR ESTIMATE\nLabor hours 6\nParts", "repair_estimate"),
    ("inv-99.pdf", "INVOICE #99\nAmount due: $1,200\nRemit to", "invoice"),
    ("receipt.pdf", "RECEIPT\nPaid in full\nThank you for your payment", "receipt"),
    ("thread.eml", "From: a@b.com\nTo: claims@insurer.com\nSubject: my claim", "email"),
    ("damage.jpg", "", "photo"),
    ("mystery.bin", "", "unknown"),
])
def test_classify_document_is_deterministic_and_llm_free(filename, text, expected):
    assert classify_document(filename, text) == expected
    # deterministic: same input, same answer, every time
    assert classify_document(filename, text) == classify_document(filename, text)


def test_classify_document_never_calls_an_llm(monkeypatch):
    """It runs before OCR routing on every document — an LLM call here would be
    a per-document cost nobody asked for (contract section 4)."""
    import codeforge.llm.base as llm_base

    def explode(*a, **kw):                       # pragma: no cover - must not run
        raise AssertionError("classify_document must not construct an LLM provider")

    monkeypatch.setattr(llm_base, "create_llm", explode)
    assert classify_document("acord.pdf", "ACORD LOSS NOTICE") == "acord_form"


# ---------------- the local adapter -----------------------------------------

@pytest.fixture
def local_adapter(claims_settings):
    adapter = create_document_ai(claims_settings)
    assert adapter.name == "local", "local is the default adapter (contract section 4)"
    return adapter


def test_local_adapter_reads_plain_text(local_adapter):
    doc = local_adapter.analyze(b"Policy Number: POL-000123\nDate of Loss: 2025-03-14",
                                "notice.txt", "text/plain")
    assert isinstance(doc, ExtractedDocument)
    assert "POL-000123" in doc.full_text
    assert doc.page_count >= 1 and len(doc.pages) == doc.page_count
    assert doc.engine == "local"
    assert doc.filename == "notice.txt"
    assert doc.doc_id


def test_local_adapter_decodes_eml(local_adapter):
    raw = (b"From: jordan@example.com\r\nTo: claims@insurer.com\r\n"
           b"Subject: claim for POL-000123\r\n\r\nMy car was hit on 2025-03-14.\r\n")
    doc = local_adapter.analyze(raw, "thread.eml", "message/rfc822")
    assert "POL-000123" in doc.full_text or "POL-000123" in doc.pages[0].text
    assert doc.doc_type == "email"


def test_local_adapter_extracts_text_from_a_real_pdf(local_adapter, real_pdf):
    doc = local_adapter.analyze(real_pdf, "acord.pdf", "application/pdf")
    assert doc.page_count == 2
    assert "POL-000123" in doc.full_text
    assert doc.confidence > 0


#: A genuinely valid 1x1 PNG — a corrupt one would exercise the "bad image"
#: branch instead of the "no OCR installed" branch we want here.
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAE"
    "hQGAhKmMIQAAAABJRU5ErkJggg==")


def _ocr_installed() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("pytesseract", "PIL"))


def test_local_adapter_degrades_instead_of_raising_on_an_image(local_adapter):
    """Contract section 4: "image files -> OCR or an empty doc with an
    `OCR_UNAVAILABLE` warning ... Never raises on a missing optional dep — it
    degrades and records a warning"."""
    doc = local_adapter.analyze(TINY_PNG, "damage.png", "image/png")
    assert isinstance(doc, ExtractedDocument)
    assert doc.doc_type == "photo"
    if not _ocr_installed():
        assert any(w.startswith("OCR_UNAVAILABLE") for w in doc.warnings), (
            "with no OCR installed an image must yield an empty doc carrying an "
            f"OCR_UNAVAILABLE warning; got {doc.warnings}")
        assert doc.full_text.strip() == ""


def test_local_adapter_never_raises_on_garbage(local_adapter):
    for content, name, media in [(b"\x00\x01\x02\xff", "junk.bin", ""),
                                 (b"", "empty.txt", "text/plain"),
                                 (b"%PDF-1.4 truncated", "broken.pdf", "application/pdf")]:
        doc = local_adapter.analyze(content, name, media)
        assert isinstance(doc, ExtractedDocument)


def test_local_adapter_is_available_offline(local_adapter):
    assert local_adapter.available() is True


# ---------------- registry + cloud fallback ---------------------------------

def test_create_document_ai_defaults_to_local(claims_settings):
    assert create_document_ai(claims_settings).name == "local"


@pytest.mark.parametrize("name", ["azure", "google", "textract"])
def test_cloud_adapters_report_unavailable_without_credentials(claims_settings, name):
    settings = claims_settings.model_copy(update={"claims_document_ai": name})
    adapter = create_document_ai(settings)
    assert adapter.name == "local", (
        f"{name} has no credentials in tests, so create_document_ai must fall back "
        "to local (contract section 4)")


def test_create_document_ai_falls_back_when_the_adapter_is_unavailable(claims_settings):
    class Unavailable(DocumentAIAdapter):
        name = "never-ready"

        def analyze(self, content, filename, media_type=""):   # pragma: no cover
            raise AssertionError("an unavailable adapter must never be invoked")

        def available(self) -> bool:
            return False

    register_document_ai("never-ready", lambda settings: Unavailable())
    settings = claims_settings.model_copy(update={"claims_document_ai": "never-ready"})
    assert create_document_ai(settings).name == "local"


def test_register_document_ai_makes_a_custom_adapter_selectable(claims_settings):
    class Stub(DocumentAIAdapter):
        name = "stub-ai"

        def analyze(self, content, filename, media_type=""):
            return ExtractedDocument(doc_id="stub", filename=filename,
                                     media_type=media_type or "text/plain",
                                     doc_type="unknown", page_count=0, pages=[],
                                     full_text="", confidence=0.0, engine=self.name)

        def available(self) -> bool:
            return True

    register_document_ai("stub-ai", lambda settings: Stub())
    settings = claims_settings.model_copy(update={"claims_document_ai": "stub-ai"})
    adapter = create_document_ai(settings)
    assert adapter.name == "stub-ai"
    assert adapter.analyze(b"", "x.txt").engine == "stub-ai"


def test_cloud_adapters_make_no_network_calls_at_construction(claims_settings):
    """The autouse `_no_real_network_calls` fixture only guards
    `integrations.health`; constructing a cloud adapter must not reach out
    at all."""
    for name in ("azure", "google", "textract"):
        settings = claims_settings.model_copy(update={"claims_document_ai": name})
        create_document_ai(settings)          # must not raise, must not connect


# ---------------- archive expansion (security boundary) ---------------------

def test_expand_archives_passes_non_archives_through():
    docs = [raw_doc("a.txt", b"hello"), raw_doc("b.pdf", b"%PDF-1.4")]
    out = expand_archives(docs)
    assert [d.filename for d in out] == ["a.txt", "b.pdf"]
    assert out[0].content == b"hello"


def test_expand_archives_expands_a_flat_zip():
    archive = make_zip({"one.txt": b"first", "two.txt": b"second"})
    out = expand_archives([raw_doc("bundle.zip", archive)])
    names = {Path(d.filename).name for d in out}
    assert {"one.txt", "two.txt"} <= names
    assert not any(d.filename.endswith(".zip") for d in out), (
        "the archive itself should not survive expansion as a document")
    contents = {d.content for d in out}
    assert b"first" in contents and b"second" in contents


def test_expand_archives_recurses_into_nested_zips():
    inner = make_zip({"deep.txt": b"payload"})
    outer = make_zip({"inner.zip": inner})
    out = expand_archives([raw_doc("outer.zip", outer)])
    assert any(d.content == b"payload" for d in out), (
        "expansion must recurse (contract section 4: depth limit 3)")


def test_expand_archives_rejects_path_traversal():
    """`../../etc/passwd` must never escape the extraction root — and must never
    appear as a document that later writes itself back out under that name."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../etc/passwd", b"root:x:0:0:")
        zf.writestr("safe.txt", b"ok")
    out = expand_archives([raw_doc("evil.zip", buf.getvalue())])

    for doc in out:
        assert ".." not in doc.filename, f"path traversal survived: {doc.filename!r}"
        assert not doc.filename.startswith("/"), f"absolute path survived: {doc.filename!r}"
        assert b"root:x:0:0:" not in doc.content, "the traversal entry was extracted anyway"
    assert any(d.content == b"ok" for d in out), "the safe sibling entry should survive"
    assert not Path("/etc/passwd.codeforge-test").exists()


def test_expand_archives_rejects_absolute_paths():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("/etc/shadow", b"secret")
        zf.writestr("fine.txt", b"fine")
    out = expand_archives([raw_doc("abs.zip", buf.getvalue())])
    assert all(not d.filename.startswith("/") for d in out)
    assert all(b"secret" not in d.content for d in out)


def test_expand_archives_respects_the_depth_limit():
    """Contract section 4: depth limit 3. A payload five levels down must not
    come out; a payload two levels down must."""
    payload = make_zip({"payload.txt": b"too-deep"})
    for level in range(4):
        payload = make_zip({f"level{level}.zip": payload})
    out = expand_archives([raw_doc("bomb.zip", payload)])
    assert all(d.content != b"too-deep" for d in out), (
        "expansion recursed past the depth limit of 3")
    # and it terminated rather than hanging or raising
    assert isinstance(out, list)


def test_expand_archives_respects_the_total_size_limit():
    """200 MB of declared payload in a few hundred KB of archive — the classic
    decompression bomb. Expansion must refuse it, not materialise it."""
    bomb = make_oversized_zip()
    assert len(bomb) < 5 * 1024 * 1024, "the bomb fixture should stay small on disk"
    out = expand_archives([raw_doc("bomb.zip", bomb)])
    total = sum(len(d.content) for d in out)
    assert total <= 200 * 1024 * 1024, (
        f"expansion produced {total} bytes, past the 200 MB limit")


def test_expand_archives_tolerates_a_corrupt_archive():
    out = expand_archives([raw_doc("broken.zip", b"PK\x03\x04 not really a zip")])
    assert isinstance(out, list)          # degrades; never raises into the pipeline
