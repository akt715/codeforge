"""Structure-aware chunking: atomicity, overlap, sizing, code splitting.

These tests encode the properties the chunker exists to guarantee. Each one
corresponds to a way the previous character-window chunker silently corrupted
retrieval, so a regression here is a real quality regression, not a style nit.
"""

from __future__ import annotations

from codeforge.vector.chunking import (ChunkConfig, chunk_document, count_tokens,
                                       detect_kind, truncate_tokens)


def _md(sections: int = 4, para_repeat: int = 6) -> str:
    para = ("Gradient descent steps against the gradient of the loss. "
            "The learning rate controls how far each step moves. ") * para_repeat
    out = "# Optimization\n\n"
    for i in range(1, sections + 1):
        out += f"## Section {i}\n\n{para}\n\n```python\ndef step_{i}(w, g, lr):\n\n"
        out += f"    return w - lr * g  # {i}\n```\n\n"
    return out


# ---------------- token counting -------------------------------------------
def test_count_tokens_and_truncate_are_consistent():
    text = "the quick brown fox " * 50
    n = count_tokens(text)
    assert n > 0
    cut = truncate_tokens(text, 20)
    assert count_tokens(cut) <= 20
    assert text.startswith(cut[:10])


def test_detect_kind_by_extension():
    assert detect_kind("docs/en.md") == ("prose", "")
    assert detect_kind("code/main.py") == ("code", "python")
    assert detect_kind("code/main.rs") == ("code", "rust")
    assert detect_kind("code/main.jl") == ("code", "julia")
    assert detect_kind("nb.ipynb") == ("notebook", "python")
    assert detect_kind("", lang="markdown") == ("prose", "")


# ---------------- atomicity -------------------------------------------------
def test_fenced_code_blocks_are_never_split_across_chunks():
    """The single worst chunking failure: half a code block in each of two
    chunks. Neither is runnable and neither is retrievable as code."""
    chunks = chunk_document(_md(sections=6), title="L", path="docs/en.md")
    assert len(chunks) > 1
    for c in chunks:
        assert c.body.count("```") % 2 == 0, f"unbalanced fence in chunk {c.index}"


def test_blank_line_inside_a_fence_does_not_end_the_block():
    text = "# T\n\nintro\n\n```python\ndef f():\n\n    return 1\n```\n\nafter\n"
    chunks = chunk_document(text, title="T")
    joined = "\n".join(c.body for c in chunks)
    assert "def f():\n\n    return 1" in joined


def test_tables_stay_intact():
    rows = "\n".join(f"| r{i} | v{i} |" for i in range(40))
    text = f"# T\n\n| a | b |\n| - | - |\n{rows}\n\ntrailing prose.\n"
    chunks = chunk_document(text, title="T")
    holder = [c for c in chunks if "| r0 |" in c.body][0]
    assert "| r39 |" in holder.body


def test_oversized_fence_is_split_but_each_piece_stays_valid_markdown():
    body = "\n".join(f"    x{i} = compute_value({i})" for i in range(1200))
    text = f"# T\n\n```python\ndef huge():\n{body}\n```\n"
    chunks = chunk_document(text, title="T", config=ChunkConfig(max_tokens=400))
    assert len(chunks) > 1
    for c in chunks:
        assert c.body.count("```") % 2 == 0
        assert "```python" in c.body      # language tag preserved on every piece


# ---------------- overlap ---------------------------------------------------
def test_overlap_is_a_verbatim_slice_of_the_previous_chunk():
    """Overlap must be copied out of the source, not reassembled.

    Re-joining split sentences with spaces was the original bug: it flattened
    newlines, so a fence opener ended up inline and the mangled text was what
    got embedded.
    """
    section = ("Sentence one explains the idea in some detail. "
               "Sentence two adds a qualification worth keeping. "
               "Sentence three closes the thought properly. ") * 4
    doc = "# T\n\n" + "".join(f"## S{i}\n\n{section}\n\n" for i in range(1, 7))
    chunks = chunk_document(doc, title="T",
                            config=ChunkConfig(target_tokens=120, overlap_tokens=30))
    assert len(chunks) > 2
    overlapping = 0
    for prev, nxt in zip(chunks, chunks[1:]):
        head = nxt.body[:40]
        if head and head in prev.body:
            overlapping += 1
    assert overlapping >= 1, "expected at least one chunk to carry a verbatim tail"


def test_overlap_never_starts_inside_a_code_fence():
    chunks = chunk_document(_md(sections=8), title="L", path="docs/en.md",
                            config=ChunkConfig(target_tokens=200, overlap_tokens=50))
    for c in chunks:
        assert not c.body.lstrip().startswith("```"), \
            f"chunk {c.index} begins with an orphaned fence"


# ---------------- structure / context --------------------------------------
def test_heading_path_and_contextual_prefix():
    text = "# Lesson\n\nintro text here to pad the chunk out a little.\n\n" \
           "## Deep Dive\n\n### Details\n\n" + ("Body sentence. " * 60)
    chunks = chunk_document(text, title="Lesson 03.05: Loss", path="docs/en.md",
                            extra_context="Phase 3 · Build · Python")
    last = chunks[-1]
    assert "Lesson 03.05: Loss" in last.context
    assert "Phase 3 · Build · Python" in last.context
    assert "Deep Dive" in last.context
    # the prefix rides on `text` (embedded) but not on `body` (quoted evidence)
    assert last.context not in last.body
    assert last.text.startswith(last.context)


def test_contextualize_off_yields_no_prefix():
    chunks = chunk_document("# T\n\n" + "word " * 400, title="T",
                            config=ChunkConfig(contextualize=False))
    assert all(c.context == "" for c in chunks)
    assert all(c.text == c.body for c in chunks)


def test_char_offsets_map_back_into_the_source():
    """`KnowledgeService._chunk_body` slices the original document by these
    offsets, so an offset past the end silently truncates retrieved evidence."""
    text = _md(sections=5)
    for c in chunk_document(text, title="T", path="docs/en.md"):
        assert 0 <= c.start_char <= len(text)
        assert c.start_char < c.end_char <= len(text) + 2


def test_sizing_respects_the_target_and_merges_runts():
    cfg = ChunkConfig(target_tokens=256, max_tokens=400, min_tokens=40,
                      overlap_tokens=0)
    chunks = chunk_document(_md(sections=8), title="T", path="docs/en.md", config=cfg)
    assert len(chunks) > 2
    # only the final chunk may fall below min_tokens (nothing left to merge into)
    for c in chunks[:-1]:
        assert c.tokens >= cfg.min_tokens, f"runt chunk {c.index}: {c.tokens} tokens"
    for c in chunks:
        assert c.tokens <= cfg.max_tokens + cfg.overlap_tokens + 40


def test_empty_and_whitespace_documents_yield_nothing():
    assert chunk_document("") == []
    assert chunk_document("   \n\n \t ") == []


def test_single_short_document_is_one_chunk():
    chunks = chunk_document("# T\n\nOne short paragraph.", title="T")
    assert len(chunks) == 1 and chunks[0].index == 0


# ---------------- code chunking --------------------------------------------
def test_python_splits_on_definition_boundaries():
    src = "".join(f"def fn_{i}(x):\n    " + "y = x + 1\n    " * 40 + "return y\n\n\n"
                  for i in range(6))
    chunks = chunk_document(src, path="code/main.py", config=ChunkConfig(target_tokens=300))
    assert len(chunks) > 1
    for c in chunks:
        assert c.kind == "code" and c.lang == "python"
        assert c.start_line >= 1 and c.end_line >= c.start_line
    assert any("fn_0" in c.symbol for c in chunks)


def test_nested_defs_stay_with_their_parent():
    src = ("class Outer:\n    def a(self):\n        def inner():\n            return 1\n"
           "        return inner()\n\n\ndef top():\n    return 2\n")
    chunks = chunk_document(src, path="code/x.py")
    holder = [c for c in chunks if "class Outer" in c.body][0]
    assert "def inner" in holder.body        # not promoted to its own chunk


def test_code_symbols_detected_across_languages():
    cases = {
        "code/a.rs": ("pub fn forward(x: f32) -> f32 { x }\n\nstruct Layer { w: u8 }\n",
                      ("forward", "Layer")),
        "code/a.jl": ("function relu(x)\n    max(0, x)\nend\n\nstruct Dense\n    w\nend\n",
                      ("relu", "Dense")),
        "code/a.ts": ("export function train(m: M): void {}\n\nexport class Trainer {}\n",
                      ("train", "Trainer")),
        "code/a.go": ("func Train(m int) {}\n\ntype Model struct{}\n", ("Train", "Model")),
    }
    for path, (src, expected) in cases.items():
        symbols = " ".join(c.symbol for c in chunk_document(src, path=path))
        for name in expected:
            assert name in symbols, f"{path}: missing symbol {name} in {symbols!r}"


def test_unknown_language_still_chunks_without_raising():
    chunks = chunk_document("some ; weird :: syntax\n" * 200, path="code/x.zzz")
    assert chunks and all(c.body.strip() for c in chunks)


def test_notebook_is_converted_to_prose_with_fenced_cells():
    nb = ('{"cells":[{"cell_type":"markdown","source":["# Title\\n","text\\n"]},'
          '{"cell_type":"code","source":["import numpy as np\\n","x = 1\\n"]}]}')
    chunks = chunk_document(nb, path="nb.ipynb")
    joined = "\n".join(c.body for c in chunks)
    assert "import numpy as np" in joined and "```" in joined
    assert all(c.kind == "notebook" for c in chunks)


def test_malformed_notebook_falls_back_to_text_chunking():
    chunks = chunk_document("{not valid json at all", path="nb.ipynb")
    assert chunks and "not valid json" in chunks[0].body


# ---------------- metadata --------------------------------------------------
def test_to_meta_is_json_safe_and_complete():
    import json
    chunk = chunk_document(_md(sections=3), title="T", path="docs/en.md")[0]
    meta = chunk.to_meta()
    json.dumps(meta)                          # must not raise
    for key in ("index", "heading_path", "start_char", "end_char", "citation", "tokens"):
        assert key in meta


def test_citation_includes_section_and_lines():
    prose = chunk_document("# A\n\n## B\n\n" + "text " * 200, title="T")[-1]
    assert "B" in prose.citation()
    code = chunk_document("def alpha():\n    return 1\n", path="code/a.py")[0]
    assert "alpha" in code.citation() and "1-" in code.citation()
