"""The code generator must never write a partial file: large files are edited
with SEARCH/REPLACE blocks, and files that contain ``` are fenced safely."""

from __future__ import annotations

import pytest

from codeforge.agents.generator import (WHOLE_FILE_LIMIT, CodeGenerator, _extract_code_block,
                                        apply_edit_blocks, fence_for)


class _Ctx:
    snippets: list = []

    def as_prompt(self, max_chars=0):
        return ""


class _Retriever:
    def retrieve(self, *a, **kw):
        return _Ctx()

    def dependents_of_file(self, *a, **kw):
        return []


class _LLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, system, messages, **kw):
        self.prompts.append((system, messages[-1]["content"]))
        return self.reply(system, messages[-1]["content"]) if callable(self.reply) else self.reply


def _gen(llm):
    return CodeGenerator(llm, _Retriever(), executor=None)


PLAN = {"goal": "g", "summary": "s"}
CHANGE = {"path": "README.md", "action": "modify", "reason": "r"}


def test_fence_is_longer_than_any_fence_in_the_file():
    assert fence_for("plain") == "```"
    assert fence_for("x\n```py\ncode\n```\n") == "````"
    assert fence_for("`````") == "``````"


def test_a_readme_with_code_samples_survives_a_rewrite():
    readme = "# T\n\n```bash\npip install x\n```\n\nMore text.\n\n```py\nprint(1)\n```\nEnd.\n"
    new = readme + "Added line.\n"
    llm = _LLM(lambda system, user: f"````markdown\n{new}````\n")
    out = _gen(llm)._generate("r", PLAN, CHANGE, readme)
    assert out == new
    assert "fenced with ````" in llm.prompts[0][1]


def test_a_reply_split_by_the_files_own_fences_is_refused():
    readme = "a\n```\ncode\n```\nb\n"
    # the old regex took the longest ``` block — a fragment of the file
    with pytest.raises(ValueError, match="fence the file itself contains"):
        _gen(_LLM(f"```\n{readme}```\n"))._generate("r", PLAN, CHANGE, readme)


def test_a_cut_off_reply_is_refused_not_written():
    with pytest.raises(ValueError, match="cut off"):
        _extract_code_block("```python\ndef f():\n    return 1\n")


def test_large_files_are_edited_not_rewritten():
    big = "\n".join(f"line {i}" for i in range(6000)) + "\n"
    assert len(big) > WHOLE_FILE_LIMIT
    reply = ("<<<<<<< SEARCH\nline 4000\nline 4001\n=======\nline 4000\nNEW\nline 4001\n"
             ">>>>>>> REPLACE")
    llm = _LLM(reply)
    out = _gen(llm)._generate("r", PLAN, {**CHANGE, "path": "big.py"}, big)
    assert llm.prompts[0][0].startswith("TASK:edit")
    assert big[-40:] in llm.prompts[0][1]            # the model saw the whole file
    assert out.count("\n") == big.count("\n") + 1     # nothing lost, one line added
    assert "line 4000\nNEW\nline 4001" in out and out.endswith("line 5999\n")


def test_edit_blocks_must_match_exactly_once():
    text = "a\nb\nc\nb\n"
    with pytest.raises(ValueError, match="ambiguous"):
        apply_edit_blocks(text, "<<<<<<< SEARCH\nb\n=======\nB\n>>>>>>> REPLACE")
    with pytest.raises(ValueError, match="not found"):
        apply_edit_blocks(text, "<<<<<<< SEARCH\nzzz\n=======\nB\n>>>>>>> REPLACE")
    assert apply_edit_blocks(text, "<<<<<<< SEARCH\nc\nb\n=======\nC\n>>>>>>> REPLACE") \
        == "a\nb\nC\n"
    # trailing whitespace in the model's copy is tolerated
    assert apply_edit_blocks("x = 1   \ny\n",
                             "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE") \
        == "x = 2\ny\n"


def test_absurdly_large_files_are_refused():
    huge = "x\n" * 400_000
    with pytest.raises(ValueError, match="too large"):
        _gen(_LLM(""))._generate("r", PLAN, {**CHANGE, "path": "h.py"}, huge)


def test_large_diffs_are_reviewed_in_full_not_cut_at_50kb():
    from codeforge.agents.reviewer import CHUNK_CHARS, Reviewer, split_diff
    files = []
    for n in range(6):
        body = "".join(f"+line {n}-{i}\n" for i in range(1500))
        files.append(f"diff --git a/f{n}.py b/f{n}.py\n--- a/f{n}.py\n+++ b/f{n}.py\n"
                     f"@@ -0,0 +1,1500 @@\n{body}")
    diff = "".join(files)
    assert len(diff) > 2 * CHUNK_CHARS
    chunks = split_diff(diff)
    assert all(len(c) <= CHUNK_CHARS for c in chunks)
    assert "".join(chunks) == diff                                  # nothing dropped

    seen = []

    class L:
        def complete_json(self, system, messages, max_tokens=0):
            text = messages[-1]["content"]
            seen.append(text)
            bad = "+line 5-1499" in text                            # the very last line
            return {"verdict": "request_changes" if bad else "approve", "score": 3 if bad else 9,
                    "findings": [{"severity": "high", "file": "f5.py", "line": 1500,
                                  "issue": "x"}] if bad else [], "summary": "ok"}

    review = Reviewer(L()).review({"summary": "s"}, diff, {})
    assert len(seen) == len(chunks) > 1
    assert review["verdict"] == "request_changes" and review["score"] == 3
    assert review["findings"][0]["file"] == "f5.py"


def test_one_huge_file_is_split_on_hunks():
    from codeforge.agents.reviewer import split_diff
    hunks = "".join(f"@@ -{i},1 +{i},1 @@\n-a{i}\n+b{i}{'x' * 900}\n" for i in range(200))
    diff = "diff --git a/big.py b/big.py\n--- a/big.py\n+++ b/big.py\n" + hunks
    chunks = split_diff(diff, limit=20000)
    assert len(chunks) > 1 and all(c.startswith("diff --git a/big.py") for c in chunks)
    body = "".join(c.split("+++ b/big.py\n", 1)[1] for c in chunks)
    assert body.count("@@ -") == 200
