"""RetrievedContext.as_prompt must emit high-priority (graph-expansion) snippets
first so they survive the generator's tight char budget. Measured on beam/
OpenHands, enabling expansion raises how often a modified symbol's callers are
in-context — but only if those caller snippets aren't the first thing truncated."""

from __future__ import annotations

from codeforge.agents.retriever import RetrievedContext


def _snip(path: str, text: str, priority: int) -> dict:
    return {"path": path, "start_line": 1, "end_line": 1, "text": text,
            "why": "test", "priority": priority}


def test_higher_priority_snippets_come_first():
    ctx = RetrievedContext(query="q", snippets=[
        _snip("a.py", "vector-hit", 0),
        _snip("caller.py", "CALLER-BODY", 2),   # a caller of the edited symbol
        _snip("b.py", "callee", 1),
    ])
    out = ctx.as_prompt(max_chars=10000)
    # priority 2 (caller) precedes priority 1 (callee) precedes 0 (vector hit)
    assert out.index("caller.py") < out.index("b.py") < out.index("a.py")


def test_caller_survives_a_tight_budget_that_drops_low_priority():
    # Budget only fits ~one block. The caller (priority 2) must win over the
    # vector hit (priority 0), which is exactly the reversal that makes
    # expansion pay off under truncation.
    big = "X" * 500
    ctx = RetrievedContext(query="q", snippets=[
        _snip("vec.py", big, 0),
        _snip("caller.py", big, 2),
    ])
    out = ctx.as_prompt(max_chars=600)
    assert "caller.py" in out
    assert "vec.py" not in out


def test_stable_within_a_priority_tier():
    ctx = RetrievedContext(query="q", snippets=[
        _snip("first.py", "1", 0),
        _snip("second.py", "2", 0),
    ])
    out = ctx.as_prompt(max_chars=10000)
    assert out.index("first.py") < out.index("second.py")
