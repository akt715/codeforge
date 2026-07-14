"""RetrievedContext.as_prompt renders snippets in INSERTION order under a
block-aligned budget. Callers that need dependency snippets to survive a tight
window (the generator) prepend them via dependents_of_file; as_prompt must NOT
globally re-sort — a priority sort once let the top hit's call-graph neighbors
crowd every other topic out of code_search context (one frontend util's four
callers consumed the whole 10k window on a broad architecture query)."""

from __future__ import annotations

from codeforge.agents.retriever import RetrievedContext


def _snip(path: str, text: str, priority: int = 0) -> dict:
    return {"path": path, "start_line": 1, "end_line": 1, "text": text,
            "why": "test", "priority": priority}


def test_insertion_order_is_preserved_regardless_of_priority_tags():
    ctx = RetrievedContext(query="q", snippets=[
        _snip("first_vector_hit.py", "a", 0),
        _snip("expansion_neighbor.py", "b", 2),   # tag must NOT promote it
        _snip("second_vector_hit.py", "c", 0),
    ])
    out = ctx.as_prompt(max_chars=10000)
    assert (out.index("first_vector_hit.py")
            < out.index("expansion_neighbor.py")
            < out.index("second_vector_hit.py"))


def test_prepended_dependents_survive_a_tight_budget():
    # The generator prepends dependents_of_file snippets; under a budget that
    # fits one block, the prepended caller wins — by position, not by sort.
    big = "X" * 500
    ctx = RetrievedContext(query="q", snippets=[
        _snip("caller.py", big, 2),      # prepended by the generator
        _snip("vector_hit.py", big, 0),
    ])
    out = ctx.as_prompt(max_chars=600)
    assert "caller.py" in out
    assert "vector_hit.py" not in out


def test_budget_stops_at_block_boundary_not_mid_snippet():
    big = "Y" * 400
    ctx = RetrievedContext(query="q", snippets=[
        _snip("a.py", big), _snip("b.py", big), _snip("c.py", big),
    ])
    out = ctx.as_prompt(max_chars=900)
    # two full blocks fit; the third must be dropped entirely, never truncated
    # into a half-snippet that misleads the model
    assert "a.py" in out and "b.py" in out and "c.py" not in out


def test_diverse_topics_share_the_window():
    """Regression for the code_search gutting: many same-symbol neighbors must
    not evict distinct vector hits that arrived earlier."""
    blk = "Z" * 300
    snippets = [_snip("auth/routes.py", blk, 0),
                _snip("app_server/service.py", blk, 0)]
    snippets += [_snip(f"frontend/caller_{i}.ts", blk, 2) for i in range(6)]
    ctx = RetrievedContext(query="q", snippets=snippets)
    out = ctx.as_prompt(max_chars=1400)
    assert "auth/routes.py" in out
    assert "app_server/service.py" in out
