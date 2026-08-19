"""Reranking: score parsing, ordering, thresholding, and soft failure.

The reranker sits on the hot path of every search, so its most important
property is that it can never make search *worse than not having it*. Most of
these tests are about the failure modes: a malformed reply, a truncated reply, a
provider that raises, a provider that invents candidate ids.
"""

from __future__ import annotations

from codeforge.config import Settings
from codeforge.vector.rerank import (LLMReranker, NoopReranker, RerankCandidate,
                                     create_reranker)


class FakeLLM:
    """Returns a canned `complete_json` payload and records the prompt."""

    def __init__(self, payload=None, raises: Exception | None = None):
        self.payload = payload
        self.raises = raises
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system, messages, max_tokens=4096, **kw):
        self.calls.append((system, messages[0]["content"]))
        if self.raises:
            raise self.raises
        return self.payload


def _cands(n=4):
    return [RerankCandidate(id=f"c{i}", text=f"passage number {i}", title=f"Doc {i}",
                            retrieval_score=1.0 - i * 0.1)
            for i in range(1, n + 1)]


# ---------------- noop ------------------------------------------------------
def test_noop_preserves_retrieval_order_and_flags_itself():
    out = NoopReranker().rerank("q", _cands(4), k=3)
    assert [r.id for r in out] == ["c1", "c2", "c3"]
    assert all(r.reranked is False for r in out)


def test_noop_handles_empty_input():
    assert NoopReranker().rerank("q", [], k=5) == []


# ---------------- ordering --------------------------------------------------
def test_reranker_reorders_by_model_score():
    llm = FakeLLM([{"id": 1, "score": 2}, {"id": 2, "score": 9, "why": "direct answer"},
                   {"id": 3, "score": 5}, {"id": 4, "score": 7}])
    out = LLMReranker(llm).rerank("q", _cands(4), k=4)
    assert [r.id for r in out] == ["c2", "c4", "c3", "c1"]
    assert out[0].reason == "direct answer"
    assert all(r.reranked for r in out)
    assert [r.rank for r in out] == [1, 2, 3, 4]


def test_reranker_drops_candidates_below_min_score():
    """Scores rather than a bare ordering is the whole point: a model asked only
    to rank will dutifully rank irrelevant passages, and there is then no signal
    to cut on."""
    llm = FakeLLM([{"id": 1, "score": 9}, {"id": 2, "score": 0},
                   {"id": 3, "score": 1}, {"id": 4, "score": 8}])
    out = LLMReranker(llm, min_score=2.0).rerank("q", _cands(4), k=4)
    assert [r.id for r in out] == ["c1", "c4"]


def test_all_low_scores_still_returns_the_best_one():
    """Returning nothing at all would make a marginal answer impossible; the
    caller can inspect `score` and decide."""
    llm = FakeLLM([{"id": i, "score": 0} for i in range(1, 5)])
    out = LLMReranker(llm, min_score=5.0).rerank("q", _cands(4), k=4)
    assert len(out) == 1


def test_ties_fall_back_to_retrieval_order():
    llm = FakeLLM([{"id": 1, "score": 5}, {"id": 2, "score": 5}, {"id": 3, "score": 5}])
    out = LLMReranker(llm).rerank("q", _cands(3), k=3)
    assert [r.id for r in out] == ["c1", "c2", "c3"]


def test_scores_are_clamped_to_the_scale():
    llm = FakeLLM([{"id": 1, "score": 99}, {"id": 2, "score": -5}])
    out = LLMReranker(llm).rerank("q", _cands(2), k=2)
    assert out[0].score == 10.0


# ---------------- tolerant parsing ------------------------------------------
def test_parses_object_wrapped_arrays_and_string_scores():
    for payload in ({"results": [{"id": 1, "score": "8"}, {"id": 2, "score": "3"}]},
                    {"scores": [{"index": 1, "relevance": 8}, {"index": 2, "relevance": 3}]},
                    [{"candidate": 1, "rating": 8}, {"candidate": 2, "rating": 3}]):
        out = LLMReranker(FakeLLM(payload)).rerank("q", _cands(2), k=2)
        assert [r.id for r in out] == ["c1", "c2"], payload


def test_unscored_candidates_are_kept_but_ranked_last():
    """A truncated reply must not silently discard candidates — the dropped one
    could be the best chunk."""
    llm = FakeLLM([{"id": 2, "score": 9}])
    out = LLMReranker(llm, min_score=0.0).rerank("q", _cands(3), k=3)
    assert out[0].id == "c2"
    assert {r.id for r in out} == {"c1", "c2", "c3"}
    assert "not scored" in [r.reason for r in out if r.id == "c1"][0]


def test_out_of_range_and_garbage_ids_are_ignored():
    llm = FakeLLM([{"id": 99, "score": 10}, {"id": "abc", "score": 10},
                   {"id": 0, "score": 10}, {"id": 2, "score": 7}, "not a dict"])
    out = LLMReranker(llm, min_score=0.0).rerank("q", _cands(3), k=3)
    assert out[0].id == "c2"
    assert all(r.id in {"c1", "c2", "c3"} for r in out)


# ---------------- soft failure ----------------------------------------------
def test_provider_exception_falls_back_to_retrieval_order():
    out = LLMReranker(FakeLLM(raises=RuntimeError("boom"))).rerank("q", _cands(3), k=2)
    assert [r.id for r in out] == ["c1", "c2"]
    assert all(r.reranked is False for r in out)


def test_unusable_reply_falls_back_to_retrieval_order():
    for payload in (None, "just prose", [], {}, [{"nope": 1}]):
        out = LLMReranker(FakeLLM(payload)).rerank("q", _cands(3), k=2)
        assert [r.id for r in out] == ["c1", "c2"], payload


def test_single_candidate_skips_the_model_entirely():
    llm = FakeLLM([{"id": 1, "score": 1}])
    out = LLMReranker(llm).rerank("q", _cands(1), k=5)
    assert len(out) == 1 and llm.calls == []


# ---------------- prompt shape ----------------------------------------------
def test_prompt_includes_query_titles_and_is_length_capped():
    llm = FakeLLM([{"id": 1, "score": 5}])
    cands = [RerankCandidate(id="c1", text="X" * 5000, title="Long Doc")]
    LLMReranker(llm, max_chars=100).rerank("the user question", cands + _cands(2), k=2)
    _system, prompt = llm.calls[0]
    assert "the user question" in prompt
    assert "Long Doc" in prompt
    assert "X" * 101 not in prompt          # truncated to max_chars


def test_candidate_pool_is_capped():
    llm = FakeLLM([{"id": i, "score": 5} for i in range(1, 31)])
    LLMReranker(llm, max_candidates=5).rerank("q", _cands(30), k=3)
    _system, prompt = llm.calls[0]
    assert "[5]" in prompt and "[6]" not in prompt


# ---------------- factory ---------------------------------------------------
def test_factory_returns_noop_when_disabled_or_misconfigured(tmp_path):
    base = dict(_env_file=None, data_dir=tmp_path)
    assert create_reranker(Settings(**base, rerank_provider="none"), FakeLLM()).name == "noop"
    assert create_reranker(Settings(**base, rerank_provider="llm"), None).name == "noop"
    assert create_reranker(Settings(**base, rerank_provider="bogus"), FakeLLM()).name == "noop"


def test_factory_disables_reranking_for_the_mock_llm(tmp_path):
    """A deterministic mock's relevance judgements are noise dressed up as
    signal, and the offline stack must keep working."""
    s = Settings(_env_file=None, data_dir=tmp_path, rerank_provider="llm",
                 llm_provider="mock")
    assert create_reranker(s, FakeLLM()).name == "noop"


def test_factory_builds_llm_reranker_with_settings(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path, rerank_provider="llm",
                 llm_provider="anthropic", rerank_candidates=12,
                 rerank_min_score=4.5, rerank_max_chars=333)
    rr = create_reranker(s, FakeLLM())
    assert isinstance(rr, LLMReranker)
    assert (rr.max_candidates, rr.min_score, rr.max_chars) == (12, 4.5, 333)


# ---------------- passage fitting -------------------------------------------
# A chunk is routinely longer than the per-candidate budget, so *which* part of
# it the reranker gets to see decides the score. These pin the behaviour that a
# relevant sentence low down in a passage is still shown.
def test_long_passage_keeps_the_window_the_query_is_about():
    from codeforge.vector.rerank import fit_passage

    text = ("Northwind Platform service level agreement. " * 20
            + "unrelated filler about billing. " * 60
            + "The recovery time objective (RTO) is 4 hours for the Freight API. "
            + "more unrelated filler. " * 60)
    out = fit_passage(text, "What is the recovery time objective for the Freight API?",
                      600)
    assert len(out) <= 600
    assert "recovery time objective (RTO) is 4 hours" in out
    # The opening is kept too: it is what identifies the document.
    assert out.startswith("Northwind Platform service level agreement.")


def test_fit_passage_returns_short_text_untouched():
    from codeforge.vector.rerank import fit_passage

    assert fit_passage("  short passage  ", "anything", 1200) == "short passage"


def test_fit_passage_falls_back_to_head_when_nothing_matches():
    from codeforge.vector.rerank import fit_passage

    out = fit_passage("X" * 5000, "the user question", 300)
    assert out == "X" * 300


def test_reranker_shows_the_relevant_window_to_the_model():
    llm = FakeLLM([{"id": 1, "score": 9}, {"id": 2, "score": 1}])
    buried = RerankCandidate(
        id="c1", title="SLA",
        text="Availability commitment. " * 40 + "The RTO is 4 hours. " + "tail " * 200)
    LLMReranker(llm, max_chars=400).rerank("what is the RTO", [buried] + _cands(1), k=2)
    _system, prompt = llm.calls[0]
    assert "The RTO is 4 hours." in prompt
