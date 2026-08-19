"""Grounded answers: citation wiring, quote verification, abstention.

The mock LLM cannot produce a real answer, so these drive `AnswerService` with a
scripted provider. That is the point — what is under test is the contract around
the model (what gets cited, what gets verified, what gets refused), not the
model's prose.
"""

from __future__ import annotations

import json

import pytest

from codeforge.answers import AnswerService, _locate_quote


class ScriptedLLM:
    """LLM stand-in that replays one canned JSON reply and records the prompt."""

    def __init__(self, payload, *, fail: bool = False):
        self.payload = payload
        self.fail = fail
        self.prompts: list[str] = []

    def complete_json(self, system, messages, max_tokens=4096, retries=2):
        self.prompts.append(messages[-1]["content"])
        if self.fail:
            raise RuntimeError("provider exploded")
        return json.loads(json.dumps(self.payload))     # defensive copy


@pytest.fixture
def kb(container):
    knowledge = container.knowledge
    knowledge.add("org", "Retry policy",
                  "Payments are retried three times with exponential backoff. "
                  "After the third failure the charge is parked for review.",
                  source={"type": "crawl", "url": "https://docs.example.com/retries"})
    knowledge.add("org", "Refund policy",
                  "Refunds are issued to the original card within five business days.",
                  source={"type": "crawl", "url": "https://docs.example.com/refunds"})
    return knowledge


# ---------------- quote verification ----------------------------------------

def test_locate_quote_ignores_whitespace_and_typography():
    passage = "Gradient tracking\n\nTensors  with requires_grad=True are ‘tracked’."
    start, _ = _locate_quote("Tensors with requires_grad=True are 'tracked'.", passage)
    assert start >= 0

    # The span is in the original text's coordinates, so slicing it back out
    # returns the real stored characters — that is what makes highlighting safe.
    start, end = _locate_quote("Tensors  with requires_grad=True", passage)
    assert passage[start:end] == "Tensors  with requires_grad=True"


def test_locate_quote_spans_across_original_line_breaks():
    passage = "Retries are capped\nat three attempts."
    start, end = _locate_quote("Retries are capped at three attempts.", passage)
    assert passage[start:end] == "Retries are capped\nat three attempts."


def test_locate_quote_rejects_paraphrase():
    passage = "Payments are retried three times with exponential backoff."
    assert _locate_quote("Payments retry thrice using backoff.", passage) == (-1, -1)
    assert _locate_quote("", passage) == (-1, -1)


# ---------------- answering ---------------------------------------------------

def test_answer_cites_and_verifies_quote(kb, container):
    llm = ScriptedLLM({
        "answered": True,
        "answer": "Payments are retried three times [1].",
        "citations": [{"n": 1, "quote": "Payments are retried three times"}],
    })
    result = AnswerService(kb, llm, container.settings).ask("how many payment retries?")

    assert result.answered is True
    cited = result.cited_sources
    assert len(cited) == 1
    assert cited[0].quote_verified is True
    assert cited[0].quote_offset >= 0
    assert cited[0].url == "https://docs.example.com/retries"
    assert result.warnings == []
    # every source carries the provenance a reader needs to open the original
    assert all(s.chunk_id and s.title for s in result.sources)


def test_unverifiable_quote_is_flagged_not_hidden(kb, container):
    llm = ScriptedLLM({
        "answered": True,
        "answer": "Payments are retried seven times [1].",
        "citations": [{"n": 1, "quote": "Payments are retried seven times"}],
    })
    result = AnswerService(kb, llm, container.settings).ask("payment retries?")

    source = result.cited_sources[0]
    assert source.quote == "Payments are retried seven times"
    assert source.quote_verified is False
    assert any("not found verbatim" in w for w in result.warnings)


def test_dangling_citation_marker_is_stripped(kb, container):
    llm = ScriptedLLM({
        "answered": True,
        "answer": "Payments are retried three times [1] and audited [9].",
        "citations": [{"n": 1, "quote": "Payments are retried three times"}],
    })
    result = AnswerService(kb, llm, container.settings).ask("payment retries?")

    assert "[9]" not in result.answer
    assert "[1]" in result.answer
    assert any("no matching source" in w for w in result.warnings)


def test_abstains_when_nothing_retrieved(container):
    llm = ScriptedLLM({"answered": True, "answer": "Should never be called."})
    result = AnswerService(container.knowledge, llm, container.settings).ask(
        "what is the capital of France?")

    assert result.answered is False
    assert result.sources == []
    assert llm.prompts == []            # no passages ⇒ no spend on synthesis


def test_model_abstention_is_preserved(kb, container):
    llm = ScriptedLLM({
        "answered": False,
        "answer": "The knowledge base does not cover payroll.",
        "citations": [],
    })
    result = AnswerService(kb, llm, container.settings).ask("how is payroll run?")

    assert result.answered is False
    assert "does not cover" in result.answer
    assert result.sources                # passages still returned for inspection


def test_uncited_answer_is_warned(kb, container):
    llm = ScriptedLLM({"answered": True, "answer": "Retries happen.", "citations": []})
    result = AnswerService(kb, llm, container.settings).ask("payment retries?")

    assert any("ungrounded" in w for w in result.warnings)


def test_llm_failure_degrades_to_passages(kb, container):
    llm = ScriptedLLM({}, fail=True)
    result = AnswerService(kb, llm, container.settings).ask("payment retries?")

    assert result.answered is False
    assert result.sources                        # passages survive the failure
    assert any("llm error" in w for w in result.warnings)


def test_prompt_numbers_passages_for_citation(kb, container):
    llm = ScriptedLLM({"answered": True, "answer": "x [1]",
                       "citations": [{"n": 1, "quote": "Payments are retried"}]})
    AnswerService(kb, llm, container.settings).ask("payment retries?")

    prompt = llm.prompts[0]
    assert "[1]" in prompt and "Question: payment retries?" in prompt


def test_empty_query_short_circuits(container):
    llm = ScriptedLLM({"answered": True, "answer": "nope"})
    result = AnswerService(container.knowledge, llm, container.settings).ask("   ")

    assert result.answered is False and llm.prompts == []


# ---------------- API ---------------------------------------------------------

def test_ask_endpoint_returns_sources_with_urls(client, container, kb, monkeypatch):
    monkeypatch.setattr(
        container.answers, "llm",
        ScriptedLLM({"answered": True,
                     "answer": "Three times [1].",
                     "citations": [{"n": 1,
                                    "quote": "Payments are retried three times"}]}))
    body = client.post("/api/knowledge/ask",
                       json={"query": "payment retries?", "k": 4}).json()

    assert body["answered"] is True
    assert body["cited"] == [1]
    source = next(s for s in body["sources"] if s["n"] == 1)
    assert source["url"] == "https://docs.example.com/retries"
    assert source["quote_verified"] is True
    assert source["excerpt"]
    assert body["strategy"]["embedder"]


def test_ask_endpoint_rejects_unknown_scope(client):
    resp = client.post("/api/knowledge/ask", json={"query": "x", "scopes": ["nope"]})
    assert resp.status_code == 422


def test_passage_window_follows_the_question_not_the_first_2400_chars():
    """A fact late in a neighbour-expanded passage must still reach the model.

    Regression: passages were head-truncated into the synthesis prompt, so a
    long document whose answer sat past the budget produced a confident
    "the knowledge base does not cover this" — the most expensive wrong answer
    this service can give, because it is indistinguishable from a correct one.
    """
    from codeforge.answers import AnswerService, MAX_PASSAGE_CHARS

    long_body = ("Availability commitment and scheduled maintenance. " * 60
                 + "The recovery time objective is 4 hours for the Freight API. "
                 + "Rate limits and burst allowances. " * 60)
    assert len(long_body) > MAX_PASSAGE_CHARS

    source = AnswerService._to_source(1, {
        "title": "SLA.pdf", "section": "", "text": long_body, "score": 9.0})
    prompt = AnswerService._prompt(None, "what is the recovery time objective?",
                                   [source])
    assert "recovery time objective is 4 hours" in prompt
    assert len(prompt) < len(long_body)        # still budgeted, just aimed better


# ---------------- citation repair -------------------------------------------
# Weaker models routinely return a factually correct answer with no markers.
# The service must not simply report that as ungrounded when one cheap retry
# recovers the citations — nor may that retry become a second chance to write a
# different answer.
class TwoTurnLLM:
    """Replays one payload per call, in order, recording every prompt."""

    def __init__(self, *payloads, fail_second: bool = False):
        self.payloads = list(payloads)
        self.fail_second = fail_second
        self.prompts: list[str] = []

    def complete_json(self, system, messages, max_tokens=4096, retries=2):
        self.prompts.append(messages[-1]["content"])
        if self.fail_second and len(self.prompts) > 1:
            raise RuntimeError("provider exploded")
        return json.loads(json.dumps(self.payloads[min(len(self.prompts) - 1,
                                                       len(self.payloads) - 1)]))


UNCITED = {"answered": True, "citations": [],
           "answer": "Payments are retried three times with exponential backoff."}


def test_uncited_answer_is_repaired_into_a_cited_one(kb):
    llm = TwoTurnLLM(UNCITED, {
        "answer": "Payments are retried three times with exponential backoff. [1]",
        "citations": [{"n": 1, "quote": "Payments are retried three times with "
                                        "exponential backoff."}]})
    result = AnswerService(kb, llm).ask("how many payment retries?", scopes=["org"])

    assert len(llm.prompts) == 2                      # the repair pass ran
    assert result.answered and result.cited_sources
    assert result.cited_sources[0].quote_verified
    assert result.citations_repaired          # reported as a fact, not a warning
    assert "ungrounded" not in " ".join(result.warnings)
    assert result.to_dict()["citations_repaired"] is True


def test_repair_that_rewrites_the_answer_is_rejected(kb):
    llm = TwoTurnLLM(UNCITED, {
        # Same topic, different claim: this is the failure mode the guard exists
        # for — a "repair" that quietly changes what the system asserted.
        "answer": "Payments are retried five times, then refunded in full. [1]",
        "citations": [{"n": 1, "quote": "Payments are retried three times with "
                                        "exponential backoff."}]})
    result = AnswerService(kb, llm).ask("how many payment retries?", scopes=["org"])

    assert result.answer == UNCITED["answer"]
    assert not result.cited_sources
    assert any("ungrounded" in w for w in result.warnings)


def test_repair_failure_leaves_the_original_answer_intact(kb):
    llm = TwoTurnLLM(UNCITED, fail_second=True)
    result = AnswerService(kb, llm).ask("how many payment retries?", scopes=["org"])

    assert result.answered
    assert result.answer == UNCITED["answer"]
    assert any("ungrounded" in w for w in result.warnings)


def test_an_already_cited_answer_costs_no_extra_call(kb):
    llm = TwoTurnLLM({
        "answered": True,
        "answer": "Payments are retried three times. [1]",
        "citations": [{"n": 1, "quote": "Payments are retried three times with "
                                        "exponential backoff."}]})
    AnswerService(kb, llm).ask("how many payment retries?", scopes=["org"])
    assert len(llm.prompts) == 1
