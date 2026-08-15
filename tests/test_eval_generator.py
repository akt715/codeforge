"""Dataset generation and the judge substrate, entirely offline.

Both components exist to produce numbers other people will act on, so what is
under test here is not the model's prose — it is the contract around the model:
which candidates get thrown away, what a seed guarantees, what happens when the
provider returns rubbish, and whether an unavailable judge stays honestly
unavailable instead of quietly scoring zeros.

The LLM is a scripted fake that derives its answers from the prompt it was
given, so a case that survives validation survived it for the real reason.
"""

from __future__ import annotations

import re
import types

import pytest

from codeforge.eval.generator import (DatasetGenerator, QA_SYSTEM, SUPPORT_THRESHOLD,
                                      TOOL_SYSTEM, UNANSWERABLE_SYSTEM,
                                      _is_duplicate, _support_fraction)
from codeforge.eval.judge import Judge, JudgeError, NoopJudge, create_judge
from codeforge.eval.types import (CORRECTNESS, HALLUCINATION, TOOL_CORRECTNESS)
from codeforge.llm.base import LLMError

_TITLE_RE = re.compile(r"^Document: (.*)$", re.M)
_PASSAGE_RE = re.compile(r"Passage:\n(.*?)\n\nWrite one question", re.S)

UNANSWERABLE_PAYLOAD = {"questions": [
    {"question": "What discount applies to platinum-tier annual subscriptions?",
     "why_unanswerable": "tiers are never priced"},
    {"question": "How long does settlement take for merchants incorporated in Chile?",
     "why_unanswerable": "no per-country settlement times"},
    {"question": "Which regulator signed off on the chargeback workflow?",
     "why_unanswerable": "regulators are never named"},
    {"question": "What is the cost per invoice for high-volume resellers?",
     "why_unanswerable": "no reseller pricing"},
]}


class FakeLLM:
    """Scripted provider that answers from the prompt it is shown.

    Grounded answers are copied verbatim out of the passage in the prompt, which
    is what lets the validation tests below mean something: a case only passes
    the support check because the text really is in its source chunk, not
    because the fake was written to be agreeable.
    """

    name = "fake"

    def __init__(self, *, qa=None, unanswerable=None, tool=None,
                 raise_on: set[int] | None = None, junk_on: set[int] | None = None):
        self.qa = qa                      # callable(prompt) -> dict, or a dict
        self.unanswerable = unanswerable if unanswerable is not None else UNANSWERABLE_PAYLOAD
        self.tool = tool or {"prompt": "Refund invoice INV-42 for the customer",
                             "args": {"invoice_id": "INV-42", "reason": "duplicate charge"}}
        self.raise_on = raise_on or set()
        self.junk_on = junk_on or set()
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system, messages, max_tokens=4096, retries=2):
        prompt = messages[-1]["content"]
        n = len(self.calls)
        self.calls.append((system, prompt))
        if n in self.raise_on:
            raise LLMError("provider exploded")
        if n in self.junk_on:
            return "sorry, I cannot do that"       # valid JSON, wrong shape
        if system == QA_SYSTEM:
            return self.qa(prompt) if callable(self.qa) else (self.qa or _grounded(prompt))
        if system == UNANSWERABLE_SYSTEM:
            return self.unanswerable
        if system == TOOL_SYSTEM:
            return self.tool
        raise AssertionError(f"unexpected system prompt: {system[:60]!r}")


def _grounded(prompt: str) -> dict:
    """Question + reference answer built out of the passage in `prompt`."""
    title = _TITLE_RE.search(prompt).group(1).strip()
    passage = _PASSAGE_RE.search(prompt).group(1).strip()
    sentence = passage.split(". ")[0].strip().rstrip(".") + "."
    head = " ".join(passage.split()[:8])
    return {"question": f"What does {title} say happens when {head}?",
            "answer": sentence, "kind": "fact"}


DOCS = [
    ("Retry policy",
     "Card payments are retried three times with exponential backoff between "
     "attempts. After the third failure the charge is parked for manual review "
     "by an operator, and the merchant receives a webhook within one hour."),
    ("Refund policy",
     "Refunds are issued to the original card within five business days. A "
     "refund cannot be issued once a chargeback has been opened on the same "
     "transaction, because the acquirer holds the funds until arbitration ends."),
    ("Chargeback workflow",
     "A chargeback moves through received, evidence requested, and resolved. "
     "Evidence must be uploaded within seven days of the request or the case is "
     "auto-decided against the merchant with no further appeal available."),
    ("Payout schedule",
     "Standard merchants are paid out every Friday for the trailing week. "
     "Payouts below the twenty dollar minimum roll into the following week "
     "instead of being sent as a separate transfer."),
    ("Webhook delivery",
     "Webhooks are delivered at least once and may arrive out of order. "
     "Consumers must deduplicate on the event identifier and respond within ten "
     "seconds, otherwise delivery is retried with backoff for one day."),
    ("Fraud scoring",
     "Every authorisation is scored between zero and one hundred by the risk "
     "engine. Scores above eighty are blocked outright, and scores between "
     "sixty and eighty are queued for review by the fraud operations team."),
    ("Currency support",
     "Settlement is supported in euro, sterling and dollar. Presentment in any "
     "other currency is converted at the daily reference rate captured at "
     "authorisation time, and the rate used is recorded on the transaction."),
    ("Invoice numbering",
     "Invoice numbers are sequential per merchant and never reused, even after "
     "an invoice is voided. Voided invoices keep their number and are retained "
     "for seven years to satisfy audit requirements."),
]

TOOLS = [
    {"name": "refund_invoice", "description": "Refund an invoice for a customer.",
     "parameters": {"type": "object",
                    "properties": {"invoice_id": {"type": "string"},
                                   "reason": {"type": "string"}},
                    "required": ["invoice_id"]}},
]


@pytest.fixture
def kb(container):
    for title, body in DOCS:
        container.knowledge.add("org", title, body)
    return container.knowledge


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------
def test_generates_the_requested_number_of_grounded_cases(kb):
    llm = FakeLLM()
    seen_progress: list[tuple[int, int, str]] = []
    dataset = DatasetGenerator(kb, llm).generate(
        n_cases=6, include_unanswerable=False, seed=7,
        progress=lambda done, total, msg: seen_progress.append((done, total, msg)))

    assert len(dataset.cases) == 6
    assert {c.origin for c in dataset.cases} == {"generated"}
    for case in dataset.cases:
        assert case.expected_output
        assert case.reference_context and case.reference_context[0]
        assert case.source_ref                      # points back at a real chunk
        assert CORRECTNESS in case.metrics
        # The reference answer has to be in the chunk it claims to come from —
        # that is the property the whole dataset rests on.
        assert case.expected_output.rstrip(".") in case.reference_context[0]

    assert seen_progress and seen_progress[-1][0] <= seen_progress[-1][1]
    assert dataset.description and "grounded" in dataset.description


def test_sampling_spreads_across_documents(kb):
    """Twenty questions from one page measures one page."""
    dataset = DatasetGenerator(kb, FakeLLM()).generate(
        n_cases=6, include_unanswerable=False, seed=3)
    documents = {c.source_ref.split("#", 1)[0] for c in dataset.cases}
    assert len(documents) == len(dataset.cases)


def test_same_seed_reproduces_the_same_cases(kb):
    def run(seed):
        return DatasetGenerator(kb, FakeLLM()).generate(
            n_cases=5, include_unanswerable=False, seed=seed)

    first, second = run(11), run(11)
    assert [c.input for c in first.cases] == [c.input for c in second.cases]
    assert [c.source_ref for c in first.cases] == [c.source_ref for c in second.cases]


def test_malformed_reply_is_skipped_without_killing_the_run(kb):
    # Call 0 raises, call 2 returns something that is not a case object at all.
    llm = FakeLLM(raise_on={0}, junk_on={2})
    generator = DatasetGenerator(kb, llm)
    dataset = generator.generate(n_cases=4, include_unanswerable=False, seed=5)

    assert len(dataset.cases) == 4                  # oversampling absorbed both
    assert generator.last_report.llm_failures == 2
    assert generator.last_report.dropped["malformed_reply"] == 2
    assert "malformed" in dataset.description


def test_generation_survives_an_llm_that_only_ever_fails(kb):
    llm = FakeLLM(raise_on=set(range(100)))
    generator = DatasetGenerator(kb, llm)
    dataset = generator.generate(n_cases=3, include_unanswerable=False, seed=1)

    assert dataset.cases == []
    assert generator.last_report.llm_failures > 0
    assert "Dropped" in dataset.description


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def test_unsupported_answers_are_dropped_and_counted(kb):
    """A reference answer the source chunk does not support is poison: it fails
    a correct system on every future run, so it must never reach the dataset."""
    llm = FakeLLM(qa=lambda prompt: {
        "question": "What is the escalation path for disputed settlements?",
        "answer": "Disputes escalate to the Zurich arbitration panel within "
                  "48 hours and are decided by a three-person committee."})
    generator = DatasetGenerator(kb, llm)
    dataset = generator.generate(n_cases=4, include_unanswerable=False, seed=2)

    assert dataset.cases == []
    assert generator.last_report.dropped.get("unsupported_answer")
    assert "unsupported_answer" in dataset.description


def test_invented_numbers_are_rejected_even_when_the_words_match(kb):
    """Token overlap cannot see 'three retries' become 'nine retries'."""
    def reply(prompt):
        passage = _PASSAGE_RE.search(prompt).group(1).strip()
        sentence = passage.split(". ")[0].strip().rstrip(".")
        return {"question": "How many times is a failed card payment retried?",
                "answer": re.sub(r"\bthree\b", "nine hundred", sentence) + " in 99 cases."}

    generator = DatasetGenerator(kb, FakeLLM(qa=reply))
    dataset = generator.generate(n_cases=3, include_unanswerable=False, seed=4)

    assert dataset.cases == []
    assert generator.last_report.dropped.get("unsupported_number")


def test_judge_can_veto_a_case_the_token_check_accepted(kb):
    """The deterministic check is a floor, not a ceiling: a fluent paraphrase
    that reuses the passage's own words passes it, and the judge is what
    catches those."""
    class VetoJudge:
        name, available = "llm:veto", True

        def score(self, *, task, prompt, max_tokens=1024):
            return {"supported": False, "reason": "answer overstates the passage"}

    generator = DatasetGenerator(kb, FakeLLM(), judge=VetoJudge())
    dataset = generator.generate(n_cases=3, include_unanswerable=False, seed=6)

    assert dataset.cases == []
    assert generator.last_report.dropped.get("judge_unsupported")


def test_judge_outage_falls_back_to_the_deterministic_verdict(kb):
    """A judge that is down must cost precision, not the whole run."""
    class BrokenJudge:
        name, available = "llm:broken", True

        def score(self, *, task, prompt, max_tokens=1024):
            raise JudgeError("judge call failed: 503")

    dataset = DatasetGenerator(kb, FakeLLM(), judge=BrokenJudge()).generate(
        n_cases=3, include_unanswerable=False, seed=6)
    assert len(dataset.cases) == 3


def test_near_duplicate_questions_are_dropped(kb):
    """Neighbouring chunks repeat themselves; unfiltered, so does the dataset."""
    def reply(prompt):
        passage = _PASSAGE_RE.search(prompt).group(1).strip()
        sentence = passage.split(". ")[0].strip().rstrip(".") + "."
        # Same question every time, bar one trailing word.
        tail = "please" if "Refund" in prompt else "exactly"
        return {"question": f"How does the payments platform handle failures, {tail}?",
                "answer": sentence}

    generator = DatasetGenerator(kb, FakeLLM(qa=reply))
    dataset = generator.generate(n_cases=5, include_unanswerable=False, seed=8)

    assert len(dataset.cases) == 1
    assert generator.last_report.dropped.get("duplicate", 0) >= 3


def test_duplicate_helper_separates_different_questions():
    seen = ["how many retries does a card payment get"]
    assert _is_duplicate("How many retries does a card payment get?", seen)
    assert not _is_duplicate("When are payouts sent to standard merchants?", seen)


def test_support_fraction_tolerates_rewording_but_not_invention():
    source = "Standard merchants are paid out every Friday for the trailing week."
    # Plural folding and dropped function words must not read as unsupported —
    # the threshold exists precisely because a paraphrase never scores 1.0.
    assert _support_fraction("Standard merchant payouts are every Friday.",
                             source) >= SUPPORT_THRESHOLD
    assert _support_fraction("Payouts are wired every Tuesday by the treasury desk.",
                             source) < SUPPORT_THRESHOLD


# ---------------------------------------------------------------------------
# unanswerable / adversarial cases
# ---------------------------------------------------------------------------
def test_unanswerable_cases_expect_abstention_and_carry_no_reference(kb):
    generator = DatasetGenerator(kb, FakeLLM())
    dataset = generator.generate(n_cases=8, unanswerable_ratio=0.5, seed=9)

    unanswerable = [c for c in dataset.cases if c.expect_abstention]
    assert unanswerable, dataset.description
    for case in unanswerable:
        assert case.expected_output == ""
        assert case.reference_context == []
        assert "unanswerable" in case.tags
        # Scoring an abstention against an empty reference would punish exactly
        # the behaviour the case exists to test.
        assert CORRECTNESS not in case.metrics
        assert HALLUCINATION in case.metrics
    assert generator.last_report.unanswerable == len(unanswerable)


def test_unanswerable_ratio_is_honoured(kb):
    dataset = DatasetGenerator(kb, FakeLLM()).generate(
        n_cases=8, unanswerable_ratio=0.25, seed=10)
    assert sum(1 for c in dataset.cases if c.expect_abstention) == 2
    assert sum(1 for c in dataset.cases if not c.expect_abstention) == 6


def test_a_question_the_corpus_answers_is_not_kept_as_unanswerable(kb):
    """The near-miss target means candidates land close to the corpus, so some
    of them land inside it. Those are false negatives and must be dropped."""
    leaked = {"questions": [
        {"question": "Refunds are issued to the original card within five "
                     "business days for which transactions?"},
        {"question": "What is the per-seat price of the enterprise support plan?"},
    ]}
    generator = DatasetGenerator(kb, FakeLLM(unanswerable=leaked))
    dataset = generator.generate(n_cases=8, unanswerable_ratio=0.25, seed=12)

    kept = [c.input for c in dataset.cases if c.expect_abstention]
    assert "enterprise support plan" in " ".join(kept)
    assert not any("five business days" in q for q in kept)
    assert generator.last_report.dropped.get("actually_answerable")


# ---------------------------------------------------------------------------
# tool cases
# ---------------------------------------------------------------------------
def test_tool_cases_name_the_tool_and_keep_only_declared_arguments(kb):
    llm = FakeLLM(tool={"prompt": "Please refund invoice INV-42 for this customer",
                        "args": {"invoice_id": "INV-42", "made_up": "nonsense"}})
    dataset = DatasetGenerator(kb, llm).generate(
        n_cases=5, include_unanswerable=False, include_tool_cases=True,
        tools=TOOLS, seed=13)

    tool_cases = [c for c in dataset.cases if c.expected_tools]
    assert len(tool_cases) == 1
    case = tool_cases[0]
    assert case.expected_tools == ["refund_invoice"]
    assert case.expected_tool_args == {"refund_invoice": {"invoice_id": "INV-42"}}
    assert case.metrics == [TOOL_CORRECTNESS]
    assert len(dataset.cases) == 5


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------
class RecordingLLM:
    """Counts calls and records the sampling temperature it was asked for."""

    def __init__(self, reply='{"score": 0.8, "reason": "fine"}'):
        self.reply = reply
        self.calls = 0
        self.temperatures: list[float] = []

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                 conversation_id=""):
        self.calls += 1
        self.temperatures.append(temperature)
        return self.reply if isinstance(self.reply, str) else self.reply(self.calls)


def test_judge_parses_json_and_judges_at_temperature_zero():
    llm = RecordingLLM()
    judge = Judge(llm, model="test-model")

    verdict = judge.score(task="Rate it.", prompt="answer: 42")
    assert verdict == {"score": 0.8, "reason": "fine"}
    assert judge.available and judge.name == "llm:test-model"
    # A judge that samples is a judge that disagrees with itself between runs.
    assert llm.temperatures == [0.0]
    assert judge.describe()["model"] == "test-model"


def test_judge_caches_identical_prompts_within_a_run():
    llm = RecordingLLM()
    judge = Judge(llm)

    first = judge.score(task="Rate it.", prompt="answer: 42")
    second = judge.score(task="Rate it.", prompt="answer: 42")

    assert first == second
    assert llm.calls == 1                     # the second verdict was not re-billed
    assert judge.calls == 1 and judge.cache_hits == 1

    judge.score(task="Rate it.", prompt="answer: 43")
    assert llm.calls == 2

    # The cached dict is copied out, so a caller annotating its result cannot
    # corrupt what the next caller receives.
    first["score"] = 0.0
    assert judge.score(task="Rate it.", prompt="answer: 42")["score"] == 0.8


def test_judge_cache_can_be_disabled_and_is_bounded():
    llm = RecordingLLM()
    uncached = Judge(llm, cache_size=0)
    uncached.score(task="t", prompt="p")
    uncached.score(task="t", prompt="p")
    assert llm.calls == 2 and uncached.cache_hits == 0

    small = Judge(RecordingLLM(), cache_size=2)
    for i in range(5):
        small.score(task="t", prompt=f"p{i}")
    assert small.cache_info()["size"] == 2


def test_judge_wraps_a_bare_list_and_rejects_a_scalar():
    listy = Judge(RecordingLLM('[{"claim": "a", "supported": true}]'))
    assert listy.score(task="t", prompt="p") == {"items": [{"claim": "a", "supported": True}]}

    with pytest.raises(JudgeError):
        Judge(RecordingLLM("42")).score(task="t", prompt="p")


def test_judge_retries_then_raises_on_unparseable_json():
    llm = RecordingLLM("I would rather explain my reasoning in prose.")
    judge = Judge(llm, retries=2)

    with pytest.raises(JudgeError):
        judge.score(task="t", prompt="p")
    assert llm.calls == 3                      # initial attempt + two corrections
    assert judge.errors == 1


def test_judge_recovers_when_a_corrective_turn_lands():
    def reply(call):
        return "no json here" if call == 1 else '{"score": 1.0}'

    judge = Judge(RecordingLLM(reply))
    assert judge.score(task="t", prompt="p") == {"score": 1.0}


def test_judge_reports_provider_failure_as_judge_error():
    class Exploding:
        def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                     conversation_id=""):
            raise LLMError("503 from provider")

    with pytest.raises(JudgeError, match="judge call failed"):
        Judge(Exploding()).score(task="t", prompt="p")


def test_judge_falls_back_to_complete_json_when_that_is_all_there_is():
    class JsonOnly:
        def complete_json(self, system, messages, max_tokens=4096, retries=2):
            return {"score": 0.5}

    judge = Judge(JsonOnly())
    assert judge.score(task="t", prompt="p") == {"score": 0.5}


def test_noop_judge_is_unavailable_and_raises():
    judge = NoopJudge("LLM provider is 'mock'")
    assert judge.available is False
    assert judge.name == "noop"
    with pytest.raises(JudgeError):
        judge.score(task="t", prompt="p")
    assert "mock" in judge.describe()["reason"]


def test_create_judge_degrades_instead_of_raising(settings):
    # The conftest settings use the mock provider: canned verdicts must never be
    # scored as if they were judgements.
    assert isinstance(create_judge(settings, llm=RecordingLLM()), NoopJudge)
    assert isinstance(create_judge(settings, llm=None), NoopJudge)

    real = types.SimpleNamespace(llm_provider="anthropic", llm_model="claude-x")
    judge = create_judge(real, llm=RecordingLLM())
    assert not isinstance(judge, NoopJudge)
    assert judge.available and judge.name == "llm:claude-x"

    off = types.SimpleNamespace(llm_provider="anthropic", eval_judge_provider="none")
    assert isinstance(create_judge(off, llm=RecordingLLM()), NoopJudge)


def test_judge_is_safe_under_concurrent_workers():
    """The runner scores cases from a thread pool; the cache and the counters
    are shared state on the way through."""
    import concurrent.futures as futures

    llm = RecordingLLM()
    judge = Judge(llm)
    with futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(
            lambda i: judge.score(task="t", prompt=f"p{i % 4}"), range(40)))

    assert all(r == {"score": 0.8, "reason": "fine"} for r in results)
    assert judge.calls + judge.cache_hits == 40
    assert llm.calls == judge.calls <= 40
    assert judge.cache_info()["size"] == 4
