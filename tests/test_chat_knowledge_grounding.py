"""Answers come from the ingested documents first, or say that they did not.

The behaviour these tests protect is a boundary, not a quality bar. CHAT_SYSTEM
told the model to "use" retrieved KNOWLEDGE, which reads as "here is context to
weave in" — so an answer the documents stated outright came back blended with
the model's own training. That is worse than either half alone: the model's
contribution inherits the documents' authority, and a wrong sentence from
training sits inside a paragraph the reader believes came from their handbook.

What is asserted here, and what deliberately is not:

* **Asserted: the instruction reaches the model, and the retrieved passage
  reaches it too.** Both halves matter. A perfect grounding prompt over an empty
  KNOWLEDGE block changes nothing, and that failure looks identical from the
  outside — the model answers from training either way.
* **Asserted: the toggle is live.** Settings are replaced wholesale on a
  reconfigure, so this is the same stale-reference trap that made saved Drive
  credentials invisible until a restart.
* **Asserted: share links did not inherit the escape hatch.** "Ask if they want
  more, then use general knowledge" is a door that must not exist on an
  unauthenticated public link.
* **Not asserted: that a model obeys the prompt.** The suite runs on the mock
  provider, which returns canned text; asserting on its output would test the
  fake. Whether a real model follows these rules is an eval question
  (`scripts/eval_retrieval.py` is where quality gets measured), and pretending a
  unit test settles it would be the more misleading of the two options.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codeforge.agents.chat import CHAT_SYSTEM, KNOWLEDGE_GROUNDING, SHARED_CHAT_SYSTEM
from codeforge.config import Settings
from codeforge.container import Container

POLICY = ("# Expense Policy\n\n"
          "Meal expenses are reimbursed up to 45 USD per day. Receipts must be "
          "submitted within 30 days of the expense date.\n")


@pytest.fixture
def container(tmp_path: Path) -> Container:
    return Container(Settings(
        _env_file=None, data_dir=tmp_path / "data", graph_backend="sqlite",
        vector_backend="sqlite-hybrid", embedding_provider="local",
        llm_provider="mock", sync_interval_minutes=0))


@pytest.fixture
def spy(container: Container) -> dict:
    """Capture what was actually sent to the model. The system prompt is the
    unit under test, and the only honest way to see it is where it leaves."""
    seen: dict = {}

    def capture(system, messages, **kwargs):
        seen["system"] = system
        seen["messages"] = messages
        return "stub reply"

    container.chat.llm.complete = capture
    return seen


def ask(container: Container, spy: dict, question: str) -> tuple[str, str]:
    cid = container.chat.create(None)["id"]
    container.chat.send(cid, question)
    return spy["system"], spy["messages"][-1]["content"]


# ------------------------------------------------------- the grounding rules

def test_the_grounding_rules_reach_the_model(container, spy):
    system, _ = ask(container, spy, "What is the daily meal limit?")
    assert "KNOWLEDGE COMES FIRST" in system
    assert "*Want me to explain this further?*" in system
    # The three cases have to be distinguishable, or the model picks one.
    assert "does not cover the question" in system


def test_the_retrieved_passage_reaches_the_model_too(container, spy):
    """The other half. A grounding instruction over an empty KNOWLEDGE block
    changes nothing, and looks identical from outside — the model answers from
    training either way."""
    container.knowledge.add("org", "Expense Policy", POLICY,
                            path="policies/expenses.md")
    _, user_message = ask(container, spy, "What is the daily meal reimbursement limit?")
    assert "KNOWLEDGE (cite as" in user_message
    assert "45 USD" in user_message, "the answer must be in front of the model"


def test_grounding_is_the_last_word_in_the_prompt(container, spy):
    """It overrides CHAT_SYSTEM's "lead with the answer, then give full detail",
    which is otherwise read as licence to elaborate on top of a passage that
    already answered the question. Order is how that is settled."""
    system, _ = ask(container, spy, "What is the daily meal limit?")
    assert system.rstrip().endswith(KNOWLEDGE_GROUNDING.rstrip())


def test_the_base_prompt_does_not_carry_the_rules(container):
    """CHAT_SYSTEM stays honest on its own: the rules are conditional on a
    setting, so a prompt that always carried them would describe behaviour the
    server is not running whenever it is off."""
    assert "KNOWLEDGE COMES FIRST" not in CHAT_SYSTEM


# --------------------------------------------------------------- the toggle

def test_the_toggle_takes_effect_without_a_restart(container, spy):
    """Same trap that made saved Drive credentials invisible until a restart:
    settings are replaced wholesale, so anything holding the old object keeps
    serving the configuration the user just changed."""
    system, _ = ask(container, spy, "What is the daily meal limit?")
    assert "KNOWLEDGE COMES FIRST" in system

    container.reconfigure_retrieval(chat_knowledge_grounded=False)
    system, _ = ask(container, spy, "What is the daily meal limit?")
    assert "KNOWLEDGE COMES FIRST" not in system, "disabling must be live"

    container.reconfigure_retrieval(chat_knowledge_grounded=True)
    system, _ = ask(container, spy, "What is the daily meal limit?")
    assert "KNOWLEDGE COMES FIRST" in system, "re-enabling must be live too"


def test_grounded_is_the_default(tmp_path):
    assert Settings(_env_file=None).chat_knowledge_grounded is True


def test_a_manager_built_without_settings_still_grounds(container):
    """The SDK and most tests construct a ConversationManager directly. Grounded
    is the safer default there: a caller that wants blending can ask for it,
    while the reverse mistake is silent."""
    assert container.chat._knowledge_grounded() is True
    container.chat.get_settings = lambda: None
    assert container.chat._knowledge_grounded() is True


# ------------------------------------------------------------- share links

def test_share_links_did_not_inherit_the_escape_hatch(container, spy):
    """A public link falling back to model knowledge would answer questions
    about material its owner never published. The "ask if they want more" door
    is exactly what must not exist there — and SHARED_CHAT_SYSTEM's own
    stricter rule must survive this change."""
    assert "KNOWLEDGE COMES FIRST" not in SHARED_CHAT_SYSTEM
    assert "Want me to explain this further?" not in SHARED_CHAT_SYSTEM
    # Its existing guarantee, restated here so a future edit to the grounding
    # block cannot quietly relax the public path instead.
    assert "Answer ONLY from the RETRIEVED CONTEXT" in SHARED_CHAT_SYSTEM
    assert "Never fill a gap from general" in SHARED_CHAT_SYSTEM
