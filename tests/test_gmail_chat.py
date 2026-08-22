"""Gmail in Agent Chat: how the mail tools are advertised and dispatched.

Gmail breaks the "only advertise configured connectors" rule the other
connectors follow (see test_chat_tools.py). Hiding the tools made the model
answer mail questions with "I don't have the ability to read your email",
which reads as CodeForge not supporting mail at all rather than as a mailbox
nobody has connected yet — so the tools are always listed, carrying a
NOT CONNECTED note until the credentials arrive.
"""

from __future__ import annotations

import json

from codeforge.integrations.gmail import create_gmail_provider

GMAIL_TOOLS = ("gmail_search", "gmail_read_message", "gmail_labels")
#: The note itself. Bare "NOT CONNECTED" also appears in the static prompt,
#: where the tool-list contract records this exception.
NOTE_MARKER = "^ NOT CONNECTED:"


class _FakeGmail:
    name = "gmail"
    address = "me@example.com"

    def __init__(self):
        self.calls: list[tuple] = []

    def search(self, **kw):
        self.calls.append(("search", kw))
        return [{"id": "18f", "subject": "Your invoice", "from": "billing@acme.com",
                 "date": "2026-08-19", "labels": ["INBOX"], "snippet": "Attached."}]

    def get_message(self, message_id, include_body=False):
        self.calls.append(("get_message", message_id))
        return {"id": message_id, "thread_id": "t1", "from": "billing@acme.com",
                "to": "me@example.com", "subject": "Your invoice",
                "date": "2026-08-19", "labels": ["INBOX"], "body_text": "Attached."}

    def labels(self):
        self.calls.append(("labels",))
        return ["INBOX", "STARRED", "Receipts"]


# ---------------- advertising ----------------

def test_gmail_tools_are_advertised_even_when_not_connected(container):
    """The regression this file exists for: an unconnected mailbox must still
    leave the model able to name mail as something CodeForge does."""
    prompt = container.chat._system_prompt()
    for tool in GMAIL_TOOLS:
        assert tool in prompt
    assert NOTE_MARKER in prompt
    assert "Settings → Connectors" in prompt


def test_not_connected_note_disappears_once_gmail_is_connected(container):
    chat = container.chat
    chat.get_gmail = lambda: _FakeGmail()
    prompt = chat._system_prompt()
    for tool in GMAIL_TOOLS:
        assert tool in prompt
    assert NOTE_MARKER not in prompt


def test_smtp_credentials_now_reach_the_mailbox_over_imap(settings):
    """SMTP settings used to prove nothing about reading — the REST API only
    took OAuth. The IMAP provider reuses the same Gmail app password, so the
    credential the user already has is now enough to read mail. What SMTP
    still cannot do is configure the OAuth provider."""
    from codeforge.container import Container

    settings.smtp_host = "smtp.gmail.com"
    settings.smtp_username = "me@example.com"
    settings.smtp_password = "app-password-16c"

    assert create_gmail_provider(settings) is None      # OAuth stays unconfigured
    container = Container(settings)
    assert container.gmail is not None                  # …but mail is readable
    assert container.gmail.name == "imap_mail"
    assert NOTE_MARKER not in container.chat._system_prompt()


def test_smtp_host_alone_is_still_not_a_mailbox(settings):
    """A host with no credentials reads as unconfigured — otherwise the note
    would vanish for someone who has only pointed at a mail server."""
    from codeforge.container import Container

    settings.smtp_host = "smtp.gmail.com"
    assert Container(settings).gmail is None


# ---------------- dispatch ----------------

def test_gmail_tools_report_the_unconfigured_state_instead_of_raising(container):
    chat = container.chat
    for tool in GMAIL_TOOLS:
        out = chat._run_tool(None, {"tool": tool, "args": {"message_id": "18f"}})
        assert "not connected" in out.lower()
        assert "Settings → Connectors → Gmail" in out


def test_gmail_tools_execute_read_only_once_connected(container):
    chat = container.chat
    fake = _FakeGmail()
    chat.get_gmail = lambda: fake

    found = json.loads(chat._run_tool(
        None, {"tool": "gmail_search", "args": {"sender": "acme.com", "newer_than": "3m"}}))
    assert found["messages"][0]["id"] == "18f"
    assert found["messages"][0]["subject"] == "Your invoice"

    message = json.loads(chat._run_tool(
        None, {"tool": "gmail_read_message", "args": {"message_id": "18f"}}))
    assert message["body_text"] == "Attached."

    labels = json.loads(chat._run_tool(None, {"tool": "gmail_labels", "args": {}}))
    assert "Receipts" in labels["labels"]
    assert [c[0] for c in fake.calls] == ["search", "get_message", "labels"]


def test_every_mail_result_names_the_account_it_read(container):
    """The model was asked "which email are you reading from?" and invented an
    OAuth integration that was not configured, because no mail result had ever
    named the mailbox. Every one of the three now carries it."""
    chat = container.chat
    chat.get_gmail = lambda: _FakeGmail()

    for tool, args in [("gmail_search", {"sender": "acme.com"}),
                       ("gmail_read_message", {"message_id": "18f"}),
                       ("gmail_labels", {})]:
        payload = json.loads(chat._run_tool(None, {"tool": tool, "args": args}))
        assert payload["account"] == "me@example.com", tool


def test_a_provider_without_an_address_still_answers(container):
    """`address` is best-effort — an unreachable /profile must degrade to a
    placeholder rather than break the tool call."""
    class _Anonymous(_FakeGmail):
        address = ""

    chat = container.chat
    chat.get_gmail = lambda: _Anonymous()
    payload = json.loads(chat._run_tool(None, {"tool": "gmail_search", "args": {}}))
    assert payload["account"] == "(unknown account)"


# ---------------- conversation memory ----------------

def test_a_past_turns_tool_trace_is_replayed_to_the_model(container):
    """Tool results lived in a per-turn local list, so the next turn saw only
    the model's own prose — which is why a follow-up question about what the
    tools returned got an invented answer instead of the facts."""
    from codeforge.agents.chat import _replayed_steps

    steps = [{"kind": "model", "detail": "asking the model…"},
             {"kind": "tool", "detail": "running tool gmail_search(upwork.com)…"},
             {"kind": "tool_result", "detail": 'gmail_search → {"account": "me@example.com"}'}]
    trace = _replayed_steps(steps)

    assert "gmail_search(upwork.com)" in trace
    assert "me@example.com" in trace
    # Progress chatter tells the model nothing and is paid for every turn.
    assert "asking the model" not in trace
    assert _replayed_steps([]) == ""
    assert _replayed_steps([{"kind": "model", "detail": "x"}]) == ""


def test_replayed_trace_reaches_the_next_turns_messages(container):
    chat = container.chat
    convo = chat.create(None, "mail")["id"]
    chat._save(convo, "user", "read my upwork mail")
    chat._steps[convo] = [
        {"kind": "tool", "detail": "running tool gmail_search(upwork.com)…"},
        {"kind": "tool_result", "detail": "gmail_search → 8 messages in me@example.com"}]
    chat._save(convo, "assistant", "Here are your Upwork messages.")

    _, messages = chat._prepare(convo, "which account did you read?", None)
    assistant = [m for m in messages if m["role"] == "assistant"]
    assert "me@example.com" in assistant[-1]["content"]
    assert "Here are your Upwork messages." in assistant[-1]["content"]
