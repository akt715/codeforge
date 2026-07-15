"""Notify failures must be loud and diagnosable.

The original notify node returned a green {"sent": 0, "notifiers": []} when
every send failed (e.g. Outlook's '535 basic authentication is disabled'),
which reads as success in the run monitor and the report. Now: a specifically
requested channel that fails to deliver errors the node with the real SMTP/
webhook message; a channel=all broadcast stays best-effort but lists failures.

Also covers the specialist `assessment` field — the preformatted markdown that
transform templates ({{review.assessment}}) render into client reports.
"""

from __future__ import annotations

import pytest

from codeforge.agents.specialists import _report_markdown
from codeforge.flows.nodes import EXECUTORS
from codeforge.integrations.base import Notifier


class _FailingNotifier(Notifier):
    name = "email"

    def __init__(self, error="535 basic authentication is disabled"):
        self.last_error = ""
        self._error = error

    def notify(self, title, message, url="") -> bool:
        self.last_error = self._error
        return False


class _OkNotifier(Notifier):
    name = "slack"

    def notify(self, title, message, url="") -> bool:
        return True


class _Svc:
    def __init__(self, notifiers, approval_tokens=None, public_url=None):
        self._n = notifiers
        self.approval_tokens = approval_tokens
        self.public_url = public_url

    def get_notifiers(self):
        return self._n


class _RecordingNotifier(Notifier):
    name = "email"

    def __init__(self):
        self.seen_url = "__unset__"

    def notify(self, title, message, url="") -> bool:
        self.seen_url = url
        return True


def _run_notify(config, notifiers, svc=None):
    return EXECUTORS["notify"](config, {}, svc or _Svc(notifiers), {})


def test_requested_channel_that_fails_errors_with_the_real_reason():
    with pytest.raises(RuntimeError) as exc:
        _run_notify({"channel": "email", "message": "hi"}, [_FailingNotifier()])
    assert "535 basic authentication is disabled" in str(exc.value)


def test_broadcast_reports_failures_but_does_not_error():
    out = _run_notify({"channel": "all", "message": "hi"},
                      [_OkNotifier(), _FailingNotifier()])
    assert out["sent"] == 1 and out["notifiers"] == ["slack"]
    assert out["failed"][0]["notifier"] == "email"
    assert "535" in out["failed"][0]["error"]


def test_requested_channel_success_is_clean():
    out = _run_notify({"channel": "slack", "message": "hi"}, [_OkNotifier()])
    assert out == {"sent": 1, "notifiers": ["slack"]}


def test_missing_channel_still_raises_configuration_error():
    with pytest.raises(RuntimeError) as exc:
        _run_notify({"channel": "email", "message": "hi"}, [_OkNotifier()])
    assert "not configured" in str(exc.value)


# --- specialist assessment markdown -----------------------------------------

def test_report_markdown_renders_summary_findings_and_risks():
    md = _report_markdown({
        "summary": "Module is sound overall.",
        "verdict": "concerns",
        "findings": [{"severity": "high", "issue": "unvalidated refund amount",
                      "location": "payments/processor.py:42",
                      "recommendation": "validate against capture",
                      "confidence": "medium"}],
        "risks": ["float money math"],
    })
    assert "Module is sound overall." in md
    assert "## Findings" in md and "[HIGH]" in md
    assert "payments/processor.py:42" in md
    assert "validate against capture" in md
    assert "(medium confidence)" in md
    assert "## Risks" in md and "float money math" in md


def test_report_markdown_empty_report_is_empty_string():
    assert _report_markdown({"summary": "", "findings": [], "risks": []}) == ""


def test_report_markdown_leads_with_the_verdict():
    """The bottom line must survive into mailed/templated assessments —
    a report whose markdown omits block/approve is not actionable."""
    md = _report_markdown({"summary": "Sound overall.", "verdict": "block",
                           "findings": [], "risks": []})
    assert md.startswith("**Verdict: BLOCK**")
    assert "Sound overall." in md


def test_report_markdown_renders_finding_excerpts():
    md = _report_markdown({"verdict": "concerns", "findings": [
        {"severity": "high", "issue": "bug", "location": "f.py:2",
         "recommendation": "fix", "confidence": "high",
         "excerpt": "1: a\n2: b"}], "risks": []})
    assert "  ```" in md
    assert "  2: b" in md


# --- invisible-character credential corruption ------------------------------
# A password copy-pasted from a web page can carry U+00A0 (non-breaking space)
# and other invisible characters. smtplib's AUTH framing encodes to ascii
# internally and raises 'ascii' codec can't encode character '\xa0' deep
# inside the stdlib — indistinguishable from a real bug unless you already
# know to suspect the credential. Two layers: strip on save, and diagnose
# clearly if a bad value reaches the SMTP call anyway.

def test_strip_invisible_chars_recovers_a_corrupted_app_password():
    from codeforge.container import _strip_invisible_chars
    corrupted = "abcd efgh ijkl mnop"   # 16 real chars + 3 nbsp
    cleaned = _strip_invisible_chars(corrupted)
    assert cleaned == "abcdefghijklmnop"
    cleaned.encode("ascii")   # must not raise


def test_strip_invisible_chars_leaves_normal_text_untouched():
    from codeforge.container import _strip_invisible_chars
    assert _strip_invisible_chars("smtp.office365.com") == "smtp.office365.com"
    assert _strip_invisible_chars("") == ""


def test_reconfigure_connectors_sanitizes_credential_fields(container):
    catalog = container.reconfigure_connectors(
        smtp_host="smtp.gmail.com", smtp_to="a@b.com",
        smtp_password="abcd efgh ijkl mnop")
    assert container.settings.smtp_password == "abcdefghijklmnop"
    assert any(c["id"] == "email" for c in catalog)


def test_email_notifier_reports_a_clear_diagnosis_for_a_corrupted_password(settings):
    from codeforge.integrations.notifiers import EmailNotifier

    s = settings.model_copy(update={
        "smtp_host": "smtp.example.com", "smtp_port": 587,
        "smtp_username": "u@example.com",
        "smtp_password": "abcd efgh ijkl mnop",  # bypasses the save-time strip
        "smtp_to": "u@example.com",
    })
    n = EmailNotifier(settings=s)
    # SMTP() will fail to connect first (no real server) OR raise the
    # UnicodeEncodeError depending on where python's smtplib validates —
    # either way notify() must not raise; it must return False with a reason.
    ok = n.notify("subject", "body")
    assert ok is False
    assert n.last_error   # never silent


# --- email link rendering ----------------------------------------------------
# notify() used to send a plain-text-only MIME part with the URL appended as
# text — mail clients that don't auto-linkify showed a dead string instead of
# a link. With a URL there must now be an HTML alternative with a real anchor.

def _capturing_email_notifier(settings):
    from codeforge.integrations.notifiers import EmailNotifier
    s = settings.model_copy(update={"smtp_host": "smtp.example.com",
                                    "smtp_to": "client@example.com"})
    n = EmailNotifier(settings=s)
    sent = {}
    n._send = lambda subject, text, html="": sent.update(
        subject=subject, text=text, html=html) or True
    return n, sent


def test_email_notify_with_url_sends_a_clickable_html_link(settings):
    n, sent = _capturing_email_notifier(settings)
    assert n.notify("Report ready", "Run finished.",
                    url="https://cf.example/api/reports/tok1?x=1&y=2")
    assert 'href="https://cf.example/api/reports/tok1?x=1&amp;y=2"' in sent["html"]
    assert "View report" in sent["html"]          # report URLs get a report button
    # the plain-text part keeps the raw URL for text-only clients
    assert "https://cf.example/api/reports/tok1?x=1&y=2" in sent["text"]


def test_email_notify_without_url_stays_plain_text(settings):
    n, sent = _capturing_email_notifier(settings)
    assert n.notify("hello", "no link here")
    assert sent["html"] == ""


# --- notify "Attach report link" -------------------------------------------
# The notify node's Message field is literal text typed by the user — it was
# never wired to the client-facing HTML report (findings table, verdict,
# cost), which only ever went out automatically via scheduled deliver=True
# runs. report_link=True lets ANY run (manual or scheduled) attach a real
# signed link to that report, reusing the exact endpoint the Report button and
# the scheduler already use (approval_tokens.sign + REPORT_CLAIM).

class _FakeApprovalTokens:
    def sign(self, run_id, node_id, ttl_s=0):
        assert node_id == "__report__"
        return f"tok-{run_id}"


def test_report_link_resolves_a_signed_url_when_run_id_is_set():
    from codeforge.flows.engine import _current_run_id

    tok = _current_run_id.set("run123")
    try:
        n = _RecordingNotifier()
        svc = _Svc([n], approval_tokens=_FakeApprovalTokens(),
                  public_url=lambda p: f"https://cf.example{p}")
        out = _run_notify({"channel": "email", "message": "hi",
                           "report_link": True}, [n], svc=svc)
        assert out["sent"] == 1
        assert n.seen_url == "https://cf.example/api/reports/tok-run123"
    finally:
        _current_run_id.reset(tok)


def test_report_link_off_falls_back_to_explicit_url_field():
    n = _RecordingNotifier()
    svc = _Svc([n], approval_tokens=_FakeApprovalTokens(),
              public_url=lambda p: f"https://cf.example{p}")
    _run_notify({"channel": "email", "message": "hi",
                "url": "https://manual.example/x"}, [n], svc=svc)
    assert n.seen_url == "https://manual.example/x"


def test_report_link_without_a_run_id_degrades_to_no_url():
    """Outside a real flow run (e.g. a bare node.run() call) there is no run
    id to sign — must not raise, just send without a link."""
    n = _RecordingNotifier()
    svc = _Svc([n], approval_tokens=_FakeApprovalTokens(),
              public_url=lambda p: f"https://cf.example{p}")
    out = _run_notify({"channel": "email", "message": "hi",
                       "report_link": True}, [n], svc=svc)
    assert out["sent"] == 1
    assert n.seen_url == ""
