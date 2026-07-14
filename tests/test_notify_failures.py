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
    def __init__(self, notifiers):
        self._n = notifiers

    def get_notifiers(self):
        return self._n


def _run_notify(config, notifiers):
    return EXECUTORS["notify"](config, {}, _Svc(notifiers), {})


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
