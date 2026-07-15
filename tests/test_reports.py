"""Run reports: HTML rendering (agent findings, approvals, escaping, cost
rollup), the /report endpoints incl. the signed no-auth share link, and
scheduled-run delivery through notifiers on flow.finished."""

from __future__ import annotations

import time

from codeforge.flows.report import REPORT_CLAIM, build_trace, render_report


def _run_doc(**overrides) -> dict:
    run = {
        "id": "run123", "flow_id": "f1", "flow_name": "Guarded review",
        "flow_version": 2, "status": "completed", "error": "",
        "inputs": {"goal": "weekly review"},
        "nodes": [
            {"id": "s", "type": "start", "label": "Start"},
            {"id": "sec", "type": "agent.security", "label": "Security Review"},
            {"id": "gate", "type": "approval", "label": "Sign off"},
            {"id": "end", "type": "end", "label": "End"},
        ],
        "edges": [], "order": ["s", "sec", "gate", "end"], "position": 4,
        "node_states": {
            "s": {"status": "done"},
            "sec": {"status": "done", "duration_ms": 1200},
            "gate": {"status": "done"},
            "end": {"status": "done"},
        },
        "context": {
            "start": {"goal": "weekly review"},
            "sec": {"verdict": "concerns",
                    "summary": "Refund path skips <script>validation</script>.",
                    "findings": [{"severity": "high",
                                  "issue": "refund() trusts amount_cents",
                                  "recommendation": "validate against capture"}],
                    "risks": ["float fee math"]},
            "gate": {"approved": True, "note": "ship it"},
            "end": {"output": "done"},
        },
        "started_at": time.time() - 90, "finished_at": time.time(),
    }
    run.update(overrides)
    return run


class _NoUsage:
    def for_context_prefix(self, prefix):
        return {}


def test_render_report_contains_the_things_a_client_reads():
    run = _run_doc()
    html = render_report(run, build_trace(run, _NoUsage()), brand="Acme Reviews")
    assert "Acme Reviews" in html
    assert "Guarded review" in html
    assert "refund() trusts amount_cents" in html          # finding row
    assert "validate against capture" in html              # recommendation
    assert "ship it" in html                               # approval note
    assert "float fee math" in html                        # risk bullet
    # untrusted agent output is escaped, never raw HTML
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_render_report_shows_failures():
    run = _run_doc(status="failed",
                   node_states={"s": {"status": "done"},
                                "sec": {"status": "failed",
                                        "error": "boom & <crash>"},
                                "gate": {"status": "pending"},
                                "end": {"status": "pending"}})
    html = render_report(run, build_trace(run, _NoUsage()))
    assert "failed" in html
    assert "boom &amp; &lt;crash&gt;" in html


def test_empty_agent_result_is_not_reported_as_a_clean_pass():
    """A security node that FAILED with no findings must not render as a blank
    (which reads as 'all clear') — it must say the review didn't complete."""
    run = _run_doc(status="failed",
                   node_states={"s": {"status": "done"},
                                "sec": {"status": "failed", "error": "provider timeout"},
                                "gate": {"status": "pending"},
                                "end": {"status": "pending"}},
                   context={"sec": {}})   # no verdict, no findings
    html = render_report(run, build_trace(run, _NoUsage()))
    assert "did not complete" in html
    assert "do not read this as a pass" in html
    assert "no issues found" not in html   # must NOT claim a clean review


def test_completed_agent_with_no_findings_says_reviewed_no_issues():
    run = _run_doc(context={"sec": {}})   # sec status stays done in _run_doc
    html = render_report(run, build_trace(run, _NoUsage()))
    assert "Reviewed — no issues found." in html


def test_rollup_banner_surfaces_blocking_verdict():
    run = _run_doc(context={
        "sec": {"verdict": "block",
                "findings": [{"severity": "high", "issue": "sql injection",
                              "recommendation": "parameterize"},
                             {"severity": "low", "issue": "typo",
                              "recommendation": "fix"}]}})
    html = render_report(run, build_trace(run, _NoUsage()))
    assert "blocking verdict" in html
    assert "1 high" in html and "1 low" in html


def test_findings_show_code_excerpt_and_examined_footer():
    run = _run_doc(context={
        "sec": {"verdict": "concerns",
                "findings": [{"severity": "high",
                              "issue": "refund() trusts amount_cents",
                              "location": "payments/processor.py:42",
                              "recommendation": "validate",
                              "excerpt": "41: def refund(x):\n"
                                         "42:     charge(<x>)\n"
                                         "43:     return True"}],
                "tools_used": ["read_file", "read_file", "search_code"],
                "model_used": "claude-opus-4-8"}})
    html = render_report(run, build_trace(run, _NoUsage()))
    assert "42:     charge(&lt;x&gt;)" in html    # excerpt rendered, escaped
    assert "Examined via 2× read_file, 1× search_code" in html
    assert "model claude-opus-4-8" in html


def test_agent_that_used_no_tools_says_so():
    run = _run_doc(context={"sec": {"verdict": "approve", "findings": [],
                                    "tools_used": [], "model_used": "m1"}})
    html = render_report(run, build_trace(run, _NoUsage()))
    assert "Assessed from the provided material only" in html


def test_long_input_values_are_truncated_in_the_header():
    run = _run_doc(inputs={"goal": "g" * 500})
    html = render_report(run, build_trace(run, _NoUsage()))
    assert "g" * 200 + "…" in html
    assert "g" * 201 not in html


def test_rollup_ignores_findings_from_incomplete_steps():
    """Findings on a node that never completed must not inflate the headline
    tally — the banner counts only done agent steps."""
    run = _run_doc(status="failed",
                   node_states={"s": {"status": "done"},
                                "sec": {"status": "failed", "error": "x"},
                                "gate": {"status": "pending"},
                                "end": {"status": "pending"}},
                   context={"sec": {"verdict": "block",
                                    "findings": [{"severity": "high", "issue": "partial",
                                                  "recommendation": "n/a"}]}})
    html = render_report(run, build_trace(run, _NoUsage()))
    # no completed agent findings → no rollup banner at all
    assert "blocking verdict" not in html


def _tiny_flow(container, name="report flow"):
    return container.flows.create(name, [
        {"id": "s", "type": "start", "label": "s", "x": 0, "y": 0, "config": {}},
        {"id": "e", "type": "end", "label": "e", "x": 0, "y": 0,
         "config": {"output": "{{start.goal}}"}},
    ], [{"source": "s", "target": "e", "when": ""}])


def _wait_completed(container, wait_until, run_id):
    return wait_until(
        lambda: (r := container.flow_runs.get(run_id))["status"] == "completed" and r)


def test_report_endpoints_and_signed_share_link(client, container, wait_until):
    flow = _tiny_flow(container)
    run = client.post(f"/api/flows/{flow['id']}/run",
                      json={"inputs": {"goal": "hello"}}).json()
    _wait_completed(container, wait_until, run["id"])

    r = client.get(f"/api/flow-runs/{run['id']}/report")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "report flow" in r.text

    link = client.post(f"/api/flow-runs/{run['id']}/report/link").json()["url"]
    path = "/" + link.split("/", 3)[3]           # strip scheme://host
    shared = client.get(path)
    assert shared.status_code == 200 and "report flow" in shared.text

    # tampered token → rejected; approval tokens can't open reports
    assert client.get(path[:-2] + "xx").status_code == 403
    gate_token = container.approval_tokens.sign(run["id"], "some_node")
    assert client.get(f"/api/reports/{gate_token}").status_code == 403

    assert client.get("/api/flow-runs/nope/report").status_code == 404


def test_scheduled_run_with_deliver_sends_report_link(container, wait_until):
    class FakeNotifier:
        name = "slack"
        sent: list[tuple[str, str, str]] = []

        def notify(self, title, message, url=""):
            self.sent.append((title, message, url))
            return True

    container.notifiers = [FakeNotifier()]
    flow = _tiny_flow(container, "retainer flow")
    sched = container.flow_schedules.create(
        flow["id"], {"every_minutes": 60},
        inputs={"goal": "weekly"}, deliver=True)
    assert sched["deliver"] is True

    doc = container.storage.store("flows").get("schedules", sched["id"])
    doc["next_run_at"] = time.time() - 5
    container.storage.store("flows").put("schedules", sched["id"], doc)
    started = container.flow_schedules.tick()
    assert len(started) == 1
    run = _wait_completed(container, wait_until, started[0])
    assert run["meta"] == {"schedule_id": sched["id"], "deliver": True}

    assert wait_until(lambda: len(FakeNotifier.sent) > 0)
    title, _message, url = FakeNotifier.sent[-1]
    assert "retainer flow" in title and "completed" in title
    assert "/api/reports/" in url
    token = url.rsplit("/", 1)[1]
    claim = container.approval_tokens.verify(token)
    assert claim == {"run_id": started[0], "node_id": REPORT_CLAIM}


def test_manual_runs_do_not_deliver(container, wait_until):
    class FakeNotifier:
        name = "slack"
        sent: list = []

        def notify(self, title, message, url=""):
            self.sent.append(title)
            return True

    container.notifiers = [FakeNotifier()]
    flow = _tiny_flow(container, "manual flow")
    run = container.flow_runs.start(flow["id"], {"goal": "x"})
    _wait_completed(container, wait_until, run["id"])
    time.sleep(0.2)                       # let any (wrong) delivery fire
    assert FakeNotifier.sent == []
