"""Review jury (codeforge.trust.jury): parsing, merging, and the service."""

from __future__ import annotations

import pytest

from codeforge.trust.jury import (JurorSpec, merge_findings, parse_jurors, summarize,
                                  vendor_of)
from trust_helpers import shop, shop_repo, workflow_at_diff_gate  # noqa: F401

KNOWN = {"anthropic", "openai", "ollama", "mock", "gemini"}


# ---------------- parsing ----------------------------------------------------

def test_parse_keeps_colons_in_the_model_name_and_reads_labels():
    jurors, errors = parse_jurors(
        "anthropic:claude-sonnet-5, ollama:qwen3-coder:30b=Qwen\nopenai", KNOWN)
    assert errors == []
    assert jurors == [JurorSpec("anthropic", "claude-sonnet-5"),
                      JurorSpec("ollama", "qwen3-coder:30b", "Qwen"),
                      JurorSpec("openai", "")]
    assert jurors[1].display == "Qwen"
    assert jurors[0].display == "anthropic:claude-sonnet-5"


def test_parse_reports_unknown_providers_and_duplicates():
    jurors, errors = parse_jurors("antropic:x, mock:mock, mock:mock=again", KNOWN)
    assert [j.key for j in jurors] == ["mock:mock"]
    assert any("unknown provider 'antropic'" in e for e in errors)
    assert any("duplicate juror" in e for e in errors)


def test_parse_caps_the_jury_size():
    text = ",".join(f"mock:m{i}" for i in range(10))
    jurors, errors = parse_jurors(text, KNOWN)
    assert len(jurors) == 7 and any("at most 7" in e for e in errors)


def test_vendor_families_not_providers():
    assert vendor_of("claude_local") == vendor_of("anthropic") == "Anthropic"
    assert vendor_of("codex_local") == "OpenAI"
    assert vendor_of("ollama", "qwen3-coder:30b") == "Alibaba (Qwen)"
    assert vendor_of("ollama_cloud", "gpt-oss:120b") == "OpenAI (open weights)"
    assert vendor_of("ollama", "something-new") == "Open weights"


# ---------------- merging ----------------------------------------------------

def _juror(label, verdict, findings, score=7, vendor="V"):
    return {"label": label, "status": "ok", "verdict": verdict, "score": score,
            "vendor": vendor, "findings": findings}


def _f(file, line, issue, severity="high", category="bug"):
    return {"file": file, "line": line, "issue": issue, "severity": severity,
            "category": category, "suggestion": ""}


def test_findings_about_the_same_lines_merge_across_jurors():
    results = [
        _juror("A", "request_changes",
               [_f("pay/proc.py", 42, "Off-by-one: loop skips the last invoice")]),
        _juror("B", "request_changes",
               [_f("proc.py", 43, "range() stops one early so the final invoice is never "
                                  "charged")]),
        _juror("C", "approve", [_f("pay/proc.py", 10, "Consider a docstring", "low",
                                   "maintainability")]),
    ]
    merged = merge_findings(results)
    top = merged[0]
    assert top["support"] == 2 and top["jurors"] == ["A", "B"]
    assert top["file"] == "pay/proc.py"            # full path wins over the basename
    assert top["level"] == "majority" and not top["disputed"]
    low = merged[1]
    assert low["support"] == 1 and low["level"] == "solo"
    assert low["disputed"] is False                # low severity: not a dispute


def test_a_serious_finding_only_one_juror_raises_is_disputed_not_dropped():
    results = [
        _juror("A", "approve", []),
        _juror("B", "approve", []),
        _juror("C", "request_changes", [_f("auth.py", 7, "Token compared with ==, "
                                                          "timing attack")]),
    ]
    summary = summarize(results)
    assert summary["consensus"] == "approve" and not summary["unanimous"]
    assert summary["agreement"] == pytest.approx(2 / 3, abs=1e-3)
    assert summary["disputed_findings"] == 1
    assert summary["findings"][0]["disputed"] is True
    assert "only C flags a high issue" in summary["headline"]


def test_failed_and_abstaining_jurors_do_not_vote():
    results = [
        _juror("A", "approve", []),
        {"label": "B", "status": "unavailable", "vendor": "X", "error": "no key"},
        _juror("C", "inconclusive", []),
    ]
    summary = summarize(results)
    assert summary["jurors_voting"] == 1
    assert summary["tally"] == {"approve": 1, "request_changes": 0, "abstain": 1,
                                "failed": 1}
    assert summary["consensus"] == "approve" and summary["unanimous"]


def test_no_votes_is_no_quorum_never_an_approval():
    summary = summarize([{"label": "A", "status": "error", "vendor": "X"}])
    assert summary["consensus"] == "no_quorum"
    assert "review the diff yourself" in summary["headline"]


def test_an_even_split_is_split():
    summary = summarize([_juror("A", "approve", []), _juror("B", "request_changes", [])])
    assert summary["consensus"] == "split"


# ---------------- service ----------------------------------------------------

def test_jury_over_a_real_workflow_diff_splits_lenient_and_strict(
        client, container, shop, wait_until):
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    jury = container.jury.convene(wf_id, spec_text="mock:mock=Lenient, mock:strict=Strict",
                                  background=False)
    assert jury["status"] == "completed"
    result = jury["result"]
    by_label = {j["label"]: j for j in result["jurors"]}
    assert by_label["Lenient"]["verdict"] == "approve"
    assert by_label["Strict"]["verdict"] == "request_changes"
    assert result["consensus"] == "split"
    # the strict persona's objection survives the merge, labelled as a dispute
    assert result["findings"] and result["findings"][0]["disputed"]
    assert result["vendors"] == ["Offline mock"]

    body = client.get(f"/api/workflows/{wf_id}/jury").json()
    assert body["jury"]["id"] == jury["id"] and body["jury"]["stale"] is False


def test_an_unconfigured_juror_is_reported_unavailable_not_counted(
        client, container, shop, wait_until):
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    jury = container.jury.convene(wf_id, spec_text="mock:mock, anthropic:claude-sonnet-5",
                                  background=False)
    jurors = {j["provider"]: j for j in jury["result"]["jurors"]}
    assert jurors["anthropic"]["status"] == "unavailable"
    assert "ANTHROPIC_API_KEY" in jurors["anthropic"]["error"]
    assert jury["result"]["jurors_voting"] == 1
    assert jury["result"]["tally"]["failed"] == 1


def test_jury_api_validates_and_runs(client, shop, wait_until):
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    bad = client.post(f"/api/workflows/{wf_id}/jury", json={"jurors": "nope:x"})
    assert bad.status_code == 409 and "unknown provider" in bad.json()["detail"]

    r = client.post(f"/api/workflows/{wf_id}/jury", json={"jurors": "mock:mock, mock:strict"})
    assert r.status_code == 202
    done = wait_until(lambda: (j := client.get(f"/api/workflows/{wf_id}/jury").json()["jury"])
                      and j["status"] == "completed" and j, timeout=30)
    assert done["result"]["jurors_total"] == 2
    assert done["requested_by"] == "anonymous"
    assert client.post("/api/workflows/nope/jury").status_code == 404


def test_a_jury_needs_a_diff(client, shop, wait_until):
    wf = client.post("/api/workflows", json={"repo_id": shop, "goal": "x"}).json()
    wait_until(lambda: client.get(f"/api/workflows/{wf['id']}").json()["state"]
               == "AWAITING_PLAN_APPROVAL", timeout=60)
    r = client.post(f"/api/workflows/{wf['id']}/jury")
    assert r.status_code == 409 and "no diff" in r.json()["detail"]


def test_a_regenerated_diff_makes_the_old_jury_stale(client, container, shop, wait_until):
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    container.jury.convene(wf_id, spec_text="mock:mock", background=False)
    container.db.execute("UPDATE workflows SET diff_text=diff_text || '\n+x' WHERE id=?",
                         (wf_id,))
    assert container.jury.latest(wf_id)["stale"] is True


def test_trust_settings_validate_then_persist(client, container):
    r = client.put("/api/settings/trust", json={"jury_jurors": "mock:mock, bogus:thing"})
    assert r.status_code == 422 and "unknown provider 'bogus'" in r.json()["detail"]

    r = client.put("/api/settings/trust", json={"jury_jurors": "mock:mock=A, mock:strict=B",
                                                "jury_auto": True})
    assert r.status_code == 200
    body = r.json()
    assert [j["label"] for j in body["jurors"]] == ["A", "B"]
    assert all(j["available"] for j in body["jurors"])
    assert body["auto"] is True
    assert container.settings.jury_auto is True
    cfg = client.get("/api/trust/jury/config").json()
    assert cfg["spec"] == "mock:mock=A, mock:strict=B"


def test_jury_auto_convenes_at_the_diff_gate(client, container, shop, wait_until):
    client.put("/api/settings/trust", json={"jury_jurors": "mock:mock, mock:strict",
                                            "jury_auto": True})
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    jury = wait_until(lambda: (j := container.jury.latest(wf_id))
                      and j["status"] == "completed" and j, timeout=30)
    assert jury["requested_by"] == "auto (jury_auto)"
    assert jury["result"]["consensus"] == "split"


def test_default_jury_is_the_platform_model(container):
    cfg = container.jury.configured()
    assert [j["provider"] for j in cfg["jurors"]] == ["mock"]
    assert cfg["jurors"][0]["label"] == "platform model"
