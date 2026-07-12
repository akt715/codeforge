"""Roadmap features #4–6: white-label branding, client workspace seeding
(offers), and the multi-repo org rollup."""

from __future__ import annotations

import time

from codeforge.offers import OFFERS, seed_client


# ---------------- #4 branding ------------------------------------------------

def test_branding_roundtrip_and_validation(client, container):
    assert client.get("/api/branding").json() == {"name": "CodeForge", "accent": ""}

    r = client.put("/api/settings/branding",
                   json={"brand_name": "Acme Reviews", "brand_accent": "#0EA5E9"})
    assert r.status_code == 200
    assert r.json() == {"name": "Acme Reviews", "accent": "#0EA5E9"}
    # un-gated branding endpoint reflects it, and it reaches report rendering
    assert client.get("/api/branding").json()["name"] == "Acme Reviews"
    assert container.settings.brand_name == "Acme Reviews"

    assert client.put("/api/settings/branding",
                      json={"brand_accent": "red"}).status_code == 422
    assert client.put("/api/settings/branding",
                      json={"brand_name": "   "}).status_code == 422
    # persisted so a later container sees it
    from codeforge.config import load_overrides
    assert load_overrides(container.settings.data_dir)["brand_name"] == "Acme Reviews"


def test_brand_name_appears_in_the_report(client, container, wait_until):
    container.reconfigure_branding(brand_name="Nimbus Security",
                                   brand_accent="#111827")
    flow = container.flows.create("sec flow", [
        {"id": "s", "type": "start", "label": "s", "x": 0, "y": 0, "config": {}},
        {"id": "e", "type": "end", "label": "e", "x": 0, "y": 0, "config": {}}],
        [{"source": "s", "target": "e", "when": ""}])
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    wait_until(lambda: client.get(
        f"/api/flow-runs/{run['id']}").json()["status"] == "completed")
    html = client.get(f"/api/flow-runs/{run['id']}/report").text
    assert "Nimbus Security" in html
    assert "#111827" in html


# ---------------- #5 offers / client seeding ---------------------------------

def test_seed_client_installs_offer_and_schedules_delivery(container, tmp_path):
    repo = tmp_path / "clientrepo"
    repo.mkdir()
    (repo / "app.py").write_text("def hello():\n    return 'hi'\n")

    summary = seed_client(container, "security-review", str(repo),
                          goal="Weekly review", brand="Acme Reviews")
    assert summary["offer"] == "security-review"
    assert summary["repo_name"] == "clientrepo"
    assert summary["delivers_report"] is True
    assert summary["brand"] == "Acme Reviews"
    assert "weekly" in summary["schedule"].lower()

    # the schedule is real, tied to the repo, and set to deliver
    scheds = container.flow_schedules.list()
    mine = [s for s in scheds if s["inputs"].get("repo_id") == summary["repo_id"]]
    assert len(mine) == 1 and mine[0]["deliver"] is True
    assert mine[0]["inputs"]["goal"] == "Weekly review"

    # idempotent: same offer + repo doesn't double-install or double-schedule
    again = seed_client(container, "security-review", str(repo))
    assert again["flows_installed"] == []
    assert len([s for s in container.flow_schedules.list()
                if s["inputs"].get("repo_id") == summary["repo_id"]]) == 1


def test_seed_client_no_schedule_flag(container, tmp_path):
    repo = tmp_path / "r2"
    repo.mkdir()
    (repo / "x.py").write_text("x = 1\n")
    summary = seed_client(container, "code-review-board", str(repo),
                          schedule=False)
    assert summary["delivers_report"] is False
    assert summary["schedule_id"] == ""
    assert container.flow_schedules.list() == []


def test_ticket_to_pr_offer_has_no_schedule(container, tmp_path):
    repo = tmp_path / "r3"
    repo.mkdir()
    (repo / "x.py").write_text("x = 1\n")
    summary = seed_client(container, "ticket-to-pr", str(repo))
    # ticket-driven: workflows installed, but nothing on a clock
    assert summary["delivers_report"] is False
    assert len(summary["flows_installed"]) == 3


def test_seed_client_rejects_unknown_offer_and_repo(container):
    import pytest
    with pytest.raises(ValueError, match="unknown offer"):
        seed_client(container, "nope", "/tmp")
    with pytest.raises(ValueError, match="cannot resolve"):
        seed_client(container, "security-review", "/no/such/path/xyz")


def test_offer_templates_all_exist():
    from codeforge.flows.library import TEMPLATES
    known = {t["id"] for t in TEMPLATES}
    for offer in OFFERS.values():
        for tid in offer["templates"]:
            assert tid in known, tid


# ---------------- #6 org overview --------------------------------------------

def test_org_overview_rolls_up_verdicts_and_schedules(client, container,
                                                      wait_until, tmp_path):
    repo = tmp_path / "orgrepo"
    repo.mkdir()
    (repo / "app.py").write_text("def f():\n    return 1\n")
    seed_client(container, "security-review", str(repo), goal="review it")
    repo_id = [r for r in container.pipeline.list_repos()
               if r["name"] == "orgrepo"][0]["id"]

    # run the installed flow so there's a verdict to roll up
    flow = [f for f in container.flows.list()
            if "security-review" in f.get("tags", [])][0]
    client.post(f"/api/flows/{flow['id']}/run",
                json={"inputs": {"repo_id": repo_id, "goal": "review it"}}).json()

    # poll the rollup itself until the verdict has propagated
    def _row():
        ov = client.get("/api/org/overview").json()
        r = [r for r in ov["repos"] if r["repo_id"] == repo_id][0]
        return (ov, r) if r["verdict"] else None
    ov, row = wait_until(_row)
    assert row["schedules"] == 1 and row["delivers"] is True
    assert row["next_run_at"] is not None
    # mock security agent emits one low finding + an approve verdict
    assert row["verdict"] in ("approve", "concerns", "block")
    assert row["findings"]["low"] >= 1
    assert ov["totals"]["with_schedules"] >= 1
    assert ov["totals"]["findings"]["low"] >= 1
