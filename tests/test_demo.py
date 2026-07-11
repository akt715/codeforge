"""Demo workspace seeding: offline, self-contained, idempotent."""

from __future__ import annotations

from codeforge.demo import DEMO_REPO_NAME, seed_demo


def test_seed_demo_builds_a_working_workspace(container, client):
    result = seed_demo(container)
    assert result["seeded"] is True

    repos = client.get("/api/repos").json()
    demo = next(r for r in repos if r["name"] == DEMO_REPO_NAME)
    assert demo["id"] == result["repo_id"]
    # indexed: the code graph saw the payment functions
    assert (demo.get("graph") or {}).get("total_nodes", 0) > 0

    # templates installed as editable flows
    flows = client.get("/api/flows").json()
    tags = {t for f in flows for t in f.get("tags", [])}
    assert {"security-review", "code-review-board", "fix-bug"} <= tags

    # knowledge + prompts seeded
    team = client.get("/api/knowledge/team").json()
    assert any(e["title"] == "Deploy runbook" for e in team)
    prompts = {p["name"] for p in client.get("/api/prompts").json()}
    assert {"release-notes", "bug-triage"} <= prompts

    # code search over the demo repo actually finds the seeded code
    hits = client.post("/api/search",
                       json={"repo_id": demo["id"], "query": "refund payment",
                             "k": 3}).json()
    assert hits


def test_seed_demo_is_idempotent(container):
    first = seed_demo(container)
    second = seed_demo(container)
    assert second["seeded"] is False
    assert second["repo_id"] == first["repo_id"]
