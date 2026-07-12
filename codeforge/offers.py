"""Client workspace seeding: turn a fresh deployment into a ready-to-sell
service in one command.

An *offer* is a productized service (see docs/BUSINESS-ROADMAP.md): it names
the flow templates to install and, for retainer offers, the recurring
schedule that runs them and delivers the branded report. `seed_client()`
registers + indexes the client's repository, installs the offer, and wires
the schedule — so onboarding a new client is:

    codeforge seed-client --offer security-review --repo /path/or/url \\
        [--goal "..."] [--brand "Acme Reviews"] [--no-schedule]

Idempotent: an already-registered repo (by resolved name) is reused, and
templates install once (tag check, same rule as the demo seed).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

log = logging.getLogger("codeforge.offers")

OFFERS: dict[str, dict] = {
    "security-review": {
        "title": "AI Security Review (retainer)",
        "templates": ("security-review",),
        "goal": "Review recent changes for security issues before release.",
        "schedule": {"every": "week", "weekday": 0, "at": "09:00"},
    },
    "code-review-board": {
        "title": "AI Code Review Board (retainer)",
        "templates": ("code-review-board",),
        "goal": "Review the current state of the codebase for correctness, "
                "architecture, and performance concerns.",
        "schedule": {"every": "week", "weekday": 0, "at": "09:00"},
    },
    "release-readiness": {
        "title": "Release readiness check (retainer)",
        "templates": ("release-readiness",),
        "goal": "Assess whether the next release is safe to ship.",
        "schedule": {"every": "week", "weekday": 3, "at": "09:00"},
    },
    "ticket-to-pr": {
        "title": "Ticket-to-PR automation (on demand)",
        "templates": ("github-issue-to-pr", "jira-story-to-pr", "fix-bug"),
        "goal": "",
        "schedule": None,          # runs are driven by tickets, not a clock
    },
}


def _register_repo(container, repo_ref: str) -> dict:
    """Existing repo by id/name, local path, or URL (URL goes through the
    resolver, which registers + indexes GitHub repos it hasn't seen)."""
    for r in container.pipeline.list_repos():
        if repo_ref in (r["id"], r["name"], r.get("url", ""), r.get("local_path", "")):
            return r
    if Path(repo_ref).expanduser().is_dir():
        path = str(Path(repo_ref).expanduser().resolve())
        repo = container.pipeline.register_repo(local_path=path,
                                                name=Path(path).name)
        container.retriever.set_repo_root(repo["id"], repo["local_path"])
        run = container.pipeline.start_run(repo["id"], kind="full")
        deadline = time.time() + 1800
        while time.time() < deadline:
            if container.pipeline.run_status(run["id"])["status"] in (
                    "completed", "failed", "cancelled"):
                break
            time.sleep(2)
        return container.pipeline.get_repo(repo["id"])
    if container.resolver is not None:
        repo = container.resolver.repo_reference(repo_ref)
        if repo:
            return repo
    raise ValueError(f"cannot resolve repository {repo_ref!r} "
                     "(not a registered repo, local path, or known URL)")


def seed_client(container, offer_id: str, repo_ref: str, goal: str = "",
                brand: str = "", schedule: bool = True) -> dict:
    """Provision one client engagement. Returns a summary dict."""
    if offer_id not in OFFERS:
        raise ValueError(f"unknown offer {offer_id!r}; known: {sorted(OFFERS)}")
    offer = OFFERS[offer_id]

    repo = _register_repo(container, repo_ref)

    from codeforge.flows.library import install_template
    installed_tags = {tag for f in container.flows.list()
                      for tag in f.get("tags", [])}
    flows = []
    for template_id in offer["templates"]:
        if template_id not in installed_tags:
            flows.append(install_template(container.flows, template_id))
    primary = flows[0] if flows else next(
        (f for f in container.flows.list()
         if offer["templates"][0] in f.get("tags", [])), None)

    schedule_doc = None
    if schedule and offer["schedule"] and primary is not None:
        existing = [s for s in container.flow_schedules.list(primary["id"])
                    if s.get("inputs", {}).get("repo_id") == repo["id"]]
        if not existing:
            schedule_doc = container.flow_schedules.create(
                primary["id"], dict(offer["schedule"]),
                inputs={"repo_id": repo["id"],
                        "goal": goal or offer["goal"]},
                deliver=True)
        else:
            schedule_doc = existing[0]

    if brand:
        container.reconfigure_branding(brand_name=brand)

    summary = {
        "offer": offer_id, "title": offer["title"],
        "repo_id": repo["id"], "repo_name": repo["name"],
        "flows_installed": [f["id"] for f in flows],
        "schedule_id": schedule_doc["id"] if schedule_doc else "",
        "schedule": (schedule_doc or {}).get("describe", ""),
        "delivers_report": bool(schedule_doc),
        "brand": container.settings.brand_name,
    }
    log.info("client workspace seeded: %s", summary)
    return summary
