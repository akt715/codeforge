"""Client workspace seeding: turn a fresh deployment into a ready-to-sell
service in one command.

An *offer* is a productized service (see docs/BUSINESS-ROADMAP.md). Offers
come in two shapes, told apart by `kind`:

- **repo** (the default — `security-review`, `code-review-board`,
  `release-readiness`, `ticket-to-pr`): names the flow templates to install
  and, for retainer offers, the recurring schedule that runs them and
  delivers the branded report, against a registered git repository.

    codeforge seed-client --offer security-review --repo /path/or/url \\
        [--goal "..."] [--brand "Acme Reviews"] [--no-schedule]

- **knowledge** (`knowledge-assistant`): the product actually being sold to
  non-repo clients — a self-hosted chat assistant grounded in *their*
  documents, not code. It ingests a folder into a knowledge scope and mints
  a read-only share link, so onboarding is:

    codeforge seed-client --offer knowledge-assistant --docs /path/to/handbook \\
        [--kb-scope org] [--brand "Acme Assistant"]

  Limitations, both inherent to what `ShareService`/`KnowledgeService` do
  today rather than oversights here: the assistant is read-only (no writes,
  no tool loop — see `codeforge/shares.py`), and re-seeding the same folder
  under a different `--brand` does not rename an already-minted share link
  (the label is fixed at creation; see `_seed_knowledge_offer`).

Idempotent for both shapes: an already-registered repo (by resolved name) is
reused, templates install once (tag check, same rule as the demo seed), an
already-ingested document is skipped (content-hash compare in
`KnowledgeService.upsert_external`), and an already-minted share for the same
default label is reused rather than duplicated.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

log = logging.getLogger("codeforge.offers")

OFFERS: dict[str, dict] = {
    "security-review": {
        "title": "AI Security Review (retainer)",
        "kind": "repo",
        "templates": ("security-review",),
        "goal": "Review recent changes for security issues before release.",
        "schedule": {"every": "week", "weekday": 0, "at": "09:00"},
    },
    "code-review-board": {
        "title": "AI Code Review Board (retainer)",
        "kind": "repo",
        "templates": ("code-review-board",),
        "goal": "Review the current state of the codebase for correctness, "
                "architecture, and performance concerns.",
        "schedule": {"every": "week", "weekday": 0, "at": "09:00"},
    },
    "release-readiness": {
        "title": "Release readiness check (retainer)",
        "kind": "repo",
        "templates": ("release-readiness",),
        "goal": "Assess whether the next release is safe to ship.",
        "schedule": {"every": "week", "weekday": 3, "at": "09:00"},
    },
    "ticket-to-pr": {
        "title": "Ticket-to-PR automation (on demand)",
        "kind": "repo",
        "templates": ("github-issue-to-pr", "jira-story-to-pr", "fix-bug"),
        "goal": "",
        "schedule": None,          # runs are driven by tickets, not a clock
    },
    "knowledge-assistant": {
        "title": "AI Knowledge Assistant (self-hosted)",
        "kind": "knowledge",
        # No flow templates and nothing on a clock — this offer's delivery
        # mechanism is the share link itself, answered live, not a report.
        "templates": (),
        "goal": "",
        "schedule": None,
        "kb_scope": "org",         # default target scope; overridable per call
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


def _seed_repo_offer(container, offer_id: str, offer: dict, repo_ref: str,
                     goal: str, brand: str, schedule: bool) -> dict:
    """The original flow: register + index a repo, install its templates,
    wire the recurring schedule."""
    if not repo_ref:
        raise ValueError(f"offer {offer_id!r} needs a repository "
                         "(pass repo_ref / CLI: --repo)")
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

    return {
        "offer": offer_id, "title": offer["title"],
        "repo_id": repo["id"], "repo_name": repo["name"],
        "flows_installed": [f["id"] for f in flows],
        "schedule_id": schedule_doc["id"] if schedule_doc else "",
        "schedule": (schedule_doc or {}).get("describe", ""),
        "delivers_report": bool(schedule_doc),
        "brand": container.settings.brand_name,
    }


def _seed_knowledge_offer(container, offer_id: str, offer: dict, docs: str,
                          kb_scope: str, label: str, brand: str,
                          expires_days: float) -> dict:
    """Ingest a folder of client documents into a knowledge scope and mint a
    read-only share link over it — the knowledge-assistant product, which has
    no repo, no flow templates, and delivers nothing on a clock: the share
    link *is* the delivery.

    Idempotency here is keyed on the share's label rather than the docs path
    (`ShareService` has no natural key of its own), so the default label is
    derived from the folder name: re-running with the same `--docs` and no
    explicit `--label` reuses the existing, non-revoked share instead of
    minting a second one. `KnowledgeService.upsert_external` (via
    `ingest_folder`) separately de-duplicates documents by content hash, so a
    re-run is cheap either way.
    """
    if not docs:
        raise ValueError(f"offer {offer_id!r} needs a folder of documents "
                         "(pass docs / CLI: --docs)")
    scope = kb_scope or offer.get("kb_scope", "org")

    from codeforge.knowledge import SCOPES as KNOWLEDGE_SCOPES
    if scope not in KNOWLEDGE_SCOPES:
        raise ValueError(f"unknown knowledge scope {scope!r}; "
                         f"known: {list(KNOWLEDGE_SCOPES)}")

    ingest = container.knowledge.ingest_folder(scope, docs)

    docs_name = Path(ingest["folder"]).name or "knowledge-base"
    share_label = label or f"{docs_name} knowledge assistant"
    existing_share = next(
        (s for s in container.shares.list()
         if s.get("label") == share_label and s.get("kb_scope") == scope
         and not s.get("revoked")), None)
    if existing_share is not None:
        share, share_url = existing_share, ""   # token unrecoverable on reuse
    else:
        share = container.shares.create(share_label, kb_scope=scope,
                                        ttl_days=expires_days)
        share_url = container.public_url(f"/s/{share['token']}")

    if brand:
        container.reconfigure_branding(brand_name=brand)

    return {
        "offer": offer_id, "title": offer["title"],
        "kb_scope": scope, "docs_folder": ingest["folder"],
        "documents_added": ingest["added"],
        "documents_unchanged": ingest["unchanged"],
        "documents_skipped": ingest["skipped_count"],
        "missing_parsers": ingest.get("missing_parsers", {}),
        "share_id": share["share_id"], "share_url": share_url,
        "share_reused": existing_share is not None,
        "delivers_report": False,
        "brand": container.settings.brand_name,
    }


def seed_client(container, offer_id: str, repo_ref: str = "", goal: str = "",
                brand: str = "", schedule: bool = True, docs: str = "",
                kb_scope: str = "", label: str = "",
                expires_days: float = 0.0) -> dict:
    """Provision one client engagement. Returns a summary dict.

    Branches on the offer's `kind` rather than threading repo/docs
    conditionals through one function body: a **repo** offer registers +
    indexes `repo_ref` and installs flow templates (`_seed_repo_offer`); a
    **knowledge** offer ingests `docs` and mints a share link
    (`_seed_knowledge_offer`). The two summary shapes differ accordingly —
    callers branch on `summary["offer"]`/`OFFERS[...]["kind"]` if they need
    to tell them apart, rather than probing for absent keys.
    """
    if offer_id not in OFFERS:
        raise ValueError(f"unknown offer {offer_id!r}; known: {sorted(OFFERS)}")
    offer = OFFERS[offer_id]

    if offer.get("kind") == "knowledge":
        summary = _seed_knowledge_offer(container, offer_id, offer, docs,
                                        kb_scope, label, brand, expires_days)
    else:
        summary = _seed_repo_offer(container, offer_id, offer, repo_ref,
                                   goal, brand, schedule)

    log.info("client workspace seeded: %s", summary)
    return summary
