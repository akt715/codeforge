"""Demo workspace: seed a realistic, self-contained example environment.

Creates a small "payment-service" project (with a deliberately review-worthy
function), registers and indexes it, installs the flow templates the guided
demo walks through, and seeds knowledge + prompt examples. Everything runs
offline with llm_provider=mock, so the demo works with zero credentials.

Idempotent — a second run finds the demo repo and does nothing.

Usage:
    codeforge --demo            (seed on launch, via the CLI launcher)
    python -m codeforge.demo    (seed against the configured data dir)
"""

from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path

log = logging.getLogger("codeforge.demo")

DEMO_REPO_NAME = "payment-service (demo)"

_FILES = {
    "README.md": """# payment-service

Example service used by the CodeForge guided demo: a tiny payments API
with a couple of deliberately review-worthy corners for the agents to find.
""",
    "payments/__init__.py": "",
    "payments/models.py": '''"""Payment domain models."""

from dataclasses import dataclass


@dataclass
class Payment:
    id: str
    amount_cents: int
    currency: str
    status: str = "pending"   # pending | captured | refunded | failed


@dataclass
class Refund:
    payment_id: str
    amount_cents: int
    reason: str = ""
''',
    "payments/processor.py": '''"""Payment processing — the demo's review target."""

from payments.models import Payment, Refund

_LEDGER: dict[str, Payment] = {}


def capture(payment: Payment) -> Payment:
    """Capture a pending payment."""
    if payment.status != "pending":
        raise ValueError(f"cannot capture a {payment.status} payment")
    payment.status = "captured"
    _LEDGER[payment.id] = payment
    return payment


def refund(payment_id, amount_cents):
    # NOTE: no validation that the amount does not exceed the captured
    # amount, no currency handling, and a float division below — exactly
    # the kind of thing the Security/Reviewer agents should flag.
    payment = _LEDGER.get(payment_id)
    fee = amount_cents / 100 * 2.9
    payment.status = "refunded"
    return Refund(payment_id=payment_id, amount_cents=amount_cents - int(fee))


def daily_total() -> int:
    """Sum of captured payments, in cents."""
    return sum(p.amount_cents for p in _LEDGER.values()
               if p.status == "captured")
''',
    "tests/test_processor.py": '''from payments.models import Payment
from payments.processor import capture, daily_total


def test_capture_marks_payment_captured():
    p = capture(Payment(id="p1", amount_cents=500, currency="USD"))
    assert p.status == "captured"


def test_daily_total_counts_captured_only():
    capture(Payment(id="p2", amount_cents=250, currency="USD"))
    assert daily_total() >= 250
''',
}

_KNOWLEDGE = [
    ("team", "Deploy runbook",
     "payment-service deploys via GitHub Actions on merge to main. "
     "Rollback: revert the merge commit; the pipeline redeploys the previous "
     "image automatically. On-call: check #payments-alerts first.",
     ["runbook", "deploy"]),
    ("org", "API conventions",
     "All monetary amounts are integers in minor units (cents). Public "
     "endpoints are versioned under /v1. Breaking changes require a "
     "deprecation window of one minor release.",
     ["conventions", "api"]),
]

_PROMPTS = [
    ("release-notes",
     "Write concise release notes for the following changes, grouped by "
     "area, in markdown:\n\n{{changes}}",
     "docs"),
    ("bug-triage",
     "Triage this bug report. Reply with severity (P0-P3), the likely "
     "component, and the next diagnostic step.\n\nReport:\n{{report}}",
     "support"),
]

_TEMPLATES = ["security-review", "code-review-board", "fix-bug"]


def _write_demo_project(root: Path) -> Path:
    project = root / "payment-service"
    project.mkdir(parents=True, exist_ok=True)
    for rel, content in _FILES.items():
        f = project / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content)
    if not (project / ".git").exists():
        env = {"GIT_AUTHOR_NAME": "CodeForge Demo", "GIT_AUTHOR_EMAIL": "demo@codeforge",
               "GIT_COMMITTER_NAME": "CodeForge Demo",
               "GIT_COMMITTER_EMAIL": "demo@codeforge"}
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        subprocess.run(["git", "-C", str(project), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(project), "commit", "-qm",
                        "demo: initial payment-service"], check=True, env=env)
    return project


def seed_demo(container, wait_for_index: bool = True) -> dict:
    """Seed the demo workspace into the given container. Returns a summary."""
    existing = [r for r in container.pipeline.list_repos()
                if r.get("name") == DEMO_REPO_NAME]
    if existing:
        return {"seeded": False, "reason": "demo repo already present",
                "repo_id": existing[0]["id"]}

    project = _write_demo_project(Path(container.settings.data_dir) / "demo")
    repo = container.pipeline.register_repo(local_path=str(project),
                                            name=DEMO_REPO_NAME)
    container.retriever.set_repo_root(repo["id"], repo["local_path"])
    run = container.pipeline.start_run(repo["id"], kind="full")
    if wait_for_index:
        deadline = time.time() + 120
        while time.time() < deadline:
            status = container.pipeline.run_status(run["id"])["status"]
            if status in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.5)

    from codeforge.flows.library import install_template
    flows = []
    installed_tags = {tag for f in container.flows.list()
                      for tag in f.get("tags", [])}
    for template_id in _TEMPLATES:
        if template_id not in installed_tags:
            flows.append(install_template(container.flows, template_id)["id"])

    for scope, title, content, tags in _KNOWLEDGE:
        if not any(e["title"] == title for e in container.knowledge.list(scope)):
            container.knowledge.add(scope, title, content, tags=tags)

    existing_prompts = {p["name"] for p in container.prompts.list()}
    for name, template, category in _PROMPTS:
        if name not in existing_prompts:
            container.prompts.create(name, template, category=category)

    log.info("demo workspace seeded: repo %s, %d flows installed",
             repo["id"], len(flows))
    return {"seeded": True, "repo_id": repo["id"], "flows_installed": flows,
            "knowledge_entries": len(_KNOWLEDGE), "prompts": len(_PROMPTS)}


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    from codeforge.container import Container
    result = seed_demo(Container())
    print(result)


if __name__ == "__main__":
    main()
