"""Specialist agents: role-focused LLM reviewers that collaborate through
flows (each role is a flow node type). Every role produces the same structured
report shape so downstream nodes can combine/compare them.

System prompts can be customized per deployment: if the prompt library holds a
prompt named "specialist/<role>", its template (variables: subject, context,
instructions) replaces the built-in user message.
"""

from __future__ import annotations

import logging

from codeforge.llm.base import LLMProvider

log = logging.getLogger("codeforge.specialists")

# role -> (title, focus). Each becomes an `agent.<role>` flow node type.
ROLES: dict[str, tuple[str, str]] = {
    "architect": ("Architect", "system design, module boundaries, coupling, API contracts"),
    "security": ("Security Engineer",
                 "vulnerabilities, authn/authz, secrets handling, injection, OWASP top 10"),
    "performance": ("Performance Engineer",
                    "hot paths, algorithmic complexity, memory, caching, N+1 queries"),
    "devops": ("DevOps Engineer", "CI/CD, deploys, rollback, observability, infrastructure"),
    "data": ("Data Engineer", "pipelines, schemas, data quality, lineage, privacy"),
    "database": ("Database Engineer", "schema design, indexes, migrations, query plans"),
    "cloud": ("Cloud Engineer", "IAM, cost, managed services, scalability, resilience"),
    "release": ("Release Manager", "versioning, changelogs, rollout risk, release gating"),
}

SPECIALIST_SYSTEM = """TASK:specialist
You are the {title} on an engineering team. Your specialty: {focus}.
Assess the subject strictly from that perspective. Reply with ONLY JSON:
{{"summary": "<2-3 sentences>", "verdict": "approve|concerns|block",
  "findings": [{{"severity": "high|medium|low", "issue": "...", "recommendation": "..."}}],
  "risks": ["..."]}}"""


class SpecialistAgent:
    def __init__(self, llm: LLMProvider, prompts=None):
        self.llm = llm            # kept current by the container on hot-swap
        self.prompts = prompts    # optional PromptLibrary for per-role overrides

    def run(self, role: str, subject: str, context: str = "",
            instructions: str = "") -> dict:
        if role not in ROLES:
            raise ValueError(f"unknown specialist role {role!r}; known: {sorted(ROLES)}")
        title, focus = ROLES[role]
        user = self._user_message(role, subject, context, instructions)
        report = self.llm.complete_json(
            SPECIALIST_SYSTEM.format(title=title, focus=focus),
            [{"role": "user", "content": user}], max_tokens=2000)
        if not isinstance(report, dict):
            report = {"summary": str(report)[:500], "verdict": "concerns",
                      "findings": [], "risks": []}
        report.setdefault("summary", "")
        report.setdefault("verdict", "concerns")
        report.setdefault("findings", [])
        report.setdefault("risks", [])
        report["role"] = role
        report["title"] = title
        return report

    def _user_message(self, role: str, subject: str, context: str,
                      instructions: str) -> str:
        if self.prompts is not None:
            try:
                from codeforge.prompts import render_template
                override = next((p for p in self.prompts.list()
                                 if p["name"] == f"specialist/{role}"), None)
                if override:
                    return render_template(override["template"],
                                           {"subject": subject, "context": context,
                                            "instructions": instructions})
            except Exception as exc:  # noqa: BLE001 — a bad override must not break the agent
                log.warning("specialist/%s prompt override failed: %s", role, exc)
        parts = [f"SUBJECT:\n{subject}"]
        if context.strip():
            parts.append(f"CONTEXT:\n{context[:12000]}")
        if instructions.strip():
            parts.append(f"EXTRA INSTRUCTIONS:\n{instructions}")
        return "\n\n".join(parts)
