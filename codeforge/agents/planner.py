"""Planning agent: goal + retrieved context → structured implementation plan."""

from __future__ import annotations

from codeforge.agents.retriever import RetrievedContext
from codeforge.llm.base import LLMProvider

PLAN_SYSTEM = """TASK:plan
You are a senior software architect. Given a goal and retrieved code context,
produce an implementation plan as a single JSON object with EXACTLY these keys:

{
  "summary": "<2-3 sentence overview of the approach>",
  "files_to_change": [{"path": "...", "action": "modify|create|delete",
                        "reason": "why this file changes",
                        "expected_impact": "behavioral impact"}],
  "risks": ["..."],
  "dependencies": ["files/systems this change depends on"],
  "test_strategy": "how to verify",
  "migration_requirements": "data/schema migrations or 'None'",
  "breaking_changes": ["..."],
  "estimated_complexity": "trivial|small|medium|large",
  "confidence": 0.0-1.0
}

Rules:
- Only plan changes to files that appear in the context or clearly must exist.
- Be conservative: fewer files, smaller diffs, no speculative refactors.
- Reply with ONLY the JSON object."""


class Planner:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def plan(self, goal: str, context: RetrievedContext, ticket_text: str = "") -> dict:
        user = f"GOAL:\n{goal}\n"
        if ticket_text:
            user += f"\nTICKET DETAILS:\n{ticket_text[:4000]}\n"
        user += "\nCANDIDATE FILES:\n" + "\n".join(f"- {p}" for p in context.file_list()[:30])
        user += f"\n\nRETRIEVED CODE CONTEXT:\n{context.as_prompt()}"
        plan = self.llm.complete_json(PLAN_SYSTEM, [{"role": "user", "content": user}],
                                      max_tokens=4096)
        if not isinstance(plan, dict) or "files_to_change" not in plan:
            raise ValueError("planner returned malformed plan")
        plan.setdefault("summary", goal)
        plan.setdefault("risks", [])
        plan.setdefault("confidence", 0.5)
        plan.setdefault("estimated_complexity", "medium")
        plan["goal"] = goal
        plan["context_files"] = context.file_list()[:30]
        return plan
