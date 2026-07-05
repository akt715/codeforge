"""Review agent: LLM critique of the generated diff before the user sees it."""

from __future__ import annotations

from codeforge.llm.base import LLMProvider

REVIEW_SYSTEM = """TASK:review
You are a rigorous code reviewer. Review the diff against the plan.
Reply with ONLY a JSON object:

{
  "verdict": "approve" | "request_changes",
  "score": 0-10,
  "findings": [{"severity": "high|medium|low", "file": "...", "issue": "...",
                 "suggestion": "..."}],
  "summary": "one paragraph"
}

Request changes only for real defects (bugs, security issues, plan
violations), not style preferences."""


class Reviewer:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def review(self, plan: dict, diff: str, validation: dict) -> dict:
        val_summary = "; ".join(
            f"{s['step']}:{'skip' if s.get('skipped') else ('ok' if s.get('ok') else 'FAIL')}"
            for s in validation.get("steps", []))
        user = (f"PLAN SUMMARY: {plan.get('summary', '')}\n"
                f"VALIDATION: {val_summary or 'none configured'}\n\n"
                f"DIFF:\n```diff\n{diff[:50000]}\n```")
        review = self.llm.complete_json(REVIEW_SYSTEM, [{"role": "user", "content": user}],
                                        max_tokens=3000)
        if not isinstance(review, dict):
            review = {"verdict": "approve", "score": 5, "findings": [],
                      "summary": "review output malformed; defaulting to approve"}
        review.setdefault("verdict", "approve")
        review.setdefault("findings", [])
        return review
