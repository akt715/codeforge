"""Review agent: LLM critique of the generated diff before the user sees it."""

from __future__ import annotations

from codeforge.llm.base import LLMProvider

REVIEW_SYSTEM = """TASK:review
You are a rigorous code reviewer. Review the diff against the plan.
Reply with ONLY a JSON object:

{
  "verdict": "approve" | "request_changes",
  "score": 0-10,
  "findings": [{"severity": "high|medium|low", "file": "...", "line": <int|null>,
                 "category": "bug|security|performance|reliability|maintainability|tests",
                 "issue": "...", "suggestion": "..."}],
  "summary": "one paragraph"
}

`line` is the line number in the NEW version of the file (from the diff hunk
headers) — include it whenever the finding is about specific code.
Request changes only for real defects (bugs, security issues, plan
violations), not style preferences. When a BLAST RADIUS section lists callers
of the changed code, check that the change does not break them."""

_SEVERITIES = ("high", "medium", "low")


def normalize_findings(findings) -> list[dict]:
    """Coerce model output into the finding shape the UI and the trust layer
    rely on. Tolerant by design: a finding with a stray field or a string line
    number is still a finding."""
    out: list[dict] = []
    for f in findings if isinstance(findings, list) else []:
        if not isinstance(f, dict):
            continue
        severity = str(f.get("severity", "low")).lower().strip()
        line = f.get("line")
        try:
            line = int(line) if line not in (None, "", "null") else None
        except (TypeError, ValueError):
            line = None
        out.append({**f, "severity": severity if severity in _SEVERITIES else "low",
                    "file": str(f.get("file") or ""), "line": line,
                    "category": str(f.get("category") or "").lower() or "bug",
                    "issue": str(f.get("issue") or f.get("description") or ""),
                    "suggestion": str(f.get("suggestion") or "")})
    return out


class Reviewer:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def review(self, plan: dict, diff: str, validation: dict, impact: str = "",
               llm: LLMProvider | None = None) -> dict:
        """`impact` is an optional blast-radius summary (who depends on the
        changed code); `llm` lets a caller — the review jury, the canary
        harness — run this exact reviewer on a different model."""
        val_summary = "; ".join(
            f"{s['step']}:{'skip' if s.get('skipped') else ('ok' if s.get('ok') else 'FAIL')}"
            for s in validation.get("steps", []))
        user = (f"PLAN SUMMARY: {plan.get('summary', '')}\n"
                f"VALIDATION: {val_summary or 'none configured'}\n\n"
                + (f"{impact.strip()}\n\n" if impact and impact.strip() else "")
                + f"DIFF:\n```diff\n{diff[:50000]}\n```")
        review = (llm or self.llm).complete_json(
            REVIEW_SYSTEM, [{"role": "user", "content": user}], max_tokens=3000)
        if not isinstance(review, dict):
            # Fail *closed*: an unreadable review must not show the approver a
            # green "approve" it never gave.
            review = {"verdict": "inconclusive", "score": 0, "findings": [],
                      "summary": "The review output was malformed, so there is no "
                                 "verdict — review the diff yourself."}
        review.setdefault("verdict", "approve")
        review["findings"] = normalize_findings(review.get("findings", []))
        return review
