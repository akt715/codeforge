"""Review agent: LLM critique of the generated diff before the user sees it."""

from __future__ import annotations

import re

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


#: Diff characters per review call. Larger diffs are reviewed in file-aligned
#: chunks — the old single call cut the diff at 50 KB and still returned a
#: verdict, so everything past the cut was "approved" unseen.
CHUNK_CHARS = 45_000


def split_diff(diff: str, limit: int = CHUNK_CHARS) -> list[str]:
    """File-aligned chunks of at most `limit` characters. A single file larger
    than `limit` is split on hunk boundaries (its header repeated), so no
    line is ever dropped."""
    files: list[str] = []
    for part in re.split(r"(?m)^(?=diff --git )", diff):
        if part.strip():
            files.append(part)
    pieces: list[str] = []
    for f in files:
        if len(f) <= limit:
            pieces.append(f)
            continue
        head, _, rest = f.partition("\n@@")
        hunks = ["@@" + h for h in ("\n@@" + rest).split("\n@@") if h.strip()]
        cur = head + "\n"
        for h in hunks:
            if len(cur) + len(h) > limit and cur != head + "\n":
                pieces.append(cur)
                cur = head + "\n"
            cur += h + ("\n" if not h.endswith("\n") else "")
        pieces.append(cur)
    chunks: list[str] = []
    for p in pieces:
        if chunks and len(chunks[-1]) + len(p) <= limit:
            chunks[-1] += p
        else:
            chunks.append(p)
    return chunks or [diff]


class Reviewer:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def review(self, plan: dict, diff: str, validation: dict, impact: str = "",
               llm: LLMProvider | None = None) -> dict:
        """`impact` is an optional blast-radius summary (who depends on the
        changed code); `llm` lets a caller — the review jury, the canary
        harness — run this exact reviewer on a different model. Diffs larger
        than one call are reviewed in chunks and the verdicts combined: the
        change is approved only if every part is."""
        chunks = split_diff(diff) if len(diff) > CHUNK_CHARS else [diff]
        reviews = [self._review_one(plan, chunk, validation, impact, llm, i, len(chunks))
                   for i, chunk in enumerate(chunks, 1)]
        if len(reviews) == 1:
            return reviews[0]
        verdicts = [r["verdict"] for r in reviews]
        verdict = ("request_changes" if "request_changes" in verdicts else
                   "inconclusive" if "inconclusive" in verdicts else "approve")
        scores = [r["score"] for r in reviews if isinstance(r.get("score"), (int, float))]
        return {"verdict": verdict, "score": min(scores) if scores else 0,
                "findings": [f for r in reviews for f in r["findings"]],
                "summary": f"Large diff reviewed in {len(reviews)} parts. " + " ".join(
                    f"[{i}/{len(reviews)}] {r.get('summary', '')}"
                    for i, r in enumerate(reviews, 1)),
                "parts": len(reviews)}

    def _review_one(self, plan, diff, validation, impact, llm, part, parts) -> dict:
        val_summary = "; ".join(
            f"{s['step']}:{'skip' if s.get('skipped') else ('ok' if s.get('ok') else 'FAIL')}"
            for s in validation.get("steps", []))
        user = (f"PLAN SUMMARY: {plan.get('summary', '')}\n"
                f"VALIDATION: {val_summary or 'none configured'}\n\n"
                + (f"{impact.strip()}\n\n" if impact and impact.strip() else "")
                + (f"This is part {part} of {parts} of a large diff; review only this "
                   "part, but judge it against the whole plan.\n\n" if parts > 1 else "")
                + f"DIFF:\n```diff\n{diff}\n```")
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
