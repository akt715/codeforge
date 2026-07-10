"""Code-generation agent: applies an approved plan inside a workspace."""

from __future__ import annotations

import logging
import re

from codeforge.agents.executor import ExecutionEngine
from codeforge.agents.retriever import Retriever
from codeforge.llm.base import LLMProvider

log = logging.getLogger("codeforge.generator")

GENERATE_SYSTEM = """TASK:generate
You are a precise senior engineer implementing ONE file change from an
approved plan. You will receive the plan, the target file's current content,
and related code context.

Rules:
- Return the COMPLETE new content of the target file inside a single fenced
  code block. No explanations outside the block.
- Change only what the plan requires; preserve formatting, imports, comments.
- Match the file's existing style exactly.
- If the plan action is "create", write the full new file."""


class CodeGenerator:
    def __init__(self, llm: LLMProvider, retriever: Retriever, executor: ExecutionEngine):
        self.llm = llm
        self.retriever = retriever
        self.executor = executor

    def apply_plan(self, workflow_id: str, repo_id: str, plan: dict,
                   on_progress=None) -> list[dict]:
        """Apply every file change in the plan. Returns per-file results.
        `on_progress(detail)` is called around each file so long multi-file
        edits surface live status instead of minutes of silence."""
        progress = on_progress or (lambda detail: None)
        changes = plan.get("files_to_change", [])
        results = []
        for i, change in enumerate(changes, start=1):
            path, action = change["path"], change.get("action", "modify")
            progress(f"{action} {path} ({i}/{len(changes)}) — generating…")
            try:
                if action == "delete":
                    self.executor.delete_file(workflow_id, path)
                    results.append({"path": path, "action": action, "ok": True})
                    continue
                current = self.executor.read_file(workflow_id, path)
                new_content = self._generate(repo_id, plan, change, current)
                if action == "modify" and current and new_content.strip() == current.strip():
                    results.append({"path": path, "action": action, "ok": True,
                                    "note": "no changes produced"})
                    progress(f"{path} ({i}/{len(changes)}) — no changes produced")
                    continue
                self.executor.write_file(workflow_id, path, new_content)
                results.append({"path": path, "action": action, "ok": True})
                progress(f"{path} ({i}/{len(changes)}) — written")
            except Exception as exc:
                log.exception("generation failed for %s", path)
                results.append({"path": path, "action": action, "ok": False, "error": str(exc)[:500]})
                progress(f"{path} ({i}/{len(changes)}) — FAILED: {str(exc)[:120]}")
        return results

    def _generate(self, repo_id: str, plan: dict, change: dict, current: str) -> str:
        ctx = self.retriever.retrieve(repo_id, f"{plan['goal']} {change['path']} {change['reason']}",
                                      k=5, expand=False)
        user = (
            f"PLAN SUMMARY: {plan.get('summary', '')}\n"
            f"GOAL: {plan.get('goal', '')}\n\n"
            f"TARGET FILE: {change['path']} (action: {change.get('action', 'modify')})\n"
            f"REASON: {change['reason']}\n"
            f"EXPECTED IMPACT: {change.get('expected_impact', '')}\n\n"
            f"RELATED CONTEXT:\n{ctx.as_prompt(max_chars=8000)}\n\n"
            f"CURRENT CONTENT of {change['path']}:\n```\n{current[:40000]}\n```\n\n"
            "Return the complete new file content in one fenced code block."
        )
        reply = self.llm.complete(GENERATE_SYSTEM, [{"role": "user", "content": user}],
                                  max_tokens=16000)
        return _extract_code_block(reply, fallback=current)


def _extract_code_block(text: str, fallback: str = "") -> str:
    blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len).rstrip() + "\n"
    stripped = text.strip()
    if stripped and "```" not in stripped:
        return stripped + "\n"
    raise ValueError("model reply contained no code block")
