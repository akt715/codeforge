"""Code-generation agent: applies an approved plan inside a workspace."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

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
- Preserve the public interface unless the plan explicitly says to change it:
  keep exported function/method/class signatures compatible with the callers
  shown in RELATED CONTEXT. If a signature MUST change, update every caller you
  can see and keep the rest working (e.g. defaulted params), never break them
  silently.
- Do not invent APIs: only call functions, methods, and imports that appear in
  the current file or the related context.
- If the plan action is "create", write the full new file."""


class CodeGenerator:
    def __init__(self, llm: LLMProvider, retriever: Retriever, executor: ExecutionEngine,
                 concurrency: int = 3):
        self.llm = llm
        self.retriever = retriever
        self.executor = executor
        self.concurrency = max(1, int(concurrency))

    def apply_plan(self, workflow_id: str, repo_id: str, plan: dict,
                   on_progress=None, should_abort=None, on_file=None) -> list[dict]:
        """Apply every file change in the plan. Returns per-file results.
        Files generate concurrently (up to `concurrency`): each file's LLM
        call depends only on the plan and the repo's indexed context — never
        on the other files being generated — so parallelism changes
        wall-clock time, not output.
        `on_progress(detail)` is the human-readable live feed;
        `on_file(info)` is the structured feed for the live diff view;
        `should_abort()` is polled around each file so a cancelled workflow
        stops generating instead of burning LLM turns nobody will use."""
        progress = on_progress or (lambda detail: None)
        notify = on_file or (lambda info: None)
        abort = should_abort or (lambda: False)
        changes = plan.get("files_to_change", [])
        total = len(changes)

        def run_one(i: int, change: dict) -> dict | None:
            path, action = change["path"], change.get("action", "modify")
            if abort():
                log.info("workflow %s is terminal — skipping %s (%s/%s)",
                         workflow_id, path, i + 1, total)
                return None
            info = {"path": path, "action": action, "index": i + 1, "total": total}
            notify(info | {"status": "generating"})
            progress(f"{action} {path} ({i + 1}/{total}) — generating…")
            try:
                if action == "delete":
                    self.executor.delete_file(workflow_id, path)
                    notify(info | {"status": "done"})
                    progress(f"{path} ({i + 1}/{total}) — deleted")
                    return {"path": path, "action": action, "ok": True}
                current = self.executor.read_file(workflow_id, path)
                new_content = self._generate(repo_id, plan, change, current)
                if action == "modify" and current and new_content.strip() == current.strip():
                    notify(info | {"status": "unchanged"})
                    progress(f"{path} ({i + 1}/{total}) — no changes produced")
                    return {"path": path, "action": action, "ok": True,
                            "note": "no changes produced"}
                self.executor.write_file(workflow_id, path, new_content)
                notify(info | {"status": "done"})
                progress(f"{path} ({i + 1}/{total}) — written")
                return {"path": path, "action": action, "ok": True}
            except Exception as exc:
                log.exception("generation failed for %s", path)
                notify(info | {"status": "failed", "error": str(exc)[:200]})
                progress(f"{path} ({i + 1}/{total}) — FAILED: {str(exc)[:120]}")
                return {"path": path, "action": action, "ok": False,
                        "error": str(exc)[:500]}

        if total == 0:
            return []
        with ThreadPoolExecutor(max_workers=min(self.concurrency, total),
                                thread_name_prefix=f"gen-{workflow_id}") as pool:
            results = list(pool.map(run_one, range(total), changes))
        return [r for r in results if r is not None]

    def _generate(self, repo_id: str, plan: dict, change: dict, current: str) -> str:
        # Two kinds of context, gathered differently on purpose:
        #  1. Semantic retrieval (vector + keyword) for how similar code in the
        #     repo is written — helps the model match conventions.
        #  2. DIRECT graph lookup of this file's dependents — the code that
        #     calls into / extends the file and would break if its interface
        #     changes. The generator already knows the target path, so we look
        #     its callers up structurally instead of hoping a fuzzy query
        #     surfaces them. Measured on beam/OpenHands, this roughly doubles
        #     the share of real callers the model sees (fuzzy retrieval finds
        #     the target file only ~half the time on a large repo).
        ctx = self.retriever.retrieve(repo_id, f"{plan['goal']} {change['reason']}",
                                      k=5, expand=False)
        dependents = []
        if change.get("action", "modify") != "create":
            dependents = self.retriever.dependents_of_file(repo_id, change["path"], limit=12)
        # Dependents lead (priority=2) so they survive the char budget.
        ctx.snippets = dependents + ctx.snippets

        dep_note = (
            "The following code DEPENDS ON this file and will break if you change "
            "its public interface incompatibly — keep these call sites working:"
            if dependents else
            "No in-repo code was found depending on this file's interface.")
        user = (
            f"PLAN SUMMARY: {plan.get('summary', '')}\n"
            f"GOAL: {plan.get('goal', '')}\n\n"
            f"TARGET FILE: {change['path']} (action: {change.get('action', 'modify')})\n"
            f"REASON: {change['reason']}\n"
            f"EXPECTED IMPACT: {change.get('expected_impact', '')}\n\n"
            f"DEPENDENTS & RELATED CONTEXT ({dep_note}):\n"
            f"{ctx.as_prompt(max_chars=8000)}\n\n"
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
