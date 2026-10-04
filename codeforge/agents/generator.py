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

EDIT_SYSTEM = """TASK:edit
You are a precise senior engineer implementing ONE file change from an
approved plan. The target file is large, so do NOT return the whole file.
Return only SEARCH/REPLACE edit blocks, as many as the change needs:

<<<<<<< SEARCH
exact existing lines, copied character for character (indentation included)
=======
the lines that replace them
>>>>>>> REPLACE

Rules:
- Each SEARCH must match exactly ONE place in the current file — include a
  few surrounding lines if a snippet alone would be ambiguous.
- Change only what the plan requires; preserve formatting and style.
- Preserve the public interface unless the plan explicitly says to change it,
  and keep the callers shown in RELATED CONTEXT working.
- Do not invent APIs: only call what appears in the file or the context.
- No explanations outside the blocks."""

#: Above this many characters a file is edited with SEARCH/REPLACE blocks, not
#: rewritten whole. A whole-file rewrite needs the model to reproduce every
#: line within its output budget; past ~24 KB (≈7k tokens) that budget, not the
#: model, decides where the file ends — and before this limit existed, files
#: over 40 KB were also cut in the *prompt*, so the model was asked to return
#: "the complete file" having seen only its first 40 KB. Either way the tail of
#: the file was deleted, silently.
WHOLE_FILE_LIMIT = 24_000
#: Edit mode sends the whole file; beyond this it is refused, not truncated.
EDIT_MODE_LIMIT = 600_000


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
        header = (
            f"PLAN SUMMARY: {plan.get('summary', '')}\n"
            f"GOAL: {plan.get('goal', '')}\n\n"
            f"TARGET FILE: {change['path']} (action: {change.get('action', 'modify')})\n"
            f"REASON: {change['reason']}\n"
            f"EXPECTED IMPACT: {change.get('expected_impact', '')}\n\n"
            f"DEPENDENTS & RELATED CONTEXT ({dep_note}):\n"
            f"{ctx.as_prompt(max_chars=8000)}\n\n")
        # A fence longer than any backtick run inside the file: a README or a
        # test holding ``` would otherwise close the block early, and the
        # extracted "complete file" would end at its first code sample.
        fence = fence_for(current)
        large = change.get("action", "modify") != "create" and len(current) > WHOLE_FILE_LIMIT
        if large:
            if len(current) > EDIT_MODE_LIMIT:
                raise ValueError(f"{change['path']} is {len(current):,} characters — too large "
                                 "to edit safely in one model call; split the change")
            user = (header + f"CURRENT CONTENT of {change['path']} "
                             f"(fenced with {fence}):\n{fence}\n{current}\n{fence}\n\n"
                             "Return SEARCH/REPLACE blocks only.")
            reply = self.llm.complete(EDIT_SYSTEM, [{"role": "user", "content": user}],
                                      max_tokens=16000)
            return apply_edit_blocks(current, reply)
        user = (header + f"CURRENT CONTENT of {change['path']} "
                         f"(fenced with {fence}):\n{fence}\n{current}\n{fence}\n\n"
                         f"Return the complete new file content in one code block fenced "
                         f"with exactly {fence} (the file may itself contain shorter fences).")
        reply = self.llm.complete(GENERATE_SYSTEM, [{"role": "user", "content": user}],
                                  max_tokens=16000)
        return _extract_code_block(reply, fallback=current, min_fence=len(fence))


def fence_for(text: str) -> str:
    """A backtick fence longer than any backtick run in `text` (CommonMark:
    a fence closes only on a run at least as long as the one that opened it)."""
    longest = max((len(m) for m in re.findall(r"`+", text or "")), default=0)
    return "`" * max(3, longest + 1)


_FENCE_LINE = re.compile(r"^(`{3,}|~{3,})([^`]*)$")


def _code_blocks(text: str) -> tuple[list[tuple[int, str]], bool]:
    """(opening fence length, body) for each fenced block in `text`, honouring
    fence length; and whether a block was left open (the reply was cut off)."""
    blocks: list[tuple[int, str]] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = _FENCE_LINE.match(lines[i].strip())
        if not m:
            i += 1
            continue
        opener = m.group(1)
        body: list[str] = []
        j = i + 1
        closed = False
        while j < len(lines):
            stripped = lines[j].strip()
            if (stripped and set(stripped) == {opener[0]}
                    and len(stripped) >= len(opener)):
                closed = True
                break
            body.append(lines[j])
            j += 1
        if not closed:
            return blocks, True
        blocks.append((len(opener), "\n".join(body)))
        i = j + 1
    return blocks, False


def _extract_code_block(text: str, fallback: str = "", min_fence: int = 3) -> str:
    blocks, unclosed = _code_blocks(text)
    if unclosed:
        # Writing a half file would delete everything after the cut.
        raise ValueError("the model's reply was cut off inside the code block — "
                         "refusing to write a truncated file")
    if blocks and min_fence > 3 and not any(n >= min_fence for n, _ in blocks):
        # The file contains ``` itself; a reply fenced with ``` was split at
        # the file's first inner fence, and any piece of it would be a partial file.
        raise ValueError("the model fenced the file with a fence the file itself "
                         "contains — its reply cannot be split safely")
    if blocks:
        usable = [b for n, b in blocks if n >= min_fence] or [b for _, b in blocks]
        return max(usable, key=len).rstrip() + "\n"
    stripped = text.strip()
    if stripped and "```" not in stripped:
        return stripped + "\n"
    raise ValueError("model reply contained no code block")


_EDIT_BLOCK = re.compile(
    r"^<{5,9} SEARCH[^\n]*\n(.*?)^={5,9}[ \t]*\n(.*?)^>{5,9} REPLACE[^\n]*$",
    re.S | re.M)


def apply_edit_blocks(current: str, reply: str) -> str:
    """Apply SEARCH/REPLACE blocks to `current`. Every SEARCH must match
    exactly once (after tolerating trailing-whitespace differences); anything
    else fails the file loudly rather than guessing where an edit belongs."""
    blocks = _EDIT_BLOCK.findall(reply)
    if not blocks:
        raise ValueError("the model returned no SEARCH/REPLACE blocks for a large file")
    text = current
    for n, (search, replace) in enumerate(blocks, 1):
        if not search.strip():
            raise ValueError(f"edit block {n} has an empty SEARCH")
        count = text.count(search)
        if count == 1:
            text = text.replace(search, replace, 1)
            continue
        if count > 1:
            raise ValueError(f"edit block {n}: SEARCH matches {count} places — ambiguous")
        # tolerate trailing whitespace on each line
        norm = lambda block: [ln.rstrip() for ln in block.split("\n")]   # noqa: E731
        want = norm(search.rstrip("\n"))
        lines = text.split("\n")
        hits = [i for i in range(len(lines) - len(want) + 1)
                if [ln.rstrip() for ln in lines[i:i + len(want)]] == want]
        if len(hits) != 1:
            raise ValueError(f"edit block {n}: SEARCH text "
                             f"{'not found' if not hits else 'is ambiguous'} in the file")
        i = hits[0]
        new = replace.rstrip("\n").split("\n") if replace.strip() else []
        lines[i:i + len(want)] = new
        text = "\n".join(lines)
    return text
