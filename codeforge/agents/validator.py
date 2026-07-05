"""Validator: formatter → tests → linter → static analysis inside the workspace.

Commands come from Settings (or per-repo overrides later). Empty commands
are skipped. The workflow proceeds to diff-approval only when required
steps pass; the full output is stored on the workflow for the UI.
"""

from __future__ import annotations

from codeforge.agents.executor import ExecutionEngine
from codeforge.config import Settings


class Validator:
    def __init__(self, executor: ExecutionEngine, settings: Settings):
        self.executor = executor
        self.settings = settings

    def validate(self, workflow_id: str) -> dict:
        steps = [
            ("format", self.settings.format_command, False),   # formatter failures are not fatal
            ("tests", self.settings.test_command, True),
            ("lint", self.settings.lint_command, True),
            ("static_analysis", self.settings.static_analysis_command, True),
        ]
        results, passed = [], True
        for name, command, required in steps:
            if not command.strip():
                results.append({"step": name, "skipped": True})
                continue
            res = self.executor.run_command(workflow_id, command,
                                            timeout=self.settings.validation_timeout_seconds)
            ok = res["exit_code"] == 0
            results.append({"step": name, "skipped": False, "ok": ok, **res})
            if required and not ok:
                passed = False
        return {"passed": passed, "steps": results}
