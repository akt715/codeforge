"""Execution engine: isolated workspaces, file edits, diffs, commits, pushes.

The agent NEVER touches the indexed clone. Every workflow gets its own
workspace (a local git clone on a fresh branch); edits, validation, and
commits happen there, and nothing leaves the workspace until the user has
approved the diff.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from pathlib import Path

from codeforge.ingestion import gitops

log = logging.getLogger("codeforge.executor")


class ExecutionEngine:
    def __init__(self, workspace_root: Path):
        # Absolute: git commands run with cwd inside other repos, so a
        # relative workspace path would resolve against the wrong directory.
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)

    def workspace_path(self, workflow_id: str) -> Path:
        return self.workspace_root / f"wf-{workflow_id}"

    def prepare(self, workflow_id: str, repo_local_path: str, branch_name: str) -> Path:
        ws = self.workspace_path(workflow_id)
        if ws.exists():
            shutil.rmtree(ws)
        src = Path(repo_local_path)
        if gitops.is_git_repo(src):
            gitops.run_git(src.parent, "clone", str(src), str(ws))
            gitops.run_git(ws, "checkout", "-b", branch_name)
        else:
            shutil.copytree(src, ws, ignore=shutil.ignore_patterns(
                ".git", "node_modules", "__pycache__", ".venv"))
            gitops.run_git(ws, "init")
            gitops.run_git(ws, "add", "-A")
            gitops.run_git(ws, "-c", "user.email=agent@codeforge.local",
                           "-c", "user.name=CodeForge", "commit", "-m", "baseline")
            gitops.run_git(ws, "checkout", "-b", branch_name)
        return ws

    def read_file(self, workflow_id: str, path: str) -> str:
        full = self.workspace_path(workflow_id) / path
        return full.read_text(encoding="utf-8", errors="replace") if full.exists() else ""

    def write_file(self, workflow_id: str, path: str, content: str) -> None:
        full = self.workspace_path(workflow_id) / path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")

    def delete_file(self, workflow_id: str, path: str) -> None:
        full = self.workspace_path(workflow_id) / path
        if full.exists():
            full.unlink()

    def diff(self, workflow_id: str) -> str:
        ws = self.workspace_path(workflow_id)
        gitops.run_git(ws, "add", "-A")
        return gitops.run_git(ws, "diff", "--cached")

    def run_command(self, workflow_id: str, command: str, timeout: int = 600) -> dict:
        ws = self.workspace_path(workflow_id)
        started = time.time()
        try:
            proc = subprocess.run(command, shell=True, cwd=str(ws), capture_output=True,
                                  text=True, timeout=timeout)
            return {"command": command, "exit_code": proc.returncode,
                    "stdout": proc.stdout[-8000:], "stderr": proc.stderr[-8000:],
                    "duration_s": round(time.time() - started, 1)}
        except subprocess.TimeoutExpired:
            return {"command": command, "exit_code": -1, "stdout": "",
                    "stderr": f"timed out after {timeout}s",
                    "duration_s": round(time.time() - started, 1)}

    def commit(self, workflow_id: str, message: str) -> str:
        ws = self.workspace_path(workflow_id)
        gitops.run_git(ws, "add", "-A")
        gitops.run_git(ws, "-c", "user.email=agent@codeforge.local",
                       "-c", "user.name=CodeForge Agent", "commit", "-m", message)
        return gitops.head_commit(ws)

    def push(self, workflow_id: str, remote_url: str, branch: str, token: str = "") -> None:
        ws = self.workspace_path(workflow_id)
        url = remote_url
        if token and url.startswith("https://") and "@" not in url:
            url = url.replace("https://", f"https://x-access-token:{token}@")
        gitops.run_git(ws, "push", url, f"HEAD:refs/heads/{branch}", timeout=300)

    def cleanup(self, workflow_id: str) -> None:
        ws = self.workspace_path(workflow_id)
        if ws.exists():
            shutil.rmtree(ws, ignore_errors=True)
