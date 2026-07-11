"""Git operations used by ingestion and the execution engine.

Plain subprocess calls — no GitPython dependency. Every function takes an
explicit working directory; nothing here touches global state.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


class GitError(RuntimeError):
    pass


# Credentials embedded in remote URLs (https://user:token@host/...) must never
# reach error messages — they end up in the workflows table and the UI.
_URL_CREDS = re.compile(r"(?<=://)[^/@\s]+(?=@)")


def _redact(text: str) -> str:
    return _URL_CREDS.sub("***", text)


def run_git(cwd: str | Path, *args: str, check: bool = True, timeout: int = 600) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise GitError(_redact(f"git {' '.join(args)} failed: {proc.stderr.strip()[:500]}"))
    return proc.stdout


def clone(url: str, dest: Path, depth: int = 0, token: str = "") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    auth_url = url
    if token and url.startswith("https://") and "@" not in url:
        auth_url = url.replace("https://", f"https://x-access-token:{token}@")
    args = ["clone"]
    if depth > 0:
        args += ["--depth", str(depth)]
    args += [auth_url, str(dest)]
    proc = subprocess.run(["git", *args], capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise GitError(_redact(f"clone failed: {proc.stderr.strip()[:500]}"))


def fetch_and_update(repo_dir: Path, branch: str) -> None:
    run_git(repo_dir, "fetch", "origin", branch)
    run_git(repo_dir, "checkout", branch)
    run_git(repo_dir, "reset", "--hard", f"origin/{branch}")


def head_commit(repo_dir: Path) -> str:
    return run_git(repo_dir, "rev-parse", "HEAD").strip()


def default_branch(repo_dir: Path) -> str:
    out = run_git(repo_dir, "symbolic-ref", "refs/remotes/origin/HEAD", check=False).strip()
    if out:
        return out.rsplit("/", 1)[-1]
    return run_git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD").strip()


@dataclass
class ChangedFiles:
    added: list[str]
    modified: list[str]
    deleted: list[str]
    renamed: list[tuple[str, str]]   # (old, new) — covers moved files too

    @property
    def to_index(self) -> list[str]:
        return self.added + self.modified + [new for _, new in self.renamed]

    @property
    def to_remove(self) -> list[str]:
        return self.deleted + [old for old, _ in self.renamed]

    @property
    def empty(self) -> bool:
        return not (self.added or self.modified or self.deleted or self.renamed)


def _parse_name_status(out: str) -> ChangedFiles:
    changes = ChangedFiles([], [], [], [])
    for line in out.splitlines():
        parts = line.split("\t")
        status = parts[0]
        if status.startswith("R") and len(parts) == 3:
            changes.renamed.append((parts[1], parts[2]))
        elif status == "A":
            changes.added.append(parts[1])
        elif status == "M":
            changes.modified.append(parts[1])
        elif status == "D":
            changes.deleted.append(parts[1])
        elif status.startswith("C") and len(parts) == 3:
            changes.added.append(parts[2])
    return changes


def diff_commits(repo_dir: Path, old: str, new: str) -> ChangedFiles:
    """Changed files between two commits with rename/move detection (-M)."""
    return _parse_name_status(run_git(repo_dir, "diff", "--name-status", "-M85", old, new))


def diff_working_tree(repo_dir: Path, since_commit: str) -> ChangedFiles:
    """Changed files between a commit and the current working tree — commits,
    staged and unstaged edits, and untracked (non-ignored) files alike.

    This is what incremental sync must use for repos registered by local
    path: a developer's latest work is on disk, not necessarily committed.
    """
    changes = _parse_name_status(
        run_git(repo_dir, "diff", "--name-status", "-M85", since_commit))
    seen = set(changes.to_index)
    untracked = run_git(repo_dir, "ls-files", "--others", "--exclude-standard").splitlines()
    changes.added.extend(p for p in untracked if p and p not in seen)
    return changes


def file_git_meta(repo_dir: Path, path: str) -> dict:
    out = run_git(repo_dir, "log", "-1", "--format=%H|%an|%aI", "--", path, check=False).strip()
    if not out or "|" not in out:
        return {}
    commit, author, date = out.split("|", 2)
    return {"commit_hash": commit, "author": author, "last_modified": date}


def is_git_repo(path: Path) -> bool:
    return (path / ".git").exists()
