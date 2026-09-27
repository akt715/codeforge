"""Unified-diff helpers shared by the trust layer.

`parse_unified_diff` in the orchestrator splits a diff for display; these
helpers extract what analysis needs instead — which *line ranges* changed on
each side, so a change can be mapped onto the symbols (functions, classes)
that the code graph knows about.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class FileChange:
    path: str
    old_path: str = ""
    status: str = "modified"                 # added | modified | deleted | renamed
    added: int = 0
    deleted: int = 0
    #: 1-based line numbers touched on each side. `old_lines` are what the
    #: indexed (pre-change) graph can be asked about; a pure insertion is
    #: recorded against the old line it lands after, so it still maps onto
    #: the enclosing function.
    old_lines: set[int] = field(default_factory=set)
    new_lines: set[int] = field(default_factory=set)

    def old_ranges(self) -> list[tuple[int, int]]:
        return _ranges(self.old_lines)


def _ranges(lines: set[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for n in sorted(lines):
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


def _strip_prefix(path: str) -> str:
    path = path.strip()
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def parse_diff(diff_text: str) -> list[FileChange]:
    """Per-file change records with line-level detail from a unified diff."""
    files: list[FileChange] = []
    cur: FileChange | None = None
    old_no = new_no = 0
    old_left = new_left = 0
    in_hunk = False
    for line in (diff_text or "").splitlines():
        if line.startswith("diff --git"):
            parts = line.split(" b/", 1)
            path = parts[1] if len(parts) == 2 else line.split()[-1]
            old = line[len("diff --git "):].split(" b/", 1)[0]
            cur = FileChange(path=_strip_prefix(path), old_path=_strip_prefix(old))
            files.append(cur)
            in_hunk = False
            continue
        if line.startswith("--- ") and not in_hunk:
            # Plain `diff -u` output has no `diff --git` header; start a file
            # record on the `---` line when there is none yet for this file.
            if cur is None or cur.added or cur.deleted:
                cur = FileChange(path="", old_path=_strip_prefix(line[4:].split("\t")[0]))
                files.append(cur)
            continue
        if line.startswith("+++ ") and not in_hunk:
            if cur is not None:
                target = _strip_prefix(line[4:].split("\t")[0])
                if target != "/dev/null":
                    cur.path = cur.path or target
                if not cur.path:
                    cur.path = cur.old_path
            continue
        if cur is None:
            continue
        if line.startswith("new file"):
            cur.status = "added"
            continue
        if line.startswith("deleted file"):
            cur.status = "deleted"
            continue
        if line.startswith("rename from"):
            cur.status = "renamed"
            continue
        m = _HUNK.match(line)
        if m:
            old_no, new_no = int(m.group(1)), int(m.group(3))
            # Counts bound the hunk, so a following file's `--- a/x` header is
            # never mistaken for a deleted line (plain `diff -u` has no
            # `diff --git` separator to reset on).
            old_left = int(m.group(2)) if m.group(2) is not None else 1
            new_left = int(m.group(4)) if m.group(4) is not None else 1
            in_hunk = old_left > 0 or new_left > 0
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            cur.added += 1
            cur.new_lines.add(new_no)
            cur.old_lines.add(max(old_no - 1, 1) if old_no else 1)
            new_no += 1
            new_left -= 1
        elif line.startswith("-"):
            cur.deleted += 1
            cur.old_lines.add(old_no)
            old_no += 1
            old_left -= 1
        elif line.startswith("\\"):
            continue                           # "\ No newline at end of file"
        else:
            old_no += 1
            new_no += 1
            old_left -= 1
            new_left -= 1
        if old_left <= 0 and new_left <= 0:
            in_hunk = False
    for f in files:
        if f.old_path == "/dev/null":
            f.status, f.old_path = "added", ""
        if f.path == "/dev/null":
            f.status, f.path = "deleted", f.old_path
    return [f for f in files if f.path]


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()
