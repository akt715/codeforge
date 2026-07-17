"""Locate locally-installed coding-agent CLIs (claude, codex) on this machine.

Mirrors the search the bridge extension/service used to do: PATH first, then
the VS Code extension's bundled binary as a fallback so nothing breaks for
users who only ever installed the CLI through VS Code. Nothing here talks to
a server — callers spawn the returned path directly.
"""

from __future__ import annotations

import platform
import shutil
from pathlib import Path

_WINDOWS = platform.system() == "Windows"
# Extensions Windows resolves via PATHEXT when a bare name is exec'd; only
# used to widen the search, not required (shutil.which already honors
# PATHEXT on Windows for names already on PATH).
_BIN_EXTS = (".exe", ".cmd", ".bat") if _WINDOWS else ("",)

if _WINDOWS:
    _EXTRA_DIRS = (
        str(Path.home() / "AppData" / "Roaming" / "npm"),
        str(Path.home() / "AppData" / "Local" / "Programs"),
        str(Path.home() / ".local" / "bin"),
    )
else:
    _EXTRA_DIRS = ("/usr/local/bin", "/opt/homebrew/bin",
                   str(Path.home() / ".local" / "bin"),
                   str(Path.home() / ".npm-global" / "bin"))


def _find_on_path(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for d in _EXTRA_DIRS:
        for ext in _BIN_EXTS:
            candidate = Path(d) / f"{name}{ext}"
            if candidate.exists():
                return str(candidate)
    return None


def _newest_matching(ext_dir: Path, prefix: str) -> Path | None:
    if not ext_dir.exists():
        return None
    matches = sorted((p for p in ext_dir.iterdir() if p.name.startswith(prefix)),
                      reverse=True)
    return matches[0] if matches else None


def _bundled_binary(candidate_dir: Path, stem: str) -> str | None:
    for ext in _BIN_EXTS:
        candidate = candidate_dir / f"{stem}{ext}"
        if candidate.exists():
            return str(candidate)
    return None


def find_claude_binary() -> str | None:
    on_path = _find_on_path("claude")
    if on_path:
        return on_path
    ext = _newest_matching(Path.home() / ".vscode" / "extensions", "anthropic.claude-code-")
    if ext:
        found = _bundled_binary(ext / "resources" / "native-binary", "claude")
        if found:
            return found
    return None


def find_codex_binary() -> str | None:
    on_path = _find_on_path("codex")
    if on_path:
        return on_path
    ext = _newest_matching(Path.home() / ".vscode" / "extensions", "openai.chatgpt-")
    if ext:
        bin_root = ext / "bin"
        if bin_root.exists():
            for platform_dir in bin_root.iterdir():
                found = _bundled_binary(platform_dir, "codex")
                if found:
                    return found
    return None


def describe_local_agents() -> dict:
    """Snapshot used by the connector health probes and the CLI status output."""
    claude = find_claude_binary()
    codex = find_codex_binary()
    return {
        "claude": {"installed": claude is not None, "path": claude},
        "codex": {"installed": codex is not None, "path": codex},
    }
