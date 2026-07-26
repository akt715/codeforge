"""Credential storage kept out of the plaintext settings file.

The runtime-overrides file (`settings.overrides.json`) exists so that edits made
in the UI survive a restart. It was also persisting API keys, OAuth tokens and
SMTP passwords as plaintext JSON, which is a poor place for them:

* it sits inside the data directory, which people copy around, back up, attach to
  bug reports and occasionally commit;
* it is written world-readable by default (`Path.write_text` honours the umask);
* anything that dumps or diffs settings leaks every credential at once.

This module moves credentials into their own store and leaves the overrides file
holding nothing sensitive. Resolution order on read:

1. **Environment variable** (`CODEFORGE_<FIELD>`) — nothing on disk at all, and
   the right answer for containers and CI.
2. **Secret file** — `<data_dir>/secrets.json`, created `0600` (owner-only) and
   never merged into the overrides file.

Deliberately *not* the macOS keychain, despite being the obvious candidate:
`security add-generic-password` takes the value as a command-line argument, which
makes it visible in `ps` to every other process on the machine for the duration
of the call. Trading a file-permission risk for an argv-disclosure risk is not an
improvement. Keychain remains available manually — export the value as an env var
from a login script and precedence 1 picks it up.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path

log = logging.getLogger("codeforge.secrets")

SECRET_FILENAME = "secrets.json"
_OWNER_ONLY = stat.S_IRUSR | stat.S_IWUSR       # 0600


def secret_path(data_dir: Path | str) -> Path:
    return Path(data_dir) / SECRET_FILENAME


def env_name(field: str) -> str:
    """Settings field -> environment variable, matching Settings' env_prefix."""
    return f"CODEFORGE_{field.upper()}"


def _read_file(data_dir: Path | str) -> dict[str, str]:
    path = secret_path(data_dir)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("ignoring unreadable secret file %s: %s", path, exc)
        return {}
    return {k: v for k, v in raw.items() if isinstance(v, str)}


def _write_file(data_dir: Path | str, values: dict[str, str]) -> Path:
    """Write the secret file with owner-only permissions.

    Permissions are set *before* the content is written, so there is no window in
    which a fresh file holds credentials at the default umask.
    """
    path = secret_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=_OWNER_ONLY)
    try:
        path.chmod(_OWNER_ONLY)
    except OSError as exc:                       # e.g. an exotic filesystem
        log.warning("could not restrict permissions on %s: %s", path, exc)
    path.write_text(json.dumps(values, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_secrets(data_dir: Path | str, fields: frozenset[str] | set[str]) -> dict[str, str]:
    """Resolve every known secret field. Env wins over the file; blanks dropped."""
    stored = _read_file(data_dir)
    out: dict[str, str] = {}
    for field in fields:
        value = os.environ.get(env_name(field)) or stored.get(field, "")
        if value:
            out[field] = value
    return out


def save_secrets(data_dir: Path | str, changes: dict[str, str],
                 fields: frozenset[str] | set[str]) -> list[str]:
    """Persist secret fields. Returns the field names written.

    An empty string clears a credential — that is how the UI unconfigures an
    integration, so it must delete the entry rather than store `""`.
    """
    updates = {k: v for k, v in changes.items() if k in fields and isinstance(v, str)}
    if not updates:
        return []
    stored = _read_file(data_dir)
    for field, value in updates.items():
        if value:
            stored[field] = value
        else:
            stored.pop(field, None)
    _write_file(data_dir, stored)
    return sorted(updates)


def migrate_plaintext_secrets(data_dir: Path | str, overrides_file: Path,
                              fields: frozenset[str] | set[str]) -> list[str]:
    """Move any secrets already sitting in the overrides file into the store.

    This is the whole point of shipping the change rather than just documenting
    it: existing installs have live credentials in plaintext right now, and they
    will not be re-entered by hand. Called from `load_overrides`, so the first
    read after upgrading relocates them and rewrites the overrides file without
    them.

    Returns the field names moved (empty when there was nothing to do).
    """
    if not overrides_file.exists():
        return []
    try:
        raw = json.loads(overrides_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(raw, dict):
        return []

    found = {k: v for k, v in raw.items()
             if k in fields and isinstance(v, str) and v}
    if not found:
        return []

    stored = _read_file(data_dir)
    for field, value in found.items():
        # Never overwrite an already-migrated secret with a stale plaintext copy.
        stored.setdefault(field, value)
    _write_file(data_dir, stored)

    remaining = {k: v for k, v in raw.items() if k not in found}
    try:
        overrides_file.write_text(json.dumps(remaining, indent=2), encoding="utf-8")
    except OSError as exc:
        log.error("moved secrets to %s but could not rewrite %s: %s — the plaintext "
                  "copies are still there, please remove them",
                  secret_path(data_dir), overrides_file, exc)
        return []

    moved = sorted(found)
    log.warning(
        "Moved %d credential(s) out of %s into %s (owner-only). "
        "They were previously stored in plaintext: %s. "
        "Rotating them is recommended, since anything that read or copied that "
        "file has seen them.",
        len(moved), overrides_file.name, secret_path(data_dir).name, ", ".join(moved))
    return moved
