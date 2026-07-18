"""Connector manifests: one declarative record per integration.

A manifest makes a connector discoverable (GET /api/connectors), states its
capabilities, and declares which Settings fields configure it (and which are
secrets) — the seam that tool permissions and an admin connector UI hang off.
Shipping a new connector = implement the kind's ABC + declare a manifest; the
platform needs no other changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class ConfigField:
    setting: str          # name of the Settings field that configures this
    secret: bool = False  # never expose the value over the API, only presence
    required: bool = True


@dataclass(frozen=True)
class ConnectorManifest:
    id: str
    kind: str             # git | issues | notify | docs | cicd (cloud arrives later)
    title: str
    capabilities: tuple[str, ...]
    config: tuple[ConfigField, ...] = ()
    # connectors without Settings-backed config can only be wired up in code
    sdk_only: bool = False
    # Zero-config connectors (account-login CLIs) detect their own
    # "configured" state instead of checking Settings fields — e.g. is the
    # binary on PATH and does it have a valid login session, or (for a
    # connector whose only field has a non-empty default, like Copilot's
    # bridge_url) a live reachability probe. Takes the current Settings
    # (ignored by detectors that need no runtime config) and returns
    # True/False; exceptions are treated as not-configured.
    detect: Callable[[object], bool] | None = None


_MANIFESTS: dict[str, ConnectorManifest] = {}


def register_manifest(manifest: ConnectorManifest) -> ConnectorManifest:
    _MANIFESTS[manifest.id] = manifest
    return manifest


def connector(manifest: ConnectorManifest):
    """Class decorator: attach + register a manifest alongside the implementation."""
    def deco(cls):
        register_manifest(manifest)
        cls.manifest = manifest
        return cls
    return deco


def get_manifest(connector_id: str) -> ConnectorManifest | None:
    from codeforge.integrations.base import _load_builtins
    _load_builtins()
    return _MANIFESTS.get(connector_id)


def describe_connectors(settings, active_ids: set[str] | None = None) -> list[dict]:
    """Catalog for the API/UI. Never includes secret values — only whether
    each config field is set, and whether the connector is fully configured
    and currently active (selected by the container's factories)."""
    from codeforge.integrations.base import _load_builtins
    _load_builtins()
    active_ids = active_ids or set()
    out = []
    for m in sorted(_MANIFESTS.values(), key=lambda m: (m.kind, m.id)):
        fields = [{"setting": f.setting, "secret": f.secret, "required": f.required,
                   "set": bool(getattr(settings, f.setting, ""))} for f in m.config]
        if m.detect is not None:
            try:
                configured = m.detect(settings)
            except Exception:  # noqa: BLE001 — treat a failing detector as absent
                configured = False
        elif fields:
            required = [f for f in fields if f["required"]]
            # A connector with only optional fields (e.g. Copilot's bridge_url)
            # has an empty `required` list — all([]) is vacuously True, which
            # would call it "configured" with every field left blank. Fall
            # back to "at least one optional field is set" in that case.
            configured = (not m.sdk_only
                          and (all(f["set"] for f in required) if required
                               else any(f["set"] for f in fields)))
        else:
            configured = not m.sdk_only
        out.append({"id": m.id, "kind": m.kind, "title": m.title,
                    "capabilities": list(m.capabilities), "config": fields,
                    "sdk_only": m.sdk_only, "configured": configured,
                    "active": m.id in active_ids})
    return out
