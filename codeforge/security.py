"""Security & governance: API keys with roles, org policies, audit trail.

Three small services on document storage (purposes `auth` and `audit`):

- `ApiKeyService` — bearer keys (`cfk_…`) stored as SHA-256 hashes, each with
  a role. Roles are ordered: viewer < operator < admin. The legacy
  `auth_token` setting keeps working and acts as an admin credential.
- `PolicyService` — one org-wide policy document: connectors and flow node
  types an admin has switched off. Enforced at the container's service
  getters (disabled connector ⇒ "not configured") and in the flow runner
  (disabled node type fails the run before execution).
- `AuditLog` — append-only trail of mutating API calls and approval-link
  resolutions: who did what, when, with what outcome.
"""

from __future__ import annotations

import hashlib
import secrets
import time
import uuid

ROLE_ORDER = {"viewer": 0, "operator": 1, "admin": 2}


def role_at_least(role: str, required: str) -> bool:
    return ROLE_ORDER.get(role, -1) >= ROLE_ORDER[required]


class ApiKeyService:
    COLLECTION = "api_keys"

    def __init__(self, store):
        self.store = store

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def create(self, name: str, role: str) -> dict:
        """Returns the record WITH the plaintext token — the only time it is
        ever visible; only its hash is stored."""
        if role not in ROLE_ORDER:
            raise ValueError(f"unknown role {role!r}; known: {sorted(ROLE_ORDER)}")
        if not name.strip():
            raise ValueError("key name is required")
        token = f"cfk_{secrets.token_hex(24)}"
        record = {"key_id": uuid.uuid4().hex[:12], "name": name.strip(),
                  "role": role, "prefix": token[:9], "created_at": time.time(),
                  "last_used_at": None}
        self.store.put(self.COLLECTION, self._hash(token), record)
        return {**record, "token": token}

    def list(self) -> list[dict]:
        return self.store.find(self.COLLECTION, limit=500)

    def revoke(self, key_id: str) -> bool:
        for rec in self.store.find(self.COLLECTION, limit=500):
            if rec.get("key_id") == key_id:
                return self.store.delete(self.COLLECTION, rec["id"])
        return False

    def resolve(self, token: str) -> dict | None:
        """Key record for a presented bearer token, or None."""
        if not token.startswith("cfk_"):
            return None
        rec = self.store.get(self.COLLECTION, self._hash(token))
        if rec is None:
            return None
        # coarse last-used stamp (minute granularity avoids a write per call)
        if (rec.get("last_used_at") or 0) < time.time() - 60:
            rec["last_used_at"] = time.time()
            self.store.put(self.COLLECTION, rec["id"], rec)
        return rec

    def count(self) -> int:
        return self.store.count(self.COLLECTION)


class PolicyService:
    COLLECTION = "policies"
    DOC_ID = "org"
    FIELDS = ("disabled_connectors", "disabled_node_types")

    def __init__(self, store):
        self.store = store

    def get(self) -> dict:
        doc = self.store.get(self.COLLECTION, self.DOC_ID) or {}
        return {"disabled_connectors": list(doc.get("disabled_connectors", [])),
                "disabled_node_types": list(doc.get("disabled_node_types", []))}

    def set(self, **changes) -> dict:
        unknown = set(changes) - set(self.FIELDS)
        if unknown:
            raise ValueError(f"unknown policy fields: {sorted(unknown)}")
        if "disabled_node_types" in changes and changes["disabled_node_types"] is not None:
            from codeforge.flows.nodes import NODE_SPECS
            bad = set(changes["disabled_node_types"]) - set(NODE_SPECS)
            if bad:
                raise ValueError(f"unknown node types: {sorted(bad)}")
        policy = self.get()
        policy.update({k: sorted(set(v)) for k, v in changes.items()
                       if v is not None})
        self.store.put(self.COLLECTION, self.DOC_ID, policy)
        return self.get()

    def connector_allowed(self, name: str) -> bool:
        return name not in self.get()["disabled_connectors"]

    def node_allowed(self, node_type: str) -> bool:
        return node_type not in self.get()["disabled_node_types"]


class AuditLog:
    COLLECTION = "trail"

    def __init__(self, store):
        self.store = store

    def record(self, actor: str, action: str, detail: dict | None = None,
               status: str = "ok") -> None:
        entry = {"ts": time.time(), "actor": actor, "action": action,
                 "status": status, "detail": detail or {}}
        self.store.put(self.COLLECTION, uuid.uuid4().hex[:16], entry)

    def list(self, limit: int = 200, actor: str | None = None,
             action: str | None = None) -> list[dict]:
        filters = {}
        if actor:
            filters["actor"] = actor
        if action:
            filters["action"] = action
        return self.store.find(self.COLLECTION, filters=filters or None,
                               limit=limit)
