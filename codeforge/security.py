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

Plus `redact_pii`, a text masker applied to anything long-lived that was
derived from customer data (claims audit blobs, log lines).
"""

from __future__ import annotations

import hashlib
import re
import secrets
import time
import uuid

ROLE_ORDER = {"viewer": 0, "operator": 1, "admin": 2}


def role_at_least(role: str, required: str) -> bool:
    return ROLE_ORDER.get(role, -1) >= ROLE_ORDER[required]


# Ordered most-specific first and applied in sequence, because the patterns
# genuinely overlap: an unformatted 16-digit card number is also a valid match
# for the phone pattern, and masking it as a phone number would leak four more
# digits than masking it as a card does.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # local part kept to one character: enough for a human to recognise "was
    # that the jordan@ address?" without the value being usable.
    ("email", re.compile(r"\b([A-Za-z0-9])[A-Za-z0-9._%+-]*@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
     r"\1***@***"),
    ("card", re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[card-redacted]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "***-**-****"),
    # Last four kept: it is what a caller is asked to confirm on the phone, and
    # it is not enough to reach anybody.
    ("phone", re.compile(r"(?<![\d.])(\+?\d[\d().\- ]{6,}\d)(?![\d.])"), None),
)


def redact_pii(text: str) -> str:
    """Mask emails, phone numbers, SSN-like strings and card numbers.

    Deliberately lossy but *recognisable* — `j***@***`, `***-***-1234` — rather
    than blanket `[redacted]`. An audit trail exists to be read, and a support
    engineer needs to be able to tell two claimants apart in it; a trail where
    every contact detail is the same opaque token is compliant and useless.

    This is a defence in depth, not a parser: it will mask the occasional
    innocent long number, and a determined free-text field can smuggle a phone
    number past it in words. It is applied to text that has *already* been
    minimised (document bytes never reach the audit trail at all — only ids and
    hashes), and it makes the common accidental disclosure much less likely.
    """
    if not text:
        return text
    out = str(text)
    for name, pattern, replacement in _PII_PATTERNS:
        if name == "phone":
            out = pattern.sub(_mask_phone, out)
        else:
            out = pattern.sub(replacement, out)
    return out


def _mask_phone(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(1))
    # Below 7 digits it is not a phone number; it is a reference, a page count
    # or a policy fragment, and masking those makes the trail unreadable.
    if len(digits) < 7:
        return match.group(0)
    return f"***-***-{digits[-4:]}"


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
