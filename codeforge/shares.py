"""Shareable read-only chat links.

A *share* is a revocable, optionally expiring bearer token that grants an
unauthenticated visitor exactly one capability: ask questions and get grounded,
cited answers over a named repository and/or knowledge scope. Nothing else.

Design notes, because this is the only surface in CodeForge reachable without
an API key:

- Tokens (`cfs_…`) are stored as SHA-256 hashes, never in plaintext — same
  treatment as `ApiKeyService` keys, so a leaked database yields no live links.
- `resolve()` is the single gate: it returns `None` for an unknown, revoked or
  expired token, so callers cannot accidentally honour a dead link.
- Conversations started through a share are *bound* to it. The public message
  endpoint must check `owns_conversation()` before appending, otherwise a
  visitor holding one link could guess another conversation's id and read a
  different client's history.
- The read-only guarantee is not enforced here — it lives in
  `ConversationManager.send_shared_stream()`, which runs no tool loop at all.
  This service only decides *whether* a link is live and *what* it points at.

Two known limitations, both deliberate rather than overlooked:

1. **The token travels in the URL path**, which is what makes a share a link you
   can paste to a client. The audit trail redacts it (see `_audit_path` in the
   API), but the *web server's* access log does not: uvicorn writes the full
   request line, so a live token lands in `access.log`. Mitigate by disabling
   the access log, filtering that route, or fronting the app with a proxy that
   strips it. The durable fix is to have `GET /s/{token}` set an HttpOnly cookie
   and redirect to a token-less path, so the credential appears once at page
   load instead of on every message — worth doing before a link goes to a
   security-sensitive client.
2. **There is no rate limit.** `SHARE_MAX_TURNS` bounds one conversation, but a
   visitor can start unlimited conversations, and each turn spends LLM tokens.
   A public link handed to a real client needs a per-share request cap first.
"""

from __future__ import annotations

import hashlib
import secrets
import time
import uuid

# Knowledge scopes a share may be pointed at (mirrors knowledge.py scopes).
SCOPES = ("personal", "team", "org")


class ShareService:
    COLLECTION = "chat_shares"
    BINDINGS = "chat_share_conversations"

    def __init__(self, store):
        self.store = store

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def create(self, label: str, repo_id: str = "", kb_scope: str = "",
               ttl_days: float = 0.0) -> dict:
        """Mint a link. Returns the record WITH the plaintext token — the only
        time it is ever visible.

        `ttl_days=0` means no expiry. A share must point at something: a repo,
        a knowledge scope, or both — an empty share would answer from the model
        alone with no grounding, which is precisely what we sell against.
        """
        label = label.strip()
        if not label:
            raise ValueError("a share label is required")
        if kb_scope and kb_scope not in SCOPES:
            raise ValueError(f"unknown scope {kb_scope!r}; known: {list(SCOPES)}")
        if not repo_id and not kb_scope:
            raise ValueError("a share must grant a repo_id, a kb_scope, or both")
        token = f"cfs_{secrets.token_urlsafe(32)}"
        record = {
            "share_id": uuid.uuid4().hex[:12],
            "label": label,
            "repo_id": repo_id,
            "kb_scope": kb_scope,
            "prefix": token[:10],
            "created_at": time.time(),
            "expires_at": (time.time() + ttl_days * 86400) if ttl_days else None,
            "revoked": False,
            "last_used_at": None,
            "uses": 0,
        }
        self.store.put(self.COLLECTION, self._hash(token), record)
        return {**record, "token": token}

    def list(self) -> list[dict]:
        """All shares, live and dead. Never includes a token — only its prefix,
        so the UI can identify a link it can no longer reproduce."""
        return self.store.find(self.COLLECTION, limit=500)

    def revoke(self, share_id: str) -> bool:
        """Kill a link without deleting its row, so the audit trail still shows
        the share existed and was used."""
        for rec in self.store.find(self.COLLECTION, limit=500):
            if rec.get("share_id") == share_id:
                rec["revoked"] = True
                self.store.put(self.COLLECTION, rec["id"], rec)
                return True
        return False

    def resolve(self, token: str) -> dict | None:
        """The share a presented token grants, or None if it is unknown,
        malformed, revoked or expired."""
        if not token or not token.startswith("cfs_"):
            return None
        rec = self.store.get(self.COLLECTION, self._hash(token))
        if rec is None or rec.get("revoked"):
            return None
        expires_at = rec.get("expires_at")
        if expires_at and time.time() > expires_at:
            return None
        return rec

    def record_use(self, share: dict) -> None:
        """Coarse usage stamp. Minute granularity so a chatty visitor does not
        cause a store write per message."""
        if (share.get("last_used_at") or 0) < time.time() - 60:
            share["last_used_at"] = time.time()
            share["uses"] = int(share.get("uses") or 0) + 1
            self.store.put(self.COLLECTION, share["id"], share)

    # -- conversation binding -------------------------------------------------

    def bind_conversation(self, share_id: str, conversation_id: str) -> None:
        self.store.put(self.BINDINGS, conversation_id,
                       {"share_id": share_id, "created_at": time.time()})

    def owns_conversation(self, share_id: str, conversation_id: str) -> bool:
        """Whether this share started this conversation. Guards the public
        message endpoint against reading another share's history."""
        rec = self.store.get(self.BINDINGS, conversation_id)
        return bool(rec) and rec.get("share_id") == share_id
