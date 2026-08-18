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
  Leads (below) do not change that: a lead is a note the visitor writes about
  *themselves*, stored next to the share; it grants the visitor nothing and
  reaches nothing the read-only turn could not already see.

The binding collection doubles as the transcript index: it is the only record
of which conversations a share produced, so `conversations()` enumerates it and
the API joins each id against the chat history. The message text itself stays in
the chat tables — duplicating it here would mean two copies to delete when a
client asks for their conversation to be removed.

Three known limitations, all deliberate rather than overlooked:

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
   `MAX_LEADS_PER_CONVERSATION` bounds lead spam the same coarse way, per
   conversation rather than per visitor — a determined script can still open
   conversations to keep writing rows.
3. **A lead is personal data in plaintext.** Unlike tokens, an email address is
   only useful if it can be read back, so it is stored as given. That makes a
   share with lead capture on a GDPR-relevant store: deleting a share row does
   not delete its leads today, and there is no retention window. Anyone
   switching this on for EU visitors needs both, plus a line in their privacy
   notice — the page collects the address, it does not promise anything about it.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import time
import uuid

# Knowledge scopes a share may be pointed at (mirrors knowledge.py scopes).
SCOPES = ("personal", "team", "org")

# Deliberately permissive: this rejects obvious junk ("", "hi", "a@b c") so a
# typo does not become an unreachable lead, and nothing more. Full RFC 5322 is
# unimplementable in a regex and stricter patterns reject real addresses; the
# only test that proves an address works is sending mail to it.
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s.]+(?:\.[^@\s.]+)+$")

# A hand-off note is a sentence or two of context ("we need this by Friday"),
# not a document. Capped because it is unauthenticated visitor input that the
# server stores.
LEAD_NOTE_MAX = 2000

# One visitor legitimately submits once, occasionally twice after a typo. Past
# that it is a script, and there is no rate limit in front of this.
MAX_LEADS_PER_CONVERSATION = 5


class ShareService:
    COLLECTION = "chat_shares"
    BINDINGS = "chat_share_conversations"
    LEADS = "chat_share_leads"
    # Ceiling on every listing here, counts included. A share busy enough to
    # exceed it has outgrown "paste a link to a client" and wants pagination,
    # which nothing in the UI asks for yet — so a saturated count is the
    # honest failure, not a silently truncated page of results.
    LIST_LIMIT = 500

    def __init__(self, store):
        self.store = store

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    @staticmethod
    def _normalized(rec: dict) -> dict:
        """A share record with the fields added after v1 filled in.

        `capture_leads` defaults to True *on read* rather than being backfilled,
        so shares minted before lead capture existed behave like new ones
        without a migration. A copy, never the stored dict, so a reader cannot
        accidentally persist a default it never chose.
        """
        return {**rec, "capture_leads": bool(rec.get("capture_leads", True))}

    def create(self, label: str, repo_id: str = "", kb_scope: str = "",
               ttl_days: float = 0.0, capture_leads: bool = True) -> dict:
        """Mint a link. Returns the record WITH the plaintext token — the only
        time it is ever visible.

        `ttl_days=0` means no expiry. A share must point at something: a repo,
        a knowledge scope, or both — an empty share would answer from the model
        alone with no grounding, which is precisely what we sell against.

        `capture_leads` is on by default because the alternative — a visitor
        hits a question the material does not answer and simply leaves — is the
        failure mode the feature exists to fix. Turn it off for a link where
        collecting an address would be wrong (an internal audience, or a
        jurisdiction where the client has not covered it in a privacy notice).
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
            "capture_leads": bool(capture_leads),
        }
        self.store.put(self.COLLECTION, self._hash(token), record)
        return {**record, "token": token}

    def list(self) -> list[dict]:
        """All shares, live and dead. Never includes a token — only its prefix,
        so the UI can identify a link it can no longer reproduce."""
        return [self._normalized(rec)
                for rec in self.store.find(self.COLLECTION, limit=500)]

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
        return self._normalized(rec)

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

    def unbind_conversation(self, conversation_id: str) -> bool:
        """Forget a share's claim on a conversation that no longer exists.

        A binding outliving its conversation is not harmless: `owns_conversation`
        would keep returning True for an id the chat tables no longer hold, and
        the share's transcript list would carry an entry that opens to nothing.
        """
        return self.store.delete(self.BINDINGS, conversation_id)

    def is_shared_conversation(self, conversation_id: str) -> bool:
        """Whether any share started this conversation.

        Used by bulk history clearing, which spares these by default: a
        visitor's conversation through a public link is a business record with
        a lead attached, not the operator's own chat history, and "clear my
        chats" should not quietly destroy someone else's.
        """
        return self.store.get(self.BINDINGS, conversation_id) is not None

    def owns_conversation(self, share_id: str, conversation_id: str) -> bool:
        """Whether this share started this conversation. Guards the public
        message endpoint against reading another share's history."""
        rec = self.store.get(self.BINDINGS, conversation_id)
        return bool(rec) and rec.get("share_id") == share_id

    def conversations(self, share_id: str) -> list[dict]:
        """Every conversation this share started, newest first.

        Bindings only — `{conversation_id, created_at}`. What was actually said
        lives in the chat tables and is joined on by the caller, because this
        service has no business reading message text and no way to.
        """
        return [{"conversation_id": rec["id"],
                 "created_at": rec.get("created_at") or 0.0}
                for rec in self.store.find(self.BINDINGS,
                                           filters={"share_id": share_id},
                                           limit=self.LIST_LIMIT)]

    def conversation_count(self, share_id: str) -> int:
        """Cheap enough for a list screen, but it is a scan: the document store
        can only count a whole collection, not a filtered slice, so this pays
        one query per share. Fine for the tens-of-shares case this is built
        for; if a deployment ever has thousands, keep a counter on the share."""
        return len(self.conversations(share_id))

    # -- leads ----------------------------------------------------------------

    def add_lead(self, share_id: str, conversation_id: str, email: str,
                 note: str = "", question: str = "") -> dict:
        """Record a visitor's hand-off request against a share.

        Called only after the API has confirmed the conversation belongs to
        this share, so the row cannot be attributed to a link the submitter
        does not hold. `question` is the thing the assistant could not answer —
        without it a lead is just an address, and the whole point is knowing
        what the material was missing when the visitor gave up.

        Raises ValueError (⇒ 422) rather than silently dropping a bad address:
        a lead the operator never learns about is worse than an error the
        visitor can correct.
        """
        email = (email or "").strip()
        if len(email) > 254 or not _EMAIL_RE.match(email):
            raise ValueError("a valid email address is required")
        if self.lead_count(share_id, conversation_id=conversation_id) >= MAX_LEADS_PER_CONVERSATION:
            raise ValueError("too many contact requests for this conversation")
        lead_id = uuid.uuid4().hex[:12]
        # Truncate rather than reject: the length cap protects the store, and a
        # visitor who pasted an essay should still reach a human.
        record = {
            "share_id": share_id,
            "conversation_id": conversation_id,
            "email": email,
            "note": (note or "").strip()[:LEAD_NOTE_MAX],
            "question": (question or "").strip()[:LEAD_NOTE_MAX],
            "created_at": time.time(),
        }
        return self.store.put(self.LEADS, lead_id, record)

    def leads(self, share_id: str) -> list[dict]:
        """Captured contact requests for one share, newest first."""
        return self.store.find(self.LEADS, filters={"share_id": share_id},
                               limit=self.LIST_LIMIT)

    def lead_count(self, share_id: str, conversation_id: str = "") -> int:
        filters = {"share_id": share_id}
        if conversation_id:
            filters["conversation_id"] = conversation_id
        return len(self.store.find(self.LEADS, filters=filters,
                                   limit=self.LIST_LIMIT))
