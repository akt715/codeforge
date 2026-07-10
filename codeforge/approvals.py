"""One-click approval links for flow-run gates.

A token is an HMAC-SHA256-signed claim `{run_id, node_id, exp}`; the link
`GET /api/approvals/<token>?action=approve|reject` is the entire credential,
so approvers act straight from email/chat without logging in. Tokens bind to
the specific gate (run + node): once that gate resolves, replaying the link
is a no-op. The signing key is `settings.approval_secret`, or an
auto-generated key persisted at `<data_dir>/approval.secret`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

DEFAULT_TTL_S = 7 * 24 * 3600


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class ApprovalTokens:
    def __init__(self, secret: str = "", data_dir: Path | None = None):
        self.secret = (secret or self._persistent_secret(data_dir)).encode()

    @staticmethod
    def _persistent_secret(data_dir: Path | None) -> str:
        if data_dir is None:
            return secrets.token_hex(32)     # ephemeral (tests)
        path = Path(data_dir) / "approval.secret"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(secrets.token_hex(32))
            path.chmod(0o600)
        return path.read_text().strip()

    def _sig(self, payload: str) -> str:
        return _b64(hmac.new(self.secret, payload.encode(), hashlib.sha256).digest())

    def sign(self, run_id: str, node_id: str, ttl_s: int = DEFAULT_TTL_S) -> str:
        payload = _b64(json.dumps(
            {"run_id": run_id, "node_id": node_id,
             "exp": int(time.time()) + ttl_s},
            separators=(",", ":")).encode())
        return f"{payload}.{self._sig(payload)}"

    def verify(self, token: str) -> dict:
        """Returns the claim {run_id, node_id} or raises ValueError."""
        try:
            payload, sig = token.split(".", 1)
        except ValueError:
            raise ValueError("malformed approval token") from None
        if not hmac.compare_digest(sig, self._sig(payload)):
            raise ValueError("approval token signature mismatch")
        claim = json.loads(_unb64(payload))
        if claim.get("exp", 0) < time.time():
            raise ValueError("approval token expired")
        return {"run_id": claim["run_id"], "node_id": claim["node_id"]}
