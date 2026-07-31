"""LLM usage tracking: every completion is metered — tokens (estimated),
cost (indicative), latency, and the context it ran in (which flow run/node,
or "platform") — so runs are traceable and costed (Phase 6).

`TrackedLLM` wraps any `LLMProvider`; the container wraps the platform
provider and every per-agent provider, so nothing else changes. Providers
return plain text (no vendor usage payloads over the bridge), so tokens are
estimated at ~4 chars/token and costs from an indicative $/Mtok table —
treat both as directional, not billing-grade.
"""

from __future__ import annotations

import contextvars
import threading
import time
from collections import deque

from codeforge.llm.base import LLMProvider

_context: contextvars.ContextVar[str] = contextvars.ContextVar(
    "llm_context", default="platform")


def set_context(label: str):
    """Label subsequent LLM calls on this thread (returns a reset token)."""
    return _context.set(label)


def reset_context(token) -> None:
    _context.reset(token)


# indicative $ per million tokens (input, output) by model-id prefix.
# Longest prefix wins; unknown models cost 0 (still counted).
COST_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5": (5.0, 25.0),
    "claude-opus": (15.0, 75.0),
    "claude-sonnet": (3.0, 15.0),
    "claude-haiku": (1.0, 5.0),
    "gpt-5": (1.25, 10.0),
    "gpt-4o": (2.5, 10.0),
    "o3": (2.0, 8.0),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
}


def _estimate_tokens(text: str) -> int:
    return max(len(text) // 4, 1) if text else 0


def _cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    match = max((p for p in COST_PER_MTOK if model.startswith(p)),
                key=len, default="")
    if not match:
        return 0.0
    inp, out = COST_PER_MTOK[match]
    return round((prompt_tokens * inp + completion_tokens * out) / 1_000_000, 6)


class UsageTracker:
    def __init__(self, capacity: int = 2000):
        self._lock = threading.Lock()
        self.records: deque[dict] = deque(maxlen=capacity)
        self.totals = {"calls": 0, "errors": 0, "prompt_tokens": 0,
                       "completion_tokens": 0, "cost": 0.0}
        self.by_model: dict[str, dict] = {}
        self.by_context: dict[str, dict] = {}

    def record(self, provider: str, model: str, prompt_chars: int,
               completion_chars: int, duration_ms: int, ok: bool) -> None:
        prompt_tokens = _estimate_tokens("x" * prompt_chars)
        completion_tokens = _estimate_tokens("x" * completion_chars)
        cost = _cost(model, prompt_tokens, completion_tokens)
        context = _context.get()
        entry = {"ts": time.time(), "provider": provider, "model": model,
                 "context": context, "prompt_tokens": prompt_tokens,
                 "completion_tokens": completion_tokens, "cost": cost,
                 "duration_ms": duration_ms, "ok": ok}
        with self._lock:
            self.records.append(entry)
            self.totals["calls"] += 1
            self.totals["errors"] += 0 if ok else 1
            self.totals["prompt_tokens"] += prompt_tokens
            self.totals["completion_tokens"] += completion_tokens
            self.totals["cost"] = round(self.totals["cost"] + cost, 6)
            for bucket, key in ((self.by_model, f"{provider}/{model}"),
                                (self.by_context, context)):
                agg = bucket.setdefault(key, {"calls": 0, "prompt_tokens": 0,
                                              "completion_tokens": 0, "cost": 0.0})
                agg["calls"] += 1
                agg["prompt_tokens"] += prompt_tokens
                agg["completion_tokens"] += completion_tokens
                agg["cost"] = round(agg["cost"] + cost, 6)

    def snapshot(self, recent: int = 50) -> dict:
        with self._lock:
            return {"totals": dict(self.totals),
                    "by_model": {k: dict(v) for k, v in self.by_model.items()},
                    "by_context": {k: dict(v) for k, v in self.by_context.items()},
                    "recent": list(self.records)[-recent:],
                    "note": "tokens estimated at ~4 chars/token; costs indicative"}

    def for_context_prefix(self, prefix: str) -> dict[str, dict]:
        """Aggregates for every context label starting with `prefix` —
        used to attach LLM usage to flow-run traces."""
        with self._lock:
            return {k: dict(v) for k, v in self.by_context.items()
                    if k.startswith(prefix)}


class TrackedLLM(LLMProvider):
    """Transparent metering wrapper around any provider."""

    def __init__(self, inner: LLMProvider, usage: UsageTracker):
        self.inner = inner
        self.usage = usage

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.inner.name

    @property
    def model(self) -> str:
        return (getattr(self.inner, "model", "")
                or getattr(getattr(self.inner, "settings", None), "llm_model", ""))

    def probe(self) -> str:
        return self.inner.probe()      # health checks are not usage

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        prompt_chars = len(system) + sum(len(m.get("content", "")) for m in messages)
        started = time.time()
        try:
            reply = self.inner.complete(system, messages, max_tokens=max_tokens,
                                        temperature=temperature,
                                        conversation_id=conversation_id)
        except Exception:
            self.usage.record(self.name, self.model, prompt_chars, 0,
                              round((time.time() - started) * 1000), ok=False)
            raise
        self.usage.record(self.name, self.model, prompt_chars, len(reply or ""),
                          round((time.time() - started) * 1000), ok=True)
        return reply

    def stream(self, system, messages, max_tokens=4096, temperature=0.2,
              conversation_id: str = ""):
        """Same metering as complete(), recorded once the stream is exhausted
        (a partially-consumed generator — e.g. a cancelled chat — is never
        billed for tokens that were never actually delivered)."""
        prompt_chars = len(system) + sum(len(m.get("content", "")) for m in messages)
        started = time.time()
        reply_chars = 0
        try:
            for chunk in self.inner.stream(system, messages, max_tokens=max_tokens,
                                           temperature=temperature,
                                           conversation_id=conversation_id):
                reply_chars += len(chunk)
                yield chunk
        except Exception:
            self.usage.record(self.name, self.model, prompt_chars, reply_chars,
                              round((time.time() - started) * 1000), ok=False)
            raise
        self.usage.record(self.name, self.model, prompt_chars, reply_chars,
                          round((time.time() - started) * 1000), ok=True)
