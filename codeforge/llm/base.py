"""LLM provider contract + registry.

Providers are thin REST wrappers (no vendor SDK lock-in). The `mock`
provider makes the whole platform runnable and testable offline.
"""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Iterator

log = logging.getLogger("codeforge.llm")


class LLMError(RuntimeError):
    pass


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def complete(self, system: str, messages: list[dict[str, str]],
                 max_tokens: int = 4096, temperature: float = 0.2,
                 conversation_id: str = "") -> str:
        """messages: [{role: user|assistant, content: str}] → assistant text.

        `conversation_id` is an optional affinity hint, not part of the
        model contract: stateless HTTP providers ignore it. A provider that
        backs onto a long-lived local process (see `ClaudeLocalProvider`)
        uses it to reuse that process across turns of the same conversation
        instead of paying its full startup cost on every message. Passing ""
        (the default) always means "no session affinity" — safe for any
        one-off call that has no real conversation behind it.
        """

    def probe(self) -> str:
        """One-shot connectivity check used by the settings 'Test' button.

        Does a tiny real completion so a misconfigured key or an unreachable
        bridge surfaces immediately. Providers may override for a cheaper path.
        """
        return self.complete(
            "You are a health check. Reply with the single word: ok.",
            [{"role": "user", "content": "ping"}], max_tokens=16)

    def stream(self, system: str, messages: list[dict[str, str]],
              max_tokens: int = 4096, temperature: float = 0.2,
              conversation_id: str = "") -> Iterator[str]:
        """Yield the reply incrementally. Default: no real streaming support —
        yield the full completion as a single chunk. Providers override this
        with a real token/SSE stream where the underlying transport allows it."""
        yield self.complete(system, messages, max_tokens=max_tokens,
                            temperature=temperature, conversation_id=conversation_id)

    def complete_json(self, system: str, messages: list[dict[str, str]],
                      max_tokens: int = 4096, retries: int = 2) -> Any:
        """Call the model and parse a JSON object/array from the reply."""
        last_err = None
        for attempt in range(retries + 1):
            text = self.complete(system, messages, max_tokens=max_tokens)
            try:
                return extract_json(text)
            except ValueError as exc:
                last_err = exc
                messages = messages + [
                    {"role": "assistant", "content": text[:4000]},
                    {"role": "user", "content": "Reply with ONLY the valid JSON, nothing else."},
                ]
                log.warning("JSON parse failed (attempt %s): %s", attempt + 1, exc)
        raise LLMError(f"model did not return valid JSON: {last_err}")


def extract_json(text: str) -> Any:
    """Parse JSON from raw text, tolerating markdown fences and prose."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start_positions = [i for i, ch in enumerate(text) if ch in "{["]
    for start in start_positions[:5]:
        depth = 0
        opener, closer = text[start], {"{": "}", "[": "]"}[text[start]]
        for i in range(start, len(text)):
            if text[i] == opener:
                depth += 1
            elif text[i] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"no JSON found in: {text[:200]!r}")


def with_retries(fn: Callable[[], str], attempts: int = 3, base_delay: float = 1.5) -> str:
    for i in range(attempts):
        try:
            return fn()
        except LLMError:
            raise
        except Exception as exc:  # network/5xx — transient
            if i == attempts - 1:
                raise LLMError(f"LLM call failed after {attempts} attempts: {exc}") from exc
            time.sleep(base_delay * (2 ** i))
    raise LLMError("unreachable")


_PROVIDERS: dict[str, Callable[..., LLMProvider]] = {}


def register_llm(name: str):
    def deco(factory):
        _PROVIDERS[name] = factory
        return factory
    return deco


def available_llm_providers() -> list[str]:
    """Registered provider names, for populating the settings dropdown."""
    import codeforge.llm.providers  # noqa: F401 — registers built-ins
    return sorted(_PROVIDERS)


def known_models_by_provider() -> dict[str, list[str]]:
    """Suggested model IDs per registered provider, for the settings UI.

    Each provider class exposes its own `known_models`; the model field
    itself stays free-text since new IDs ship faster than this list.
    """
    import codeforge.llm.providers  # noqa: F401 — registers built-ins
    return {name: list(getattr(cls, "known_models", [])) for name, cls in _PROVIDERS.items()}


def create_llm(settings) -> LLMProvider:
    import codeforge.llm.providers  # noqa: F401 — registers built-ins
    name = settings.llm_provider
    if name not in _PROVIDERS:
        raise ValueError(f"Unknown LLM provider '{name}'. Registered: {list(_PROVIDERS)}")
    return _PROVIDERS[name](settings=settings)
