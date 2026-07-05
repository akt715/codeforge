"""BridgeProvider: Anthropic-shaped calls to the VS Code Claude Bridge."""

from __future__ import annotations

import httpx
import pytest

from codeforge.config import Settings
from codeforge.llm.base import create_llm
from codeforge.llm.providers import BridgeProvider


@pytest.fixture
def bridge_calls(monkeypatch):
    """Fake the bridge endpoint; record request payloads."""
    calls: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json})
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "bridged reply"}],
            "role": "assistant", "model": json["model"],
        }, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    return calls


def _provider(**overrides) -> BridgeProvider:
    settings = Settings(_env_file=None, llm_provider="bridge", **overrides)
    provider = create_llm(settings)
    assert isinstance(provider, BridgeProvider)
    return provider


def test_registered_and_uses_configured_url(bridge_calls):
    provider = _provider(bridge_url="http://localhost:4001/")
    reply = provider.complete("sys", [{"role": "user", "content": "hi"}])
    assert reply == "bridged reply"
    call = bridge_calls[0]
    assert call["url"] == "http://localhost:4001/v1/messages"   # trailing / stripped
    assert call["headers"]["anthropic-version"] == "2023-06-01"
    assert call["json"]["system"] == "sys"


def test_single_message_passes_through_unmodified(bridge_calls):
    _provider().complete("s", [{"role": "user", "content": "just this"}])
    assert bridge_calls[0]["json"]["messages"] == [{"role": "user", "content": "just this"}]


def test_multi_turn_flattened_to_one_user_message(bridge_calls):
    """The VS Code bridge only reads the last user message, so history
    must be folded into a single prompt or it would be silently dropped."""
    history = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "follow-up"},
    ]
    _provider().complete("s", history)
    messages = bridge_calls[0]["json"]["messages"]
    assert len(messages) == 1 and messages[0]["role"] == "user"
    prompt = messages[0]["content"]
    assert "first question" in prompt
    assert "first answer" in prompt
    assert prompt.rstrip().endswith("follow-up")


def test_no_api_key_required():
    provider = _provider()
    assert provider.base_url == "http://localhost:3999"
    assert provider.model  # falls back to a default model
