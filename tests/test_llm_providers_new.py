"""Gemini and Ollama providers: request shape, routing, and config gating."""

from __future__ import annotations

import httpx
import pytest

from codeforge.config import Settings
from codeforge.llm.base import available_llm_providers, create_llm
from codeforge.llm.providers import GeminiProvider, OllamaProvider


@pytest.fixture
def http_calls(monkeypatch):
    """Fake httpx.post; record request payloads, reply per-host."""
    calls: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers or {}, "json": json})
        if "generativelanguage.googleapis.com" in url:
            body = {"candidates": [{"content": {"parts": [{"text": "gemini reply"}]}}]}
        else:
            body = {"message": {"role": "assistant", "content": "ollama reply"}, "done": True}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    return calls


def test_both_registered():
    providers = available_llm_providers()
    assert "gemini" in providers and "ollama" in providers


# ---------------- Gemini ------------------------------------------------

def test_gemini_requires_api_key():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_llm(Settings(_env_file=None, llm_provider="gemini"))


def test_gemini_request_shape(http_calls):
    provider = create_llm(Settings(_env_file=None, llm_provider="gemini",
                                   gemini_api_key="k", llm_model="gemini-2.5-pro"))
    assert isinstance(provider, GeminiProvider)
    reply = provider.complete("sys", [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "again"},
    ], max_tokens=123, temperature=0.5)
    assert reply == "gemini reply"

    call = http_calls[0]
    assert "models/gemini-2.5-pro:generateContent" in call["url"]
    assert call["headers"]["x-goog-api-key"] == "k"
    assert call["json"]["system_instruction"] == {"parts": [{"text": "sys"}]}
    # assistant → model role mapping
    assert [c["role"] for c in call["json"]["contents"]] == ["user", "model", "user"]
    assert call["json"]["generationConfig"] == {"temperature": 0.5, "maxOutputTokens": 123}


def test_gemini_coerces_stale_claude_model(http_calls):
    provider = create_llm(Settings(_env_file=None, llm_provider="gemini",
                                   gemini_api_key="k", llm_model="claude-sonnet-5"))
    assert provider.model == "gemini-2.5-flash"


# ---------------- Ollama ------------------------------------------------

def test_ollama_needs_no_api_key_and_uses_configured_url(http_calls):
    provider = create_llm(Settings(_env_file=None, llm_provider="ollama",
                                   ollama_url="http://box:11434/", llm_model="qwen2.5-coder"))
    assert isinstance(provider, OllamaProvider)
    reply = provider.complete("sys", [{"role": "user", "content": "hi"}],
                              max_tokens=99, temperature=0.1)
    assert reply == "ollama reply"

    call = http_calls[0]
    assert call["url"] == "http://box:11434/api/chat"        # trailing / stripped
    assert call["json"]["model"] == "qwen2.5-coder"
    assert call["json"]["stream"] is False
    # system prompt rides as the first chat message
    assert call["json"]["messages"][0] == {"role": "system", "content": "sys"}
    assert call["json"]["options"] == {"temperature": 0.1, "num_predict": 99}


def test_ollama_coerces_stale_claude_model(http_calls):
    provider = create_llm(Settings(_env_file=None, llm_provider="ollama",
                                   llm_model="claude-sonnet-5"))
    assert provider.model == "llama3.3"


def test_new_llm_fields_are_editable_and_gemini_key_is_secret():
    from codeforge.config import EDITABLE_LLM_FIELDS, SECRET_FIELDS
    assert {"gemini_api_key", "ollama_url"} <= EDITABLE_LLM_FIELDS
    assert "gemini_api_key" in SECRET_FIELDS


def test_settings_api_can_switch_to_new_providers(client):
    snap = client.get("/api/settings").json()
    assert {"gemini", "ollama"} <= set(snap["catalog"]["llm_providers"])
    assert "gemini_key_set" in snap and "ollama_url" in snap

    # gemini without a key: clean validation error, nothing mutated
    out = client.post("/api/settings/llm/test",
                      json={"provider": "gemini", "model": "gemini-2.5-flash"}).json()
    assert out["ok"] is False and "GEMINI_API_KEY" in out["error"]

    # ollama URL is persisted through the settings update path
    updated = client.put("/api/settings/llm",
                         json={"provider": "mock", "model": "mock",
                               "ollama_url": "http://box:11434"}).json()
    assert updated["ollama_url"] == "http://box:11434"
