"""Ollama Cloud provider authentication and request-shape tests."""

from __future__ import annotations

import httpx
import pytest

from codeforge.config import Settings
from codeforge.llm.base import create_llm
from codeforge.llm.providers import OllamaCloudProvider


def test_ollama_cloud_requires_an_api_key():
    with pytest.raises(ValueError, match="CODEFORGE_OLLAMA_API_KEY"):
        create_llm(Settings(_env_file=None, llm_provider="ollama_cloud"))


def test_ollama_cloud_uses_remote_api_and_bearer_key(monkeypatch):
    seen: dict = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, json=json, timeout=timeout)
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "cloud reply"}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    provider = create_llm(Settings(
        _env_file=None,
        llm_provider="ollama_cloud",
        llm_model="gpt-oss:120b",
        ollama_api_key="test-key",
    ))

    assert isinstance(provider, OllamaCloudProvider)
    assert provider.complete("system", [{"role": "user", "content": "hello"}]) == "cloud reply"
    assert seen["url"] == "https://ollama.com/api/chat"
    assert seen["headers"] == {"Authorization": "Bearer test-key"}
    assert seen["json"]["model"] == "gpt-oss:120b"
