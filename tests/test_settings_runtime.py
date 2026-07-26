"""Runtime backend/LLM reconfiguration: GET catalog, hot-swap provider,
test connection, persist backend edits, survive restart. All offline."""

from __future__ import annotations

import httpx
import pytest

from codeforge.config import load_overrides, load_settings
from codeforge.container import Container
from codeforge.llm.providers import BridgeProvider, MockProvider
from codeforge.usage import TrackedLLM


def _inner(llm):
    """Unwrap the usage-metering wrapper to the real provider."""
    return llm.inner if isinstance(llm, TrackedLLM) else llm


def test_settings_exposes_catalog_and_editable_fields(client):
    body = client.get("/api/settings").json()
    assert body["llm_provider"] == "mock"
    assert "bridge" in body["catalog"]["llm_providers"]
    assert "sqlite" in body["catalog"]["graph_backends"]
    # Membership, not equality: pinning the exact list means every new backend
    # breaks this test for no reason. What matters is that the catalog is
    # populated and the offline default is offerable.
    assert {"local", "openai"} <= set(body["catalog"]["embedding_providers"])
    assert "sqlite-hybrid" in body["catalog"]["vector_backends"]
    assert "llm" in body["catalog"]["rerank_providers"]
    # Each embedding provider advertises its models with the facts needed to
    # choose between them (dimension, and whether it costs money).
    for provider, models in body["catalog"]["embedding_models"].items():
        assert provider in body["catalog"]["embedding_providers"]
        assert models, f"{provider} advertises no models"
        for m in models:
            assert {"id", "dim", "free", "note"} <= set(m)
    assert body["pending_restart"] == {}


def test_settings_never_leaks_secret_values(client, container):
    container.settings.anthropic_api_key = "sk-secret-value"
    body = client.get("/api/settings").json()
    assert body["anthropic_key_set"] is True
    assert "anthropic_api_key" not in body
    assert "sk-secret-value" not in client.get("/api/settings").text


def test_switch_llm_provider_hot_swaps_every_agent(client, container):
    assert isinstance(_inner(container.llm), MockProvider)

    body = client.put("/api/settings/llm", json={
        "provider": "bridge", "model": "claude-opus-4-8",
        "bridge_url": "http://localhost:4010"}).json()
    assert body["llm_provider"] == "bridge"
    assert body["llm_model"] == "claude-opus-4-8"

    # the live container and every agent that caches the provider are updated
    assert isinstance(_inner(container.llm), BridgeProvider)
    for holder in container._llm_holders:
        assert isinstance(_inner(holder.llm), BridgeProvider)
    assert _inner(container.llm).base_url == "http://localhost:4010"


def test_switch_llm_persists_across_restart(client, container, settings):
    client.put("/api/settings/llm", json={"provider": "bridge",
                                          "bridge_url": "http://localhost:4010"})
    saved = load_overrides(settings.data_dir)
    assert saved["llm_provider"] == "bridge"

    # a fresh load (simulating a restart) picks the override back up
    reloaded = load_settings(_env_file=None, data_dir=settings.data_dir)
    assert reloaded.llm_provider == "bridge"
    assert reloaded.bridge_url == "http://localhost:4010"
    assert isinstance(_inner(Container(reloaded).llm), BridgeProvider)


def test_switch_to_unknown_provider_is_rejected(client, container):
    r = client.put("/api/settings/llm", json={"provider": "does-not-exist"})
    assert r.status_code == 422
    assert isinstance(_inner(container.llm), MockProvider)   # unchanged on failure


def test_switch_to_provider_missing_key_is_rejected(client, container):
    r = client.put("/api/settings/llm", json={"provider": "anthropic"})
    assert r.status_code == 422
    assert "ANTHROPIC_API_KEY" in r.text
    assert isinstance(_inner(container.llm), MockProvider)


def test_empty_api_key_does_not_wipe_saved_key(client, container, settings):
    container.reconfigure_llm(anthropic_api_key="sk-keep-me")
    client.put("/api/settings/llm", json={"model": "claude-sonnet-5",
                                         "anthropic_api_key": ""})
    assert container.settings.anthropic_api_key == "sk-keep-me"


def test_test_connection_mock_is_offline_and_ok(client):
    body = client.post("/api/settings/llm/test").json()
    assert body["ok"] is True
    assert body["provider"] == "mock"
    assert "latency_ms" in body


def test_test_connection_probes_bridge_without_saving(client, container, monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None):
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]},
                             request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    body = client.post("/api/settings/llm/test",
                       json={"provider": "bridge",
                             "bridge_url": "http://localhost:4010"}).json()
    assert body["ok"] is True and body["provider"] == "bridge"
    assert container.settings.llm_provider == "mock"   # test never mutates state


def test_test_connection_reports_failure_without_raising(client):
    body = client.post("/api/settings/llm/test", json={"provider": "anthropic"}).json()
    assert body["ok"] is False
    assert "error" in body


def test_backend_edit_persists_and_is_pending_restart(client, settings):
    r = client.put("/api/settings/backends", json={"graph_backend": "neo4j"})
    assert r.status_code == 200
    body = r.json()
    assert body["restart_required"] is True
    assert body["settings"]["graph_backend"] == "sqlite"        # still active
    assert body["settings"]["pending_restart"]["graph_backend"] == "neo4j"
    assert load_overrides(settings.data_dir)["graph_backend"] == "neo4j"


def test_backend_edit_rejects_invalid_choice(client):
    r = client.put("/api/settings/backends", json={"graph_backend": "mongodb"})
    assert r.status_code == 422
    assert "allowed" in r.text


def test_backend_edit_requires_a_field(client):
    assert client.put("/api/settings/backends", json={}).status_code == 422
