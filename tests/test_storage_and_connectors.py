"""Phase-1 platform seams: storage-purpose routing (document/cache stores,
per-purpose overrides) and the connector manifest catalog. All offline."""

from __future__ import annotations

import time

import pytest

from codeforge.config import Settings
from codeforge.container import Container
from codeforge.storage.cache import MemoryCache, SqliteCache
from codeforge.storage.router import PURPOSE_KINDS, StorageRouter, parse_purpose_overrides


# ---------------- purpose parsing & resolution ---------------------------

def test_parse_purpose_overrides():
    assert parse_purpose_overrides("") == {}
    assert parse_purpose_overrides(" memory=postgres, cache=redis ") == {
        "memory": "postgres", "cache": "redis"}
    with pytest.raises(ValueError, match="unknown storage purpose"):
        parse_purpose_overrides("nonsense=sqlite")
    with pytest.raises(ValueError, match="purpose=backend"):
        parse_purpose_overrides("justaword")


def test_router_resolves_defaults_and_overrides(settings):
    router = StorageRouter(settings.model_copy(
        update={"storage_purposes": "cache=sqlite"}))
    assert router.resolve("graph") == "sqlite"
    assert router.resolve("memory") == "sqlite"       # document default
    assert router.resolve("cache") == "sqlite"        # overridden from 'memory'
    with pytest.raises(ValueError, match="unknown storage purpose"):
        router.resolve("bogus")


def test_every_purpose_has_a_kind_and_default():
    assert set(PURPOSE_KINDS.values()) == {"graph", "vector", "document", "cache"}


# ---------------- document store -----------------------------------------

def test_document_store_crud_and_purpose_isolation(container):
    prompts = container.storage.store("prompts")
    memory = container.storage.store("memory")

    stored = prompts.put("library", "p1", {"title": "Review", "tags": ["qa"]})
    assert stored["id"] == "p1" and stored["created_at"] > 0

    assert prompts.get("library", "p1")["title"] == "Review"
    assert prompts.count("library") == 1
    # same collection name under a different purpose is a different namespace
    assert memory.count("library") == 0
    assert memory.get("library", "p1") is None

    prompts.put("library", "p2", {"title": "Plan", "tags": ["dev"]})
    found = prompts.find("library", filters={"title": "Plan"})
    assert [d["id"] for d in found] == ["p2"]

    # update keeps created_at, bumps updated_at
    first = prompts.get("library", "p1")
    time.sleep(0.01)
    updated = prompts.put("library", "p1", {"title": "Review v2"})
    assert updated["created_at"] == first["created_at"]
    assert updated["updated_at"] > first["updated_at"]

    assert prompts.delete("library", "p1") is True
    assert prompts.delete("library", "p1") is False
    assert prompts.count("library") == 1


# ---------------- caches ---------------------------------------------------

@pytest.mark.parametrize("cache_cls", [MemoryCache, SqliteCache])
def test_cache_roundtrip_ttl_and_delete(cache_cls, settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_cls(settings=settings)
    cache.clear()

    cache.set("k", {"a": 1})
    assert cache.get("k") == {"a": 1}

    cache.set("ttl", "soon-gone", ttl_seconds=0.05)
    assert cache.get("ttl") == "soon-gone"
    time.sleep(0.06)
    assert cache.get("ttl") is None

    cache.delete("k")
    assert cache.get("k") is None


def test_container_uses_router_for_graph_and_vectors(container):
    assert container.storage.store("graph") is container.graph
    assert container.storage.store("vectors") is container.vectors


# ---------------- settings surface ----------------------------------------

def test_snapshot_exposes_storage_purposes_and_catalog(client):
    body = client.get("/api/settings").json()
    assert body["storage"]["prompts"] == {"kind": "document", "backend": "sqlite"}
    assert body["storage"]["cache"]["backend"] == "memory"
    assert body["catalog"]["cache_backends"] == ["memory", "sqlite"]
    assert body["catalog"]["document_backends"] == ["sqlite"]


def test_backend_edit_validates_storage_purposes(client):
    bad = client.put("/api/settings/backends", json={"storage_purposes": "wat=?=x"})
    assert bad.status_code == 422
    ok = client.put("/api/settings/backends", json={"storage_purposes": "cache=sqlite"})
    assert ok.status_code == 200
    assert ok.json()["settings"]["pending_restart"]["storage_purposes"] == "cache=sqlite"


# ---------------- connector catalog ----------------------------------------

def test_connector_catalog_lists_builtins(client):
    cons = {c["id"]: c for c in client.get("/api/connectors").json()}
    assert {"github", "gitlab", "bitbucket", "azure_devops",
            "jira", "linear", "slack", "teams"} <= set(cons)
    assert cons["github"]["kind"] == "git"
    assert "create_pull_request" in cons["github"]["capabilities"]
    assert cons["github"]["configured"] is False
    assert cons["bitbucket"]["sdk_only"] is True


def test_connector_catalog_marks_configured_and_active_without_leaking(tmp_path):
    from fastapi.testclient import TestClient
    from codeforge.api.app import create_app

    s = Settings(_env_file=None, data_dir=tmp_path / "d", llm_provider="mock",
                 github_token="ghp_supersecret", slack_webhook_url="https://hooks/x",
                 sync_interval_minutes=0)
    client = TestClient(create_app(Container(s)))
    resp = client.get("/api/connectors")
    cons = {c["id"]: c for c in resp.json()}
    assert cons["github"]["configured"] and cons["github"]["active"]
    assert cons["slack"]["configured"] and cons["slack"]["active"]
    assert cons["gitlab"]["active"] is False
    assert "ghp_supersecret" not in resp.text
    token_field = next(f for f in cons["github"]["config"] if f["setting"] == "github_token")
    assert token_field["secret"] is True and token_field["set"] is True
