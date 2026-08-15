"""The HTTP surface and the job control plane for pull-based sources.

The claim this file exists to prove is that `codeforge.sync` reuses the crawl
platform rather than paralleling it: the *same* endpoints that register, start,
watch, pause, cancel and delete a website source must do all of that for a
Google Drive or a local folder, with no new route and no engine-specific
branching visible to a caller. So these tests drive the wire, not the service.

The pause/cancel cases matter more than they look. `JobService.observe` is
called between items, never mid-write, so a cancel leaves a coherent index and
a resumable job — and a control click on a *finished* job has to be a 409 rather
than a cheerful 200 that makes the UI render "pausing…" over a job that will
never move again.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from codeforge.api.app import create_app
from codeforge.config import Settings
from codeforge.container import Container


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    root = tmp_path / "handbook"
    root.mkdir()
    (root / "one.md").write_text("# One\n\nThe first page of the handbook.")
    (root / "two.md").write_text("# Two\n\nThe second page, about expenses.")
    (root / "three.md").write_text("# Three\n\nThe third page, about travel.")
    return root


@pytest.fixture
def container(tmp_path: Path) -> Container:
    return Container(Settings(
        _env_file=None, data_dir=tmp_path / "data", graph_backend="sqlite",
        vector_backend="sqlite-hybrid", embedding_provider="local",
        llm_provider="mock", sync_interval_minutes=0,
        knowledge_local_roots=str(tmp_path)))


@pytest.fixture
def client(container: Container) -> TestClient:
    return TestClient(create_app(container))


def register(client, path, **config):
    r = client.post("/knowledge", json={"kind": "local_folder", "name": "Handbook",
                                        "root_url": str(path), "kb_scope": "org",
                                        "config": config})
    assert r.status_code == 201, r.text
    return r.json()


# ------------------------------------------------------------- vocabularies

def test_importing_one_source_module_does_not_hide_the_others():
    """Registry loading must not short-circuit on "something is registered".

    Importing a source module directly — `from codeforge.sync.gdrive import
    GoogleDriveSource`, which any caller might do — registers that one kind as a
    side effect. A loader guarded on `if _SOURCES` then treats the registry as
    already populated and never imports the rest, so `local_folder` silently
    stops existing and registering one fails with "no sync engine" — so which
    features exist would depend on import order.

    Runs in a subprocess, which this suite otherwise avoids, because the bug is
    only observable in a *fresh interpreter*: once both modules are in
    `sys.modules` a second import statement is a no-op that never re-runs the
    decorators, so clearing the registry in-process cannot reproduce it.
    """
    import subprocess
    import sys

    script = (
        "from codeforge.sync.gdrive import GoogleDriveSource\n"
        "from codeforge.sync.base import item_source_kinds\n"
        "print(','.join(item_source_kinds()))\n")
    result = subprocess.run([sys.executable, "-c", script], check=False,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    kinds = set(result.stdout.strip().split(","))
    assert kinds == {"google_drive", "local_folder"}, (
        f"importing gdrive first hid other sources; registry saw {kinds}")


def test_every_sync_kind_has_a_registered_engine():
    """Three lists have to agree: the kinds a source row may hold, the kinds the
    API dispatches to the sync engine, and the engines that actually exist. A
    kind in `SYNC_SOURCE_KINDS` with no `ItemSource` would pass registration and
    fail at the first sync."""
    from codeforge.crawl.models import SOURCE_KINDS, SYNC_SOURCE_KINDS
    from codeforge.sync.base import item_source_kinds
    assert set(SYNC_SOURCE_KINDS) <= set(SOURCE_KINDS)
    assert set(SYNC_SOURCE_KINDS) == set(item_source_kinds())


# ------------------------------------------------------------- registration

def test_a_local_folder_registers_as_a_source(client, docs):
    source = register(client, docs)
    assert source["kind"] == "local_folder"
    assert source["kb_scope"] == "org"
    listed = client.get("/knowledge", params={"kind": "local_folder"}).json()
    assert [s["id"] for s in listed] == [source["id"]]


def test_registering_a_folder_outside_the_allowlist_is_422(client):
    r = client.post("/knowledge", json={"kind": "local_folder", "name": "etc",
                                        "root_url": "/etc", "kb_scope": "org"})
    assert r.status_code == 422
    assert "outside" in r.json()["detail"]
    assert client.get("/knowledge").json() == []


def test_registering_a_drive_without_credentials_is_422(client):
    """Eager validation again: the request that created the source is where an
    operator finds out they never configured Drive."""
    r = client.post("/knowledge", json={"kind": "google_drive", "name": "Drive",
                                        "kb_scope": "org"})
    assert r.status_code == 422
    assert "google_drive" in r.json()["detail"]


def test_sync_specific_knobs_are_accepted_and_typos_are_not(client, docs):
    source = register(client, docs, max_items=10, prune_deleted=False,
                      include_code=True)
    assert source["config"]["max_items"] == 10
    assert source["config"]["prune_deleted"] is False

    r = client.post("/knowledge", json={"kind": "local_folder", "name": "typo",
                                        "root_url": str(docs),
                                        "config": {"max_itemz": 10}})
    assert r.status_code == 422, "extra='forbid' must still reject a typo'd knob"


def test_a_kind_with_no_engine_is_refused_with_a_reason(client):
    source = client.post("/knowledge", json={"kind": "pdf", "name": "pdfs"}).json()
    r = client.post("/knowledge/sync", json={"source_id": source["id"]})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert "local_folder" in detail and "google_drive" in detail


# --------------------------------------------------------------- running it

def test_sync_runs_through_the_shared_endpoint_and_reports_progress(client, docs):
    source = register(client, docs)
    r = client.post("/knowledge/sync", json={"source_id": source["id"]})
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    status = client.get(f"/knowledge/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["kind"] == "sync"

    listed = client.get("/knowledge/jobs", params={"source_id": source["id"]}).json()
    assert [j["id"] for j in listed] == [job_id]


def test_status_reports_counts_for_a_synced_source(client, container, docs):
    source = register(client, docs)
    container.syncs.start(source["id"], background=False)
    body = client.get("/knowledge/status", params={"source_id": source["id"]}).json()
    assert body["counts"]["pages"] == 3
    assert body["counts"]["chunks"] >= 3
    assert body["source"]["status"] == "ready"


def test_the_items_endpoint_lists_the_manifest(client, container, docs):
    source = register(client, docs)
    container.syncs.start(source["id"], background=False)
    items = client.get(f"/knowledge/{source['id']}/items").json()
    assert {i["path"] for i in items} == {"one.md", "two.md", "three.md"}
    assert all(i["state"] == "indexed" for i in items)


def test_the_items_endpoint_is_empty_rather_than_an_error_for_a_crawl(client):
    source = client.post("/knowledge", json={"kind": "website",
                                             "root_url": "https://example.com"}).json()
    r = client.get(f"/knowledge/{source['id']}/items")
    assert r.status_code == 200 and r.json() == []


def test_a_second_sync_while_one_runs_is_409(client, container, docs):
    source = register(client, docs)
    container.crawls.jobs.create(source["id"], kind="sync")   # an in-flight job
    r = client.post("/knowledge/sync", json={"source_id": source["id"]})
    assert r.status_code == 409


def test_the_progress_stream_serves_a_sync_job_unchanged(client, container, docs):
    """One stream endpoint, two engines. If this needed a special case, the
    runner would be publishing the wrong frames."""
    source = register(client, docs)
    container.syncs.start(source["id"], background=False)
    job_id = container.crawls.jobs.list(source_id=source["id"])[0].id

    with client.stream("GET", f"/knowledge/jobs/{job_id}/stream") as response:
        assert response.status_code == 200
        frames = [json.loads(line) for line in response.iter_lines() if line]
    assert frames[0]["type"] == "progress"
    assert frames[0]["pages_done"] == 3
    assert frames[-1] == {"type": "done", "job_id": job_id, "state": "completed"}


# ------------------------------------------------------------------ control

def test_cancel_stops_a_pass_and_leaves_a_coherent_index(client, container, docs):
    source = register(client, docs)
    runner = container.syncs._runner_for(source["id"])
    real_observe = runner.jobs.observe
    seen = {"n": 0}

    def cancel_after_one(job_id, heartbeat=True):
        seen["n"] += 1
        if seen["n"] == 2:
            runner.jobs.request_cancel(job_id)
        return real_observe(job_id, heartbeat)

    runner.jobs.observe = cancel_after_one
    container.syncs.start(source["id"], background=False)
    runner.jobs.observe = real_observe

    job = container.crawls.jobs.list(source_id=source["id"])[0]
    assert job.state == "cancelled"
    # Whatever was indexed before the cancel is intact and retrievable — a
    # cancel is a stop at a safe point, not a rollback.
    assert 0 < container.syncs.counts(source["id"])["items"] < 3


def test_a_cancelled_pass_is_re_runnable_and_finishes(client, container, docs):
    source = register(client, docs)
    runner = container.syncs._runner_for(source["id"])
    real_observe = runner.jobs.observe
    seen = {"n": 0}

    def cancel_after_one(job_id, heartbeat=True):
        seen["n"] += 1
        if seen["n"] == 2:
            runner.jobs.request_cancel(job_id)
        return real_observe(job_id, heartbeat)

    runner.jobs.observe = cancel_after_one
    container.syncs.start(source["id"], background=False)
    runner.jobs.observe = real_observe

    result = container.syncs.start(source["id"], background=False)
    assert result["job"]["state"] == "completed"
    assert container.syncs.counts(source["id"])["items"] == 3


def test_controlling_a_finished_job_is_409(client, container, docs):
    source = register(client, docs)
    container.syncs.start(source["id"], background=False)
    job_id = container.crawls.jobs.list(source_id=source["id"])[0].id
    r = client.post(f"/knowledge/jobs/{job_id}/pause")
    assert r.status_code == 409
    assert "completed" in r.json()["detail"]


def test_pause_leaves_the_job_resumable(client, container, docs):
    source = register(client, docs)
    runner = container.syncs._runner_for(source["id"])
    real_observe = runner.jobs.observe
    seen = {"n": 0}

    def pause_after_one(job_id, heartbeat=True):
        seen["n"] += 1
        if seen["n"] == 2:
            runner.jobs.request_pause(job_id)
        return real_observe(job_id, heartbeat)

    runner.jobs.observe = pause_after_one
    container.syncs.start(source["id"], background=False)
    runner.jobs.observe = real_observe

    job = container.crawls.jobs.list(source_id=source["id"])[0]
    assert job.state == "paused"
    resumed = container.syncs.resume(job.id, background=False)
    assert resumed["state"] in ("completed", "running")
    assert container.syncs.counts(source["id"])["items"] == 3


# ------------------------------------------------------------------- delete

def test_deleting_a_synced_source_removes_its_vectors(client, container, docs):
    source = register(client, docs)
    container.syncs.start(source["id"], background=False)
    assert container.knowledge.search_chunks("second page about expenses",
                                             scopes=["org"], k=5)

    r = client.delete(f"/knowledge/{source['id']}")
    assert r.status_code == 200 and r.json()["pages"] == 3

    # Asserted against the store, not the rows: deleting only relational rows
    # leaves every chunk still retrievable and still cited, with no provenance
    # left to find it by.
    assert container.knowledge.search_chunks("second page about expenses",
                                             scopes=["org"], k=5) == []
    assert client.get("/knowledge").json() == []


def test_deleting_a_synced_source_is_audited(client, container, docs):
    source = register(client, docs)
    container.syncs.start(source["id"], background=False)
    client.delete(f"/knowledge/{source['id']}")
    actions = [e["action"] for e in container.audit.list(limit=50)]
    assert "DELETE /knowledge" in actions


# --------------------------------------------------- runtime reconfiguration

def test_saving_drive_credentials_takes_effect_without_a_restart(tmp_path):
    """Regression: configuring Drive in the UI left a `google_drive` *source*
    still reporting "not configured" until the process was restarted.

    `reconfigure_connectors` replaces `Container.settings` with a copy and used
    to rebind only the holders it thought it affected. `SyncService` reads the
    Drive credentials (a *connector* field) and `knowledge_local_roots` (a
    *retrieval* field) from the same object, so it was rebound by the retrieval
    path and missed by the connector one — the card went green while adding a
    source kept failing, which reads as a broken feature rather than a stale
    reference. `_rebind_settings` is the fix, and it covers every path.
    """
    from codeforge.api.app import create_app
    from codeforge.config import Settings
    from codeforge.container import Container

    container = Container(Settings(
        _env_file=None, data_dir=tmp_path / "data", graph_backend="sqlite",
        vector_backend="sqlite", embedding_provider="local", llm_provider="mock",
        sync_interval_minutes=0))
    client = TestClient(create_app(container))

    # Nothing configured: registering a Drive source is refused.
    assert client.post("/knowledge", json={"kind": "google_drive",
                                           "kb_scope": "org"}).status_code == 422

    saved = client.put("/api/connectors/google_drive", json={
        "google_drive_client_id": "cid",
        "google_drive_client_secret": "secret",
        "google_drive_refresh_token": "1//refresh"})
    assert saved.status_code == 200 and saved.json()["configured"] is True

    # The same process, no restart.
    created = client.post("/knowledge", json={"kind": "google_drive",
                                              "name": "Drive", "kb_scope": "org"})
    assert created.status_code == 201, created.text

    # And the reverse: clearing the credentials un-configures it just as live.
    cleared = client.put("/api/connectors/google_drive", json={
        "google_drive_client_id": "", "google_drive_client_secret": "",
        "google_drive_refresh_token": ""})
    assert cleared.json()["configured"] is False
    assert client.post("/knowledge", json={"kind": "google_drive",
                                           "kb_scope": "org"}).status_code == 422


def test_every_settings_holder_is_rebound_on_reconfigure(tmp_path):
    """The list, not one instance of the bug: anything holding a `Settings` must
    end up pointing at the container's current one after *any* reconfigure path,
    or it silently serves configuration the user already changed."""
    from codeforge.config import Settings
    from codeforge.container import Container

    container = Container(Settings(
        _env_file=None, data_dir=tmp_path / "data", graph_backend="sqlite",
        vector_backend="sqlite", embedding_provider="local", llm_provider="mock",
        sync_interval_minutes=0))

    container.reconfigure_connectors(google_drive_client_id="cid")
    for name in Container._SETTINGS_HOLDERS:
        holder = getattr(container, name, None)
        if holder is not None:
            assert holder.settings is container.settings, f"{name} holds a stale Settings"

    container.reconfigure_retrieval(retrieval_candidates=25)
    for name in Container._SETTINGS_HOLDERS:
        holder = getattr(container, name, None)
        if holder is not None:
            assert holder.settings is container.settings, f"{name} holds a stale Settings"
