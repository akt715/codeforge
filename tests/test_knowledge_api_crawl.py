"""The `/knowledge` REST surface: sources, crawls, job control, streaming, delete.

Every case here is offline. The ones that need a genuine fetch run against a
three-page `http.server` on 127.0.0.1, with the SSRF policy opened for private
addresses in that test alone — because "does a delete really remove the vectors
a crawl produced" cannot be answered against a fake ingestor, and it is the
exact bug this endpoint exists to prevent. Nothing here reaches the internet.

The headline case is `test_deleting_a_source_removes_its_vectors_and_documents`.
`ON DELETE CASCADE` reaches `crawl_pages`, `crawl_queue`, `job_logs` and
`crawl_page_chunks` and stops there; the vector store and the document store are
separately pluggable backends it cannot touch. So that test asserts against the
stores themselves — a raw vector query and every knowledge scope — rather than
against the relational rows, which would pass even with the whole site still
embedded and retrievable.
"""

from __future__ import annotations

import json
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from codeforge.crawl.fetcher import SSRFPolicy
# The pages themselves are shared rather than copied — two copies of the same
# site would drift, and the link-following assertions below depend on knowing
# exactly which page links to which.
from tests.test_crawl_service import PAGES

ROOT = "https://docs.example.com/"
GUIDE_QUERY = "only reachable through the guide"


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:            # silence the access log
        pass


@pytest.fixture
def crawl_site(tmp_path: Path):
    """The three-page site on localhost. Yields its base URL.

    A real socket rather than a mocked transport because the assertions that
    matter here — a link two hops deep gets indexed, and its vectors are gone
    after a delete — run through the whole fetcher/robots/queue/ingest stack,
    which a fake `Fetcher` would step over. It never leaves 127.0.0.1.
    """
    root = tmp_path / "site"
    root.mkdir()
    for name, html in PAGES.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"<!doctype html><html><body>{html}</body></html>")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Quiet, directory=str(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    finally:
        httpd.shutdown()


@pytest.fixture
def allow_localhost(container):
    """Localhost is a private address and `SSRFPolicy` blocks those by design.

    Opt-in per test rather than autouse: applied to the whole module it would
    also unblock 169.254.169.254 and quietly gut the registration test that
    depends on the policy being *on*.
    """
    container.crawls.ssrf_policy = SSRFPolicy(allow_private=True)
    return container.crawls.ssrf_policy


@pytest.fixture(autouse=True)
def _close_crawl_stacks(container):
    """Every crawl stack this module builds owns an httpx client and may own a
    daemon pool thread. Closing after each test keeps a resumed job from logging
    into a torn-down capture buffer."""
    yield
    container.crawls.close()


def _source(client, **overrides) -> dict:
    body = {"kind": "website", "name": "Docs", "root_url": ROOT,
            "kb_scope": "team", "config": {"max_depth": 2}}
    body.update(overrides)
    response = client.post("/knowledge", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def _pending_job(container, source_id: str):
    """A job with no worker behind it — the state every control endpoint can be
    driven through without starting a crawl."""
    return container.crawls.jobs.create(source_id)


def _crawl_documents(container) -> list[dict]:
    """Every crawl-origin document in every knowledge scope.

    Scanning all of `knowledge.SCOPES` rather than the source's own scope is the
    point: a delete that cleaned up `team` and left `personal` behind is exactly
    the failure that had to be found by hand in production.
    """
    from codeforge.knowledge import SCOPES
    return [doc for scope in SCOPES
            for doc in container.knowledge.list(scope, limit=500)
            if (doc.get("source") or {}).get("type") == "crawl"]


def _crawl_now(client, container, base: str, wait_until, **config) -> dict:
    """Register the localhost site, crawl it to completion, return the source."""
    source = _source(client, root_url=base, name="Local docs",
                     config={"max_depth": 3, "max_pages": 10,
                             "respect_robots": False, "concurrency": 2, **config})
    started = client.post("/knowledge/crawl", json={"source_id": source["id"]})
    assert started.status_code == 202, started.text
    assert started.json()["seeded"] >= 1
    job_id = started.json()["job_id"]
    wait_until(lambda: client.get(f"/knowledge/jobs/{job_id}").json()["state"]
               == "completed", timeout=60)
    return source


# --------------------------------------------------------------- registration

def test_create_returns_the_source_row_and_lists_it(client):
    source = _source(client)
    assert source["kind"] == "website"
    assert source["kb_scope"] == "team"
    assert source["status"] == "new"
    assert source["root_url"] == "https://docs.example.com/"
    assert source["config"]["max_depth"] == 2
    assert source["config"]["respect_robots"] is True     # not silently disabled
    assert source["created_at"] > 0

    listed = client.get("/knowledge").json()
    assert [s["id"] for s in listed] == [source["id"]]
    assert listed[0]["job"] is None                       # nothing has run yet

    assert client.get("/knowledge?kb_scope=org").json() == []
    assert client.get("/knowledge?kind=website").json()[0]["id"] == source["id"]
    assert client.get("/knowledge?kind=pdf").json() == []


def test_kb_scope_and_kind_are_validated_against_the_real_vocabularies(client):
    from codeforge.crawl.models import SOURCE_KINDS
    from codeforge.knowledge import SCOPES

    bad_scope = client.post("/knowledge", json={"name": "x", "root_url": ROOT,
                                                "kb_scope": "everyone"})
    assert bad_scope.status_code == 422
    # The message names the canonical tuple, not a copy that can drift from it.
    assert all(scope in bad_scope.json()["detail"] for scope in SCOPES)

    bad_kind = client.post("/knowledge", json={"name": "x", "root_url": ROOT,
                                               "kind": "telepathy"})
    assert bad_kind.status_code == 422
    assert all(kind in bad_kind.json()["detail"] for kind in SOURCE_KINDS)

    assert client.get("/knowledge?kb_scope=everyone").status_code == 422
    assert client.get("/knowledge?kind=telepathy").status_code == 422


def test_config_is_validated_against_the_crawl_config_shape(client):
    """A typo'd knob must fail loudly. Silently ignoring `max_page` means a
    crawl that does something other than what was asked, discovered 10,000 pages
    later."""
    typo = client.post("/knowledge", json={"name": "x", "root_url": ROOT,
                                           "config": {"max_page": 5}})
    assert typo.status_code == 422
    assert "max_page" in typo.text

    out_of_range = client.post("/knowledge", json={
        "name": "x", "root_url": ROOT, "config": {"max_depth": 99}})
    assert out_of_range.status_code == 422

    bad_strategy = client.post("/knowledge", json={
        "name": "x", "root_url": ROOT, "config": {"strategy": "random"}})
    assert bad_strategy.status_code == 422


def test_an_unusable_root_url_is_422(client):
    assert client.post("/knowledge", json={"name": "x", "root_url": ""}).status_code == 422
    # SSRF is checked at registration, not only at fetch time.
    blocked = client.post("/knowledge", json={
        "name": "meta", "root_url": "http://169.254.169.254/latest/meta-data/"})
    assert blocked.status_code == 422


def test_a_kind_without_a_crawler_is_registered_but_refuses_to_crawl(client):
    """Other kinds get a row so a UI can list what is planned; asking to crawl
    one is a clear refusal, not a stack trace or a failed job."""
    source = _source(client, kind="pdf", name="Handbook", root_url="",
                     config={})
    assert source["kind"] == "pdf"
    assert client.get("/knowledge?kind=pdf").json()[0]["id"] == source["id"]

    refused = client.post("/knowledge/crawl", json={"source_id": source["id"]})
    assert refused.status_code == 422
    assert "not supported yet" in refused.json()["detail"]
    assert client.post("/knowledge/sync",
                       json={"source_id": source["id"]}).status_code == 422
    # And no job was created for a request that was never going to work.
    assert client.get(f"/knowledge/jobs?source_id={source['id']}").json() == []


def test_unknown_ids_are_404(client, container):
    assert client.post("/knowledge/crawl", json={"source_id": "nope"}).status_code == 404
    assert client.post("/knowledge/sync", json={"source_id": "nope"}).status_code == 404
    assert client.get("/knowledge/status?source_id=nope").status_code == 404
    assert client.delete("/knowledge/nope").status_code == 404
    assert client.get("/knowledge/jobs/nope").status_code == 404
    assert client.post("/knowledge/jobs/nope/pause").status_code == 404
    assert client.post("/knowledge/jobs/nope/resume").status_code == 404
    assert client.post("/knowledge/jobs/nope/cancel").status_code == 404
    # A stream for a job that does not exist is a 404 before the response
    # starts, not an error frame inside a 200.
    assert client.get("/knowledge/jobs/nope/stream").status_code == 404


# ------------------------------------------------------------------- crawling

def test_a_second_crawl_while_one_is_active_is_409(client, container):
    """Two pools draining one frontier double-lease and double-count, so the
    runner allows one job per source. The API has to say *conflict* — a UI can
    act on that without parsing an error string."""
    source = _source(client)
    active = _pending_job(container, source["id"])

    conflict = client.post("/knowledge/crawl", json={"source_id": source["id"]})
    assert conflict.status_code == 409
    assert active.id in conflict.json()["detail"]
    assert client.post("/knowledge/sync",
                       json={"source_id": source["id"]}).status_code == 409


def test_crawl_returns_a_job_immediately_and_sync_follows_it(
        client, container, crawl_site, wait_until, allow_localhost):
    base = crawl_site
    source = _crawl_now(client, container, base, wait_until)

    jobs = client.get(f"/knowledge/jobs?source_id={source['id']}").json()
    assert [j["kind"] for j in jobs] == ["crawl"]
    job = jobs[0]
    assert job["state"] == "completed"
    assert job["pages_done"] >= 3          # two pages are link-discovered only
    assert job["chunks_written"] >= 3
    assert job["retry_count"] == 0
    assert job["error"] == ""
    assert job["percent"] is not None

    synced = client.post("/knowledge/sync", json={"source_id": source["id"]})
    assert synced.status_code == 202, synced.text
    wait_until(lambda: client.get(f"/knowledge/jobs/{synced.json()['job_id']}"
                                  ).json()["state"] == "completed", timeout=60)
    kinds = [j["kind"] for j in
             client.get(f"/knowledge/jobs?source_id={source['id']}").json()]
    assert kinds == ["sync", "crawl"]      # newest first


def test_job_detail_carries_its_recent_logs(client, container):
    source = _source(client)
    job = _pending_job(container, source["id"])
    container.crawls.jobs.log(job.id, "warn", "robots.txt refused /private")

    detail = client.get(f"/knowledge/jobs/{job.id}").json()
    assert detail["id"] == job.id
    assert detail["source_id"] == source["id"]
    assert detail["state"] == "pending"
    assert detail["queue"]["total"] == 0
    assert [entry["message"] for entry in detail["logs"]] == [
        "robots.txt refused /private"]
    assert client.get(f"/knowledge/jobs/{job.id}?logs=0").json()["logs"] == []


# --------------------------------------------------------------- job control

def test_pause_then_cancel_and_the_illegal_transitions_after_it(client, container):
    source = _source(client)
    job = _pending_job(container, source["id"])

    paused = client.post(f"/knowledge/jobs/{job.id}/pause")
    assert paused.status_code == 200, paused.text
    assert paused.json()["pause_requested"] is True
    # A pause is a *request*: the state does not move until a worker agrees.
    assert paused.json()["state"] == "pending"

    cancelled = client.post(f"/knowledge/jobs/{job.id}/cancel")
    assert cancelled.status_code == 200
    # Nothing is holding this job, so nothing would ever observe the flag —
    # JobService cancels it outright rather than leaving a lie on screen.
    assert cancelled.json()["state"] == "cancelled"

    # Re-cancelling is the same request arriving twice; a retry after a dropped
    # response must not become an error.
    assert client.post(f"/knowledge/jobs/{job.id}/cancel").status_code == 200

    # But pausing or resuming something terminal did not happen and must not
    # report that it did.
    for action in ("pause", "resume"):
        refused = client.post(f"/knowledge/jobs/{job.id}/{action}")
        assert refused.status_code == 409, action
        assert "cancelled" in refused.json()["detail"]


def test_resume_clears_the_pause_and_puts_the_job_back_in_play(client, container,
                                                               wait_until):
    source = _source(client)
    job = _pending_job(container, source["id"])
    assert client.post(f"/knowledge/jobs/{job.id}/pause").json()["pause_requested"]

    resumed = client.post(f"/knowledge/jobs/{job.id}/resume")
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["pause_requested"] is False
    # The frontier is empty, so the pool this starts drains at once — the point
    # is that a resume hands the job to a worker rather than leaving it parked.
    wait_until(lambda: container.crawls.jobs.get(job.id).state
               in ("running", "completed"))


def test_a_completed_job_refuses_every_control_action(client, container):
    source = _source(client)
    job = _pending_job(container, source["id"])
    container.crawls.jobs.start(job.id)
    container.crawls.jobs.complete(job.id)

    for action in ("pause", "resume", "cancel"):
        refused = client.post(f"/knowledge/jobs/{job.id}/{action}")
        assert refused.status_code == 409, action
        assert "completed" in refused.json()["detail"]


# ------------------------------------------------------------------ streaming

def test_the_stream_of_a_finished_job_terminates_at_once(client, container):
    """The most common case of all — reopening a page after a crawl ended. A
    stream that waited for a `finished` event published before the client
    connected would hang for its whole idle timeout."""
    source = _source(client)
    job = _pending_job(container, source["id"])
    container.crawls.jobs.start(job.id)
    container.crawls.jobs.complete(job.id)

    response = client.get(f"/knowledge/jobs/{job.id}/stream")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    frames = [json.loads(line) for line in response.text.splitlines() if line]
    assert [f["type"] for f in frames] == ["progress", "done"]
    assert frames[0]["state"] == "completed"
    assert frames[1]["state"] == "completed"


def test_the_stream_relays_progress_frames_and_ends_with_done(client, container):
    source = _source(client)
    job = _pending_job(container, source["id"])
    broker = container.crawls.broker

    def pump() -> None:
        # Publish only once the request handler has actually subscribed — a
        # subscription carries events published after it exists, not before.
        for _ in range(500):
            if broker._streams:
                break
            time.sleep(0.01)
        broker.publish({"event": "progress", "job_id": job.id, "pages_done": 3})
        broker.publish({"event": "finished", "job_id": job.id, "outcome": "drained"})

    threading.Thread(target=pump, daemon=True).start()
    response = client.get(f"/knowledge/jobs/{job.id}/stream")
    frames = [json.loads(line) for line in response.text.splitlines() if line]

    assert [f["type"] for f in frames] == ["progress", "progress", "progress", "done"]
    assert frames[0]["state"] == "pending"          # the immediate snapshot
    assert frames[1]["pages_done"] == 3
    assert frames[2]["event"] == "finished"
    assert frames[-1]["job_id"] == job.id


# --------------------------------------------------------------------- status

def test_status_is_one_snapshot_of_source_job_and_counts(client, container):
    source = _source(client)
    status = client.get(f"/knowledge/status?source_id={source['id']}").json()
    assert status["source"]["id"] == source["id"]
    assert "job" not in status["source"]           # hoisted, not duplicated
    assert status["job"] is None
    assert status["counts"] == {"pages": 0, "chunks": 0, "queue": {}}

    job = _pending_job(container, source["id"])
    status = client.get(f"/knowledge/status?source_id={source['id']}").json()
    assert status["job"]["id"] == job.id
    assert status["counts"]["queue"]["total"] == 0


def test_status_counts_are_live_rather_than_last_sync(client, container, crawl_site,
                                                      wait_until, allow_localhost):
    """A card that says "0 pages" while the frontier is draining is the one
    moment a user most wants a number, and `knowledge_sources.page_count` is
    only stamped when a sync completes."""
    base = crawl_site
    source = _crawl_now(client, container, base, wait_until)
    status = client.get(f"/knowledge/status?source_id={source['id']}").json()
    assert status["counts"]["pages"] >= 3
    assert status["counts"]["chunks"] >= 3
    assert status["job"]["state"] == "completed"
    assert status["source"]["status"] == "ready"


# --------------------------------------------------------------------- search

def test_search_returns_only_crawl_origin_hits(client, container, crawl_site,
                                               wait_until, allow_localhost):
    """The endpoint's whole value-add. `/api/knowledge/search-chunks` answers
    "what does the knowledge base know"; this one answers "what did this site
    say", which is what a source-browsing UI and a page citation need."""
    hand_written = container.knowledge.add(
        "team", "Hand-written note",
        "Only reachable through the guide, typed by a person, not crawled.")
    base = crawl_site
    source = _crawl_now(client, container, base, wait_until)

    hits = client.get("/knowledge/search",
                      params={"q": GUIDE_QUERY, "kb_scope": "team", "k": 5}).json()
    assert hits, "the crawled page should be retrievable"
    assert all(h["source"]["type"] == "crawl" for h in hits)
    assert all(h["id"] != hand_written["id"] for h in hits)

    # The same query through the plain knowledge search does see the note —
    # proving the filter above is doing the work, not the retrieval.
    everything = client.post("/api/knowledge/search",
                             json={"query": GUIDE_QUERY, "scopes": ["team"], "k": 5}).json()
    assert any(h["id"] == hand_written["id"] for h in everything)

    scoped = client.get("/knowledge/search",
                        params={"q": GUIDE_QUERY, "source_id": source["id"]}).json()
    assert scoped and all(h["source"]["source_id"] == source["id"] for h in scoped)
    assert client.get("/knowledge/search",
                      params={"q": GUIDE_QUERY, "source_id": "other"}).json() == []
    assert client.get("/knowledge/search",
                      params={"q": GUIDE_QUERY, "kb_scope": "nope"}).status_code == 422


# --------------------------------------------------------------------- delete

def test_deleting_a_source_removes_its_vectors_and_documents(
        client, container, crawl_site, wait_until, allow_localhost):
    """The bug this endpoint exists to prevent.

    `ON DELETE CASCADE` reaches the relational rows and nothing else, so a
    delete that only dropped the source row would leave every embedded chunk of
    the site retrievable — and now unattributable, because the provenance rows
    it would have been cited through are gone. The assertions below deliberately
    go at the *stores*: a raw vector query for the chunk ids this crawl created,
    and every knowledge scope, not just the source's own.
    """
    from codeforge.knowledge import _vector_repo

    base = crawl_site
    source = _crawl_now(client, container, base, wait_until)
    source_id = source["id"]

    # Everything below is only meaningful if the crawl actually indexed
    # something, so prove that first.
    page_ids = [page["id"] for page in container.crawls.pages(source_id)]
    assert len(page_ids) >= 3
    documents_before = _crawl_documents(container)
    assert documents_before, "the crawl indexed no documents; the test is vacuous"
    query_vector = container.embedder.embed_query([GUIDE_QUERY])[0]
    assert container.vectors.query(_vector_repo("team"), query_vector, k=20)

    deleted = client.delete(f"/knowledge/{source_id}")
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["deleted"] == source_id
    assert deleted.json()["pages"] == len(page_ids)
    assert deleted.json()["chunks"] >= 3

    # 1. the relational rows (what a cascade already covered)
    assert client.get("/knowledge").json() == []
    assert client.get(f"/knowledge/status?source_id={source_id}").status_code == 404
    assert container.crawls.pages(source_id) == []

    # 2. the document store, in every scope
    leftover_docs = _crawl_documents(container)
    assert leftover_docs == [], \
        f"crawl-origin documents left anywhere: {len(leftover_docs)}"

    # 3. the vector store, asked directly — `search_chunks` would hide a leak
    #    here, because it drops hits whose document is gone.
    from codeforge.knowledge import SCOPES
    leftover_vectors = [
        hit.node_id for scope in SCOPES
        for hit in container.vectors.query(_vector_repo(scope), query_vector, k=50)
        if hit.node_id.split("#", 1)[0] in set(page_ids)]
    assert leftover_vectors == [], \
        f"crawl-origin vectors left anywhere: {len(leftover_vectors)}"

    # 4. and nothing crawl-origin retrieves any more
    assert [h for h in container.knowledge.search_chunks(GUIDE_QUERY, k=20)
            if (h.get("source") or {}).get("type") == "crawl"] == []


def test_delete_is_audited_even_though_it_lives_outside_api(client, container):
    """The audit middleware only records mutations under `/api/`, and `models.py`
    promises an audit trail for this surface. Each mutating handler records its
    own entry instead."""
    source = _source(client)
    client.delete(f"/knowledge/{source['id']}")
    actions = [entry["action"] for entry in container.audit.list(limit=50)]
    assert "POST /knowledge" in actions
    assert "DELETE /knowledge" in actions


# ------------------------------------------------------------- boot recovery

def test_a_job_left_running_by_a_dead_process_is_recovered_on_boot(container,
                                                                   wait_until):
    """A job whose worker was killed sits `running` with a heartbeat that will
    never beat again. Boot recovery is the difference between resuming where it
    left off and a job that is stuck forever."""
    from fastapi.testclient import TestClient

    from codeforge.api.app import create_app

    source = container.crawls.create_source("Docs", ROOT)
    job = container.crawls.jobs.create(source.id)
    container.crawls.jobs.start(job.id, worker_id="worker-that-died")
    stale = time.time() - 10_000
    container.db.execute(
        "UPDATE jobs SET heartbeat_at=?, started_at=? WHERE id=?",
        (stale, stale, job.id))
    assert container.crawls.jobs.get(job.id).state == "running"

    with TestClient(create_app(container)):          # runs the lifespan
        wait_until(lambda: container.crawls.jobs.get(job.id).state != "running")

    assert container.crawls.jobs.get(job.id).state != "running"
