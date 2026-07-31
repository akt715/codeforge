"""CrawlService and the /api/crawl routes — the composition, not the parts.

Every other test_crawl_* module tests a component against fakes. This one tests
that they are actually plugged together, which is the failure this whole surface
had: a complete, tested crawl package that nothing ever called.

Most cases here are offline and cover the control surface (registration,
clamping, patching, deletion, error mapping). One case runs a real crawl against
a three-page site on localhost, because "does link-following reach the second
page" cannot be answered with a fake fetcher.
"""

from __future__ import annotations

import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from codeforge.crawl.fetcher import SSRFPolicy
from codeforge.crawl.service import MAX_DEPTH_CEILING, MAX_PAGES_CEILING, CrawlService

ROOT = "https://docs.example.com/"


@pytest.fixture
def crawls(container) -> CrawlService:
    return container.crawls


# --------------------------------------------------------------- registration

def test_container_exposes_a_crawl_service(container):
    """The regression guard for the original bug: the package existed, was
    tested, and was reachable from nothing."""
    assert isinstance(container.crawls, CrawlService)
    assert container.crawls.knowledge is container.knowledge


def test_create_source_defaults_and_normalises(crawls):
    source = crawls.create_source("", "docs.example.com", kb_scope="team")
    assert source.root_url == "https://docs.example.com"   # scheme supplied
    assert source.name == "https://docs.example.com"       # falls back to the URL
    assert source.kb_scope == "team"
    assert source.config.respect_robots is True            # not silently disabled


def test_create_source_rejects_unusable_input(crawls):
    with pytest.raises(ValueError):
        crawls.create_source("x", "")
    with pytest.raises(ValueError):
        crawls.create_source("x", ROOT, kb_scope="nonexistent")
    with pytest.raises(ValueError):
        crawls.create_source("x", ROOT, kind="telepathy")


def test_create_source_refuses_link_local_metadata(crawls):
    """SSRF is checked at registration, not only at fetch time — a bad root URL
    should fail the request that set it, not a thread nobody is watching."""
    from codeforge.crawl.fetcher import BlockedURL
    with pytest.raises((BlockedURL, ValueError)):
        crawls.create_source("meta", "http://169.254.169.254/latest/meta-data/")


def test_config_is_clamped_to_the_service_ceilings(crawls):
    source = crawls.create_source("big", ROOT, config={
        "max_pages": 10_000_000, "max_depth": 99, "concurrency": 512})
    assert source.config.max_pages == MAX_PAGES_CEILING
    assert source.config.max_depth == MAX_DEPTH_CEILING
    assert source.config.concurrency == 16


def test_update_config_merges_rather_than_replaces(crawls):
    source = crawls.create_source("d", ROOT, config={"max_depth": 5, "max_pages": 42})
    updated = crawls.update_config(source.id, {"max_depth": 1})
    assert updated["config"]["max_depth"] == 1
    assert updated["config"]["max_pages"] == 42      # untouched, not reset


def test_list_sources_is_scoped(crawls):
    crawls.create_source("team docs", ROOT, kb_scope="team")
    crawls.create_source("personal docs", "https://other.example.com/", kb_scope="personal")
    assert [s["name"] for s in crawls.list_sources(kb_scope="team")] == ["team docs"]
    assert len(crawls.list_sources()) == 2


# ----------------------------------------------------------------- the routes

def test_routes_are_registered_and_scoped(client):
    r = client.post("/api/crawl/sources",
                    json={"root_url": ROOT, "name": "Docs", "scope": "team",
                          "max_depth": 2})
    assert r.status_code == 201, r.text
    source = r.json()
    assert source["config"]["max_depth"] == 2

    assert client.get("/api/crawl/sources?scope=team").json()[0]["id"] == source["id"]
    assert client.get("/api/crawl/sources?scope=org").json() == []
    assert client.get(f"/api/crawl/sources/{source['id']}").status_code == 200

    r = client.patch(f"/api/crawl/sources/{source['id']}", json={"max_pages": 7})
    assert r.json()["config"] == {**source["config"], "max_pages": 7}

    assert client.delete(f"/api/crawl/sources/{source['id']}").status_code == 200
    assert client.get("/api/crawl/sources").json() == []


def test_unknown_ids_are_404_and_bad_input_is_422(client):
    assert client.get("/api/crawl/sources/nope").status_code == 404
    assert client.delete("/api/crawl/sources/nope").status_code == 404
    assert client.get("/api/crawl/jobs/nope").status_code == 404
    assert client.post("/api/crawl/sources", json={"root_url": ""}).status_code == 422
    # Out of range at the schema, before the service is ever reached.
    assert client.post("/api/crawl/sources",
                       json={"root_url": ROOT, "max_depth": 99}).status_code == 422


def test_crawl_source_list_carries_its_job(client, crawl_site, allow_localhost):
    base, _ = crawl_site
    r = client.post("/api/crawl/site", json={"url": base, "scope": "team",
                                             "max_pages": 5})
    assert r.status_code == 202, r.text
    listed = client.get("/api/crawl/sources?scope=team").json()
    assert len(listed) == 1
    # A source list with no progress on it forces the UI into N+1 polling.
    assert listed[0]["job"] is not None
    assert listed[0]["job"]["id"] == r.json()["job"]["id"]


# ------------------------------------------------------------- the real crawl

PAGES = {
    "index.html": "<title>Home</title><a href='/guide.html'>Guide</a>",
    "guide.html": ("<title>Guide</title><p>Transforms read and write "
                   "collections.</p><a href='/deep.html'>Deeper</a>"),
    "deep.html": "<title>Deep</title><p>Only reachable through the guide.</p>",
    # A section plus a sibling section, for the root-path scope test below.
    # Nothing above links into `docs/`, so the link-following tests are
    # unaffected by their presence.
    "docs/index.html": ("<title>Docs</title><p>The documentation index.</p>"
                        "<a href='/docs/triggers.html'>Triggers</a>"
                        "<a href='/blog/release.html'>Release notes</a>"),
    "docs/triggers.html": ("<title>Triggers</title><p>Triggers decide when a "
                           "window emits results after the watermark passes.</p>"),
    "blog/release.html": ("<title>Release notes</title><p>Version 2.62.0 is "
                          "now available for download.</p>"),
}


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:       # silence the access log
        pass


@pytest.fixture
def crawl_site(tmp_path: Path):
    """A three-page site on localhost. Yields (base_url, root_path)."""
    root = tmp_path / "site"
    root.mkdir()
    for name, html in PAGES.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"<!doctype html><html><body>{html}</body></html>")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Quiet, directory=str(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/", root
    finally:
        httpd.shutdown()


@pytest.fixture
def allow_localhost(container):
    """Localhost is a private address and `SSRFPolicy` blocks those by design.

    Deliberately opt-in rather than autouse: applied to the whole module it
    would also unblock 169.254.169.254 and quietly gut
    `test_create_source_refuses_link_local_metadata`, which is the one test here
    that depends on the policy being *on*.
    """
    container.crawls.ssrf_policy = SSRFPolicy(allow_private=True)
    yield
    # Any crawl this test started is a daemon thread that will otherwise log
    # into a closed capture buffer after teardown.
    container.crawls.close()


def test_a_crawl_follows_links_and_indexes_what_it_finds(crawls, crawl_site, wait_until,
                                                        allow_localhost):
    base, _ = crawl_site
    started = crawls.crawl_url(base, kb_scope="team", name="Local docs",
                               config={"max_depth": 3, "max_pages": 10,
                                       "respect_robots": False, "concurrency": 2})
    job_id = started["job"]["id"]
    source_id = started["source"]["id"]

    job = wait_until(lambda: (j := crawls.job(job_id))["state"] == "completed" and j,
                     timeout=60)
    assert job["error"] == ""

    pages = crawls.pages(source_id, limit=20)
    titles = {p["title"] for p in pages}
    # The whole point: two of these are reachable only by following a link.
    assert titles == {"Home", "Guide", "Deep"}
    assert max(p["depth"] for p in pages) == 2
    assert job["chunks_written"] >= 3

    hits = crawls.knowledge.search("only reachable through the guide",
                                   scopes=["team"], k=3)
    assert hits and hits[0]["title"] == "Deep"


def test_a_crawl_rooted_in_a_subdirectory_stays_in_that_subdirectory(
        crawls, crawl_site, wait_until, allow_localhost):
    """The reported bug, end to end.

    Pasting a section URL and crawling it must index that section. Before the
    root URL's path was part of the scope rule, `same_site` read `/docs/` as
    decoration and the crawl happily followed the link into `/blog/`, which on a
    real site with a site-wide sitemap is how a documentation crawl comes back
    holding release notes and case studies.
    """
    base, _ = crawl_site
    started = crawls.crawl_url(base + "docs/", kb_scope="team", name="Docs only",
                               config={"max_depth": 3, "max_pages": 10,
                                       "respect_robots": False})
    job_id = started["job"]["id"]
    wait_until(lambda: crawls.job(job_id)["state"] == "completed", timeout=60)

    pages = crawls.pages(started["source"]["id"], limit=20)
    assert {p["title"] for p in pages} == {"Docs", "Triggers"}
    assert not any("/blog/" in p["url"] for p in pages), \
        "a link out of the pasted subtree was followed"
    # The point of the whole exercise: the section's own content is what the
    # knowledge base answers from.
    hits = crawls.knowledge.search("when does a window emit after the watermark",
                                   scopes=["team"], k=3)
    assert hits and hits[0]["title"] == "Triggers"


def test_a_second_crawl_of_the_same_url_syncs_instead_of_duplicating(crawls, crawl_site,
                                                                    wait_until,
                                                                    allow_localhost):
    """Pasting the same docs site twice means "refresh it", not "index it again
    under a new id" — the duplicate would double every retrieval result."""
    base, _ = crawl_site
    first = crawls.crawl_url(base, kb_scope="team", config={"respect_robots": False})
    wait_until(lambda: crawls.job(first["job"]["id"])["state"] == "completed", timeout=60)

    second = crawls.crawl_url(base, kb_scope="team", config={"respect_robots": False})
    wait_until(lambda: crawls.job(second["job"]["id"])["state"] == "completed", timeout=60)

    assert second["source"]["id"] == first["source"]["id"]
    assert len(crawls.list_sources(kb_scope="team")) == 1
    assert crawls.jobs.get(second["job"]["id"]).kind == "sync"


def test_deleting_a_source_removes_its_pages(crawls, crawl_site, wait_until,
                                             allow_localhost):
    base, _ = crawl_site
    started = crawls.crawl_url(base, kb_scope="team", config={"respect_robots": False})
    source_id = started["source"]["id"]
    wait_until(lambda: crawls.job(started["job"]["id"])["state"] == "completed", timeout=60)
    assert crawls.pages(source_id)

    assert crawls.delete_source(source_id) is True
    assert crawls.list_sources(kb_scope="team") == []
    assert crawls.pages(source_id) == []


def test_start_refuses_a_second_concurrent_job_for_one_source(crawls, crawl_site,
                                                              allow_localhost):
    """Two pools draining one frontier would double-lease and double-count."""
    base, _ = crawl_site
    started = crawls.crawl_url(base, kb_scope="team", config={"respect_robots": False})
    source_id = started["source"]["id"]
    if crawls.job(started["job"]["id"])["state"] in ("pending", "running", "paused"):
        with pytest.raises(ValueError, match="already"):
            crawls.start(source_id)


def test_close_is_idempotent(crawls, crawl_site, allow_localhost):
    base, _ = crawl_site
    source = crawls.create_source("x", base)
    crawls._runner_for(source.id)        # forces a bundle (and an httpx client)
    crawls.close()
    crawls.close()
    assert crawls._bundles == {}
