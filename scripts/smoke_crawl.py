"""End-to-end smoke test for the crawl wiring: a real site, crawled for real.

Serves a docs site shaped like the one that exposed the bug — a thin landing
page that is almost entirely a table of contents, every page wrapped in the same
nav and footer, content that exists only two hops in — then crawls it through
`CrawlService` and asserts the properties that actually failed:

  * links are followed, so pages reachable only from the landing page arrive;
  * depth 2+ is reached, not just the landing page's immediate children;
  * the sitemap is used, so pages nothing links to still arrive;
  * `max_pages` is honoured, so a big site cannot run away;
  * a page linked from thirty places is fetched once, not thirty times;
  * repeated nav/footer is stripped from the extracted text;
  * the result is retrievable, which is the only thing the user cares about.

Run: python scripts/smoke_crawl.py

Not in tests/ because it binds a port and runs the real embedder; the unit suite
covers these components with fakes. This exists to answer the one question the
unit tests cannot: is the thing wired together.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

N_TOPICS = 24

NAV = ("<nav><a href='/'>Home</a> <a href='/about.html'>About</a> "
       "<a href='/guide.html'>Guide</a> <a href='/runners.html'>Runners</a></nav>")
FOOTER = ("<footer><p>Copyright nobody. Licensed under a license. "
          "Trademarks belong to their holders. This block is identical on every "
          "single page, which is exactly what makes it furniture.</p></footer>")

# Content that exists on exactly one page, two hops from the root. If this is
# retrievable at the end, link-following genuinely worked.
DEEP_SENTENCE = ("Watermarks estimate event-time completeness and late data "
                 "arrives after the watermark has passed the end of its window.")
# Reachable only via sitemap.xml — nothing links to it.
ORPHAN_SENTENCE = "Splittable DoFns let a single element be processed in restrictions."


def page(title: str, body: str) -> str:
    return (f"<!doctype html><html><head><title>{title}</title></head><body>"
            f"{NAV}<main>{body}</main>{FOOTER}</body></html>")


def build(root: Path, base: str) -> None:
    topics = "".join(
        f"<li><a href='/topic-{i}.html'>Topic {i}</a></li>" for i in range(N_TOPICS))
    # The landing page: a table of contents with almost no prose of its own.
    (root / "index.html").write_text(page(
        "Docs Home",
        "<h1>Documentation</h1><p>Links to conceptual information and reference "
        "material.</p><ul>"
        "<li><a href='/guide.html'>Programming guide</a></li>"
        "<li><a href='/runners.html'>Runners</a></li>" + topics + "</ul>"),
        encoding="utf-8")

    (root / "guide.html").write_text(page(
        "Programming Guide",
        "<h1>Programming Guide</h1><p>Pipelines are built from transforms. A "
        "transform reads a collection and writes a collection.</p>"
        "<p><a href='/windowing.html'>Windowing and triggers</a></p>"), encoding="utf-8")

    # Depth 2: only reachable by following a link from the guide.
    (root / "windowing.html").write_text(page(
        "Windowing and Triggers", f"<h1>Windowing</h1><p>{DEEP_SENTENCE}</p>"),
        encoding="utf-8")

    (root / "runners.html").write_text(page(
        "Runners", "<h1>Runners</h1><p>A runner executes a pipeline on a "
        "backend. The direct runner is for local testing.</p>"), encoding="utf-8")
    (root / "about.html").write_text(page("About", "<h1>About</h1><p>Boilerplate.</p>"),
                                     encoding="utf-8")
    (root / "orphan.html").write_text(page(
        "Splittable DoFns", f"<h1>Splittable DoFns</h1><p>{ORPHAN_SENTENCE}</p>"),
        encoding="utf-8")

    for i in range(N_TOPICS):
        # Every topic links back to the guide — the same URL discovered N times,
        # which is what the frontier's dedupe is for.
        (root / f"topic-{i}.html").write_text(page(
            f"Topic {i}",
            f"<h1>Topic {i}</h1><p>Reference material for topic number {i}.</p>"
            "<p><a href='/guide.html'>Back to the guide</a></p>"), encoding="utf-8")

    (root / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\nSitemap: {base}sitemap.xml\n", encoding="utf-8")
    # Only the root and the orphan. Listing `guide.html` here would seed it at
    # depth 0 and make `windowing.html` a depth-1 page, quietly turning the
    # depth-2 assertion below into a depth-1 one.
    locs = "".join(f"<url><loc>{base}{n}</loc></url>"
                   for n in ("index.html", "orphan.html"))
    (root / "sitemap.xml").write_text(
        f"<?xml version='1.0'?><urlset xmlns='http://www.sitemaps.org/schemas/sitemap/0.9'>"
        f"{locs}</urlset>", encoding="utf-8")


class QuietHandler(SimpleHTTPRequestHandler):
    """Counts every GET, so "was this URL fetched twice?" is answerable."""

    hits: ClassVar[dict[str, int]] = {}

    def do_GET(self) -> None:                       # stdlib handler name
        QuietHandler.hits[self.path] = QuietHandler.hits.get(self.path, 0) + 1
        super().do_GET()

    def log_message(self, *args) -> None:           # silence the access log
        pass


def serve(root: Path) -> tuple[ThreadingHTTPServer, str]:
    handler = partial(QuietHandler, directory=str(root))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    base = f"http://127.0.0.1:{httpd.server_address[1]}/"
    build(root, base)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, base


def main() -> int:
    import os

    from codeforge.crawl.fetcher import SSRFPolicy

    tmp = Path(tempfile.mkdtemp(prefix="cf-smoke-"))
    (tmp / "site").mkdir()
    httpd, base = serve(tmp / "site")
    print(f"serving {base} ({N_TOPICS + 6} pages)")

    os.environ.setdefault("CODEFORGE_DATA_DIR", str(tmp / "data"))
    from codeforge.container import Container
    c = Container()
    # The only deviation from production: localhost is a private address and
    # SSRFPolicy blocks those by design. Naming the exemption here rather than
    # loosening the default is the point.
    c.crawls.ssrf_policy = SSRFPolicy(allow_private=True)

    # Above the site's page count on purpose. A cap *below* it is a real thing
    # to test, but not in the same run: BFS spends the budget on the 24 topic
    # pages at depth 1 and never reaches depth 2, so a tight cap here would be
    # testing the cap and calling it a link-following failure. The cap gets its
    # own run below.
    cap = 60
    try:
        started = c.crawls.crawl_url(base, kb_scope="team", name="Smoke docs",
                                     config={"max_depth": 3, "max_pages": cap,
                                             "concurrency": 2})
        job_id, source_id = started["job"]["id"], started["source"]["id"]
        print(f"job {job_id} seeded {started['seeded']} url(s)")

        deadline = time.time() + 90
        while time.time() < deadline:
            if c.crawls.job(job_id)["state"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.4)

        job = c.crawls.job(job_id)
        pages = c.crawls.pages(source_id, limit=200)
        titles = {(p["title"] or p["url"]) for p in pages}
        depths = {p["depth"] for p in pages}
        refetched = {u: n for u, n in QuietHandler.hits.items()
                     if n > 1 and u.endswith(".html")}

        print(f"state={job['state']} pages={job['pages_done']} "
              f"chunks={job['chunks_written']} error={job['error']!r}")
        print(f"{len(pages)} page(s) stored, depths={sorted(depths)}, cap={cap}")

        # Assert on the *top hit's title*, not merely that hits came back. With
        # the local hash embedder every query returns its k nearest neighbours
        # whether or not anything is relevant, so `len(hits) > 0` passes even
        # when the page was never crawled — a check that cannot fail is worse
        # than no check.
        def top_title(query: str) -> str:
            hits = c.knowledge.search(query, scopes=["team"], k=3)
            return (hits[0].get("title") or "") if hits else ""

        deep_top = top_title(DEEP_SENTENCE)
        orphan_top = top_title(ORPHAN_SENTENCE)

        # Boilerplate: the footer is byte-identical on every page, so the
        # profile should have learned it. Checked on a stored page's markdown.
        guide = next((p for p in pages if (p["title"] or "") == "Programming Guide"), None)
        markdown = ""
        if guide:
            row = c.crawls.db.query_one("SELECT markdown FROM crawl_pages WHERE id=?",
                                        (guide["id"],))
            markdown = (row["markdown"] or "") if row else ""

        # A second crawl with a deliberately tight cap. Its own source, so it
        # cannot borrow the first crawl's already-fetched pages.
        #
        # `max_pages` is a soft cap, and the assertion below says so rather than
        # demanding an exact count. `Crawler._enforce_page_cap` trims only
        # *queued* rows — a row already leased is a fetch that has been paid
        # for, and cancelling it wastes it — so N workers holding a lease batch
        # each can finish up to `workers * lease_batch` pages past the line.
        # Asserting `== 5` here passes or fails on thread scheduling, which is a
        # flaky test dressed up as a strict one.
        workers, lease_batch = 1, 8
        tight = c.crawls.create_source("Capped", base, kb_scope="team",
                                       config={"max_depth": 3, "max_pages": 5,
                                               "concurrency": workers})
        capped_job = c.crawls.start(tight.id, background=False)["job"]["id"]
        capped_pages = len(c.crawls.pages(tight.id, limit=200))
        cap_bound = 5 + workers * lease_batch

        checks = [
            (job["state"] == "completed", f"job ended {job['state']}: {job['error']}"),
            (len(pages) > 3, f"only {len(pages)} page(s) — links were not followed"),
            (max(depths, default=0) >= 2, f"never got past depth {max(depths, default=0)}"),
            ("Windowing and Triggers" in titles, "depth-2 page was never reached"),
            ("Splittable DoFns" in titles, "sitemap-only page was never reached"),
            (not refetched, f"URLs fetched more than once: {refetched}"),
            (job["chunks_written"] > 0, "no chunks written — pages never reached the index"),
            (deep_top == "Windowing and Triggers",
             f"depth-2 content is not retrievable (top hit was {deep_top!r})"),
            (orphan_top == "Splittable DoFns",
             f"sitemap-only content is not retrievable (top hit was {orphan_top!r})"),
            (bool(markdown) and "Copyright nobody" not in markdown,
             "repeated footer was not stripped from the extracted text"),
            (capped_pages <= cap_bound,
             f"max_pages=5 overshot past its bound: {capped_pages} > {cap_bound}"),
            (capped_pages < len(pages), "the cap had no effect at all"),
        ]
        failures = [msg for ok, msg in checks if not ok]
        print(f"\nretrieval: {DEEP_SENTENCE[:38]}… → {deep_top!r}")
        print(f"retrieval: {ORPHAN_SENTENCE[:38]}… → {orphan_top!r}")
        print(f"capped run {capped_job}: {capped_pages} page(s) with max_pages=5 "
              f"(soft bound {cap_bound}, site has {len(pages)})")
        if failures:
            print("\nFAILED:")
            for f in failures:
                print(f"  x {f}")
            return 1
        print(f"\nPASSED ({len(checks)} checks): links followed to depth "
              f"{max(depths)}, sitemap honoured, cap respected, no refetches, "
              f"boilerplate stripped, content retrievable")
        return 0
    finally:
        c.crawls.close()
        httpd.shutdown()


if __name__ == "__main__":
    sys.exit(main())
