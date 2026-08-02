"""The crawl policy engine: seed the frontier, process one page, expand it.

This is where the other modules in this package become a crawl. It owns no HTTP
(that is `Fetcher`), no parsing (`extract.extract_page`), no persistence of work
(`CrawlQueue`) and no job lifecycle (`JobService`) — it owns the *decisions*:
which URLs enter the frontier, which discovered links survive, when a page is
worth indexing, and when we have done enough.

Division of labour with the worker pool
---------------------------------------
`Crawler` is deliberately synchronous and stateless per call. `process()` takes
one leased `QueueItem`, returns a `PageOutcome`, and never touches the queue's
lease, the job's counters or `crawl_pages`. The worker pool leases, calls
`process()`, writes the returned row, and calls `complete()`/`fail()`/`skip()`.
That split exists so the retry and lease semantics live in exactly one place
(`queue.py`) and so `process()` can be tested with a fake fetcher and no job at
all. The one thing `process()` *does* write is the frontier — discovered links
must be enqueued transactionally with nothing else, and making the worker do it
would mean handing back a list of URLs plus their depths and trusting every
caller to re-apply the filters.

Four decisions that need stating, because each has a losing alternative
-----------------------------------------------------------------------
**A root URL with a path scopes the crawl to that path.** `https://h/docs/` is
a request to crawl the docs, not the host, and `same_site` alone reads that path
as decoration. It is not a cosmetic distinction: a site-wide sitemap seeds the
frontier at depth 0, `_enforce_page_cap` trims whatever exceeds `max_pages`, and
so a 30-page crawl of a docs URL is decided entirely by the order of an XML file
that lists the blog first. `urls.path_scope` derives the subtree,
`Crawler.path_scope` holds it, and `in_scope` enforces it everywhere the
frontier grows. A bare-host root derives no subtree and still crawls site-wide;
an operator who supplies `include_patterns` has stated the scope themselves, so
no subtree is derived and `include_patterns=["*"]` is the opt-out.


**`rel=canonical`: a page that canonicalises elsewhere is not indexed, and its
target is enqueued instead.** Sites emit the same article under
`/blog/post`, `/blog/post?page=1` and `/2024/03/post`, all declaring one
canonical URL. Indexing each would put three near-identical documents in the
knowledge base, so a retrieval query returns the same passage three times and
crowds out the answer. So: if a page's canonical URL normalizes to something
other than the URL we fetched, we skip the row (`skipped_reason="canonical"`),
enqueue the canonical URL at the *same* depth (it is the same page, so it must
not cost depth budget), and let it be fetched on its own terms.

*Except across sites.* A cross-origin canonical is honoured only as a recorded
field, never as a redirect of our indexing: it is attacker-controlled, and
obeying it lets any page we crawl either erase itself from our index or point us
at a host the scope rules would otherwise exclude. Content-hash dedupe in
`crawl_pages` (`idx_pages_source_hash`) catches the duplicate anyway.

**Unchanged pages are detected twice.** `If-None-Match`/`If-Modified-Since`
produce a 304 with no body — free. Servers that do not implement conditional
requests still send the full body, so the extracted content is hashed and
compared with the stored hash. Both paths set `unchanged=True`, so the ingestion
worker can skip re-chunking and re-embedding, which is where the real money is.

**Depth and page caps are enforced where a race cannot beat them.** Depth is
per-item arithmetic (`item.depth + 1`) and needs no coordination. The page cap
does: N workers all reading "997 rows, room for 3" and all enqueueing 3 links
gives 3N. So after every enqueue the frontier is trimmed to `max_pages` by a
*single* UPDATE whose bound comes from a subquery in the same statement. SQLite
runs a bare statement in its own implicit transaction holding the write lock, so
the count and the trim cannot interleave with another writer — the same argument
`queue.py` makes for its atomic `lease()`. Rows beyond the cap become `skipped`
rather than being deleted, so the count of what was passed over is visible in
the job counters instead of vanishing.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from codeforge.crawl import urls as urlpolicy
from codeforge.crawl.extract import (BoilerplateProfile, ExtractedPage,
                                     PageExtractor)
from codeforge.crawl.fetcher import FetchResult
from codeforge.crawl.models import SKIPPED, CrawlConfig, KnowledgeSource, QueueItem, new_id
from codeforge.crawl.queue import CrawlQueue
from codeforge.crawl.robots import RobotsGate
from codeforge.crawl.sitemap import SitemapFetcher

log = logging.getLogger("codeforge.crawl.crawler")

__all__ = ["Crawler", "PageOutcome", "PageStore"]

#: Raw HTML under this many bytes is inlined into `crawl_pages.raw_html`; larger
#: payloads are left to the caller to spill to `raw_html_path`. See
#: `models.CrawlPage`'s note — this module sets `raw_html` only.
INLINE_HTML_LIMIT = 256 * 1024

#: Content types we hand to the HTML extractor. Anything else is stored with its
#: bytes recorded but no markdown; PDFs and friends belong to the ingestion
#: layer's document parsers, not to an HTML DOM builder.
HTML_TYPES = frozenset({"text/html", "application/xhtml+xml", "text/xml",
                        "application/xml"})


@dataclass
class PageOutcome:
    """What `process()` decided about one leased URL.

    `page` is a plain dict keyed by `crawl_pages` column names, ready for the
    worker to upsert — a dict rather than a `CrawlPage` so the worker can add
    `raw_html_path` after spilling a large body without reconstructing the
    dataclass.
    """

    #: Row ready for `crawl_pages`; None when the URL was skipped or failed.
    page: dict | None = None
    #: URLs this page contributed to the frontier.
    discovered: int = 0
    #: Why no row was produced. `""` when the page was processed.
    skipped_reason: str = ""
    #: 304, or extracted content identical to what we already stored.
    unchanged: bool = False
    # --- additive, beyond the interface the worker pool codes against ---
    #: Set when the fetch failed. The worker passes this to `CrawlQueue.fail()`.
    error: str = ""
    retryable: bool = False
    status: int = 0
    bytes_fetched: int = 0

    @property
    def ok(self) -> bool:
        return self.page is not None and not self.error


class PageStore:
    """Read-only access to `crawl_pages`, so `process()` can ask "what did we
    see last time?".

    Injected and tiny on purpose. `process()` needs the previous `etag`,
    `last_modified` and `content_hash` to make a conditional request, and those
    live in a table this chunk does not own the writes to. Keeping the read
    behind a one-method collaborator means the crawler can be tested with a dict
    and the worker pool is free to change how rows are written.
    """

    def __init__(self, db):
        self.db = db

    def previous(self, source_id: str, normalized_url: str) -> dict[str, Any] | None:
        row = self.db.query_one(
            "SELECT * FROM crawl_pages WHERE source_id=? AND normalized_url=?",
            (source_id, normalized_url))
        return dict(row) if row is not None else None


class _NullPageStore:
    """No history: every fetch is unconditional. The default when no database
    is reachable, and what a first crawl effectively is anyway."""

    def previous(self, source_id: str, normalized_url: str) -> dict | None:
        return None


class Crawler:
    """Frontier policy for one knowledge source.

    Collaborators, all injected:

      * `fetcher` — anything with `Fetcher.fetch`'s signature.
      * `queue` — the `CrawlQueue` this crawl's frontier lives in. Its
        `normalize` **must** be `urls.make_normalizer(...)` built from the same
        policy passed here, or the queue's dedupe key and `crawl_pages`'s will
        disagree; `Crawler` asserts nothing about this because it cannot, so it
        normalizes with its own policy and lets the queue normalize with its
        own — identical configuration produces identical keys.
      * `source` — the `KnowledgeSource`, carrying `root_url` and `CrawlConfig`.
      * `extractor` — a `PageExtractor`. Built from `profile` when omitted.
      * `profile` — the per-host `BoilerplateProfile`, which learns a site's
        repeated nav/footer blocks as the crawl proceeds. Share one instance
        across a crawl; it is why page 400 extracts cleaner than page 4.
      * `robots` — a `RobotsGate`. Omitted means no robots enforcement, which is
        only correct in tests: `CrawlConfig.respect_robots` defaults to True and
        the caller is expected to build the gate.
      * `sitemaps` — a `SitemapFetcher` for `seed()`. Omitted means "root URL
        only".
    """

    def __init__(self, fetcher, queue: CrawlQueue, source: KnowledgeSource, *,
                 extractor: PageExtractor | None = None,
                 profile: BoilerplateProfile | None = None,
                 robots: RobotsGate | None = None,
                 sitemaps: SitemapFetcher | None = None,
                 pages: PageStore | None = None,
                 policy: urlpolicy.NormalizationPolicy | None = None,
                 clock: Callable[[], float] = time.time):
        self.fetcher = fetcher
        self.queue = queue
        self.source = source
        self.config: CrawlConfig = source.config or CrawlConfig()
        self.profile = profile
        self.extractor = extractor or PageExtractor(profile=profile)
        self.robots = robots
        self.sitemaps = sitemaps
        self.policy = policy or urlpolicy.DEFAULT_POLICY
        self.clock = clock
        self.pages = pages if pages is not None else self._default_pages(queue)
        #: The path subtree the root URL confines this crawl to (see
        #: `urls.path_scope`). Empty means no path constraint — either because
        #: the root is a bare host, or because the operator supplied
        #: `include_patterns` and an explicit scope outranks a derived one.
        #: That second case is also the opt-out: `include_patterns=["*"]` on a
        #: deep root URL restores host-wide crawling.
        self.path_scope = ("" if self.config.include_patterns
                           else urlpolicy.path_scope(self.source.root_url,
                                                     policy=self.policy))

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _default_pages(queue: CrawlQueue):
        db = getattr(queue, "db", None)
        return PageStore(db) if db is not None else _NullPageStore()

    def normalize(self, url: str, base: str = "") -> str:
        return urlpolicy.normalize_url(url, base, policy=self.policy)

    def in_scope(self, url: str) -> bool:
        """Same-site + include/exclude + scheme, with no network involved.

        The rule that governs everything which *grows the frontier*: sitemap
        seeding (`SitemapFetcher.url_filter`), link expansion and canonical
        targets. Robots is *not* part of this: it costs a fetch, so it is
        applied separately and later, once a URL has already survived the free
        checks.

        Not the redirect rule — see `on_site`.
        """
        normalized = self.normalize(url)
        return bool(normalized) and self._passes(normalized)

    def on_site(self, url: str) -> bool:
        """`in_scope` minus the root's path subtree — the *redirect* rule.

        Used as `Fetcher.hop_predicate`, and deliberately looser than
        `in_scope`. A rejected hop is a hard, non-retryable fetch error, so
        applying the path subtree here would turn a site that redirects the
        pasted URL out of its own subtree (`/docs/` → `/en/docs/`, routine on
        versioned documentation) into a crawl that fetches nothing at all.
        Letting the hop through costs at most one out-of-subtree page per
        in-scope URL and cannot cascade: the links *that* page contributes are
        filtered by `in_scope` like everything else.
        """
        normalized = self.normalize(url)
        return bool(normalized) and self._passes(normalized, path_scope=False)

    def _passes(self, normalized: str, *, path_scope: bool = True) -> bool:
        """The scope filters, over an already-normalized URL.

        One definition, four call sites (`in_scope`, `on_site`, `_expand`,
        `_canonical_target`) — the alternative is re-listing three predicates at
        each of them, which is how a scope rule ends up enforced in three places
        and forgotten in the fourth.
        """
        if not urlpolicy.same_site(normalized, self.source.root_url,
                                   self.config.follow_subdomains):
            return False
        if path_scope and not urlpolicy.under_path_scope(normalized, self.path_scope):
            return False
        return urlpolicy.is_allowed(normalized, self.config.include_patterns,
                                    self.config.exclude_patterns)

    def robots_allows(self, url: str) -> bool:
        return True if self.robots is None else self.robots.allowed(url)

    def is_root(self, normalized_url: str) -> bool:
        """Is this the source's own root URL? It is exempt from
        include/exclude patterns — see `seed()` and `process()`. Robots is
        *not* waived for it: the site's own instruction outranks ours."""
        root = self.normalize(self.source.root_url)
        return bool(root) and normalized_url == root

    # ---------------------------------------------------------------- seed
    def seed(self, job_id: str) -> int:
        """Build the initial frontier: root URL + robots-advertised sitemaps.

        Returns the number of URLs enqueued.

        The root URL is enqueued **unconditionally** (bar robots), even if the
        operator's `include_patterns` do not match it. Filtering it out would
        leave the crawl with an empty frontier and no way to reach the pages the
        patterns *do* match, since those are discovered by following links from
        exactly this page. Sitemap URLs get the full filter treatment.

        Sitemap entries whose `<lastmod>` is newer than the source's last
        successful sync are enqueued at a higher priority, so an incremental
        re-crawl spends its early requests on pages that actually changed and an
        interrupted job still gets the fresh content.
        """
        root = self.normalize(self.source.root_url)
        if not root:
            log.warning("source %s has no usable root_url (%r)",
                        self.source.id, self.source.root_url)
            return 0

        seeded = 0
        if self.robots_allows(self.source.root_url):
            seeded += len(self._enqueue(job_id, [self.source.root_url], depth=0,
                                        discovered_from="seed"))
        else:
            log.info("robots.txt disallows the root URL %s", self.source.root_url)

        seeded += self._seed_from_sitemaps(job_id)
        self._enforce_page_cap(job_id)
        return seeded

    def _seed_from_sitemaps(self, job_id: str) -> int:
        if self.sitemaps is None:
            return 0
        hints = self.robots.sitemaps(self.source.root_url) if self.robots else []
        try:
            result = self.sitemaps.discover(self.source.root_url, hints)
        except Exception as exc:                          # noqa: BLE001
            # A malformed sitemap must never stop a crawl that can still walk
            # the site by following links.
            log.warning("sitemap discovery failed for %s: %s", self.source.root_url, exc)
            return 0

        cutoff = self.source.last_sync_at or 0.0
        fresh, stale = [], []
        for entry in result.entries:
            if not self.robots_allows(entry.loc):
                continue
            bucket = fresh if (cutoff and entry.lastmod and entry.lastmod > cutoff) else stale
            bucket.append(entry.loc)

        added = len(self._enqueue(job_id, fresh, depth=0, discovered_from="sitemap",
                                  priority=1))
        added += len(self._enqueue(job_id, stale, depth=0, discovered_from="sitemap"))
        if result.truncated:
            log.info("sitemap for %s was truncated: %s", self.source.root_url,
                     "; ".join(result.notes))
        return added

    # ------------------------------------------------------------- process
    def process(self, leased: QueueItem) -> PageOutcome:
        """Fetch, extract and expand one frontier item.

        Never raises for anything a hostile or broken site can do: the return
        value carries the failure, because a worker that has to wrap every call
        in `try` will eventually forget to release a lease.
        """
        item = leased
        url = item.url

        if not self.robots_allows(url):
            return PageOutcome(skipped_reason="robots.txt disallows this URL")
        if not self.is_root(item.normalized_url) and not self.in_scope(url):
            # Reachable when the source's config changed between enqueue and
            # lease — a resumed job with tightened patterns, most often. The
            # root is exempt for the same reason `seed()` exempts it: rejecting
            # it here would make that exemption useless and leave a crawl with
            # include_patterns unable to reach the pages those patterns select,
            # since they are only discovered by following links from the root.
            return PageOutcome(skipped_reason="out of scope")

        previous = self._previous(item)
        result = self._fetch(url, previous)

        if result.error:
            return PageOutcome(skipped_reason=result.error, error=result.error,
                               retryable=result.retryable, status=result.status)
        if result.not_modified:
            return self._unchanged_outcome(item, result, previous,
                                           reason="304 Not Modified")

        extracted, is_html = self._extract(result)
        content_hash = self._hash(extracted, result, is_html)
        if previous and previous.get("content_hash") == content_hash and content_hash:
            outcome = self._unchanged_outcome(item, result, previous,
                                              reason="content unchanged")
            outcome.discovered = self._expand(item, extracted)
            return outcome

        canonical = self._canonical_target(item, extracted)
        if canonical:
            discovered = len(self._enqueue(item.job_id, [canonical], depth=item.depth,
                                           discovered_from=url, priority=1))
            self._enforce_page_cap(item.job_id)
            return PageOutcome(discovered=discovered,
                               skipped_reason=f"canonical: {canonical}",
                               status=result.status, bytes_fetched=len(result.body))

        page = self._page_row(item, result, extracted, content_hash, is_html)
        discovered = self._expand(item, extracted)
        return PageOutcome(page=page, discovered=discovered, status=result.status,
                           bytes_fetched=len(result.body))

    # ------------------------------------------------------------ internals
    def _previous(self, item: QueueItem) -> dict[str, Any] | None:
        try:
            return self.pages.previous(self.source.id, item.normalized_url)
        except Exception as exc:                          # noqa: BLE001
            log.debug("page history lookup failed for %s: %s", item.url, exc)
            return None

    def _fetch(self, url: str, previous: dict | None) -> FetchResult:
        """Conditional when we have validators, unconditional otherwise."""
        etag = (previous or {}).get("etag") or ""
        last_modified = (previous or {}).get("last_modified") or ""
        try:
            return self.fetcher.fetch(url, etag=etag, last_modified=last_modified)
        except Exception as exc:                          # noqa: BLE001
            log.warning("fetcher raised for %s: %s", url, exc)
            return FetchResult(url=url, final_url=url, error=f"fetcher error: {exc}",
                               retryable=True)

    def _extract(self, result: FetchResult) -> tuple[ExtractedPage, bool]:
        """HTML → `ExtractedPage`; anything else → an empty one.

        Non-HTML bodies (PDF, plain text) are stored with their bytes and content
        type recorded and no markdown. Parsing them belongs to the ingestion
        layer, which already has format-specific extractors; running a PDF
        through an HTML DOM builder produces convincing nonsense.
        """
        base = result.final_url or result.url
        if result.content_type and result.content_type not in HTML_TYPES:
            return ExtractedPage(url=base), False
        html = result.body.decode(_charset(result), errors="replace")
        return self.extractor.extract(html, base), True

    @staticmethod
    def _hash(extracted: ExtractedPage, result: FetchResult, is_html: bool) -> str:
        """Change detection hashes the *extracted text*, not the raw response.

        Almost every CMS puts a request id, a timestamp, a CSRF token or a
        rotating advert into the HTML, so hashing the bytes reports "changed" on
        every single fetch and the incremental crawl saves nothing. Hashing the
        markdown means "changed" tracks the words, which is what the knowledge
        base is built from. Non-HTML bodies have no extracted text, so they fall
        back to the raw bytes.
        """
        payload = extracted.markdown.encode("utf-8") if is_html else result.body
        return hashlib.sha256(payload).hexdigest() if payload else ""

    def _canonical_target(self, item: QueueItem, extracted: ExtractedPage) -> str:
        """The URL this page says it really is, when we should defer to it.

        Returns `""` — meaning "index this page as itself" — when there is no
        canonical, when it agrees with the URL we fetched, when it is off-site
        (see the module docstring), or when it fails the scope filters. The
        last case matters: a canonical pointing at an excluded path would
        otherwise let a page opt out of the operator's exclusions.
        """
        declared = extracted.canonical_url
        if not declared:
            return ""
        canonical = self.normalize(declared, base=item.url)
        if not canonical or canonical == item.normalized_url:
            return ""
        if not urlpolicy.same_site(canonical, self.source.root_url,
                                   self.config.follow_subdomains):
            log.debug("ignoring cross-site canonical %s on %s", canonical, item.url)
            return ""
        if not self._passes(canonical):
            return ""
        if not self.robots_allows(canonical):
            return ""
        return canonical

    def _unchanged_outcome(self, item: QueueItem, result: FetchResult,
                           previous: dict | None, reason: str) -> PageOutcome:
        """A 304 or an identical hash still refreshes the row's timestamps.

        The row is returned rather than `None` so the worker's write path is the
        same either way (an upsert of a full row), and so `fetched_at` advances
        — without it, a page that never changes looks increasingly stale to
        anything that reasons about crawl freshness. When there is no previous
        row to carry forward (a 304 we did not ask for) there is nothing
        meaningful to write, so `page` stays None.
        """
        if not previous:
            return PageOutcome(unchanged=True, skipped_reason=reason,
                               status=result.status)
        row = dict(previous)
        now = self.clock()
        row.update({
            "http_status": result.status or row.get("http_status"),
            "etag": result.etag or row.get("etag") or "",
            "last_modified": result.last_modified or row.get("last_modified") or "",
            "fetched_at": now,
            "updated_at": now,
            "error": "",
        })
        return PageOutcome(page=row, unchanged=True, skipped_reason="",
                           status=result.status, bytes_fetched=len(result.body))

    def _page_row(self, item: QueueItem, result: FetchResult,
                  extracted: ExtractedPage, content_hash: str,
                  is_html: bool) -> dict[str, Any]:
        """Build the `crawl_pages` row. Keys are column names, exactly."""
        now = self.clock()
        raw = ""
        if is_html and len(result.body) <= INLINE_HTML_LIMIT:
            raw = result.body.decode(_charset(result), errors="replace")
        return {
            "id": new_id("pg_"),
            "source_id": self.source.id,
            "url": result.final_url or item.url,
            "normalized_url": item.normalized_url,
            "canonical_url": self.normalize(extracted.canonical_url, base=item.url)
                             if extracted.canonical_url else "",
            "depth": item.depth,
            "http_status": result.status,
            "content_type": result.content_type,
            "content_hash": content_hash,
            "etag": result.etag,
            "last_modified": result.last_modified or extracted.last_modified,
            "title": extracted.title,
            "description": extracted.description,
            "lang": extracted.language,
            "raw_html_path": "",
            "raw_html": raw,
            "markdown": extracted.markdown,
            "word_count": len(extracted.markdown.split()),
            "bytes_fetched": len(result.body),
            "fetched_at": now,
            "error": "",
            "created_at": now,
            "updated_at": now,
        }

    # ------------------------------------------------------------- frontier
    def _expand(self, item: QueueItem, extracted: ExtractedPage) -> int:
        """Filter this page's links and enqueue the survivors.

        Order is by cost, cheapest first: normalization and the depth cap are
        arithmetic, scope and pattern matching are string work, and robots is
        last because it can cost an HTTP request. Reversing that order would
        fetch robots.txt for every off-site link on the page.
        """
        depth = item.depth + 1
        if depth > self.config.max_depth:
            return 0

        survivors: list[str] = []
        seen: set[str] = set()
        for link in extracted.links:
            normalized = self.normalize(link, base=item.url)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            if not self._passes(normalized):
                continue
            if not self.robots_allows(normalized):
                continue
            survivors.append(normalized)

        added = self._enqueue(item.job_id, survivors, depth=depth,
                              discovered_from=item.url)
        self._enforce_page_cap(item.job_id)
        return len(added)

    def _enqueue(self, job_id: str, links: Iterable[str], *, depth: int,
                 discovered_from: str = "", priority: int = 0) -> list[str]:
        links = [link for link in links if link]
        if not links:
            return []
        return self.queue.enqueue(job_id, self.source.id, links, depth=depth,
                                  discovered_from=discovered_from, priority=priority)

    def _enforce_page_cap(self, job_id: str) -> int:
        """Trim the frontier to `max_pages` with one atomic statement.

        The bound is `id > (the id of the max_pages'th row for this job)`,
        computed by a subquery *inside* the UPDATE. Because SQLite executes a
        bare statement in its own implicit transaction while holding the write
        lock, no other worker can insert between the subquery and the update —
        which is exactly the race that makes the read-then-write version
        ("count, subtract, enqueue that many") let N workers past the cap
        simultaneously. When the frontier is under the cap the subquery is NULL,
        `id > NULL` is NULL, and no rows match: the statement is a no-op.

        Only `queued` rows are trimmed. A row already leased or done is work in
        flight or work finished, and cancelling it would waste a fetch we have
        already paid for; ordering by `id` guarantees those are the *early* rows
        anyway. Rows are marked `skipped`, not deleted, so `counters()` shows the
        operator that the cap bit.

        This is the one write in the crawl that logs its own failure and lets the
        page continue, which is only defensible because `Database.execute` now
        guarantees a failed statement leaves nothing behind — no partial update
        and, crucially, no open transaction on this worker's connection. It did
        not always: a swallowed SQLITE_BUSY here used to strand the connection
        mid-transaction, and the worker's next `PageStore.upsert` and then the
        `CrawlQueue.fail` in its error handler both died instantly with
        SQLITE_BUSY_SNAPSHOT ("database is locked"), killing the crawl at exactly
        the moment the cap was reached. See `codeforge.db.Database._write`.

        Carrying on is still the right call rather than raising: the cap is a
        frontier optimisation, not the enforcement point. When it does not bite,
        the surplus rows stay `queued` and are simply never leased, because
        `WorkerPool.run(max_pages=…)` counts finished pages independently and
        stops the crawl there. The cost of a missed trim is a queue that reads
        larger than the crawl actually was, not an overrun.
        """
        db = getattr(self.queue, "db", None)
        if db is None:                                    # a fake queue in tests
            return 0
        limit = max(1, int(self.config.max_pages))
        try:
            cursor = db.execute(
                "UPDATE crawl_queue SET state=?, error=?, updated_at=? "
                "WHERE job_id=? AND state='queued' AND id > "
                "(SELECT id FROM crawl_queue WHERE job_id=? ORDER BY id LIMIT 1 OFFSET ?)",
                (SKIPPED, f"max_pages ({limit}) reached", self.clock(),
                 job_id, job_id, limit - 1))
        except Exception as exc:                          # noqa: BLE001
            log.warning("page cap enforcement failed for job %s: %s", job_id, exc)
            return 0
        trimmed = cursor.rowcount or 0
        if trimmed:
            log.info("job %s hit max_pages=%s; %s queued URL(s) skipped",
                     job_id, limit, trimmed)
        return trimmed


def _charset(result: FetchResult) -> str:
    """Decode charset from `Content-Type`, defaulting to UTF-8.

    Deliberately does not sniff `<meta charset>`: `errors="replace"` already
    keeps a wrong guess from raising, the extractor tolerates mojibake, and the
    modern web is UTF-8. A page in a legacy encoding loses its accents, which is
    a much cheaper failure than a crawl that stops on a decode error.
    """
    raw = result.headers.get("content-type", "") if result.headers else ""
    for part in raw.split(";")[1:]:
        key, _, value = part.partition("=")
        if key.strip().lower() == "charset":
            candidate = value.strip().strip('"\'')
            if candidate:
                try:
                    "".encode(candidate)
                except LookupError:
                    return "utf-8"
                return candidate
    return "utf-8"
