"""The composition root for crawling: one object the API layer can hold.

Everything else in this package is deliberately un-composed — `Crawler` takes a
fetcher, `CrawlRunner` takes a crawler, nothing constructs its own
collaborators. That is what makes the pieces testable, and it is also why
nothing crawled anything: there was no place where the parts were actually
assembled. This module is that place, and it is the *only* one, so the API, a
CLI and a background worker all get identically-configured crawls.

Shape of the thing:

    CrawlService            one per process, owned by the Container
      ├─ SourceService      the registry of crawlable sites
      ├─ JobService         the control plane
      ├─ CrawlQueue         the durable frontier (shared; jobs are keyed by id)
      └─ _Bundle (per source, built lazily and cached)
           ├─ Fetcher       owns an httpx.Client — hence the close() discipline
           ├─ RobotsGate    over a per-bundle RobotsCache
           ├─ SitemapFetcher
           ├─ Crawler       frontier policy for this source
           ├─ PageIngestor  pages → chunks → the knowledge scope
           └─ CrawlRunner   ties the above to a WorkerPool

Why a bundle per source rather than one global crawler: `CrawlConfig` is
per-source (depth, page cap, politeness delay, robots, concurrency) and
`BoilerplateProfile` is *per host* — it is the cross-page state that makes page
400 extract cleaner than page 4, and sharing one across two sites would poison
both. The bundle is the natural unit for all of it, including the httpx client
that has to be closed.

Threading: `start()` returns as soon as the frontier is seeded; the crawl runs
on a daemon thread owned by `CrawlRunner`. Seeding stays on the caller's thread
on purpose (see `CrawlRunner.start_crawl`) so an unreachable root URL fails the
HTTP request that asked for it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from typing import Any

from codeforge.crawl import urls as urlpolicy
from codeforge.crawl.crawler import Crawler
from codeforge.crawl.extract import BoilerplateProfile, PageExtractor
from codeforge.crawl.fetcher import Fetcher, HostRateLimiter, ResolutionError, SSRFPolicy
from codeforge.crawl.ingest import PageIngestor
from codeforge.crawl.jobs import JobService, SourceService
from codeforge.crawl.models import ACTIVE_JOB_STATES, KB_SCOPES, SOURCE_KINDS, CrawlConfig, KnowledgeSource
from codeforge.crawl.queue import CrawlQueue
from codeforge.crawl.robots import RobotsCache, RobotsGate
from codeforge.crawl.runner import CrawlRunner, ProgressBroker
from codeforge.crawl.sitemap import SitemapFetcher
from codeforge.crawl.worker import WorkerPool

log = logging.getLogger("codeforge.crawl.service")

USER_AGENT = "CodeForgeBot/1.0 (+https://github.com/codeforge; knowledge ingestion)"

#: Hard ceilings the API cannot be talked past, whatever a request body says.
#: `CrawlConfig` validates shape (max_pages > 0); these bound *cost*, which is a
#: different question and belongs to whoever runs the server rather than to
#: whoever pasted the URL.
MAX_PAGES_CEILING = 20_000
MAX_DEPTH_CEILING = 10
MAX_CONCURRENCY = 16


class _Bundle:
    """Everything one source needs to crawl, plus the client it must close."""

    __slots__ = ("crawler", "fetcher", "ingestor", "profile", "runner", "source_id")

    def __init__(self, source_id: str, fetcher: Fetcher, crawler: Crawler,
                 ingestor: PageIngestor, runner: CrawlRunner,
                 profile: BoilerplateProfile):
        self.source_id = source_id
        self.fetcher = fetcher
        self.crawler = crawler
        self.ingestor = ingestor
        self.runner = runner
        self.profile = profile

    def close(self) -> None:
        try:
            self.fetcher.close()
        except Exception:                            # noqa: BLE001 — teardown
            log.debug("closing fetcher for source %s failed", self.source_id,
                      exc_info=True)


class CrawlService:
    """Site crawling as one dependency: register a source, crawl it, watch it.

    Collaborators are injected (`db`, `knowledge`, `bus`) exactly like every
    other service in the container — this class adds composition, not policy.
    The one piece of policy it does own is the ceilings above, because they are
    the only limits that must not be configurable by the caller of an endpoint.
    """

    def __init__(self, db, knowledge, *, bus: Any | None = None,
                 user_agent: str = USER_AGENT,
                 ssrf_policy: SSRFPolicy | None = None) -> None:
        self.db = db
        self.knowledge = knowledge
        self.bus = bus
        self.user_agent = user_agent
        self.ssrf_policy = ssrf_policy or SSRFPolicy()
        self.policy = urlpolicy.DEFAULT_POLICY
        self.sources = SourceService(db)
        self.jobs = JobService(db, bus=bus)
        self.broker = ProgressBroker()
        self._bundles: dict[str, _Bundle] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------- sources
    def create_source(self, name: str, root_url: str, *, kind: str = "website",
                      kb_scope: str = "team",
                      config: dict | None = None) -> KnowledgeSource:
        """Register a crawlable site.

        The root URL is run past the SSRF policy *here*, at registration, rather
        than only at fetch time: a source pointing at 169.254.169.254 is a
        mistake worth reporting to the person creating it, not a stack trace
        thirty seconds into a background thread.

        Only `BlockedURL` is fatal, though. `ResolutionError` means DNS could not
        answer — "I don't know", not "not allowed" — and refusing a registration
        on that would make a nameserver blip look like a rejected URL. The fetch
        path checks the same policy on every hop and on every redirect, so
        nothing is trusted on the strength of this call; it exists to turn the
        knowable mistakes into an immediate, readable error.
        """
        root = (root_url or "").strip()
        if not root:
            raise ValueError("root_url is required")
        if not root.startswith(("http://", "https://")):
            root = f"https://{root}"
        if kind not in SOURCE_KINDS:
            raise ValueError(f"unknown source kind {kind!r}; allowed: {list(SOURCE_KINDS)}")
        if kb_scope not in KB_SCOPES:
            raise ValueError(f"unknown scope {kb_scope!r}; allowed: {list(KB_SCOPES)}")
        if not urlpolicy.normalize_url(root, policy=self.policy):
            raise ValueError(f"{root_url!r} is not a usable URL")
        try:
            self.ssrf_policy.check(root)                  # raises BlockedURL
        except ResolutionError as exc:
            log.info("could not pre-validate %s (%s); the crawl will re-check", root, exc)

        cfg = self._clamp(config or {})
        return self.sources.create(kind=kind, name=(name or "").strip() or root,
                                   root_url=root, kb_scope=kb_scope, config=cfg,
                                   embedding_model=self._embedder_name())

    def list_sources(self, kb_scope: str | None = None) -> list[dict]:
        return [self._source_dict(s) for s in self.sources.list(kb_scope=kb_scope)]

    def get_source(self, source_id: str) -> dict:
        return self._source_dict(self.sources.get(source_id))

    def update_config(self, source_id: str, config: dict) -> dict:
        """Change a source's crawl knobs. Merged onto the current config so a
        caller can send `{"max_depth": 5}` without restating everything."""
        source = self.sources.get(source_id)
        merged = {**source.config.to_dict(), **(config or {})}
        cfg = self._clamp(merged)
        self.db.execute(
            "UPDATE knowledge_sources SET config_json=?, updated_at=? WHERE id=?",
            (cfg.to_json(), time.time(), source_id))
        self._discard_bundle(source_id)
        return self.get_source(source_id)

    def delete_source(self, source_id: str) -> bool:
        """Remove a source, its pages, its frontier and its jobs.

        Cancels an in-flight job first: deleting the rows out from under a
        running worker pool is how you get a thread writing to a source that no
        longer exists. The chunks themselves go through `PageIngestor.forget_page`
        so the vector store is cleaned too — `ON DELETE CASCADE` reaches the
        provenance rows in `crawl_page_chunks`, but it cannot reach vectors.
        """
        for job in self.jobs.list(source_id=source_id):
            if job.state in ACTIVE_JOB_STATES:
                try:
                    self.jobs.request_cancel(job.id)
                except Exception:                    # noqa: BLE001
                    log.warning("could not cancel job %s while deleting source %s",
                                job.id, source_id)
        bundle = self._discard_bundle(source_id)
        ingestor = bundle.ingestor if bundle else self._ingestor_for(
            self.sources.get(source_id))
        for row in self.db.query(
                "SELECT id FROM crawl_pages WHERE source_id=?", (source_id,)):
            try:
                ingestor.forget_page(row["id"])
            except Exception:                        # noqa: BLE001 — best effort
                log.debug("forgetting page %s failed", row["id"], exc_info=True)
        return self.sources.delete(source_id)

    # --------------------------------------------------------------- crawls
    def start(self, source_id: str, *, kind: str = "crawl",
              background: bool = True, max_pages: int = 0) -> dict:
        """Seed the frontier and run the crawl. Returns the job immediately."""
        runner = self._runner_for(source_id)
        result = runner.start_crawl(source_id, kind=kind, background=background,
                                    max_pages=min(max_pages or 0, MAX_PAGES_CEILING))
        return result.to_dict()

    def sync(self, source_id: str, *, background: bool = True) -> dict:
        return self.start(source_id, kind="sync", background=background)

    def crawl_url(self, root_url: str, *, kb_scope: str = "team", name: str = "",
                  config: dict | None = None, background: bool = True) -> dict:
        """Register-and-crawl in one call — what the 'crawl this site' box does.

        Re-crawls an existing source rather than creating a duplicate when the
        same root URL is submitted twice, because pasting the same docs site
        again means "refresh it", not "index it a second time under a new id".
        """
        existing = self._find_by_root(root_url, kb_scope)
        source = existing or self.create_source(name, root_url, kb_scope=kb_scope,
                                                config=config)
        if existing and config:
            self.update_config(source.id, config)
        started = self.start(source.id, kind="sync" if existing else "crawl",
                             background=background)
        return {"source": self.get_source(source.id), **started}

    # -------------------------------------------------------------- control
    def pause(self, job_id: str) -> dict:
        return self.jobs.request_pause(job_id).to_dict()

    def cancel(self, job_id: str) -> dict:
        return self.jobs.request_cancel(job_id).to_dict()

    def resume(self, job_id: str) -> dict:
        """Un-pause a job and put a worker back on its durable frontier.

        Delegated to the runner rather than reimplemented: clearing the flag is
        the easy half, and deciding whether *this* process needs to start a pool
        is the half that produces stuck jobs when it is guessed at.
        """
        job = self.jobs.get(job_id)
        return self._runner_for(job.source_id).resume(job_id).to_dict()

    def recover_interrupted(self) -> list[dict]:
        """Pick up jobs orphaned by a process that died mid-crawl. Call on boot.

        Grouped by source so each one's stack is built exactly once, and
        tolerant of a single bad source: one site whose config no longer
        validates must not stop every other crawl from resuming.
        """
        resumed: list[dict] = []
        stranded = {j.source_id for j in self.jobs.list(active_only=True, limit=500)}
        for source_id in stranded:
            try:
                jobs = self._runner_for(source_id).resume_interrupted()
            except Exception as exc:                 # noqa: BLE001
                log.warning("could not resume crawls for source %s: %s", source_id, exc)
                continue
            resumed.extend(j.to_dict() for j in jobs)
        return resumed

    # --------------------------------------------------------------- status
    def job(self, job_id: str) -> dict:
        """A status snapshot, built without constructing a crawl stack.

        Deliberately not `CrawlRunner.progress`, which is the same data: reaching
        it would mean building (and owning, and closing) an httpx client for a
        source just to answer a poll. The UI polls this every second.
        """
        job = self.jobs.get(job_id)
        return {**job.to_dict(),          # already carries percent and log counts
                "queue": self.queue_counters(job_id),
                "throughput_pages_per_sec": self.jobs.throughput(job_id)}

    def list_jobs(self, source_id: str | None = None, limit: int = 50) -> list[dict]:
        return [{**j.to_dict(), "percent": j.percent}
                for j in self.jobs.list(source_id=source_id, limit=limit)]

    def logs(self, job_id: str, level: str | None = None, limit: int = 200) -> list[dict]:
        return [entry.to_dict() for entry in
                self.jobs.logs(job_id, level=level, limit=limit)]

    def queue_counters(self, job_id: str) -> dict[str, int]:
        return self._queue().counters(job_id)

    def pages(self, source_id: str, limit: int = 100) -> list[dict]:
        rows = self.db.query(
            "SELECT id, url, title, http_status, depth, word_count, content_hash, "
            "error, fetched_at FROM crawl_pages WHERE source_id=? "
            "ORDER BY fetched_at DESC LIMIT ?", (source_id, limit))
        return [dict(r) for r in rows]

    def stream(self, job_id: str = "") -> Iterator[dict]:
        """Progress frames for a job. Closes its subscription on exit, which
        the runner's docstring insists on — an abandoned stream pins a queue."""
        subscription = self.broker.subscribe(job_id)
        try:
            yield from subscription.events(timeout=30.0)
        finally:
            self.broker.unsubscribe(subscription)

    # ------------------------------------------------------------ internals
    def _queue(self, strategy: str = "bfs") -> CrawlQueue:
        return CrawlQueue(self.db, normalize=urlpolicy.make_normalizer(self.policy),
                          strategy=strategy)

    def _clamp(self, config: dict) -> CrawlConfig:
        """Apply the cost ceilings, then let `CrawlConfig` validate the shape."""
        data = dict(config or {})
        data["max_pages"] = max(1, min(int(data.get("max_pages", 1000) or 1000),
                                       MAX_PAGES_CEILING))
        data["max_depth"] = max(0, min(int(data.get("max_depth", 3)), MAX_DEPTH_CEILING))
        data["concurrency"] = max(1, min(int(data.get("concurrency", 4) or 4),
                                         MAX_CONCURRENCY))
        data["request_delay_seconds"] = max(
            0.0, float(data.get("request_delay_seconds", 0.0) or 0.0))
        return CrawlConfig.from_json(data)

    def _embedder_name(self) -> str:
        return getattr(getattr(self.knowledge, "embedder", None), "name", "")

    def _find_by_root(self, root_url: str, kb_scope: str) -> KnowledgeSource | None:
        target = urlpolicy.normalize_url(root_url, policy=self.policy)
        if not target:
            return None
        for source in self.sources.list(kb_scope=kb_scope):
            if urlpolicy.normalize_url(source.root_url, policy=self.policy) == target:
                return source
        return None

    def _source_dict(self, source: KnowledgeSource) -> dict:
        active = [j for j in self.jobs.list(source_id=source.id, limit=5)
                  if j.state in ACTIVE_JOB_STATES]
        latest = self.jobs.list(source_id=source.id, limit=1)
        job = active[0] if active else (latest[0] if latest else None)
        return {**source.to_dict(),
                "job": ({**job.to_dict(), "percent": job.percent} if job else None)}

    def _ingestor_for(self, source: KnowledgeSource) -> PageIngestor:
        return PageIngestor(self.db, self.knowledge, kb_scope=source.kb_scope)

    def _discard_bundle(self, source_id: str) -> _Bundle | None:
        with self._lock:
            bundle = self._bundles.pop(source_id, None)
        if bundle:
            bundle.close()
        return bundle

    def _runner_for(self, source_id: str) -> CrawlRunner:
        with self._lock:
            bundle = self._bundles.get(source_id)
            if bundle is not None:
                return bundle.runner
        bundle = self._build(source_id)
        with self._lock:
            # Another thread may have built one while we were doing I/O-free but
            # unlocked construction; keep theirs and close ours rather than
            # leaking an httpx client nobody will ever close.
            existing = self._bundles.get(source_id)
            if existing is not None:
                bundle.close()
                return existing.runner
            self._bundles[source_id] = bundle
        return bundle.runner

    def _build(self, source_id: str) -> _Bundle:
        """Assemble one source's crawl stack.

        The two-phase wiring below is not an accident. `Fetcher.hop_predicate`
        and `SitemapFetcher.url_filter` both want `Crawler.in_scope`, and
        `Crawler` wants the fetcher — a genuine cycle. Constructing the crawler
        first and attaching the back-references afterwards is the smallest way
        to close it, and it keeps the scope rule defined in exactly one place
        instead of being reimplemented for redirects and sitemaps.
        """
        source = self.sources.get(source_id)
        config = source.config or CrawlConfig()

        limiter = HostRateLimiter(min_delay=config.request_delay_seconds)
        fetcher = Fetcher(policy=self.ssrf_policy, rate_limiter=limiter,
                          user_agent=self.user_agent)
        gate = RobotsGate(RobotsCache(fetcher.fetch, user_agent=self.user_agent),
                          respect=config.respect_robots, rate_limiter=limiter,
                          min_delay=config.request_delay_seconds)
        profile = BoilerplateProfile()
        queue = self._queue(config.strategy)
        crawler = Crawler(fetcher, queue, source,
                          extractor=PageExtractor(profile=profile), profile=profile,
                          robots=gate, policy=self.policy)
        # Phase two: close the cycle. The two predicates differ on purpose:
        # sitemap seeding grows the frontier and gets the full rule including
        # the root URL's path subtree, while a redirect only re-points a fetch
        # we already decided to make and gets the host-level one. See
        # `Crawler.on_site` for why the strict rule must not gate hops.
        fetcher.hop_predicate = crawler.on_site
        crawler.sitemaps = SitemapFetcher(fetcher.fetch, max_depth=config.max_depth,
                                          url_filter=crawler.in_scope)

        ingestor = self._ingestor_for(source)
        workers = max(1, min(int(config.concurrency or 4), MAX_CONCURRENCY))

        def pool_factory(job_id: str, src_id: str) -> WorkerPool:
            return WorkerPool(queue, self.jobs, crawler, ingestor, workers=workers)

        runner = CrawlRunner(self.jobs, self.sources, queue, crawler, ingestor,
                             pool_factory=pool_factory, broker=self.broker,
                             workers=workers)
        return _Bundle(source_id, fetcher, crawler, ingestor, runner, profile)

    # -------------------------------------------------------------- shutdown
    def close(self, join: float = 5.0) -> None:
        """Stop every running pool, then close its HTTP client. Idempotent.

        Order matters. Closing the fetchers first pulls the httpx client out
        from under workers that are mid-request, and they surface it as
        `RuntimeError: Cannot send a request, as the client has been closed` —
        a page recorded as a fetch failure purely because the process was
        shutting down. Asking the pools to stop and giving them `join` seconds
        to finish their current page means the job is left `paused` with an
        intact frontier, which is what `recover_interrupted` picks up next boot.
        """
        with self._lock:
            bundles, self._bundles = list(self._bundles.values()), {}
        for bundle in bundles:
            try:
                bundle.runner.stop_all(join=join)
            except Exception:                    # noqa: BLE001 — teardown
                log.debug("stopping pools for %s failed", bundle.source_id, exc_info=True)
        for bundle in bundles:
            bundle.close()
        self.broker.close_all()
