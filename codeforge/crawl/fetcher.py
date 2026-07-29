"""HTTP fetching for the crawler: SSRF defence, politeness, and size limits.

A crawler is a *server-side HTTP client pointed at attacker-controlled URLs*.
That is the exact shape of Server-Side Request Forgery, and it is the reason
this module exists as its own layer instead of being three `httpx.get` calls
inside the crawler. Everything here is defence against a page — or a redirect,
or a sitemap entry, or an operator pasting a URL into a form — persuading the
crawler to make a request it should not make, or to read a response it cannot
survive.

The four threats, and the control for each
------------------------------------------
1.  **SSRF / cloud-metadata theft.** `http://169.254.169.254/latest/meta-data/`
    returns IAM credentials on EC2; `http://10.0.0.5:6379/` reaches an internal
    Redis. `SSRFPolicy` resolves the hostname and rejects private, loopback,
    link-local, multicast and reserved addresses **at DNS-resolution time, on
    every redirect hop**. See the class docstring for why string matching is not
    a control.
2.  **Resource exhaustion.** A 2 GB response, or an endless stream from a
    deliberately slow endpoint, kills the worker and takes its lease's worth of
    other work with it. `max_bytes` aborts *mid-stream* — the body is never
    fully buffered — and every phase has a timeout.
3.  **Redirect abuse.** Redirect chains are used both to loop a crawler forever
    and to launder an allowed URL into a blocked one. Hops are capped, and each
    hop is re-checked against the SSRF policy *and* the caller's own predicate.
4.  **Being a bad citizen.** Hammering a host gets the crawler blocked and is
    simply rude. `HostRateLimiter` enforces a minimum gap between requests to
    the same host — thread-safely, by reserving the next slot under a lock
    rather than sleeping under one — and honours `Retry-After` on 429.

Retry classification is the fetcher's other job, because only it knows *why* a
request failed. `FetchResult.retryable` is what `CrawlQueue.fail()` reads to
decide between exponential backoff and immediate retirement: 429, 5xx, timeouts
and connection errors are transient; 404, 401, 403 and an unsupported
content-type are facts about the URL that will not change if we ask again.

Everything is injected — the `httpx.Client`, the DNS resolver, the clock, the
sleep function, the rate limiter — so the tests below run with no network, no
DNS and no real time. There is no module-level client and no singleton: a
`Fetcher` owns its connection pool and is closed with it.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlsplit

import httpx

from codeforge.crawl.urls import host_of

log = logging.getLogger("codeforge.crawl.fetcher")

#: Sent on every request. A crawler that does not identify itself gives the
#: operator of a site no way to contact us or to write a robots.txt rule for us,
#: which is the one thing every crawling guideline agrees on.
DEFAULT_USER_AGENT = ("CodeForgeBot/1.0 (+https://codeforge.dev/bot; "
                      "knowledge-base indexer)")

#: Content we can actually do something with. Checked from the response headers
#: *before* the body is downloaded, so a link to a 4 GB ISO costs one HEADers'
#: worth of traffic and not four gigabytes. `text/*` covers html, plain, xml and
#: markdown in one prefix.
DEFAULT_CONTENT_TYPES = frozenset({
    "application/xhtml+xml", "application/xml", "application/rss+xml",
    "application/atom+xml", "application/pdf", "application/json",
    "application/ld+json", "application/gzip", "application/x-gzip",
    "application/octet-stream",   # gzipped sitemaps are frequently served as this
})
DEFAULT_CONTENT_TYPE_PREFIXES = ("text/",)

#: Redirect statuses we follow. 300 (multiple choices) and 305 are not followed:
#: neither names a single successor.
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

#: Transient by nature — the URL may well work later.
RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504, 507, 509})

#: Ranges `ipaddress` classifies as globally routable but which are still
#: routing infrastructure rather than a web server. 192.88.99.0/24 is the
#: deprecated 6to4 relay anycast prefix — a documented path for turning an IPv4
#: request into an IPv6 one and back, i.e. exactly the kind of indirection an
#: SSRF filter is meant to refuse.
#: (2002::/16 itself needs no entry: `classify` unwraps a 6to4 address to the
#: IPv4 address embedded in it and judges that instead, which is stricter.)
EXTRA_BLOCKED_NETWORKS = (ipaddress.ip_network("192.88.99.0/24"),)


# --------------------------------------------------------------------------
# SSRF
# --------------------------------------------------------------------------


def system_resolver(host: str, port: int = 0) -> list[str]:
    """Resolve `host` to every IP the OS would connect to. Injectable so tests
    never touch DNS."""
    try:
        infos = socket.getaddrinfo(host, port or None, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError, OSError) as exc:
        raise ResolutionError(f"cannot resolve {host!r}: {exc}") from exc
    return sorted({info[4][0] for info in infos})


class ResolutionError(Exception):
    """DNS failed. Distinct from "resolved to a blocked address"."""


class BlockedURL(Exception):
    """The SSRF policy refused this URL. Carries the human-readable reason."""


@dataclass(frozen=True)
class SSRFPolicy:
    """Which URLs the crawler is permitted to request.

    **Why resolution-time checking and not a regex on the string.** Every
    string-based blocklist has been bypassed, repeatedly and in public, by:
    decimal and octal IPv4 (`http://2130706433/`, `http://0177.0.0.1/`),
    IPv6-mapped IPv4 (`http://[::ffff:127.0.0.1]/`), a DNS name that simply
    resolves to a private address (`localtest.me` → 127.0.0.1 — no attacker
    infrastructure required), and DNS rebinding, where the name resolves to a
    public address when validated and a private one when connected. So the check
    here is on the **resolved addresses**, not on the text, and it runs again on
    **every redirect hop** — a 302 from a public host to
    `http://169.254.169.254/` is the single most common way a crawler is turned
    into a credential-exfiltration tool, and it is the test this module exists
    to pass.

    **The residual hole, stated plainly.** Validating the address and then
    handing the *hostname* to httpx leaves a TOCTOU window: a rebinding
    attacker can answer the validation query with a public IP and the connect
    query with a private one. Closing it entirely means pinning the connection
    to the validated IP (connect by address, `Host:` header by name), which
    breaks TLS SNI/certificate validation unless the transport is rebuilt. The
    trade taken here is: block at resolution time (defeats every non-rebinding
    variant, which is essentially all of them in practice), keep the window
    narrow, and document it rather than imply a guarantee that is not delivered.
    Deployments that need the stronger property should run the crawler behind an
    egress proxy with an allowlist — which is the control that actually holds.

    **Defaults block.** A private deployment may legitimately want to crawl
    `http://wiki.internal:8080/`, so the policy is an injectable object rather
    than a hard-coded `if` — but it must be turned off deliberately, by
    constructing `SSRFPolicy(allow_private=True)` or naming the host in
    `allow_hosts`. Nothing in this package constructs a permissive policy.
    """

    #: Master switch. True disables every address-range check below.
    allow_private: bool = False
    #: Hosts exempt from the address check (exact, lowercased). The escape hatch
    #: for one internal wiki without opening the whole RFC 1918 space.
    allow_hosts: frozenset[str] = frozenset()
    #: Hosts refused regardless of the address they resolve to.
    deny_hosts: frozenset[str] = frozenset()
    #: Schemes permitted. `file:`, `gopher:` and `ftp:` are what turn an SSRF
    #: into a local file read.
    allowed_schemes: tuple[str, ...] = ("http", "https")
    #: `https://user:pass@host/` — refused, because credentials in a crawled URL
    #: are almost always a copy-pasted secret and never something we should
    #: replay to a third party we were merely linked to.
    allow_credentials: bool = False
    #: Ports permitted. Empty means "any". Restricting to web ports blocks the
    #: SSRF-to-Redis/Memcached/SMTP pivot outright.
    allowed_ports: frozenset[int] = frozenset()
    #: Ports always refused even when `allowed_ports` is empty — the classic
    #: pivot targets.
    denied_ports: frozenset[int] = frozenset({
        22, 23, 25, 465, 587, 3306, 5432, 6379, 9200, 11211, 27017,
    })
    #: How addresses are looked up. Injected for tests; also the seam for an
    #: allowlisting resolver.
    resolver: Callable[[str, int], list[str]] = system_resolver

    # ---------------------------------------------------------------- checks
    def check(self, url: str) -> list[str]:
        """Validate `url`; return the resolved IPs it is allowed to reach.

        Raises `BlockedURL` with a reason, or `ResolutionError` when DNS itself
        fails (which the fetcher classifies as retryable — a nameserver blip is
        not a policy violation).
        """
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme not in self.allowed_schemes:
            raise BlockedURL(f"scheme {scheme or '(none)'!r} is not allowed")
        if "@" in parts.netloc and not self.allow_credentials:
            raise BlockedURL("credentials in URL are not allowed")

        host = host_of(url)
        if not host:
            raise BlockedURL("URL has no host")
        if host in self.deny_hosts:
            raise BlockedURL(f"host {host!r} is denied by policy")

        port = self._port(parts, scheme)
        if port in self.denied_ports:
            raise BlockedURL(f"port {port} is denied by policy")
        if self.allowed_ports and port not in self.allowed_ports:
            raise BlockedURL(f"port {port} is not in the allowed set")

        if self.allow_private or host in self.allow_hosts:
            return []

        literal = self._as_ip(host)
        addresses = [str(literal)] if literal else self.resolver(host, port)
        if not addresses:
            raise ResolutionError(f"{host!r} resolved to no addresses")
        for address in addresses:
            reason = self.classify(address)
            if reason:
                raise BlockedURL(f"{host} resolves to {address} ({reason})")
        return addresses

    def is_allowed(self, url: str) -> bool:
        """Boolean form of `check`, for callers that only want a filter."""
        try:
            self.check(url)
        except (BlockedURL, ResolutionError):
            return False
        return True

    @staticmethod
    def classify(address: str) -> str:
        """Name the reason an address is off-limits, or `""` if it is fine.

        Covers, via `ipaddress` rather than by hand: 127.0.0.0/8 and ::1
        (loopback), 10/8 + 172.16/12 + 192.168/16 + fc00::/7 (private),
        169.254/16 + fe80::/10 (link-local — this is where 169.254.169.254, the
        cloud metadata endpoint, lives), 224/4 + ff00::/8 (multicast),
        0.0.0.0/8, 240/4 and the rest of the reserved space, plus IPv4-mapped
        IPv6 (`::ffff:127.0.0.1`), which is unwrapped first so it cannot be used
        to smuggle a v4 loopback past a v6 check.
        """
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            return "not a valid IP address"
        if isinstance(ip, ipaddress.IPv6Address):
            if ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            elif getattr(ip, "sixtofour", None):
                ip = ip.sixtofour
        if ip.is_loopback:
            return "loopback"
        if ip.is_link_local:
            return "link-local / cloud metadata"
        if ip.is_private:
            return "private range"
        if ip.is_multicast:
            return "multicast"
        if ip.is_reserved or ip.is_unspecified:
            return "reserved"
        if any(ip in network for network in EXTRA_BLOCKED_NETWORKS):
            return "special-purpose range"
        if not ip.is_global:
            # The backstop. `is_private` misses RFC 6598 carrier-grade NAT
            # (100.64.0.0/10) — a range an ISP-hosted deployment really can
            # reach other subscribers' equipment through — and will miss
            # whatever IANA reserves next. Anything the stdlib does not consider
            # globally routable has no business being crawled.
            return "not globally routable"
        return ""

    @staticmethod
    def _as_ip(host: str) -> ipaddress._BaseAddress | None:
        """Parse a host that is already an IP literal (`[::1]` included), so a
        literal is never handed to the resolver."""
        candidate = host[1:-1] if host.startswith("[") and host.endswith("]") else host
        try:
            return ipaddress.ip_address(candidate)
        except ValueError:
            return None

    @staticmethod
    def _port(parts, scheme: str) -> int:
        try:
            port = parts.port
        except ValueError:                       # malformed port in the netloc
            raise BlockedURL("malformed port in URL") from None
        return port or (443 if scheme == "https" else 80)


# --------------------------------------------------------------------------
# Politeness
# --------------------------------------------------------------------------


class HostRateLimiter:
    """Minimum gap between requests to the same host, safe across threads.

    The slot is *reserved* under the lock and the waiting happens outside it:
    holding a lock across a `sleep` would serialise the whole fleet onto one
    host's delay. Each caller therefore learns its own start time immediately
    and N concurrent workers on one host queue up at `delay` intervals rather
    than all sleeping the same amount and then firing together.

    State is per-instance and per-process. Two worker *processes* will each keep
    their own schedule and the host sees double the intended rate — the honest
    fix is a shared token bucket in the database, which is more machinery than a
    politeness delay warrants; run one crawl process per host instead.
    """

    def __init__(self, min_delay: float = 0.0,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 max_delay: float = 60.0):
        self.min_delay = max(0.0, min_delay)
        self.max_delay = max_delay
        self.clock = clock
        self.sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed: dict[str, float] = {}
        self._delays: dict[str, float] = {}

    def set_delay(self, host: str, seconds: float) -> None:
        """Override the gap for one host — how a robots.txt `Crawl-delay`
        reaches the limiter without the fetcher having to know about robots."""
        with self._lock:
            self._delays[host.lower()] = min(max(0.0, seconds), self.max_delay)

    def delay_for(self, host: str) -> float:
        with self._lock:
            return self._delays.get(host.lower(), self.min_delay)

    def penalise(self, host: str, seconds: float) -> None:
        """Push a host's next allowed request out — how `Retry-After` is
        honoured without blocking the worker that received the 429."""
        if seconds <= 0:
            return
        host = host.lower()
        with self._lock:
            target = self.clock() + min(seconds, self.max_delay * 10)
            self._next_allowed[host] = max(self._next_allowed.get(host, 0.0), target)

    def acquire(self, host: str) -> float:
        """Block until this host may be hit again. Returns the seconds waited."""
        host = host.lower()
        with self._lock:
            now = self.clock()
            delay = self._delays.get(host, self.min_delay)
            earliest = self._next_allowed.get(host, 0.0)
            start = max(now, earliest)
            self._next_allowed[host] = start + delay
        wait = start - now
        if wait > 0:
            self.sleep(wait)
        return max(0.0, wait)


# --------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------


@dataclass
class FetchResult:
    """One completed (or refused) fetch attempt.

    `error` non-empty means nothing was retrieved; `retryable` then tells
    `CrawlQueue.fail()` whether to back off or retire. `not_modified` is the
    third state — a successful, deliberate no-op — and is not an error.
    """

    url: str = ""
    #: Where the response actually came from, after redirects.
    final_url: str = ""
    status: int = 0
    headers: dict = field(default_factory=dict)
    body: bytes = b""
    content_type: str = ""
    etag: str = ""
    last_modified: str = ""
    error: str = ""
    retryable: bool = False
    not_modified: bool = False
    elapsed_ms: int = 0
    # --- additive, beyond the interface the worker pool codes against ---
    #: Seconds the server asked us to wait (429/503 `Retry-After`), 0 when absent.
    retry_after: float = 0.0
    #: Every URL in the redirect chain, `url` first and `final_url` last.
    redirects: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.error and 200 <= self.status < 300

    def __len__(self) -> int:
        return len(self.body)


# --------------------------------------------------------------------------
# Fetcher
# --------------------------------------------------------------------------


class Fetcher:
    """Fetch one URL, safely.

    Collaborators in, no globals out:

      * `client` — an `httpx.Client`. Passing one is how the tests use
        `httpx.MockTransport`; omitting it builds a pooled client this object
        owns and closes.
      * `policy` — the `SSRFPolicy`. Defaults to the blocking one.
      * `rate_limiter` — `HostRateLimiter`, or any object with the same
        `acquire`/`set_delay`/`penalise` surface.
      * `clock`/`sleep` — time, injected so politeness and elapsed timings are
        testable without waiting.

    Not thread-safe to *reconfigure*, but safe to *use* from several threads:
    `httpx.Client` is, and the rate limiter locks its own state.
    """

    def __init__(self, client: httpx.Client | None = None, *,
                 policy: SSRFPolicy | None = None,
                 rate_limiter: HostRateLimiter | None = None,
                 user_agent: str = DEFAULT_USER_AGENT,
                 timeout: float = 20.0,
                 connect_timeout: float | None = None,
                 max_redirects: int = 5,
                 max_bytes: int = 10 * 1024 * 1024,
                 content_types: Iterable[str] = DEFAULT_CONTENT_TYPES,
                 content_type_prefixes: Iterable[str] = DEFAULT_CONTENT_TYPE_PREFIXES,
                 accept_unknown_content_type: bool = True,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 hop_predicate: Callable[[str], bool] | None = None):
        self.policy = policy or SSRFPolicy()
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_redirects = max(0, max_redirects)
        self.max_bytes = max_bytes
        self.content_types = frozenset(content_types)
        self.content_type_prefixes = tuple(content_type_prefixes)
        #: A response with no Content-Type at all is accepted by default: plenty
        #: of static file servers omit it, and refusing them would silently lose
        #: real pages. Set False for a stricter crawl.
        self.accept_unknown_content_type = accept_unknown_content_type
        self.clock = clock
        self.sleep = sleep
        #: Extra per-hop gate — the crawler passes its same-site check here so a
        #: redirect off the site is refused at hop time, not after the download.
        self.hop_predicate = hop_predicate
        self.rate_limiter = rate_limiter or HostRateLimiter(clock=clock, sleep=sleep)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            follow_redirects=False,          # we follow them ourselves, see fetch()
            timeout=httpx.Timeout(timeout, connect=connect_timeout or min(timeout, 10.0)),
            headers={"User-Agent": user_agent},
        )

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Fetcher:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------------------------------------------------------- fetch
    def fetch(self, url: str, *, etag: str = "", last_modified: str = "") -> FetchResult:
        """GET `url`, following redirects by hand and validating every hop.

        Redirects are followed manually (`follow_redirects=False` on the client)
        for one reason: httpx's own redirect handling would connect to the
        redirect target before we could inspect it, which is precisely the
        SSRF hole this module exists to close. Every hop goes back through
        `policy.check()` and `hop_predicate`.

        `etag`/`last_modified` come from the previous crawl of this URL and
        become `If-None-Match` / `If-Modified-Since`. A 304 returns
        `not_modified=True` with an empty body — the cheapest possible answer to
        "has this page changed?", and the reason an incremental re-crawl of a
        large site costs a fraction of the first one.

        Never raises. Every failure is a `FetchResult` with `error` set and
        `retryable` classified, because a crawl of 100,000 URLs will meet every
        network failure there is and none of them should end the job.
        """
        started = self.clock()
        result = FetchResult(url=url, final_url=url, redirects=[url])
        current = url

        for hop in range(self.max_redirects + 1):
            try:
                self.policy.check(current)
            except BlockedURL as exc:
                return self._finish(result, started, error=f"blocked: {exc}",
                                    retryable=False, final_url=current)
            except ResolutionError as exc:
                # DNS failure is transient (nameserver blip, cold cache); a
                # policy violation is not. Only the former retries.
                return self._finish(result, started, error=f"dns: {exc}",
                                    retryable=True, final_url=current)
            if self.hop_predicate is not None and not self.hop_predicate(current):
                return self._finish(result, started,
                                    error=f"redirect target out of scope: {current}",
                                    retryable=False, final_url=current)

            host = host_of(current)
            self.rate_limiter.acquire(host)

            try:
                outcome = self._request(current, etag if hop == 0 else "",
                                        last_modified if hop == 0 else "")
            except httpx.TimeoutException as exc:
                return self._finish(result, started, error=f"timeout: {exc}",
                                    retryable=True, final_url=current)
            except httpx.TooManyRedirects as exc:                # pragma: no cover
                return self._finish(result, started, error=str(exc),
                                    retryable=False, final_url=current)
            except (httpx.TransportError, httpx.HTTPError) as exc:
                return self._finish(result, started, error=f"connection: {exc}",
                                    retryable=True, final_url=current)

            outcome.url = url
            outcome.redirects = result.redirects
            if outcome.status in REDIRECT_STATUSES:
                location = (outcome.headers.get("location") or "").strip()
                if not location:
                    return self._finish(outcome, started, final_url=current,
                                        error=f"{outcome.status} with no Location header",
                                        retryable=False)
                if hop >= self.max_redirects:
                    return self._finish(outcome, started, final_url=current,
                                        error=f"too many redirects (> {self.max_redirects})",
                                        retryable=False)
                current = urljoin(current, location)
                outcome.redirects.append(current)
                result = outcome
                continue

            if outcome.status == 429 or outcome.status == 503:
                retry_after = _parse_retry_after(outcome.headers.get("retry-after", ""),
                                                 self._wall_clock_now())
                outcome.retry_after = retry_after
                self.rate_limiter.penalise(host_of(current), retry_after)

            return self._finish(outcome, started, final_url=current)

        # Unreachable: the loop either returns or `continue`s at most
        # max_redirects times.
        return self._finish(result, started, error="redirect loop", retryable=False)

    # ------------------------------------------------------------- internals
    def _request(self, url: str, etag: str, last_modified: str) -> FetchResult:
        """One HTTP round trip, streamed so the body can be abandoned."""
        headers = {"User-Agent": self.user_agent,
                   "Accept-Encoding": "gzip, deflate"}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified

        with self._client.stream("GET", url, headers=headers,
                                 follow_redirects=False) as response:
            head = {k.lower(): v for k, v in response.headers.items()}
            result = FetchResult(
                url=url, final_url=str(response.url), status=response.status_code,
                headers=head, content_type=_mime(head.get("content-type", "")),
                etag=head.get("etag", ""), last_modified=head.get("last-modified", ""),
            )
            if response.status_code == 304:
                result.not_modified = True
                return result
            if response.status_code in REDIRECT_STATUSES:
                # No body worth reading, and reading it would cost a download on
                # a hop we are about to leave anyway.
                return result

            gate = self._content_type_error(result.content_type)
            if gate:
                result.error, result.retryable = gate, False
                return result

            declared = _int_or_none(head.get("content-length"))
            if declared is not None and declared > self.max_bytes:
                result.error = (f"declared size {declared} exceeds max_bytes "
                                f"{self.max_bytes}")
                result.retryable = False
                return result

            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > self.max_bytes:
                    # Leaving the `with` block closes the connection and stops
                    # the transfer: the remaining gigabytes are never read.
                    result.error = f"response exceeded max_bytes {self.max_bytes}"
                    result.retryable = False
                    result.body = b""
                    return result
                chunks.append(chunk)
            result.body = b"".join(chunks)
        return self._classify(result)

    def _classify(self, result: FetchResult) -> FetchResult:
        """Turn a status code into `error` + `retryable`.

        The split is "will asking again plausibly give a different answer?".
        429 and 5xx: yes — the server is overloaded or restarting. 404, 410,
        401, 403: no — retrying spends the site's bandwidth to be told the same
        thing, and on 403 it is how a crawler gets its IP banned.
        """
        status = result.status
        if 200 <= status < 300:
            return result
        result.retryable = status in RETRYABLE_STATUSES or status >= 500
        result.error = f"HTTP {status}"
        return result

    def _content_type_error(self, mime: str) -> str:
        if not mime:
            return "" if self.accept_unknown_content_type else "missing Content-Type"
        if mime in self.content_types:
            return ""
        if mime.startswith(self.content_type_prefixes):
            return ""
        return f"unsupported content type {mime!r}"

    def _finish(self, result: FetchResult, started: float, *,
                error: str = "", retryable: bool | None = None,
                final_url: str = "") -> FetchResult:
        if error:
            result.error = error
            result.body = b""
        if retryable is not None:
            result.retryable = retryable
        if final_url:
            result.final_url = final_url
        result.elapsed_ms = int(max(0.0, self.clock() - started) * 1000)
        if result.error:
            log.debug("fetch %s failed: %s (retryable=%s)", result.url,
                      result.error, result.retryable)
        return result

    @staticmethod
    def _wall_clock_now() -> float:
        """`Retry-After` as an HTTP-date must be compared against wall time,
        not the monotonic clock used for elapsed measurements."""
        return time.time()


def _mime(content_type: str) -> str:
    """`text/html; charset=utf-8` → `text/html`."""
    return content_type.split(";", 1)[0].strip().lower()


def _int_or_none(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _parse_retry_after(value: str, now: float, cap: float = 3600.0) -> float:
    """`Retry-After` in either legal form: delta-seconds, or an HTTP-date.

    Returns seconds from now, clamped to `[0, cap]` — a server asking us to wait
    a week is asking us to leak a lease, and a date in the past means "now".
    """
    value = (value or "").strip()
    if not value:
        return 0.0
    if value.isdigit():
        return min(float(value), cap)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return 0.0
    if when is None:                                     # pragma: no cover
        return 0.0
    return max(0.0, min(when.timestamp() - now, cap))
