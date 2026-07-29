"""robots.txt: fetching, parsing, caching, and the fail-closed rule.

Honouring robots.txt is the difference between a crawler and an abuser. It is
also the thing an operator will judge this product by when they find CodeForge
in their access log, so the implementation is deliberately conservative: when
the rules cannot be established, we do not crawl.

Why not `urllib.robotparser`
----------------------------
The standard library's parser predates the two directives that matter most to a
crawler like this one. It ignores `Sitemap:` entirely (which is the *cheapest
possible* way to discover a site's real page list, and often the only way to
find pages nothing links to), its `crawl_delay`/`request_rate` support depends
on non-standard extensions, and — decisively — `RobotFileParser.read()` treats
*any* failure to fetch as either allow-all or deny-all depending on the status
code path it happens to take, with no way to distinguish "404, there are no
rules" from "the server is down". Those are opposite situations and this module
must treat them as such. It also has no notion of a cache TTL, so a naive
integration re-fetches robots.txt once per URL.

**The 5xx rule: unavailable means deny.** RFC 9309 §2.3.1 is explicit — when
robots.txt is *unreachable* (5xx, timeout, connection failure) a crawler "MUST
assume complete disallow", where an "unavailable" status (404/410) means there
are no restrictions. The asymmetry is right, and it is not merely legalistic:
a 404 is a definite statement that the site publishes no rules, while a 503 is
the site telling us it is having a bad day. Crawling a struggling server at
full speed because we could not read its rules is the exact behaviour that gets
a bot IP-banned, and if the site *does* have a `Disallow: /admin` that we could
not read, we would be walking straight into it. The cost of the rule is that a
site with a flaky robots.txt endpoint crawls nothing until it recovers — which
`RobotsCache` limits to `error_ttl` seconds (short by default) so the next
attempt comes soon, rather than caching the denial for the full hour.

**When `respect_robots` is off**, robots.txt is still fetched — the `Sitemap:`
lines are worth having regardless, and they are the main reason `seed()` finds
anything on a site whose homepage links to a JavaScript nav. Only the
allow/deny gate is bypassed; see `RobotsGate`.

Group selection follows RFC 9309: the most specific matching `User-agent` wins
(exact product-token match beats `*`), records for the same agent are merged,
and a group with no matching agent is ignored entirely. Path matching supports
the two de-facto wildcards every major crawler implements — `*` for any run of
characters and `$` for end-of-path — with longest-match precedence and
`Allow` winning an exact-length tie, which is Google's documented behaviour and
what site owners write their rules against.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit

from codeforge.crawl.fetcher import FetchResult

log = logging.getLogger("codeforge.crawl.robots")

__all__ = ["ROBOTS_PATH", "RobotsCache", "RobotsGate", "RobotsRules", "Rule",
           "parse_robots"]

ROBOTS_PATH = "/robots.txt"

#: A robots.txt larger than this is not a robots.txt. Google truncates at
#: 500 KiB and so do we; parsing an unbounded file handed to us by the site we
#: are about to crawl is an obvious denial of service.
MAX_ROBOTS_BYTES = 512 * 1024


@dataclass(frozen=True)
class Rule:
    """One `Allow:` / `Disallow:` line, pre-compiled.

    `length` is the *source* pattern length, which is what the longest-match
    rule is defined over — not the compiled regex's length, which would make
    `/*.php` beat `/private/` for no defensible reason.
    """

    allow: bool
    pattern: str
    regex: re.Pattern[str]

    @property
    def length(self) -> int:
        return len(self.pattern)

    def matches(self, path: str) -> bool:
        return self.regex.match(path) is not None


@dataclass
class RobotsRules:
    """The parsed rules that apply to *one* user-agent on one host."""

    rules: list[Rule] = field(default_factory=list)
    crawl_delay: float = 0.0
    sitemaps: list[str] = field(default_factory=list)
    #: Set when the file could not be read and the deny-all default is in force.
    unavailable: bool = False
    #: True when robots.txt 404'd — no rules exist, everything is allowed.
    absent: bool = False
    #: Verbatim reason, for job logs.
    note: str = ""

    def allows(self, path: str) -> bool:
        """Longest-match wins; `Allow` breaks a tie.

        An empty rule set allows everything, which is correct for both "the file
        had no rules for us" and "the file does not exist".
        """
        if self.unavailable:
            return False
        best: Rule | None = None
        for rule in self.rules:
            if not rule.matches(path):
                continue
            if best is None or rule.length > best.length:
                best = rule
            elif rule.length == best.length and rule.allow:
                best = rule
        return True if best is None else best.allow


def _compile(pattern: str) -> re.Pattern[str]:
    """Robots path pattern → regex.

    Only `*` and `$` are special; every other regex metacharacter in the path is
    escaped, so a site with a literal `(` or `+` in a URL is matched literally
    rather than turning its robots.txt into a regex injection against us.
    """
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    compiled = "".join(".*" if ch == "*" else re.escape(ch) for ch in body)
    return re.compile("^" + compiled + ("$" if anchored else ""))


def _percent_normalise(pattern: str) -> str:
    """Robots patterns are compared against the raw request path, so the only
    normalization safe here is uppercasing escape hex."""
    return re.sub(r"%([0-9a-fA-F]{2})", lambda m: "%" + m.group(1).upper(), pattern)


def parse_robots(text: str, user_agent: str = "*") -> RobotsRules:
    """Parse robots.txt for `user_agent`.

    Implements RFC 9309 group selection: lines are grouped by consecutive
    `User-agent:` records, the group whose agent token is the longest
    case-insensitive substring match of our agent wins, `*` is the fallback, and
    a file with neither leaves us unrestricted. `Sitemap:` is host-level (it
    applies outside any group) and is collected from anywhere in the file, which
    is what every real robots.txt assumes.

    Malformed lines are skipped, not fatal: robots.txt files in the wild contain
    HTML error pages, BOMs, smart quotes and directives from three different
    proposals. Refusing to parse one would mean refusing to crawl the site.
    """
    agent = user_agent.lower()
    # agent token -> (rules, crawl_delay)
    groups: dict[str, RobotsRules] = {}
    sitemaps: list[str] = []
    current: list[str] = []
    # A `User-agent:` line directly after a rule line starts a *new* group; one
    # after another `User-agent:` line extends the current group's agent list.
    starting_group = True

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip().lstrip("﻿")
        if not line or ":" not in line:
            continue
        field_name, _, value = line.partition(":")
        field_name = field_name.strip().lower()
        value = value.strip()

        if field_name in ("user-agent", "useragent"):
            if not starting_group:
                current = []
                starting_group = True
            if value:
                current.append(value.lower())
                groups.setdefault(value.lower(), RobotsRules())
            continue

        if field_name == "sitemap":
            if value:
                sitemaps.append(value)
            continue

        if not current:
            continue                      # a rule before any User-agent: ignore
        starting_group = False

        if field_name in ("allow", "disallow"):
            # `Disallow:` with an empty value means "nothing is disallowed" and
            # is a no-op, not a rule matching every path.
            if field_name == "disallow" and not value:
                continue
            pattern = _percent_normalise(value or "/")
            rule = Rule(allow=(field_name == "allow"), pattern=pattern,
                        regex=_compile(pattern))
            for token in current:
                groups[token].rules.append(rule)
        elif field_name == "crawl-delay":
            try:
                delay = float(value)
            except ValueError:
                continue
            for token in current:
                groups[token].crawl_delay = max(groups[token].crawl_delay, delay)

    chosen = _select_group(groups, agent)
    chosen.sitemaps = sitemaps
    return chosen


def _select_group(groups: dict[str, RobotsRules], agent: str) -> RobotsRules:
    """Most specific matching agent token wins; `*` is the fallback."""
    best_token, best_len = "", -1
    for token in groups:
        if token == "*":
            continue
        # RFC 9309: match on the product token as a prefix/substring of our
        # full User-Agent string, case-insensitively.
        if token in agent and len(token) > best_len:
            best_token, best_len = token, len(token)
    if best_token:
        return groups[best_token]
    if "*" in groups:
        return groups["*"]
    return RobotsRules()


class RobotsCache:
    """Per-host robots.txt, fetched once and cached with a TTL.

    Collaborators injected: the `fetch` callable (normally `Fetcher.fetch`, a
    fake in tests), a clock, and the TTLs. No module-level cache — two crawls
    with different SSRF policies must not share one, and a process-global
    dictionary keyed by host is a memory leak in a long-lived server.

    Thread-safety: the dict is only ever replaced wholesale per key, and Python
    dict item assignment is atomic under the GIL, so concurrent workers may
    duplicate a robots.txt *fetch* on a cold cache but can never observe a
    half-written entry. Locking to save one duplicate HTTP request per host per
    hour is not worth the contention.
    """

    def __init__(self, fetch: Callable[..., FetchResult], *,
                 user_agent: str = "*", ttl: float = 3600.0,
                 error_ttl: float = 60.0,
                 clock: Callable[[], float] = time.time,
                 max_bytes: int = MAX_ROBOTS_BYTES):
        self.fetch = fetch
        self.user_agent = user_agent
        self.ttl = ttl
        #: Deliberately much shorter than `ttl`: a deny caused by a 5xx should
        #: be re-tested soon, or one blip costs an hour of crawling.
        self.error_ttl = error_ttl
        self.clock = clock
        self.max_bytes = max_bytes
        self._cache: dict[str, tuple[float, RobotsRules]] = {}

    def robots_url(self, url: str) -> str:
        parts = urlsplit(url)
        return urlunsplit((parts.scheme, parts.netloc, ROBOTS_PATH, "", ""))

    def _key(self, url: str) -> str:
        parts = urlsplit(url)
        return f"{parts.scheme.lower()}://{parts.netloc.lower()}"

    def get(self, url: str) -> RobotsRules:
        """The rules governing `url`'s host, fetching them if the cache is cold
        or stale."""
        key = self._key(url)
        entry = self._cache.get(key)
        now = self.clock()
        if entry and entry[0] > now:
            return entry[1]
        rules = self._load(self.robots_url(url))
        ttl = self.error_ttl if rules.unavailable else self.ttl
        self._cache[key] = (now + ttl, rules)
        return rules

    def _load(self, robots_url: str) -> RobotsRules:
        try:
            result = self.fetch(robots_url)
        except Exception as exc:                          # noqa: BLE001
            # A fetcher that raises rather than returning an error result is a
            # bug, but "the crawl dies" is the wrong response to it.
            log.warning("robots fetch raised for %s: %s", robots_url, exc)
            return RobotsRules(unavailable=True, note=f"fetch error: {exc}")

        if result.error and not result.status:
            return RobotsRules(unavailable=True,
                               note=f"unreachable: {result.error}")
        status = result.status
        if status in (401, 403):
            # An authenticated robots.txt means the whole site is behind a wall
            # we were not invited through. RFC 9309 treats this as full disallow.
            return RobotsRules(unavailable=True, note=f"HTTP {status}")
        if status >= 500 or (result.error and result.retryable):
            return RobotsRules(unavailable=True, note=f"HTTP {status or '?'}")
        if status >= 400:
            return RobotsRules(absent=True, note=f"HTTP {status} (no rules)")
        if result.error:
            # e.g. robots.txt served as an unsupported content type. Nothing to
            # parse, but the server answered: treat as absent, not unavailable.
            return RobotsRules(absent=True, note=result.error)

        body = result.body[:self.max_bytes]
        text = body.decode("utf-8", errors="replace")
        rules = parse_robots(text, self.user_agent)
        if len(result.body) > self.max_bytes:
            rules.note = f"truncated at {self.max_bytes} bytes"
        return rules

    # ------------------------------------------------------------ shortcuts
    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        return self.get(url).allows(path)

    def crawl_delay(self, url: str) -> float:
        return self.get(url).crawl_delay

    def sitemaps(self, url: str) -> list[str]:
        return list(self.get(url).sitemaps)

    def invalidate(self, url: str = "") -> None:
        if url:
            self._cache.pop(self._key(url), None)
        else:
            self._cache.clear()


class RobotsGate:
    """The crawler's view of robots: "may I fetch this?" plus "how slowly?".

    Wraps a `RobotsCache` and folds in `CrawlConfig.respect_robots`. When that
    is False the *gate* opens but the *fetch* still happens, so `sitemaps()`
    keeps working — see the module docstring. It also pushes any `Crawl-delay`
    into the fetcher's rate limiter, which is the only place that can act on it,
    and remembers which hosts it has already configured so the push happens once
    per host rather than once per URL.
    """

    def __init__(self, cache: RobotsCache, *, respect: bool = True,
                 rate_limiter=None, min_delay: float = 0.0,
                 max_crawl_delay: float = 30.0):
        self.cache = cache
        self.respect = respect
        self.rate_limiter = rate_limiter
        self.min_delay = min_delay
        #: A site asking for a 900-second delay is asking us not to crawl it at
        #: all; capping keeps one hostile value from wedging a worker for the
        #: rest of the job. Beyond the cap the honest reading is "skip the site".
        self.max_crawl_delay = max_crawl_delay
        self._configured: set[str] = set()

    def allowed(self, url: str) -> bool:
        rules = self.prime(url)
        if not self.respect:
            return True
        parts = urlsplit(url)
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        return rules.allows(path)

    def prime(self, url: str) -> RobotsRules:
        """Load the rules and, the first time we see a host, apply its
        `Crawl-delay` to the rate limiter."""
        rules = self.cache.get(url)
        host = urlsplit(url).netloc.lower()
        if self.rate_limiter is not None and host not in self._configured:
            self._configured.add(host)
            delay = max(self.min_delay, min(rules.crawl_delay, self.max_crawl_delay))
            if delay > 0:
                self.rate_limiter.set_delay(host.split(":")[0], delay)
        return rules

    def sitemaps(self, url: str) -> list[str]:
        return list(self.prime(url).sitemaps)
