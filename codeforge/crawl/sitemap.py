"""Sitemap discovery and parsing — the cheap way to find a site's real pages.

A link crawl finds what the navigation happens to link to. A sitemap is what the
site *says* it publishes, which is a strictly better starting frontier: it
includes pages nothing links to, it comes with `<lastmod>` (so a re-crawl can
skip everything that has not changed), and reading one 200 KB XML file replaces
hundreds of HTML fetches. Seeding from it is the single largest speed
improvement available to this crawler, which is why `Crawler.seed()` always
tries.

It is also an attacker-controlled recursive data structure fetched from a host
we do not trust, so every dimension is bounded:

  * **Recursion depth** (`max_depth`) — a `<sitemapindex>` may point at other
    sitemapindexes. Real sites nest one level; the spec permits arbitrary depth.
    Without a bound, `a.xml` → `b.xml` → `a.xml` is an infinite crawl in a single
    seed call, and it costs the attacker two files.
  * **Documents fetched** (`max_documents`) — a single index legally lists
    50,000 sitemaps. Following all of them before the crawl has fetched one page
    is a denial of service against ourselves.
  * **URLs collected** (`max_urls`) — the frontier is bounded by
    `CrawlConfig.max_pages` anyway, but collecting ten million strings into a
    list to then throw all but a thousand away is its own outage.
  * **Bytes** — delegated to `Fetcher.max_bytes`, plus a decompressed-size cap
    here, because a gzip bomb is 4 KB on the wire and 4 GB in memory.
  * **Already-seen documents** — visited sitemap URLs are tracked, so a cycle
    terminates on the first repeat rather than on the depth bound.

Truncation is always *reported* (`SitemapResult.truncated` plus a note) and never
silent: a seed that quietly stops at 1,000 of 40,000 URLs looks identical to a
site with 1,000 pages, and the operator has no way to tell.

XML parsing uses `xml.etree.ElementTree`. It does not expand external entities
and raises on undefined ones, so the classic billion-laughs / XXE file-read
payloads fail closed rather than being resolved — but it is a non-validating
parser, so the defence is "no entity resolution", not "hardened against every
XML attack". `defusedxml` would be the belt-and-braces answer and is a
dependency this project has decided not to take; the bounded-size input above is
what keeps that decision safe.

Namespaces are ignored rather than matched. Sitemaps in the wild declare the
0.84, 0.9 and Google-extension namespaces, sometimes several at once, sometimes
none, and sometimes with a typo in the URI. Matching on the local tag name
parses all of them; the cost is that a document that happens to use `<url>` in
an unrelated namespace is misread, which no real feed does.
"""

from __future__ import annotations

import gzip
import logging
import re
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit, urlunsplit
from xml.etree import ElementTree

from codeforge.crawl.fetcher import FetchResult

log = logging.getLogger("codeforge.crawl.sitemap")

__all__ = ["DEFAULT_SITEMAP_PATHS", "SitemapEntry", "SitemapFetcher",
           "SitemapResult", "parse_lastmod", "parse_sitemap"]

#: Tried when robots.txt names no sitemap. `/sitemap.xml` is the convention;
#: the others are what the three most common CMSs emit.
DEFAULT_SITEMAP_PATHS = ("/sitemap.xml", "/sitemap_index.xml", "/sitemap-index.xml")

#: Ceiling on a decompressed sitemap. The spec's own limit is 50 MB
#: uncompressed; anything beyond that is a bomb, not a feed.
MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024

_GZIP_MAGIC = b"\x1f\x8b"


@dataclass(frozen=True)
class SitemapEntry:
    """One `<url>` record. Only the fields the crawler acts on are kept."""

    loc: str
    #: `<lastmod>` as epoch seconds, or None when absent/unparseable. Feeds the
    #: incremental crawl: an entry older than the last successful sync can be
    #: enqueued at low priority or skipped entirely.
    lastmod: float | None = None
    changefreq: str = ""
    priority: float | None = None


@dataclass
class SitemapResult:
    """Everything one `collect()` produced, including what it gave up on."""

    entries: list[SitemapEntry] = field(default_factory=list)
    #: Sitemap documents actually fetched, in order.
    documents: list[str] = field(default_factory=list)
    #: True when a bound was hit — the entry list is a prefix, not the whole set.
    truncated: bool = False
    #: Human-readable reasons, for the job log.
    notes: list[str] = field(default_factory=list)

    @property
    def urls(self) -> list[str]:
        return [entry.loc for entry in self.entries]

    def note(self, message: str) -> None:
        log.info("sitemap: %s", message)
        self.notes.append(message)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def _local(tag: str) -> str:
    """`{http://www.sitemaps.org/schemas/sitemap/0.9}url` → `url`."""
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _text(element: ElementTree.Element, name: str) -> str:
    for child in element:
        if _local(child.tag) == name:
            return (child.text or "").strip()
    return ""


#: W3C datetime, the only format the sitemap spec permits — but sites emit
#: RFC 822 dates, bare years, and dates with a space instead of the `T`.
_LASTMOD_FORMATS = ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S",
                    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y-%m", "%Y")


def parse_lastmod(value: str) -> float | None:
    """`<lastmod>` → epoch seconds, or None.

    Returns None rather than guessing when the string is unusable: a wrong
    timestamp makes an incremental crawl skip a page that *did* change, which is
    a silent data-loss bug. None simply means "no opinion, fetch it".
    """
    value = (value or "").strip()
    if not value:
        return None
    # `Z` and fractional seconds are legal but not accepted by every format
    # string; normalise both away first.
    cleaned = re.sub(r"\.\d+", "", value.replace("Z", "+0000"))
    cleaned = re.sub(r"([+-]\d{2}):(\d{2})$", r"\1\2", cleaned)
    for fmt in _LASTMOD_FORMATS:
        try:
            parsed = datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def parse_sitemap(data: bytes | str, base_url: str = "", *,
                  max_entries: int = 50_000) -> tuple[list[SitemapEntry], list[str]]:
    """Parse one sitemap document.

    Returns `(entries, child_sitemap_urls)` — exactly one of the two is
    populated for a well-formed document, since `<urlset>` and `<sitemapindex>`
    are alternatives. Both are returned so a malformed hybrid (which exists in
    the wild) still yields whatever it contained.

    Never raises: a sitemap that is actually an HTML 404 page, or is truncated
    mid-element, yields empty lists. A crawl must survive that.
    """
    if isinstance(data, bytes):
        text = _decompress(data).decode("utf-8", errors="replace")
    else:
        text = data
    text = text.lstrip("﻿ \t\r\n")
    if not text:
        return [], []

    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        log.debug("unparseable sitemap at %s: %s", base_url or "?", exc)
        return [], []

    entries: list[SitemapEntry] = []
    children: list[str] = []
    for element in root:
        name = _local(element.tag)
        if name == "sitemap":
            loc = _text(element, "loc")
            if loc:
                children.append(urljoin(base_url, loc) if base_url else loc)
        elif name == "url":
            loc = _text(element, "loc")
            if not loc:
                continue
            entries.append(SitemapEntry(
                loc=urljoin(base_url, loc) if base_url else loc,
                lastmod=parse_lastmod(_text(element, "lastmod")),
                changefreq=_text(element, "changefreq").lower(),
                priority=_float_or_none(_text(element, "priority")),
            ))
        if len(entries) >= max_entries or len(children) >= max_entries:
            break
    return entries, children


def _float_or_none(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _decompress(data: bytes) -> bytes:
    """Transparently gunzip.

    Sitemaps are commonly served as `.xml.gz`, and just as commonly served with
    a `.gz` URL but already decompressed by the transport's `Content-Encoding`
    handling — so the magic bytes, not the URL suffix or the header, decide.
    Decompression is bounded: a gzip bomb is a few kilobytes on the wire.
    """
    if not data.startswith(_GZIP_MAGIC):
        return data
    try:
        decompressor = zlib.decompressobj(wbits=zlib.MAX_WBITS | 16)
        out = decompressor.decompress(data, MAX_DECOMPRESSED_BYTES)
        if decompressor.unconsumed_tail:
            log.warning("sitemap gzip exceeded %s bytes; truncated",
                        MAX_DECOMPRESSED_BYTES)
        return out
    except (zlib.error, OSError, EOFError):
        try:                                   # last resort for odd members
            return gzip.decompress(data)
        except (OSError, EOFError, zlib.error):
            log.warning("sitemap looked gzipped but would not decompress")
            return b""


# --------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------


class SitemapFetcher:
    """Discover and walk a site's sitemaps, bounded in every dimension.

    `fetch` is injected (normally `Fetcher.fetch`), as is `url_filter` — the
    crawler passes its own same-site/include/exclude predicate so that a hostile
    sitemap listing 50,000 URLs on someone else's domain contributes nothing.
    Filtering here rather than after enqueueing matters: the bounds below are
    spent on *candidate* URLs, and without the filter an attacker could exhaust
    `max_urls` with junk and push the real pages out.
    """

    def __init__(self, fetch: Callable[..., FetchResult], *,
                 max_depth: int = 3, max_documents: int = 50,
                 max_urls: int = 50_000,
                 url_filter: Callable[[str], bool] | None = None):
        self.fetch = fetch
        self.max_depth = max(0, max_depth)
        self.max_documents = max(1, max_documents)
        self.max_urls = max(1, max_urls)
        self.url_filter = url_filter

    # ------------------------------------------------------------- discovery
    def candidates(self, root_url: str, robots_sitemaps: Iterable[str] = ()) -> list[str]:
        """Where to look, best source first.

        robots.txt `Sitemap:` lines are authoritative — the site told us. The
        conventional paths are a fallback guess, tried only for entries robots
        did not already name, and a 404 on them is completely normal.
        """
        seen: set[str] = set()
        found: list[str] = []
        for url in robots_sitemaps:
            url = (url or "").strip()
            if url and url not in seen:
                seen.add(url)
                found.append(url)
        parts = urlsplit(root_url)
        if parts.scheme and parts.netloc:
            for path in DEFAULT_SITEMAP_PATHS:
                url = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
                if url not in seen:
                    seen.add(url)
                    found.append(url)
        return found

    # --------------------------------------------------------------- walking
    def collect(self, seeds: Iterable[str], *, stop_on_first: bool = False) -> SitemapResult:
        """Breadth-first walk of `seeds` and every sitemap they index.

        Breadth-first, not depth-first, so that when `max_documents` runs out
        the URLs we did collect come from the *top* of the index — which is
        where sites put their most important sections — rather than from an
        arbitrary deep branch.

        `stop_on_first` is for discovery-by-guessing: once one of the
        conventional paths yields entries, the others are almost certainly the
        same document under another name and fetching them wastes requests.
        """
        result = SitemapResult()
        queue: list[tuple[str, int]] = [(url, 0) for url in seeds if url]
        visited: set[str] = set()

        while queue:
            url, depth = queue.pop(0)
            if url in visited:
                continue
            visited.add(url)
            if len(result.documents) >= self.max_documents:
                result.truncated = True
                result.note(f"stopped after {self.max_documents} sitemap documents")
                break

            document = self._load(url)
            if document is None:
                continue
            result.documents.append(url)
            # `max_urls + 1`, not `max_urls`: the parser's cap is a memory bound
            # and the walker's is the reported one. Passing the same number to
            # both makes a document that exactly fills the budget indistinguish-
            # able from one that overflows it, and `truncated` silently stays
            # False on a sitemap we did in fact cut short.
            entries, children = parse_sitemap(document, url,
                                              max_entries=self.max_urls + 1)

            added = 0
            for entry in entries:
                if len(result.entries) >= self.max_urls:
                    result.truncated = True
                    result.note(f"stopped after {self.max_urls} sitemap URLs")
                    queue.clear()
                    break
                if self.url_filter is not None and not self.url_filter(entry.loc):
                    continue
                result.entries.append(entry)
                added += 1

            if children:
                if depth >= self.max_depth:
                    result.truncated = True
                    result.note(f"sitemap index nesting stopped at depth {self.max_depth}"
                                f" ({url})")
                else:
                    for child in children:
                        if child not in visited:
                            queue.append((child, depth + 1))

            if stop_on_first and added:
                break

        return result

    def _load(self, url: str) -> bytes | None:
        try:
            result = self.fetch(url)
        except Exception as exc:                          # noqa: BLE001
            log.warning("sitemap fetch raised for %s: %s", url, exc)
            return None
        if result.error or not (200 <= result.status < 300):
            log.debug("sitemap %s: %s", url, result.error or f"HTTP {result.status}")
            return None
        return result.body or None

    # ------------------------------------------------------------ convenience
    def discover(self, root_url: str, robots_sitemaps: Iterable[str] = ()) -> SitemapResult:
        """`candidates()` + `collect()`, the call `Crawler.seed()` makes.

        Sitemaps named by robots.txt are walked in full; the guessed
        conventional paths stop at the first one that produces anything.
        """
        named = [url for url in robots_sitemaps if url]
        carried: list[str] = []
        if named:
            advertised = self.collect(named)
            if advertised.entries:
                return advertised
            # robots named sitemaps but none yielded anything usable. Keep its
            # notes: "the site advertised a sitemap we could not read" is a
            # different diagnosis from "the site has no sitemap", and only the
            # notes preserve the distinction.
            carried = advertised.notes
        guesses = [url for url in self.candidates(root_url) if url not in named]
        guessed = self.collect(guesses, stop_on_first=True)
        guessed.notes = [*carried, *guessed.notes]
        return guessed
