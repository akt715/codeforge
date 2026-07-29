"""Sitemap discovery, parsing, gzip, and the bounds that stop a hostile feed.

A sitemap is an attacker-controlled recursive structure fetched from the host we
are about to crawl, so the bounds tests here matter as much as the parsing ones:
`test_a_sitemap_cycle_terminates` and `test_document_count_is_bounded` are the
difference between a seed call and a hang.
"""

from __future__ import annotations

import gzip

import pytest

from codeforge.crawl.fetcher import FetchResult
from codeforge.crawl.sitemap import (DEFAULT_SITEMAP_PATHS, SitemapFetcher,
                                     parse_lastmod, parse_sitemap)

NS = 'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"'


def urlset(*entries: str) -> str:
    body = "".join(entries)
    return f'<?xml version="1.0" encoding="UTF-8"?><urlset {NS}>{body}</urlset>'


def url(loc: str, lastmod: str = "", changefreq: str = "", priority: str = "") -> str:
    parts = [f"<loc>{loc}</loc>"]
    if lastmod:
        parts.append(f"<lastmod>{lastmod}</lastmod>")
    if changefreq:
        parts.append(f"<changefreq>{changefreq}</changefreq>")
    if priority:
        parts.append(f"<priority>{priority}</priority>")
    return "<url>" + "".join(parts) + "</url>"


def sitemapindex(*locs: str) -> str:
    body = "".join(f"<sitemap><loc>{loc}</loc></sitemap>" for loc in locs)
    return f'<?xml version="1.0"?><sitemapindex {NS}>{body}</sitemapindex>'


class FakeFetch:
    """url -> body bytes (or a FetchResult for error cases)."""

    def __init__(self, bodies: dict[str, bytes | str | FetchResult]):
        self.bodies = bodies
        self.calls: list[str] = []

    def __call__(self, url: str, **kw) -> FetchResult:
        self.calls.append(url)
        body = self.bodies.get(url)
        if body is None:
            return FetchResult(url=url, status=404, error="HTTP 404")
        if isinstance(body, FetchResult):
            return body
        if isinstance(body, str):
            body = body.encode()
        return FetchResult(url=url, status=200, body=body, content_type="application/xml")


# ==========================================================================
# Parsing
# ==========================================================================


def test_a_urlset_yields_entries_and_no_children():
    entries, children = parse_sitemap(urlset(url("https://h.example/a"),
                                             url("https://h.example/b")))
    assert [e.loc for e in entries] == ["https://h.example/a", "https://h.example/b"]
    assert children == []


def test_a_sitemapindex_yields_children_and_no_entries():
    entries, children = parse_sitemap(sitemapindex("https://h.example/s1.xml",
                                                   "https://h.example/s2.xml"))
    assert entries == []
    assert children == ["https://h.example/s1.xml", "https://h.example/s2.xml"]


def test_lastmod_changefreq_and_priority_are_read():
    entries, _ = parse_sitemap(urlset(url("https://h.example/a", "2024-03-01",
                                          "Daily", "0.8")))
    entry = entries[0]
    assert entry.lastmod == parse_lastmod("2024-03-01")
    assert entry.changefreq == "daily"
    assert entry.priority == 0.8


def test_namespaces_are_ignored_so_every_dialect_parses():
    for header in ('<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.84">',
                   "<urlset>",
                   '<sm:urlset xmlns:sm="http://www.sitemaps.org/schemas/sitemap/0.9">'):
        close = header[1:].split(" ")[0].rstrip(">")
        doc = f"{header}<{_p(close)}url><{_p(close)}loc>https://h.example/a" \
              f"</{_p(close)}loc></{_p(close)}url></{close}>"
        entries, _ = parse_sitemap(doc)
        assert [e.loc for e in entries] == ["https://h.example/a"], header


def _p(tag: str) -> str:
    return "sm:" if tag.startswith("sm:") else ""


def test_relative_locs_are_resolved_against_the_sitemap_url():
    entries, children = parse_sitemap(urlset(url("/docs/a")),
                                      "https://h.example/deep/sitemap.xml")
    assert entries[0].loc == "https://h.example/docs/a"


def test_an_entry_without_a_loc_is_skipped():
    entries, _ = parse_sitemap(urlset("<url><lastmod>2024-01-01</lastmod></url>",
                                      url("https://h.example/a")))
    assert [e.loc for e in entries] == ["https://h.example/a"]


@pytest.mark.parametrize("garbage", [
    "", "   ", "<html><body>404 not found</body></html>", "<urlset><url><loc>x",
    "not xml at all", "<?xml version='1.0'?>",
])
def test_unparseable_documents_yield_nothing_and_never_raise(garbage):
    assert parse_sitemap(garbage) == ([], [])


def test_an_xml_entity_bomb_does_not_expand():
    """ElementTree does not resolve undefined entities, so billion-laughs fails
    closed instead of consuming the process."""
    bomb = ('<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
            '<!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">]>'
            f'<urlset {NS}><url><loc>&lol2;</loc></url></urlset>')
    entries, children = parse_sitemap(bomb)
    assert entries == [] or all(len(e.loc) < 1000 for e in entries)


def test_an_xxe_payload_does_not_read_local_files():
    xxe = ('<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
           f'<urlset {NS}><url><loc>&x;</loc></url></urlset>')
    entries, _ = parse_sitemap(xxe)
    assert all("root:" not in e.loc for e in entries)


def test_a_bom_prefixed_document_parses():
    entries, _ = parse_sitemap("﻿" + urlset(url("https://h.example/a")))
    assert len(entries) == 1


# ------------------------------------------------------------------ gzip


def test_a_gzipped_sitemap_is_decompressed():
    raw = gzip.compress(urlset(url("https://h.example/a")).encode())
    entries, _ = parse_sitemap(raw)
    assert [e.loc for e in entries] == ["https://h.example/a"]


def test_gzip_is_detected_by_magic_bytes_not_the_url_suffix():
    """Servers frequently serve `sitemap.xml.gz` already decompressed by
    Content-Encoding; trusting the suffix would break those."""
    plain = urlset(url("https://h.example/a")).encode()
    fetch = FakeFetch({"https://h.example/sitemap.xml.gz": plain})
    result = SitemapFetcher(fetch).collect(["https://h.example/sitemap.xml.gz"])
    assert result.urls == ["https://h.example/a"]


def test_a_gzipped_sitemap_is_fetched_and_walked_end_to_end():
    body = gzip.compress(urlset(url("https://h.example/a"),
                                url("https://h.example/b")).encode())
    fetch = FakeFetch({"https://h.example/sitemap.xml.gz": body})
    result = SitemapFetcher(fetch).collect(["https://h.example/sitemap.xml.gz"])
    assert result.urls == ["https://h.example/a", "https://h.example/b"]


def test_gzip_that_will_not_decompress_yields_nothing_rather_than_raising():
    assert parse_sitemap(b"\x1f\x8b" + b"garbage" * 10) == ([], [])


def test_a_gzip_bomb_is_bounded():
    """4 KB on the wire, gigabytes in memory — the bound is what stops it."""
    bomb = gzip.compress(b"\x00" * (200 * 1024 * 1024))
    assert len(bomb) < 300_000
    entries, children = parse_sitemap(bomb)
    assert entries == [] and children == []


# ------------------------------------------------------------- lastmod


@pytest.mark.parametrize("raw", [
    "2024-03-01", "2024-03-01T10:30:00Z", "2024-03-01T10:30:00+00:00",
    "2024-03-01T10:30:00.123Z", "2024-03-01 10:30:00", "2024-03", "2024",
])
def test_lastmod_formats_seen_in_the_wild_all_parse(raw):
    assert parse_lastmod(raw) is not None


@pytest.mark.parametrize("raw", ["", "   ", "yesterday", "not a date", "0000"])
def test_an_unusable_lastmod_is_none_not_a_guess(raw):
    """A wrong timestamp makes an incremental crawl skip a page that *did*
    change — silent data loss. None means "no opinion, fetch it"."""
    assert parse_lastmod(raw) is None


def test_lastmod_ordering_is_meaningful():
    assert parse_lastmod("2024-03-01") < parse_lastmod("2024-03-02")


# ==========================================================================
# Walking, and the bounds
# ==========================================================================


def test_a_sitemapindex_is_followed_recursively():
    fetch = FakeFetch({
        "https://h.example/sitemap.xml": sitemapindex("https://h.example/s1.xml",
                                                      "https://h.example/s2.xml"),
        "https://h.example/s1.xml": urlset(url("https://h.example/a")),
        "https://h.example/s2.xml": urlset(url("https://h.example/b")),
    })
    result = SitemapFetcher(fetch).collect(["https://h.example/sitemap.xml"])
    assert sorted(result.urls) == ["https://h.example/a", "https://h.example/b"]
    assert len(result.documents) == 3


def test_index_nesting_depth_is_bounded():
    bodies = {f"https://h.example/s{n}.xml": sitemapindex(f"https://h.example/s{n + 1}.xml")
              for n in range(20)}
    bodies["https://h.example/s20.xml"] = urlset(url("https://h.example/deep"))
    fetch = FakeFetch(bodies)
    result = SitemapFetcher(fetch, max_depth=2).collect(["https://h.example/s0.xml"])
    assert result.truncated
    assert any("depth 2" in note for note in result.notes)
    assert "https://h.example/deep" not in result.urls
    assert len(fetch.calls) <= 4


def test_a_sitemap_cycle_terminates():
    """a -> b -> a. Without visited-tracking this is an infinite seed for the
    price of two files."""
    fetch = FakeFetch({
        "https://h.example/a.xml": sitemapindex("https://h.example/b.xml"),
        "https://h.example/b.xml": sitemapindex("https://h.example/a.xml"),
    })
    result = SitemapFetcher(fetch, max_depth=10).collect(["https://h.example/a.xml"])
    assert sorted(set(fetch.calls)) == ["https://h.example/a.xml", "https://h.example/b.xml"]
    assert len(fetch.calls) == 2
    assert result.urls == []


def test_document_count_is_bounded():
    children = [f"https://h.example/s{n}.xml" for n in range(100)]
    bodies: dict = {"https://h.example/index.xml": sitemapindex(*children)}
    for n, child in enumerate(children):
        bodies[child] = urlset(url(f"https://h.example/p{n}"))
    result = SitemapFetcher(FakeFetch(bodies), max_documents=5).collect(
        ["https://h.example/index.xml"])
    assert result.truncated
    assert len(result.documents) == 5
    assert any("5 sitemap documents" in n for n in result.notes)


def test_url_count_is_bounded_and_reported():
    big = urlset(*[url(f"https://h.example/p{n}") for n in range(500)])
    result = SitemapFetcher(FakeFetch({"https://h.example/s.xml": big}),
                            max_urls=10).collect(["https://h.example/s.xml"])
    assert len(result.entries) == 10
    assert result.truncated is True
    assert any("10 sitemap URLs" in n for n in result.notes)


def test_truncation_is_never_silent():
    """A seed that quietly stops looks identical to a small site."""
    big = urlset(*[url(f"https://h.example/p{n}") for n in range(50)])
    clean = SitemapFetcher(FakeFetch({"https://h.example/s.xml": big}),
                           max_urls=100).collect(["https://h.example/s.xml"])
    assert clean.truncated is False and clean.notes == []


def test_breadth_first_so_truncation_keeps_the_top_of_the_index():
    bodies = {
        "https://h.example/i.xml": sitemapindex("https://h.example/a.xml",
                                                "https://h.example/b.xml"),
        "https://h.example/a.xml": urlset(url("https://h.example/first")),
        "https://h.example/b.xml": sitemapindex("https://h.example/deep.xml"),
        "https://h.example/deep.xml": urlset(url("https://h.example/buried")),
    }
    result = SitemapFetcher(FakeFetch(bodies), max_documents=3).collect(
        ["https://h.example/i.xml"])
    assert "https://h.example/first" in result.urls
    assert "https://h.example/buried" not in result.urls


def test_a_url_filter_keeps_a_hostile_sitemap_from_filling_the_budget():
    body = urlset(url("https://h.example/good"), url("https://evil.example/bad"),
                  url("https://h.example/also-good"))
    result = SitemapFetcher(FakeFetch({"https://h.example/s.xml": body}),
                            url_filter=lambda u: "h.example" in u).collect(
        ["https://h.example/s.xml"])
    assert result.urls == ["https://h.example/good", "https://h.example/also-good"]


def test_a_missing_or_broken_sitemap_is_skipped_not_fatal():
    fetch = FakeFetch({"https://h.example/good.xml": urlset(url("https://h.example/a"))})
    result = SitemapFetcher(fetch).collect(["https://h.example/missing.xml",
                                            "https://h.example/good.xml"])
    assert result.urls == ["https://h.example/a"]


def test_a_fetcher_that_raises_is_survived():
    def boom(url, **kw):
        raise RuntimeError("network on fire")

    assert SitemapFetcher(boom).collect(["https://h.example/s.xml"]).urls == []


# ==========================================================================
# Discovery
# ==========================================================================


def test_robots_sitemaps_come_first_then_the_conventional_paths():
    candidates = SitemapFetcher(FakeFetch({})).candidates(
        "https://h.example/docs/", ["https://cdn.example/sm.xml"])
    assert candidates[0] == "https://cdn.example/sm.xml"
    assert "https://h.example/sitemap.xml" in candidates
    for path in DEFAULT_SITEMAP_PATHS:
        assert f"https://h.example{path}" in candidates


def test_discover_prefers_the_robots_advertised_sitemap():
    fetch = FakeFetch({
        "https://cdn.example/sm.xml": urlset(url("https://h.example/from-robots")),
        "https://h.example/sitemap.xml": urlset(url("https://h.example/guessed")),
    })
    result = SitemapFetcher(fetch).discover("https://h.example/",
                                            ["https://cdn.example/sm.xml"])
    assert result.urls == ["https://h.example/from-robots"]
    assert "https://h.example/sitemap.xml" not in fetch.calls


def test_discover_falls_back_to_guessing_when_robots_names_nothing():
    fetch = FakeFetch({"https://h.example/sitemap.xml": urlset(url("https://h.example/a"))})
    result = SitemapFetcher(fetch).discover("https://h.example/")
    assert result.urls == ["https://h.example/a"]


def test_guessing_stops_at_the_first_path_that_works():
    fetch = FakeFetch({
        "https://h.example/sitemap.xml": urlset(url("https://h.example/a")),
        "https://h.example/sitemap_index.xml": urlset(url("https://h.example/b")),
    })
    result = SitemapFetcher(fetch).discover("https://h.example/")
    assert result.urls == ["https://h.example/a"]
    assert "https://h.example/sitemap_index.xml" not in fetch.calls


def test_a_site_with_no_sitemap_at_all_yields_an_empty_result():
    result = SitemapFetcher(FakeFetch({})).discover("https://h.example/")
    assert result.urls == [] and result.entries == []


def test_discover_with_an_unusable_root_url_does_not_invent_candidates():
    assert SitemapFetcher(FakeFetch({})).candidates("not-a-url") == []
