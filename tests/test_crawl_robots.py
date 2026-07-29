"""robots.txt parsing, group selection, caching, and the fail-closed rule.

The fetch is a fake returning canned `FetchResult`s — this file is about policy,
not transport. The behaviour worth guarding hardest is the asymmetry between a
404 (no rules exist: crawl freely) and a 5xx (rules unknown: crawl nothing),
because getting it backwards means either ignoring a site's wishes or refusing
to crawl a site that never objected.
"""

from __future__ import annotations

import pytest

from codeforge.crawl.fetcher import FetchResult, HostRateLimiter
from codeforge.crawl.robots import (MAX_ROBOTS_BYTES, RobotsCache, RobotsGate,
                                    parse_robots)


class FakeFetch:
    """url -> FetchResult. Records calls so cache hits are observable."""

    def __init__(self, responses: dict[str, FetchResult] | None = None,
                 default: FetchResult | None = None):
        self.responses = responses or {}
        self.default = default if default is not None else ok("")
        self.calls: list[str] = []

    def __call__(self, url: str, **kw) -> FetchResult:
        self.calls.append(url)
        return self.responses.get(url, self.default)


def ok(body: str) -> FetchResult:
    return FetchResult(url="", status=200, body=body.encode(),
                       content_type="text/plain")


def status(code: int, *, retryable: bool = False) -> FetchResult:
    return FetchResult(status=code, error=f"HTTP {code}" if code >= 400 else "",
                       retryable=retryable)


class FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ==========================================================================
# Parsing
# ==========================================================================


def test_disallow_blocks_and_everything_else_is_allowed():
    rules = parse_robots("User-agent: *\nDisallow: /private/\n")
    assert not rules.allows("/private/secrets")
    assert rules.allows("/public/page")
    assert rules.allows("/")


def test_empty_disallow_is_a_no_op_not_a_block_on_everything():
    rules = parse_robots("User-agent: *\nDisallow:\n")
    assert rules.allows("/anything")


def test_disallow_slash_blocks_the_whole_site():
    rules = parse_robots("User-agent: *\nDisallow: /\n")
    assert not rules.allows("/")
    assert not rules.allows("/docs/guide")


def test_empty_file_allows_everything():
    assert parse_robots("").allows("/anything")
    assert parse_robots("# just a comment\n").allows("/anything")


def test_longest_match_wins():
    rules = parse_robots(
        "User-agent: *\n"
        "Disallow: /docs/\n"
        "Allow: /docs/public/\n"
        "Disallow: /docs/public/drafts/\n")
    assert not rules.allows("/docs/internal")
    assert rules.allows("/docs/public/guide")
    assert not rules.allows("/docs/public/drafts/x")


def test_allow_wins_an_equal_length_tie():
    rules = parse_robots("User-agent: *\nDisallow: /a/b\nAllow: /a/b\n")
    assert rules.allows("/a/b")


def test_wildcard_star_matches_any_run_of_characters():
    rules = parse_robots("User-agent: *\nDisallow: /*/private\n")
    assert not rules.allows("/team/private")
    assert not rules.allows("/a/b/c/private")
    assert rules.allows("/public")


def test_dollar_anchors_the_end_of_the_path():
    rules = parse_robots("User-agent: *\nDisallow: /*.pdf$\n")
    assert not rules.allows("/manual.pdf")
    assert rules.allows("/manual.pdf.html")


def test_query_strings_participate_in_matching():
    rules = parse_robots("User-agent: *\nDisallow: /*?print=\n")
    assert not rules.allows("/page?print=1")
    assert rules.allows("/page?lang=en")


def test_regex_metacharacters_in_a_pattern_are_literal():
    """A site with `(` or `+` in its URLs must not turn robots.txt into a regex
    injection against the crawler."""
    rules = parse_robots("User-agent: *\nDisallow: /a+b(c)/\n")
    assert not rules.allows("/a+b(c)/x")
    assert rules.allows("/aab/x")
    assert rules.allows("/ab/x")


def test_comments_and_blank_lines_and_bom_are_tolerated():
    rules = parse_robots("﻿# header\n\nUser-agent: *   # us\nDisallow: /x  # why\n")
    assert not rules.allows("/x")


def test_malformed_lines_are_skipped_not_fatal():
    rules = parse_robots("this is not robots.txt\n<html>\nUser-agent: *\nDisallow: /x\n")
    assert not rules.allows("/x")
    assert rules.allows("/y")


def test_field_names_are_case_insensitive():
    rules = parse_robots("USER-AGENT: *\nDISALLOW: /x\n")
    assert not rules.allows("/x")


# ---------------------------------------------------------- group selection


def test_a_specific_agent_group_beats_the_wildcard():
    text = ("User-agent: *\nDisallow: /\n\n"
            "User-agent: CodeForgeBot\nDisallow: /admin/\n")
    ours = parse_robots(text, "CodeForgeBot/1.0")
    assert ours.allows("/docs")
    assert not ours.allows("/admin/x")
    others = parse_robots(text, "SomeOtherBot")
    assert not others.allows("/docs")


def test_the_most_specific_matching_agent_token_wins():
    text = ("User-agent: bot\nDisallow: /a\n\n"
            "User-agent: codeforgebot\nDisallow: /b\n")
    rules = parse_robots(text, "CodeForgeBot/1.0")
    assert rules.allows("/a")
    assert not rules.allows("/b")


def test_consecutive_user_agent_lines_share_one_group():
    text = "User-agent: alpha\nUser-agent: beta\nDisallow: /x\n"
    assert not parse_robots(text, "alpha").allows("/x")
    assert not parse_robots(text, "beta").allows("/x")


def test_a_user_agent_after_a_rule_starts_a_new_group():
    text = "User-agent: alpha\nDisallow: /x\nUser-agent: beta\nDisallow: /y\n"
    alpha = parse_robots(text, "alpha")
    assert not alpha.allows("/x") and alpha.allows("/y")
    beta = parse_robots(text, "beta")
    assert beta.allows("/x") and not beta.allows("/y")


def test_a_file_with_no_matching_group_and_no_wildcard_allows_everything():
    rules = parse_robots("User-agent: OtherBot\nDisallow: /\n", "CodeForgeBot")
    assert rules.allows("/anything")


def test_rules_before_any_user_agent_line_are_ignored():
    rules = parse_robots("Disallow: /x\nUser-agent: *\nDisallow: /y\n")
    assert rules.allows("/x")
    assert not rules.allows("/y")


# ------------------------------------------------------------- directives


def test_crawl_delay_is_read():
    assert parse_robots("User-agent: *\nCrawl-delay: 2.5\n").crawl_delay == 2.5


def test_crawl_delay_is_taken_from_our_group_not_the_wildcard():
    text = ("User-agent: *\nCrawl-delay: 30\n\n"
            "User-agent: codeforgebot\nCrawl-delay: 1\n")
    assert parse_robots(text, "CodeForgeBot/1.0").crawl_delay == 1.0


def test_a_non_numeric_crawl_delay_is_ignored():
    assert parse_robots("User-agent: *\nCrawl-delay: soon\n").crawl_delay == 0.0


def test_sitemaps_are_collected_from_anywhere_in_the_file():
    text = ("Sitemap: https://h.example/sitemap-a.xml\n"
            "User-agent: *\nDisallow: /x\n"
            "Sitemap: https://h.example/sitemap-b.xml\n")
    rules = parse_robots(text)
    assert rules.sitemaps == ["https://h.example/sitemap-a.xml",
                              "https://h.example/sitemap-b.xml"]


def test_sitemaps_are_host_level_and_survive_a_non_matching_group():
    text = ("User-agent: OtherBot\nDisallow: /\n"
            "Sitemap: https://h.example/s.xml\n")
    rules = parse_robots(text, "CodeForgeBot")
    assert rules.sitemaps == ["https://h.example/s.xml"]
    assert rules.allows("/anything")


# ==========================================================================
# Fetching, caching and the fail-closed rule
# ==========================================================================


def test_a_404_means_no_rules_exist_so_everything_is_allowed():
    cache = RobotsCache(FakeFetch(default=status(404)))
    rules = cache.get("https://h.example/x")
    assert rules.absent is True and rules.unavailable is False
    assert cache.allowed("https://h.example/anything")


def test_a_5xx_denies_everything():
    """RFC 9309: unreachable robots.txt MUST be treated as complete disallow.
    Crawling a struggling server at full speed because we could not read its
    rules is exactly how a bot gets banned — and if it has a `Disallow: /admin`
    we could not read, we would walk straight into it."""
    for code in (500, 502, 503):
        cache = RobotsCache(FakeFetch(default=status(code, retryable=True)))
        rules = cache.get("https://h.example/x")
        assert rules.unavailable is True, code
        assert not cache.allowed("https://h.example/anything"), code


def test_a_timeout_or_connection_failure_also_denies():
    unreachable = FetchResult(error="timeout: too slow", retryable=True)
    cache = RobotsCache(FakeFetch(default=unreachable))
    assert not cache.allowed("https://h.example/x")
    assert cache.get("https://h.example/x").unavailable


def test_401_and_403_deny_because_the_site_is_behind_a_wall():
    for code in (401, 403):
        cache = RobotsCache(FakeFetch(default=status(code)))
        assert not cache.allowed("https://h.example/x"), code


def test_a_fetcher_that_raises_denies_rather_than_killing_the_crawl():
    def boom(url, **kw):
        raise RuntimeError("kaboom")

    cache = RobotsCache(boom)
    assert not cache.allowed("https://h.example/x")
    assert "kaboom" in cache.get("https://h.example/x").note


def test_the_deny_from_a_5xx_expires_much_sooner_than_a_good_result():
    """One blip must not cost an hour of crawling."""
    clock = FakeClock()
    fetch = FakeFetch(default=status(503, retryable=True))
    cache = RobotsCache(fetch, clock=clock, ttl=3600.0, error_ttl=60.0)
    assert not cache.allowed("https://h.example/x")
    clock.advance(61.0)
    fetch.default = ok("User-agent: *\nDisallow: /private\n")
    assert cache.allowed("https://h.example/x")
    assert len(fetch.calls) == 2


# ------------------------------------------------------------------ cache


def test_robots_is_fetched_once_per_host_and_cached():
    fetch = FakeFetch(default=ok("User-agent: *\nDisallow: /private\n"))
    cache = RobotsCache(fetch)
    for path in ("/a", "/b", "/private/x", "/c"):
        cache.allowed(f"https://h.example{path}")
    assert fetch.calls == ["https://h.example/robots.txt"]


def test_each_host_and_scheme_gets_its_own_entry():
    fetch = FakeFetch(default=ok(""))
    cache = RobotsCache(fetch)
    cache.allowed("https://a.example/x")
    cache.allowed("https://b.example/x")
    cache.allowed("http://a.example/x")
    assert sorted(fetch.calls) == ["http://a.example/robots.txt",
                                   "https://a.example/robots.txt",
                                   "https://b.example/robots.txt"]


def test_the_cache_expires_after_the_ttl():
    clock = FakeClock()
    fetch = FakeFetch(default=ok(""))
    cache = RobotsCache(fetch, clock=clock, ttl=100.0)
    cache.allowed("https://h.example/x")
    clock.advance(50.0)
    cache.allowed("https://h.example/y")
    assert len(fetch.calls) == 1
    clock.advance(51.0)
    cache.allowed("https://h.example/z")
    assert len(fetch.calls) == 2


def test_invalidate_forces_a_refetch():
    fetch = FakeFetch(default=ok(""))
    cache = RobotsCache(fetch)
    cache.allowed("https://h.example/x")
    cache.invalidate("https://h.example/x")
    cache.allowed("https://h.example/x")
    assert len(fetch.calls) == 2


def test_an_enormous_robots_file_is_truncated_not_parsed_whole():
    body = "User-agent: *\n" + "Disallow: /x\n" * 200_000
    cache = RobotsCache(FakeFetch(default=ok(body)))
    rules = cache.get("https://h.example/x")
    assert "truncated" in rules.note
    assert len(rules.rules) < MAX_ROBOTS_BYTES


def test_the_robots_url_is_derived_from_the_page_url():
    cache = RobotsCache(FakeFetch())
    assert cache.robots_url("https://h.example:8443/deep/page?q=1") == \
        "https://h.example:8443/robots.txt"


# ==========================================================================
# RobotsGate
# ==========================================================================


def test_the_gate_enforces_robots_when_respect_is_on():
    cache = RobotsCache(FakeFetch(default=ok("User-agent: *\nDisallow: /private\n")))
    gate = RobotsGate(cache, respect=True)
    assert gate.allowed("https://h.example/docs")
    assert not gate.allowed("https://h.example/private/x")


def test_with_respect_off_the_gate_opens_but_sitemaps_are_still_read():
    """`respect_robots=False` must not cost us the `Sitemap:` hints — they are
    the cheapest page discovery available."""
    fetch = FakeFetch(default=ok("User-agent: *\nDisallow: /\n"
                                 "Sitemap: https://h.example/s.xml\n"))
    gate = RobotsGate(RobotsCache(fetch), respect=False)
    assert gate.allowed("https://h.example/private/x")
    assert gate.sitemaps("https://h.example/") == ["https://h.example/s.xml"]
    assert fetch.calls, "robots.txt was not fetched at all"


def test_crawl_delay_reaches_the_rate_limiter_once_per_host():
    limiter = HostRateLimiter(clock=lambda: 0.0, sleep=lambda s: None)
    cache = RobotsCache(FakeFetch(default=ok("User-agent: *\nCrawl-delay: 7\n")))
    gate = RobotsGate(cache, rate_limiter=limiter)
    gate.allowed("https://h.example/a")
    gate.allowed("https://h.example/b")
    assert limiter.delay_for("h.example") == 7.0


def test_an_absurd_crawl_delay_is_capped():
    limiter = HostRateLimiter(clock=lambda: 0.0, sleep=lambda s: None)
    cache = RobotsCache(FakeFetch(default=ok("User-agent: *\nCrawl-delay: 900\n")))
    RobotsGate(cache, rate_limiter=limiter, max_crawl_delay=30.0).allowed(
        "https://h.example/a")
    assert limiter.delay_for("h.example") == 30.0


def test_the_configured_minimum_delay_wins_over_a_smaller_crawl_delay():
    limiter = HostRateLimiter(clock=lambda: 0.0, sleep=lambda s: None)
    cache = RobotsCache(FakeFetch(default=ok("User-agent: *\nCrawl-delay: 0.1\n")))
    RobotsGate(cache, rate_limiter=limiter, min_delay=2.0).allowed("https://h.example/a")
    assert limiter.delay_for("h.example") == 2.0


def test_the_gate_still_denies_a_5xx_host():
    gate = RobotsGate(RobotsCache(FakeFetch(default=status(503, retryable=True))))
    assert not gate.allowed("https://h.example/x")


@pytest.mark.parametrize("respect", [True, False])
def test_the_gate_never_raises_for_a_hostile_robots_file(respect):
    hostile = ok("User-agent: *\n" + "Disallow: /*" * 500 + "\n\x00\xff")
    gate = RobotsGate(RobotsCache(FakeFetch(default=hostile)), respect=respect)
    assert isinstance(gate.allowed("https://h.example/x"), bool)
