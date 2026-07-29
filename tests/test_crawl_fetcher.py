"""Fetcher: SSRF defence, redirects, conditional requests, limits, politeness.

No live network and no live DNS. HTTP comes from `httpx.MockTransport` (a real
`httpx.Client`, so streaming, headers and redirect statuses behave exactly as
they will in production) and name resolution comes from an injected dict, which
is what makes "this hostname resolves to 169.254.169.254" a one-line fixture
instead of a DNS server.

The most important test in this file — and in the chunk — is
`test_redirect_to_cloud_metadata_ip_is_blocked`: a public host answering 302
with `Location: http://169.254.169.254/latest/meta-data/iam/` is how a crawler
gets turned into a credential-exfiltration tool, and it is only caught if the
SSRF check runs on *every hop* rather than once on the input URL.
"""

from __future__ import annotations

import httpx
import pytest

from codeforge.crawl.fetcher import (DEFAULT_USER_AGENT, BlockedURL, Fetcher,
                                     FetchResult, HostRateLimiter,
                                     ResolutionError, SSRFPolicy,
                                     _parse_retry_after)

PUBLIC = "93.184.216.34"


class FakeDNS:
    """host -> [ip, …]. Anything not listed resolves to a public address, so a
    test only has to name the hosts whose addresses matter."""

    def __init__(self, mapping: dict[str, list[str]] | None = None,
                 default: str | None = PUBLIC):
        self.mapping = mapping or {}
        self.default = default
        self.calls: list[str] = []

    def __call__(self, host: str, port: int = 0) -> list[str]:
        self.calls.append(host)
        if host in self.mapping:
            return self.mapping[host]
        if self.default is None:
            raise ResolutionError(f"no such host {host!r}")
        return [self.default]


class FakeSleep:
    def __init__(self):
        self.slept: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)


class FakeClock:
    def __init__(self, now: float = 1_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_fetcher(handler, *, dns: FakeDNS | None = None, policy=None, **kw) -> Fetcher:
    """A Fetcher wired to a mock transport and mock DNS."""
    dns = dns or FakeDNS()
    client = httpx.Client(transport=httpx.MockTransport(handler),
                          follow_redirects=False)
    return Fetcher(client, policy=policy or SSRFPolicy(resolver=dns), **kw)


def html(body: str = "<html><body>hi</body></html>", **kw) -> httpx.Response:
    headers = {"content-type": "text/html; charset=utf-8", **kw.pop("headers", {})}
    return httpx.Response(kw.pop("status_code", 200), content=body.encode(),
                          headers=headers, **kw)


# ==========================================================================
# SSRF — the headline requirement
# ==========================================================================


@pytest.mark.parametrize("address,reason", [
    ("127.0.0.1", "loopback"),
    ("127.10.20.30", "loopback"),
    ("10.0.0.5", "private range"),
    ("172.16.4.4", "private range"),
    ("172.31.255.254", "private range"),
    ("192.168.1.1", "private range"),
    ("169.254.1.1", "link-local"),
    ("169.254.169.254", "link-local"),          # the cloud metadata endpoint
    ("::1", "loopback"),
    ("fc00::1", "private range"),
    ("fd12:3456::1", "private range"),
    ("fe80::1", "link-local"),
    ("224.0.0.1", "multicast"),
    ("ff02::1", "multicast"),
    ("0.0.0.0", None),
    # 240/4 and 192.0.2/24 (TEST-NET) are listed by `ipaddress` under
    # `is_private` rather than `is_reserved`; both are blocked either way, so
    # the reason label is left unasserted rather than encoding a stdlib detail.
    ("240.0.0.1", None),
    ("192.0.2.1", None),
    ("100.64.0.1", "not globally routable"),    # RFC 6598 carrier-grade NAT
    ("192.88.99.1", "special-purpose"),         # deprecated 6to4 relay anycast
    ("2002:7f00:0001::", "loopback"),           # 6to4-wrapped 127.0.0.1
    ("64:ff9b::7f00:1", None),                  # NAT64-wrapped 127.0.0.1
])
def test_every_forbidden_range_is_classified(address, reason):
    verdict = SSRFPolicy.classify(address)
    assert verdict, f"{address} was allowed"
    if reason:
        assert reason in verdict


def test_public_addresses_are_allowed():
    assert SSRFPolicy.classify(PUBLIC) == ""
    assert SSRFPolicy.classify("2606:4700:4700::1111") == ""


def test_ipv4_mapped_ipv6_cannot_smuggle_loopback_past_the_check():
    assert "loopback" in SSRFPolicy.classify("::ffff:127.0.0.1")
    assert SSRFPolicy.classify("::ffff:10.0.0.1")


def test_blocking_is_on_the_resolved_address_not_the_hostname_text():
    """A perfectly innocent-looking public hostname that resolves to loopback —
    `localtest.me` does exactly this in real life, with no attacker
    infrastructure at all."""
    dns = FakeDNS({"totally-fine.example": ["127.0.0.1"]})
    policy = SSRFPolicy(resolver=dns)
    with pytest.raises(BlockedURL) as exc:
        policy.check("https://totally-fine.example/x")
    assert "127.0.0.1" in str(exc.value)
    assert dns.calls == ["totally-fine.example"]


def test_a_host_resolving_to_several_addresses_is_blocked_if_any_is_private():
    policy = SSRFPolicy(resolver=FakeDNS({"h.example": [PUBLIC, "10.0.0.1"]}))
    with pytest.raises(BlockedURL):
        policy.check("https://h.example/x")


def test_ip_literals_are_checked_without_touching_dns():
    dns = FakeDNS()
    policy = SSRFPolicy(resolver=dns)
    for url in ("http://127.0.0.1/x", "http://[::1]/x", "http://169.254.169.254/x"):
        with pytest.raises(BlockedURL):
            policy.check(url)
    assert dns.calls == []


def test_decimal_and_octal_ipv4_notations_are_caught():
    """`http://2130706433/` is 127.0.0.1; a string blocklist misses it, the
    resolver does not."""
    dns = FakeDNS({"2130706433": ["127.0.0.1"], "0177.0.0.1": ["127.0.0.1"]})
    policy = SSRFPolicy(resolver=dns)
    for url in ("http://2130706433/x", "http://0177.0.0.1/x"):
        with pytest.raises(BlockedURL):
            policy.check(url)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://h.example/x",
                                 "gopher://h.example/1", "data:text/html,x"])
def test_non_http_schemes_are_refused(url):
    with pytest.raises(BlockedURL, match="scheme"):
        SSRFPolicy(resolver=FakeDNS()).check(url)


def test_credentials_in_url_are_refused_by_default_and_allowable_by_policy():
    with pytest.raises(BlockedURL, match="credentials"):
        SSRFPolicy(resolver=FakeDNS()).check("https://u:p@h.example/x")
    assert SSRFPolicy(resolver=FakeDNS(), allow_credentials=True).is_allowed(
        "https://u:p@h.example/x")


def test_pivot_ports_are_denied():
    policy = SSRFPolicy(resolver=FakeDNS())
    for port in (22, 25, 6379, 3306, 11211):
        with pytest.raises(BlockedURL, match="port"):
            policy.check(f"http://h.example:{port}/x")
    assert policy.is_allowed("http://h.example:8080/x")


def test_allowed_ports_restricts_further_when_set():
    policy = SSRFPolicy(resolver=FakeDNS(), allowed_ports=frozenset({80, 443}))
    assert policy.is_allowed("https://h.example/x")
    with pytest.raises(BlockedURL):
        policy.check("http://h.example:8080/x")


def test_the_default_policy_blocks_and_must_be_opened_deliberately():
    dns = FakeDNS({"wiki.internal": ["10.1.2.3"]})
    assert not SSRFPolicy(resolver=dns).is_allowed("http://wiki.internal/x")
    # Two documented escape hatches, both explicit.
    assert SSRFPolicy(resolver=dns, allow_private=True).is_allowed("http://wiki.internal/x")
    assert SSRFPolicy(resolver=dns, allow_hosts=frozenset({"wiki.internal"})).is_allowed(
        "http://wiki.internal/x")


def test_deny_hosts_wins_over_a_public_address():
    policy = SSRFPolicy(resolver=FakeDNS(), deny_hosts=frozenset({"h.example"}))
    with pytest.raises(BlockedURL, match="denied"):
        policy.check("https://h.example/x")


def test_dns_failure_is_a_resolution_error_not_a_policy_violation():
    policy = SSRFPolicy(resolver=FakeDNS(default=None))
    with pytest.raises(ResolutionError):
        policy.check("https://nowhere.example/x")


def test_blocked_url_is_terminal_but_dns_failure_retries():
    """The distinction matters to `CrawlQueue.fail()`: one should never be tried
    again, the other should."""
    blocked = make_fetcher(lambda r: html(),
                           dns=FakeDNS({"h.example": ["10.0.0.1"]})).fetch(
        "https://h.example/x")
    assert blocked.error.startswith("blocked:") and blocked.retryable is False

    unresolvable = make_fetcher(lambda r: html(),
                                dns=FakeDNS(default=None)).fetch("https://h.example/x")
    assert unresolvable.error.startswith("dns:") and unresolvable.retryable is True


# ------------------------------------------------------- redirect + SSRF


def test_redirect_to_cloud_metadata_ip_is_blocked():
    """THE test. A public page 302s to the EC2 metadata service; a fetcher that
    validates only the input URL hands back IAM credentials."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.host == "innocent.example":
            return httpx.Response(302, headers={
                "location": "http://169.254.169.254/latest/meta-data/iam/"})
        return html("SECRET-AWS-CREDENTIALS")           # must never be reached

    result = make_fetcher(handler).fetch("https://innocent.example/start")

    assert result.error.startswith("blocked:")
    assert "link-local" in result.error
    assert result.retryable is False
    assert result.body == b""
    assert seen == ["https://innocent.example/start"], "the metadata IP was requested"


def test_redirect_to_a_hostname_resolving_privately_is_blocked():
    dns = FakeDNS({"internal.example": ["10.0.0.7"]})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "public.example":
            return httpx.Response(301, headers={"location": "http://internal.example/x"})
        return html("internal data")

    result = make_fetcher(handler, dns=dns).fetch("https://public.example/")
    assert "blocked:" in result.error and "10.0.0.7" in result.error


def test_every_hop_is_revalidated_not_just_the_first():
    hops = {"a.example": "https://b.example/", "b.example": "https://c.example/",
            "c.example": "http://127.0.0.1/admin"}

    def handler(request: httpx.Request) -> httpx.Response:
        target = hops.get(request.url.host)
        if target:
            return httpx.Response(302, headers={"location": target})
        return html("admin panel")

    result = make_fetcher(handler).fetch("https://a.example/")
    assert "blocked:" in result.error and "loopback" in result.error


def test_hop_predicate_refuses_an_off_site_redirect():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "docs.example":
            return httpx.Response(302, headers={"location": "https://evil.example/x"})
        return html()

    fetcher = make_fetcher(handler, hop_predicate=lambda u: "docs.example" in u)
    result = fetcher.fetch("https://docs.example/a")
    assert "out of scope" in result.error
    assert result.retryable is False


# ==========================================================================
# Redirects
# ==========================================================================


def test_redirects_are_followed_and_the_final_url_is_reported():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "/new"})
        return html("moved here")

    result = make_fetcher(handler).fetch("https://h.example/old")
    assert result.ok and result.status == 200
    assert result.final_url == "https://h.example/new"
    assert result.url == "https://h.example/old"
    assert result.redirects == ["https://h.example/old", "https://h.example/new"]
    assert b"moved here" in result.body


def test_redirect_hop_cap_is_enforced():
    def handler(request: httpx.Request) -> httpx.Response:
        n = int(request.url.path.strip("/") or 0)
        return httpx.Response(302, headers={"location": f"/{n + 1}"})

    result = make_fetcher(handler, max_redirects=3).fetch("https://h.example/0")
    assert "too many redirects" in result.error
    assert result.retryable is False


def test_a_redirect_loop_terminates():
    def handler(request: httpx.Request) -> httpx.Response:
        other = "/b" if request.url.path == "/a" else "/a"
        return httpx.Response(302, headers={"location": other})

    result = make_fetcher(handler, max_redirects=4).fetch("https://h.example/a")
    assert "too many redirects" in result.error


def test_redirect_without_a_location_header_is_terminal():
    result = make_fetcher(lambda r: httpx.Response(302)).fetch("https://h.example/x")
    assert "no Location" in result.error
    assert result.retryable is False


def test_conditional_headers_are_only_sent_on_the_first_hop():
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(dict(request.headers))
        if request.url.path == "/a":
            return httpx.Response(302, headers={"location": "/b"})
        return html()

    make_fetcher(handler).fetch("https://h.example/a", etag='W/"v1"')
    assert sent[0]["if-none-match"] == 'W/"v1"'
    assert "if-none-match" not in sent[1]


# ==========================================================================
# Conditional requests
# ==========================================================================


def test_conditional_headers_are_sent_when_validators_are_known():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(dict(request.headers))
        return httpx.Response(304)

    make_fetcher(handler).fetch("https://h.example/p", etag='"abc"',
                                last_modified="Wed, 21 Oct 2015 07:28:00 GMT")
    assert captured["if-none-match"] == '"abc"'
    assert captured["if-modified-since"] == "Wed, 21 Oct 2015 07:28:00 GMT"


def test_304_is_not_modified_and_is_not_an_error():
    result = make_fetcher(lambda r: httpx.Response(304)).fetch(
        "https://h.example/p", etag='"abc"')
    assert result.not_modified is True
    assert result.error == ""
    assert result.status == 304
    assert result.body == b""


def test_no_conditional_headers_without_validators():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(dict(request.headers))
        return html()

    make_fetcher(handler).fetch("https://h.example/p")
    assert "if-none-match" not in captured
    assert "if-modified-since" not in captured


def test_etag_and_last_modified_are_returned_for_next_time():
    result = make_fetcher(lambda r: html(headers={
        "etag": 'W/"v7"', "last-modified": "Wed, 21 Oct 2015 07:28:00 GMT"})).fetch(
        "https://h.example/p")
    assert result.etag == 'W/"v7"'
    assert result.last_modified == "Wed, 21 Oct 2015 07:28:00 GMT"


# ==========================================================================
# Size limits
# ==========================================================================


def test_oversized_body_is_aborted_mid_stream_and_never_buffered():
    """The transfer must stop while it is happening — a fetcher that reads the
    whole 2 GB and *then* checks the length has already lost."""
    delivered = {"chunks": 0}

    def stream():
        for _ in range(1000):
            delivered["chunks"] += 1
            yield b"x" * 1024

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"},
                              content=stream())

    result = make_fetcher(handler, max_bytes=4096).fetch("https://h.example/big")
    assert "exceeded max_bytes" in result.error
    assert result.retryable is False
    assert result.body == b""
    assert delivered["chunks"] < 20, "the whole body was downloaded anyway"


def test_declared_content_length_over_the_cap_is_refused_before_download():
    body = {"read": False}

    def stream():
        body["read"] = True
        yield b"x" * 100

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html",
                                            "content-length": "999999999"},
                              content=stream())

    result = make_fetcher(handler, max_bytes=4096).fetch("https://h.example/big")
    assert "declared size" in result.error
    assert body["read"] is False


def test_a_body_at_the_limit_is_accepted():
    result = make_fetcher(lambda r: html("y" * 100), max_bytes=100).fetch(
        "https://h.example/p")
    assert result.ok and len(result.body) == 100


# ==========================================================================
# Content-type gating
# ==========================================================================


@pytest.mark.parametrize("mime", ["text/html", "text/plain", "text/markdown",
                                  "application/xhtml+xml", "application/xml",
                                  "application/pdf", "application/gzip"])
def test_supported_content_types_are_fetched(mime):
    result = make_fetcher(lambda r: httpx.Response(
        200, content=b"body", headers={"content-type": mime})).fetch("https://h.example/p")
    assert result.ok, result.error
    assert result.content_type == mime


@pytest.mark.parametrize("mime", ["image/png", "video/mp4", "application/zip",
                                  "audio/mpeg", "application/x-msdownload"])
def test_unsupported_content_types_are_terminal_not_retried(mime):
    result = make_fetcher(lambda r: httpx.Response(
        200, content=b"\x00" * 10, headers={"content-type": mime})).fetch(
        "https://h.example/f")
    assert "unsupported content type" in result.error
    assert result.retryable is False


def test_charset_parameter_does_not_defeat_the_gate():
    result = make_fetcher(lambda r: httpx.Response(
        200, content=b"x", headers={"content-type": "TEXT/HTML; Charset=UTF-8"})).fetch(
        "https://h.example/p")
    assert result.ok and result.content_type == "text/html"


def test_missing_content_type_is_accepted_by_default_and_refusable():
    def handler(request):
        return httpx.Response(200, content=b"x", headers={"content-type": ""})

    assert make_fetcher(handler).fetch("https://h.example/p").ok
    strict = make_fetcher(handler, accept_unknown_content_type=False)
    assert "missing Content-Type" in strict.fetch("https://h.example/p").error


# ==========================================================================
# Status classification
# ==========================================================================


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 408])
def test_transient_statuses_are_retryable(status):
    result = make_fetcher(lambda r: httpx.Response(
        status, headers={"content-type": "text/html"})).fetch("https://h.example/p")
    assert result.retryable is True
    assert result.error == f"HTTP {status}"


@pytest.mark.parametrize("status", [400, 401, 403, 404, 410, 451])
def test_terminal_statuses_are_not_retried(status):
    result = make_fetcher(lambda r: httpx.Response(
        status, headers={"content-type": "text/html"})).fetch("https://h.example/p")
    assert result.retryable is False


def test_timeouts_and_connection_errors_are_retryable():
    def timeout(request):
        raise httpx.ReadTimeout("too slow", request=request)

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    assert make_fetcher(timeout).fetch("https://h.example/p").retryable is True
    assert "timeout" in make_fetcher(timeout).fetch("https://h.example/p").error
    assert make_fetcher(refused).fetch("https://h.example/p").retryable is True
    assert "connection" in make_fetcher(refused).fetch("https://h.example/p").error


# ==========================================================================
# Retry-After
# ==========================================================================


def test_429_retry_after_seconds_is_parsed_and_exposed():
    result = make_fetcher(lambda r: httpx.Response(
        429, headers={"retry-after": "120", "content-type": "text/html"})).fetch(
        "https://h.example/p")
    assert result.status == 429 and result.retryable is True
    assert result.retry_after == 120.0


def test_429_retry_after_http_date_is_parsed():
    import email.utils
    import time as _time
    when = email.utils.formatdate(_time.time() + 90, usegmt=True)
    result = make_fetcher(lambda r: httpx.Response(
        429, headers={"retry-after": when, "content-type": "text/html"})).fetch(
        "https://h.example/p")
    assert 60 <= result.retry_after <= 120


def test_retry_after_delays_the_next_request_to_that_host():
    clock, sleep = FakeClock(), FakeSleep()
    limiter = HostRateLimiter(clock=clock, sleep=sleep)
    fetcher = make_fetcher(
        lambda r: httpx.Response(429, headers={"retry-after": "30",
                                               "content-type": "text/html"}),
        rate_limiter=limiter, clock=clock, sleep=sleep)
    fetcher.fetch("https://h.example/p")
    fetcher.fetch("https://h.example/q")
    assert sleep.slept and sleep.slept[-1] == pytest.approx(30.0)


@pytest.mark.parametrize("raw,expected", [
    ("", 0.0), ("0", 0.0), ("15", 15.0), ("nonsense", 0.0),
    ("Thu, 01 Jan 1970 00:00:00 GMT", 0.0),          # in the past -> now
    ("999999", 3600.0),                              # clamped
])
def test_retry_after_parsing(raw, expected):
    assert _parse_retry_after(raw, now=1_000_000.0) == pytest.approx(expected)


# ==========================================================================
# Politeness
# ==========================================================================


def test_rate_limiter_spaces_requests_to_one_host():
    clock, sleep = FakeClock(), FakeSleep()
    limiter = HostRateLimiter(min_delay=2.0, clock=clock, sleep=sleep)
    assert limiter.acquire("h.example") == 0.0        # first is free
    assert limiter.acquire("h.example") == pytest.approx(2.0)
    assert limiter.acquire("h.example") == pytest.approx(4.0)


def test_rate_limiter_does_not_penalise_a_different_host():
    clock, sleep = FakeClock(), FakeSleep()
    limiter = HostRateLimiter(min_delay=5.0, clock=clock, sleep=sleep)
    limiter.acquire("a.example")
    assert limiter.acquire("b.example") == 0.0


def test_time_passing_consumes_the_delay():
    clock, sleep = FakeClock(), FakeSleep()
    limiter = HostRateLimiter(min_delay=10.0, clock=clock, sleep=sleep)
    limiter.acquire("h.example")
    clock.advance(10.0)
    assert limiter.acquire("h.example") == 0.0


def test_per_host_delay_overrides_the_default():
    clock, sleep = FakeClock(), FakeSleep()
    limiter = HostRateLimiter(min_delay=1.0, clock=clock, sleep=sleep)
    limiter.set_delay("slow.example", 30.0)
    assert limiter.delay_for("slow.example") == 30.0
    limiter.acquire("slow.example")
    assert limiter.acquire("slow.example") == pytest.approx(30.0)


def test_rate_limiter_is_concurrency_safe():
    """Every thread must get its own slot: N acquires produce N distinct
    reservations, never N threads all told to go at once."""
    import threading
    clock, waits = FakeClock(), []
    lock = threading.Lock()
    limiter = HostRateLimiter(min_delay=1.0, clock=clock, sleep=lambda s: None)

    def worker():
        wait = limiter.acquire("h.example")
        with lock:
            waits.append(wait)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(waits) == [float(i) for i in range(20)]


def test_the_fetcher_waits_before_hitting_the_same_host_again():
    clock, sleep = FakeClock(), FakeSleep()
    limiter = HostRateLimiter(min_delay=3.0, clock=clock, sleep=sleep)
    fetcher = make_fetcher(lambda r: html(), rate_limiter=limiter,
                           clock=clock, sleep=sleep)
    fetcher.fetch("https://h.example/a")
    fetcher.fetch("https://h.example/b")
    assert sleep.slept == [pytest.approx(3.0)]


# ==========================================================================
# Misc
# ==========================================================================


def test_user_agent_identifies_the_crawler():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["ua"] = request.headers.get("user-agent", "")
        return html()

    make_fetcher(handler).fetch("https://h.example/p")
    assert captured["ua"] == DEFAULT_USER_AGENT
    assert "CodeForgeBot" in DEFAULT_USER_AGENT
    assert "http" in DEFAULT_USER_AGENT, "must carry a contact URL"


def test_elapsed_is_recorded():
    clock = FakeClock()

    def handler(request):
        clock.advance(0.25)
        return html()

    result = make_fetcher(handler, clock=clock).fetch("https://h.example/p")
    assert result.elapsed_ms == 250


def test_fetch_result_defaults_are_falsy_and_len_is_the_body():
    empty = FetchResult()
    assert not empty.ok and len(empty) == 0
    assert len(FetchResult(body=b"abcd")) == 4


def test_fetcher_closes_only_a_client_it_owns():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: html()))
    with Fetcher(client, policy=SSRFPolicy(resolver=FakeDNS())) as fetcher:
        assert fetcher.fetch("https://h.example/p").ok
    assert not client.is_closed, "an injected client is the caller's to close"
    client.close()
