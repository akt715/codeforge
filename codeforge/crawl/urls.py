"""URL normalization and scope policy — the crawler's dedupe key.

`CrawlQueue` dedupes on `normalize(url)` and `crawl_pages` is uniquely indexed
on `(source_id, normalized_url)`, so this module decides, for the whole crawl,
which two addresses are "the same page". That makes it the highest-leverage and
highest-risk file in the crawler: normalize too little and a 200-page docs site
is fetched 12,000 times because every page carries a different `?utm_source`;
normalize too much and two genuinely different pages collapse into one row and
one of them silently disappears from the knowledge base.

Because both failure modes are invisible in production (nobody notices the page
that was never indexed), every rule below is written out explicitly and has a
test naming it. Nothing here guesses.

The rules, in application order
-------------------------------
1.  **Scheme gate.** Only `http` and `https` survive. Anything else — `ftp:`,
    `mailto:`, `javascript:`, `data:`, `file:` — normalizes to `""`, which every
    caller treats as "drop this URL". A scheme-relative `//host/path` is
    resolved against the base when one is supplied and dropped otherwise.
2.  **Credentials are stripped.** `https://user:pw@h/x` → `https://h/x`. They are
    stripped rather than preserved because this string is written to the
    database and to job logs, and a password that reaches either is a leak that
    outlives the crawl. `SSRFPolicy` separately *rejects* credential-bearing
    URLs at fetch time, so stripping here cannot smuggle an authenticated fetch
    past the security layer — it only keeps the secret out of storage.
3.  **Case.** Scheme and host are lowercased; the path, query and (dropped)
    fragment are left alone. Hosts are case-insensitive by RFC 3986; paths are
    not, and lowercasing them would merge `/Guide` with `/guide` on the many
    servers where those are different documents.
4.  **IDN → punycode.** `https://büro.example/` → `https://xn--bro-vqa.example/`.
    One encoding for one host, so the Unicode and ASCII spellings of a domain
    cannot produce two rows. If the label cannot be encoded (over-long labels,
    empty labels) the host is left as its lowercased original rather than the
    URL being dropped: an odd host is still crawlable, and Python's `idna`
    codec is IDNA2003 and rejects a handful of strings browsers accept.
5.  **Default ports.** `:80` on http and `:443` on https are removed. Any other
    port is kept and is part of the identity of the site.
6.  **Fragments are dropped, always.** `/docs#install` and `/docs#usage` are one
    fetch. *Limitation:* this collapses hashbang SPAs (`/#!/page/2`), where the
    fragment really is the address. Such sites need a rendering crawler anyway
    — this one would only ever see the shell HTML — so the trade is one we lose
    nothing real by making.
7.  **Percent-encoding is canonicalised.** Escape hex is uppercased (`%2f` →
    `%2F`) and escapes of unreserved characters are decoded (`%7Euser` →
    `~user`). Reserved characters stay encoded: decoding `%2F` would turn one
    path segment into two and change the URL's meaning.
8.  **Dot segments are resolved** (RFC 3986 §5.2.4): `/a/b/../c` → `/a/c`,
    `/a/./b` → `/a/b`, and `/..` cannot escape above the root.
9.  **Duplicate slashes collapse.** `/docs//guide///x` → `/docs/guide/x`. Almost
    always a link-building bug, and servers almost always serve them
    identically. *Limitation:* a server that genuinely distinguishes them loses
    a page here.
10. **Directory-index filenames are dropped.** `/docs/index.html` → `/docs/`.
    The list (`INDEX_FILENAMES`) is deliberately short and exact — only the
    conventional server defaults, never a guess like `/docs/home.html`.
11. **Trailing slashes are stripped from non-root paths.** `/docs/` → `/docs`,
    and `https://h` → `https://h/` (the root path is always exactly `/`). This
    is the most aggressive rule here and it is chosen deliberately: the
    overwhelmingly common case is one page reachable both ways, and `queue.py`'s
    module docstring calls out `/a` vs `/a/` as exactly the duplication real
    normalization is expected to remove. *Limitation:* a server where `/a` and
    `/a/` are different documents (rare; usually it 301s one to the other) loses
    one of them. Note rule 10 runs first, so `/docs/index.html` and `/docs/` and
    `/docs` all land on `/docs`.
12. **Tracking parameters are removed** — see `TRACKING_PARAMS` and
    `TRACKING_PARAM_PREFIXES`. The list is a fixed, documented constant, not a
    heuristic: dropping an unknown parameter because it "looks like" analytics
    is how `?session=` or `?page=` gets eaten and a paginated archive collapses
    to its first page.
13. **Remaining parameters are sorted** by `(key, value)`, so `?b=2&a=1` and
    `?a=1&b=2` are one URL. Repeated keys are preserved (`?tag=a&tag=b` keeps
    both). *Limitation:* a server that cares about parameter order — vanishingly
    rare, and non-conformant — is mis-deduped.
14. **Empty query and empty fragment markers are dropped**: `/docs?` → `/docs`.
    A parameter with an empty *value* is kept (`?q=` is a real, distinct query).
15. **Length cap.** Over `MAX_URL_LENGTH` characters the URL normalizes to `""`
    and is dropped. Truncating instead would invent collisions between two long
    URLs that share a prefix, which is worse than not crawling either.

Everything is driven by `NormalizationPolicy`, a frozen dataclass, so a caller
that needs `/a/` and `/a` kept apart can say so without editing this file. There
is no module-level mutable state and no singleton; `DEFAULT_POLICY` is an
immutable value, and `make_normalizer()` builds the `Callable[[str], str]` that
`CrawlQueue` takes.

Scope and filtering (`same_site`, `path_scope`, `is_allowed`) live here too,
because they operate on the same parsed representation and share the host rules.
"""

from __future__ import annotations

import fnmatch
import re
import string
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

__all__ = [
    "DEFAULT_POLICY", "INDEX_FILENAMES", "MAX_URL_LENGTH", "PAGE_SUFFIXES",
    "NormalizationPolicy", "TRACKING_PARAMS", "TRACKING_PARAM_PREFIXES",
    "host_of", "is_allowed", "make_normalizer", "matches_any", "normalize_url",
    "path_scope", "registrable_suffix", "same_site", "strip_credentials",
    "under_path_scope",
]

#: Query parameters removed wholesale. Campaign/click identifiers only: each one
#: here is emitted by an ad, analytics or mail platform and is *never* read by
#: the origin server to choose what to render. Adding to this list is safe;
#: adding a pattern like "anything ending in _id" would not be.
TRACKING_PARAMS = frozenset({
    # Google
    "gclid", "gclsrc", "dclid", "gbraid", "wbraid", "gad_source", "_ga", "_gl",
    # Meta / Microsoft / Yandex / TikTok / Twitter
    "fbclid", "msclkid", "yclid", "ttclid", "twclid", "igshid",
    # Mailchimp, HubSpot, Marketo, Klaviyo
    "mc_cid", "mc_eid", "_hsenc", "_hsmi", "hsa_acc", "hsa_cam", "hsa_grp",
    "hsa_ad", "hsa_src", "hsa_tgt", "hsa_kw", "hsa_mt", "hsa_net", "hsa_ver",
    "mkt_tok", "kx_source",
    # Matomo/Piwik and Adobe
    "pk_campaign", "pk_kwd", "pk_source", "pk_medium", "pk_content",
    "piwik_campaign", "piwik_kwd", "s_kwcid", "icid", "ef_id",
    # Generic referral breadcrumbs sites append to their own outbound links
    "ref", "ref_src", "ref_url", "referrer", "source", "spm", "trk",
    "trk_campaign", "vero_id", "vero_conv", "oly_anon_id", "oly_enc_id",
    "sc_cid", "scid", "cmpid", "campaignid",
})

#: Prefix families — `utm_source`, `utm_campaign`, `utm_id`, and every future
#: `utm_*` Google invents.
TRACKING_PARAM_PREFIXES = ("utm_",)

#: Filenames a web server serves for the containing directory. Exact matches
#: only.
INDEX_FILENAMES = ("index.html", "index.htm", "index.php", "index.shtml",
                   "index.asp", "index.aspx", "index.jsp",
                   "default.html", "default.htm", "default.asp", "default.aspx")

#: Beyond this, drop. 2048 is the old Internet Explorer address-bar limit and
#: remains the practical ceiling most servers and proxies enforce; a URL longer
#: than this is a session-token blob or a crawler trap, not a document.
MAX_URL_LENGTH = 2048

#: Guard against doing expensive work on an obviously hostile input before the
#: length cap can even be measured.
_ABSURD_INPUT_LENGTH = MAX_URL_LENGTH * 8

_UNRESERVED = frozenset(string.ascii_letters + string.digits + "-._~")
_PCT = re.compile(r"%([0-9A-Fa-f]{2})")
_MULTI_SLASH = re.compile(r"/{2,}")
#: Characters left unescaped in a path. `%` is safe so pre-existing escapes are
#: not double-encoded; the sub-delims are legal path characters by RFC 3986.
_PATH_SAFE = "/%:@-._~!$&'()*+,;="


@dataclass(frozen=True)
class NormalizationPolicy:
    """Which of the rules in the module docstring apply.

    Frozen because a normalizer whose behaviour changes mid-crawl would write
    two different dedupe keys for one page, quietly duplicating rows in
    `crawl_pages`. Build a new policy instead of mutating one.
    """

    #: Rule 11. Off keeps `/docs/` and `/docs` apart.
    strip_trailing_slash: bool = True
    #: Rule 10.
    drop_index_filenames: bool = True
    #: Rule 12.
    strip_tracking_params: bool = True
    #: Rule 13. Off preserves the author's parameter order.
    sort_query_params: bool = True
    #: Rule 9.
    collapse_slashes: bool = True
    #: Rule 6. Off is not supported by the fetcher (it never sends a fragment)
    #: but keeps the fragment in the dedupe key for hashbang sites.
    drop_fragment: bool = True
    #: Rule 15.
    max_length: int = MAX_URL_LENGTH
    tracking_params: frozenset[str] = TRACKING_PARAMS
    tracking_prefixes: tuple[str, ...] = TRACKING_PARAM_PREFIXES
    index_filenames: tuple[str, ...] = INDEX_FILENAMES
    #: Extra parameters this particular site uses for tracking.
    extra_tracking_params: frozenset[str] = field(default_factory=frozenset)

    def is_tracking(self, key: str) -> bool:
        lowered = key.lower()
        if lowered in self.tracking_params or lowered in self.extra_tracking_params:
            return True
        return lowered.startswith(self.tracking_prefixes)


#: The policy every caller gets unless it says otherwise. An immutable value,
#: not shared mutable state.
DEFAULT_POLICY = NormalizationPolicy()


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------


def _normalize_percent(text: str) -> str:
    """Uppercase escape hex; decode escapes of unreserved characters (rule 7)."""

    def replace(match: re.Match[str]) -> str:
        char = chr(int(match.group(1), 16))
        return char if char in _UNRESERVED else "%" + match.group(1).upper()

    return _PCT.sub(replace, text)


def _remove_dot_segments(path: str) -> str:
    """RFC 3986 §5.2.4. `..` past the root is discarded, not honoured — that is
    the rule that stops `/../../etc/passwd` style paths from walking out of the
    site."""
    out: list[str] = []
    for segment in path.split("/"):
        if segment == ".":
            continue
        if segment == "..":
            if out:
                out.pop()
            continue
        out.append(segment)
    resolved = "/".join(out)
    # split/join loses a leading slash only if the input had none.
    if path.startswith("/") and not resolved.startswith("/"):
        resolved = "/" + resolved
    # A path ending in `.` or `..` names a directory: keep the trailing slash so
    # rule 11 (not this function) decides what happens to it.
    if path.endswith(("/.", "/..")) and not resolved.endswith("/"):
        resolved += "/"
    return resolved


def _encode_host(host: str) -> str:
    """Lowercase, and punycode any non-ASCII label (rule 4)."""
    host = host.strip().rstrip(".").lower()
    if not host or host.isascii():
        return host
    try:
        return host.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        # IDNA2003 rejects strings browsers accept (long labels, some symbols).
        # An un-encoded host still resolves; a dropped URL is a lost page.
        return host


def strip_credentials(url: str) -> str:
    """Remove `user:password@` from a URL's authority (rule 2)."""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1]))


def normalize_url(url: str, base: str = "", *,
                  policy: NormalizationPolicy | None = None) -> str:
    """Canonicalise `url` into the crawl's dedupe key.

    Returns `""` for anything that must not be crawled — a non-http(s) scheme,
    an unparseable string, a hostless address, or a URL over the length cap.
    Every caller treats the empty string as "drop", and `CrawlQueue.enqueue`
    already skips falsy normalizations, so a rejected URL costs nothing.

    Args:
        url: absolute, or relative when `base` is given.
        base: the page the URL was found on. Relative inputs without a base are
            dropped rather than guessed at.
        policy: which rules apply. Defaults to `DEFAULT_POLICY`.

    Never raises: it is called once per discovered link, tens of thousands of
    times per crawl, on strings written by other people's template engines.
    """
    policy = policy or DEFAULT_POLICY
    if not url:
        return ""
    url = url.strip()
    if not url or len(url) > _ABSURD_INPUT_LENGTH:
        return ""
    # Control characters and raw whitespace inside a URL are always a bug or an
    # injection attempt; browsers strip them and so do we.
    url = "".join(ch for ch in url if ch not in "\r\n\t")

    try:
        if base:
            url = urljoin(base, url)
        parts = urlsplit(url)
    except ValueError:
        return ""

    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        return ""

    netloc = parts.netloc
    if "@" in netloc:                                    # rule 2
        netloc = netloc.rsplit("@", 1)[-1]

    host, port = _split_host_port(netloc)
    host = _encode_host(host)
    if not host:
        return ""
    if port and port == ("80" if scheme == "http" else "443"):
        port = ""                                        # rule 5
    authority = f"{host}:{port}" if port else host

    path = _normalize_path(parts.path, policy)
    query = _normalize_query(parts.query, policy)
    fragment = "" if policy.drop_fragment else parts.fragment

    normalized = urlunsplit((scheme, authority, path, query, fragment))
    if policy.max_length and len(normalized) > policy.max_length:
        return ""                                        # rule 15
    return normalized


def _split_host_port(netloc: str) -> tuple[str, str]:
    """Split an authority, coping with bracketed IPv6 literals."""
    if netloc.startswith("["):
        close = netloc.find("]")
        if close == -1:
            return netloc.lower(), ""
        host = netloc[:close + 1].lower()
        rest = netloc[close + 1:]
        return host, rest[1:] if rest.startswith(":") else ""
    if ":" in netloc:
        host, _, port = netloc.rpartition(":")
        if port.isdigit():
            return host, port
    return netloc, ""


def _normalize_path(path: str, policy: NormalizationPolicy) -> str:
    """Rules 7-11."""
    if not path:
        return "/"
    path = quote(path, safe=_PATH_SAFE)
    path = _normalize_percent(path)
    if policy.collapse_slashes:
        path = _MULTI_SLASH.sub("/", path)               # rule 9
    path = _remove_dot_segments(path)                    # rule 8
    if policy.drop_index_filenames:
        tail = path.rsplit("/", 1)[-1]
        if tail.lower() in policy.index_filenames:       # rule 10
            path = path[: -len(tail)]
    if policy.strip_trailing_slash:
        path = path.rstrip("/")                          # rule 11
    return path or "/"


def _normalize_query(query: str, policy: NormalizationPolicy) -> str:
    """Rules 12-14."""
    if not query:
        return ""
    pairs = parse_qsl(query, keep_blank_values=True)
    if not pairs:
        # Not a key=value query at all (e.g. `?foo`). Keep it verbatim rather
        # than destroying a query some CGI scripts still read positionally.
        return _normalize_percent(quote(query, safe=_PATH_SAFE + "?"))
    if policy.strip_tracking_params:
        pairs = [(k, v) for k, v in pairs if not policy.is_tracking(k)]
    if not pairs:
        return ""                                        # rule 14
    if policy.sort_query_params:
        pairs.sort(key=lambda kv: (kv[0], kv[1]))        # rule 13
    return urlencode(pairs, quote_via=quote, safe="")


def make_normalizer(policy: NormalizationPolicy | None = None) -> Callable[[str], str]:
    """Build the single-argument callable `CrawlQueue(normalize=…)` expects.

    Exists so the queue and `crawl_pages` are guaranteed to be keyed by the same
    function — the disagreement `queue.py` warns about is only possible if two
    call sites configure normalization differently.
    """
    chosen = policy or DEFAULT_POLICY

    def normalize(url: str) -> str:
        return normalize_url(url, policy=chosen)

    return normalize


# --------------------------------------------------------------------------
# Scope
# --------------------------------------------------------------------------


def host_of(url: str) -> str:
    """The normalized (lowercased, punycoded, port-stripped) host, or `""`."""
    try:
        netloc = urlsplit(url.strip()).netloc
    except ValueError:
        return ""
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[-1]
    host, _ = _split_host_port(netloc)
    return _encode_host(host)


def registrable_suffix(host: str) -> str:
    """The host a subdomain check is made against: `host` minus a leading `www.`.

    **This is not a public-suffix lookup.** Doing that properly needs the PSL,
    which is a data file with an update cadence, and CodeForge takes no new
    dependencies for this. The consequence is stated rather than hidden: with
    `follow_subdomains` on and a root of `https://example.co.uk`, this matches
    `*.example.co.uk` (correct), but a root of `https://co.uk` would match all
    of `.co.uk` (absurd, and only reachable by pointing a crawl at a bare public
    suffix, which is already nonsense). Dropping `www.` is what makes the common
    case — root `https://www.example.com`, follow subdomains, reach
    `docs.example.com` — behave the way an operator expects.
    """
    host = host.lower()
    return host[4:] if host.startswith("www.") else host


def same_site(url: str, root: str, follow_subdomains: bool = False) -> bool:
    """Is `url` inside the crawl scope defined by `root`?

    With `follow_subdomains` off this is exact host equality — the strictest and
    most predictable rule, and the default in `CrawlConfig`. With it on, any
    subdomain of the root's registrable suffix qualifies, which for
    `www.example.com` also admits the apex `example.com`.

    Scheme is deliberately *not* compared: a site that upgrades http to https
    mid-crawl is one site, and treating the two as different scopes would strand
    the crawl at the redirect.
    """
    target, base = host_of(url), host_of(root)
    if not target or not base:
        return False
    if target == base:
        return True
    if not follow_subdomains:
        return False
    suffix = registrable_suffix(base)
    return target == suffix or target.endswith("." + suffix)


#: Final path segments that name a *document* rather than a directory. A root
#: URL ending in one of these scopes the crawl to its containing directory:
#: someone who pastes `https://h/docs/guide.html` means "the docs", not "that
#: one file", and scoping to the file itself would produce a one-page crawl.
#:
#: The list is exact and short for the same reason `INDEX_FILENAMES` is: the
#: tempting heuristic — "a last segment containing a dot is a file" — silently
#: destroys the versioned-docs roots that are the single most common reason to
#: paste a deep URL at all (`/3.12/`, `/v2.0/`, `/en/2.4/`). Those must scope to
#: themselves, and under an exact-suffix rule they do.
PAGE_SUFFIXES = (".html", ".htm", ".php", ".asp", ".aspx", ".jsp", ".shtml",
                 ".md", ".txt", ".pdf", ".xml", ".json")


def path_scope(root_url: str, *,
               policy: NormalizationPolicy | None = None) -> str:
    """The path subtree `root_url` confines a crawl to, or `""` for none.

    This is the rule that makes pasting `https://beam.apache.org/documentation/`
    crawl the documentation rather than the site. `same_site` answers "same
    host?", which for a root URL carrying a real path is only half the question
    the operator asked: they pointed at a *section*, and a host-only scope reads
    that path as decoration.

    `""` — meaning "no path constraint, crawl the whole host" — is returned for
    exactly the cases where the root names no subtree:

      * a bare host (`https://h`, `https://h/`), which is the explicit
        "crawl the whole site" gesture and must keep working;
      * a host root spelled with a directory index (`https://h/index.html`),
        which rule 10 of normalization has already reduced to `/`;
      * a document at the host root (`https://h/about.html`) — its containing
        directory *is* the whole site;
      * anything that does not normalize at all.

    Otherwise the subtree is the normalized path with any `PAGE_SUFFIXES`
    document name stripped: `/documentation/` → `/documentation`,
    `/docs/guide.html` → `/docs`, `/3.12/` → `/3.12`.

    Returned without a trailing slash, so it is directly comparable with the
    paths `normalize_url` produces. Pair it with `under_path_scope`.
    """
    normalized = normalize_url(root_url, policy=policy)
    if not normalized:
        return ""
    path = urlsplit(normalized).path or "/"
    if path.lower().endswith(PAGE_SUFFIXES):
        path = path.rsplit("/", 1)[0]
    path = path.rstrip("/")
    return path if path and path != "/" else ""


def under_path_scope(url: str, scope: str) -> bool:
    """Is `url` inside the `scope` subtree returned by `path_scope`?

    An empty `scope` admits everything, so a bare-host root imposes no path
    constraint at all and the whole-site crawl is unchanged.

    Matching is on whole path segments, never on the raw string: `/documentation`
    admits `/documentation` and `/documentation/triggers` but **not**
    `/documentation-archive`, which a `startswith` would wrongly swallow. Case is
    significant, because paths are (see `matches_any`).

    Says nothing about the host — compose it with `same_site`, which owns that
    question.
    """
    if not scope:
        return True
    path = (urlsplit(url).path or "/").rstrip("/") or "/"
    return path == scope or path.startswith(scope + "/")


# --------------------------------------------------------------------------
# Include / exclude patterns
# --------------------------------------------------------------------------
#
# **Patterns are globs, never regexes.** `fnmatch` semantics: `*` matches any
# run of characters *including* `/`, `?` matches one character, `[abc]` is a
# character class. Globs were chosen because these strings come from an operator
# typing into a form field, where `/docs/*` is obvious and
# `^https://h/docs/.*$` is not — and because a user-supplied regex is a
# catastrophic-backtracking denial of service against the crawler, evaluated
# once per discovered link.
#
# Two matching targets, decided by the pattern's first character:
#   * a pattern starting with `/` is matched against the URL's **path + query**
#     (`/docs/*`, `/blog/*/2024*`);
#   * anything else is matched against the **whole normalized URL**
#     (`https://docs.example.com/*`, `*.pdf`).
# Matching is case-sensitive, because paths are.


def _pattern_targets(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    path = parts.path or "/"
    return url, f"{path}?{parts.query}" if parts.query else path


def matches_any(url: str, patterns: Sequence[str] | Iterable[str]) -> bool:
    """True when `url` matches at least one glob. An empty pattern list is
    False — callers decide what "no patterns" means for them."""
    full, path = _pattern_targets(url)
    for pattern in patterns or ():
        if not pattern:
            continue
        target = path if pattern.startswith("/") else full
        if fnmatch.fnmatchcase(target, pattern):
            return True
    return False


def is_allowed(url: str, include: Sequence[str] = (),
               exclude: Sequence[str] = ()) -> bool:
    """Apply `CrawlConfig.include_patterns` / `exclude_patterns`.

    An empty `include` list means "everything is in scope" — the alternative
    (empty means nothing) would make the default config crawl zero pages.
    **Exclude wins**: it is the safety valve (`/logout*`, `*.zip`,
    `/*/print-view`), and a safety valve that a broad include pattern can
    override is not one.
    """
    if exclude and matches_any(url, exclude):
        return False
    if include:
        return matches_any(url, include)
    return True
