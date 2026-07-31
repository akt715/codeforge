"""URL normalization, scope and pattern filtering.

`normalize_url` is the crawl's dedupe key, so there is one test per documented
rule in `urls.py`'s module docstring — a rule that changes without a test going
red is a rule that silently duplicates or silently loses pages.
"""

from __future__ import annotations

import pytest

from codeforge.crawl.urls import (DEFAULT_POLICY, MAX_URL_LENGTH,
                                  NormalizationPolicy, host_of, is_allowed,
                                  make_normalizer, matches_any, normalize_url,
                                  path_scope, registrable_suffix, same_site,
                                  strip_credentials, under_path_scope)

# ------------------------------------------------------- rule 1: scheme gate


@pytest.mark.parametrize("url", [
    "ftp://example.com/file", "mailto:a@b.com", "javascript:alert(1)",
    "data:text/html,<h1>x", "file:///etc/passwd", "gopher://h/1",
])
def test_non_http_schemes_are_dropped(url):
    assert normalize_url(url) == ""


def test_scheme_relative_url_needs_a_base():
    assert normalize_url("//cdn.example.com/x") == ""
    assert normalize_url("//cdn.example.com/x", "https://a.example/p") == \
        "https://cdn.example.com/x"


def test_relative_url_without_a_base_is_dropped_not_guessed():
    assert normalize_url("/docs/guide") == ""
    assert normalize_url("/docs/guide", "https://h.example/a/b") == \
        "https://h.example/docs/guide"


# ---------------------------------------------------- rule 2: credentials


def test_credentials_are_stripped_from_the_dedupe_key():
    assert normalize_url("https://user:s3cret@h.example/x") == "https://h.example/x"
    assert "s3cret" not in normalize_url("https://user:s3cret@h.example/x")


def test_strip_credentials_helper_leaves_credential_free_urls_alone():
    assert strip_credentials("https://h.example/x") == "https://h.example/x"
    assert strip_credentials("https://u:p@h.example/x") == "https://h.example/x"


# ---------------------------------------------------------- rule 3: case


def test_scheme_and_host_lowercase_but_path_does_not():
    assert normalize_url("HTTPS://Example.COM/Guide") == "https://example.com/Guide"


def test_case_differing_paths_stay_distinct():
    assert normalize_url("https://h.example/Guide") != normalize_url("https://h.example/guide")


# --------------------------------------------------------- rule 4: IDN


def test_idn_host_is_punycoded_so_both_spellings_are_one_url():
    unicode_form = normalize_url("https://bücher.example/x")
    ascii_form = normalize_url("https://" + "bücher".encode("idna").decode() + ".example/x")
    assert unicode_form.startswith("https://xn--")
    assert unicode_form == ascii_form


def test_unencodable_host_falls_back_to_lowercase_rather_than_dropping():
    # An over-long label cannot be IDNA-encoded; the URL must survive anyway.
    host = "ü" * 200
    assert normalize_url(f"https://{host}.example/x").startswith("https://")


# -------------------------------------------------- rule 5: default ports


def test_default_ports_are_stripped_and_others_kept():
    assert normalize_url("http://h.example:80/x") == "http://h.example/x"
    assert normalize_url("https://h.example:443/x") == "https://h.example/x"
    assert normalize_url("https://h.example:8443/x") == "https://h.example:8443/x"
    assert normalize_url("http://h.example:443/x") == "http://h.example:443/x"


# ----------------------------------------------------- rule 6: fragments


def test_fragments_are_dropped():
    assert normalize_url("https://h.example/docs#install") == "https://h.example/docs"
    assert normalize_url("https://h.example/docs#install") == \
        normalize_url("https://h.example/docs#usage")


def test_fragment_can_be_kept_by_policy_for_hashbang_sites():
    policy = NormalizationPolicy(drop_fragment=False)
    assert normalize_url("https://h.example/#!/page/2", policy=policy) == \
        "https://h.example/#!/page/2"


# ------------------------------------------------ rule 7: percent-encoding


def test_percent_escapes_are_uppercased_and_unreserved_ones_decoded():
    assert normalize_url("https://h.example/a%7euser") == "https://h.example/a~user"
    # %2F is reserved: decoding it would turn one path segment into two.
    assert normalize_url("https://h.example/a%2fb") == "https://h.example/a%2Fb"


def test_double_encoding_is_not_flattened():
    assert normalize_url("https://h.example/a%252Fb") == "https://h.example/a%252Fb"


# ------------------------------------------------- rule 8: dot segments


@pytest.mark.parametrize("path,expected", [
    ("/a/b/../c", "/a/c"),
    ("/a/./b", "/a/b"),
    ("/a/b/c/../../d", "/a/d"),
    ("/../../etc/passwd", "/etc/passwd"),
])
def test_dot_segments_are_resolved_and_cannot_escape_the_root(path, expected):
    assert normalize_url(f"https://h.example{path}") == f"https://h.example{expected}"


# ---------------------------------------------- rule 9: duplicate slashes


def test_duplicate_slashes_collapse():
    assert normalize_url("https://h.example/docs//guide///x") == \
        "https://h.example/docs/guide/x"


def test_slash_collapsing_can_be_turned_off():
    policy = NormalizationPolicy(collapse_slashes=False)
    assert normalize_url("https://h.example/a//b", policy=policy) == "https://h.example/a//b"


# ---------------------------------------------- rule 10: index filenames


@pytest.mark.parametrize("name", ["index.html", "index.htm", "index.php",
                                  "default.aspx", "INDEX.HTML"])
def test_directory_index_filenames_are_dropped(name):
    assert normalize_url(f"https://h.example/docs/{name}") == "https://h.example/docs"


def test_a_non_index_filename_is_kept():
    assert normalize_url("https://h.example/docs/home.html") == \
        "https://h.example/docs/home.html"


# ---------------------------------------------- rule 11: trailing slashes


def test_trailing_slash_is_stripped_from_non_root_paths():
    assert normalize_url("https://h.example/docs/") == "https://h.example/docs"
    assert normalize_url("https://h.example/docs/") == normalize_url("https://h.example/docs")


def test_root_path_is_always_a_single_slash():
    assert normalize_url("https://h.example") == "https://h.example/"
    assert normalize_url("https://h.example/") == "https://h.example/"
    assert normalize_url("https://h.example//") == "https://h.example/"


def test_index_html_and_bare_directory_and_trailing_slash_all_agree():
    keys = {normalize_url(u) for u in ("https://h.example/docs",
                                       "https://h.example/docs/",
                                       "https://h.example/docs/index.html")}
    assert keys == {"https://h.example/docs"}


def test_trailing_slash_stripping_can_be_disabled():
    policy = NormalizationPolicy(strip_trailing_slash=False)
    assert normalize_url("https://h.example/docs/", policy=policy) == \
        "https://h.example/docs/"


# ------------------------------------------- rule 12: tracking parameters


@pytest.mark.parametrize("param", [
    "utm_source=newsletter", "utm_campaign=spring", "utm_id=7", "gclid=abc",
    "fbclid=xyz", "ref=hn", "mc_cid=1", "msclkid=q", "_ga=GA1.2",
])
def test_tracking_parameters_are_removed(param):
    assert normalize_url(f"https://h.example/p?{param}") == "https://h.example/p"


def test_real_parameters_survive_alongside_tracking_ones():
    assert normalize_url("https://h.example/s?q=crawler&utm_source=x&page=3") == \
        "https://h.example/s?page=3&q=crawler"


def test_an_unknown_parameter_is_never_guessed_away():
    # `session` and `page` look like tracking to a heuristic; they are not.
    assert normalize_url("https://h.example/p?session=9") == "https://h.example/p?session=9"


def test_extra_tracking_params_can_be_added_per_site():
    policy = NormalizationPolicy(extra_tracking_params=frozenset({"sid"}))
    assert normalize_url("https://h.example/p?sid=9&q=1", policy=policy) == \
        "https://h.example/p?q=1"


# ------------------------------------------------ rule 13: parameter order


def test_query_parameters_are_sorted():
    assert normalize_url("https://h.example/p?b=2&a=1") == \
        normalize_url("https://h.example/p?a=1&b=2") == "https://h.example/p?a=1&b=2"


def test_repeated_keys_are_preserved_and_ordered():
    assert normalize_url("https://h.example/p?tag=b&tag=a") == \
        "https://h.example/p?tag=a&tag=b"


def test_sorting_can_be_disabled_for_order_sensitive_servers():
    policy = NormalizationPolicy(sort_query_params=False)
    assert normalize_url("https://h.example/p?b=2&a=1", policy=policy) == \
        "https://h.example/p?b=2&a=1"


# ------------------------------------------------ rule 14: empty markers


def test_empty_query_marker_is_dropped_but_an_empty_value_is_kept():
    assert normalize_url("https://h.example/p?") == "https://h.example/p"
    assert normalize_url("https://h.example/p?q=") == "https://h.example/p?q="


def test_a_query_that_is_all_tracking_leaves_no_question_mark():
    assert normalize_url("https://h.example/p?utm_source=a&utm_medium=b") == \
        "https://h.example/p"


# ---------------------------------------------------- rule 15: length cap


def test_over_long_urls_are_dropped_not_truncated():
    long_url = "https://h.example/" + "a" * MAX_URL_LENGTH
    assert normalize_url(long_url) == ""


def test_two_long_urls_sharing_a_prefix_are_not_collapsed():
    # If the cap truncated instead of dropping, these would become one key.
    base = "https://h.example/" + "a" * (MAX_URL_LENGTH + 10)
    assert normalize_url(base + "1") == normalize_url(base + "2") == ""


def test_length_cap_is_configurable():
    policy = NormalizationPolicy(max_length=30)
    assert normalize_url("https://h.example/" + "a" * 40, policy=policy) == ""


# ---------------------------------------------------------- robustness


@pytest.mark.parametrize("garbage", [
    "", "   ", "http://", "https://", "not a url at all", "http:///nohost",
    "://missing-scheme", "https://[not-an-ip/x",
])
def test_garbage_never_raises_and_normalizes_to_empty_or_a_string(garbage):
    result = normalize_url(garbage)
    assert isinstance(result, str)


def test_embedded_control_characters_are_stripped():
    assert normalize_url("https://h.example/a\r\n\tb") == "https://h.example/ab"


def test_absurdly_long_input_is_rejected_cheaply():
    assert normalize_url("https://h.example/" + "x" * (MAX_URL_LENGTH * 20)) == ""


def test_ipv6_literal_host_survives_with_its_brackets():
    assert normalize_url("https://[2606:4700::1111]:443/x") == "https://[2606:4700::1111]/x"


def test_normalization_is_idempotent():
    once = normalize_url("HTTP://Example.COM:80/a//b/../c/index.html?utm_source=x&b=2&a=1#f")
    assert normalize_url(once) == once


# ------------------------------------------------------------- normalizer


def test_make_normalizer_returns_the_single_argument_callable_the_queue_wants():
    normalize = make_normalizer()
    assert normalize("https://h.example/a/") == "https://h.example/a"
    assert normalize("") == ""


def test_default_policy_is_immutable():
    with pytest.raises(Exception):
        DEFAULT_POLICY.strip_trailing_slash = False       # type: ignore[misc]


# ------------------------------------------------------------------ scope


def test_host_of_normalizes_case_port_and_credentials():
    assert host_of("HTTPS://User:p@Example.COM:8443/x") == "example.com"
    assert host_of("nonsense") == ""


def test_same_site_is_exact_host_equality_by_default():
    root = "https://docs.example.com/"
    assert same_site("https://docs.example.com/a", root)
    assert not same_site("https://blog.example.com/a", root)
    assert not same_site("https://example.com/a", root)


def test_same_site_ignores_scheme_so_an_http_to_https_upgrade_stays_in_scope():
    assert same_site("http://h.example/a", "https://h.example/")


def test_follow_subdomains_admits_subdomains_and_the_apex():
    root = "https://www.example.com/"
    assert same_site("https://docs.example.com/a", root, follow_subdomains=True)
    assert same_site("https://example.com/a", root, follow_subdomains=True)
    assert not same_site("https://example.com.evil.net/a", root, follow_subdomains=True)
    assert not same_site("https://notexample.com/a", root, follow_subdomains=True)


def test_registrable_suffix_drops_a_leading_www_only():
    assert registrable_suffix("www.example.com") == "example.com"
    assert registrable_suffix("docs.example.com") == "docs.example.com"


# -------------------------------------------------------------- path scope


@pytest.mark.parametrize("root", [
    "https://example.com", "https://example.com/", "https://example.com/index.html",
    "https://example.com/?utm_source=x",
])
def test_a_bare_host_root_has_no_path_scope_so_the_whole_site_is_crawled(root):
    """The "crawl the whole site" gesture. Every one of these normalizes to the
    host root, and a path scope derived from it would be a scope of nothing."""
    assert path_scope(root) == ""


def test_a_section_root_scopes_the_crawl_to_that_section():
    assert path_scope("https://beam.apache.org/documentation/") == "/documentation"
    assert path_scope("https://beam.apache.org/documentation") == "/documentation"
    assert path_scope("https://h.example/docs/guide/") == "/docs/guide"


def test_a_document_root_scopes_the_crawl_to_its_directory():
    """Pasting a page means "this section", not "this one file" — scoping to
    the file itself would produce a one-page crawl."""
    assert path_scope("https://h.example/docs/guide.html") == "/docs"
    assert path_scope("https://h.example/docs/guide.PDF") == "/docs"
    # A document at the host root: its directory *is* the whole site.
    assert path_scope("https://h.example/about.html") == ""


def test_a_versioned_directory_whose_name_contains_a_dot_scopes_to_itself():
    """Guards the exact-suffix rule against the tempting "a dot means a file"
    heuristic, which would silently widen versioned docs roots — the single most
    common reason to paste a deep URL — back to the whole host."""
    assert path_scope("https://docs.python.org/3.12/") == "/3.12"
    assert path_scope("https://h.example/en/v2.0/") == "/en/v2.0"


@pytest.mark.parametrize("root", ["", "javascript:alert(1)", "not a url"])
def test_an_unusable_root_has_no_path_scope(root):
    assert path_scope(root) == ""


def test_under_path_scope_matches_whole_segments_only():
    """`startswith` would swallow `/documentation-archive`, which is a different
    section of the site and not what the operator pointed at."""
    assert under_path_scope("https://h.example/documentation", "/documentation")
    assert under_path_scope("https://h.example/documentation/", "/documentation")
    assert under_path_scope("https://h.example/documentation/triggers", "/documentation")
    assert not under_path_scope("https://h.example/documentation-archive", "/documentation")
    assert not under_path_scope("https://h.example/blog/x", "/documentation")


def test_an_empty_path_scope_admits_everything():
    assert under_path_scope("https://h.example/anything/at/all", "")


def test_path_scope_is_case_sensitive_because_paths_are():
    assert not under_path_scope("https://h.example/Documentation/x", "/documentation")


# ------------------------------------------------------- include/exclude


def test_patterns_are_globs_against_the_whole_url():
    assert matches_any("https://h.example/docs/a", ["https://h.example/docs/*"])
    assert not matches_any("https://h.example/blog/a", ["https://h.example/docs/*"])


def test_a_leading_slash_matches_the_path_only():
    assert matches_any("https://h.example/docs/guide", ["/docs/*"])
    assert not matches_any("https://h.example/blog/guide", ["/docs/*"])


def test_glob_star_crosses_path_separators():
    assert matches_any("https://h.example/a/b/c/d", ["/a/*d"])


def test_a_path_pattern_can_match_the_query_too():
    assert matches_any("https://h.example/s?q=1&print=yes", ["/s?*print=yes*"])


def test_regex_syntax_is_not_interpreted():
    # Globs, not regexes: `.*` is a literal dot followed by any run.
    assert not matches_any("https://h.example/docs", ["/docs.*"])
    assert matches_any("https://h.example/docs.html", ["/docs.*"])


def test_empty_include_means_everything_is_in_scope():
    assert is_allowed("https://h.example/anything")


def test_include_restricts_and_exclude_wins_over_include():
    assert is_allowed("https://h.example/docs/a", include=["/docs/*"])
    assert not is_allowed("https://h.example/blog/a", include=["/docs/*"])
    assert not is_allowed("https://h.example/docs/secret", include=["/docs/*"],
                          exclude=["*secret*"])


def test_exclude_alone_blocks_only_what_it_names():
    assert not is_allowed("https://h.example/logout", exclude=["/logout*"])
    assert is_allowed("https://h.example/docs", exclude=["/logout*"])


def test_empty_pattern_strings_are_ignored_not_treated_as_match_all():
    assert not matches_any("https://h.example/x", ["", None])  # type: ignore[list-item]
