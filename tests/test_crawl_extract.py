"""Crawler HTML extraction: structure, metadata, and boilerplate removal.

The assertions are written in terms of what a retrieval index needs rather than
what a parser emits: a heading path that survives into chunk breadcrumbs, a
table that still reads as rows and columns once it is text, a code block whose
indentation is intact, and — the expensive one — page furniture that does *not*
arrive once per page of the crawled host.
"""

from __future__ import annotations

from codeforge.crawl.extract import (BoilerplatePolicy, BoilerplateProfile,
                                     ExtractionLimits, PageExtractor,
                                     extract_page)
from codeforge.knowledge import html_to_markdown_text

BASE = "https://docs.acme.com/guide/leave"


# --------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------


def test_heading_levels_and_outline_order():
    page = extract_page("""
        <main>
          <h1>Leave</h1>
          <p>Intro.</p>
          <h2 id="accrual">Accrual</h2>
          <p>Days accrue monthly.</p>
          <h3>Carry over</h3>
          <p>Five days.</p>
          <h2>Requests</h2>
        </main>""", BASE)

    assert "# Leave" in page.markdown
    assert "## Accrual" in page.markdown
    assert "### Carry over" in page.markdown

    assert [(h.level, h.text) for h in page.outline] == [
        (1, "Leave"), (2, "Accrual"), (3, "Carry over"), (2, "Requests"),
    ]
    # An explicit id is a real fragment a citation can link to; a slug is the
    # fallback guess.
    assert [h.anchor for h in page.outline] == ["leave", "accrual", "carry-over", "requests"]


def test_duplicate_heading_text_gets_distinct_anchors():
    page = extract_page("<main><h2>Notes</h2><p>a</p><h2>Notes</h2><p>b</p></main>", BASE)
    assert [h.anchor for h in page.outline] == ["notes", "notes-2"]


def test_nested_lists_keep_their_nesting():
    page = extract_page("""
        <main>
          <ul>
            <li>Fruit
              <ul><li>Apple</li><li>Pear</li></ul>
            </li>
            <li>Veg</li>
          </ul>
          <ol start="2"><li>Second</li><li>Third
            <ol><li>Inner</li></ol>
          </li></ol>
        </main>""", BASE)

    lines = page.markdown.splitlines()
    assert "- Fruit" in lines
    assert "  - Apple" in lines and "  - Pear" in lines
    assert "- Veg" in lines
    assert "2. Second" in lines and "3. Third" in lines
    assert "  1. Inner" in lines


def test_table_becomes_a_markdown_pipe_table():
    page = extract_page("""
        <main><table>
          <thead><tr><th>Grade</th><th>Days</th></tr></thead>
          <tbody>
            <tr><td>Junior</td><td>25</td></tr>
            <tr><td>Senior | Lead</td><td>30</td></tr>
          </tbody>
        </table></main>""", BASE)

    assert "| Grade | Days |" in page.markdown
    assert "| --- | --- |" in page.markdown
    assert "| Junior | 25 |" in page.markdown
    # A literal pipe in a cell must not split the row.
    assert r"| Senior \| Lead | 30 |" in page.markdown


def test_table_without_header_cells_promotes_the_first_row():
    page = extract_page("<main><table><tr><td>a</td><td>b</td></tr>"
                        "<tr><td>c</td><td>d</td></tr></table></main>", BASE)
    rows = [ln for ln in page.markdown.splitlines() if ln.startswith("|")]
    assert rows[0] == "| a | b |"
    assert rows[1] == "| --- | --- |"
    assert rows[2] == "| c | d |"


def test_fenced_code_keeps_language_and_indentation():
    page = extract_page("""
        <main>
          <pre><code class="language-python">def leave(days):
    if days &gt; 25:
        return "no"
    return "yes"
</code></pre>
        </main>""", BASE)

    assert "```python" in page.markdown
    body = page.markdown.split("```python\n", 1)[1].split("\n```", 1)[0]
    assert body.splitlines() == [
        "def leave(days):",
        "    if days > 25:",
        '        return "no"',
        '    return "yes"',
    ]


def test_code_language_from_pygments_highlight_class():
    page = extract_page('<main><div class="highlight-yaml"><pre>a: 1</pre></div>'
                        '<pre class="brush: sql">select 1</pre></main>', BASE)
    # `highlight-yaml` sits on the wrapper, `brush:` on the <pre> itself.
    assert "```sql\nselect 1\n```" in page.markdown
    assert "a: 1" in page.markdown


def test_blockquote_and_inline_formatting():
    page = extract_page("<main><blockquote><p>Ask <strong>HR</strong> first.</p>"
                        "</blockquote><p>Use <code>leave()</code>.</p></main>", BASE)
    assert "> Ask **HR** first." in page.markdown
    assert "`leave()`" in page.markdown


def test_images_and_links_are_absolutised():
    page = extract_page('<main><p><img src="../img/chart.png" alt="Accrual chart">'
                        ' See the <a href="/policies/leave">leave policy</a>.</p></main>',
                        BASE)

    assert "![Accrual chart](https://docs.acme.com/img/chart.png)" in page.markdown
    assert "[leave policy](https://docs.acme.com/policies/leave)" in page.markdown
    assert page.images == ["https://docs.acme.com/img/chart.png"]


# --------------------------------------------------------------------------
# Metadata and the crawl frontier
# --------------------------------------------------------------------------


META_PAGE = """
<html lang="en-GB">
<head>
  <title>Leave policy | Acme</title>
  <meta name="description" content="How leave accrues at Acme.">
  <link rel="canonical" href="https://acme.com/hr/leave">
  <meta property="article:modified_time" content="2026-07-02T09:30:00Z">
  <meta name="author" content="People Team">
</head>
<body><main><h1>Leave</h1><p>Body text.</p></main></body></html>
"""


def test_metadata_is_extracted():
    page = extract_page(META_PAGE, BASE)

    assert page.title == "Leave policy | Acme"
    assert page.description == "How leave accrues at Acme."
    assert page.canonical_url == "https://acme.com/hr/leave"
    assert page.language == "en-GB"
    assert page.last_modified == "2026-07-02T09:30:00Z"
    assert page.author == "People Team"


def test_metadata_falls_back_to_open_graph():
    page = extract_page("""
        <html><head>
          <meta property="og:title" content="Leave">
          <meta property="og:description" content="OG description">
          <meta property="og:locale" content="fr_FR">
          <meta property="og:url" content="/hr/leave">
        </head><body><p>x</p></body></html>""", BASE)

    assert page.title == "Leave"
    assert page.description == "OG description"
    assert page.language == "fr-FR"       # og:locale spelling normalised
    assert page.canonical_url == "https://docs.acme.com/hr/leave"


def test_relative_canonical_is_resolved_against_the_page():
    page = extract_page('<html><head><link rel="canonical" href="../leave">'
                        "</head><body><p>x</p></body></html>", BASE)
    assert page.canonical_url == "https://docs.acme.com/leave"


def test_outbound_links_include_navigation_and_are_deduped():
    """The prose drops the nav; the crawl frontier must not, or the crawler
    never finds the rest of the site."""
    page = extract_page("""
        <html><body>
          <nav><a href="/docs">Docs</a> <a href="/pricing">Pricing</a></nav>
          <main><p><a href="/docs">Docs again</a>
            <a href="/docs#section">Same page, other anchor</a>
            <a href="https://other.com/x">Off-site</a>
            <a href="mailto:hr@acme.com">HR</a>
            <a href="javascript:void(0)">Print</a></p></main>
        </body></html>""", BASE)

    assert page.links == [
        "https://docs.acme.com/docs",          # nav link, deduped with the prose one
        "https://docs.acme.com/pricing",
        "https://other.com/x",
    ]
    # …and the addresses that are answers rather than pages stay in the prose.
    assert "[HR](mailto:hr@acme.com)" in page.markdown
    assert "Pricing" not in page.markdown


# --------------------------------------------------------------------------
# Boilerplate removal
# --------------------------------------------------------------------------


def test_attribute_heuristics_drop_furniture_without_semantic_tags():
    """The site that never adopted <nav>/<aside>: everything is a <div>."""
    page = extract_page("""
        <body>
          <div id="cookie-banner"><p>We use cookies to improve your experience.</p></div>
          <div class="ad-slot"><p>Buy Acme Pro today</p></div>
          <div class="col-3 sidebar"><p>Recent posts about widgets</p></div>
          <div class="breadcrumbs"><p>Home &gt; HR &gt; Leave</p></div>
          <div class="share-buttons"><p>Tweet this</p></div>
          <div class="newsletter"><p>Subscribe to our mailing list</p></div>
          <div class="related-posts"><p>You may also like holiday pay</p></div>
          <div class="pagination"><p>Previous Next</p></div>
          <div class="content"><h1>Leave</h1><p>Staff get 25 days of leave.</p></div>
        </body>""", BASE)

    assert "Staff get 25 days" in page.markdown
    for furniture in ("cookies", "Buy Acme Pro", "Recent posts", "Home >", "Tweet",
                      "Subscribe", "You may also like", "Previous Next"):
        assert furniture not in page.markdown, f"{furniture!r} is furniture"


def test_the_pattern_list_is_auditable():
    """Every heuristic states what it is for and what it might eat — the point
    of keeping the list a module constant rather than a regex buried in code."""
    from codeforge.crawl.extract import DEFAULT_BOILERPLATE_PATTERNS

    assert len(DEFAULT_BOILERPLATE_PATTERNS) >= 10
    for pattern in DEFAULT_BOILERPLATE_PATTERNS:
        assert pattern.name and pattern.pattern
        assert len(pattern.why) > 40, f"{pattern.name} has no stated rationale"


def test_attribute_patterns_respect_word_boundaries():
    """'ad' must not eat 'header', 'gradient' or 'read-more-content'."""
    policy = BoilerplatePolicy()
    assert policy.looks_like_furniture({"class": "ad-slot"})
    assert policy.looks_like_furniture({"id": "sidebar"})
    assert not policy.looks_like_furniture({"class": "gradient-header-image"})
    assert not policy.looks_like_furniture({"class": "readable"})
    assert not policy.looks_like_furniture({})


def test_policy_is_injectable():
    """A site where a default pattern misfires is re-tuned by passing a policy,
    not by editing the extractor."""
    html = ('<body><div class="promo"><p>Our pricing promotion details here.</p></div>'
            '<div class="content"><p>Real content that is long enough to matter.</p>'
            "</div></body>")
    assert "pricing promotion" not in extract_page(html, BASE).markdown

    narrow = BoilerplatePolicy(patterns=())      # trust nothing but the tags
    assert "pricing promotion" in extract_page(html, BASE, policy=narrow).markdown


def test_main_is_preferred_over_everything_around_it():
    page = extract_page("""
        <body>
          <div class="intro"><p>Marketing copy that is quite long and would
             otherwise score well on any density measure at all.</p></div>
          <main><h1>Leave</h1><p>Staff get 25 days.</p></main>
          <div class="promo"><p>More marketing copy of considerable length.</p></div>
        </body>""", BASE)

    assert "Staff get 25 days" in page.markdown
    assert "Marketing copy" not in page.markdown
    assert "More marketing" not in page.markdown


def test_role_main_and_single_article_are_also_honoured():
    role = extract_page('<body><div class="x"><p>junk</p></div>'
                        '<div role="main"><p>The real content lives here.</p></div></body>',
                        BASE)
    assert "The real content" in role.markdown and "junk" not in role.markdown

    article = extract_page("<body><div><p>junk</p></div>"
                           "<article><p>The real content lives here.</p></article></body>",
                           BASE)
    assert "The real content" in article.markdown and "junk" not in article.markdown


def test_density_fallback_finds_content_without_semantic_markup():
    """No <main>, no <article>, no helpful class names — only the text-to-markup
    ratio is left. Documented failure mode: this is a guess, not a proof."""
    noise = "".join(f'<li><a href="/p{i}">Page {i}</a></li>' for i in range(40))
    page = extract_page(f"""
        <body>
          <div class="col-1"><ul>{noise}</ul></div>
          <div class="col-2">
            <p>Employees accrue leave at two days per month, capped at twenty five
               days per year. Unused days may be carried over into the first
               quarter of the following year, after which they lapse.</p>
            <p>Requests are approved by the line manager and recorded in the HR
               system within five working days of submission.</p>
          </div>
        </body>""", BASE)

    assert "accrue leave at two days per month" in page.markdown
    assert "Page 7" not in page.markdown        # the link farm lost on density


def test_density_fallback_keeps_the_whole_body_when_no_subtree_dominates():
    """The guard against the fallback's worst failure: when the winner holds only
    a slice of the page, keeping the furniture beats losing half the article."""
    page = extract_page("""
        <body>
          <div><p>The first half of the article is in its own container and runs
             for a couple of sentences before the markup changes.</p></div>
          <div><p>The second half of the article sits in a sibling container that
             the density scan would otherwise have to choose between.</p></div>
        </body>""", BASE)

    assert "first half of the article" in page.markdown
    assert "second half of the article" in page.markdown


# --------------------------------------------------------------------------
# Cross-page repeated blocks
# --------------------------------------------------------------------------


def _synthetic_host(n: int) -> list[str]:
    """A host whose sidebar is a `<div class="col-3">` — invisible to both the
    tag pass and the attribute pass, and identical on every page."""
    sidebar = ('<div class="col-3"><p>Acme Corp. Registered in England no. 12345. '
               "All rights reserved. Contact the helpdesk on extension 400.</p></div>")
    return [f"<body><div class=\"col-9\"><h1>Page {i}</h1>"
            f"<p>Unique body text for page number {i} which is long enough to keep.</p>"
            f"</div>{sidebar}</body>" for i in range(n)]


def test_repeated_blocks_are_stripped_once_the_profile_has_evidence():
    profile = BoilerplateProfile(min_pages=3, strip_ratio=0.6)
    extractor = PageExtractor(profile=profile)

    pages = [extractor.extract(html, f"https://acme.com/p{i}")
             for i, html in enumerate(_synthetic_host(6))]

    # Warm-up is the honest cost: the first pages carry the sidebar.
    assert "Registered in England" in pages[0].markdown
    # Once it has recurred on enough pages it is recognised and dropped.
    assert "Registered in England" not in pages[-1].markdown
    # …and the page's own content is untouched.
    assert "Unique body text for page number 5" in pages[-1].markdown


def test_profile_is_incremental_and_survives_a_round_trip():
    """A 100k-page crawl cannot hold its pages, so the profile holds fingerprints
    only — and can be persisted between job runs without re-parsing anything."""
    profile = BoilerplateProfile(min_pages=2)
    for i, html in enumerate(_synthetic_host(4)):
        extract_page(html, f"https://acme.com/p{i}", profile=profile)

    assert profile.pages_seen == 4
    assert any(count >= 4 for count in profile.counts.values())

    restored = BoilerplateProfile.from_dict(profile.to_dict())
    assert restored.pages_seen == 4
    assert restored.counts == profile.counts

    page = extract_page(_synthetic_host(1)[0], "https://acme.com/new", profile=restored)
    assert "Registered in England" not in page.markdown


def test_profile_evicts_singletons_when_it_grows_too_large():
    profile = BoilerplateProfile(max_tracked=3)
    profile.record(["a", "b", "c"])
    profile.record(["a", "d", "e"])          # 5 distinct > max_tracked -> evict
    assert set(profile.counts) == {"a"}
    assert profile.pages_seen == 2


def test_a_profile_from_one_page_never_strips_anything():
    profile = BoilerplateProfile(min_pages=3)
    page = extract_page(_synthetic_host(1)[0], "https://acme.com/p0", profile=profile)
    assert "Registered in England" in page.markdown


# --------------------------------------------------------------------------
# Hostile and broken input
# --------------------------------------------------------------------------


def test_malformed_html_does_not_raise():
    """Real crawled pages are broken; partial content beats an exception ending
    a job that has 99,999 pages left to fetch."""
    broken = [
        "<html><body><p>Unclosed paragraph<div>and a div<table><tr><td>cell",
        "<p>text</p></div></span></body></html>",          # stray closers
        "<ul><li>one<li>two<li>three",                     # never closed
        '<a href="/x">link<a href="/y">nested link</a>',   # invalid nesting
        "<!-- comment only -->",
        "<table><tr><td>a</td></table></tr></td>",
        "<h1>Title<h2>Subtitle",
        "<p>&nbsp;&amp;&#x41;&notarealentity;</p>",
        "<<>><p>angle soup</p>>><",
        "",
        "   ",
    ]
    for html in broken:
        page = extract_page(html, BASE)
        assert isinstance(page.markdown, str)

    assert "cell" in extract_page(broken[0], BASE).markdown
    assert extract_page(broken[2], BASE).markdown.count("- ") == 3


def test_hostile_nesting_and_size_are_bounded():
    deep = "<div>" * 5000 + "<p>needle</p>" + "</div>" * 5000
    page = extract_page(deep, BASE)
    assert page.truncated is True               # bounded, not crashed

    limits = ExtractionLimits(max_output_chars=200)
    big = "<body>" + "".join(f"<p>Paragraph number {i} of many.</p>"
                             for i in range(500)) + "</body>"
    capped = extract_page(big, BASE, limits=limits)
    assert len(capped.markdown) < 1000 and capped.truncated is True

    tiny = extract_page("<p>" + "x" * 10_000 + "</p>",
                        BASE, limits=ExtractionLimits(max_html_chars=100))
    assert tiny.truncated is True


def test_data_uri_images_are_dropped():
    """Megabytes of inlined base64 with no address worth citing."""
    page = extract_page('<main><p><img src="data:image/png;base64,AAAA" alt="chart">'
                        "Text.</p></main>", BASE)
    assert "data:image" not in page.markdown
    assert page.images == []


def test_no_base_url_leaves_relative_links_relative():
    """Same rule as the upload path: an invented absolute address is worse than
    an honest relative one."""
    page = extract_page('<main><p><a href="/policies/leave">leave policy</a></p></main>')
    assert "[leave policy](/policies/leave)" in page.markdown


# --------------------------------------------------------------------------
# The shared extractor is not disturbed
# --------------------------------------------------------------------------


def test_existing_html_to_markdown_text_is_unchanged():
    """The crawler got a richer parser; the upload/Confluence/Drive path kept the
    one it had. Its contract is asserted here too so a change to the shared
    helpers cannot pass by only running the crawl tests."""
    text = html_to_markdown_text(
        '<html><head><title>T</title></head><body><nav><a href="/">Home</a></nav>'
        '<main><p>See the <a href="/policies/leave">leave policy</a>.</p></main>'
        "<footer>Privacy</footer></body></html>",
        base_url="https://intranet.acme.com/hr")

    assert "[leave policy](https://intranet.acme.com/policies/leave)" in text
    assert "Home" not in text and "Privacy" not in text
    assert html_to_markdown_text('<p><a href="/x">y</a></p>') == "[y](/x)"


def test_both_extractors_make_the_same_call_about_a_link():
    """The shared judgement, exercised from both sides: an in-page jump is not
    worth its address, a mailto: is."""
    html = '<main><p><a href="#faq">the FAQ</a> or <a href="mailto:hr@acme.com">HR</a></p></main>'

    crawled = extract_page(html, BASE).markdown
    uploaded = html_to_markdown_text(html, base_url=BASE)

    for text in (crawled, uploaded):
        assert "](#faq)" not in text and "the FAQ" in text
        assert "[HR](mailto:hr@acme.com)" in text


# --------------------------------------------------------------------------
# Salvage: rolling back an attribute rule that fired on the article
# --------------------------------------------------------------------------


def test_article_wrapped_in_a_furniture_named_class_is_not_lost():
    """The bug this exists for, reduced to its shape.

    Apache Beam's documentation wraps every article in
    `<div class="body__contained body__section-nav ...">`. The `site-chrome`
    pattern matches the bare token `nav` there, so the whole page was dropped
    and 24 of 30 crawled pages indexed as zero words — http 200, no error, no
    log line. Furniture sits beside an article; it does not contain one.
    """
    body = " ".join(f"Iceberg tables are read by IcebergIO sentence {i}."
                    for i in range(40))
    page = extract_page(
        f'<body><div class="container-main-content">'
        f'<div class="body__contained body__section-nav">'
        f"<h1>Apache Iceberg I/O connector</h1><p>{body}</p>"
        f"</div></div></body>", BASE)

    assert "# Apache Iceberg I/O connector" in page.markdown
    assert "IcebergIO sentence 39." in page.markdown
    assert page.salvaged is True


def test_a_page_that_really_is_mostly_furniture_is_still_stripped():
    """The other half of the trade: little output is not on its own evidence of
    a misclassification, so salvage must not fire on a page whose furniture is
    many small blocks that were each correctly rejected."""
    page = extract_page("""
        <body>
          <div id="cookie-banner"><p>We use cookies to improve your experience here.</p></div>
          <div class="newsletter"><p>Subscribe to our mailing list for weekly updates.</p></div>
          <div class="related-posts"><p>You may also like our holiday pay explainer.</p></div>
          <div class="share-buttons"><p>Tweet this article to your followers now.</p></div>
          <div class="content"><h1>Leave</h1><p>Staff get 25 days.</p></div>
        </body>""", BASE)

    assert "Staff get 25 days." in page.markdown
    assert page.salvaged is False
    for furniture in ("cookies", "Subscribe", "You may also like", "Tweet"):
        assert furniture not in page.markdown


def test_salvage_leaves_the_repeated_block_profile_in_force():
    """Salvage rolls back the `class`-attribute guess only. A block the profile
    has watched repeat across the host has real evidence behind it, so it stays
    stripped even when the attribute pass is stood down."""
    def article(page: int) -> str:
        return " ".join(f"Body sentence {n} of page {page} about widgets."
                        for n in range(40))

    footer = ("<div class=\"col-3\"><p>Acme Corp. Registered in England no. 12345. "
              "All rights reserved. Contact the helpdesk on extension 400.</p></div>")
    pages = [f'<body><div class="wrapper__section-nav"><h1>Page {i}</h1>'
             f"<p>{article(i)}</p></div>{footer}</body>" for i in range(6)]

    extractor = PageExtractor(profile=BoilerplateProfile(min_pages=3, strip_ratio=0.6))
    rendered = [extractor.extract(html, f"https://acme.com/p{i}")
                for i, html in enumerate(pages)]

    assert rendered[-1].salvaged is True
    assert "Body sentence 39 of page 5" in rendered[-1].markdown
    assert "Registered in England" not in rendered[-1].markdown
