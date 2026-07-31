"""HTML → structured markdown for the website crawler.

Why this is a second parser and not an extension of `_TextFromHTML`
------------------------------------------------------------------
`codeforge.knowledge.html_to_markdown_text` is a *streaming* parser: it emits
text as tags arrive and never holds a tree. That design is right for what it
does (uploads, Confluence storage format, Drive exports) and it is depended on
by four ingestion paths, so its output is a contract we do not get to move.

It also cannot do what a crawler needs, and not for want of effort:

* a markdown **table** needs the column count of the header row before the
  first data row can be written — that is a tree question, not a stream one;
* **nested lists** need to know how deep the current `<li>` sits;
* **main-content detection** and the **text-to-markup density** fallback are
  whole-subtree measurements — you cannot score a subtree you have already
  thrown away;
* **repeated-block detection** fingerprints blocks, which means knowing where a
  block begins and ends.

So this module builds a small DOM (`_Node`) and renders from it. What is shared
stays shared: URL absolutisation (`_absolute_href`) and the "is this link worth
its address?" rule (`_link_adds_information`) are imported from
`codeforge.knowledge` rather than re-implemented, so a crawled page and an
uploaded page make the same call about the same anchor. They are underscore
names; importing them across modules is deliberate — one implementation of that
judgement is worth more than the privacy convention.

Dependencies: stdlib only. `html.parser` is lenient by design (it never raises
on malformed markup, it just hands you the tokens it found), which is exactly
the property a crawler wants. A real parser (lxml/BeautifulSoup) would give
better recovery on badly nested tables and correct `<template>`/foreign-content
handling; the argument for adding one is real but not strong enough to put a C
extension into the install path of every deployment, so the recovery rules that
matter are implemented here (see `_DOMBuilder`).

Everything that is *policy* — which attribute patterns look like furniture,
which blocks repeat across a host, how big a page may be — is injected
(`BoilerplatePolicy`, `BoilerplateProfile`, `ExtractionLimits`), so a site with
unusual markup can be re-tuned without editing this file.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse

# Shared with the upload/Confluence/Drive path on purpose — see module docstring.
from codeforge.knowledge import _absolute_href as absolute_href
from codeforge.knowledge import _link_adds_information as link_adds_information

__all__ = [
    "BoilerplatePattern",
    "BoilerplatePolicy",
    "BoilerplateProfile",
    "ExtractedPage",
    "ExtractionLimits",
    "Heading",
    "PageExtractor",
    "DEFAULT_BOILERPLATE_PATTERNS",
    "extract_page",
]


# --------------------------------------------------------------------------
# Tag vocabulary
# --------------------------------------------------------------------------

# Elements with no closing tag. Pushing these on the open-element stack is the
# single most common way a hand-rolled HTML tree ends up with the rest of the
# document nested inside an <img>.
VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
})

# Rendered as a block: forces a paragraph break around it.
BLOCK_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "body", "center", "details",
    "div", "dd", "dl", "dt", "fieldset", "figcaption", "figure", "footer",
    "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr",
    "html", "li", "main", "nav", "ol", "p", "pre", "section", "summary",
    "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
})

HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")

# Content-free markup, or content the reader of a knowledge base cannot use.
# `head` is walked separately for metadata before it is dropped from the body.
DEFAULT_DROP_TAGS = frozenset({
    "script", "style", "noscript", "template", "svg", "canvas", "iframe",
    "object", "embed", "map", "audio", "video", "select", "option", "button",
    "input", "textarea", "label", "head", "link", "meta", "title", "base",
    # Page furniture, same rationale as `_TextFromHTML.SKIP`: kept, it becomes
    # one near-identical chunk per page of the site and competes with content.
    "nav", "header", "footer", "aside", "form",
})

# Start tags that implicitly close a still-open element of another kind. HTML5
# has a much longer list; these are the ones that actually occur in the wild and
# that, unhandled, swallow the rest of a document into one cell or list item.
_IMPLICIT_CLOSE: dict[str, frozenset[str]] = {
    "li": frozenset({"li"}),
    "dt": frozenset({"dt", "dd"}),
    "dd": frozenset({"dt", "dd"}),
    "tr": frozenset({"tr", "td", "th"}),
    "td": frozenset({"td", "th"}),
    "th": frozenset({"td", "th"}),
    "thead": frozenset({"thead", "tbody", "tfoot"}),
    "tbody": frozenset({"thead", "tbody", "tfoot"}),
    "tfoot": frozenset({"thead", "tbody", "tfoot"}),
    "p": frozenset({"p"}),
    "option": frozenset({"option"}),
}

# How far up the open-element stack an implicit close may reach. Without this a
# second `<li>` inside a nested `<ul>` would close the *outer* `<li>` and flatten
# the nesting — the single most common way hand-rolled parsers lose list depth.
_IMPLICIT_SCOPE: dict[str, frozenset[str]] = {
    "li": frozenset({"ul", "ol", "menu", "dir"}),
    "dt": frozenset({"dl"}),
    "dd": frozenset({"dl"}),
    "tr": frozenset({"table"}),
    "td": frozenset({"table"}),
    "th": frozenset({"table"}),
    "thead": frozenset({"table"}),
    "tbody": frozenset({"table"}),
    "tfoot": frozenset({"table"}),
    "option": frozenset({"select", "datalist"}),
}

# A block start tag closes an open <p>, but only within the same container.
_P_SCOPE = frozenset({"div", "section", "article", "main", "aside", "blockquote",
                      "li", "td", "th", "figure", "form", "body"})

# Inline formatting worth keeping in markdown. Anything not listed and not a
# block tag is treated as inline and transparent (a `<span>` or an unknown
# custom element must not eat its children).
_EMPHASIS = {"strong": "**", "b": "**", "em": "*", "i": "*"}

# Containers eligible to be the main-content root under the density fallback.
_DENSITY_CANDIDATES = frozenset({
    "div", "section", "article", "main", "td", "body", "dl", "ul", "ol",
})


# --------------------------------------------------------------------------
# Boilerplate policy: attribute heuristics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BoilerplatePattern:
    """One auditable id/class heuristic.

    `why` is not decoration. A pattern list like this rots into folklore within
    two quarters unless every entry states what it is for and what it might eat
    by mistake, so that a site where it misfires can be re-tuned by someone who
    was not there when it was written.
    """

    name: str
    pattern: str
    why: str


# Matched against the element's `id` + `class` + `data-testid` + `role`,
# lowercased, with alphanumeric boundaries applied automatically — so "ad"
# matches `ad-slot` and `slot ad` but not "header", "gradient" or "read".
DEFAULT_BOILERPLATE_PATTERNS: tuple[BoilerplatePattern, ...] = (
    BoilerplatePattern(
        "cookie-consent",
        r"cookie(?:[-_ ]?(?:banner|bar|notice|consent|popup|law))?"
        r"|consent(?:[-_ ]?(?:banner|manager|modal|bar))?|gdpr|ccpa|onetrust",
        "Consent overlays appear on every page of a jurisdiction-compliant site "
        "and say nothing about it. Risk: a genuine cookie-policy page is mostly "
        "made of blocks that match, so such a page can extract to near-nothing.",
    ),
    BoilerplatePattern(
        "advertising",
        r"ads?|adsense|advert(?:isement|ising)?|adslot|adunit|dfp|doubleclick"
        r"|taboola|outbrain|sponsored|sponsorship",
        "Ad slots carry no page content and often carry unrelated keywords that "
        "poison retrieval. Risk: an 'ad' token is also short for 'add' in some "
        "component libraries (`ad-button`), which would drop a real control.",
    ),
    BoilerplatePattern(
        "sidebar",
        r"side[-_ ]?bar|side[-_ ]?nav|sidenav|rail|widget[-_ ]?area|secondary"
        r"|complementary|left[-_ ]?col(?:umn)?|right[-_ ]?col(?:umn)?",
        "Sidebars repeat site-wide. Risk: 'secondary' is also used for a "
        "secondary *content* column on two-column article layouts.",
    ),
    BoilerplatePattern(
        "breadcrumb",
        r"breadcrumbs?|crumbs?|you[-_ ]?are[-_ ]?here",
        "Breadcrumbs duplicate the heading path the outline already carries, in "
        "a form that reads as prose ('Home > Docs > Leave') and pollutes chunks.",
    ),
    BoilerplatePattern(
        "share",
        r"share|sharing|share[-_ ]?buttons?|social(?:[-_ ]?(?:links|share|icons|media))?"
        r"|addthis|sharethis|follow[-_ ]?us",
        "Share widgets contribute the words 'Tweet Share Email' to every chunk. "
        "Risk: 'share' also appears in finance content (`share-price`).",
    ),
    BoilerplatePattern(
        "newsletter",
        r"newsletter|subscribe|subscription[-_ ]?(?:form|box)|mailing[-_ ]?list"
        r"|email[-_ ]?(?:capture|signup)|sign[-_ ]?up[-_ ]?form",
        "Signup blocks are calls to action, not answers. Deliberately narrow: "
        "bare 'signup' is excluded because a signup *documentation* page uses it.",
    ),
    BoilerplatePattern(
        "related-posts",
        r"related(?:[-_ ]?(?:posts?|articles?|content|links?|reading))?"
        r"|recommend(?:ed|ations?)?|more[-_ ]?(?:from|stories|articles)"
        r"|you[-_ ]?may[-_ ]?also[-_ ]?like|popular[-_ ]?posts?|trending",
        "Teaser lists of other pages. They will be crawled on their own; kept "
        "here they make every page look partly like every other page, which is "
        "exactly the similarity a vector search then has to fight.",
    ),
    BoilerplatePattern(
        "pagination",
        r"pagination|pager|paging|page[-_ ]?nav(?:igation)?|post[-_ ]?navigation"
        r"|prev(?:ious)?[-_ ]?next",
        "'1 2 3 … Next' is navigation. The links themselves are still harvested "
        "for crawling — only their text is kept out of the prose.",
    ),
    BoilerplatePattern(
        "comments",
        r"comments?|commentlist|disqus|livefyre|respond|reply[-_ ]?form",
        "Comment threads are user text of unknown provenance appearing under an "
        "authoritative page's title. Risk: on a code-documentation site "
        "'comments' can be the subject matter (`#comments-in-python`).",
    ),
    BoilerplatePattern(
        "modal",
        r"modal|popup|pop[-_ ]?up|overlay|lightbox|interstitial|dialog|toast"
        r"|notification[-_ ]?bar|announcement",
        "Overlays are usually hidden at render time; the crawler sees the DOM, "
        "not the CSS, so they arrive as visible text unless dropped.",
    ),
    BoilerplatePattern(
        "site-chrome",
        r"nav(?:bar|igation)?|menu|masthead|topbar|site[-_ ]?(?:header|footer)"
        r"|global[-_ ]?(?:header|footer|nav)|skip[-_ ]?link|utility[-_ ]?nav",
        "The tag-based pass catches <nav>/<header>/<footer>; this catches the "
        "same furniture built out of <div class=\"navbar\"> on sites that never "
        "adopted semantic HTML — which is most of them.",
    ),
    BoilerplatePattern(
        "hidden",
        r"hidden|is[-_ ]?hidden|sr[-_ ]?only|screen[-_ ]?reader(?:[-_ ]?only)?"
        r"|visually[-_ ]?hidden|off[-_ ]?screen|offscreen|visuallyhidden",
        "Text marked hidden was not shown to a human reader, so treating it as "
        "page content over-states what the page says. Assistive-technology text "
        "is lost with it; that is the accepted cost.",
    ),
    BoilerplatePattern(
        "cta",
        r"cta|call[-_ ]?to[-_ ]?action|promo(?:tion|tional)?|banner[-_ ]?(?:top|bottom)"
        r"|hero[-_ ]?banner|alert[-_ ]?bar",
        "Marketing furniture. Risk: 'promo' is legitimate content on a pricing "
        "or offers page, which is why this pattern is one of the first to "
        "disable when a marketing site extracts badly.",
    ),
    BoilerplatePattern(
        "post-meta",
        r"post[-_ ]?meta|entry[-_ ]?meta|byline[-_ ]?social|author[-_ ]?box"
        r"|tags?[-_ ]?(?:list|cloud)|share[-_ ]?count|reading[-_ ]?time",
        "Metadata furniture around an article. The parts worth keeping (author, "
        "modified date) are captured as structured metadata instead.",
    ),
    BoilerplatePattern(
        "footer-legal",
        r"copyright|legal[-_ ]?links?|sitemap|site[-_ ]?map"
        r"|footer[-_ ]?(?:links?|nav|menu|widgets?)",
        "Legal boilerplate repeats verbatim site-wide — the single highest-count "
        "duplicate in most corpora.",
    ),
    BoilerplatePattern(
        "search-and-locale",
        r"search[-_ ]?(?:form|box|bar|widget)|login|log[-_ ]?in|signin|sign[-_ ]?in"
        r"|language[-_ ]?(?:selector|switcher)|locale[-_ ]?switcher|back[-_ ]?to[-_ ]?top",
        "Controls, not content. Risk: on a product's own documentation, "
        "'search-box' can be the component being documented.",
    ),
    BoilerplatePattern(
        "analytics",
        r"gtm|google[-_ ]?tag|analytics|tracking[-_ ]?pixel|pixel|beacon",
        "Tracking containers. Almost always empty, occasionally full of "
        "`<noscript>` junk.",
    ),
)


@dataclass
class BoilerplatePolicy:
    """Injected extraction policy: what counts as furniture, structurally.

    Split out from the extractor so a per-host override is a value you pass, not
    a monkeypatch. `patterns` is the auditable list above; `drop_tags` is the
    tag-based pass; `extra_pattern` lets a caller add a site-specific rule
    without rebuilding the defaults.
    """

    patterns: tuple[BoilerplatePattern, ...] = DEFAULT_BOILERPLATE_PATTERNS
    drop_tags: frozenset[str] = DEFAULT_DROP_TAGS
    extra_pattern: str = ""
    #: Attributes searched for the patterns above.
    match_attributes: tuple[str, ...] = ("id", "class", "data-testid", "role")

    def __post_init__(self) -> None:
        parts = [p.pattern for p in self.patterns]
        if self.extra_pattern:
            parts.append(self.extra_pattern)
        # Alphanumeric boundaries rather than \b: \b would let "ad" match inside
        # "read-ad" *and* inside "read" (r|ead → no) but also "ad_slot" handled;
        # explicit lookarounds keep separator characters as boundaries while
        # letters are not.
        joined = "|".join(f"(?:{p})" for p in parts) or r"(?!x)x"
        self._regex = re.compile(rf"(?<![a-z0-9])(?:{joined})(?![a-z0-9])")

    def looks_like_furniture(self, attrs: dict[str, str]) -> bool:
        """Whether an element's attributes mark it as page furniture."""
        values = [attrs.get(name, "") for name in self.match_attributes]
        haystack = " ".join(v for v in values if v).lower()
        if not haystack:
            return False
        return bool(self._regex.search(haystack))


# --------------------------------------------------------------------------
# Cross-page repeated-block detection
# --------------------------------------------------------------------------


@dataclass
class BoilerplateProfile:
    """Fingerprints of blocks seen across pages of one host, built incrementally.

    This is the only pass that catches a sidebar built from `<div class="col-3">`
    — markup that is neither semantic nor conventionally named, so neither the
    tag pass nor the attribute pass can see it. The signal is repetition: a block
    whose text is byte-identical on most pages of a host is, by construction, not
    about any of them.

    **Memory.** The platform targets 100k+ pages, so nothing here holds a page.
    State is `fingerprint -> pages containing it` (16 hex chars + an int), which
    is why `record()` takes fingerprints and not HTML, and why the profile is
    passed *into* each extraction rather than the corpus being passed to the
    profile. Growth is bounded by `max_tracked`; when it is hit, blocks seen on
    exactly one page are evicted, since only recurring blocks can ever qualify.

    **Warm-up is the honest cost.** A block cannot be known to repeat until it
    has been seen `min_pages` times, so the first few pages of a crawl are
    extracted with only the tag and attribute passes. Callers that care can run
    the crawl in two passes (extract to get fingerprints, re-extract with the
    warmed profile) or simply accept that the first `min_pages` pages of a
    100k-page host are noisier than the rest.

    **Failure modes.**
    * Near-duplicate blocks defeat it — a footer with a "last updated" date, or
      a sidebar that highlights the current page, fingerprints differently every
      time. Normalisation (case, whitespace, digits stripped optionally) narrows
      this but cannot close it.
    * On a host with very few pages, or a paginated listing where the same
      content legitimately recurs, `strip_ratio` will eventually eat content.
      `min_pages` exists to stop that on small crawls.
    * Fingerprints are per-profile; sharing one profile across hosts would let a
      block from one site strip a block from another. Keep one per host.
    """

    #: Pages that must be seen before anything is stripped.
    min_pages: int = 3
    #: Fraction of seen pages a block must appear on to count as furniture.
    strip_ratio: float = 0.6
    #: Hard cap on tracked fingerprints (roughly 60 bytes each).
    max_tracked: int = 100_000
    #: Blocks shorter than this are too generic to fingerprint safely
    #: ("Next", "Read more" appear inside real prose too).
    min_block_chars: int = 24
    #: Blocks longer than this are page content, not furniture.
    max_block_chars: int = 20_000
    pages_seen: int = 0
    counts: dict[str, int] = field(default_factory=dict)

    def record(self, fingerprints: Iterable[str]) -> None:
        """Fold one page's block fingerprints into the profile."""
        self.pages_seen += 1
        for fp in set(fingerprints):
            self.counts[fp] = self.counts.get(fp, 0) + 1
        if len(self.counts) > self.max_tracked:
            self._evict()

    def is_repeated(self, fingerprint: str) -> bool:
        """Whether a block has recurred often enough to be treated as furniture."""
        if self.pages_seen < self.min_pages:
            return False
        seen = self.counts.get(fingerprint, 0)
        threshold = max(2, round(self.strip_ratio * self.pages_seen))
        return seen >= threshold

    def _evict(self) -> None:
        """Drop singletons. A block seen once has no evidence of repetition, so
        forgetting it costs only the chance that it repeats later — and keeping
        every singleton of a 100k-page crawl is what would actually break."""
        self.counts = {fp: n for fp, n in self.counts.items() if n > 1}

    # Persistence: a crawl job that resumes should not restart its warm-up.
    def to_dict(self) -> dict[str, Any]:
        return {"pages_seen": self.pages_seen, "counts": dict(self.counts),
                "min_pages": self.min_pages, "strip_ratio": self.strip_ratio}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoilerplateProfile:
        profile = cls(min_pages=int(data.get("min_pages", 3)),
                      strip_ratio=float(data.get("strip_ratio", 0.6)))
        profile.pages_seen = int(data.get("pages_seen", 0))
        profile.counts = dict(data.get("counts") or {})
        return profile


def _fingerprint(tag: str, text: str) -> str:
    """Stable short hash of a block's normalised text.

    Case and whitespace are normalised because templating engines vary both
    between renders; the tag is included so that identical text in a heading and
    in a paragraph are not conflated.
    """
    normal = re.sub(r"\s+", " ", text).strip().lower()
    digest = hashlib.sha1(f"{tag}\x00{normal}".encode(), usedforsecurity=False)
    return digest.hexdigest()[:16]


# --------------------------------------------------------------------------
# Limits
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractionLimits:
    """Bounds that keep one hostile page from taking down a crawl worker.

    Every one of these has been hit by a real page: multi-megabyte inlined
    base64, a `<div>` nested ten thousand deep by a broken WYSIWYG editor, a
    table with a hundred thousand rows generated by a report exporter.
    Exceeding a limit truncates and sets `ExtractedPage.truncated` — a partial
    page is worth more to a crawl than an exception.
    """

    max_html_chars: int = 8_000_000
    max_nodes: int = 200_000
    #: Render recursion depth. Kept far below Python's own recursion limit so a
    #: pathological nesting depth truncates instead of raising RecursionError.
    max_depth: int = 120
    max_output_chars: int = 2_000_000
    max_links: int = 20_000
    max_table_rows: int = 5_000


# --------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Heading:
    """One entry of the document outline.

    `anchor` is the element's own `id` when it has one — that is a real URL
    fragment a citation can link to — and a slug of the text otherwise, which is
    a guess but a stable one.
    """

    level: int
    text: str
    anchor: str


@dataclass
class ExtractedPage:
    """Everything one crawled page contributes to the index.

    `links` is deliberately separate from `markdown`: the crawler discovers the
    rest of the site from it, so it is collected from the *whole* document —
    including the nav and footer that the prose pass throws away, which is where
    most of a site's internal links live. Filtering it (same-host, robots,
    depth) is the crawler's job, not the extractor's.
    """

    url: str
    markdown: str = ""
    title: str = ""
    description: str = ""
    canonical_url: str = ""
    language: str = ""
    last_modified: str = ""
    author: str = ""
    links: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    outline: list[Heading] = field(default_factory=list)
    #: Set when a limit was hit; the content is partial but usable.
    truncated: bool = False
    #: Set when the speculative boilerplate passes were rolled back because they
    #: had discarded most of the page (see `_SALVAGE_RATIO`). The markdown is
    #: real content that would otherwise have been lost, but it may carry
    #: furniture the heuristics would normally have removed.
    salvaged: bool = False
    #: Fingerprints of this page's blocks, already folded into the profile when
    #: one was passed. Exposed so a caller doing a two-pass crawl can persist
    #: them without re-parsing.
    block_fingerprints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url, "markdown": self.markdown, "title": self.title,
            "description": self.description, "canonical_url": self.canonical_url,
            "language": self.language, "last_modified": self.last_modified,
            "author": self.author, "links": list(self.links),
            "images": list(self.images), "truncated": self.truncated,
            "salvaged": self.salvaged,
            "outline": [{"level": h.level, "text": h.text, "anchor": h.anchor}
                        for h in self.outline],
        }


# --------------------------------------------------------------------------
# The DOM
# --------------------------------------------------------------------------


class _Node:
    """A minimal element node. `children` holds `_Node`s and raw `str` text."""

    __slots__ = ("tag", "attrs", "children", "parent", "fingerprint")

    def __init__(self, tag: str, attrs: dict[str, str] | None = None,
                 parent: _Node | None = None) -> None:
        self.tag = tag
        self.attrs = attrs or {}
        self.children: list[_Node | str] = []
        self.parent = parent
        self.fingerprint: str = ""

    def __repr__(self) -> str:      # pragma: no cover - debugging aid
        return f"<{self.tag} {len(self.children)} children>"

    def elements(self) -> Iterator[_Node]:
        """Iterative descendant walk — recursion here would be the one place a
        ten-thousand-deep page could still raise."""
        stack: list[_Node] = [self]
        while stack:
            node = stack.pop()
            yield node
            for child in reversed(node.children):
                if isinstance(child, _Node):
                    stack.append(child)

    def text(self, *, skip: frozenset[str] = frozenset()) -> str:
        parts: list[str] = []
        stack: list[_Node | str] = [self]
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                parts.append(item)
                continue
            if item is not self and item.tag in skip:
                continue
            for child in reversed(item.children):
                stack.append(child)
        return "".join(parts)


class _DOMBuilder(HTMLParser):
    """Tolerant tree builder over stdlib `html.parser`.

    Recovery rules, in the order they matter on real pages:

    1. **Void elements are never pushed** — the classic failure where a page
       ends up inside an `<img>`.
    2. **Implicit closes** (`_IMPLICIT_CLOSE`): a second `<li>` closes the first
       even when the author never did, which is what keeps an unclosed list from
       nesting a hundred deep.
    3. **A stray end tag is ignored** rather than popping the stack, and an end
       tag for an ancestor closes everything between.
    4. **Node budget**: once `max_nodes` is reached the tree stops growing and
       the page is marked truncated. It does not stop *parsing*, because the
       links found later still matter to the crawl.

    What it does not do: `<template>` and foreign (SVG/MathML) content are
    dropped wholesale rather than parsed correctly, and a table whose rows are
    interleaved with stray inline markup will lose the stray parts. A real HTML5
    tree builder would keep them; the trade is stated in the module docstring.
    """

    def __init__(self, limits: ExtractionLimits) -> None:
        super().__init__(convert_charrefs=True)
        self.limits = limits
        self.root = _Node("[document]")
        self._stack: list[_Node] = [self.root]
        self.node_count = 0
        self.truncated = False

    # -- helpers ---------------------------------------------------------
    @property
    def _top(self) -> _Node:
        return self._stack[-1]

    def _open_index(self, tags: frozenset[str] | set[str],
                    scope: frozenset[str] = frozenset()) -> int:
        """Innermost open element in `tags`, searching no further up than the
        nearest element in `scope` (the HTML notion of an element scope)."""
        for i in range(len(self._stack) - 1, 0, -1):
            tag = self._stack[i].tag
            if tag in tags:
                return i
            if tag in scope:
                return -1
        return -1

    # -- HTMLParser hooks -------------------------------------------------
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.node_count >= self.limits.max_nodes:
            self.truncated = True
            return
        closes = _IMPLICIT_CLOSE.get(tag)
        if closes:
            index = self._open_index(closes, _IMPLICIT_SCOPE.get(tag, frozenset()))
            if index > 0:
                del self._stack[index:]
        elif tag in BLOCK_TAGS:
            # A block start closes an open <p>; `<p>foo<div>bar` is two blocks.
            index = self._open_index({"p"}, _P_SCOPE)
            if index > 0:
                del self._stack[index:]
        node = _Node(tag, {k: (v or "") for k, v in attrs}, self._top)
        self._top.children.append(node)
        self.node_count += 1
        if tag not in VOID_TAGS:
            if len(self._stack) > self.limits.max_depth * 4:
                # Absurd nesting: keep the node, refuse the depth. The subtree
                # flattens rather than the parse dying.
                self.truncated = True
                return
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.node_count >= self.limits.max_nodes:
            self.truncated = True
            return
        node = _Node(tag, {k: (v or "") for k, v in attrs}, self._top)
        self._top.children.append(node)
        self.node_count += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID_TAGS:
            return
        index = self._open_index({tag})
        if index > 0:
            del self._stack[index:]
        # else: a close with no open element — ignore it, per rule 3.

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self.node_count >= self.limits.max_nodes:
            self.truncated = True
            return
        self._top.children.append(data)

    # `html.parser` raises on a few malformed constructs when strict; it is not
    # strict here, but CDATA/unknown declarations still route through these.
    def unknown_decl(self, data: str) -> None:  # pragma: no cover - rare
        return

    def error(self, message: str) -> None:  # pragma: no cover - py<3.10 compat
        return


def _build_tree(html: str, limits: ExtractionLimits) -> tuple[_Node, bool]:
    """Parse to a tree. Never raises: a page that cannot be parsed at all yields
    an empty tree, and the caller still gets metadata-free but valid output."""
    truncated = False
    if len(html) > limits.max_html_chars:
        html = html[: limits.max_html_chars]
        truncated = True
    builder = _DOMBuilder(limits)
    try:
        builder.feed(html)
        builder.close()
    except Exception:                       # noqa: BLE001 - see docstring
        # Whatever was built before the failure is still worth having.
        pass
    return builder.root, truncated or builder.truncated


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------


def _meta_index(root: _Node) -> dict[str, str]:
    """`name`/`property`/`http-equiv` → content, first value wins.

    Searched over the whole tree rather than `<head>`, because a crawler meets
    plenty of pages whose `<meta>` tags sit in the body after a stray tag closed
    the head early.
    """
    index: dict[str, str] = {}
    for node in root.elements():
        if node.tag != "meta":
            continue
        key = (node.attrs.get("name") or node.attrs.get("property")
               or node.attrs.get("http-equiv") or node.attrs.get("itemprop") or "")
        content = (node.attrs.get("content") or "").strip()
        key = key.strip().lower()
        if key and content and key not in index:
            index[key] = content
    return index


def _first_meta(index: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = index.get(key)
        if value:
            return value
    return ""


def _extract_metadata(root: _Node, url: str, meta: dict[str, str]) -> dict[str, str]:
    title = ""
    language = ""
    canonical = ""
    author = ""
    for node in root.elements():
        if node.tag == "title" and not title:
            title = _collapse(node.text())
        elif node.tag == "html" and not language:
            language = (node.attrs.get("lang") or node.attrs.get("xml:lang") or "").strip()
        elif node.tag == "link":
            rel = (node.attrs.get("rel") or "").lower()
            if "canonical" in rel and not canonical:
                canonical = absolute_href(node.attrs.get("href", ""), url)
            elif "author" in rel and not author:
                author = _collapse(node.text()) or (node.attrs.get("title") or "")

    title = title or _first_meta(meta, "og:title", "twitter:title")
    if not title:
        for node in root.elements():
            if node.tag == "h1":
                title = _collapse(node.text())
                break

    if not language:
        # og:locale is `en_US`; the HTML/BCP-47 spelling is `en-US`.
        language = _first_meta(meta, "og:locale", "content-language", "language").replace("_", "-")

    canonical = canonical or absolute_href(_first_meta(meta, "og:url"), url)

    return {
        "title": title,
        "description": _first_meta(meta, "description", "og:description",
                                   "twitter:description", "summary"),
        "canonical_url": canonical,
        "language": language,
        "last_modified": _first_meta(
            meta, "article:modified_time", "og:updated_time", "last-modified",
            "lastmod", "date", "article:published_time", "datemodified",
            "dc.date.modified", "revised"),
        "author": author or _first_meta(meta, "author", "article:author",
                                        "dc.creator", "twitter:creator"),
    }


def _collect_links(root: _Node, url: str, limits: ExtractionLimits) -> list[str]:
    """Every crawlable outbound address on the page, absolute and deduped.

    Collected before any boilerplate removal on purpose: a site's navigation is
    where its internal links live, and dropping the nav from the *prose* must
    not cost the crawler the ability to find the rest of the site.

    Only http(s) survives — `mailto:`, `tel:` and `javascript:` are answers, not
    pages, and they stay in the prose where they are useful. Fragments are
    stripped so `/docs#a` and `/docs#b` are one page to fetch.
    """
    seen: set[str] = set()
    links: list[str] = []
    for node in root.elements():
        if node.tag not in ("a", "area"):
            continue
        href = (node.attrs.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "data:", "mailto:", "tel:")):
            continue
        absolute = urljoin(url, href) if url else href
        absolute, _ = urldefrag(absolute)
        if not absolute:
            continue
        scheme = urlparse(absolute).scheme
        if scheme and scheme not in ("http", "https"):
            continue
        if absolute not in seen:
            seen.add(absolute)
            links.append(absolute)
            if len(links) >= limits.max_links:
                break
    return links


# --------------------------------------------------------------------------
# Main-content detection
# --------------------------------------------------------------------------


def _select_main(root: _Node, policy: BoilerplatePolicy) -> _Node:
    """Pick the subtree that holds the page's content.

    Order: `<main>`, `[role=main]`, a single `<article>`, then a density score.

    **The density fallback's failure mode, stated plainly.** It scores each
    container by how much text it holds relative to how much markup and link
    text it holds, and takes the best. That is wrong in three known ways:

    * On a listing or index page there *is* no article — the best-scoring
      subtree is whichever teaser block happens to be biggest, and the rest of
      the page is discarded. A crawler still gets the links (harvested
      separately), but the prose of such pages is unreliable.
    * When an article is split across sibling containers (`<div class="intro">`
      + `<div class="body">`) only one wins, silently losing the other. The
      minimum-share guard below catches the worst of it by falling back to the
      whole body, at the cost of readmitting furniture.
    * A long comment thread or a dense FAQ sidebar can outscore a short article.
      Link density penalisation helps; it does not solve it.

    Nothing here detects that it got it wrong, which is why the profile pass
    exists as a second, evidence-based line of defence.
    """
    body = _find_body(root)

    for node in body.elements():
        if node.tag == "main" and node.text().strip():
            return node
    for node in body.elements():
        if (node.attrs.get("role", "").lower() == "main") and node.text().strip():
            return node

    # A single <article> is the page; several mean a listing, where picking one
    # would be worse than scoring the whole body.
    articles = [n for n in body.elements() if n.tag == "article"]
    top_articles = [n for n in articles if not _has_ancestor_tag(n, "article", body)]
    if len(top_articles) == 1 and top_articles[0].text().strip():
        return top_articles[0]

    return _densest(body, policy)


def _find_body(root: _Node) -> _Node:
    for node in root.elements():
        if node.tag == "body":
            return node
    return root


def _has_ancestor_tag(node: _Node, tag: str, stop: _Node) -> bool:
    parent = node.parent
    while parent is not None and parent is not stop:
        if parent.tag == tag:
            return True
        parent = parent.parent
    return False


def _nearest_table(node: _Node) -> _Node | None:
    parent = node.parent
    while parent is not None:
        if parent.tag == "table":
            return parent
        parent = parent.parent
    return None


def _densest(body: _Node, policy: BoilerplatePolicy) -> _Node:
    """Text-to-markup density scan. See `_select_main` for what it gets wrong."""
    body_text = len(_collapse(body.text(skip=policy.drop_tags)))
    if body_text < 200:
        return body

    best, best_score = body, 0.0
    for node in body.elements():
        if node.tag not in _DENSITY_CANDIDATES or node is body:
            continue
        if policy.looks_like_furniture(node.attrs):
            continue
        text = _collapse(node.text(skip=policy.drop_tags))
        length = len(text)
        if length < 140:
            continue
        tags = sum(1 for _ in node.elements())
        link_chars = sum(len(_collapse(a.text())) for a in node.elements() if a.tag == "a")
        link_density = min(1.0, link_chars / max(1, length))
        # 30 chars per tag is the rough cost of `<div class="x">…</div>`; the
        # ratio therefore approximates text bytes over total bytes.
        density = length / (length + 30 * tags)
        score = length * density * (1.0 - link_density)
        if score > best_score:
            best, best_score = node, score

    # A winner holding a small slice of the page is more likely a dense widget
    # than the article, so prefer the whole body and accept the furniture.
    if best is not body and len(_collapse(best.text(skip=policy.drop_tags))) < 0.25 * body_text:
        return body
    return best


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

_WS = re.compile(r"[^\S\n]+")


def _collapse(text: str) -> str:
    """Collapse runs of whitespace. Never applied inside `<pre>`."""
    return re.sub(r"\s+", " ", text).strip()


def _slug(text: str) -> str:
    normal = unicodedata.normalize("NFKD", text)
    ascii_text = normal.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9]+", "-", ascii_text)).strip("-")


_LANG_PATTERNS = (
    re.compile(r"(?:language|lang|highlight|highlight-source|brush:?|syntax)[-_ ]([a-z0-9+#-]+)"),
    re.compile(r"^([a-z0-9+#]+)$"),
)


def _code_language(node: _Node) -> str:
    """Language of a code block, from the conventions the ecosystem settled on.

    `class="language-python"` (HTML5/Prism/highlight.js), `highlight-python`
    (Sphinx/Pygments), `lang-python`, `brush: python` (SyntaxHighlighter), and
    `data-lang`. A bare `class="python"` is accepted last because it is also how
    plenty of sites name unrelated CSS classes.
    """
    for candidate in (node, *(c for c in node.children if isinstance(c, _Node))):
        data_lang = (candidate.attrs.get("data-lang")
                     or candidate.attrs.get("data-language") or "").strip()
        if data_lang:
            return data_lang.lower()
        classes = (candidate.attrs.get("class") or "").lower().split()
        for pattern in _LANG_PATTERNS:
            for cls in classes:
                match = pattern.match(cls)
                if match and match.group(1) not in ("highlight", "code", "pre", "hljs"):
                    return match.group(1)
        # `brush: python;` lives in a single class attribute with a space.
        brush = re.search(r"brush:\s*([a-z0-9+#-]+)", (candidate.attrs.get("class") or "").lower())
        if brush:
            return brush.group(1)
    return ""


class _Renderer:
    """Walks the selected subtree and emits markdown blocks."""

    def __init__(self, base_url: str, policy: BoilerplatePolicy,
                 profile: BoilerplateProfile | None, limits: ExtractionLimits,
                 root: _Node) -> None:
        self.base_url = base_url
        self.policy = policy
        self.profile = profile
        self.limits = limits
        self.root = root
        self.outline: list[Heading] = []
        self.images: list[str] = []
        self._anchors: set[str] = set()
        self._size = 0
        self.truncated = False

    # -- filtering -------------------------------------------------------
    def _drop(self, node: _Node) -> bool:
        if node.tag in self.policy.drop_tags:
            return True
        if node is self.root:
            return False
        if self.policy.looks_like_furniture(node.attrs):
            return True
        if (node.attrs.get("aria-hidden", "").lower() == "true"
                or "hidden" in node.attrs):
            return True
        if self.profile is not None and node.fingerprint:
            return self.profile.is_repeated(node.fingerprint)
        return False

    # -- inline ----------------------------------------------------------
    def _inline(self, node: _Node, depth: int = 0) -> str:
        """Inline rendering of a node's *children* (its own tag is the caller's
        business — see `_inline_node`)."""
        if depth > self.limits.max_depth:
            return ""
        parts: list[str] = []
        for child in node.children:
            if isinstance(child, str):
                parts.append(_WS.sub(" ", child))
            else:
                parts.append(self._inline_node(child, depth + 1))
        return "".join(parts)

    def _inline_node(self, node: _Node, depth: int) -> str:
        """Inline rendering of one element, tag included.

        Anything neither special nor void is transparent: a `<span>`, a
        `<custom-widget>` or a tag nobody has invented yet must contribute its
        text rather than swallow it.
        """
        if depth > self.limits.max_depth or self._drop(node):
            return ""
        tag = node.tag
        if tag == "br":
            return "\n"
        if tag == "img":
            return self._image(node)
        if tag == "a":
            return self._anchor(node, depth)
        if tag == "code" and not _has_ancestor_tag(node, "pre", self.root):
            inner = _collapse(self._inline(node, depth))
            return f"`{inner}`" if inner else ""
        if tag in _EMPHASIS:
            inner = self._inline(node, depth).strip()
            mark = _EMPHASIS[tag]
            return f"{mark}{inner}{mark}" if inner else ""
        if tag in VOID_TAGS:
            return ""
        return self._inline(node, depth)

    def _anchor(self, node: _Node, depth: int) -> str:
        text = _collapse(self._inline(node, depth))
        href = absolute_href(node.attrs.get("href", ""), self.base_url)
        if not text:
            return ""
        if link_adds_information(text, href):
            return f"[{text}]({href})"
        return text

    def _image(self, node: _Node) -> str:
        src = (node.attrs.get("src") or node.attrs.get("data-src")
               or node.attrs.get("data-original") or "").strip()
        if not src or src.startswith("data:"):
            # Inlined base64 is megabytes of noise with no address to cite.
            return ""
        absolute = absolute_href(src, self.base_url)
        alt = _collapse(node.attrs.get("alt", "") or node.attrs.get("title", ""))
        if absolute not in self.images:
            self.images.append(absolute)
        return f"![{alt}]({absolute})"

    # -- blocks ----------------------------------------------------------
    def render(self) -> str:
        blocks = self._blocks(self.root, 0)
        return re.sub(r"\n{3,}", "\n\n", "\n\n".join(blocks)).strip()

    def _emit(self, out: list[str], block: str) -> None:
        block = block.strip("\n")
        if not block.strip():
            return
        if self._size + len(block) > self.limits.max_output_chars:
            self.truncated = True
            return
        self._size += len(block)
        out.append(block)

    def _blocks(self, node: _Node, depth: int) -> list[str]:
        if depth > self.limits.max_depth:
            self.truncated = True
            return []
        out: list[str] = []
        pending: list[str] = []

        def flush() -> None:
            text = "".join(pending)
            pending.clear()
            text = "\n".join(line.strip() for line in _WS.sub(" ", text).split("\n"))
            if text.strip():
                self._emit(out, text.strip())

        for child in node.children:
            if isinstance(child, str):
                pending.append(_WS.sub(" ", child))
                continue
            if self._drop(child):
                continue
            if child.tag in BLOCK_TAGS:
                flush()
                out.extend(self._block_element(child, depth))
            else:
                pending.append(self._inline_node(child, depth + 1))
        flush()
        return out

    def _block_element(self, node: _Node, depth: int) -> list[str]:
        tag = node.tag
        out: list[str] = []
        if tag in HEADING_TAGS:
            self._emit(out, self._heading(node, depth))
        elif tag in ("ul", "ol"):
            self._emit(out, "\n".join(self._list(node, depth, 0)))
        elif tag == "table":
            self._emit(out, self._table(node))
        elif tag == "pre":
            self._emit(out, self._code(node))
        elif tag == "blockquote":
            inner = self._blocks(node, depth + 1)
            quoted = "\n>\n".join("\n".join(f"> {line}" for line in block.split("\n"))
                                  for block in inner)
            self._emit(out, quoted)
        elif tag == "hr":
            self._emit(out, "---")
        elif tag in ("dl", "dt", "dd"):
            out.extend(self._definition_list(node, depth) if tag == "dl"
                       else self._blocks(node, depth + 1))
        else:
            out.extend(self._blocks(node, depth + 1))
        return out

    def _heading(self, node: _Node, depth: int) -> str:
        level = int(node.tag[1])
        text = _collapse(self._inline(node, depth + 1))
        if not text:
            return ""
        anchor = (node.attrs.get("id") or "").strip() or _slug(text)
        if anchor in self._anchors:
            suffix = 2
            while f"{anchor}-{suffix}" in self._anchors:
                suffix += 1
            anchor = f"{anchor}-{suffix}"
        self._anchors.add(anchor)
        self.outline.append(Heading(level=level, text=text, anchor=anchor))
        return f"{'#' * level} {text}"

    def _list(self, node: _Node, depth: int, indent: int) -> list[str]:
        """Nested lists, indented two spaces per level.

        Nesting is read from the tree, not from the author's intent: a `<ul>`
        inside an `<li>` nests, a `<ul>` after a closed `</li>` does not, which
        is the same thing a browser does.
        """
        if depth > self.limits.max_depth or indent > 12:
            return []
        lines: list[str] = []
        ordered = node.tag == "ol"
        try:
            number = int(node.attrs.get("start", "1"))
        except ValueError:
            number = 1
        pad = "  " * indent
        for child in node.children:
            if not isinstance(child, _Node):
                continue
            if child.tag in ("ul", "ol"):           # list directly inside a list
                lines.extend(self._list(child, depth + 1, indent + 1))
                continue
            if child.tag != "li" or self._drop(child):
                continue
            head_parts: list[str] = []
            nested: list[str] = []
            for grandchild in child.children:
                if isinstance(grandchild, str):
                    head_parts.append(_WS.sub(" ", grandchild))
                elif grandchild.tag in ("ul", "ol"):
                    nested.extend(self._list(grandchild, depth + 1, indent + 1))
                elif self._drop(grandchild):
                    continue
                elif grandchild.tag in BLOCK_TAGS:
                    blocks = self._blocks(grandchild, depth + 1)
                    head_parts.append(" " + " ".join(blocks))
                else:
                    head_parts.append(self._inline_node(grandchild, depth + 1))
            text = _collapse("".join(head_parts))
            marker = f"{number}." if ordered else "-"
            if text:
                lines.append(f"{pad}{marker} {text}")
                number += 1
            lines.extend(nested)
        return lines

    def _definition_list(self, node: _Node, depth: int) -> list[str]:
        out: list[str] = []
        for child in node.children:
            if not isinstance(child, _Node) or self._drop(child):
                continue
            text = _collapse(self._inline(child, depth + 1))
            if not text:
                continue
            self._emit(out, f"**{text}**" if child.tag == "dt" else text)
        return out

    def _cell(self, node: _Node, depth: int) -> str:
        """A table cell flattened to one line — a markdown pipe table has no way
        to express a block inside a cell, so newlines become spaces and pipes are
        escaped rather than silently splitting the row."""
        text = _collapse(self._inline(node, depth + 1))
        return text.replace("|", "\\|")

    def _table(self, node: _Node) -> str:
        rows: list[tuple[list[str], bool]] = []
        for tr in node.elements():
            if tr.tag != "tr" or self._drop(tr):
                continue
            if _nearest_table(tr) is not node:
                # A nested table's rows belong to that table, not this one.
                continue
            cells: list[str] = []
            header = False
            for cell in tr.children:
                if isinstance(cell, _Node) and cell.tag in ("td", "th"):
                    header = header or cell.tag == "th"
                    cells.append(self._cell(cell, 0))
            if cells:
                rows.append((cells, header))
            if len(rows) >= self.limits.max_table_rows:
                self.truncated = True
                break
        if not rows:
            return ""

        width = max(len(cells) for cells, _ in rows)
        # Markdown requires a header row. When the table has no <th> anywhere,
        # the first row is promoted — the common case for hand-written tables,
        # and wrong for tables that genuinely start with data. The alternative
        # (an empty header row) renders worse and reads worse in a chunk.
        if rows[0][1] or not any(is_header for _, is_header in rows):
            header_cells = rows[0][0]
            body_rows = [cells for cells, _ in rows[1:]]
        else:
            header_cells = ["" for _ in range(width)]
            body_rows = [cells for cells, _ in rows]

        def line(cells: list[str]) -> str:
            padded = cells + [""] * (width - len(cells))
            return "| " + " | ".join(padded[:width]) + " |"

        lines = [line(header_cells), "| " + " | ".join(["---"] * width) + " |"]
        lines.extend(line(cells) for cells in body_rows)
        return "\n".join(lines)

    def _code(self, node: _Node) -> str:
        """Fenced code block with the language preserved.

        Whitespace collapsing stops at the fence: indentation *is* the content
        for Python, YAML and diffs. The only whitespace touched is the common
        left margin the surrounding HTML introduced, removed so a block indented
        eight spaces by the page's own formatting does not read as a nested
        block once it is markdown.
        """
        raw = node.text(skip=self.policy.drop_tags)
        raw = raw.replace("\r\n", "\n").replace("\r", "\n")
        lines = [ln.rstrip() for ln in raw.split("\n")]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines:
            return ""
        # Only a margin common to *every* line is removed, so relative
        # indentation can never be destroyed. Known cost: a block whose first
        # line opens on the `<pre>` tag itself has a zero margin, so the page's
        # own source indentation on the following lines survives into the
        # markdown. Over-indented is recoverable; re-indented is not.
        measured = [ln for ln in lines if ln.strip()]
        margin = min((len(ln) - len(ln.lstrip()) for ln in measured), default=0)
        body = "\n".join(ln[margin:] if ln[:margin].strip() == "" else ln for ln in lines)
        language = _code_language(node)
        fence = "```"
        while fence in body:
            fence += "`"
        return f"{fence}{language}\n{body}\n{fence}"


# --------------------------------------------------------------------------
# Fingerprinting pass
# --------------------------------------------------------------------------


def _fingerprint_blocks(root: _Node, policy: BoilerplatePolicy,
                        profile: BoilerplateProfile) -> list[str]:
    """Fingerprint every plausible block of the content subtree, in place.

    Every container is fingerprinted, not just top-level ones, because the
    granularity at which a site repeats itself is unknowable in advance: one
    site repeats a whole `<div class="col-3">`, the next repeats three sibling
    `<p>`s inside an otherwise unique wrapper. Over-fingerprinting costs a hash
    per node; under-fingerprinting misses the block.
    """
    fingerprints: list[str] = []
    for node in root.elements():
        if node is root or node.tag not in BLOCK_TAGS or node.tag in policy.drop_tags:
            continue
        text = _collapse(node.text(skip=policy.drop_tags))
        if not (profile.min_block_chars <= len(text) <= profile.max_block_chars):
            continue
        node.fingerprint = _fingerprint(node.tag, text)
        fingerprints.append(node.fingerprint)
    return fingerprints


# --------------------------------------------------------------------------
# Salvage: rolling back a boilerplate pass that ate the page
# --------------------------------------------------------------------------

#: Below this share of the content subtree's own plain text, a render is poor
#: enough to be worth investigating. Only a gate, not the decision — a page can
#: legitimately be mostly furniture, and `_dominant_attribute_drop` is what
#: separates those from the misclassified ones. Kept cheap and generous because
#: its only job is to keep the subtree walk below off the healthy path: a page
#: the heuristics handle correctly renders to *more* characters than its plain
#: text (markdown adds `#`, `|` and `[text](href)`), so healthy pages sit above
#: 1.0 and nothing near this bound.
_SALVAGE_RATIO = 0.5

#: Share of the content subtree's text that a single rejected element must hold
#: for its rejection to be treated as a misclassification. The reasoning is
#: structural rather than statistical: furniture sits *beside* an article, it
#: does not *contain* one, so an element that holds most of the page and was
#: called furniture on the strength of its `class` attribute was called wrong.
#: At a half or more there is not enough page left outside it for the strict
#: reading to be the true one.
_DOMINANT_SHARE = 0.5


def _dominant_attribute_drop(root: _Node, policy: BoilerplatePolicy,
                             available_chars: int) -> bool:
    """Whether the *attribute* heuristics rejected an element holding the bulk
    of the content subtree.

    Deliberately scoped to the attribute pass. The other two strippers are not
    guesses in the same way and are left alone: `drop_tags` reads what an
    element structurally *is* from markup the author chose deliberately, and
    `BoilerplateProfile` has cross-page evidence that a block actually repeats.
    Only `looks_like_furniture` infers meaning from a `class` string, and only
    it is rolled back here.
    """
    if available_chars <= 0:
        return False
    threshold = _DOMINANT_SHARE * available_chars
    for node in root.elements():
        if node is root or node.tag in policy.drop_tags:
            continue
        if not policy.looks_like_furniture(node.attrs):
            continue
        if len(_collapse(node.text(skip=policy.drop_tags))) >= threshold:
            return True
    return False


def _structural_policy(policy: BoilerplatePolicy) -> BoilerplatePolicy:
    """`policy` with the attribute heuristics removed, tag dropping kept."""
    return BoilerplatePolicy(patterns=(), drop_tags=policy.drop_tags,
                             extra_pattern="",
                             match_attributes=policy.match_attributes)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


@dataclass
class PageExtractor:
    """HTML → `ExtractedPage`, with its policy injected.

    Hold one per crawl (per host, because `BoilerplateProfile` is per-host) and
    call `extract` for each page; the profile it carries improves as the crawl
    proceeds.
    """

    policy: BoilerplatePolicy = field(default_factory=BoilerplatePolicy)
    profile: BoilerplateProfile | None = None
    limits: ExtractionLimits = field(default_factory=ExtractionLimits)

    def extract(self, html: str, url: str = "") -> ExtractedPage:
        return extract_page(html, url, policy=self.policy, profile=self.profile,
                            limits=self.limits)


def extract_page(html: str, url: str = "", *,
                 policy: BoilerplatePolicy | None = None,
                 profile: BoilerplateProfile | None = None,
                 limits: ExtractionLimits | None = None) -> ExtractedPage:
    """Extract one crawled page into markdown, metadata, links and an outline.

    Args:
        html: the raw page source. Malformed is expected, not exceptional.
        url: the address it was fetched from; every link, image and canonical is
            resolved against it. Omitting it leaves relative URLs relative,
            matching `html_to_markdown_text`'s rule that an invented absolute
            address is worse than an honest relative one.
        policy: which tags and attribute patterns count as furniture.
        profile: cross-page repeated-block state for this host. Passed in and
            mutated: this call strips blocks the profile *already* knows repeat,
            then records this page's own blocks into it. Pass the same object
            through a crawl and it warms up as it goes.
        limits: bounds on size, depth and output.

    Never raises. Any failure below the top level yields whatever was extracted
    before it, with `truncated` set — one broken page must not end a crawl job
    that has 99,999 others to get through.
    """
    policy = policy or BoilerplatePolicy()
    limits = limits or ExtractionLimits()
    page = ExtractedPage(url=url)

    if not html or not html.strip():
        return page

    try:
        root, truncated = _build_tree(html, limits)
        page.truncated = truncated

        meta = _meta_index(root)
        for key, value in _extract_metadata(root, url, meta).items():
            setattr(page, key, value)
        page.links = _collect_links(root, url, limits)

        content_root = _select_main(root, policy)

        if profile is not None:
            page.block_fingerprints = _fingerprint_blocks(content_root, policy, profile)

        renderer = _Renderer(url, policy, profile, limits, content_root)
        page.markdown = renderer.render()
        page.outline = renderer.outline
        page.images = renderer.images
        page.truncated = page.truncated or renderer.truncated

        # `_select_main` says plainly that nothing in it detects having got the
        # content wrong. This is the one place that *can*, because by here we
        # know both what the content subtree held and what survived rendering.
        #
        # The real case this was written for: Apache Beam's docs wrap the whole
        # article in `<div class="body__contained body__section-nav ...">`. The
        # `site-chrome` pattern matches the bare token `nav` in that class — the
        # page is *described as having* a section nav, not as *being* one — so
        # those pages extracted to zero words while 16k characters of prose sat
        # one node below. 24 of 30 crawled pages were lost that way, silently,
        # with http 200 and no error recorded anywhere.
        #
        # Two conditions, because "little output" alone cannot tell a page whose
        # content was eaten from a page that really is mostly furniture — a
        # link farm or a cookie-policy page renders to very little and is
        # *correct* to. The second condition is the one carrying the argument:
        # an element holding most of the page is not furniture, whatever its
        # class attribute says.
        #
        # Re-rendering re-admits blocks the attribute patterns would strip, so
        # some furniture can reach the index. That is the deliberate trade: it
        # only happens once the strict pass has already produced almost nothing,
        # and a chunk with a nav bar glued to it is worth immeasurably more to
        # retrieval than no chunk at all. The longer result wins, so this can
        # never return less than the strict pass did.
        available = len(_collapse(content_root.text(skip=policy.drop_tags)))
        if (available > 0 and len(page.markdown) < _SALVAGE_RATIO * available
                and _dominant_attribute_drop(content_root, policy, available)):
            fallback = _Renderer(url, _structural_policy(policy), profile, limits,
                                 content_root)
            markdown = fallback.render()
            if len(markdown) > len(page.markdown):
                page.markdown = markdown
                page.outline = fallback.outline
                page.images = fallback.images
                page.truncated = page.truncated or fallback.truncated
                page.salvaged = True

        if profile is not None:
            # Recorded after stripping so a block that was stripped on this page
            # still counts towards its own evidence — otherwise a block would
            # stop accumulating the moment it crossed the threshold and could
            # fall back below it as the crawl grew.
            profile.record(page.block_fingerprints)
    except Exception:                            # noqa: BLE001 - see docstring
        page.truncated = True
    return page
