"""Structure-aware chunking for retrieval.

The old knowledge chunker packed 1800 raw characters per chunk on blank-line
boundaries with no overlap and no context. That loses three things that matter
for retrieval accuracy:

1. **Structure.** A chunk that starts mid-section has no idea which section it
   belongs to, so a query naming the section ("backprop in phase 3") cannot
   match it lexically OR semantically.
2. **Continuity.** With no overlap, a fact that straddles a boundary is split
   across two chunks and neither one answers the question.
3. **Atomicity.** Fenced code blocks and tables get cut in half, which is the
   worst possible failure for a curriculum full of code listings.

This module fixes all three:

* Markdown is parsed into blocks with a live heading stack, so every chunk
  knows its `heading_path` and carries it as a **contextual prefix** on the
  embedded text. This is the cheap, deterministic form of Anthropic's
  "contextual retrieval" — it recovers most of the win without an LLM call per
  chunk. (`contextualizer=` accepts an LLM callable when you want the full
  version.)
* Fenced code blocks, tables and list runs are atomic: never split unless a
  single block exceeds the hard cap on its own.
* Chunks carry a token-aligned overlap tail from their predecessor.
* Source code is split on top-level definition boundaries (language-aware
  regexes) rather than arbitrary line windows, so a chunk is a whole function
  or class with its signature intact.

Sizing defaults (512-token target, 64-token overlap) follow the current
consensus for dense retrieval on documentation-shaped corpora: small enough
that a chunk is about one idea, large enough that the idea is complete.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

log = logging.getLogger("codeforge.chunking")

# ---------------------------------------------------------------------------
# sizing defaults (tokens)
# ---------------------------------------------------------------------------
TARGET_TOKENS = 512      # soft target: stop packing once we pass this
MAX_TOKENS = 900         # hard cap: a single block bigger than this is split
MIN_TOKENS = 48          # chunks smaller than this get merged forward
OVERLAP_TOKENS = 64      # tail of the previous chunk repeated at the head

CODE_EXTS = {
    ".py": "python", ".pyi": "python",
    ".ts": "typescript", ".tsx": "typescript", ".js": "javascript",
    ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".rs": "rust", ".jl": "julia", ".go": "go", ".java": "java",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
    ".rb": "ruby", ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".sql": "sql", ".ipynb": "notebook",
}
PROSE_EXTS = {".md", ".markdown", ".mdx", ".rst", ".txt", ".text"}


# ---------------------------------------------------------------------------
# token counting
# ---------------------------------------------------------------------------
_ENCODER = None
_ENCODER_TRIED = False


def _encoder():
    """tiktoken's cl100k_base when installed, else None (char heuristic)."""
    global _ENCODER, _ENCODER_TRIED
    if not _ENCODER_TRIED:
        _ENCODER_TRIED = True
        try:
            import tiktoken
            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:  # noqa: BLE001 — optional dep, any failure means fallback
            _ENCODER = None
    return _ENCODER


def count_tokens(text: str) -> int:
    """Token count for `text`. Exact with tiktoken, ~chars/4 without.

    The heuristic overestimates prose slightly and underestimates dense code,
    which is the safe direction: chunks come out a little small rather than
    overflowing the embedding model's window.
    """
    enc = _encoder()
    if enc is not None:
        try:
            return len(enc.encode(text, disallowed_special=()))
        except Exception:  # noqa: BLE001
            pass
    return max(1, len(text) // 4)


def truncate_tokens(text: str, limit: int) -> str:
    """Cut `text` to at most `limit` tokens, on a token boundary when possible."""
    enc = _encoder()
    if enc is not None:
        try:
            toks = enc.encode(text, disallowed_special=())
            if len(toks) <= limit:
                return text
            return enc.decode(toks[:limit])
        except Exception:  # noqa: BLE001
            pass
    return text[: limit * 4]


# ---------------------------------------------------------------------------
# fitting a passage into a prompt budget
# ---------------------------------------------------------------------------
#: Opening slice always kept when a passage is too long to show whole. It holds
#: the contextual prefix — document title, heading breadcrumb — which is what
#: lets the reranker tell two passages from different documents apart.
LEAD_CHARS = 240

_TERM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-]{2,}")
# Words that appear in every question and therefore separate nothing.
_STOPWORDS = frozenset("""
the a an and or of for to in on at by with from as is are was were be been being
what which who whom whose when where why how do does did can could should would
will shall may might must if then than that this these those it its our your their
about into over under not no yes any all some more most much many
""".split())


def _query_terms(query: str) -> list[str]:
    """Distinctive lowercase terms from a question, longest first."""
    terms = {t.lower() for t in _TERM_RE.findall(query or "")}
    return sorted((t for t in terms if t not in _STOPWORDS), key=len, reverse=True)


def fit_passage(text: str, query: str, max_chars: int) -> str:
    """A view of `text` no longer than `max_chars` that still contains the
    part the query is about.

    Head truncation is the obvious implementation and it is wrong in a specific,
    invisible way: a chunk is a few hundred tokens, `max_chars` is smaller than
    that, and the sentence answering the question is as likely to sit in the
    second half as the first. Cut it off and the reranker scores a passage that
    *does* answer the question as irrelevant — and because reranking also drops
    everything under `min_score`, the answer service then reports, with complete
    confidence, that the knowledge base does not cover it. A wrong "not covered"
    is the most expensive failure this stack can produce, and it looks exactly
    like a correct one.

    So: keep the opening (the contextual prefix identifying the document), then
    spend the remaining budget on the window of the passage where the query's
    terms are densest. The prompt does not grow — only its aim improves.
    """
    text = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if len(text) <= max_chars:
        return text

    terms = _query_terms(query)
    lead = min(LEAD_CHARS, max_chars // 4)
    gap = " […] "
    budget = max_chars - lead - len(gap)
    if not terms or budget < 120:
        return text[:max_chars]

    haystack = text.lower()
    # Score candidate windows by how many *distinct* query terms they contain,
    # with repeats as a tie-break. Distinct-first matters: a passage that names
    # both "recovery" and "objective" is the definition; one that says
    # "recovery" eight times is a paragraph about something else.
    best_at, best_score = lead, -1.0
    stride = max(budget // 4, 1)
    for start in range(lead, max(len(text) - budget, lead) + 1, stride):
        window = haystack[start:start + budget]
        hits = [window.count(t) for t in terms]
        score = sum(1 for h in hits if h) + 0.05 * sum(hits)
        if score > best_score:
            best_at, best_score = start, score

    if best_score <= 0:
        return text[:max_chars]
    if best_at <= lead:                      # the good part is already at the top
        return text[:lead + len(gap) + budget]
    # Snap to a word boundary so the window does not open mid-token.
    space = text.find(" ", best_at, best_at + 40)
    if space != -1:
        best_at = space + 1
    return text[:lead] + gap + text[best_at:best_at + budget]


# ---------------------------------------------------------------------------
# chunk model
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    """One retrievable unit.

    `text` is what gets embedded and BM25-indexed — it includes the contextual
    prefix. `body` is the verbatim source span, which is what you show a user
    or feed to the model as evidence. Keeping them separate means the prefix
    helps retrieval without polluting the quoted answer.
    """

    body: str
    index: int = 0
    heading_path: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)   # every trail the chunk spans
    kind: str = "prose"                  # prose | code | table | notebook
    start_char: int = 0
    end_char: int = 0
    lang: str = ""
    symbol: str = ""                     # enclosing def/class for code chunks
    start_line: int = 0
    end_line: int = 0
    context: str = ""                    # the prefix, without the body
    tokens: int = 0
    last_kind: str = ""                  # kind of the final block (overlap guard)

    @property
    def text(self) -> str:
        """Embedding / keyword-index text: contextual prefix + body."""
        return f"{self.context}\n\n{self.body}" if self.context else self.body

    def citation(self) -> str:
        """Human-readable locator, e.g. 'Loss Functions > Derivation:12-40'."""
        parts = [p for p in self.heading_path if p]
        loc = " > ".join(parts)
        if len(self.sections) > 1:
            loc = f"{loc} (+{len(self.sections) - 1} more)"
        if self.symbol:
            loc = f"{loc}::{self.symbol}" if loc else self.symbol
        if self.start_line:
            loc = f"{loc}:{self.start_line}-{self.end_line}" if loc else \
                f"L{self.start_line}-{self.end_line}"
        return loc

    def to_meta(self) -> dict:
        """JSON-safe metadata, persisted alongside the parent document."""
        return {"index": self.index, "heading_path": self.heading_path,
                "sections": self.sections,
                "kind": self.kind, "start_char": self.start_char,
                "end_char": self.end_char, "lang": self.lang,
                "symbol": self.symbol, "start_line": self.start_line,
                "end_line": self.end_line, "tokens": self.tokens,
                "citation": self.citation()}


# ---------------------------------------------------------------------------
# markdown block parsing
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
_ATX_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_SETEXT_RE = re.compile(r"^(=+|-{2,})\s*$")
_RST_UNDERLINE_RE = re.compile(r"^([=\-`:.'\"~^_*+#])\1{2,}\s*$")


@dataclass
class _Block:
    text: str
    kind: str
    start: int
    end: int
    heading_path: list[str]
    atomic: bool = False
    lang: str = ""
    depth: int = 0          # heading nesting level (1 = H1); 0 = before any heading


def _parse_markdown_blocks(text: str) -> list[_Block]:
    """Markdown → blocks, each tagged with the heading stack above it.

    Handled explicitly because a generic splitter cannot know that the blank
    line inside a fenced code block is not a paragraph boundary — the single
    most common way naive chunkers destroy technical documents.
    """
    lines = text.splitlines(keepends=True)
    offsets, pos = [], 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)
    offsets.append(pos)

    blocks: list[_Block] = []
    stack: list[tuple[int, str]] = []          # (level, title)
    i, n = 0, len(lines)
    buf_start: int | None = None
    buf: list[str] = []

    def path() -> list[str]:
        return [t for _, t in stack]

    def depth() -> int:
        return stack[-1][0] if stack else 0

    def flush(kind: str = "prose", lang: str = "", atomic: bool = False) -> None:
        nonlocal buf, buf_start
        if buf_start is None:
            buf = []
            return
        body = "".join(buf)
        if body.strip():
            blocks.append(_Block(text=body.rstrip("\n"), kind=kind,
                                 start=buf_start, end=buf_start + len(body),
                                 heading_path=path(), atomic=atomic, lang=lang,
                                 depth=depth()))
        buf, buf_start = [], None

    while i < n:
        line = lines[i]

        # --- fenced code: atomic, consumed whole -------------------------
        fence = _FENCE_RE.match(line.rstrip("\n"))
        if fence and (fence.group(2).startswith("```") or fence.group(2).startswith("~~~")):
            flush()
            marker, lang = fence.group(2), fence.group(3).strip().split()[0] if fence.group(3).strip() else ""
            start = offsets[i]
            body_lines = [line]
            i += 1
            while i < n:
                body_lines.append(lines[i])
                closing = _FENCE_RE.match(lines[i].rstrip("\n"))
                if closing and closing.group(2)[0] == marker[0] and len(closing.group(2)) >= len(marker) \
                        and not closing.group(3).strip():
                    i += 1
                    break
                i += 1
            body = "".join(body_lines)
            blocks.append(_Block(text=body.rstrip("\n"), kind="code", start=start,
                                 end=start + len(body), heading_path=path(),
                                 atomic=True, lang=lang, depth=depth()))
            continue

        stripped = line.strip()

        # --- ATX heading -------------------------------------------------
        atx = _ATX_RE.match(line.rstrip("\n"))
        if atx:
            flush()
            level, title = len(atx.group(1)), atx.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            i += 1
            continue

        # --- setext heading / rst underline ------------------------------
        if stripped and i + 1 < n:
            nxt = lines[i + 1].rstrip("\n")
            if (_SETEXT_RE.match(nxt) or _RST_UNDERLINE_RE.match(nxt)) and \
                    len(nxt.strip()) >= max(3, len(stripped) // 2) and not buf:
                flush()
                level = 1 if nxt.strip()[0] in "=#" else 2
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, stripped))
                i += 2
                continue

        # --- table: keep contiguous pipe rows atomic ---------------------
        if stripped.startswith("|") and stripped.endswith("|"):
            flush()
            start = offsets[i]
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            body = "".join(rows)
            blocks.append(_Block(text=body.rstrip("\n"), kind="table", start=start,
                                 end=start + len(body), heading_path=path(),
                                 atomic=True, depth=depth()))
            continue

        # --- blank line ends a paragraph ---------------------------------
        if not stripped:
            flush()
            i += 1
            continue

        if buf_start is None:
            buf_start = offsets[i]
        buf.append(line)
        i += 1

    flush()
    return blocks


# ---------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[`])")


def _overlap_tail(text: str, tokens: int) -> str:
    """Last ~`tokens` tokens of `text`, cut at a sentence or line boundary.

    Returns a *verbatim slice* of `text`, never a re-joined one: reassembling
    sentences with spaces destroys markdown (a fence opener ends up inline) and
    the mangled text is then what gets embedded. Sentence alignment still
    matters — a mid-sentence tail adds noise to the next chunk's embedding,
    which is the opposite of what overlap is for — so we pick the latest
    boundary whose suffix fits the budget.
    """
    if tokens <= 0 or not text.strip():
        return ""
    # candidate cut points: sentence ends, then line starts as a fallback
    cuts = [m.end() for m in _SENT_SPLIT_RE.finditer(text)]
    if not cuts:
        cuts = [i + 1 for i, ch in enumerate(text) if ch == "\n"]
    for cut in cuts:                      # earliest valid cut = largest fitting tail
        if count_tokens(text[cut:]) > tokens:
            continue
        if not _fence_safe(text, cut):
            continue
        tail = text[cut:].strip()
        return tail if count_tokens(tail) <= tokens else truncate_tokens(tail, tokens)
    # No boundary works. Returning nothing is correct: the alternative is a hard
    # character cut that can slice a code fence in half, and a chunk carrying
    # half a fence is worse than one carrying no overlap at all.
    return ""


def _fence_safe(text: str, cut: int) -> bool:
    """True when `text[cut:]` does not start inside, or with, a code fence.

    `_SENT_SPLIT_RE` allows a backtick to open a sentence (```` `uv` is fast ````
    is a real sentence), which means a fence line looks like a sentence start and
    a cut can land immediately before ```` ```bash ```` or, worse, before a bare
    closing ```` ``` ````. Either produces a chunk with an odd number of fence
    markers: broken markdown, and a renderer downstream treats the entire rest of
    the document as code.
    """
    if text.count("```", 0, cut) % 2:          # the cut is inside a fenced block
        return False
    tail = text[cut:].lstrip()
    if tail.startswith("```") or tail.startswith("~~~"):
        return False
    return tail.count("```") % 2 == 0


def _split_oversized(block: _Block, max_tokens: int) -> list[_Block]:
    """Break a single block that exceeds the hard cap.

    Code splits on line boundaries (indentation is meaning); prose splits on
    sentence boundaries. Either way we never cut mid-token-soup.

    A split fenced code block gets its fence re-opened and re-closed on every
    piece. Otherwise the first piece has an opener with no closer and the last
    has a closer with no opener: the markdown is broken, the language tag is
    lost on every piece but the first, and a downstream renderer shows the rest
    of the document as one enormous code block.
    """
    if count_tokens(block.text) <= max_tokens:
        return [block]

    lines = block.text.splitlines(keepends=True)
    fence = _FENCE_RE.match(lines[0].rstrip("\n")) if lines else None
    is_fenced = block.kind == "code" and fence is not None

    opener = closer = ""
    body_text = block.text
    head_len = tail_len = 0
    if is_fenced:
        opener = lines[0] if lines[0].endswith("\n") else lines[0] + "\n"
        head_len = len(lines[0])
        marker = fence.group(2)                      # the ``` / ~~~ run itself
        closer = f"{marker}\n"
        last = _FENCE_RE.match(lines[-1].rstrip("\n")) if len(lines) > 1 else None
        if last and not last.group(3).strip():       # a real closing fence
            body_text = "".join(lines[1:-1])
            tail_len = len(lines[-1])
        else:                                        # unterminated fence in the source
            body_text = "".join(lines[1:])
        # Leave room for the wrapper we re-add to every piece.
        max_tokens = max(32, max_tokens - count_tokens(opener) - count_tokens(closer))

    units = (body_text.splitlines(keepends=True)
             if block.kind in ("code", "table", "notebook")
             else [s + " " for s in _SENT_SPLIT_RE.split(body_text)])

    pieces: list[str] = []
    cur: list[str] = []
    cur_tokens = 0
    for unit in units:
        ut = count_tokens(unit)
        if cur and cur_tokens + ut > max_tokens:
            pieces.append("".join(cur))
            cur, cur_tokens = [], 0
        cur.append(unit)
        cur_tokens += ut
    if cur:
        pieces.append("".join(cur))
    if not pieces:
        return [block]

    # Character offsets must keep pointing into the *original* document — they
    # are what `_chunk_body` slices to recover verbatim text — so the synthetic
    # opener/closer we add here must not shift them. The first piece absorbs the
    # real opener's length and the last piece the real closer's.
    out: list[_Block] = []
    offset = block.start
    for i, piece in enumerate(pieces):
        span = len(piece) + (head_len if i == 0 else 0) + \
            (tail_len if i == len(pieces) - 1 else 0)
        text = (f"{opener}{piece.rstrip(chr(10))}\n{closer}" if is_fenced else piece)
        out.append(_Block(text=text.rstrip("\n"), kind=block.kind, start=offset,
                          end=offset + span, heading_path=block.heading_path,
                          atomic=True, lang=block.lang, depth=block.depth))
        offset += span
    return out


#: A heading change only breaks a chunk early once the chunk has reached this
#: fraction of the target. Without it, technical prose — which is full of short
#: H3 subsections — fragments into 200-token chunks against a 512-token target,
#: and small chunks retrieve worse: less context per hit, more hits needed to
#: cover an answer, and an embedding dominated by whichever few sentences
#: happened to land inside.
HEADING_FLUSH_RATIO = 0.6

#: Depth at or above which a heading change is treated as a real topic shift
#: worth breaking on regardless of size. An H1/H2 boundary usually means "new
#: subject"; an H3/H4 inside the same H2 is usually the same idea continued.
TOPIC_HEADING_DEPTH = 2

#: Even a topic-level heading change will not break a chunk this small. Short
#: sections ("**Type:** Build", a two-line preamble, a one-sentence aside) are
#: common in structured lesson formats, and a 60-token chunk is not a useful
#: retrieval unit — there is not enough text for the embedding to mean much, and
#: it displaces a real answer from the top-k.
TOPIC_FLUSH_RATIO = 0.25


def _should_flush_on_heading(prev: _Block, nxt: _Block, cur_tokens: int,
                             target: int, min_tokens: int) -> bool:
    """Whether a heading boundary between `prev` and `nxt` should end the chunk.

    Structure-aware chunking balances two failure modes: ignoring headings
    produces chunks that mix unrelated topics, while obeying every heading
    produces chunks too small to answer anything. So:

    * same section → never break;
    * topic-level (H1/H2) change → break, once the chunk is at least a quarter
      of the target;
    * deeper subsection change → break only once the chunk is substantial (60%
      of target), because an H3 inside an H2 is usually the same idea continued.
    """
    if nxt.heading_path == prev.heading_path:
        return False
    if cur_tokens < min_tokens:
        return False
    if nxt.depth and nxt.depth <= TOPIC_HEADING_DEPTH:
        return cur_tokens >= target * TOPIC_FLUSH_RATIO
    return cur_tokens >= target * HEADING_FLUSH_RATIO


def _pack(blocks: list[_Block], target: int, max_tokens: int,
          overlap: int, min_tokens: int) -> list[Chunk]:
    """Greedy pack with a structure-aware flush and sentence-aligned overlap.

    Note that `max_tokens` bounds the *packed content*; the overlap tail is
    added on emit and can push a chunk up to `overlap` tokens beyond it. That is
    intentional — truncating the overlap to respect the cap would cut it
    mid-sentence, which defeats its purpose — and both defaults sit far below
    any embedding model's window.
    """
    chunks: list[Chunk] = []
    cur: list[_Block] = []
    cur_tokens = 0

    def emit() -> None:
        nonlocal cur, cur_tokens
        if not cur:
            return
        body = "\n\n".join(b.text for b in cur).strip()
        if not body:
            cur, cur_tokens = [], 0
            return
        kinds = {b.kind for b in cur}
        kind = kinds.pop() if len(kinds) == 1 else "prose"

        # Overlap is a prose device. Repeating the tail of a code fence or a
        # table row into the next chunk only adds unparseable noise, so skip it
        # when the previous chunk ended on one.
        prev_tail = ""
        if chunks and overlap and chunks[-1].last_kind not in ("code", "table"):
            prev_tail = _overlap_tail(chunks[-1].body, overlap)
        if prev_tail and not body.startswith(prev_tail):
            body = f"{prev_tail}\n\n{body}"

        # A merged chunk can span several sections. `heading_path` names the
        # section that contributes the most tokens (the one a reader would say
        # the chunk is "in"); `sections` keeps the full span so the contextual
        # prefix can list every heading the chunk actually covers.
        weights: dict[tuple[str, ...], int] = {}
        seen: list[list[str]] = []
        for b in cur:
            key = tuple(b.heading_path)
            weights[key] = weights.get(key, 0) + count_tokens(b.text)
            if b.heading_path and b.heading_path not in seen:
                seen.append(list(b.heading_path))
        dominant = max(weights.items(), key=lambda kv: kv[1])[0] if weights else ()

        chunks.append(Chunk(body=body, index=len(chunks),
                            heading_path=list(dominant), kind=kind,
                            sections=[" > ".join(p) for p in seen],
                            start_char=cur[0].start, end_char=cur[-1].end,
                            lang=next((b.lang for b in cur if b.lang), ""),
                            last_kind=cur[-1].kind,
                            tokens=count_tokens(body)))
        cur, cur_tokens = [], 0

    for block in blocks:
        for piece in _split_oversized(block, max_tokens):
            pt = count_tokens(piece.text)
            if cur and (cur_tokens + pt > target
                        or _should_flush_on_heading(cur[-1], piece, cur_tokens,
                                                    target, min_tokens)):
                emit()
            cur.append(piece)
            cur_tokens += pt
            if cur_tokens >= target:
                emit()
    emit()

    # merge a runt tail into its predecessor rather than embedding a fragment
    if len(chunks) > 1 and chunks[-1].tokens < min_tokens:
        tail = chunks.pop()
        prev = chunks[-1]
        prev.body = f"{prev.body}\n\n{tail.body}"
        prev.end_char = tail.end_char
        prev.last_kind = tail.last_kind
        for s in tail.sections:
            if s not in prev.sections:
                prev.sections.append(s)
        prev.tokens = count_tokens(prev.body)
    return chunks


# ---------------------------------------------------------------------------
# code chunking
# ---------------------------------------------------------------------------
_DEF_PATTERNS: dict[str, re.Pattern] = {
    "python": re.compile(r"^(?:@\w|(?:async\s+)?def\s+(\w+)|class\s+(\w+))", re.M),
    "typescript": re.compile(
        r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\s+(\w+)|class\s+(\w+)"
        r"|(?:const|let|var)\s+(\w+)\s*[:=]\s*(?:async\s*)?(?:\(|function)"
        r"|interface\s+(\w+)|type\s+(\w+)\s*=)", re.M),
    "rust": re.compile(r"^(?:pub\s+)?(?:async\s+)?(?:fn\s+(\w+)|struct\s+(\w+)"
                       r"|enum\s+(\w+)|impl(?:<[^>]*>)?\s+(\w+)|trait\s+(\w+)|mod\s+(\w+))", re.M),
    "julia": re.compile(r"^(?:function\s+(\w+)|struct\s+(\w+)|module\s+(\w+)|macro\s+(\w+))", re.M),
    "go": re.compile(r"^(?:func\s+(?:\([^)]*\)\s*)?(\w+)|type\s+(\w+))", re.M),
    "java": re.compile(r"^\s*(?:public|private|protected|static|final|abstract|\s)*"
                       r"(?:class|interface|enum|record)\s+(\w+)", re.M),
    "shell": re.compile(r"^(?:function\s+)?(\w+)\s*\(\)\s*\{", re.M),
    "sql": re.compile(r"^\s*(?:CREATE|ALTER|DROP)\s+(?:OR\s+REPLACE\s+)?"
                      r"(?:TABLE|VIEW|FUNCTION|PROCEDURE|INDEX)\s+(?:IF\s+NOT\s+EXISTS\s+)?"
                      r"[`\"\[]?(\w+)", re.M | re.I),
}
_DEF_PATTERNS["javascript"] = _DEF_PATTERNS["typescript"]
_DEF_PATTERNS["c"] = _DEF_PATTERNS["cpp"] = re.compile(
    r"^[A-Za-z_][\w\s\*&:<>,]*\s[\*&]?(\w+)\s*\([^;]*\)\s*\{", re.M)
_DEF_PATTERNS["ruby"] = re.compile(r"^\s*(?:def\s+(\w+)|class\s+(\w+)|module\s+(\w+))", re.M)


def _symbol_name(match: re.Match) -> str:
    for g in match.groups():
        if g:
            return g
    return ""


def _chunk_code(text: str, lang: str, target: int, max_tokens: int,
                overlap: int, min_tokens: int) -> list[Chunk]:
    """Split source on top-level definition boundaries.

    Regex, not a full parser, deliberately: CodeForge already has real
    tree-sitter-grade parsers for Python/JS-TS in `codeforge.parsing`, but this
    chunker must degrade gracefully across Rust, Julia, shell and whatever else
    a curriculum throws at it. A definition-aligned regex split is far better
    than fixed line windows and never fails on an unsupported language.
    """
    lines = text.splitlines(keepends=True)
    line_offsets, pos = [], 0
    for ln in lines:
        line_offsets.append(pos)
        pos += len(ln)

    pattern = _DEF_PATTERNS.get(lang)
    boundaries: list[int] = [0]
    if pattern:
        for m in pattern.finditer(text):
            # column 0 only: nested defs stay with their parent
            line_start = text.rfind("\n", 0, m.start()) + 1
            if m.start() == line_start:
                idx = text.count("\n", 0, m.start())
                if idx not in boundaries:
                    boundaries.append(idx)
    boundaries = sorted(set(boundaries))

    segments: list[tuple[int, int, str]] = []       # (start_line, end_line, symbol)
    for bi, start in enumerate(boundaries):
        end = boundaries[bi + 1] if bi + 1 < len(boundaries) else len(lines)
        if end <= start:
            continue
        sym = ""
        if pattern:
            m = pattern.match(lines[start] if start < len(lines) else "")
            if m:
                sym = _symbol_name(m)
        segments.append((start, end, sym))

    chunks: list[Chunk] = []
    cur: list[tuple[int, int, str]] = []
    cur_tokens = 0

    def emit() -> None:
        nonlocal cur, cur_tokens
        if not cur:
            return
        s, e = cur[0][0], cur[-1][1]
        body = "".join(lines[s:e]).rstrip("\n")
        if body.strip():
            syms = [c[2] for c in cur if c[2]]
            chunks.append(Chunk(
                body=body, index=len(chunks), kind="code", lang=lang,
                symbol=", ".join(syms[:4]),
                start_char=line_offsets[s] if s < len(line_offsets) else 0,
                end_char=(line_offsets[e] if e < len(line_offsets) else len(text)),
                start_line=s + 1, end_line=e, tokens=count_tokens(body)))
        cur, cur_tokens = [], 0

    for seg in segments:
        seg_text = "".join(lines[seg[0]:seg[1]])
        st = count_tokens(seg_text)
        if st > max_tokens:
            emit()
            # one huge function: window it, keeping the signature on each piece
            step = max(10, int(len(lines[seg[0]:seg[1]]) * max_tokens / max(st, 1)))
            ov = max(2, step // 8)
            i = seg[0]
            while i < seg[1]:
                j = min(seg[1], i + step)
                body = "".join(lines[i:j]).rstrip("\n")
                if body.strip():
                    chunks.append(Chunk(
                        body=body, index=len(chunks), kind="code", lang=lang,
                        symbol=seg[2],
                        start_char=line_offsets[i] if i < len(line_offsets) else 0,
                        end_char=line_offsets[j] if j < len(line_offsets) else len(text),
                        start_line=i + 1, end_line=j, tokens=count_tokens(body)))
                if j >= seg[1]:
                    break
                i = j - ov
            continue
        if cur and cur_tokens + st > target:
            emit()
        cur.append(seg)
        cur_tokens += st
    emit()

    if len(chunks) > 1 and chunks[-1].tokens < min_tokens:
        tail = chunks.pop()
        prev = chunks[-1]
        prev.body = f"{prev.body}\n{tail.body}"
        prev.end_line, prev.end_char = tail.end_line, tail.end_char
        prev.symbol = ", ".join(x for x in (prev.symbol, tail.symbol) if x)
        prev.tokens = count_tokens(prev.body)
    return chunks or [Chunk(body=text.strip(), kind="code", lang=lang,
                            start_line=1, end_line=len(lines),
                            tokens=count_tokens(text))]


def _chunk_notebook(text: str, target: int, max_tokens: int,
                    overlap: int, min_tokens: int) -> list[Chunk]:
    """Jupyter notebook → markdown-ish source, then normal prose chunking."""
    import json
    try:
        nb = json.loads(text)
    except (ValueError, TypeError):
        return _pack(_parse_markdown_blocks(text), target, max_tokens, overlap, min_tokens)
    parts: list[str] = []
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        if cell.get("cell_type") == "code":
            parts.append(f"```python\n{src}\n```")
        else:
            parts.append(src)
    merged = "\n\n".join(parts)
    out = _pack(_parse_markdown_blocks(merged), target, max_tokens, overlap, min_tokens)
    for c in out:
        c.kind = "notebook"
    return out


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
Contextualizer = Callable[[str, str], str]
"""(document_text, chunk_body) -> one-or-two-sentence situating context.

Wire an LLM here for Anthropic-style contextual retrieval. Called once per
chunk at ingestion time, so budget accordingly (~1 call per 512 tokens of
corpus). The deterministic heading prefix is applied either way.
"""


@dataclass
class ChunkConfig:
    target_tokens: int = TARGET_TOKENS
    max_tokens: int = MAX_TOKENS
    min_tokens: int = MIN_TOKENS
    overlap_tokens: int = OVERLAP_TOKENS
    contextualize: bool = True          # prepend title + heading path
    contextualizer: Contextualizer | None = None

    @classmethod
    def from_settings(cls, settings) -> "ChunkConfig":
        get = lambda name, default: getattr(settings, name, default)  # noqa: E731
        return cls(
            target_tokens=int(get("chunk_target_tokens", TARGET_TOKENS)),
            max_tokens=int(get("chunk_max_tokens", MAX_TOKENS)),
            min_tokens=int(get("chunk_min_tokens", MIN_TOKENS)),
            overlap_tokens=int(get("chunk_overlap_tokens", OVERLAP_TOKENS)),
            contextualize=bool(get("chunk_contextualize", True)),
        )


def detect_kind(path: str = "", lang: str = "") -> tuple[str, str]:
    """(kind, lang) for a filename or explicit language. kind ∈ prose|code|notebook."""
    if lang:
        lang = lang.lower()
        if lang in ("md", "markdown", "rst", "text", "txt", "prose"):
            return "prose", ""
        return "code", lang
    ext = ("." + path.rsplit(".", 1)[-1].lower()) if "." in path else ""
    if ext == ".ipynb":
        return "notebook", "python"
    if ext in CODE_EXTS:
        return "code", CODE_EXTS[ext]
    if ext in PROSE_EXTS or not ext:
        return "prose", ""
    return "prose", ""


def chunk_document(text: str, *, title: str = "", path: str = "", lang: str = "",
                   config: ChunkConfig | None = None,
                   extra_context: str = "") -> list[Chunk]:
    """Split `text` into retrieval chunks with contextual prefixes.

    Args:
        text: raw document content.
        title: document title, used in the contextual prefix.
        path: filename/path — decides prose vs code and names the source.
        lang: explicit language override (skips extension sniffing).
        config: sizing / contextualisation knobs.
        extra_context: caller-supplied situating line, e.g.
            "Phase 3 (Deep Learning Core), lesson 05, Build, Python".
            This is where curriculum metadata earns its keep: it makes a chunk
            findable by phase and lesson even when the body never says either.

    Returns:
        Chunks in document order, `index` assigned, `context` filled in.
    """
    cfg = config or ChunkConfig()
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return []

    kind, detected_lang = detect_kind(path, lang)
    if kind == "code":
        chunks = _chunk_code(text, detected_lang, cfg.target_tokens, cfg.max_tokens,
                             cfg.overlap_tokens, cfg.min_tokens)
    elif kind == "notebook":
        chunks = _chunk_notebook(text, cfg.target_tokens, cfg.max_tokens,
                                 cfg.overlap_tokens, cfg.min_tokens)
    else:
        chunks = _pack(_parse_markdown_blocks(text), cfg.target_tokens,
                       cfg.max_tokens, cfg.overlap_tokens, cfg.min_tokens)

    for i, chunk in enumerate(chunks):
        chunk.index = i
        if cfg.contextualize:
            chunk.context = _build_context(chunk, title=title, path=path,
                                           extra=extra_context, total=len(chunks))
            if cfg.contextualizer:
                try:
                    llm_ctx = cfg.contextualizer(text, chunk.body)
                    if llm_ctx and llm_ctx.strip():
                        chunk.context = f"{chunk.context}\n{llm_ctx.strip()}"
                except Exception as exc:  # noqa: BLE001 — never fail ingest on this
                    log.warning("contextualizer failed on chunk %d: %s", i, exc)
        chunk.tokens = count_tokens(chunk.text)
    return chunks


def _build_context(chunk: Chunk, *, title: str, path: str, extra: str, total: int) -> str:
    """Deterministic contextual prefix.

    Format is a compact metadata line rather than a sentence: embedding models
    handle 'A > B > C' breadcrumbs well, and BM25 gets the section names as
    literal terms it can match — the second half of contextual retrieval, for
    free.
    """
    bits: list[str] = []
    if title:
        bits.append(title)
    elif path:
        bits.append(path)
    if extra:
        bits.append(extra)
    # List every section the chunk spans, not just the dominant one: BM25 can
    # then match a query naming any of them, and the embedding sees the whole
    # topical range rather than a label that covers only part of the body.
    if chunk.sections:
        bits.append(" ; ".join(chunk.sections[:4]))
    elif chunk.heading_path:
        bits.append(" > ".join(h for h in chunk.heading_path if h))
    if chunk.symbol:
        bits.append(f"{chunk.lang or 'code'} {chunk.symbol}")
    elif chunk.kind == "code" and chunk.lang:
        bits.append(f"{chunk.lang} source")
    header = " | ".join(bits)
    if total > 1:
        header = f"{header} | part {chunk.index + 1}/{total}" if header else \
            f"part {chunk.index + 1}/{total}"
    return f"[{header}]" if header else ""


def chunk_texts(chunks: Iterable[Chunk]) -> list[str]:
    """Embedding/index texts for a chunk list (convenience)."""
    return [c.text for c in chunks]
