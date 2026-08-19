"""The upwork-proposal skill's hard rules, asserted against its own worked
examples.

Examples steer a model harder than prose rules do, so an example that breaks
the rule above it actively teaches the wrong behaviour. Two such defects
shipped undetected: Example 1 claimed a past job happened "last year" when its
profile block carried no date, and Example 2 said "repo" on a post that only
said "we have the code" -- the exact word references/easy-english.md names as
its counterexample. Both are the fabrication and jargon classes the skill
exists to prevent.

Content-only. Nothing here imports codeforge; the skill is not wired into the
product (no skill loader exists yet), so this guards the text itself.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "upwork-proposal"

pytestmark = pytest.mark.skipif(
    not SKILL_DIR.is_dir(), reason="upwork-proposal skill not present in this checkout"
)

MIN_WORDS, MAX_WORDS = 150, 220

BANNED_WORDS = [
    "leverage", "seamless", "cutting-edge", "passionate", "synergy", "robust",
    "proven track record", "i am confident that", "fast-paced", "delve", "tapestry",
]

BANNED_OPENERS = [
    "hi ", "hello", "dear ", "i came across your post",
    "i am writing to express my interest", "i am excited", "i'm excited",
]

# references/easy-english.md: "Watch for the invisible ones." Fine only when the
# client used the word first.
JARGON = [
    "repo", "staging", "endpoint", "deploy", "migration", "refactor",
    "stack", "ci", "environment", "schema",
]

# The fabrication class: a time claim the profile block never supplied.
TIME_CLAIMS = [
    "last year", "last month", "years ago", "months ago", "a year ago",
]


def _examples() -> list[tuple[str, str, str]]:
    """(label, job post + profile block, proposal) per worked example."""
    text = (SKILL_DIR / "references" / "examples.md").read_text()
    sections = re.split(r"^## Example ", text, flags=re.M)[1:]
    out = []
    for sec in sections:
        label = sec.splitlines()[0].strip()
        proposals = re.findall(r"```text\n(.*?)```", sec, re.S)
        assert len(proposals) == 1, f"Example {label}: expected 1 proposal block"
        source = sec.split("### The proposal")[0]
        out.append((label, source, proposals[0].strip()))
    assert out, "no worked examples found"
    return out


EXAMPLES = _examples()
IDS = [label for label, _, _ in EXAMPLES]


@pytest.mark.parametrize("label,source,proposal", EXAMPLES, ids=IDS)
def test_example_obeys_length_rules(label, source, proposal):
    words = len(proposal.split())
    assert MIN_WORDS <= words <= MAX_WORDS, f"{label}: {words} words, want {MIN_WORDS}-{MAX_WORDS}"
    paras = [p for p in proposal.split("\n\n") if p.strip()]
    assert 3 <= len(paras) <= 4, f"{label}: {len(paras)} paragraphs, want 3-4"


@pytest.mark.parametrize("label,source,proposal", EXAMPLES, ids=IDS)
def test_example_avoids_banned_language(label, source, proposal):
    low = proposal.lower()
    for phrase in BANNED_WORDS:
        assert not re.search(rf"\b{re.escape(phrase)}\b", low), f"{label}: banned {phrase!r}"
    for opener in BANNED_OPENERS:
        assert not low.startswith(opener), f"{label}: opens with {opener!r}"
    assert "!" not in proposal, f"{label}: exclamation mark"
    assert "—" not in proposal and "–" not in proposal, f"{label}: em/en dash"
    assert proposal.isascii(), f"{label}: non-ascii (emoji or smart quotes)"
    for line in proposal.splitlines():
        assert not line.lstrip().startswith(("- ", "* ", "#")), f"{label}: bullet or heading"


@pytest.mark.parametrize("label,source,proposal", EXAMPLES, ids=IDS)
def test_example_uses_no_jargon_the_client_did_not(label, source, proposal):
    """Regression for Example 2's "repo"."""
    low, src = proposal.lower(), source.lower()
    for word in JARGON:
        if re.search(rf"\b{word}\b", low):
            assert re.search(rf"\b{word}\b", src), (
                f"{label}: uses {word!r} but neither the post nor the profile does"
            )


@pytest.mark.parametrize("label,source,proposal", EXAMPLES, ids=IDS)
def test_example_invents_no_time_claim(label, source, proposal):
    """Regression for Example 1's "last year"."""
    low, src = proposal.lower(), source.lower()
    for claim in TIME_CLAIMS:
        if claim in low:
            assert claim in src, f"{label}: claims {claim!r}, unsourced from post or profile"


def test_skill_frontmatter_is_valid():
    lines = (SKILL_DIR / "SKILL.md").read_text().splitlines()
    assert lines[0] == "---", "SKILL.md must open with YAML frontmatter"
    end = lines.index("---", 1)
    fm = dict(
        (k.strip(), v.strip())
        for k, _, v in (ln.partition(":") for ln in lines[1:end])
        if k.strip()
    )
    assert fm.get("name") == SKILL_DIR.name, "frontmatter name must match directory"
    assert re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", fm["name"])
    assert len(fm.get("description", "")) > 40, "description drives skill selection"


def test_skill_markers_cannot_hijack_the_mock_provider():
    """MockProvider switches on substring `TASK:<kind>` markers, so a skill whose
    text carried one would misroute every offline test once injected into a
    system prompt."""
    for path in SKILL_DIR.rglob("*.md"):
        assert "TASK:" not in path.read_text(), f"{path.name} contains a TASK: marker"


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.replace("\n", " ")) if s.strip()]


@pytest.mark.parametrize("label,source,proposal", EXAMPLES, ids=IDS)
def test_example_opening_is_at_most_three_sentences(label, source, proposal):
    """SKILL.md Step 4: 'Opening, 1-3 sentences.'"""
    opening = _sentences(proposal.split("\n\n")[0])
    assert 1 <= len(opening) <= 3, f"{label}: opening is {len(opening)} sentences"


@pytest.mark.parametrize("label,source,proposal", EXAMPLES, ids=IDS)
def test_example_sentence_lengths(label, source, proposal):
    """references/easy-english.md: most sentences under 15 words, hard cap 40."""
    lengths = [len(s.split()) for s in _sentences(proposal)]
    longest = max(lengths)
    assert longest <= 40, f"{label}: {longest}-word sentence exceeds the 40-word cap"
    median = statistics.median(lengths)
    assert median <= 15, f"{label}: median sentence is {median} words, want <= 15"
