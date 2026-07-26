"""Ingest the *AI Engineering from Scratch* curriculum into a knowledge scope.

Why the repository and not the website. `aiengineeringfromscratch.com` renders
entirely client-side — `site/build.js` compiles the repo into `site/data.js` and
the browser fills the tables in. Fetching the HTML gets you navigation chrome
and an empty `<tbody>`; the 503 lessons are not in it. The repository *is* the
corpus, and it is better structured than the rendered page anyway.

Repository layout this understands::

    phases/<NN>-<phase-slug>/
        README.md                     phase overview
        <NN>-<lesson-slug>/
            docs/en.md                the lesson narrative  ← the primary text
            code/main.{py,ts,rs,jl}   reference implementation
            notebook/*.md|*.py        walkthrough
            outputs/*.md              prompt artifacts the lesson produces
            quiz.json                 graded questions + explanations
            tests/                    verification
    glossary/{terms,myths}.md
    ROADMAP.md, README.md, AGENTS.md, LESSON_TEMPLATE.md

What makes this ingester more than `walk + embed`:

* **Every chunk is situated.** A lesson's phase number, phase name, lesson
  number, lesson title, type (Build/Learn) and languages are folded into the
  contextual prefix of every chunk derived from that lesson — including its code
  files, which otherwise contain no clue which lesson they belong to. Ask "show
  me the Rust code for tokenizers in phase 10" and the retrieval has something
  to match on. Without this, `code/main.py` is 500 near-identical filenames.
* **Front-matter is parsed, not embedded blind.** `**Type:** Build`,
  `**Languages:** Python, Rust`, `**Prerequisites:** …` and `**Time:** …` become
  structured metadata *and* part of the prefix.
* **quiz.json becomes prose.** A JSON array of questions is close to useless to
  a retriever; rendered as question/answer/explanation text it is some of the
  highest-value content in the repo, because the explanations are exactly the
  short factual statements a RAG answer needs.
* **Assets are skipped.** 298 SVGs and 313 `.gitkeep` files carry no retrievable
  text and only dilute the index.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("codeforge.ingestion.curriculum")

DEFAULT_REPO_URL = "https://github.com/rohitg00/ai-engineering-from-scratch"
SITE_URL = "https://aiengineeringfromscratch.com"

# Text-bearing extensions worth indexing, by role.
PROSE_EXTS = {".md", ".markdown", ".rst", ".txt"}
CODE_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".jl", ".go", ".sh",
             ".sql", ".ipynb", ".yml", ".yaml"}
SKIP_NAMES = {".gitkeep", ".gitignore", "VERSION", "LICENSE"}
SKIP_DIRS = {"assets", "node_modules", "__pycache__", ".git", ".venv", "venv"}

# Root-level documents that give the corpus its spine.
ROOT_DOCS = ["README.md", "ROADMAP.md", "AGENTS.md", "LESSON_TEMPLATE.md",
             "CONTRIBUTING.md", "CHANGELOG.md", "FORKING.md",
             "glossary/terms.md", "glossary/myths.md", "glossary/README.md"]

_PHASE_DIR_RE = re.compile(r"^(\d{2})-(.+)$")
_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.M)
_FIELD_RE = re.compile(r"^\*\*(Type|Languages|Prerequisites|Time|Status)\:?\*\*\s*(.+?)\s*$",
                       re.M | re.I)


def _slug_to_title(slug: str) -> str:
    """'deep-learning-core' → 'Deep Learning Core' (acronyms preserved)."""
    keep = {"ai", "ml", "nlp", "llm", "llms", "rl", "gpu", "api", "apis", "cv",
            "mcp", "rag", "gan", "gans", "vae", "cnn", "rnn", "lstm", "gpt",
            "bert", "svm", "pca", "kv", "io", "ci", "cd", "ui", "sdk"}
    words = []
    for w in slug.replace("_", "-").split("-"):
        if not w:
            continue
        words.append(w.upper() if w.lower() in keep else w.capitalize())
    return " ".join(words)


@dataclass
class Lesson:
    phase_num: str
    phase_slug: str
    phase_title: str
    num: str
    slug: str
    title: str
    path: Path
    kind: str = ""                     # Build | Learn
    languages: str = ""
    prerequisites: str = ""
    time: str = ""

    @property
    def ref(self) -> str:
        """Stable human reference, e.g. '03.05'. Matches the repo's own
        'Lesson 03.04' cross-reference style, so a query copied out of a lesson
        finds the lesson it points at."""
        return f"{self.phase_num}.{self.num}"

    def context_line(self, role: str = "") -> str:
        """The situating line folded into every chunk's contextual prefix."""
        bits = [f"Lesson {self.ref}: {self.title}",
                f"Phase {int(self.phase_num)} ({self.phase_title})"]
        if self.kind:
            bits.append(self.kind)
        if self.languages:
            bits.append(self.languages)
        if role:
            bits.append(role)
        return " · ".join(bits)

    def metadata(self, role: str = "") -> dict:
        return {"source": "ai-engineering-from-scratch",
                "phase": int(self.phase_num), "phase_slug": self.phase_slug,
                "phase_title": self.phase_title, "lesson": int(self.num),
                "lesson_ref": self.ref, "lesson_slug": self.slug,
                "lesson_title": self.title, "type": self.kind,
                "languages": [x.strip() for x in self.languages.split(",") if x.strip()],
                "prerequisites": self.prerequisites, "time": self.time,
                "role": role,
                "url": f"{SITE_URL}/catalog.html"}


@dataclass
class IngestReport:
    lessons: int = 0
    documents: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    skipped: int = 0
    failed: list[str] = field(default_factory=list)
    by_role: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"lessons": self.lessons, "documents": self.documents,
                "added": self.added, "updated": self.updated,
                "unchanged": self.unchanged, "skipped": self.skipped,
                "failed": self.failed[:20], "failed_count": len(self.failed),
                "by_role": self.by_role}


# ---------------------------------------------------------------------------
# repository acquisition
# ---------------------------------------------------------------------------
def ensure_repo(dest: Path, url: str = DEFAULT_REPO_URL, refresh: bool = True,
                depth: int = 1) -> Path:
    """Clone `url` to `dest`, or fast-forward an existing clone.

    Shallow by default — the curriculum's history is irrelevant to retrieval and
    a full clone is a great deal of data for no benefit.
    """
    dest = Path(dest).expanduser().resolve()
    if (dest / ".git").is_dir():
        if refresh:
            try:
                _git(dest, "fetch", "--depth", str(depth), "origin")
                head = _git(dest, "rev-parse", "--abbrev-ref", "HEAD").strip() or "main"
                _git(dest, "reset", "--hard", f"origin/{head}")
                log.info("refreshed curriculum clone at %s", dest)
            except RuntimeError as exc:
                # A stale-but-present clone is far better than aborting the whole
                # ingest because the network blipped.
                log.warning("could not refresh clone (%s); using what is on disk", exc)
        return dest
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"{dest} exists and is not a git clone; refusing to overwrite")
    if not shutil.which("git"):
        raise RuntimeError("git is not installed; clone the repo manually and pass --clone-dir")
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("cloning %s → %s (depth=%d)", url, dest, depth)
    args = ["clone"] + (["--depth", str(depth)] if depth > 0 else []) + [url, str(dest)]
    proc = subprocess.run(["git", *args], capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"clone failed: {proc.stderr.strip()[:400]}")
    return dest


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True,
                          text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {proc.stderr.strip()[:300]}")
    return proc.stdout


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------
def phase_titles(root: Path) -> dict[str, str]:
    """Phase number → title, from each phase README's H1 when available.

    Prefer the README ('Phase 3: Deep Learning Core') over the directory slug:
    it is the name a human would use, so it is the name a query will contain.
    """
    titles: dict[str, str] = {}
    phases_dir = root / "phases"
    if not phases_dir.is_dir():
        return titles
    for d in sorted(phases_dir.iterdir()):
        m = _PHASE_DIR_RE.match(d.name)
        if not d.is_dir() or not m:
            continue
        num, slug = m.group(1), m.group(2)
        title = _slug_to_title(slug)
        readme = d / "README.md"
        if readme.is_file():
            try:
                h1 = _H1_RE.search(readme.read_text(encoding="utf-8", errors="replace"))
                if h1:
                    # 'Phase 3: Deep Learning Core' → 'Deep Learning Core'
                    title = re.sub(r"^Phase\s*\d+\s*[:—-]\s*", "", h1.group(1)).strip() or title
            except OSError:
                pass
        titles[num] = title
    return titles


def parse_lesson_header(text: str) -> dict[str, str]:
    """Pull `**Type:**`/`**Languages:**`/… out of a lesson's docs/en.md."""
    out: dict[str, str] = {}
    head = text[:4000]                 # the block is always near the top
    for m in _FIELD_RE.finditer(head):
        out[m.group(1).lower()] = m.group(2).strip()
    h1 = _H1_RE.search(head)
    if h1:
        out["title"] = h1.group(1).strip()
    return out


def discover_lessons(root: Path) -> list[Lesson]:
    """Every lesson directory under `phases/`, in curriculum order."""
    root = Path(root)
    titles = phase_titles(root)
    lessons: list[Lesson] = []
    phases_dir = root / "phases"
    if not phases_dir.is_dir():
        raise ValueError(f"{root} does not look like the curriculum repo (no phases/ dir)")
    for pdir in sorted(phases_dir.iterdir()):
        pm = _PHASE_DIR_RE.match(pdir.name)
        if not pdir.is_dir() or not pm:
            continue
        pnum, pslug = pm.group(1), pm.group(2)
        for ldir in sorted(pdir.iterdir()):
            lm = _PHASE_DIR_RE.match(ldir.name)
            if not ldir.is_dir() or not lm:
                continue
            lnum, lslug = lm.group(1), lm.group(2)
            lesson = Lesson(phase_num=pnum, phase_slug=pslug,
                            phase_title=titles.get(pnum, _slug_to_title(pslug)),
                            num=lnum, slug=lslug, title=_slug_to_title(lslug),
                            path=ldir)
            doc = ldir / "docs" / "en.md"
            if doc.is_file():
                try:
                    header = parse_lesson_header(doc.read_text(encoding="utf-8",
                                                               errors="replace"))
                    lesson.title = header.get("title") or lesson.title
                    lesson.kind = header.get("type", "")
                    lesson.languages = header.get("languages", "")
                    lesson.prerequisites = header.get("prerequisites", "")
                    lesson.time = header.get("time", "")
                except OSError as exc:
                    log.warning("could not read %s: %s", doc, exc)
            lessons.append(lesson)
    return lessons


# ---------------------------------------------------------------------------
# quiz rendering
# ---------------------------------------------------------------------------
def render_quiz(raw: str, lesson: Lesson) -> str:
    """quiz.json → retrievable markdown.

    The explanations are the point. They are short, self-contained, factual
    statements about the lesson's material — the ideal shape for a retrieved
    chunk — and in raw JSON form they are wrapped in punctuation and key names
    that add nothing but noise to an embedding.
    """
    try:
        items = json.loads(raw)
    except (ValueError, TypeError) as exc:
        log.warning("unparseable quiz for %s: %s", lesson.ref, exc)
        return ""
    if isinstance(items, dict):
        items = items.get("questions") or items.get("items") or []
    if not isinstance(items, list):
        return ""

    parts = [f"# Quiz: {lesson.title} (Lesson {lesson.ref})", ""]
    for i, q in enumerate(items, start=1):
        if not isinstance(q, dict):
            continue
        question = str(q.get("question", "")).strip()
        if not question:
            continue
        options = q.get("options") or []
        correct = q.get("correct")
        answer = ""
        if isinstance(correct, int) and 0 <= correct < len(options):
            answer = str(options[correct])
        elif isinstance(correct, str):
            answer = correct
        stage = str(q.get("stage", "")).strip()
        parts.append(f"## Q{i}. {question}" + (f"  _({stage})_" if stage else ""))
        if options:
            parts.append("")
            for opt in options:
                mark = "**correct**" if str(opt) == answer else ""
                parts.append(f"- {opt} {mark}".rstrip())
        if answer:
            parts.append(f"\n**Answer:** {answer}")
        expl = str(q.get("explanation", "")).strip()
        if expl:
            parts.append(f"\n**Why:** {expl}")
        parts.append("")
    return "\n".join(parts) if len(parts) > 2 else ""


# ---------------------------------------------------------------------------
# file → (role, indexable text)
# ---------------------------------------------------------------------------
ROLE_BY_DIR = {"docs": "lesson", "code": "reference code", "notebook": "notebook",
               "outputs": "prompt artifact", "tests": "tests"}


def _role_for(rel_parts: tuple[str, ...]) -> str:
    for part in rel_parts:
        if part in ROLE_BY_DIR:
            return ROLE_BY_DIR[part]
    return "lesson material"


def lesson_files(lesson: Lesson, *, include_code: bool = True,
                 include_outputs: bool = True, include_quiz: bool = True,
                 include_notebooks: bool = True,
                 max_file_kb: int = 512) -> list[tuple[Path, str, str]]:
    """Indexable files for one lesson as (path, role, kind) triples.

    `kind` is 'prose' | 'code' | 'quiz' and decides how the text is prepared.
    """
    out: list[tuple[Path, str, str]] = []
    wanted_dirs = {"docs"}
    if include_code:
        wanted_dirs.add("code")
        wanted_dirs.add("tests")
    if include_outputs:
        wanted_dirs.add("outputs")
    if include_notebooks:
        wanted_dirs.add("notebook")

    for path in sorted(lesson.path.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(lesson.path)
        if any(p in SKIP_DIRS for p in rel.parts):
            continue
        if path.name in SKIP_NAMES:
            continue
        if path.name == "quiz.json":
            if include_quiz:
                out.append((path, "quiz", "quiz"))
            continue
        top = rel.parts[0] if len(rel.parts) > 1 else ""
        if top and top not in wanted_dirs:
            continue
        ext = path.suffix.lower()
        if ext in PROSE_EXTS:
            kind = "prose"
        elif ext in CODE_EXTS:
            kind = "code"
        else:
            continue
        try:
            if path.stat().st_size > max_file_kb * 1024:
                continue
        except OSError:
            continue
        out.append((path, _role_for(rel.parts), kind))
    return out


# ---------------------------------------------------------------------------
# the ingester
# ---------------------------------------------------------------------------
def ingest_curriculum(knowledge, root: Path, *, scope: str = "org",
                      include_code: bool = True, include_outputs: bool = True,
                      include_quiz: bool = True, include_notebooks: bool = True,
                      include_root_docs: bool = True, limit: int = 0,
                      max_file_kb: int = 512, progress=None) -> IngestReport:
    """Ingest the curriculum at `root` into `knowledge` (a KnowledgeService).

    Args:
        knowledge: a `KnowledgeService`.
        root: path to the cloned repository.
        scope: knowledge scope — 'org' by default (shared, not personal).
        limit: stop after N lessons (for smoke tests).
        progress: optional `callable(done, total, label)` for CLI output.

    Returns an `IngestReport`. Individual file failures are collected rather
    than raised: a 503-lesson ingest that dies on one malformed file and has to
    restart from scratch is the difference between a usable tool and a demo.
    """
    root = Path(root).expanduser().resolve()
    lessons = discover_lessons(root)
    if limit:
        lessons = lessons[:limit]
    report = IngestReport(lessons=len(lessons))
    total = len(lessons) + (1 if include_root_docs else 0)

    for i, lesson in enumerate(lessons, start=1):
        for path, role, kind in lesson_files(
                lesson, include_code=include_code, include_outputs=include_outputs,
                include_quiz=include_quiz, include_notebooks=include_notebooks,
                max_file_kb=max_file_kb):
            try:
                _ingest_file(knowledge, scope, root, lesson, path, role, kind, report)
            except Exception as exc:                # noqa: BLE001 — keep going
                log.warning("failed to ingest %s: %s", path, exc)
                report.failed.append(str(path.relative_to(root)))
        if progress:
            progress(i, total, f"Lesson {lesson.ref} {lesson.title}")

    if include_root_docs:
        for rel in ROOT_DOCS:
            path = root / rel
            if not path.is_file():
                continue
            try:
                _ingest_root_doc(knowledge, scope, root, path, report)
            except Exception as exc:                # noqa: BLE001
                log.warning("failed to ingest %s: %s", path, exc)
                report.failed.append(rel)
        if progress:
            progress(total, total, "Curriculum overview docs")
    return report


def _ingest_file(knowledge, scope: str, root: Path, lesson: Lesson, path: Path,
                 role: str, kind: str, report: IngestReport) -> None:
    rel = str(path.relative_to(root))
    raw = path.read_text(encoding="utf-8", errors="replace")
    if kind == "quiz":
        text = render_quiz(raw, lesson)
        lang = ""
    else:
        text = raw
        lang = "" if kind == "prose" else ""     # let the chunker sniff the extension
    if not text.strip():
        report.skipped += 1
        return

    if role == "lesson":
        title = f"Lesson {lesson.ref}: {lesson.title}"
    elif role == "quiz":
        title = f"Quiz {lesson.ref}: {lesson.title}"
    else:
        title = f"Lesson {lesson.ref} {lesson.title} — {role} ({path.name})"

    tags = ["curriculum", f"phase-{int(lesson.phase_num)}", role.replace(" ", "-")]
    if lesson.kind:
        tags.append(lesson.kind.lower())
    for language in (lesson.languages or "").split(","):
        if language.strip():
            tags.append(language.strip().lower())

    _, outcome = knowledge.upsert_external(
        scope, external_id=f"aiefs:{rel}", title=title, content=text,
        tags=sorted(set(tags)),
        source={"type": "curriculum", "repo": DEFAULT_REPO_URL, "path": rel,
                "url": f"{DEFAULT_REPO_URL}/blob/main/{rel}",
                "lesson_ref": lesson.ref},
        path=rel, lang=lang,
        extra_context=lesson.context_line(role),
        metadata=lesson.metadata(role))
    _tally(report, outcome, role)


def _ingest_root_doc(knowledge, scope: str, root: Path, path: Path,
                     report: IngestReport) -> None:
    rel = str(path.relative_to(root))
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        report.skipped += 1
        return
    h1 = _H1_RE.search(text[:2000])
    title = (h1.group(1).strip() if h1 else path.stem.replace("_", " ").title())
    role = "glossary" if rel.startswith("glossary/") else "curriculum overview"
    _, outcome = knowledge.upsert_external(
        scope, external_id=f"aiefs:{rel}", title=f"{title} ({rel})", content=text,
        tags=["curriculum", role.replace(" ", "-")],
        source={"type": "curriculum", "repo": DEFAULT_REPO_URL, "path": rel,
                "url": f"{DEFAULT_REPO_URL}/blob/main/{rel}"},
        path=rel, extra_context=f"AI Engineering from Scratch · {role}",
        metadata={"source": "ai-engineering-from-scratch", "role": role,
                  "url": SITE_URL})
    _tally(report, outcome, role)


def _tally(report: IngestReport, outcome: str, role: str) -> None:
    report.documents += 1
    setattr(report, outcome, getattr(report, outcome) + 1)
    report.by_role[role] = report.by_role.get(role, 0) + 1
