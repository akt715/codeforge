"""A directory on the server as a first-class knowledge source.

`KnowledgeService.ingest_folder` already walks a folder. What this adds is
everything that makes a folder a *source* rather than a one-shot import: a
background job with progress and a cancel button, a re-sync that costs only what
changed, deletion propagation, and — the part that is a fix rather than a
feature — a path allowlist.

**The allowlist.** `POST /api/knowledge/ingest-folder` accepts any absolute path
from any caller holding the `operator` role, and indexes it into a knowledge
scope that a shared chat link can then read out. `/etc`, `~/.ssh`, `~/.aws` and
the repo checkouts under `data/` are all reachable that way. `resolve_local_root`
below is the gate, and it is **default-deny**: with `knowledge_local_roots`
unset, no local folder can be indexed at all. That is a deliberate breaking
change to an existing endpoint — the alternative was leaving a credential-read
primitive switched on by default, and a feature that stops working with a
message naming the setting is the cheaper failure.

Escapes are closed by comparing *resolved* paths, so `../../..` and a symlink
pointing outside the root are both caught, and by never following symlinks
during the walk — a link farm inside an allowed root would otherwise reach
anywhere on the box.
"""

from __future__ import annotations

import fnmatch
import logging
import os
from collections.abc import Iterator
from pathlib import Path

from codeforge.knowledge import BINARY_DOC_EXTS, CODE_DOC_EXTS, DOC_EXTS, KnowledgeService, MissingExtractor
from codeforge.sync.base import ItemSource, SyncItem, register_item_source

log = logging.getLogger("codeforge.sync.local_folder")

#: Never walked into. The same list `ingest_folder` uses, kept identical on
#: purpose: a folder indexed through the two paths should produce the same set
#: of documents, and a divergence here would show up as phantom "deleted" items
#: the moment someone re-synced a folder that had been imported the old way.
SKIP_DIRS = {"node_modules", "__pycache__", "venv", ".venv", "dist", "build",
             "target", "site-packages"}

DEFAULT_MAX_FILE_KB = 1024


class PathNotAllowed(ValueError):
    """A requested folder is outside every configured root. A `ValueError` so
    the API's existing 422 mapping catches it without a new handler."""


def allowed_roots(settings) -> list[Path]:
    """The configured roots, resolved. Empty means nothing is indexable."""
    raw = (getattr(settings, "knowledge_local_roots", "") or "").strip()
    if not raw:
        return []
    # os.pathsep so the setting reads naturally on both platforms (":" on POSIX,
    # ";" on Windows) — the same convention PATH itself uses.
    roots = []
    for part in raw.split(os.pathsep):
        candidate = part.strip()
        if not candidate:
            continue
        try:
            roots.append(Path(candidate).expanduser().resolve())
        except OSError:
            log.warning("knowledge_local_roots entry %r could not be resolved", candidate)
    return roots


def resolve_local_root(folder: str, settings) -> Path:
    """Resolve `folder` and prove it is inside an allowed root, or raise.

    Resolution happens *before* the containment check, which is the whole
    security property: `Path.resolve()` collapses `..` and follows symlinks, so
    a path that looks contained but points elsewhere is compared as where it
    actually points. Checking first and resolving after is the classic version
    of this bug.
    """
    roots = allowed_roots(settings)
    if not roots:
        raise PathNotAllowed(
            "indexing local folders is disabled: no knowledge_local_roots are "
            "configured. Set CODEFORGE_KNOWLEDGE_LOCAL_ROOTS (os.pathsep-separated "
            "absolute paths) to the directories this server may index. It is "
            "empty by default because the knowledge base is readable by anyone "
            "who can reach a scope, including through a shared chat link")
    target = Path(folder or "").expanduser()
    if not str(target):
        raise PathNotAllowed("a folder path is required")
    try:
        target = target.resolve()
    except OSError as exc:
        raise PathNotAllowed(f"{folder!r} could not be resolved: {exc}") from exc
    for root in roots:
        if target == root or root in target.parents:
            return target
    raise PathNotAllowed(
        f"{target} is outside every configured knowledge root "
        f"({', '.join(str(r) for r in roots)}); add it to "
        "CODEFORGE_KNOWLEDGE_LOCAL_ROOTS to index it")


@register_item_source("local_folder")
class LocalFolderSource(ItemSource):
    """Walks a directory tree, yielding one item per document file.

    `version` is `st_mtime_ns:st_size` — the cheapest marker that is wrong less
    often than mtime alone (a same-second edit that changes length is caught by
    the size half). It gates only the *read*; the content hash computed from the
    bytes still gates the embedder, so a file whose mtime moved but whose bytes
    did not costs a disk read and nothing more.
    """

    setup_hint = ("Set CODEFORGE_KNOWLEDGE_LOCAL_ROOTS to the directories this "
                  "server may index, then give the source a path inside one.")

    def __init__(self, root: Path, *, include_code: bool = False,
                 max_file_kb: int = DEFAULT_MAX_FILE_KB,
                 include_patterns: list[str] | None = None,
                 exclude_patterns: list[str] | None = None,
                 max_depth: int = 0):
        self.root = root
        self.include_code = include_code
        self.max_file_kb = max(1, int(max_file_kb or DEFAULT_MAX_FILE_KB))
        self.include_patterns = [p for p in (include_patterns or []) if p]
        self.exclude_patterns = [p for p in (exclude_patterns or []) if p]
        self.max_depth = max(0, int(max_depth or 0))
        self._missing: dict[str, str] = {}

    @classmethod
    def from_source(cls, source, settings=None) -> LocalFolderSource:
        extra = source.config.extra
        # `root_url` doubles as the path: the column is the source's "where",
        # and adding a second one would leave two places for a UI to get wrong.
        path = str(extra.get("path") or source.root_url or "")
        return cls(
            resolve_local_root(path, settings),
            include_code=bool(extra.get("include_code", False)),
            max_file_kb=int(extra.get("max_file_kb") or DEFAULT_MAX_FILE_KB),
            include_patterns=list(source.config.include_patterns or []),
            exclude_patterns=list(source.config.exclude_patterns or []),
            max_depth=int(getattr(source.config, "max_depth", 0) or 0))

    def describe(self) -> dict:
        return {"kind": self.kind, "root": str(self.root),
                "include_code": self.include_code}

    # ---------------------------------------------------------------- listing
    def enumerate(self) -> Iterator[SyncItem]:
        if not self.root.is_dir():
            # Not a partial enumeration — the folder is genuinely gone, and
            # `partial` would suppress the pruning that should follow.
            raise ValueError(f"not a directory: {self.root}")
        wanted = DOC_EXTS | BINARY_DOC_EXTS | (CODE_DOC_EXTS if self.include_code else set())
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            here = Path(dirpath)
            if self._too_deep(here):
                dirnames[:] = []
                continue
            dirnames[:] = sorted(d for d in dirnames
                                 if not d.startswith(".") and d not in SKIP_DIRS
                                 and not (here / d).is_symlink())
            for fname in sorted(filenames):
                full = here / fname
                if full.is_symlink():
                    # A symlink inside an allowed root can point anywhere; the
                    # allowlist would be decorative if the walk followed it.
                    continue
                ext = full.suffix.lower()
                if ext not in wanted:
                    continue
                rel = str(full.relative_to(self.root))
                if not self._matches(rel):
                    continue
                try:
                    stat = full.stat()
                except OSError:
                    continue
                if stat.st_size > self.max_file_kb * 1024:
                    log.debug("skipping %s: %d bytes over the %d KB cap",
                              rel, stat.st_size, self.max_file_kb)
                    continue
                yield SyncItem(
                    # Keyed on the path *relative to the root*, not the absolute
                    # path: moving the folder (or mounting it at a different
                    # place in a container) must not re-index every file as new.
                    external_id=f"folder:{rel}",
                    title=rel, version=f"{stat.st_mtime_ns}:{stat.st_size}",
                    url=full.as_uri(), path=rel, size=stat.st_size, mime=ext,
                    metadata={"source_type": "file", "absolute_path": str(full)})

    def _too_deep(self, directory: Path) -> bool:
        if not self.max_depth:
            return False
        return len(directory.relative_to(self.root).parts) > self.max_depth

    def _matches(self, rel: str) -> bool:
        """Include patterns are an allowlist when present; excludes always win.
        Matched against the relative path so `docs/*.md` means what it looks
        like, and with `fnmatch` rather than `Path.match` because the latter
        cannot express `**//*.md` consistently across versions."""
        if any(fnmatch.fnmatch(rel, pat) for pat in self.exclude_patterns):
            return False
        if self.include_patterns:
            return any(fnmatch.fnmatch(rel, pat) for pat in self.include_patterns)
        return True

    # ---------------------------------------------------------------- reading
    def read(self, item: SyncItem) -> str | None:
        full = Path(item.metadata.get("absolute_path") or (self.root / item.path))
        try:
            return KnowledgeService._read_document(full, full.suffix.lower())
        except MissingExtractor as exc:
            # A format whose parser is not installed is a *named* skip, counted
            # once per extension. A folder of .docx that silently indexes to
            # nothing is indistinguishable from an empty folder, which is the
            # failure `ingest_folder` already refuses to produce.
            self._missing[full.suffix.lower()] = exc.package
            log.warning("skipping %s: install %s to index %s files",
                        item.path, exc.package, full.suffix.lower())
            return None

    @property
    def missing_parsers(self) -> dict[str, str]:
        return dict(self._missing)
