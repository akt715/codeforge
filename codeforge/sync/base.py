"""The `ItemSource` contract and its registry.

Adding a pull-based source (S3, Dropbox, a Git checkout) is: write a class with
two methods, decorate it, add the kind to `SOURCE_KINDS`. The runner, the
ingestor, the job control plane, the API routes and the progress UI need no
change — the same bargain `@register_vector_store` makes in `vector/base.py`,
and for the same reason: the parts of this system that are worth extending
should not require reading the parts that are not.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("codeforge.sync.base")


@dataclass(frozen=True)
class SyncItem:
    """One indexable thing in a source, as seen by enumeration.

    Frozen because a pass builds its manifest from these and then reads them;
    an item that mutated between the two would make the "did this change?"
    decision meaningless.

    `version` is the cheap change marker — whatever the source can produce
    *without* fetching content (Drive's `modifiedTime`, an mtime:size pair). It
    is compared against the last pass's stored value to decide whether `read()`
    is worth calling at all. A source that genuinely cannot produce one returns
    `""`, which reads as "always fetch" — correct, just not free.
    """

    external_id: str
    title: str
    version: str = ""
    url: str = ""
    path: str = ""
    size: int = 0
    mime: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.external_id:
            raise ValueError("SyncItem.external_id is required — it is the key "
                             "incremental sync and deletion pruning both turn on")


class ItemSource(ABC):
    """Enumerate first, read lazily.

    The split between `enumerate()` and `read()` is the design, not an
    implementation detail:

      * enumeration is cheap and *complete*, which buys three things at once —
        a real denominator for the progress bar, a change decision that costs no
        download, and the full key set that makes deletion detectable;
      * reading is the expensive half and is skipped entirely for items whose
        `version` has not moved since the last pass.

    `enumerate()` yields rather than returning a list so a 50,000-file Drive
    starts producing work before it has finished listing, and so a cancel does
    not have to wait out the enumeration. The runner materialises the keys it
    needs and no more.

    Contract for `read()`: return the item's text, or `None` to skip it *without
    error* — a native Google Sheet, a file whose optional parser is not
    installed, a binary blob. Raise only for genuine failures (a 401, a
    disappeared file), which the runner records against that item and counts,
    but which do not fail the whole pass unless every item fails.
    """

    kind: str = "base"

    #: Human-readable one-liner shown when a source is misconfigured. Overridden
    #: by subclasses whose setup has more than one step.
    setup_hint: str = ""

    #: Set by a source when `enumerate()` returned an incomplete view — an API
    #: that stopped paginating, a directory that could not be read. The runner
    #: refuses to prune after a partial enumeration, because "not seen" only
    #: means "deleted" when the listing was complete.
    partial: bool = False

    @classmethod
    @abstractmethod
    def from_source(cls, source, settings=None) -> ItemSource:
        """Build an instance from a `KnowledgeSource` row plus `Settings`.

        The two halves are separate on purpose: per-source knobs (which folder,
        which drive, how deep) live in `knowledge_sources.config_json` and are
        set by whoever adds the source, while credentials live in `Settings` and
        are set by whoever runs the server. A source row is therefore safe to
        list, export or hand to a viewer-role caller — it holds no secret.

        Must raise `ValueError` with an actionable message when the source is
        not usable (no credentials, a path outside the allowlist) so the failure
        lands on the request that registered it.
        """

    @abstractmethod
    def enumerate(self) -> Iterator[SyncItem]:
        """Every indexable item in the source, in any order."""

    @abstractmethod
    def read(self, item: SyncItem) -> str | None:
        """The item's text, or None to skip it (not an error)."""

    def close(self) -> None:
        """Release anything held open. Called even when a pass fails."""

    # ------------------------------------------------------------------ helpers
    def describe(self) -> dict[str, Any]:
        """What the source is pointed at, for job logs and the source card.
        Must never include a credential — this ends up in `job_logs`."""
        return {"kind": self.kind}


# --------------------------------------------------------------------- registry

_SOURCES: dict[str, type[ItemSource]] = {}


def register_item_source(name: str):
    """Class decorator. Mirrors `register_vector_store` / `register_doc_connector`."""

    def wrap(cls: type[ItemSource]) -> type[ItemSource]:
        cls.kind = name
        _SOURCES[name] = cls
        return cls
    return wrap


def item_source_kinds() -> tuple[str, ...]:
    _load_builtins()
    return tuple(sorted(_SOURCES))


#: Whether `_load_builtins` has run. A separate flag rather than a `if _SOURCES`
#: check, and the distinction is load-bearing: anything that imports one source
#: module directly — `from codeforge.sync.gdrive import GoogleDriveSource`, which
#: is a perfectly ordinary thing to do — registers *that* kind as a side effect
#: of the import. A registry-non-empty guard then reads it as "already loaded"
#: and never imports the others, so `local_folder` silently ceases to exist and
#: registering one fails with "no sync engine". Import order deciding which
#: features exist is the kind of bug that only shows up in whichever process
#: happens to import in the wrong order.
_LOADED = False


def _load_builtins() -> None:
    """Import the shipped sources so their decorators run.

    Lazy, and inside the function rather than at module import, because
    `gdrive.py` pulls in `codeforge.knowledge` for the document extractors and
    importing that at package-import time would make `codeforge.sync` expensive
    to touch from anywhere.
    """
    global _LOADED
    if _LOADED:
        return
    from codeforge.sync import gdrive, local_folder  # noqa: F401
    _LOADED = True


def create_item_source(source, settings=None) -> ItemSource:
    """Build the `ItemSource` for a `KnowledgeSource` row.

    Raises `ValueError` for a kind with no registered engine — the API turns
    that into a 422 naming the kinds that do, rather than creating a job that
    was never going to run.
    """
    _load_builtins()
    cls = _SOURCES.get(source.kind)
    if cls is None:
        raise ValueError(
            f"source kind {source.kind!r} has no sync engine; "
            f"available: {sorted(_SOURCES)}")
    return cls.from_source(source, settings)                   # type: ignore[attr-defined]
