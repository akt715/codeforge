"""ChromaDB vector store adapter — a third `VectorStore` implementation,
proving the abstraction in `base.py` needs no caller to know which backend is
configured.

## What you get, and what you lose, versus `sqlite-hybrid`

This adapter is **dense-only**. `sqlite_hybrid.SqliteHybridVectorStore` fuses
ANN cosine search with FTS5 BM25 via reciprocal rank fusion — that lexical leg
is what makes an exact identifier (`scaled_dot_product_attention`), a
filename, or an error string reliably findable, because dense embeddings
smear rare literals into a smooth semantic space where they are hard to
distinguish from near-neighbours. Chroma, as used here (raw vectors, no
built-in text index queried alongside them), has no equivalent leg:
`supports_hybrid` is `False` and `hybrid_query` falls through to the base
class's dense-only default. **A user switching `vector_backend` from
`sqlite-hybrid` to `chroma` silently loses exact-identifier recall** unless
they know to expect it — this docstring, and the `status` dict below, are the
two places that fact is surfaced instead of buried.

What you gain is Chroma's own storage/indexing engine (HNSW-backed ANN,
metadata filtering, an ecosystem of client tooling) as a drop-in alternative
to the zero-infrastructure SQLite stack, useful once a deployment already runs
Chroma for other reasons or wants a separate process for vectors specifically.

## Collection mapping

Every retrieval partition in this codebase is a `repo_id` string: a code
repo's own id, or `kb:<scope>` for knowledge-base scopes (org/personal/team —
see `codeforge.knowledge`), and eventually `src:<source_id>` for crawled web
sources. sqlite backends partition with a `WHERE repo_id = ?` column; Chroma
has no equivalent partition key within one collection index, so each
`repo_id` maps 1:1 onto its own Chroma **collection**, sanitized into a legal
collection name (Chroma requires 3-63 chars, `[a-zA-Z0-9_-]`, starting and
ending alphanumeric — colons and most punctuation are not allowed, so
`kb:org` becomes `kb_org` and a very long id gets a short content hash
suffix to keep it unique after truncation). See `_collection_name` for the
exact algorithm. `delete_repo` then becomes "drop the collection" — an exact
match for the sqlite stores' `DELETE FROM embeddings WHERE repo_id=?`.

## Dimension mismatches fail loudly

A Chroma collection is (in practice) a single fixed-width vector space: mixing
widths inside one collection corrupts distance math silently, exactly the
failure mode `sqlite_hybrid` guards against by re-typing its `vec0` table per
dimension. This adapter tracks the dimension a collection was first written
with in the collection's own metadata and raises `ValueError` — naming both
the old and new width — the moment an upsert would introduce a second one,
rather than letting Chroma's own (version-dependent, sometimes cryptic)
internal error surface instead. Within a single `upsert` call, a mismatched
vector width across items in the same batch is rejected the same way, before
any network/disk call is made.

## Client modes

`ChromaVectorStore` accepts an already-constructed client (what the tests
use — an in-memory `chromadb.Client()`), or builds one itself:

* `settings.vector_chroma_path == ":memory:"` (or no settings/data_dir at
  all) -> ephemeral in-memory client. Nothing persists past the process.
* otherwise -> a `PersistentClient` rooted at `settings.vector_chroma_path`,
  or `<data_dir>/chroma` when that field is left at its default `""`.
"""

from __future__ import annotations

import hashlib
import json
import re

from codeforge.vector.base import (VectorHit, VectorStore,
                                   normalize_upsert_items, register_vector_store)

_INVALID_COLLECTION_CHARS_RE = re.compile(r"[^a-zA-Z0-9_-]")
_DIM_METADATA_KEY = "codeforge_dim"
# Metadata values that must round-trip through Chroma's metadata store as a
# structured type (list/dict) get JSON-encoded on the way in; this prefix
# check on read is how we tell "a JSON blob we encoded" from "a plain string
# value that happens to look date-ish" without a second, parallel schema.
_JSON_LEADING_CHARS = ("[", "{")


class ChromaUnavailable(ImportError):
    """`chromadb` is not installed.

    Mirrors `codeforge.knowledge.MissingExtractor`'s pattern: name the pip
    package so the fix is one command, not a stack-trace hunt. This is raised
    at *construction* time (`ChromaVectorStore.__init__`), not lazily on the
    first `upsert` — a vector store you cannot write to is a worse failure
    mode to discover mid-ingest than one you never finished creating.
    """

    def __init__(self, package: str = "chromadb"):
        super().__init__(
            f"install {package} to use the 'chroma' vector backend: "
            f"pip install 'codeforge[chroma]'")
        self.package = package


def _collection_name(repo_id: str) -> str:
    """`repo_id` -> a legal, deterministic Chroma collection name.

    Chroma (as of the client versions this targets) requires collection names
    to be 3-63 characters, start and end with an alphanumeric character, and
    contain only `[a-zA-Z0-9_-]`. `repo_id` values in this codebase use `:` as
    a namespace separator (`kb:org`) which is not in that set, so every
    disallowed character is replaced with `_`. Long ids are truncated with an
    8-hex-char content hash suffix so two different long ids that happen to
    share a 54-character prefix still map to different collections.
    """
    name = _INVALID_COLLECTION_CHARS_RE.sub("_", repo_id).strip("_-")
    if not name:
        name = "repo"
    if len(name) > 63:
        digest = hashlib.sha1(repo_id.encode("utf-8")).hexdigest()[:8]
        name = f"{name[:54]}_{digest}"
    if len(name) < 3:
        name = (name + "000")[:3]        # pad with an alnum filler, not '_' —
                                          # padding must not reintroduce the
                                          # "must end alnum" violation it exists
                                          # to fix in the first place
    if not name[0].isalnum():
        name = f"r{name}"
    if not name[-1].isalnum():
        name = f"{name}0"
    return name


def _metadata_to_chroma(meta: dict) -> dict:
    """Our per-chunk metadata dict -> a Chroma-safe flat dict.

    Chroma metadata values must be `str | int | float | bool` — no lists, no
    nested dicts, no `None`. `heading_path` (a list[str] — see
    `CHUNK_METADATA_FIELDS` in base.py) and any other structured value are
    JSON-encoded; scalars pass through; `None` entries are dropped rather than
    sent as an empty string, so a caller can tell "field absent" from "field
    explicitly empty" on the way back out.
    """
    out: dict = {}
    for k, v in (meta or {}).items():
        if v is None:
            continue
        if isinstance(v, (list, tuple, dict)):
            out[k] = json.dumps(v if isinstance(v, dict) else list(v))
        elif isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _metadata_from_chroma(meta: dict | None) -> dict:
    """Reverse of `_metadata_to_chroma`: decode JSON-looking string values
    back into lists/dicts, leave everything else as Chroma returned it."""
    if not meta:
        return {}
    out: dict = {}
    for k, v in meta.items():
        if k == _DIM_METADATA_KEY:
            continue  # our own bookkeeping key, not chunk metadata
        if isinstance(v, str) and v[:1] in _JSON_LEADING_CHARS:
            try:
                out[k] = json.loads(v)
                continue
            except (ValueError, TypeError):
                pass
        out[k] = v
    return out


@register_vector_store("chroma")
class ChromaVectorStore(VectorStore):
    """Dense-only `VectorStore` backed by ChromaDB. See module docstring for
    the collection mapping, the hybrid-search trade-off, and dimension-mismatch
    handling — the three things a user switching backends needs to know."""

    supports_hybrid = False

    def __init__(self, settings=None, db=None, client=None):
        # `db` is accepted (and ignored) only so `create_vector_store`'s
        # uniform `factory(settings=settings, db=db)` call works for every
        # registered backend without a special case for the ones — this one
        # included — that do not use the shared sqlite `Database`.
        del db
        self._client = client if client is not None else self._build_client(settings)
        self.status = {"dense": "chromadb HNSW", "lexical": "disabled",
                       "fusion": "dense-only"}

    @staticmethod
    def _build_client(settings):
        try:
            import chromadb
        except ImportError as exc:
            raise ChromaUnavailable() from exc

        path = getattr(settings, "vector_chroma_path", "") if settings else ""
        if path == ":memory:" or (not path and not (settings and getattr(
                settings, "data_dir", None))):
            return chromadb.Client()  # ephemeral, in-memory
        if not path:
            path = str(settings.data_dir / "chroma")
        return chromadb.PersistentClient(path=path)

    # ---- collection helpers ------------------------------------------------
    def _get_or_create(self, repo_id: str):
        return self._client.get_or_create_collection(
            name=_collection_name(repo_id), metadata={"hnsw:space": "cosine"})

    def _get_existing(self, repo_id: str):
        """The collection for `repo_id`, or None if it was never created —
        used by read paths (`query`/`count`) so they behave like the sqlite
        stores' `WHERE repo_id=?` over an empty result set instead of creating
        an empty collection as a side effect of a read."""
        try:
            return self._client.get_collection(name=_collection_name(repo_id))
        except Exception:  # noqa: BLE001 — chromadb's "not found" exception
            return None    # type varies by client version; absence is absence

    # ---- writes -------------------------------------------------------------
    def upsert(self, repo_id: str, items: list) -> None:
        if not items:
            return
        normalized = normalize_upsert_items(items)

        dim = len(normalized[0][2])
        for nid, _text, vec, _meta in normalized:
            if len(vec) != dim:
                raise ValueError(
                    f"mixed embedding dimensions in one upsert() call: "
                    f"{dim} vs {len(vec)} (node {nid!r}). A single batch must "
                    f"come from one embedding space.")

        collection = self._get_or_create(repo_id)
        stored_dim = (collection.metadata or {}).get(_DIM_METADATA_KEY)
        if stored_dim is None:
            # First write to a fresh (or freshly-emptied) collection: record
            # the space it is now typed to. `collection.modify` is a metadata
            # update, not a data operation, so this is safe to do before the
            # actual upsert below.
            #
            # `hnsw:space` must NOT be re-sent here even unchanged — Chroma's
            # `modify()` rejects any metadata update that touches it at all
            # ("changing the distance function... is not supported"), and
            # `modify()` *replaces* the metadata dict rather than merging, so
            # it has to be dropped from what we resend, not merely left equal.
            # The distance metric itself stays cosine regardless — it was
            # fixed on the collection at creation time in `_get_or_create`,
            # independent of what this user-visible metadata dict shows.
            current = {k: v for k, v in (collection.metadata or {}).items()
                      if k != "hnsw:space"}
            try:
                collection.modify(metadata={**current, _DIM_METADATA_KEY: dim})
            except Exception:  # noqa: BLE001 — older clients without modify()
                pass           # degrade to chromadb's own dimension error, if any
        elif int(stored_dim) != dim:
            raise ValueError(
                f"embedding dimension mismatch for repo {repo_id!r} "
                f"(collection {_collection_name(repo_id)!r}): the index was "
                f"built for dim={int(stored_dim)}, this upsert is dim={dim}. "
                f"Chroma stores one fixed-width space per collection — "
                f"switching embedding models means the old vectors are "
                f"unusable at the new width. Delete and re-ingest this repo's "
                f"vectors (delete_repo, then re-upsert) after a model change.")

        collection.upsert(
            ids=[nid for nid, _t, _v, _m in normalized],
            embeddings=[vec for _n, _t, vec, _m in normalized],
            documents=[text for _n, text, _v, _m in normalized],
            # Chroma rejects an empty dict outright ("non-empty dict"
            # required) but accepts `None` for "no metadata on this record" —
            # which is exactly the 3-tuple (no-metadata) upsert case.
            metadatas=[_metadata_to_chroma(meta) or None for _n, _t, _v, meta in normalized])

    # ---- reads ---------------------------------------------------------------
    def query(self, repo_id: str, vector: list[float], k: int = 10) -> list[VectorHit]:
        collection = self._get_existing(repo_id)
        if collection is None or collection.count() == 0:
            return []
        res = collection.query(query_embeddings=[vector],
                               n_results=min(k, collection.count()),
                               include=["documents", "distances", "metadatas"])
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]

        hits: list[VectorHit] = []
        for i, node_id in enumerate(ids):
            # `hnsw:space: cosine` distance = 1 - cosine similarity, the same
            # convention `sqlite_hybrid`'s vec0 leg uses, so scores are
            # comparable across backends.
            score = 1.0 - float(dists[i])
            hits.append(VectorHit(node_id=node_id, score=score,
                                  text=(docs[i] or "") if i < len(docs) else "",
                                  dense_score=score,
                                  metadata=_metadata_from_chroma(
                                      metas[i] if i < len(metas) else None)))
        return hits

    # ---- deletes / stats -------------------------------------------------------
    def delete(self, repo_id: str, node_ids: list[str]) -> None:
        if not node_ids:
            return
        collection = self._get_existing(repo_id)
        if collection is None:
            return
        collection.delete(ids=list(node_ids))

    def delete_repo(self, repo_id: str) -> None:
        try:
            self._client.delete_collection(name=_collection_name(repo_id))
        except Exception:  # noqa: BLE001 — "no such collection" is a no-op here,
            pass            # same as the sqlite stores' 0-row DELETE

    def count(self, repo_id: str) -> int:
        collection = self._get_existing(repo_id)
        return collection.count() if collection is not None else 0
