# ADR 0011 — Pull-based knowledge sources: Google Drive and local folders

Status: accepted · Date: 2026-08-14

## Context

ADR 0010 made retrieval accurate. What it did not touch is how material *gets* into the
index, and that had bifurcated into two stacks that knew nothing about each other.

**The crawl stack** (`codeforge/crawl/`, ADR 0005) is a real ingestion platform:
`knowledge_sources` rows, background jobs, a durable frontier, pause/resume/cancel as
observed requests, heartbeat crash recovery, NDJSON progress streaming, bounded sampled
logs, per-chunk provenance in `crawl_page_chunks`, and content-hash short-circuiting so a
re-sync costs only what changed. Exactly one source kind could use it: `website`.

**Everything else** was one-shot function calls. `DocConnector.fetch()` and
`KnowledgeService.ingest_folder()` are synchronous, blocking, all-or-nothing, with no
source row, no job, no progress, no cancellation, and no deletion propagation.

Google Drive and local folders — between them the two most-requested corpora, and the two
that a knowledge-assistant buyer assumes are table stakes (see
`MARKET-RESEARCH-2026-07-26.md`) — were in the second group. Concretely:

1. **`GoogleDriveConnector` listed one folder's direct children.** No recursion. Nobody
   keeps their documentation flat, so indexing a real Drive meant registering every
   subfolder by hand, and a file three levels down was simply invisible.
2. **Its access token was static and never refreshed.** Google's expire in an hour. Any
   sync of more than a few hundred files died mid-way with a 401 — and the larger the
   Drive, the more certain that was. The failure got worse exactly as the corpus got more
   valuable.
3. **`.md`, `.txt` and `.csv` files in Drive indexed to nothing.** The read path gated on
   `DOC_EXTRACTORS`, which is the *binary* registry (PDF, Office, HTML); the plain-text
   set `DOC_EXTS` was never consulted. A Drive of uploaded Markdown produced an empty
   index that was indistinguishable from an empty folder. Found while writing the tests
   for this ADR.
4. **`POST /api/knowledge/ingest-folder` walked a folder synchronously inside the
   request.** A 20,000-file folder is a request timeout, and there was no way to see how
   far it had got or to stop it.
5. **The same endpoint accepted any absolute path** from any caller holding the
   `operator` role, and copied the text into a knowledge scope that a shared chat link
   can read back. `/etc`, `~/.ssh`, `~/.aws` and the third-party repo checkouts under
   `data/` were all reachable. This is a credential-read primitive, not a feature gap.
6. **Neither propagated deletions.** A file removed from Drive or from the folder stayed
   in the vector store and kept being cited, forever, with no way to notice.

## Decisions

### A second engine, not a second platform (`codeforge/sync/`)

`codeforge.sync` is `codeforge.crawl`'s sibling for sources that can be **enumerated**
rather than **discovered**. That distinction is the only real difference between them:

| | crawl | sync |
|---|---|---|
| finds work by | following links, one at a time | listing the source |
| resumability | durable frontier (`crawl_queue`) | re-enumerate; it is cheap |
| knows its own size | no, until it ends | yes, after enumeration |
| can detect deletions | no | **yes** |

It **reuses `SourceService`, `JobService` and `ProgressBroker` unchanged.** That control
plane was never URL-specific — pause/resume/cancel, heartbeat recovery, measured ETA,
bounded logs — and forking it to get a second progress bar would have been the wrong kind
of separation. The consequence is concrete: `GET /knowledge/jobs/{id}/stream`, the source
cards, the log viewer and the pause/cancel buttons serve a Drive sync with **no new
endpoint and no new UI component**. The frontend's `applyFrame` did not change.

Rejected: adding a `crawl` method to `DocConnector`. That would have put job lifecycle,
progress and pruning into every connector, including the four that only ever want the
one-shot `fetch()` they already have.

### `ItemSource`: enumerate first, read lazily (`sync/base.py`)

```python
class ItemSource(ABC):
    @classmethod
    def from_source(cls, source, settings) -> ItemSource: ...
    def enumerate(self) -> Iterator[SyncItem]: ...
    def read(self, item) -> str | None: ...     # None = skip, not an error
```

The split between the two methods is the design. Enumeration is cheap and **complete**,
which buys three things at once: a real denominator for the progress bar, a change
decision that costs no download, and the full key set that makes deletion detectable.
Reading is the expensive half and is skipped entirely for unchanged items.

Registered with `@register_item_source`, resolved by `create_item_source` — the same
bargain `@register_vector_store` makes. Adding S3 or Dropbox is one file and a decorator;
the runner, the API and the UI do not change.

### Two incremental gates, because one is not enough (`sync/ingest.py`, `sync_items`)

```sql
remote_version TEXT,   -- gate 1: Drive modifiedTime, or mtime_ns:size
content_hash   TEXT,   -- gate 2: sha256 of the text actually read
```

Gate 1 skips the **download**. Gate 2 skips the **embedder**. Both earn their keep:
version alone would re-embed every file a backup tool touched; hash alone would download
a 5,000-file Drive in full to discover nothing had changed.

Measured on the test corpus: a re-sync of an unchanged source issues **zero** embedding
calls and **zero** content reads. That is asserted against a counting embedder rather
than against the summary counts, because a pass that reports `unchanged: 12` while
quietly re-embedding twelve files is invisible from the outside — and is the exact bug
this design exists to prevent.

Gate 1 also requires a `document_id`: link rows can outlive the document they point at,
and "unchanged" would then mean "unchanged and also not actually indexed".

### Deletion propagation, with three separate safeties

`last_seen_at` is stamped on every item a pass observes, including ones it skipped.
Anything older than the pass's start time is gone from the source, and its document *and
its vectors* are dropped.

Pruning is suppressed when the pass was **cancelled**, **paused**, **failed**,
**truncated by the item cap**, or reported **partial** by the source. It is also off
entirely under `prune_deleted: false`. The reason for all five: a Drive API blip that
truncates enumeration would otherwise read as "the user deleted everything", and wiping
the index is the single most destructive thing this package can do. A pass in which
*every* item failed is failed by the runner rather than reported as a successful sync of
nothing — same reasoning, one layer up.

### Google Drive: recursion, minted tokens, bounded retry (`sync/gdrive.py`)

Breadth-first over the folder tree with a **visited-folder set**. Drive is a graph, not a
tree: a file can have several parents and a shortcut can point at an ancestor, so without
the visited set a shared-drive loop is an infinite enumeration. Breadcrumbs become the
item's `path`, so a citation reads `Handbook/Onboarding/day-one.pdf` rather than a bare
file name nobody can act on.

Access tokens are **minted from a refresh token** and re-minted 60 seconds before expiry,
checked before *every* request rather than captured at construction — doing it anywhere
else reintroduces the one-hour bug the moment a sync runs long. A 401 mid-flight forces
one re-mint and a retry; a second 401 is an error naming the scope. The mechanism is
`SharePointConnector._mint_client_credentials_token`'s, adapted to Google's grant: plain
`httpx`, **no new dependency**. Retries on 429/5xx are bounded and honour `Retry-After`,
because Drive rate-limits hard on large folders.

`GoogleDriveConnector` stays exactly as it was. It is a public `DocConnector` with its own
tests and its own one-shot route; the new source is additive. The static-token auth path
is kept in the source too, for the service-account and `gcloud auth` cases — with the
honest caveat, stated in its docstring, that it cannot outlive its own expiry.

Rejected: service-account JWT minting. It needs RS256 signing, which means a new
dependency, and the refresh-token path covers the case people actually asked for.

### Local folders: a path allowlist, default-deny (`sync/local_folder.py`)

`knowledge_local_roots` is an `os.pathsep`-separated list of directories this server may
index. **It is empty by default, and empty means nothing.** `resolve_local_root` resolves
the requested path with `Path.resolve()` *before* comparing it against the roots — so
`..` and symlinks are compared as where they actually point, not as what they look like —
and the walk itself never follows symlinks, because containment at registration is
worthless if the walk can step out of the root afterwards.

This is applied to the **existing** `POST /api/knowledge/ingest-folder` as well as to the
new source kind. That is a deliberate breaking change to a working endpoint: it indexes
nothing until an operator names the directories it may read. The alternative was leaving
a credential-read primitive switched on by default, and a feature that stops working with
an error naming the setting is much the cheaper failure.

Rejected: defaulting the allowlist to the data directory. It reads as safe and is not —
`data/repos/**` holds cloned third-party repositories.

### Dispatch by capability, in one place (`api/app.py`)

`_engine(source)` maps a source to the service that can run it, and `SyncService.handles`
owns the list of kinds it drives. Adding a pull-based source is therefore a change in
`codeforge.sync`, not a new branch in `app.py`. `POST /knowledge/crawl` and
`/knowledge/sync` keep their request and response shapes, their 409-on-active-job, and
their audit behaviour for both engines. `seeded` is **0** for a sync rather than a guess:
the item count is not known until enumeration finishes on the worker thread, and a number
here would be contradicted by the first progress frame.

One new route, `GET /knowledge/{id}/items` — the manifest. A source that indexed 90 of 100
files should be able to name the ten and why, which a summary count cannot do.

## Consequences

**What works now.** A Drive folder tree or a server directory is a first-class source:
registered, background-indexed with live progress, pausable, cancellable, incrementally
re-syncable, deletion-aware, and retrievable with citations that carry a title and a
working URL. 66 tests, all offline; the suite is 1,803 passing.

**Credentials are still process-global.** One Google account per CodeForge instance.
There is no per-user credential table and this ADR does not add one — `knowledge_sources`
has an `owner_key_id` that nothing filters on, and identity here is an API key with a
role, not a user (see `crawl/models.py`). A multi-tenant Drive integration needs that
table first, and it is a larger change than this one.

**Nothing schedules a sync.** Like crawls, a pass runs when something asks for one. There
is no poller and no Drive push-notification channel, so "keeps it indexed" means "makes
re-indexing cheap and observable", not "notices within a minute". Stated plainly because
the source cards say *ready*, and a stale index that looks ready is a trap.

**Retrieval is not ACL-aware.** Everything indexed is visible to everyone who can read the
scope — including through a shared chat link, which is unauthenticated by design (ADR
0007). Drive's own permissions do not survive ingestion. Index into `personal` or `team`
accordingly, and treat the scope as the access boundary.

**`ingest-folder` breaks on upgrade** until `knowledge_local_roots` is set. Intended; see
above. The error names the setting.

**Not attempted.** Per-user OAuth; Drive webhooks; service-account JWT; exporting
Sheets/Slides/Forms to prose (lossy and differently scoped — they are skipped, not
errored); a resumable frontier for syncs (re-enumeration is cheap and a persisted Drive
listing would resume from a stale view of the source).
