"""Pull-based knowledge sources: Google Drive and local folders.

The sibling of `codeforge.crawl`, for sources that can be *enumerated* rather
than *discovered*. The distinction is the whole reason this package exists
separately:

    a crawl   knows one URL and finds the rest by following links, so it needs a
              durable frontier (`crawl_queue`) to be resumable and can never
              know its own size in advance;
    a sync    can list its entire contents cheaply (a folder walk, a Drive
              query), so it needs no frontier, gets a real progress denominator
              for free, and — because enumeration yields the *complete* key set
              — is the only one of the two that can detect deletions.

What it deliberately does not re-implement: `SourceService`, `JobService` and
`ProgressBroker` come from `codeforge.crawl` untouched. That control plane was
never URL-specific — pause/resume/cancel as observed requests, heartbeat-based
crash recovery, bounded sampled logs, measured ETA — and forking it to get a
second progress bar would have been the wrong kind of "clean separation". The
NDJSON stream at `GET /knowledge/jobs/{id}/stream` works for a Drive sync with
no frontend change for exactly this reason.

Layering, outermost last:

    ItemSource      (base.py)          enumerate() -> items, read(item) -> text
      LocalFolderSource  (local_folder.py)
      GoogleDriveSource  (gdrive.py)
    ItemIngestor    (ingest.py)        item + text -> chunks -> vectors -> docs
    SyncRunner      (runner.py)        drives a pass; progress, control, pruning
    SyncService     (service.py)       the composition root the Container holds

Threading matches the crawl package exactly: one daemon thread per job through
an injected `spawn`, `background=False` runs inline, and every test in
`tests/test_sync_*.py` uses the inline path, so nothing in the suite sleeps.
"""

from codeforge.sync.base import ItemSource, SyncItem, create_item_source, register_item_source
from codeforge.sync.ingest import ItemIngestor
from codeforge.sync.runner import SyncRunner
from codeforge.sync.service import SyncService

__all__ = ["ItemIngestor", "ItemSource", "SyncItem", "SyncRunner", "SyncService",
           "create_item_source", "register_item_source"]
