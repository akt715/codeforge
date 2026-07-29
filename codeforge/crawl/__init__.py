"""Website crawling and RAG ingestion.

Layering, so the pieces stay swappable:

    models.py   dataclasses + vocabularies for the crawler schema in db.py
    jobs.py     JobService — lifecycle, control requests, progress, bounded logs
    queue.py    CrawlQueue — the durable, leasable crawl frontier

Nothing here starts a thread or holds a module-level singleton: services take
their collaborators (`Database`, a clock, an optional `EventBus`, a URL
`normalize` callable) as constructor arguments, so the same classes are used by
the API layer, a worker process and a test with a fake clock.

This module deliberately re-exports only the job/queue layer. Sibling modules in
this package (HTML extraction, fetching) are owned by other work and are
imported directly by their consumers — keeping them out of `__init__` means an
optional parsing dependency can never break `import codeforge.crawl`.
"""

from codeforge.crawl.jobs import (CANCEL, CONTINUE, LEGAL_TRANSITIONS, PAUSE,
                                  IllegalTransition, JobService, SourceService)
from codeforge.crawl.models import (ACTIVE_JOB_STATES, JOB_KINDS, JOB_STATES,
                                    KB_SCOPES, QUEUE_STATES, SOURCE_KINDS,
                                    TERMINAL_JOB_STATES, CrawlConfig, CrawlPage,
                                    Job, JobLog, KnowledgeSource,
                                    PageChunkLink, QueueItem)
from codeforge.crawl.queue import CrawlQueue, LeaseBatch

__all__ = [
    "ACTIVE_JOB_STATES", "CANCEL", "CONTINUE", "CrawlConfig", "CrawlPage",
    "CrawlQueue", "IllegalTransition", "JOB_KINDS", "JOB_STATES", "Job",
    "JobLog", "JobService", "KB_SCOPES", "KnowledgeSource", "LEGAL_TRANSITIONS",
    "LeaseBatch", "PAUSE", "PageChunkLink", "QUEUE_STATES", "QueueItem",
    "SOURCE_KINDS", "SourceService", "TERMINAL_JOB_STATES",
]
