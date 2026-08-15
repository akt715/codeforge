# ADR 0003 — Multi-scope knowledge stores, document connectors, prompt library

Status: accepted · 2026-07-08

## Context

Phase 2 of the [ROADMAP](../ROADMAP.md) requires that chat answers cite
organizational documents (not only repository code), that any AI response can
be saved to memory, and that prompts become reusable, versioned artifacts.
Phase 1 supplied the seams: the `knowledge` and `prompts` storage purposes
(ADR 0002) and the connector manifest catalog.

## Decision

> **Partly superseded.** The chunking in decision 1 was replaced by ADR 0010
> (structure-aware, token-budgeted, contextualised); read that for what the
> chunker does today. The one-shot ingestion in decisions 2 and 3 was joined —
> not replaced — by ADR 0011, which makes Google Drive and local folders
> *sources* with background jobs, incremental re-sync and deletion propagation.
> `DocConnector` and `ingest_folder` remain exactly as described here, and are
> still the right tool for a one-off import. The scopes, the `external_id`
> upsert rule and the `[KB:scope:title]` citation format are unchanged.

**1. Knowledge stores** (`codeforge/knowledge.py`). `KnowledgeService` keeps
entries in three scopes — `personal`, `team`, `org` — as documents in the
`knowledge` purpose, with embeddings in the *existing* vector store under
pseudo-repo ids (`kb:<scope>`), so semantic search works on any registered
vector backend with no schema changes. Long content is paragraph-chunked
(~1800 chars). `save_message()` implements "save any AI response to memory"
with chat provenance in `source`. `ConversationManager` injects
`as_context(question)` into every chat turn; the system prompt instructs the
model to cite entries as `[KB:scope:title]`.

**2. External documents are upserts, not inserts.** Every imported document
carries a top-level `external_id` (`confluence:<page>`, `notion:<page>`,
`file:<path>`); `upsert_external()` finds the previous copy by that id,
deletes its vectors, and re-adds — so re-syncing a wiki or re-ingesting a
folder updates changed pages instead of duplicating them.
`sync_documents(scope, pages, connector)` reports added/updated/unchanged.

**3. Document connectors** (`codeforge/integrations/doc_connectors.py`). A new
`DocConnector` ABC (kind `docs`) with `fetch(**options) -> [{external_id,
title, content, url}]`. Built-ins: Confluence (REST, storage-format XHTML
flattened to text) and Notion (search + block traversal), both declared with
`@connector` manifests, so they appear in `GET /api/connectors` and are
configurable from the Settings UI like every other integration. Local
Markdown/RST/TXT/PDF folders are handled by `KnowledgeService.ingest_folder`
(pypdf optional) and advertised by the `local_docs` manifest.
`POST /api/knowledge/sync/{connector}` pulls a connector into a scope.

**4. Prompt library** (`codeforge/prompts.py`). Prompts live in the `prompts`
purpose. Every save is an immutable version snapshot (`<id>@<n>`); rollback
copies an old version forward as a *new* version (git-revert semantics), so
history is never rewritten. Templates use `{{variable}}` placeholders with
server-side extraction and render-time validation; `test()` renders and runs
against the live LLM provider for a prompt-engineering feedback loop.
Import/export moves bundles between deployments.

**5. Surfaces.** REST: `/api/knowledge/*` (CRUD, search, save-response,
ingest-folder, sync) and `/api/prompts/*` (CRUD, versions, rollback, render,
test, export/import). SDK (in-proc + HTTP, same signatures): `remember`,
`recall`, `ingest_docs`, `sync_docs`, `save_prompt`, `render_prompt`,
`run_prompt`. UI: Knowledge and Prompt Library pages; a "Save to memory"
button on every chat reply.

## Consequences

- Chat now grounds answers in org/team/personal knowledge and cites it;
  the knowledge block degrades to empty (never breaks chat) on any error.
- Knowledge inherits storage pluggability: pointing
  `CODEFORGE_STORAGE_PURPOSES="knowledge=postgres"` at a future backend
  requires no changes here.
- A new documentation source (SharePoint, Drive…) is one `DocConnector`
  subclass + manifest; the sync endpoint, upsert semantics, and UI button
  come for free.
- Prompt versions are append-only documents; heavy edit traffic grows the
  `versions` collection linearly (acceptable; compaction can come with the
  Phase 5 audit work if needed).
