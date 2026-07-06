# ADR 0002 — Storage purposes and connector manifests

Status: accepted · 2026-07-06

## Context

The v2 vision ([ROADMAP](../ROADMAP.md)) requires that no storage technology or
integration be hardcoded: admins choose per-purpose storage (memory on
Postgres, RAG on Qdrant, cache on Redis…) and connectors must be discoverable,
testable, and permissionable. v0.2 already had per-kind registries
(graph/vector/LLM) but selection was one global field per kind, and the three
integration ABCs had no self-description.

## Decision

**1. Storage purposes** (`codeforge/storage/`). Consumers name a *purpose*, not
a backend. `PURPOSE_KINDS` maps purpose → kind (`graph`, `vectors` → existing
stores; `memory`, `prompts`, `knowledge`, `audit` → new `DocumentStore`;
`cache` → new `CacheStore`). `StorageRouter.store(purpose)` resolves
purpose → backend name → kind registry, defaulting from the kind's settings
field (`document_backend`, `cache_backend`, …) with per-purpose overrides in
`CODEFORGE_STORAGE_PURPOSES` ("memory=postgres,cache=redis"). Document stores
are namespaced by purpose, so purposes sharing a backend never collide.
SQLite/in-memory built-ins keep local-first zero-dependency; new backends are
one `@register_document_store("postgres")` class.

**2. Connector manifests** (`codeforge/integrations/manifest.py`). Every
connector declares a `ConnectorManifest` (id, kind, title, capabilities,
config fields with secret/required flags) via the `@connector(...)` decorator
next to its implementation. `GET /api/connectors` serves the catalog with
`configured`/`active` computed from settings — secret *values* never leave the
server, only presence booleans. This is the seam for tool permissions (Phase 5)
and an admin connector UI.

## Consequences

- Phase-2 features (prompt library, knowledge stores, save-response-to-memory)
  consume `storage.store("prompts"|"knowledge"|"memory")` and inherit
  pluggability for free; audit (Phase 5) likewise.
- Existing behavior unchanged: graph/vectors resolve exactly as before unless
  a purpose override says otherwise; `container.graph`/`container.vectors` are
  now served by the router.
- The three integration factories still pick the active connector; the
  manifest adds discovery, not a second construction path.
