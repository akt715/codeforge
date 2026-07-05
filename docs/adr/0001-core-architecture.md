# ADR 0001 — Core architecture

Status: accepted · Date: 2026-07-05

## Context

CodeForge must be embeddable (a library other apps import), runnable as a standalone
server with a UI, work fully offline for demos/CI, and keep a human in control of every
change an agent makes to a repository.

## Decisions

1. **Composition root.** All dependency wiring lives in `container.py`. Components take
   collaborators via constructors — no globals, no service locators. Tests fake at the
   constructor seams; config swaps backends without code changes.

2. **Pluggable backends behind registries.** `GraphStore`, `VectorStore`,
   `EmbeddingModel`, and `LLMProvider` are abstract contracts with `@register_*`
   factories, selected by `Settings`. SQLite implementations are the zero-config default;
   Neo4j/Qdrant/OpenAI are opt-in.

3. **SQLite as the system of record.** Repos, runs, file tasks, workflows, events,
   conversations, and (by default) the graph and vectors live in one WAL-mode SQLite file
   under `data_dir`. Rationale: crash-safe resumability with zero infrastructure; scale-out
   backends remain a config switch, not a rewrite.

4. **Human-gated workflow state machine.** Workflows advance through explicit states with
   three approval gates (plan, diff, PR). Gated states persist across restarts; transient
   states re-run on boot. Rejection/cancellation are terminal and clean up the workspace.

5. **Isolated execution workspaces.** The agent never edits the indexed clone. Each
   workflow gets its own git clone on a fresh branch; validation commands run there; the
   diff is what the human approves; nothing is pushed before the PR gate.

6. **Mock LLM as a first-class provider.** A deterministic `MockProvider` walks every
   agent step offline, keyed on `TASK:<kind>` markers in system prompts. The test suite
   and demos rely on it; no network or keys in CI.

7. **UI is a pure API client.** The React frontend contains no business logic and talks
   only to the REST API; the built `frontend/dist` is served by the same FastAPI process,
   so production is a single container.

## Consequences

- Adding a backend = one module + one registry entry (no core changes).
- Anything that bypasses `container.py` for wiring, or writes outside a workflow
  workspace, is a design violation.
- SQLite's single-writer model caps write concurrency; acceptable for the target
  (single-team instance), revisit only with a real multi-tenant requirement.
