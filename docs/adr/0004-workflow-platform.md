# ADR 0004 — Workflow platform: flow model, runner, specialists, designer

Status: accepted · 2026-07-08

## Context

Phase 3 of the [ROADMAP](../ROADMAP.md) requires user-composable workflows —
a visual designer, a template library, and specialist agents that collaborate
*through* workflows — culminating in the exit criterion: "Jira story → PR →
notify → update Jira" running from a saved template. The existing
`WorkflowEngine` (ADR 0001) is a fixed 14-state coding pipeline; Phase 3 needs
arbitrary user-defined graphs *around* it, not a replacement for it.

## Decision

**1. Flows are data, not code** (`codeforge/flows/model.py`). A flow is a
document: nodes `{id, type, label, config, x, y}` and edges
`{source, target, when}`, stored in the `flows` storage purpose with the same
immutable version-snapshot/rollback scheme as prompts (ADR 0003). Validation
(single start node, unique ids, known types, acyclic via Kahn's algorithm)
runs on every save. Config values reference earlier outputs with
`{{node_id.dotted.path}}`; a lone placeholder resolves to the raw value so
dicts/lists/numbers survive.

**2. A small sequential runner, not a workflow framework**
(`codeforge/flows/engine.py`). `FlowRunner` executes nodes in topological
order in one background thread, persisting the whole run document after every
node — same crash philosophy as the coding engine: waiting gates stay put,
`running` runs re-advance on restart. Branching without parallel execution:
a node runs when any incoming edge is active (source `done` + `when` label
matching the source's `result`); unreached nodes are `skipped`. Fan-out/fan-in
is expressed by the graph shape and executed sequentially — deterministic and
debuggable, upgradeable to real concurrency later without changing the model.

**3. Node types are a registry** (`codeforge/flows/nodes.py`). Each type is a
declarative `NodeSpec` (palette metadata + config fields, served at
`GET /api/flows/node-types`) plus an executor taking `(config, context,
services, node)`. 23 built-ins: flow control (start, end, approval-gate,
condition, transform, delay), connectors (ticket_fetch, ticket_comment,
notify, webhook), knowledge (kb_search, kb_save, prompt), code (code_search,
coding_workflow) and the 8 specialist agents. Executors reach services only
through `FlowServices`; notifiers/tracker are getters because the container
rebuilds them on runtime reconfiguration.

**4. The coding engine is a node.** `coding_workflow` starts a 14-state
workflow and drives it to completion, auto-approving the engine's own gates
by default — inside a flow, human control belongs to explicit `approval`
nodes (e.g. the fix-bug template gates *before* the code is written). With
`auto_approve` off it parks the inner workflow at its first gate for the
classic Workflows page.

**5. Specialist agents** (`codeforge/agents/specialists.py`). Eight roles
(architect, security, performance, devops, data, database, cloud, release) in
one `SpecialistAgent`, each surfaced as an `agent.<role>` node. All produce
one structured report shape ({summary, verdict, findings, risks}) so boards
can be combined/compared by downstream nodes. A prompt named
`specialist/<role>` in the Phase-2 prompt library overrides the built-in user
message — prompts are the customization point, per the Phase-2 design.

**6. Templates install as ordinary flows** (`codeforge/flows/library.py`).
Six built-ins (jira-story-to-pr, build-feature, fix-bug, code-review-board,
security-review, release-readiness); installing copies the definition into
the flow store where it is editable and versioned like any user flow. The
exit criterion is `tests/test_flows.py::test_exit_criterion_jira_story_to_pr`,
which runs the jira-story-to-pr template offline end-to-end (fake tracker +
notifier, mock LLM, real coding workflow on a fixture repo).

**7. Designer UI without a graph library.** `Flows.tsx` implements the canvas
with absolutely-positioned nodes + SVG bezier edges (pointer-event dragging,
click-port-to-connect, edge labels for true/false branches) — ~zero new
dependencies, and the run monitor reuses the same canvas with node states
colored live. Jira gains `add_comment` (write-back beyond this arrives in
Phase 4).

## Consequences

- New automation = new JSON, not new code; new node type = one `@node`
  registration; both are discoverable in the palette automatically.
- Runs are fully inspectable documents (context, per-node status/durations),
  and every transition is on the event bus (`flow.*` topics) for the UI and
  future observability work (Phase 6).
- Sequential execution means long nodes (a coding workflow) serialize
  parallel-looking branches; acceptable now, and the model already encodes
  the parallelism for a future concurrent runner.
- The runner trusts node configs (templates are rendered, not sandboxed);
  tool/connector permissions arrive with RBAC in Phase 5.
