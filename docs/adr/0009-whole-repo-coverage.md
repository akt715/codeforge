# ADR 0009: Whole-repo coverage for specialist agents

Status: implemented (§5 and sweep mode §4; v1 reduce is deterministic —
LLM cross-unit synthesis deferred)
Date: 2026-07-15

## 1. Problem

Specialist agents judge a repository from whatever their bounded
investigation surfaces: `search_code` returns the top-k similarity hits,
graph expansion adds neighbors of those hits, and the tool loop allows a
handful of calls. On a large repo an agent therefore *examines a few files
and extrapolates* — the parts retrieval never surfaced are invisible, and
the report cannot say what was left unexamined. Users correctly observe
"the agents only go through some parts."

Two requirements, in tension:

- **Coverage/accuracy** — every production file should be able to influence
  the verdict, and findings must stay evidence-grounded (the platform's
  rule: a finding not confirmed in source does not go in the report).
- **Efficiency** — cost must not scale as "read the whole repo through an
  LLM on every run."

## 2. What exists today

| Layer | Coverage | Limitation |
|---|---|---|
| `repo_map` (ADR-era 3f3c0cd) | 100% structural: every file/edge aggregated to packages, PageRank hotspots, cycles | no file *content*; cross-package matrix trusted name-resolved edges (fixed here, §5.2) |
| `search_code` (Retriever) | top-k + graph neighbors | similarity bias; k=6 |
| `read_file` / `neighbors` | targeted | spends the turn budget |
| Turn budget | was hardcoded 6 | now configurable (§5.1) |

## 3. Research: how the field does it (July 2026)

- **Hierarchical summarization** (Agent4cs, arXiv 2607.01425): per-file
  summaries aggregated bottom-up through the folder tree into a repo
  summary. Total coverage at digest granularity; cheap after the first
  pass. Weakness: judging from summaries breaks evidence-grounding.
- **Whole-repo scan + code graph** (Greptile, Sourcegraph): symbol graphs +
  embeddings ground findings in how the code actually connects — the same
  architecture CodeForge already has (graph + vectors + repo_map).
- **Parallel multi-agent review** (Qodo 2.0): specialized agents run in
  parallel over the same change — CodeForge's specialist roles already do
  this per-role; nobody parallelizes *within* a role across repo regions.
- **Aider-style repo maps**: PageRank over the dependency graph to pick
  what to show the model — already implemented in `graph/repomap.py`.

None of the surveyed tools combines total coverage with per-finding
evidence verification and incremental cost. That combination is the
innovation below.

## 4. Sweep mode — a coverage-ledger map-reduce (implemented in
`agents/sweep.py`; every `agent.<role>` node has a Coverage field:
focused | sweep, plus an optional unit cap)

1. **Partition (map)** — derive work units from the corroborated repo map:
   one unit per package, ordered by PageRank mass; packages larger than a
   size threshold split by subfolder. Deterministic, no LLM.
2. **Fan-out** — run the specialist once per unit. Each pass receives the
   unit's file list, the repo-map slice for its inbound/outbound
   dependencies, and a *unit-scoped* turn budget. Providers are stateless,
   so units run in parallel. Small per-unit context sidesteps
   long-context accuracy degradation — many focused passes beat one
   giant-context pass.
3. **Coverage ledger** — the run doc records which files each unit pass
   actually examined (tool calls + retrieval hits). The final report
   states `content coverage: examined X of Y production files; units
   skipped: none` — coverage becomes a *verifiable output*, not a hope.
   Unvisited files are listed, never silently omitted.
4. **Reduce** — findings merged across units, deduped by
   (location, issue); verdict = worst unit verdict; a final synthesis pass
   reads only unit summaries (not raw code) to catch cross-unit issues,
   flagged as such (synthesis findings cite unit reports, not lines).
5. **Incremental cache (the efficiency half)** — each unit report is
   cached keyed by a hash of its files' commit hashes. A re-run re-sweeps
   only units whose files changed and replays cached reports for the rest:
   full coverage on every run, marginal cost proportional to the diff.

Cost envelope: first run ≈ (#units × per-unit budget) LLM calls;
steady-state ≈ changed-units only. Accuracy: every finding still verified
by `read_file` within its unit; the evidence rules and excerpt attachment
from 0e23ada apply unchanged.

Real-repo scale (measured on the live index): a 2,257-file repo partitions
into 98 units across 34 packages; a 2,989-file repo into 122 units across
33 packages. A focused run examines 5-15 files of those; a capped sweep
(`max_units`) covers the biggest production packages first and says
exactly what it skipped.

## 5. Shipped with this ADR

### 5.1 Configurable investigation turns

The tool-call budget (was hardcoded 6) resolves **node config > agent
profile > default 6**, capped at 32:

- `AgentProfiles` field `max_steps` (Settings → Agents: "Investigation
  turns"; hidden for the test agent, which has no tool loop).
- Specialist nodes gained an advanced "Investigation turns" field in the
  designer; `PUT /api/agents/{role}` validates 0–32 (0 = inherit).

More turns raise coverage for a single deep run today and become the
per-unit budget knob when sweep mode lands.

### 5.2 Imports-corroborated repo map (accuracy fix)

`GraphLinker.global_pass` resolves CALLS/EXTENDS/… by qualified-name
suffix matching, so a bare `.uuid` call could land on any same-named
symbol in another package. `build_repo_map` aggregated these, inventing
cross-package dependencies and cycles (verified on a large indexed repo:
claimed edges with zero real import statements behind them). Now a
cross-package reference counts only when at least one IMPORTS edge exists
between the two packages; drops are reported in the digest coverage line
("N name-collision refs dropped") so the map stays honest about itself.

## 6. Consequences

- Repo-wide agent judgments (architect/security/performance) no longer
  hallucinate dependency structure; the map states its own exclusions.
- Deployments can trade cost for depth per role or per node without code
  changes.
- Sweep mode is additive: it composes the existing map, retriever, turn
  budget, and report merge — no new storage or provider surface beyond a
  cache collection and a fan-out runner.
