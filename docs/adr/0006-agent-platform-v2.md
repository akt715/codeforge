# ADR 0006 — Agent platform v2: per-agent LLMs, domain locks, the test agent

Status: accepted · 2026-07-10

## Context

The flow specialists (ADR 0004) were thin prompt wrappers: every role used
the one platform LLM, would happily "assess" anything pasted into it, and no
agent could act on a repository. Users need each agent independently
routable to a model suited to its job, locked to its domain, and a test
agent that actually executes suites.

## Decision

**1. Agent profiles, not per-agent classes** (`AgentProfiles`, `agents`
storage purpose; `GET/PUT /api/agents`, `POST /api/agents/{role}/test`).
One document per role: `provider`, `model`, `max_tokens`, `enabled`,
`extra_focus`. Resolution order for the provider serving a call: **node
config > role profile > platform default** (`SpecialistAgent.provider_for`).
Providers are stateless, so distinct configs are built once and cached; the
cache resets on platform LLM reconfiguration. Every agent node also grew
optional `provider`/`model` fields in the designer, so a single flow can mix
models per step.

**2. Domain lock lives in the contract, not a filter.** The specialist
system prompt instructs the model to answer `verdict: out_of_domain` (with
findings/risks force-emptied post-hoc) when the subject is outside the
role's specialty, and reports now expose `result` = verdict — so flows
branch on `approve/concerns/block/out_of_domain` with plain edge labels
instead of failing. `enabled: false` on a profile makes the node raise —
the governance kill-switch per agent.

**3. The test agent executes; it is not a reviewer**
(`agents/test_agent.py`, node `agent.test`). Three modes: `run` (execute
the repo's suite), `generate` (write tests with the LLM, then execute
them), `auto` (run if a setup exists, generate otherwise). Detection is
static and ordered: pytest config / existing `test_*.py` → `package.json`
test script → `go.mod` → `Cargo.toml` → Makefile `test:` target; a node
`command` or the platform `test_command` overrides it. All execution
happens in a disposable ExecutionEngine workspace — generated tests never
touch the indexed clone. Output result: `success` / `failure` / `no_tests`
(pytest exit 5), again edge-matchable. Generated files are size-checked
against path traversal and returned in the node output for review.

## Consequences

- "Cheap model for release notes, big model for security review" is a
  Settings/API call, not a deployment change.
- The mock provider gained a `TASK:testgen` branch, so flows with the test
  agent still run fully offline.
- Test generation quality is bounded by retrieval context; the agent runs
  what it writes, so a hallucinated import fails visibly as `failure` with
  the runner output attached, never silently.
