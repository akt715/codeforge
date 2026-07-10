# CodeForge v2 Roadmap — from coding agent to AI Engineering Platform

This document turns the **CodeForge SDK v2 — Enterprise AI Engineering Platform**
vision into a plan grounded in the code that exists today. It is deliberately
honest about what is already built, what is stubbed, and what is net-new, so the
scope reads as a sequence of shippable increments rather than a wish list.

> **Vision, in one line:** an SDK-first, provider-agnostic, plugin-based,
> local-first platform where specialised AI agents run human-in-the-loop
> workflows across enterprise connectors and pluggable storage, with enterprise
> security, prompt/knowledge management, and full observability.

---

## 1. Where we are today (v0.2)

CodeForge already implements the *architectural spine* the vision calls for. The
extensibility model — a registry + factory per pluggable concern, wired in one
composition root ([`container.py`](../codeforge/container.py)) — is exactly the
"no storage/provider hardcoded" principle, and most v2 work is adding entries to
registries that already exist.

| Layer | Built today | Where |
|---|---|---|
| **LLM providers** | anthropic, openai, **vscode bridge**, mock — runtime-switchable + connection test, persisted | [`llm/providers.py`](../codeforge/llm/providers.py), [`container.reconfigure_llm`](../codeforge/container.py) |
| **Source control** | GitHub, GitLab, Bitbucket, Azure DevOps | [`integrations/git_providers.py`](../codeforge/integrations/git_providers.py) |
| **Issue trackers** | Jira, Linear | [`integrations/issue_trackers.py`](../codeforge/integrations/issue_trackers.py) |
| **Notifiers** | Slack, Teams | [`integrations/notifiers.py`](../codeforge/integrations/notifiers.py) |
| **Graph store** | SQLite, Neo4j (registry-based) | [`graph/base.py`](../codeforge/graph/base.py) |
| **Vector store** | SQLite (Qdrant = stub) | [`vector/base.py`](../codeforge/vector/base.py) |
| **Workflow engine** | 14-state machine, 3 human-approval gates (plan/diff/PR), crash-resume | [`orchestrator/workflow.py`](../codeforge/orchestrator/workflow.py) |
| **Agents** | planner, generator, reviewer, pr_manager, retriever, validator, chat | [`agents/`](../codeforge/agents/) |
| **Surface** | Python SDK (in-proc + HTTP client), FastAPI REST, React UI (markdown + Mermaid) | [`sdk.py`](../codeforge/sdk.py), [`api/app.py`](../codeforge/api/app.py), `frontend/` |
| **Observability** | metrics counters, Prometheus endpoint, ring-buffer logs, event bus | [`observability.py`](../codeforge/observability.py) |

**The spine is real; the breadth and the enterprise-governance layer are not yet.**

---

## 2. Gap analysis against the v2 vision

Coverage is scored ● full · ◐ partial/stub · ○ none.

| Capability area | Status | Gap to close |
|---|---|---|
| Source control connectors | ● | Repo clone/search/release-notes/commit-explain beyond PR creation |
| Project management | ◐ | Add Azure Boards, ServiceNow; write-back (create/update stories, sprints, estimation) |
| Documentation connectors | ◐ | Confluence, Notion, local Markdown/PDF done; add SharePoint, Drive/OneDrive |
| Communication | ◐ | Add Email, Google Chat; **interactive** approvals (not just fire-and-forget notify) |
| CI/CD | ○ | GH Actions, Jenkins, Azure Pipelines, GitLab CI, ArgoCD: trigger + monitor + gate |
| Cloud (GCP/AWS/Azure) | ○ | IaC gen, IAM/cost/resource analysis |
| SQL storage | ◐ | Only SQLite; add Postgres/MySQL/SQL Server/Oracle behind a store interface |
| NoSQL / Cache | ○ | Mongo, Cassandra, Redis (cache is its own abstraction) |
| Vector DBs | ◐ | SQLite works; Qdrant is a stub; add Chroma/Pinecone/Milvus/Weaviate/FAISS |
| Graph DBs | ● | Neo4j done; Memgraph is Bolt-compatible (near-free) |
| **Per-purpose storage config** | ○ | Memory→PG, RAG→Qdrant, Graph→Neo4j, Cache→Redis — needs a storage *purpose* map |
| Knowledge management | ● | Repo + org/personal/team stores, save-any-response-to-memory, chat citations |
| Prompt management | ◐ | Library/templates/versioning/rollback/testing done; add compare + sharing/approval |
| Visual workflow designer | ● | Designer + run monitor + versioning; 23 node types (approval gates, branches) |
| Workflow library | ● | 6 built-in templates incl. Jira→PR→notify→update-Jira; install = editable copy |
| Multi-agent system | ● | 8 specialists (Architect…Release) collaborate as flow nodes; prompt-library overrides |
| Repository catalog | ◐ | Have repos; add pin/favorite/groups/health/"must-consult" policy |
| Personalised dashboard | ◐ | Have a dashboard; add pinning of tickets/PRs/docs/prompts/workflows + recommendations |
| Enterprise security | ○ | RBAC, SSO, audit log, secret mgmt, tool permissions, encryption, workspace isolation, org policy |
| VS Code extension | ◐ | Bridge exists as an LLM transport; native extension (sync/workflow/approval/memory) is net-new |
| Observability | ◐ | Have metrics/logs/events; add traces, token/cost tracking, per-tool metrics, prompt analytics |

---

## 3. Architectural work that unlocks the breadth

Four foundations make the long tail cheap to add. Build these before racing to
connector count.

1. **Storage-purpose abstraction.** Generalise the single `Settings.*_backend`
   pattern into a *purpose → provider* map (`memory`, `rag`, `prompts`,
   `graph`, `cache`, `audit`), each resolved through its own registry. This is
   the "different storage for different purposes" requirement and the
   prerequisite for Postgres/Mongo/Redis/Pinecone entries.
2. **Connector SDK + capability contracts.** Today each integration kind has its
   own ABC. Unify them under a plugin manifest (id, kind, capabilities, config
   schema, secret refs) so connectors are discoverable, testable, and
   permissionable, and third parties can ship their own.
3. **Prompt & knowledge stores as first-class services.** A versioned prompt
   store and multi-scope knowledge store (repo/org/personal/team) that every
   agent and the workflow engine read from — this is what "save any AI response
   to memory" and the prompt library hang off.
4. **Identity, RBAC & audit as cross-cutting middleware.** A principal on every
   request, policy checks around tools/connectors/approvals, and an append-only
   audit sink. Retrofitting this later is far more expensive than laying the
   seam now (the API already has a single `auth` dependency to grow from).

Target shape:

```mermaid
flowchart TB
  subgraph Surface
    UI[React UI + Workflow Designer]
    VSCode[VS Code Extension]
    SDK[Python / TS SDK]
    REST[FastAPI REST]
  end
  subgraph Core
    WF[Workflow Engine + Human Gates]
    Agents[Multi-Agent Registry]
    Prompts[Prompt Store]
    Know[Knowledge Stores<br/>repo · org · personal · team]
    Sec[RBAC · SSO · Audit · Secrets]
  end
  subgraph Pluggable
    LLM[LLM Providers]
    Store[Storage by Purpose<br/>SQL · NoSQL · Vector · Graph · Cache]
    Conn[Enterprise Connectors<br/>SCM · PM · Docs · CI/CD · Cloud · Chat]
  end
  Surface --> REST --> Core
  Core --> Pluggable
  Sec -. enforced across .-> Core
```

---

## 4. Phased plan

Each phase is independently shippable and demoable end-to-end.

**Phase 1 — Configurability & foundations _(shipped 2026-07-06)_**
Runtime LLM/backend configuration ✅ · storage-purpose abstraction ✅
(`codeforge/storage/`, `CODEFORGE_STORAGE_PURPOSES`) · connector
manifest/capability contract ✅ (`@connector`, `GET /api/connectors`) · ADR
[0002](adr/0002-storage-purposes-and-connector-manifests.md) ✅. *Exit met:* an
admin can point memory, RAG, graph, and cache at different providers from
config/UI; a new connector or document/cache backend is a single registered
class. (Also fixed: incremental sync now indexes working-tree changes for
local-path repos, not just commits.)

**Phase 2 — Knowledge & prompts _(shipped 2026-07-08)_**
Multi-scope knowledge stores (personal/team/org) + "save any AI response to
memory" ✅ (`codeforge/knowledge.py`, chat cites `[KB:scope:title]`, save
button in chat UI) · document connectors ✅ (Confluence + Notion with
manifests, local Markdown/RST/TXT/PDF folder ingestion; upsert-by-external-id
so re-syncs update instead of duplicate) · prompt library ✅
(`codeforge/prompts.py`: {{variable}} templates, immutable version history,
rollback-as-new-version, live LLM test runs, import/export, editor UI) · SDK
`remember/recall/ingest_docs/sync_docs/save_prompt/render_prompt/run_prompt` ·
ADR [0003](adr/0003-knowledge-and-prompts.md). *Exit met:* chat answers cite
org docs pulled from wikis/folders; prompts are reusable, versioned artifacts.

**Phase 3 — Workflow platform & agents _(shipped 2026-07-08)_**
Node/edge flow model with validation + version history ✅ (`codeforge/flows/`,
`flows` storage purpose) · visual drag-and-drop designer + live run monitor ✅
(Workflow Studio page; palette from `GET /api/flows/node-types`) · 23 node
types ✅ (flow control incl. approval gates & condition branches, connectors,
knowledge/prompt nodes, code search, the full coding engine as a node, and 8
specialist agents) · specialists ✅ (`agents/specialists.py`: Architect,
Security, Performance, DevOps, Data, Database, Cloud, Release — one structured
report shape, prompt-library overrides via `specialist/<role>`) · built-in
template library ✅ (6 templates, install = editable copy) · Jira write-back
(`add_comment`) ✅ · ADR [0004](adr/0004-workflow-platform.md). *Exit met:*
the "Jira story → PR → notify → update Jira" template runs end-to-end
(`tests/test_flows.py::test_exit_criterion_jira_story_to_pr`).

**Phase 4 — Enterprise connectors breadth _(shipped 2026-07-10)_**
PM write-back ✅ (`update_issue`/`list_transitions`/`transition_issue` on the
`IssueTracker` contract; Jira implements all, **Azure Boards** and
**ServiceNow** are new trackers; nodes `ticket_update`/`ticket_transition`) ·
CI/CD trigger+monitor+gate ✅ (`integrations/cicd.py`: GitHub Actions +
Jenkins; nodes `ci_trigger`/`ci_wait`, gate = edge `when=success|failure`) ·
Email (SMTP) + Google Chat notifiers with **interactive approvals** ✅
(HMAC-signed one-click links, `GET /api/approvals/{token}`, native buttons in
email/Chat, plain links in Slack/Teams) · ADR
[0005](adr/0005-enterprise-connectors.md). Cloud analysis (IaC/IAM/cost)
deferred. *Exit met:* flows update/transition real tickets, gate on real CI
runs, and approvers resolve gates from their inbox
(`tests/test_phase4.py`).

**Phase 4.5 — Agent platform v2 _(shipped 2026-07-10)_**
Per-agent LLM routing ✅ (`AgentProfiles` on the `agents` purpose: each
specialist can use its own provider/model; per-node `provider`/`model`
overrides in the designer; `GET/PUT /api/agents`, per-agent probe) · domain
guardrails ✅ (roles refuse out-of-scope subjects with `verdict:
out_of_domain`; reports expose `result` so flows branch on
approve/concerns/block/out_of_domain) · availability toggles + `extra_focus`
per role ✅ · **Test agent** ✅ (`agents/test_agent.py` + `agent.test` node:
auto-detects pytest/npm/go/cargo/make setups, runs suites in an isolated
workspace, and writes+executes LLM-generated tests when a repo has none;
`result` = success/failure/no_tests). Tests: `tests/test_agents.py`.

**Phase 5 — Enterprise security & governance _(core shipped 2026-07-10)_**
API keys with ordered roles (viewer < operator < admin) ✅ (`security.py`,
hashed at rest, `POST/GET/DELETE /api/keys`; legacy `auth_token` = admin;
open dev mode until the first credential exists) · role-gated routes ✅
(reads/mutations/admin surfaces) · audit log ✅ (every mutating API call +
approval-link resolutions; `GET /api/audit`) · org policies ✅ (disable
connectors and node types platform-wide, enforced in the container getters
and the flow runner; `GET/PUT /api/policies`) · workspace isolation ✅ (since
Phase 0) · secrets redacted everywhere ✅. SSO/OIDC and external secret
managers deferred. Tests: `tests/test_security.py`.

**Phase 6 — Deep observability _(core shipped 2026-07-10)_**
Token/cost tracking ✅ (`usage.py`: `TrackedLLM` meters every completion —
platform, chat, and per-agent providers; indicative $/Mtok table;
`GET /api/usage` totals/by-model/by-context) · execution traces ✅
(`GET /api/flow-runs/{id}/trace`: per-node status, duration, and attributed
LLM calls/tokens/cost via context labels) · per-node metrics ✅
(`flow_nodes_executed_total`, per-type counters, failures — JSON +
Prometheus). Prompt analytics beyond by-context aggregates deferred. Tests:
`tests/test_usage.py`.

**Phase 7 — VS Code extension**
Native extension: repo sync, workflow runs, approvals, memory sync from the
editor; Copilot LMs where the VS Code API allows. *Exit:* engineers drive
CodeForge without leaving the editor.

---

## 5. Recommended next step

Phases 1–6 are shipped (cores). The remaining headline item is **Phase 7:
the VS Code extension**, plus the deferred enterprise hardening: SSO/OIDC in
front of the API-key layer, external secret-manager backends, cloud-analysis
connectors (IaC/IAM/cost), and richer prompt analytics on top of
`/api/usage`. A thin first extension can reuse the REST API as-is: repo
registration, flow run + approval resolution (the signed-link endpoint
already works headless), and the run-trace view.
