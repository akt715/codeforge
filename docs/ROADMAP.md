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
| Visual workflow designer | ○ | Drag-and-drop node/edge editor over the existing engine; 18 node types; versioning |
| Workflow library | ○ | Built-in templates (Build Feature, Fix Bug, Code/Security/Perf Review, …) |
| Multi-agent system | ◐ | Have 7 agents; add Architect, Security, Perf, DevOps, Data, DB, Cloud, Release; **collaborate via workflow** |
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

**Phase 3 — Workflow platform & agents**
Visual drag-and-drop workflow designer over the current engine (node/edge model,
the 18 node types, versioning) · built-in workflow library · the specialist
agents (Architect, Security, Perf, DevOps, Data, DB, Cloud, Release)
collaborating *through* workflows. *Exit:* the "Jira story → PR → notify Teams →
update Jira" example runs from a saved template.

**Phase 4 — Enterprise connectors breadth**
PM write-back (Jira/Azure Boards/ServiceNow) · CI/CD trigger+monitor+gate ·
cloud analysis (IaC/IAM/cost) · Email + Google Chat with **interactive**
approvals. *Exit:* workflows drive real enterprise systems, not just read them.

**Phase 5 — Enterprise security & governance**
RBAC + SSO · audit log · secret management · tool/connector permissions ·
workspace isolation · org policies. *Exit:* deployable into a regulated org.

**Phase 6 — VS Code extension & deep observability**
Native extension (repo sync, workflow run, approvals, memory sync; Copilot LMs
where the VS Code API allows) · execution traces, token/cost tracking, prompt
analytics, per-tool metrics. *Exit:* engineers work from the editor; every run
is traceable and costed.

---

## 5. Recommended next step

Phases 1–2 are shipped. Start **Phase 3: the workflow platform** — a
node/edge workflow model persisted over the existing 14-state engine, the
built-in template library, and the specialist agents collaborating through
workflows. The prompt library (Phase 2) is the natural home for the
specialist agents' system prompts, and the knowledge stores give every agent
org context, so Phase 3 composes what already exists rather than adding new
subsystems.
