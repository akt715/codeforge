# CodeForge

Embeddable, production-grade coding-agent platform: **Python SDK + REST API + React UI**.

CodeForge ingests a repository into a code knowledge graph (plus vector index), then runs a
human-in-the-loop agent workflow over it: **retrieve → plan → [approve] → edit → validate →
review → [approve diff] → commit → draft PR → [approve] → create PR**. Every gate requires an
explicit human approval; the agent never touches the indexed clone — all edits happen in an
isolated per-workflow git workspace.

## Quick start

```bash
pip install -e ".[dev]"
codeforge-server                     # REST API on http://127.0.0.1:8100
```

The defaults run a fully offline dev stack: SQLite graph + vector store, local hash
embeddings, and a deterministic mock LLM. Point it at a real model with two env vars:

```bash
CODEFORGE_LLM_PROVIDER=anthropic CODEFORGE_ANTHROPIC_API_KEY=sk-... codeforge-server
CODEFORGE_LLM_PROVIDER=codex CODEFORGE_LLM_MODEL=codex codeforge-server
```

No API key? If the **Claude Code Bridge** VS Code extension is running (status bar
shows `Claude Code Bridge :3999`), route through it instead — requests are fulfilled
by the Claude Code extension you are already signed into:

```bash
CODEFORGE_LLM_PROVIDER=bridge codeforge-server        # uses http://localhost:3999
```

### Python SDK (in-process)

```python
from codeforge import CodingAgent

agent = CodingAgent()                            # or CodingAgent(settings=Settings(...))
repo = agent.ingest("https://github.com/org/repo")
agent.wait_for_ingestion(repo["id"])

print(agent.chat(repo["id"], "Where is authentication handled?"))

wf = agent.plan(repo["id"], "Fix ticket ABC-123")   # blocks until the plan gate
wf = agent.approve_plan(wf["id"])                    # edit → validate → review → diff gate
wf = agent.approve_diff(wf["id"])                    # commit → PR draft → PR gate
wf = agent.raise_pr(wf["id"])                        # push branch + open the PR

# knowledge & memory (personal / team / org scopes; chat cites [KB:scope:title])
agent.remember("Deploys use blue/green.", scope="team", title="Deploy notes")
agent.recall("how do we deploy?")                    # semantic search across scopes
agent.ingest_docs("~/company-docs", scope="org")     # Markdown/RST/TXT/PDF folders
agent.sync_docs("confluence", scope="org")           # or "notion" — upserts by page id

# prompt library (versioned {{variable}} templates)
p = agent.save_prompt("Explainer", "Explain {{topic}} to a new engineer.")
agent.run_prompt(p["id"], {"topic": "the event bus"})  # render + live LLM test
```

`CodingAgentClient` mirrors the same surface over HTTP, so switching from in-process to a
remote CodeForge server is a one-line change. A TypeScript client with the same shape lives
in [`sdk-ts/`](sdk-ts/).

### Web UI

```bash
cd frontend && npm install && npm run dev        # http://localhost:5180, proxies to :8100
```

`npm run build` emits `frontend/dist/`, which the API server auto-serves when present —
one process serves both API and UI in production.

#### Workflow Studio context & smart paste

Every workflow has a **Context** section at the bottom of the designer: reusable
context for the whole flow — code repos, knowledge scopes (RAG), documents, and
pinned notes. Paste a GitHub repo URL, Confluence page, docs/Medium article, or a
knowledge-entry id and `POST /api/resolve` turns it into a structured source:
unknown repos are auto-registered and indexed into the graph DB; web/Confluence
pages are ingested into the knowledge store. Context-aware nodes (Gather context,
Coding workflow) merge these sources automatically — no Gather-context shape is
needed just to attach them; node-level sources override presets, which override
workflow context. Connector fields are paste-friendly too: Jira/Linear fields
accept full issue URLs, GitHub fields accept repo or issue URLs (an issue URL
fills both repository and number).

## Architecture

```
codeforge/
├── container.py      # composition root — ALL dependency wiring
├── config.py         # Settings (env prefix CODEFORGE_, .env supported)
├── db.py             # SQLite with WAL, schema migrations
├── events.py         # in-process pub/sub event bus
├── observability.py  # logging, ring-buffer log tail, metrics (JSON + Prometheus)
├── ingestion/        # repo discovery → parse → graph/vector indexing (incremental)
├── parsing/          # language parsers → nodes/edges
├── graph/            # GraphStore contract: sqlite (default) | neo4j/memgraph
├── vector/           # EmbeddingModel + VectorStore contracts: local | openai, sqlite
├── llm/              # LLMProvider: anthropic | openai | codex | mock
├── agents/           # retriever, planner, generator, validator, reviewer,
│                     # pr_manager, chat, executor, 8 specialist agents
├── orchestrator/     # workflow state machine with approval gates + crash recovery
├── flows/            # composable workflows: node/edge model, runner, designer
│                     # templates (Workflow Studio UI) — ADR 0004
├── integrations/     # GitHub/GitLab, Jira/Linear, Slack/Teams, Confluence/Notion
├── storage/          # DocumentStore/CacheStore + purpose router (ADR 0002)
├── knowledge.py      # personal/team/org knowledge stores + doc ingestion (ADR 0003)
├── prompts.py        # versioned prompt library with rollback + LLM test runs
└── api/              # FastAPI app; UI consumes only these endpoints
```

Design rules the codebase follows:

- **Composition root.** All wiring happens in `container.py`; every component takes its
  collaborators via constructor, so backends swap by config and tests fake at the seams.
- **Pluggable backends.** Graph store, vector store, embedder, and LLM are chosen by
  `Settings` through `@register_*` plugin registries — add a backend without touching core.
- **Human-in-the-loop.** Three approval gates (`plan`, `diff`, `pr`); rejection and
  cancellation are terminal and clean up the workspace.
- **Crash-safe.** Workflows and ingestion runs persist state in SQLite; on restart,
  transient states re-run and gated states stay put (`resume_all_after_restart`).
- **Offline-first.** `llm_provider=mock` walks the full workflow deterministically —
  demos, CI, and the test suite need no network or keys.

## Configuration

Everything is a `Settings` field, settable via env with the `CODEFORGE_` prefix or a
`.env` file. The important ones:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CODEFORGE_DATA_DIR` | `./data` | SQLite DB, cloned repos, workspaces |
| `CODEFORGE_GRAPH_BACKEND` | `sqlite` | `sqlite` \| `neo4j` \| `memgraph` |
| `CODEFORGE_LLM_PROVIDER` | `mock` | `anthropic` \| `openai` \| `codex` \| `bridge` \| `mock` |
| `CODEFORGE_LLM_MODEL` | `claude-sonnet-5` | model id for the provider |
| `CODEFORGE_BRIDGE_URL` | `http://localhost:3999` | VS Code Claude Bridge endpoint (`bridge` provider) |
| `CODEFORGE_EMBEDDING_PROVIDER` | `local` | `local` (offline hash) \| `openai` |
| `CODEFORGE_TEST_COMMAND` | *(empty)* | e.g. `pytest -q`; run at the validation step |
| `CODEFORGE_LINT_COMMAND` | *(empty)* | e.g. `ruff check .` |
| `CODEFORGE_SYNC_INTERVAL_MINUTES` | `0` | scheduled incremental re-index (0 = off) |
| `CODEFORGE_GITHUB_TOKEN` | *(empty)* | enables PR creation + issue lookup |
| `CODEFORGE_AUTH_TOKEN` | *(empty)* | if set, API requires `Authorization: Bearer …` |
| `CODEFORGE_WEBHOOK_SECRET` | *(empty)* | HMAC verification for `/webhooks/github` |

## API

Interactive docs at `http://127.0.0.1:8100/docs` once the server is up. Highlights:

- `POST /api/repos` → register repo; `POST /api/repos/{id}/runs` → index it
- `POST /api/repos/{id}/search` → hybrid graph+vector retrieval
- `GET  /api/repos/{id}/graph` → subgraph for visualization
- `POST /api/workflows` → start an agent workflow; `POST /api/workflows/{id}/approve-*`
- `GET/POST /api/flows` + `/library`, `/node-types`, `/{id}/run`; `/api/flow-runs/{id}/approve`
- `POST /api/conversations` + `/messages` → repo-aware chat (cites knowledge entries)
- `POST /api/knowledge` + `/search`, `/save-response`, `/ingest-folder`, `/sync/{connector}`
- `GET/POST /api/prompts` + `/{id}/versions`, `/rollback`, `/render`, `/test`, export/import
- `GET  /api/events`, `/api/logs`, `/api/metrics`, `/metrics` (Prometheus)
- `POST /webhooks/github` → auto-triggers incremental re-index on push

## Tests

```bash
pip install -e ".[dev]"
pytest -q          # offline; mock LLM drives the full workflow end-to-end
```

## License

MIT
