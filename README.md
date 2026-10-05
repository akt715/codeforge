# CodeForge

Embeddable, production-grade coding-agent platform: **Python SDK + REST API + React UI**.

CodeForge ingests a repository into a code knowledge graph (plus vector index), then runs a
human-in-the-loop agent workflow over it: **retrieve → plan → [approve] → edit → validate →
review → [approve diff] → commit → draft PR → [approve] → create PR**. Every gate requires an
explicit human approval; the agent never touches the indexed clone — all edits happen in an
isolated per-workflow git workspace.

Every gate comes with the evidence to decide it — the **trust layer**: the change's *blast
radius* read off the code graph, a *cross-vendor review jury* that surfaces disagreement
instead of averaging it away, a *reviewer canary* that measures how well each model catches
bugs planted in **your** code, *risk-adaptive gates* that ask more of risky changes, and a
*signed, hash-chained evidence pack* for every change that an auditor can verify offline.
See [Trust layer](#trust-layer).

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
CODEFORGE_LLM_PROVIDER=ollama_cloud CODEFORGE_LLM_MODEL=gpt-oss:120b CODEFORGE_OLLAMA_API_KEY=... codeforge-server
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
agent.recall("how do we deploy?")                    # one hit per document
agent.recall_chunks("how do we deploy?")             # passages + retrieval provenance
agent.ingest_docs("~/company-docs", scope="org")     # Markdown/RST/TXT/PDF folders
agent.ingest_docs("~/repo", scope="org", include_code=True)   # + source files
agent.sync_docs("confluence", scope="org")           # or "notion" — upserts by page id
agent.retrieval_config()                             # what's actually running
agent.reindex_knowledge("org")                       # after a chunker/model change

# trust layer (see "Trust layer" below)
agent.impact(repo["id"], ["src/payments/processor.py"])   # blast radius, no model call
agent.convene_jury(wf["id"], jurors="anthropic:claude-sonnet-5, openai:gpt-4.1")
pack = agent.evidence(wf["id"])                        # signed, ledgered evidence pack
agent.verify_evidence(pack)["valid"]
agent.run_canary(repo["id"], canaries=8, controls=4)  # score each reviewer on YOUR code

# prompt library (versioned {{variable}} templates)
p = agent.save_prompt("Explainer", "Explain {{topic}} to a new engineer.")
agent.run_prompt(p["id"], {"topic": "the event bus"})  # render + live LLM test
```

`CodingAgentClient` mirrors the same surface over HTTP, so switching from in-process to a
remote CodeForge server is a one-line change. A TypeScript client with the same shape lives
in [`sdk-ts/`](sdk-ts/).

### Trust layer

A coding agent is only as useful as the confidence of the person approving its work. The
**Trust Center** (sidebar → Trust) and every code change's gate view answer the four
questions a careful approver asks — and leave a record someone outside the room can check.
Design and trade-offs: [ADR 0012](docs/adr/0012-trust-layer.md).

| Question | Feature | How |
|---|---|---|
| What can this change break? | **Blast radius** | Reverse walk of the code graph from the changed files/functions: dependents by hop, covering tests, centrality, churn, owners, a 0–100 risk score *with its reasons*. Recorded at the plan and diff gates; given to the reviewer. Milliseconds, no model call. Try it before writing code: Trust → Blast radius. |
| Would another model agree? | **Review jury** | The same diff reviewed by several models (`jury_jurors`, e.g. `anthropic:claude-sonnet-5, openai:gpt-4.1, ollama:qwen3-coder`). Findings merged with agreement levels; a serious finding only one juror raises is flagged **disputed**, never averaged away. |
| Does the reviewer catch real bugs — in our code? | **Reviewer canary** | Plants realistic bugs (boundary off by one, inverted condition, deleted guard, swapped arguments, swallowed exception, missing `await`, …) in the repo's own functions, hidden inside behaviour-preserving refactors, plus clean controls. Each model gets a catch rate, a false-alarm rate (Wilson intervals) and a trust score. Nothing is written to the repo. |
| Can we prove what happened? | **Evidence packs** | Request, plan, diff hash, validation, review, jury, blast radius, the model behind each step, and who approved each gate (people vs automation) — Ed25519-signed and appended to a hash-chained ledger when a change ends or opens its PR. |

Configure the jury and the **risk-adaptive gate policy** under Trust → Jury & gates (admin).
With the policy on, a change at or above the risk threshold needs a jury verdict on its exact
diff (overriding one that asked for changes needs a written reason), an approver with the
configured role who is not the plan's approver, and cannot be auto-approved by a flow.

Every PR CodeForge opens carries a **Trust report** section (blast radius, jury, approvals,
models, evidence hashes). Anyone can verify a pack offline, without an account:

```bash
curl -s http://127.0.0.1:8100/api/evidence/public-key          # publish this
codeforge evidence verify pack.json --key <public_key>         # stdlib only, no server
```

Try it offline: `mock:strict` is a reviewer persona that objects to everything, so a jury
of `mock:mock, mock:strict` splits and a canary shows both ways a reviewer can be useless.

### Accurate retrieval (RAG)

The defaults boot with no keys and no network, which means the default embedder is a
256-dimension feature-hashing model — it matches shared *tokens*, not shared *meaning*.
For a real corpus, turn on the accurate stack.

**From the UI:** Settings → **Embeddings (RAG)** and **Retrieval & reranking**. Both cards
show a *Live* banner reporting what the server actually built, which can differ from what
is saved (every layer degrades silently by design). Embeddings has a **Test** button
because embedding backends only change on restart — a bad key should be caught before
committing to one. **Reindex knowledge** is on the retrieval card.

**Or via environment:**

```bash
pip install -e ".[rag]"                          # sqlite-vec + tiktoken

export CODEFORGE_VECTOR_BACKEND=sqlite-hybrid    # sqlite-vec ANN + FTS5 BM25, RRF-fused
export CODEFORGE_RERANK_PROVIDER=llm             # reranks top-50 → top-8 (1 LLM call/search)
export CODEFORGE_RERANK_MODEL=claude-haiku-4-5   # optional: a small model is ideal here

# best option if you already run Ollama — free, offline, unmetered, no key
ollama pull nomic-embed-text
export CODEFORGE_EMBEDDING_PROVIDER=ollama
export CODEFORGE_EMBEDDING_MODEL=nomic-embed-text

# or a hosted free tier (no local model, but throttled)
export CODEFORGE_EMBEDDING_PROVIDER=gemini
export CODEFORGE_GEMINI_API_KEY=...              # https://aistudio.google.com/apikey

# or paid — fastest ingest
export CODEFORGE_EMBEDDING_PROVIDER=openai
export CODEFORGE_EMBEDDING_MODEL=text-embedding-3-large
export CODEFORGE_OPENAI_API_KEY=sk-...
```

Embedding providers, sized against this repository's ~4.3M-token corpus:

| provider | model | dim | context | cost | notes |
|---|---|---|---|---|---|
| `ollama` | `nomic-embed-text` | 768 | 8k | **free** | Local, unmetered, nothing leaves the machine. 274 MB, runs on CPU. |
| `ollama` | `bge-m3` | 1024 | 8k | **free** | Local. Strongest open multilingual/hybrid retrieval. |
| `ollama` | `mxbai-embed-large` | 1024 | **512** | free | Strong scores, but the window is smaller than the default chunk — lower `chunk_target_tokens` to ~400. |
| `gemini` | `gemini-embedding-001` | 3072 | 2k | free tier | Tops MTEB, but ~27k tok/min → **~2.7 h** for this corpus. |
| `openai` | `text-embedding-3-large` | 3072 | 8k | $0.56 | ~5 min. |
| `openai` | `text-embedding-3-small` | 1536 | 8k | $0.09 | ~5 min. |
| `local` | `local-hash-256` | 256 | — | free | Lexical only — cannot match a paraphrase. Tests/demos. |

**Ollama is the recommended free option.** Unlike Gemini's free tier it has no quota to
pace against, so a large ingest is bounded by your hardware rather than by a rate limit,
and the corpus never leaves the machine — which matters when it is somebody's source code.

Two model-specific details CodeForge handles for you, both silent when got wrong:

- **Task prefixes.** `nomic-embed-text` is *trained* to receive `search_document: ` on
  corpus text and `search_query: ` on queries; E5-style models want `passage: `/`query: `.
  Omitting them measurably degrades retrieval with no error. Routed automatically via
  `embed_query`, as is Gemini's equivalent `taskType`.
- **Context windows vary 16×** across these models. Inputs are truncated locally to the
  real window, so the loss is bounded and visible rather than applied silently server-side,
  and the settings UI warns when a model's window is narrower than your chunk size.

What each layer does, and why:

| Layer | Setting | Why it matters |
|---|---|---|
| Structure-aware chunking | `chunk_target_tokens=512`, `chunk_overlap_tokens=64` | Token-budgeted, heading-aware, code fences and tables never split. Every chunk carries a title + section breadcrumb prefix so BM25 and the embedding both see its context. |
| Real embeddings | `embedding_provider=ollama\|gemini\|openai` | The local hash embedder cannot match a paraphrase. Batched, retried, rate-limited where needed, and cached by content hash so re-ingests are near-free. |
| Hybrid search | `vector_backend=sqlite-hybrid` | Dense retrieval can't match exact identifiers; BM25 can't match paraphrases. RRF fuses their *ranks* (scale-free — no calibration to drift). Both indexes live in the same SQLite file: no server. |
| Reranking | `rerank_provider=llm` | Reads query and chunk together, so it can tell "mentions the right words" from "answers the question". Retrieve 50, keep 8. |

Note on `embedding_dim`: leave it at `0` (the model's native size) unless you specifically
want Matryoshka truncation. It is not `256` by default on purpose — a concrete number there
is indistinguishable from a user requesting it, so a stale value would silently truncate a
3072-dimension model to an eighth of its size with no error anywhere.

Every layer degrades rather than fails: no `sqlite-vec` → exact brute-force scan, no FTS5 →
dense-only, mock LLM → no reranking. Check what actually ran with
`agent.retrieval_config()` or `GET /api/knowledge/retrieval` — silent degradation is good
for uptime and bad for debugging, so it is always reported.

Chunking changes affect only newly ingested documents. After changing the chunker or the
embedding model, run `agent.reindex_knowledge()` / `POST /api/knowledge/reindex`.

#### Knowledge sources: websites, Google Drive, local folders

A **source** is material CodeForge keeps indexed, as opposed to a document you import
once. It gets a background job with live progress, pause/cancel, an incremental re-sync
that costs only what actually changed, and — for the two pull-based kinds — removal of
files that have been deleted at the source. Add one in **Knowledge → Add source**, or
`POST /knowledge`. See ADR 0011.

| kind | what it indexes | re-sync cost |
|---|---|---|
| `website` | a site crawled from a root URL, following links | pages whose content hash moved |
| `google_drive` | a Drive folder tree, walked recursively | files whose `modifiedTime` moved |
| `local_folder` | a directory on the server, walked recursively | files whose mtime **and** bytes moved |

**Google Drive.** Access tokens expire in an hour, so a source configured with a bare
token cannot outlive its own expiry mid-sync. Configure the refresh-token trio instead —
CodeForge mints access tokens from it for as long as the sync runs:

```bash
export CODEFORGE_GOOGLE_DRIVE_CLIENT_ID=...          # OAuth client (Desktop app is fine)
export CODEFORGE_GOOGLE_DRIVE_CLIENT_SECRET=...
export CODEFORGE_GOOGLE_DRIVE_REFRESH_TOKEN=...      # scope: drive.readonly
```

To get the refresh token: create an OAuth client in the Google Cloud console, enable the
Drive API, then run any standard consent flow (`gcloud`, `oauth2l`, or Google's OAuth
Playground with *Use your own credentials*) requesting
`https://www.googleapis.com/auth/drive.readonly` with **offline** access. The refresh
token is the long-lived half of what comes back. All three fields are also editable in
**Settings → Connectors**; the secret and the refresh token are write-only there.

Native Google Docs are exported as Markdown (headings survive, so section-level retrieval
works); PDF and Office files are downloaded and extracted; Sheets, Slides and Forms are
**skipped, not failed** — flattening a spreadsheet into prose is a different problem.

**Local folders are default-deny.** No directory can be indexed until you name it:

```bash
export CODEFORGE_KNOWLEDGE_LOCAL_ROOTS=/srv/handbook:/srv/policies   # os.pathsep-separated
```

This applies to `POST /api/knowledge/ingest-folder` as well as to `local_folder` sources.
It is empty by default because indexing a folder copies its text into a knowledge scope
that anyone who can reach that scope can read back — including through a shared chat link
— so `~/.ssh` or `~/.aws` behind an `operator` token would be a credential-read
primitive. Paths are compared after `resolve()`, so `..` and symlinks cannot escape a
root, and the walk does not follow symlinks.

> **Retrieval is not permission-aware.** Anything indexed is visible to everyone who can
> read its scope. Google Drive's own sharing rules do not survive ingestion, and a shared
> chat link is unauthenticated by design. Choose the scope (`personal` / `team` / `org`)
> as the access boundary, and do not index a Drive folder into `org` that not everyone
> should read.

> **Nothing schedules a sync.** A pass runs when something asks for one — the *Sync
> Again* button, `POST /knowledge/sync`, or your own cron. There is no poller and no Drive
> webhook, so a source card reading *ready* means "the last pass finished", not "this is
> current as of now".

#### Upgrading an existing index (no re-embedding)

Adding the keyword leg to an index you already have costs nothing: `embeddings.text`
already holds the indexed text for every chunk, so the BM25 index is built from what is on
disk, and the ANN index from the vectors you already paid for. No API calls, no spend, and
your existing vectors keep working unchanged.

```bash
pip install -e ".[rag]"
python scripts/enable_hybrid.py --dry-run    # report what would change
python scripts/enable_hybrid.py             # flip the backend + backfill both indexes
```

On a 42,607-chunk index this takes well under a minute. That gets you most of the accuracy
gain immediately; switching to a real embedding model (which *does* require a reindex) can
wait until it is convenient.

#### Deploying

`docs/DEPLOY-FREE-CLOUD.md` covers hosting on a free tier, and
`scripts/deploy_free.sh` automates it:

```bash
./scripts/deploy_free.sh check              # what's installed, what this will do
./scripts/deploy_free.sh secrets            # generate the credentials block
./scripts/deploy_free.sh vm user@host       # persistent — any VM (Oracle Always Free)
./scripts/deploy_free.sh render             # ephemeral demo — writes render.yaml
./scripts/deploy_free.sh hfspace ./space    # ephemeral demo — writes a HF Space
```

Two things decide the shape of a CodeForge deployment, and both bite late:

- **All state is SQLite under `data_dir`.** A free tier with an ephemeral
  filesystem (Render, HF Spaces) loses the whole knowledge base on every
  restart. Only a platform with a real disk — a VM — keeps it.
- **The API is open when no credentials are configured.** That is right for
  local development and unsafe on a public URL, so `deploy/entrypoint.sh`
  refuses to start a container without `CODEFORGE_AUTH_TOKEN`, an existing API
  key, or an explicit `CODEFORGE_ALLOW_OPEN=1`.

#### Credentials

Runtime settings edited in the UI persist to `<data_dir>/settings.overrides.json`.
Credentials do **not** go in it — they live in `<data_dir>/secrets.json`, created `0600`,
and are read with environment variables taking precedence:

```bash
export CODEFORGE_OPENAI_API_KEY=sk-...    # wins over the stored file; nothing on disk
```

Upgrading relocates any credentials already sitting in the plaintext overrides file on the
first load and logs which ones moved. **Rotate anything that was stored that way** — the
file was previously written at the default umask, so anything that read, copied or backed
it up has seen them.

The macOS keychain is deliberately not used: `security add-generic-password` takes the
value as a command-line argument, visible in `ps` to every process on the machine for the
duration of the call. To use it anyway, export the value as an env var from a login script
and the precedence above picks it up.

#### Ingesting a curriculum

`scripts/ingest_curriculum.py` ingests the
[AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch)
repository — 503 lessons across 20 phases. It clones the repo (the website is
client-rendered, so its HTML contains navigation and an empty table, not the lessons),
then indexes each lesson's narrative, reference code, notebooks, prompt artifacts and
quizzes, attaching phase/lesson/type/language metadata to every chunk so
"the Rust tokenizer code in phase 10" is a findable query.

```bash
python scripts/ingest_curriculum.py --dry-run     # chunk/token counts + cost estimate
python scripts/ingest_curriculum.py               # ~2,100 docs → ~10,700 chunks
python scripts/eval_retrieval.py --scope org      # measure it
```

`scripts/eval_retrieval.py` builds its gold set from the ingested quiz questions — each
question's correct source lesson is known, so recall@k is measurable without hand
labelling — and compares strategies head to head. On the full curriculum with the *local*
embedder (dense at its weakest):

```
strategy          R@3      R@5      R@10     R@20     MRR    fail
dense             0.242    0.325    0.450    0.500    0.198  0.500
hybrid            0.600    0.692    0.858    0.925    0.390  0.075
```

See [ADR 0010](docs/adr/0010-accurate-rag-retrieval.md) for the full rationale and
trade-offs.

### Demo: PDFs in, cited answers out

```bash
python scripts/demo_pdf_rag.py --pdf-dir ~/some-pdfs      # or omit for sample PDFs
```

Indexes a folder of PDFs through the real pipeline and answers questions from
them, printing the retrieval stack it used, the cited passage behind every
claim, and a quote re-verified against the stored text — plus one question the
documents do not cover, which comes back as *not in the knowledge base* rather
than as an invention. `--report FILE` writes the transcript as Markdown.
Run-book for showing this to someone: [`docs/DEMO-PDF-RAG.md`](docs/DEMO-PDF-RAG.md).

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
├── parsing/          # language parsers → nodes/edges: Python, JS/TS, Java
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
├── trust/            # blast radius, review jury, reviewer canary, evidence packs,
│                     # risk-adaptive gates — ADR 0012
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
| `CODEFORGE_LLM_PROVIDER` | `mock` | `anthropic` \| `openai` \| `gemini` \| `ollama` \| `ollama_cloud` \| `codex` \| `bridge` \| `mock` |
| `CODEFORGE_LLM_MODEL` | `claude-sonnet-5` | model id for the provider |
| `CODEFORGE_OLLAMA_API_KEY` | *(empty)* | required for the remote `ollama_cloud` provider |
| `CODEFORGE_BRIDGE_URL` | `http://localhost:3999` | VS Code Claude Bridge endpoint (`bridge` provider) |
| `CODEFORGE_EMBEDDING_PROVIDER` | `local` | `local` (offline hash) \| `openai` |
| `CODEFORGE_TEST_COMMAND` | *(empty)* | e.g. `pytest -q`; run at the validation step |
| `CODEFORGE_LINT_COMMAND` | *(empty)* | e.g. `ruff check .` |
| `CODEFORGE_SYNC_INTERVAL_MINUTES` | `0` | scheduled incremental re-index (0 = off) |
| `CODEFORGE_GITHUB_TOKEN` | *(empty)* | enables PR creation + issue lookup |
| `CODEFORGE_AUTH_TOKEN` | *(empty)* | if set, API requires `Authorization: Bearer …` |
| `CODEFORGE_WEBHOOK_SECRET` | *(empty)* | HMAC verification for `/webhooks/github` |
| `CODEFORGE_JURY_JURORS` | *(empty)* | review jury, `provider:model[=label]` comma-separated (empty = platform model) |
| `CODEFORGE_JURY_AUTO` | `false` | convene the jury automatically at every diff gate |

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
- `GET  /api/events`, `/api/events/stream` (NDJSON push), `/api/logs`, `/api/metrics`, `/metrics` (Prometheus)
- `POST /api/repos/{id}/impact` · `GET /api/workflows/{id}/impact` → blast radius
- `POST|GET /api/workflows/{id}/jury` → review jury; `PUT /api/settings/trust`
- `GET  /api/workflows/{id}/evidence[?format=html]`, `POST /api/evidence/verify`, `/api/evidence/ledger`, `/api/evidence/public-key`
- `POST /api/trust/canary` (+ `/preview`, `/leaderboard`, `/{run_id}`) → reviewer canary
- `GET  /api/workflows/{id}/gate-check`, `PUT /api/policies/gates` → risk-adaptive gates; `GET /api/trust/overview`
- `POST /webhooks/github` → auto-triggers incremental re-index on push

## Tests

```bash
pip install -e ".[dev]"
pytest -q          # offline; mock LLM drives the full workflow end-to-end
```

## License

MIT
