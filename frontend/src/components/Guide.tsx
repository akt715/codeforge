/* In-product guide: concept docs, connector setup, keyboard shortcuts, and
   troubleshooting rendered inside the app (item 12 — documentation should
   feel like part of the product, not generated files). Content is embedded
   markdown; section nav on the left. */

import { useState } from "react";
import Markdown from "./Markdown";

const SECTIONS: { id: string; title: string; body: string }[] = [
  {
    id: "overview", title: "How CodeForge works",
    body: `
CodeForge turns a repository into something agents can reason about, then
lets you automate engineering work over it.

\`\`\`mermaid
flowchart LR
  R[Repository] --> I[Ingest & index]
  I --> G[Code graph + embeddings]
  G --> C[Agent Chat]
  G --> F[Workflows]
  F --> W[Coding workflow<br/>plan → diff → PR]
  X[Connectors<br/>GitHub · Jira · Slack …] --> C
  X --> F
\`\`\`

1. **Ingest** — register a repo (URL or local path). CodeForge parses it into
   a knowledge graph (functions, classes, imports, calls) plus semantic
   embeddings. Incremental sync keeps it current.
2. **Ask** — Agent Chat answers questions grounded in the indexed code and
   can use every configured connector (list GitHub issues, fetch Jira
   tickets, search Confluence) without extra setup.
3. **Automate** — the Workflow Studio composes shapes (agents, connectors,
   approvals, conditions) into runnable flows. The coding workflow itself is
   a state machine with human gates: plan approval → diff approval → PR.
`,
  },
  {
    id: "workflows", title: "Workflows",
    body: `
**Shapes** are the units of a workflow. Five families:

- **Flow control** — start, end, approval (pauses for a human), condition
  (branch on \`when\` edge labels), transform, delay.
- **Agents** — specialist reviewers (architect, security, reviewer, docs…)
  that investigate the attached repository with real tools (code search,
  file reads, graph traversal) before reporting a verdict flows can branch
  on.
- **Code** — semantic code search, and the full coding workflow
  (plan → generate → validate → PR) as one shape.
- **Connectors** — tickets in/out, CI trigger + wait, GitHub reads,
  notifications, webhooks.
- **Knowledge** — search/save the knowledge base, run prompt-library
  templates, gather merged context.

**Templating**: any config field can reference earlier outputs with
\`{{node.path}}\` — e.g. \`{{start.repo_id}}\`, \`{{scan.context}}\`,
\`{{review.verdict}}\`.

**Repository fallback**: shapes that need a repo use, in order: their own
Repository field → the \`repo_id\` run input → the first repo in the flow's
Context section. Set it once, not on every shape.

**Long runs**: connector/agent/code shapes accept \`retries\` +
\`retry delay\` (Advanced section) so a transient failure re-attempts
instead of failing the run. Runs can be paused at the next shape boundary
and resumed later — including across server restarts. A failed run resumes
from the failed shape, keeping every completed step.
`,
  },
  {
    id: "agents", title: "Agents",
    body: `
Two kinds of agent work:

- **The coding workflow** plans, edits, validates, and raises PRs — with
  human approval gates on the plan, the diff, and the PR. This is the
  "hands on keyboard" agent.
- **Specialists** (Agents page) are role-scoped reviewers: Architect,
  Security, Performance, Code Reviewer, Documentation, DevOps, Data,
  Database, Cloud, Release, plus the Test Engineer which detects, runs, and
  generates test suites in an isolated workspace.

Each specialist has investigation tools matched to its job — code search
and file reads for all of them, code-graph traversal for the
structure-focused roles, knowledge-base search for the ops/docs roles. A
subject outside a specialist's domain returns \`out_of_domain\` instead of
a made-up assessment.

Per-agent configuration lives on the Agents page: provider/model override,
token budget, extra focus areas, enable/disable. Blank fields inherit the
platform default, so provider switching needs zero per-agent changes.
`,
  },
  {
    id: "connectors", title: "Connector setup",
    body: `
Configure connectors on the **Connectors** page (or via \`CODEFORGE_*\`
environment variables). Secrets are write-only — the API reports presence,
never values. Use **Test** on any configured connector for a live
credential + reachability check.

| Service | What you need |
|---|---|
| GitHub | a fine-grained PAT with repo read (and PR write for workflows) |
| GitLab | a personal access token (\`read_api\` / \`api\`) |
| Jira | base URL + account email + API token (id.atlassian.com) |
| Linear | an API key (Settings → Security & access) |
| Azure Boards | org URL + project + PAT with work-item scope |
| Jenkins | base URL + user + API token |
| Confluence | base URL + email + API token; optional space key |
| Notion | an internal integration token, pages shared with it |
| Slack / Teams / Google Chat | an incoming-webhook URL |
| Email | SMTP host/port/credentials + from/to |

Once configured, a connector is immediately usable **everywhere**: flow
shapes, Agent Chat tools, and approval notifications. Org policies (Admin →
Policies) can disable any connector platform-wide.
`,
  },
  {
    id: "shortcuts", title: "Keyboard shortcuts",
    body: `
In the **Workflow Studio designer**:

| Keys | Action |
|---|---|
| ⌘K | command palette |
| ⌘S | save flow |
| ⌘D | duplicate selection |
| ⌘C / ⌘V | copy / paste shapes |
| ⌫ | delete selection |
| arrows | nudge selected shapes |
| ⌘Z / ⇧⌘Z | undo / redo |
| space + drag, middle-drag | pan canvas |
| ctrl/⌘ + scroll, pinch | zoom at cursor |
| esc | cancel connect / clear selection |

Canvas: drag from a shape's port to connect; drag on empty space for
marquee multi-select; right-click an edge for its \`when\` label.
`,
  },
  {
    id: "troubleshooting", title: "Troubleshooting",
    body: `
**"LLM call failed" / empty replies** — run Test connection in Settings.
For the bridge provider the local bridge service must be running and signed
in; for API providers check the key; for Ollama check \`ollama serve\` is
up and the model is pulled.

**Repo indexed but chat knows nothing** — check the repo card on the
Dashboard shows nodes/embeddings > 0; re-run Sync after large changes. For
local repos, uncommitted files are indexed from the working tree; for URL
repos, only pushed commits are visible.

**Flow stuck "running"** — open the run monitor: a shape may be waiting on
CI (\`ci_wait\`) or a child coding workflow's approval gate (banner at the
top). Pause/Cancel are always available; a run that failed resumes from the
failed shape.

**Connector shows configured but flows error** — org policy may disable it
(Admin → Policies), or the credential lacks a scope. The Connectors page
Test button pinpoints auth vs reachability.

**Where is my data?** — everything lives under the server's \`data/\`
directory (SQLite by default): graph, vectors, runs, knowledge, audit log.
Deleting a repo removes its index, never your source code.
`,
  },
];

export default function Guide() {
  const [active, setActive] = useState(SECTIONS[0].id);
  const section = SECTIONS.find((s) => s.id === active) ?? SECTIONS[0];

  return (
    <div>
      <h1>Guide</h1>
      <div className="row" style={{ alignItems: "flex-start", gap: 16 }}>
        <div className="card" style={{ minWidth: 200, position: "sticky", top: 12 }}>
          {SECTIONS.map((s) => (
            <div key={s.id}
              className={`nav-item ${active === s.id ? "active" : ""}`}
              style={{ padding: "7px 10px" }}
              onClick={() => setActive(s.id)}>
              {s.title}
            </div>
          ))}
        </div>
        <div className="card" style={{ flex: 1, minWidth: 0 }}>
          <Markdown>{`## ${section.title}\n${section.body}`}</Markdown>
        </div>
      </div>
    </div>
  );
}
