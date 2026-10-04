import { useEffect, useMemo, useRef, useState } from "react";
import { AgentInfo, api, BusEvent, Connector, ContextConfig, ContextSource, FlowDef,
  FlowEdge, FlowNode, FlowRun, FlowSchedule, FlowTemplate, NodeType, NodeTypeField,
  Prompt, Repo, ResolveResult, RunTrace, Workflow } from "../api";
import FlowCanvas, { CanvasHandle, NodeMeta } from "./FlowCanvas";
import { CommandPalette, ContextMenu, EmptyState, Icon, MenuItem, Modal,
  PaletteAction, promptDialog, Skeleton, toast, useClaimCmdK, useLocalStorage, confirmDialog } from "./ui";
import { useLiveEvents, useLiveRefresh } from "../live";
import WorkflowDetail, { WF_STATE_BADGE } from "./WorkflowDetail";

/* Workflow Studio: flow list + template gallery, a zoomable drag-and-drop
   designer (undo/redo, multi-select, command palette, smart paste), a live
   run monitor with approval gates, and the code change console. All business
   logic lives server-side. */

export type StudioView = { kind: "list" } | { kind: "edit"; flowId: string }
  | { kind: "run"; runId: string } | { kind: "workflow"; workflowId: string };
type View = StudioView;

const CATEGORY_ORDER = ["flow", "agent", "code", "knowledge", "connector"];

const CATEGORY_ICONS: Record<string, string> = {
  flow: "zap", agent: "cpu", code: "code", knowledge: "book", connector: "link",
};
const TYPE_ICONS: Record<string, string> = {
  start: "play", end: "flag", approval: "user-check", condition: "git-branch",
  transform: "terminal", delay: "clock", ticket_fetch: "tag", ticket_comment: "message",
  github_issues: "github", github_issue_fetch: "github", fetch_resource: "github",
  notify: "bell",
  webhook: "globe", context_gather: "layout", kb_search: "search", kb_save: "bookmark",
  prompt: "terminal", code_search: "search", coding_workflow: "code",
  ticket_update: "tag", ticket_transition: "tag", ci_trigger: "zap",
  ci_wait: "clock", "agent.test": "check",
};

const statusBadge: Record<string, string> = {
  completed: "green", running: "blue", waiting_approval: "yellow",
  paused: "yellow", failed: "red", rejected: "red", cancelled: "",
};

const JSON_FIELDS = new Set(["sources", "variables", "payload", "fields", "inputs"]);

/* A field hidden by its show_when condition (e.g. ticket_update's Comment
   when the action is "change_status") is neither rendered nor validated. */
function fieldVisible(f: NodeTypeField, node: FlowNode): boolean {
  return Object.entries(f.show_when ?? {}).every(
    ([k, v]) => String(node.config[k] ?? "") === String(v));
}

function metaFor(nodeTypes: NodeType[]): (type: string) => NodeMeta {
  return (type) => {
    const t = nodeTypes.find((x) => x.type === type);
    return { icon: TYPE_ICONS[type] ?? CATEGORY_ICONS[t?.category ?? ""] ?? "box",
             title: t?.title ?? type };
  };
}

export default function Flows({ onNavigate, initial, onViewChange }: {
  onNavigate?: (page: string) => void;
  // Deep-link from the URL, Chat or Inbox: App passes a fresh object per
  // navigation, so the identity-keyed effect re-fires even for the same
  // target twice.
  initial?: StudioView | null;
  // Reports in-studio navigation (list → designer → run monitor) so App can
  // put it in the URL: refresh-safe, back-button-able, linkable.
  onViewChange?: (view: StudioView) => void;
}) {
  const [view, setView] = useState<View>(initial ?? { kind: "list" });
  const [nodeTypes, setNodeTypes] = useState<NodeType[]>([]);

  useEffect(() => { if (initial) setView(initial); }, [initial]);
  const go = (next: View) => { setView(next); onViewChange?.(next); };
  useEffect(() => {
    api.get<NodeType[]>("/api/flows/node-types").then(setNodeTypes).catch(() => {});
  }, []);

  if (view.kind === "edit")
    return <Designer flowId={view.flowId} nodeTypes={nodeTypes} onNavigate={onNavigate}
      onBack={() => go({ kind: "list" })}
      onRun={(runId) => go({ kind: "run", runId })} />;
  if (view.kind === "run")
    return <RunMonitor runId={view.runId} nodeTypes={nodeTypes}
      onBack={() => go({ kind: "list" })}
      onRun={(runId) => go({ kind: "run", runId })} />;
  if (view.kind === "workflow")
    return (
      <div>
        <div className="row" style={{ marginBottom: 10 }}>
          <button onClick={() => go({ kind: "list" })}>
            <Icon name="arrow-left" /> Back</button>
          <h1 style={{ margin: 0 }}>Code change</h1>
        </div>
        <WorkflowDetail workflowId={view.workflowId}
          onRestarted={(id) => go({ kind: "workflow", workflowId: id })} />
      </div>
    );
  return <FlowList onEdit={(id) => go({ kind: "edit", flowId: id })}
    onRun={(runId) => go({ kind: "run", runId })}
    onWorkflow={(id) => go({ kind: "workflow", workflowId: id })} />;
}

/* ================= list + templates + runs ================= */

function FlowList({ onEdit, onRun, onWorkflow }: {
  onEdit: (flowId: string) => void; onRun: (runId: string) => void;
  onWorkflow: (workflowId: string) => void;
}) {
  const [flows, setFlows] = useState<FlowDef[]>([]);
  const [templates, setTemplates] = useState<FlowTemplate[]>([]);
  const [runs, setRuns] = useState<FlowRun[]>([]);
  const [workflows, setWorkflows] = useState<Workflow[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [query, setQuery] = useState("");

  const refresh = () => {
    api.get<FlowDef[]>("/api/flows").then((f) => { setFlows(f); setLoaded(true); })
      .catch(() => setLoaded(true));
    api.get<FlowRun[]>("/api/flow-runs").then(setRuns).catch(() => {});
    // summary rows: this list renders goal + state only, and the full view
    // shipped every workflow's diff on every tick
    api.get<Workflow[]>("/api/workflows?view=summary").then(setWorkflows).catch(() => {});
  };
  useEffect(() => {
    api.get<FlowTemplate[]>("/api/flows/library").then(setTemplates).catch(() => {});
  }, []);
  // run/state changes are pushed; the 3 s poll survives only as the fallback
  useLiveRefresh(refresh, { topics: ["flow.", "workflow."], fallbackMs: 3000,
    safetyMs: 30000, filter: (e) => e.topic !== "workflow.progress" });

  const install = async (tid: string) => {
    try {
      const flow = await api.post<FlowDef>(`/api/flows/library/${tid}/install`);
      toast("Template installed — it's yours to edit now.", "success");
      onEdit(flow.id);
    } catch (e) { toast(e, "error"); }
  };

  const create = async () => {
    try {
      const flow = await api.post<FlowDef>("/api/flows", {
        name: "New workflow",
        nodes: [{ id: "start", type: "start", label: "Start", x: 80, y: 220, config: {} },
                { id: "end", type: "end", label: "End", x: 520, y: 220, config: {} }],
        edges: [{ source: "start", target: "end" }],
      });
      onEdit(flow.id);
    } catch (e) { toast(e, "error"); }
  };

  const remove = async (f: FlowDef) => {
    if (!await confirmDialog(`Delete workflow "${f.name}" and its history?`)) return;
    try { await api.del(`/api/flows/${f.id}`); toast(`Deleted "${f.name}"`); refresh(); }
    catch (e) { toast(e, "error"); }
  };

  const q = query.trim().toLowerCase();
  const shownFlows = flows.filter((f) => !q || f.name.toLowerCase().includes(q)
    || (f.description ?? "").toLowerCase().includes(q));
  const shownTemplates = templates.filter((t) => !q || t.name.toLowerCase().includes(q)
    || t.description.toLowerCase().includes(q));

  return (
    <div>
      <div className="row spread">
        <h1 style={{ margin: 0 }}>Workflow Studio</h1>
        <div className="row">
          <div className="search-box">
            <Icon name="search" size={13} />
            <input placeholder="Search workflows…" value={query}
              onChange={(e) => setQuery(e.target.value)} />
          </div>
          <button className="primary" onClick={create}>
            <Icon name="plus" /> New workflow</button>
        </div>
      </div>

      {!loaded && (
        <div className="grid cols3" style={{ marginTop: 16 }}>
          {[0, 1, 2].map((i) => (
            <div key={i} className="card">
              <Skeleton h={16} w="60%" /><Skeleton h={12} style={{ margin: "10px 0" }} />
              <Skeleton h={28} w={120} />
            </div>
          ))}
        </div>
      )}

      {loaded && flows.length === 0 && !q && (
        <EmptyState icon="git-branch" title="No workflows yet"
          actions={<>
            <button className="primary" onClick={create}><Icon name="plus" /> New workflow</button>
          </>}>
          Build automations visually — fetch a ticket, gather context, run the
          coding engine, notify the team. Start from scratch or install a
          template below.
        </EmptyState>
      )}

      {shownFlows.length > 0 && <>
        <h2>Your workflows</h2>
        <div className="grid cols3">
          {shownFlows.map((f) => (
            <div key={f.id} className="card hoverable" onClick={() => onEdit(f.id)}>
              <div className="row spread">
                <span className="row" style={{ gap: 8 }}>
                  <span className="tile-icon"><Icon name="git-branch" /></span>
                  <strong>{f.name}</strong>
                </span>
                <span className="badge blue">v{f.version}</span>
              </div>
              <div className="small muted" style={{ margin: "8px 0" }}>
                {f.description || `${f.node_count} node(s)`}
              </div>
              <div className="row spread">
                <span className="small muted">{f.node_count} nodes</span>
                <button className="ghost danger" title="delete"
                  onClick={(e) => { e.stopPropagation(); remove(f); }}>
                  <Icon name="trash" /></button>
              </div>
            </div>
          ))}
        </div>
      </>}

      {shownTemplates.length > 0 && <>
        <h2>Template library</h2>
        <div className="grid cols3">
          {shownTemplates.map((t) => (
            <div key={t.id} className="card">
              <div className="row" style={{ gap: 8 }}>
                <span className="tile-icon alt"><Icon name="zap" /></span>
                <strong>{t.name}</strong>
              </div>
              <div className="small muted" style={{ margin: "8px 0" }}>{t.description}</div>
              <div className="row spread">
                <span className="small muted">
                  inputs: {t.inputs.join(", ") || "none"} · {t.node_count} nodes
                </span>
                <button onClick={() => install(t.id)}><Icon name="plus" /> Install</button>
              </div>
            </div>
          ))}
        </div>
      </>}

      {runs.length > 0 && <>
        <h2>Recent runs</h2>
        {runs.map((r) => (
          <div key={r.id} className="card hoverable" onClick={() => onRun(r.id)}>
            <div className="row spread">
              <span><strong>{r.flow_name}</strong>
                <span className="small muted"> v{r.flow_version} · {r.id}</span></span>
              <span className="row">
                <span className="small muted">{r.nodes_done}/{r.nodes_total} nodes</span>
                <span className={`badge ${statusBadge[r.status] ?? ""}`}>{r.status}</span>
                {["failed", "paused"].includes(r.status) && (
                  <button className="ghost"
                    title={r.status === "paused" ? "resume the paused run"
                                                 : "resume from the failed step"}
                    onClick={async (e) => {
                      e.stopPropagation();
                      try {
                        await api.post(`/api/flow-runs/${r.id}/resume`);
                        toast("Run resumed", "success");
                        onRun(r.id);
                      } catch (err) { toast(err, "error"); }
                    }}><Icon name="play" /></button>
                )}
                {["completed", "failed", "rejected", "cancelled"].includes(r.status) && (
                  <button className="ghost" title="restart with the same inputs"
                    onClick={async (e) => {
                      e.stopPropagation();
                      try {
                        const nr = await api.post<FlowRun>(`/api/flows/${r.flow_id}/run`,
                          { inputs: r.inputs ?? {} });
                        toast("Run restarted", "success");
                        onRun(nr.id);
                      } catch (err) { toast(err, "error"); }
                    }}><Icon name="redo" /></button>
                )}
              </span>
            </div>
            {r.error && <div className="small error-text">{r.error}</div>}
          </div>
        ))}
      </>}

      <h2>Code changes</h2>
      <NewCodeChange onCreated={(id) => { refresh(); onWorkflow(id); }} />
      {workflows.map((w) => (
        <div key={w.id} className="card hoverable" onClick={() => onWorkflow(w.id)}>
          <div className="row spread">
            <span>{w.goal.slice(0, 90)}
              <span className="small muted"> · {w.id}</span></span>
            <span className={`badge ${WF_STATE_BADGE[w.state] ?? "blue"}`}>{w.state}</span>
          </div>
        </div>
      ))}
      {workflows.length === 0 && <div className="muted small">
        No code changes yet — describe a goal above, or run a flow with a
        Coding workflow node.</div>}
    </div>
  );
}

/* Standalone code change: paste a ticket/issue and go — the goal and
   description are framed automatically from what it fetches. The optional
   text box is only for extra guidance (or the whole ask when there is no
   ticket). */
function NewCodeChange({ onCreated }: { onCreated: (workflowId: string) => void }) {
  const [repos, setRepos] = useState<Repo[]>([]);
  const [configs, setConfigs] = useState<ContextConfig[]>([]);
  const [repoId, setRepoId] = useState("");
  const [ticket, setTicket] = useState("");
  const [instructions, setInstructions] = useState("");
  const [configId, setConfigId] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.get<Repo[]>("/api/repos").then((r) => {
      setRepos(r);
      setRepoId((cur) => cur || (r[0]?.id ?? ""));
    }).catch(() => {});
    api.get<ContextConfig[]>("/api/context-configs").then(setConfigs).catch(() => {});
  }, []);

  const create = async () => {
    setBusy(true);
    try {
      const wf = await api.post<Workflow>("/api/workflows", {
        repo_id: repoId, ticket_key: ticket, instructions,
        context_config_id: configId,
      });
      setTicket(""); setInstructions("");
      toast("Workflow created — planning has started.", "success");
      onCreated(wf.id);
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  return (
    <div className="card">
      <div className="row" style={{ flexWrap: "wrap", alignItems: "flex-end" }}>
        <div className="fcol">
          <label>Repository</label>
          <select value={repoId} onChange={(e) => setRepoId(e.target.value)}>
            {repos.length === 0 && <option value="">no repositories indexed</option>}
            {repos.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
          </select>
        </div>
        <div className="fcol" style={{ flex: 2, minWidth: 240 }}>
          <label>Jira ticket or GitHub issue</label>
          <input placeholder="Paste a link or key — e.g. ABC-123 or github.com/…/issues/42"
            value={ticket} onChange={(e) => setTicket(e.target.value)} />
        </div>
        <div className="fcol" style={{ flex: 2, minWidth: 220 }}>
          <label>Anything extra? <span className="muted">(optional)</span></label>
          <input placeholder="Only if there's no ticket, or to add guidance"
            value={instructions} onChange={(e) => setInstructions(e.target.value)} />
        </div>
        {configs.length > 0 && (
          <div className="fcol">
            <label>Context preset</label>
            <select value={configId} onChange={(e) => setConfigId(e.target.value)}>
              <option value="">none</option>
              {configs.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
          </div>
        )}
        <button className="primary"
          disabled={busy || !repoId || (!ticket.trim() && !instructions.trim())}
          onClick={create}>
          {busy ? <Icon name="loader" spin /> : <Icon name="play" />} Plan</button>
      </div>
      <div className="muted small" style={{ marginTop: 8 }}>
        The goal and description are framed automatically from the ticket or
        issue. The agent gathers context and produces a plan — nothing is
        edited until you approve each gate.
      </div>
    </div>
  );
}

/* ================= context section ================= */

const CTX_META: Record<string, { icon: string; label: string }> = {
  repo: { icon: "github", label: "Code repo" },
  kb_scope: { icon: "database", label: "Knowledge" },
  doc: { icon: "file", label: "Document" },
  note: { icon: "pin", label: "Note" },
};
const CTX_ORIGIN_ICONS: Record<string, string> = { confluence: "book", url: "globe" };

function ctxIcon(s: ContextSource): string {
  const origin = (s as ContextSource & { origin?: string }).origin ?? "";
  return CTX_ORIGIN_ICONS[origin] ?? CTX_META[s.kind]?.icon ?? "box";
}

/* Read-only chips (run monitor). */
export function ContextChips({ sources }: { sources: ContextSource[] }) {
  return (
    <div className="ctx-chips">
      {sources.map((s) => (
        <span key={`${s.kind}:${s.ref}`} className="ctx-chip" title={`${s.kind}: ${s.ref}`}>
          <Icon name={ctxIcon(s)} size={12} />
          <span className="ctx-label">{s.label || s.ref}</span>
        </span>
      ))}
      {sources.length === 0 && <span className="small muted">no context attached</span>}
    </div>
  );
}

/* The Context section at the bottom of the designer: THE place to attach
   context for the whole workflow — paste or drop a GitHub repo / Confluence
   page / docs URL / knowledge id, pick indexed repos and knowledge scopes,
   or write a note. The engine delivers these only to shapes that consume
   external context (e.g. Coding workflow); other shapes never receive them,
   so nothing is configured per-shape and no tokens are spent where context
   is useless. */
function ContextPanel({ sources, repos, onChange, collapsed, onToggle }: {
  sources: ContextSource[]; repos: Repo[];
  onChange: (next: ContextSource[]) => void;
  collapsed: boolean; onToggle: () => void;
}) {
  const [paste, setPaste] = useState("");
  const [busy, setBusy] = useState(false);
  const [focus, setFocus] = useState(false);
  const [noteOpen, setNoteOpen] = useState(false);
  const [statuses, setStatuses] = useState<Record<string, string>>({});

  const add = (s: ContextSource, status?: string) => {
    if (sources.some((x) => x.kind === s.kind && x.ref === s.ref)) {
      toast("Already attached.", "info");
      return;
    }
    onChange([...sources, { enabled: true, priority: 3, ...s }]);
    if (status) setStatuses((cur) => ({ ...cur, [`${s.kind}:${s.ref}`]: status }));
  };

  const resolveInput = async (input: string) => {
    input = input.trim();
    if (!input) return;
    setBusy(true);
    try {
      const r = await api.post<ResolveResult>("/api/resolve", { input });
      if (["repo", "kb_scope", "doc", "note"].includes(r.kind) && r.ref) {
        add({ kind: r.kind, ref: r.ref, label: r.label || r.ref,
              ...(r.origin ? { origin: r.origin } : {}) } as ContextSource, r.status);
        setPaste("");
        if (r.status === "ingesting")
          toast(`"${r.label}" registered — indexing runs in the background.`, "success");
        else if (r.origin) toast(`"${r.label}" saved to the knowledge store.`, "success");
      } else if (r.kind === "ticket" || r.kind === "github_issue") {
        toast("That's an issue link — paste it into a Jira/GitHub node instead.", "info");
      } else {
        toast(`Could not attach "${input}".`, "error");
      }
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  const saveNote = async (title: string, content: string) => {
    try {
      const entry = await api.post<{ id: string; title: string }>("/api/knowledge",
        { scope: "org", title, content, tags: ["note", "workflow"] });
      add({ kind: "note", ref: entry.id, label: entry.title });
      setNoteOpen(false);
      toast("Note pinned to workflow context.", "success");
    } catch (e) { toast(e, "error"); }
  };

  // suggestions under the smart input
  const q = paste.trim().toLowerCase();
  const repoSuggestions = repos
    .filter((r) => !sources.some((s) => s.kind === "repo" && s.ref === r.id))
    .filter((r) => !q || r.name.toLowerCase().includes(q) || r.url.toLowerCase().includes(q))
    .slice(0, 5);
  const scopeSuggestions = ["personal", "team", "org"]
    .filter((s) => !sources.some((x) => x.kind === "kb_scope" && x.ref === s))
    .filter((s) => !q || s.includes(q));

  const patch = (i: number, p: Partial<ContextSource>) =>
    onChange(sources.map((s, j) => (j === i ? { ...s, ...p } : s)));

  return (
    <div className={`card flow-context ${collapsed ? "collapsed" : ""}`}
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        const text = e.dataTransfer.getData("text/uri-list")
          || e.dataTransfer.getData("text/plain");
        if (text) resolveInput(text.split("\n")[0]);
      }}>
      <div className="row spread ctx-head" onClick={onToggle}>
        <span className="row" style={{ gap: 8 }}>
          <Icon name={collapsed ? "chevron-right" : "chevron-down"} size={14} />
          <strong>Context</strong>
          <span className="badge">{sources.length}</span>
        </span>
        <span className="small muted">
          repos, docs, pages, and notes for the whole workflow — delivered
          automatically to the shapes that use context, and only to them
        </span>
      </div>

      {!collapsed && <>
        <div className="ctx-cards">
          {sources.map((s, i) => (
            <div key={`${s.kind}:${s.ref}`}
              className={`ctxc ${s.enabled === false ? "off" : ""}`}>
              <span className="ctxc-icon"><Icon name={ctxIcon(s)} /></span>
              <span className="ctxc-main">
                <span className="ctxc-title">{s.label || s.ref}</span>
                <span className="ctxc-sub">
                  {CTX_META[s.kind]?.label ?? s.kind}
                  {statuses[`${s.kind}:${s.ref}`] === "ingesting" &&
                    <span className="badge yellow" style={{ marginLeft: 6 }}>indexing…</span>}
                </span>
              </span>
              <select value={s.priority ?? 3} title="priority (1–5)"
                onChange={(e) => patch(i, { priority: Number(e.target.value) })}>
                {[1, 2, 3, 4, 5].map((p) => <option key={p} value={p}>p{p}</option>)}
              </select>
              <button className={`switch ${s.enabled === false ? "" : "on"}`}
                title={s.enabled === false ? "enable" : "disable"}
                onClick={() => patch(i, { enabled: s.enabled === false })}>
                <span /></button>
              <button className="ghost" title="remove"
                onClick={() => onChange(sources.filter((_, j) => j !== i))}>
                <Icon name="x" size={13} /></button>
            </div>
          ))}
          {sources.length === 0 && (
            <div className="muted small" style={{ padding: "4px 2px" }}>
              Nothing attached yet — paste a link below, drop a URL anywhere on
              this panel, or pick an indexed repo.
            </div>
          )}
        </div>

        <div className="row ctx-add">
          <div className="search-box" style={{ flex: 2, minWidth: 280, position: "relative" }}>
            {busy ? <Icon name="loader" spin size={13} /> : <Icon name="link" size={13} />}
            <input value={paste} disabled={busy}
              placeholder="Paste a GitHub repo, Confluence page, docs URL, or knowledge id…"
              onChange={(e) => setPaste(e.target.value)}
              onFocus={() => setFocus(true)}
              onBlur={() => setTimeout(() => setFocus(false), 150)}
              onKeyDown={(e) => { if (e.key === "Enter") resolveInput(paste); }} />
            {focus && (repoSuggestions.length > 0 || scopeSuggestions.length > 0 || q) && (
              <div className="suggest">
                {q && (
                  <div className="suggest-row" onMouseDown={() => resolveInput(paste)}>
                    <Icon name="link" size={13} />
                    <span>Resolve “{paste.trim().slice(0, 60)}”</span>
                    <span className="kbd">↵</span>
                  </div>
                )}
                {repoSuggestions.map((r) => (
                  <div key={r.id} className="suggest-row"
                    onMouseDown={() => add({ kind: "repo", ref: r.id, label: r.name })}>
                    <Icon name="github" size={13} />
                    <span>{r.name}</span>
                    <span className="small muted">indexed repo</span>
                  </div>
                ))}
                {scopeSuggestions.map((s) => (
                  <div key={s} className="suggest-row"
                    onMouseDown={() => add({ kind: "kb_scope", ref: s, label: `${s} knowledge` })}>
                    <Icon name="database" size={13} />
                    <span>{s} knowledge</span>
                    <span className="small muted">RAG scope</span>
                  </div>
                ))}
              </div>
            )}
          </div>
          <button disabled={busy || !paste.trim()} onClick={() => resolveInput(paste)}>
            <Icon name="plus" /> Add</button>
          <button onClick={() => setNoteOpen(true)}><Icon name="pin" /> New note</button>
        </div>
      </>}

      {noteOpen && <NoteModal onClose={() => setNoteOpen(false)} onSave={saveNote} />}
    </div>
  );
}

function NoteModal({ onClose, onSave }: {
  onClose: () => void; onSave: (title: string, content: string) => void;
}) {
  const [title, setTitle] = useState("");
  const [content, setContent] = useState("");
  return (
    <Modal title="Pin a note to this workflow" onClose={onClose}>
      <label>Title</label>
      <input autoFocus value={title} onChange={(e) => setTitle(e.target.value)}
        placeholder="e.g. Release constraints" />
      <label>Note</label>
      <textarea rows={5} value={content} onChange={(e) => setContent(e.target.value)}
        placeholder="Anything the agents must always see — conventions, constraints, links…" />
      <div className="row" style={{ justifyContent: "flex-end", marginTop: 12 }}>
        <button onClick={onClose}>Cancel</button>
        <button className="primary" disabled={!title.trim() || !content.trim()}
          onClick={() => onSave(title.trim(), content.trim())}>
          <Icon name="pin" /> Pin note</button>
      </div>
    </Modal>
  );
}

/* ================= designer ================= */

interface Snap { nodes: FlowNode[]; edges: FlowEdge[]; context: ContextSource[]; name: string }

function fieldError(f: NodeTypeField, node: FlowNode): string {
  if (!fieldVisible(f, node)) return "";
  const s = String(node.config[f.name] ?? "").trim();
  if (f.required && !s) return "required";
  if (!s || s.includes("{{")) return "";
  if (JSON_FIELDS.has(f.name)) {
    try { JSON.parse(s); } catch { return "invalid JSON"; }
  }
  if (f.kind === "number" && !/^-?\d+(\.\d+)?$/.test(s) && !s.includes("://"))
    return "number or {{template}}";
  return "";
}

function Designer({ flowId, nodeTypes, onBack, onRun, onNavigate }: {
  flowId: string; nodeTypes: NodeType[];
  onBack: () => void; onRun: (runId: string) => void;
  onNavigate?: (page: string) => void;
}) {
  useClaimCmdK();              // ⌘K opens the node palette while designing
  const [flow, setFlow] = useState<FlowDef | null>(null);
  const [nodes, setNodes] = useState<FlowNode[]>([]);
  const [edges, setEdges] = useState<FlowEdge[]>([]);
  const [context, setContext] = useState<ContextSource[]>([]);
  const [name, setName] = useState("");
  const [repos, setRepos] = useState<Repo[]>([]);
  const [prompts, setPrompts] = useState<Prompt[]>([]);
  const [connectors, setConnectors] = useState<Connector[]>([]);
  const [agents, setAgents] = useState<AgentInfo[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [connecting, setConnecting] = useState("");
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [runOpen, setRunOpen] = useState(false);
  const [schedOpen, setSchedOpen] = useState(false);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [paletteQuery, setPaletteQuery] = useState("");
  const [menu, setMenu] = useState<{ x: number; y: number; items: MenuItem[] } | null>(null);
  const [ctxCollapsed, setCtxCollapsed] = useLocalStorage("cf-ctx-collapsed", "0");

  const canvasRef = useRef<CanvasHandle>(null);
  const past = useRef<Snap[]>([]);
  const future = useRef<Snap[]>([]);
  const dragSnap = useRef<Snap | null>(null);
  const clip = useRef<{ nodes: FlowNode[]; edges: FlowEdge[] } | null>(null);

  const stateRef = useRef<Snap>({ nodes, edges, context, name });
  stateRef.current = { nodes, edges, context, name };
  const snap = (): Snap => JSON.parse(JSON.stringify(stateRef.current));

  useEffect(() => {
    api.get<FlowDef>(`/api/flows/${flowId}`).then((f) => {
      setFlow(f); setNodes(f.nodes); setEdges(f.edges); setName(f.name);
      setContext(f.context ?? []);
    }).catch((e) => toast(e, "error"));
    api.get<Repo[]>("/api/repos").then(setRepos).catch(() => {});
    api.get<Prompt[]>("/api/prompts").then(setPrompts).catch(() => {});
    api.get<Connector[]>("/api/connectors").then(setConnectors).catch(() => {});
    api.get<AgentInfo[]>("/api/agents").then(setAgents).catch(() => {});
  }, [flowId]);

  const nodeMeta = useMemo(() => metaFor(nodeTypes), [nodeTypes]);

  /* ---- history ---- */
  const applySnap = (s: Snap) => {
    setNodes(s.nodes); setEdges(s.edges); setContext(s.context); setName(s.name);
    setDirty(true);
    setSelected((sel) => sel.filter((id) => s.nodes.some((n) => n.id === id)));
  };
  const commit = (patch: Partial<Snap>) => {
    past.current.push(snap());
    future.current = [];
    applySnap({ ...snap(), ...patch });
  };
  const undo = () => {
    const s = past.current.pop();
    if (!s) return;
    future.current.push(snap());
    applySnap(s);
  };
  const redo = () => {
    const s = future.current.pop();
    if (!s) return;
    past.current.push(snap());
    applySnap(s);
  };

  /* ---- node operations ---- */
  const freshId = (base: string, taken: Set<string>) => {
    let id = base, i = 2;
    while (taken.has(id)) id = `${base}${i++}`;
    return id;
  };

  const addNode = (t: NodeType, at?: { x: number; y: number }) => {
    const taken = new Set(stateRef.current.nodes.map((n) => n.id));
    const id = freshId(t.type.replace("agent.", ""), taken);
    const config: Record<string, unknown> = {};
    t.fields.forEach((f) => { if (f.default !== "") config[f.name] = f.default; });
    const c = at ?? canvasRef.current?.centerWorld() ?? { x: 300, y: 160 };
    commit({ nodes: [...stateRef.current.nodes,
      { id, type: t.type, label: t.title, x: Math.round(c.x / 10) * 10,
        y: Math.round(c.y / 10) * 10, config }] });
    setSelected([id]);
  };

  const deleteSel = () => {
    const doomed = new Set(stateRef.current.nodes
      .filter((n) => selected.includes(n.id) && n.type !== "start").map((n) => n.id));
    if (!doomed.size) return;
    commit({
      nodes: stateRef.current.nodes.filter((n) => !doomed.has(n.id)),
      edges: stateRef.current.edges.filter((e) => !doomed.has(e.source) && !doomed.has(e.target)),
    });
    setSelected([]);
  };

  const cloneSelection = (offset: number): { nodes: FlowNode[]; edges: FlowEdge[] } | null => {
    const src = stateRef.current.nodes.filter((n) => selected.includes(n.id) && n.type !== "start");
    if (!src.length) return null;
    const taken = new Set(stateRef.current.nodes.map((n) => n.id));
    const idMap = new Map<string, string>();
    const cloned = src.map((n) => {
      const nid = freshId(n.id.replace(/\d+$/, ""), taken);
      taken.add(nid);
      idMap.set(n.id, nid);
      return { ...n, id: nid, x: n.x + offset, y: n.y + offset,
               config: { ...n.config } };
    });
    const clonedEdges = stateRef.current.edges
      .filter((e) => idMap.has(e.source) && idMap.has(e.target))
      .map((e) => ({ ...e, source: idMap.get(e.source)!, target: idMap.get(e.target)! }));
    return { nodes: cloned, edges: clonedEdges };
  };

  const duplicateSel = () => {
    const c = cloneSelection(28);
    if (!c) return;
    commit({ nodes: [...stateRef.current.nodes, ...c.nodes],
             edges: [...stateRef.current.edges, ...c.edges] });
    setSelected(c.nodes.map((n) => n.id));
  };

  const copySel = () => {
    const src = stateRef.current.nodes.filter((n) => selected.includes(n.id) && n.type !== "start");
    if (!src.length) return;
    clip.current = {
      nodes: JSON.parse(JSON.stringify(src)),
      edges: stateRef.current.edges.filter((e) =>
        src.some((n) => n.id === e.source) && src.some((n) => n.id === e.target)),
    };
    toast(`Copied ${src.length} node(s)`);
  };

  const pasteClip = (at?: { x: number; y: number }) => {
    if (!clip.current) return;
    const taken = new Set(stateRef.current.nodes.map((n) => n.id));
    const idMap = new Map<string, string>();
    const base = at ?? canvasRef.current?.centerWorld() ?? { x: 300, y: 160 };
    const minX = Math.min(...clip.current.nodes.map((n) => n.x));
    const minY = Math.min(...clip.current.nodes.map((n) => n.y));
    const cloned = clip.current.nodes.map((n) => {
      const nid = freshId(n.id.replace(/\d+$/, ""), taken);
      taken.add(nid);
      idMap.set(n.id, nid);
      return { ...n, id: nid, x: base.x + (n.x - minX), y: base.y + (n.y - minY),
               config: { ...n.config } };
    });
    const clonedEdges = clip.current.edges.map((e) =>
      ({ ...e, source: idMap.get(e.source)!, target: idMap.get(e.target)! }));
    commit({ nodes: [...stateRef.current.nodes, ...cloned],
             edges: [...stateRef.current.edges, ...clonedEdges] });
    setSelected(cloned.map((n) => n.id));
  };

  const autoLayout = () => {
    const s = stateRef.current;
    const depth = new Map<string, number>();
    const incoming = new Map(s.nodes.map((n) => [n.id, 0]));
    s.edges.forEach((e) => incoming.set(e.target, (incoming.get(e.target) ?? 0) + 1));
    const queue = s.nodes.filter((n) => (incoming.get(n.id) ?? 0) === 0)
      .map((n) => ({ id: n.id, d: 0 }));
    while (queue.length) {
      const { id, d } = queue.shift()!;
      if ((depth.get(id) ?? -1) >= d) continue;
      depth.set(id, d);
      s.edges.filter((e) => e.source === id)
        .forEach((e) => queue.push({ id: e.target, d: d + 1 }));
    }
    const maxD = Math.max(0, ...depth.values());
    s.nodes.forEach((n) => { if (!depth.has(n.id)) depth.set(n.id, maxD + 1); });
    const cols = new Map<number, FlowNode[]>();
    s.nodes.forEach((n) => {
      const d = depth.get(n.id)!;
      (cols.get(d) ?? cols.set(d, []).get(d)!).push(n);
    });
    const placed = new Map<string, { x: number; y: number }>();
    for (const [d, col] of cols) {
      col.sort((a, b) => a.y - b.y);
      col.forEach((n, i) => placed.set(n.id, { x: 80 + d * 250, y: 80 + i * 110 }));
    }
    commit({ nodes: s.nodes.map((n) => ({ ...n, ...placed.get(n.id)! })) });
    setTimeout(() => canvasRef.current?.fit(), 0);
  };

  const nudge = (key: string, step: number) => {
    const dx = key === "ArrowLeft" ? -step : key === "ArrowRight" ? step : 0;
    const dy = key === "ArrowUp" ? -step : key === "ArrowDown" ? step : 0;
    commit({ nodes: stateRef.current.nodes.map((n) =>
      selected.includes(n.id) ? { ...n, x: n.x + dx, y: n.y + dy } : n) });
  };

  const connect = (source: string, target: string) => {
    if (source !== target
        && !stateRef.current.edges.some((e) => e.source === source && e.target === target)) {
      commit({ edges: [...stateRef.current.edges, { source, target }] });
    }
    setConnecting("");
  };

  /* ---- persistence ---- */
  const save = async () => {
    if (busy || !dirty) return;
    setBusy(true);
    try {
      const s = stateRef.current;
      const saved = await api.put<FlowDef>(`/api/flows/${flowId}`,
        { name: s.name, nodes: s.nodes, edges: s.edges, context: s.context,
          change_note: "designer edit" });
      setFlow(saved);
      setDirty(false);
      toast(`Saved v${saved.version}`, "success");
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  const startRun = async (inputs: Record<string, string>) => {
    setBusy(true);
    try {
      if (dirty) {
        const s = stateRef.current;
        const saved = await api.put<FlowDef>(`/api/flows/${flowId}`,
          { name: s.name, nodes: s.nodes, edges: s.edges, context: s.context,
            change_note: "designer edit" });
        setFlow(saved); setDirty(false);
      }
      const r = await api.post<FlowRun>(`/api/flows/${flowId}/run`, { inputs });
      onRun(r.id);
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  /* ---- smart paste on config fields ---- */
  const smartResolve = async (nodeId: string, fieldName: string, value: string) => {
    if (!/^(https?:\/\/|git@)/.test(value.trim())) return;
    if (!["repo_id", "key", "number"].includes(fieldName)) return;
    const apply = (patch: Record<string, unknown>) => {
      setNodes((ns) => ns.map((n) =>
        n.id === nodeId ? { ...n, config: { ...n.config, ...patch } } : n));
      setDirty(true);
    };
    try {
      const r = await api.post<ResolveResult>("/api/resolve", { input: value.trim() });
      if (fieldName === "repo_id" && r.kind === "repo" && r.ref) {
        apply({ repo_id: r.ref });
        toast(r.status === "ingesting"
          ? `Repository "${r.label}" registered — indexing in the background.`
          : `Linked indexed repo "${r.label}".`, "success");
      } else if (r.kind === "github_issue") {
        const fields = nodeTypes.find((t) =>
          t.type === stateRef.current.nodes.find((n) => n.id === nodeId)?.type)?.fields ?? [];
        const patch: Record<string, unknown> = {};
        if (r.number && fields.some((f) => f.name === "number")) patch.number = r.number;
        if (fields.some((f) => f.name === "repo_id"))
          patch.repo_id = r.repo_id || r.repo_url || value.trim();
        apply(patch);
        toast(`Filled from issue link${r.number ? ` #${r.number}` : ""}.`, "success");
      } else if (fieldName === "key" && r.kind === "ticket" && r.ref) {
        apply({ key: r.ref });
        toast(`Extracted ticket key ${r.ref}.`, "success");
      }
    } catch { /* leave the raw value — connector nodes accept URLs */ }
  };

  /* ---- keyboard shortcuts ---- */
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName) || t.isContentEditable;
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key.toLowerCase() === "k") { e.preventDefault(); setCmdOpen((o) => !o); return; }
      if (mod && e.key.toLowerCase() === "s") { e.preventDefault(); save(); return; }
      if (typing) return;
      if (mod && !e.shiftKey && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); }
      else if (mod && (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z"))) {
        e.preventDefault(); redo();
      }
      else if (mod && e.key.toLowerCase() === "d") { e.preventDefault(); duplicateSel(); }
      else if (mod && e.key.toLowerCase() === "c") copySel();
      else if (mod && e.key.toLowerCase() === "v") pasteClip();
      else if (mod && e.key.toLowerCase() === "a") {
        e.preventDefault(); setSelected(stateRef.current.nodes.map((n) => n.id));
      }
      else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); deleteSel(); }
      else if (e.key === "Escape") {
        setConnecting(""); setMenu(null); setCmdOpen(false); setRunOpen(false);
        setSelected([]);
      }
      else if (e.key === "0") canvasRef.current?.fit();
      else if (e.key === "=" || e.key === "+") canvasRef.current?.zoomBy(1.2);
      else if (e.key === "-") canvasRef.current?.zoomBy(1 / 1.2);
      else if (e.key.startsWith("Arrow") && selected.length) {
        e.preventDefault(); nudge(e.key, e.shiftKey ? 20 : 10);
      }
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  });

  /* ---- derived ---- */
  const byCategory = useMemo(() => {
    const q = paletteQuery.trim().toLowerCase();
    const groups: Record<string, NodeType[]> = {};
    nodeTypes
      .filter((t) => !t.hidden)   // merged-away shapes stay editable, not offered
      .filter((t) => !q || t.title.toLowerCase().includes(q)
        || t.type.toLowerCase().includes(q) || t.description.toLowerCase().includes(q))
      .forEach((t) => { (groups[t.category] ??= []).push(t); });
    return groups;
  }, [nodeTypes, paletteQuery]);

  const node = selected.length === 1 ? nodes.find((n) => n.id === selected[0]) : undefined;
  const spec = node ? nodeTypes.find((t) => t.type === node.type) : undefined;

  // typing edits (label/config) skip the undo history so keystrokes don't
  // flood it — undo/redo tracks structural changes
  const patchNode = (patch: Partial<FlowNode>) => {
    if (!node) return;
    setNodes((ns) => ns.map((n) => (n.id === node.id ? { ...n, ...patch } : n)));
    setDirty(true);
  };
  const patchConfig = (key: string, value: unknown) => {
    if (!node) return;
    setNodes((ns) => ns.map((n) =>
      n.id === node.id ? { ...n, config: { ...n.config, [key]: value } } : n));
    setDirty(true);
  };

  const cmdActions: PaletteAction[] = [
    { id: "run", title: "Run workflow…", section: "Actions", icon: "play",
      hint: "⏎", run: () => setRunOpen(true) },
    { id: "save", title: "Save", section: "Actions", icon: "save", hint: "⌘S", run: save },
    { id: "layout", title: "Auto-layout", section: "Actions", icon: "layout", run: autoLayout },
    { id: "fit", title: "Zoom to fit", section: "Actions", icon: "fit", hint: "0",
      run: () => canvasRef.current?.fit() },
    { id: "undo", title: "Undo", section: "Actions", icon: "undo", hint: "⌘Z", run: undo },
    { id: "redo", title: "Redo", section: "Actions", icon: "redo", hint: "⇧⌘Z", run: redo },
    { id: "dup", title: "Duplicate selection", section: "Actions", icon: "copy",
      hint: "⌘D", run: duplicateSel },
    { id: "del", title: "Delete selection", section: "Actions", icon: "trash",
      hint: "⌫", run: deleteSel },
    { id: "ctx", title: "Toggle context panel", section: "Actions", icon: "database",
      run: () => setCtxCollapsed(ctxCollapsed === "1" ? "0" : "1") },
    { id: "back", title: "Back to workflows", section: "Actions", icon: "arrow-left", run: onBack },
    ...nodeTypes.filter((t) => !t.hidden).map((t) => ({
      id: `add-${t.type}`, title: `Add node: ${t.title}`, section: "Add node",
      icon: TYPE_ICONS[t.type] ?? CATEGORY_ICONS[t.category] ?? "box",
      run: () => addNode(t),
    })),
  ];

  const edgeMenu = (index: number, at: { x: number; y: number }) => {
    const e = stateRef.current.edges[index];
    const setWhen = (when: string) => commit({
      edges: stateRef.current.edges.map((x, i) => (i === index ? { ...x, when } : x)) });
    setMenu({
      x: at.x, y: at.y, items: [
        { label: `${e.source} → ${e.target}`, icon: "git-branch", disabled: true, run: () => {} },
        { label: "Always follow", icon: "check", run: () => setWhen("") },
        { label: "Only when true", icon: "check", run: () => setWhen("true") },
        { label: "Only when false", icon: "x", run: () => setWhen("false") },
        { label: "Delete edge", icon: "trash", danger: true, run: () =>
          commit({ edges: stateRef.current.edges.filter((_, i) => i !== index) }) },
      ],
    });
  };

  const nodeMenu = (id: string, at: { x: number; y: number }) => {
    const n = stateRef.current.nodes.find((x) => x.id === id);
    setMenu({
      x: at.x, y: at.y, items: [
        { label: "Duplicate", icon: "copy", run: duplicateSel,
          disabled: n?.type === "start" },
        { label: "Copy", icon: "copy", run: copySel, disabled: n?.type === "start" },
        { label: "Connect from here", icon: "git-branch", run: () => setConnecting(id),
          disabled: n?.type === "end" },
        { label: "Delete", icon: "trash", danger: true, run: deleteSel,
          disabled: n?.type === "start" },
      ],
    });
  };

  const canvasMenu = (at: { x: number; y: number }, world: { x: number; y: number }) => {
    setMenu({
      x: at.x, y: at.y, items: [
        { label: "Add node…", icon: "plus", run: () => setCmdOpen(true) },
        { label: "Paste here", icon: "copy", disabled: !clip.current,
          run: () => pasteClip(world) },
        { label: "Auto-layout", icon: "layout", run: autoLayout },
        { label: "Zoom to fit", icon: "fit", run: () => canvasRef.current?.fit() },
      ],
    });
  };

  if (!flow) {
    return (
      <div>
        <div className="row" style={{ marginBottom: 12 }}><Skeleton h={30} w={340} /></div>
        <div className="flow-shell"><Skeleton h={420} /></div>
      </div>
    );
  }

  return (
    <div className="studio">
      <div className="studio-bar">
        <button className="ghost" onClick={onBack} title="back to workflows">
          <Icon name="arrow-left" /></button>
        <input className="studio-name" value={name}
          onChange={(e) => { setName(e.target.value); setDirty(true); }} />
        <span className="badge blue">v{flow.version}</span>
        {dirty && <span className="unsaved" title="unsaved changes">
          <span className="dot" /> Unsaved</span>}
        <span style={{ flex: 1 }} />
        <button className="ghost" title="undo (⌘Z)" disabled={past.current.length === 0}
          onClick={undo}><Icon name="undo" /></button>
        <button className="ghost" title="redo (⇧⌘Z)" disabled={future.current.length === 0}
          onClick={redo}><Icon name="redo" /></button>
        <button className="ghost" title="auto-layout" onClick={autoLayout}>
          <Icon name="layout" /></button>
        <button className="ghost" title="command palette (⌘K)" onClick={() => setCmdOpen(true)}>
          <Icon name="command" /></button>
        <button disabled={busy || !dirty} onClick={save} title="save (⌘S)">
          <Icon name="save" /> {dirty ? "Save" : "Saved"}</button>
        <button className="ghost" title="recurring runs" onClick={() => setSchedOpen(true)}>
          <Icon name="clock" /></button>
        <button className="primary" disabled={busy} onClick={() => setRunOpen(true)}>
          <Icon name="play" /> Run</button>
      </div>

      {connecting && (
        <div className="callout warn row spread" style={{ marginBottom: 8 }}>
          <span>Connecting from <strong>{connecting}</strong> — click a target node</span>
          <button onClick={() => setConnecting("")}>Cancel (esc)</button>
        </div>
      )}

      <div className={`flow-shell ${ctxCollapsed === "1" ? "" : "with-context"}`}>
        <div className="flow-palette">
          <div className="search-box" style={{ marginBottom: 8 }}>
            <Icon name="search" size={13} />
            <input placeholder="Search nodes…" value={paletteQuery}
              onChange={(e) => setPaletteQuery(e.target.value)} />
          </div>
          {CATEGORY_ORDER.filter((c) => byCategory[c]).map((cat) => (
            <div key={cat}>
              <h4>{cat}</h4>
              {byCategory[cat].map((t) => (
                <div key={t.type} className="palette-item" title={t.description}
                  draggable
                  onDragStart={(e) =>
                    e.dataTransfer.setData("application/x-flow-node", t.type)}
                  onClick={() => addNode(t)}>
                  <Icon name={TYPE_ICONS[t.type] ?? CATEGORY_ICONS[t.category] ?? "box"} size={13} />
                  {t.title}
                </div>
              ))}
            </div>
          ))}
          {Object.keys(byCategory).length === 0 && (
            <div className="muted small">No matching nodes</div>
          )}
        </div>

        <FlowCanvas ref={canvasRef} nodes={nodes} edges={edges} selected={selected}
          connecting={connecting} nodeMeta={nodeMeta}
          hint="Drag nodes from the palette, or press ⌘K to add one. Scroll to pan, pinch or ⌘-scroll to zoom."
          onSelect={setSelected}
          onMove={(pos) => {
            if (!dragSnap.current) dragSnap.current = snap();
            setNodes((ns) => ns.map((n) => pos[n.id] ? { ...n, ...pos[n.id] } : n));
          }}
          onMoveEnd={() => {
            if (dragSnap.current) {
              past.current.push(dragSnap.current);
              future.current = [];
              dragSnap.current = null;
            }
            setDirty(true);
          }}
          onPortClick={(id) => setConnecting(connecting === id ? "" : id)}
          onConnect={connect}
          onCancelConnect={() => setConnecting("")}
          onEdgeClick={edgeMenu}
          onNodeMenu={nodeMenu}
          onCanvasMenu={canvasMenu}
          onDropNode={(type, world) => {
            const t = nodeTypes.find((x) => x.type === type);
            if (t) addNode(t, world);
          }} />

        <div className="flow-config">
          {selected.length === 0 && (
            <div className="config-empty">
              <div className="muted small" style={{ marginBottom: 12 }}>
                Select a node to configure it, or drag from the palette to add one.
              </div>
              <h4>Shortcuts</h4>
              {[["⌘K", "command palette"], ["⌘S", "save"], ["⌘Z / ⇧⌘Z", "undo / redo"],
                ["⌘D", "duplicate"], ["⌘C / ⌘V", "copy / paste"], ["⌫", "delete selection"],
                ["shift-click / drag", "multi-select"], ["space + drag", "pan"],
                ["⌘ scroll", "zoom"], ["0", "zoom to fit"]].map(([k, v]) => (
                <div key={k} className="row spread small" style={{ margin: "4px 0" }}>
                  <span className="muted">{v}</span><span className="kbd">{k}</span>
                </div>
              ))}
            </div>
          )}

          {selected.length > 1 && (
            <div>
              <strong>{selected.length} nodes selected</strong>
              <div className="row" style={{ marginTop: 10 }}>
                <button onClick={duplicateSel}><Icon name="copy" /> Duplicate</button>
                <button className="danger" onClick={deleteSel}>
                  <Icon name="trash" /> Delete</button>
              </div>
              <div className="muted small" style={{ marginTop: 10 }}>
                Drag any selected node to move the group; arrow keys nudge.
              </div>
            </div>
          )}

          {node && spec && <>
            <div className="row spread">
              <span className="row" style={{ gap: 8 }}>
                <span className="tile-icon">
                  <Icon name={TYPE_ICONS[node.type] ?? CATEGORY_ICONS[spec.category] ?? "box"} /></span>
                <strong>{spec.title}</strong>
              </span>
              <span className="row" style={{ gap: 2 }}>
                <button className="ghost" title="duplicate (⌘D)" onClick={duplicateSel}
                  disabled={node.type === "start"}><Icon name="copy" /></button>
                <button className="ghost danger" title="delete (⌫)" onClick={deleteSel}
                  disabled={node.type === "start"}><Icon name="trash" /></button>
              </span>
            </div>
            <div className="small muted" style={{ margin: "4px 0 2px" }}>{spec.description}</div>
            <div className="small muted mono">id: {node.id}</div>

            {spec.hidden && (
              <div className="callout warn small" style={{ margin: "6px 0" }}>
                This shape has been retired from the palette — it still runs,
                but new workflows should use its successor (see the palette).
              </div>
            )}
            {spec.consumes_context && (
              <div className="row small muted" style={{ gap: 6, margin: "6px 0" }}>
                <Icon name="database" size={12} />
                receives the workflow's Context section automatically
              </div>
            )}

            {spec.agent && <AgentCapabilityCard spec={spec} agents={agents}
              prompts={prompts} onPromptsChanged={() =>
                api.get<Prompt[]>("/api/prompts").then(setPrompts).catch(() => {})} />}

            <label>Label</label>
            <input value={node.label}
              onChange={(e) => patchNode({ label: e.target.value })} />

            {spec.fields.filter((f) => !f.advanced && fieldVisible(f, node)).map((f) =>
              <ConfigField key={f.name} f={f} node={node} repos={repos}
                prompts={prompts} connectors={connectors} onNavigate={onNavigate}
                patchConfig={patchConfig} smartResolve={smartResolve} />)}

            {spec.fields.some((f) => f.advanced && fieldVisible(f, node)) && (
              <details className="advanced">
                <summary><Icon name="sliders" size={13} /> Advanced</summary>
                {spec.fields.filter((f) => f.advanced && fieldVisible(f, node)).map((f) =>
                  <ConfigField key={f.name} f={f} node={node} repos={repos}
                    prompts={prompts} connectors={connectors} onNavigate={onNavigate}
                    patchConfig={patchConfig} smartResolve={smartResolve} />)}
              </details>
            )}
          </>}
        </div>
      </div>

      <ContextPanel sources={context} repos={repos}
        collapsed={ctxCollapsed === "1"}
        onToggle={() => setCtxCollapsed(ctxCollapsed === "1" ? "0" : "1")}
        onChange={(next) => commit({ context: next })} />

      {runOpen && (
        <RunModal flowId={flowId} nodes={nodes} repos={repos} busy={busy}
          onClose={() => setRunOpen(false)} onStart={startRun} />
      )}
      {schedOpen && (
        <ScheduleModal flowId={flowId} nodes={nodes} repos={repos}
          onClose={() => setSchedOpen(false)} />
      )}
      {cmdOpen && <CommandPalette actions={cmdActions} onClose={() => setCmdOpen(false)} />}
      {menu && <ContextMenu x={menu.x} y={menu.y} items={menu.items}
        onClose={() => setMenu(null)} />}
    </div>
  );
}

/* The Agent shape as a capability card, not a config form: what the agent is
   for, which tools and integrations it may use, what it is allowed to do,
   what it remembers, and how it runs — visible before any field is touched.
   The system prompt is collapsible and editable; edits persist to the prompt
   library as "specialist/<role>", the per-deployment override every run of
   this role picks up. */
function AgentCapabilityCard({ spec, agents, prompts, onPromptsChanged }: {
  spec: NodeType; agents: AgentInfo[]; prompts: Prompt[];
  onPromptsChanged: () => void;
}) {
  const card = spec.agent!;
  const info = agents.find((a) => a.role === card.role);
  const override = card.prompt_override_name
    ? prompts.find((p) => p.name === card.prompt_override_name) : undefined;
  const effective = override?.template ?? card.system_prompt;
  const [draft, setDraft] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const savePrompt = async () => {
    if (draft === null || !card.prompt_override_name) return;
    setBusy(true);
    try {
      if (override) {
        await api.put(`/api/prompts/${override.id}`,
          { template: draft, change_note: "edited from Workflow Studio" });
      } else {
        await api.post("/api/prompts", {
          name: card.prompt_override_name, template: draft,
          category: "specialist",
          description: `System prompt override for the ${spec.title} agent`,
          tags: ["specialist"],
        });
      }
      toast("System prompt saved — every run of this agent now uses it.", "success");
      setDraft(null);
      onPromptsChanged();
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  const resetPrompt = async () => {
    if (!override) return;
    if (!await confirmDialog("Remove the custom prompt and return to the built-in one?")) return;
    setBusy(true);
    try {
      await api.del(`/api/prompts/${override.id}`);
      toast("Back to the built-in system prompt.", "success");
      setDraft(null);
      onPromptsChanged();
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  return (
    <div className="card agent-card" style={{ margin: "8px 0", padding: 10 }}>
      <div className="small" style={{ marginBottom: 6 }}>
        <strong>Purpose</strong>
        <div className="muted">{card.purpose}</div>
      </div>

      <div className="small" style={{ marginBottom: 6 }}>
        <strong>Tools & integrations</strong>
        <div className="ctx-chips" style={{ marginTop: 4 }}>
          {card.tools.map((t) => (
            <span key={t.id} className="ctx-chip" title={t.id}>
              <Icon name="zap" size={12} /><span className="ctx-label">{t.label}</span>
            </span>
          ))}
          {card.tools.length === 0 && <span className="muted">none — LLM only</span>}
        </div>
      </div>

      <div className="small" style={{ marginBottom: 6 }}>
        <strong>Permissions</strong>
        <ul style={{ margin: "4px 0 0 16px", padding: 0 }}>
          {card.permissions.map((p) => <li key={p} className="muted">{p}</li>)}
        </ul>
      </div>

      <div className="small" style={{ marginBottom: 6 }}>
        <strong>Memory</strong>
        <div className="muted">{card.memory}</div>
      </div>

      <div className="small" style={{ marginBottom: 6 }}>
        <strong>Runtime</strong>
        <div className="muted">
          model: {info?.profile.model || "platform default"}
          {info?.profile.provider ? ` · provider: ${info.profile.provider}` : ""}
          {" · retries & timeouts under Advanced"}
        </div>
        {info && !info.profile.enabled && (
          <div className="callout err small" style={{ marginTop: 4 }}>
            This agent is disabled (Settings → Agents) — runs will fail.
          </div>
        )}
      </div>

      {card.system_prompt && (
        <details>
          <summary className="small" style={{ cursor: "pointer" }}>
            <strong>System prompt</strong>{" "}
            <span className="muted">{override ? "customized" : "built-in"}</span>
          </summary>
          <textarea rows={8} className="mono small" style={{ width: "100%", marginTop: 6 }}
            value={draft ?? effective}
            onChange={(e) => setDraft(e.target.value)} />
          <div className="row" style={{ marginTop: 6, justifyContent: "flex-end" }}>
            {override && (
              <button className="ghost small" disabled={busy} onClick={resetPrompt}>
                Reset to built-in</button>
            )}
            <button className="primary small" disabled={busy || draft === null || draft === effective}
              onClick={savePrompt}><Icon name="save" /> Save prompt</button>
          </div>
        </details>
      )}
    </div>
  );
}

const CHANNEL_TITLES: Record<string, string> = {
  slack: "Slack", teams: "Microsoft Teams", google_chat: "Google Chat",
  email: "Email",
};

/* One config field with live validation + smart UI: real dropdowns for
   select fields, a prompt-library picker, a communication-provider picker
   with configured/not-configured status, repo autofill, and URL paste
   resolution. */
function ConfigField({ f, node, repos, prompts, connectors, onNavigate,
  patchConfig, smartResolve }: {
  f: NodeTypeField; node: FlowNode; repos: Repo[];
  prompts: Prompt[]; connectors: Connector[];
  onNavigate?: (page: string) => void;
  patchConfig: (key: string, value: unknown) => void;
  smartResolve: (nodeId: string, field: string, value: string) => void;
}) {
  const err = fieldError(f, node);
  const value = String(node.config[f.name] ?? "");

  /* Notify's "Send via": configured providers are selectable; unconfigured
     ones read "not configured" and picking one offers a Configure action. */
  if (f.source === "notify_channels") {
    const notifiers = connectors.filter((c) => c.kind === "notify");
    const byId = new Map(notifiers.map((c) => [c.id, c]));
    const chosen = value || String(f.default ?? "all");
    const unconfigured = chosen !== "all" && byId.get(chosen)?.configured === false;
    return (
      <div className={err ? "field invalid" : "field"}>
        <label>{f.label}{f.required ? " *" : ""}
          {err && <span className="field-err">{err}</span>}</label>
        <select value={chosen} onChange={(e) => patchConfig(f.name, e.target.value)}>
          <option value="all">All configured providers</option>
          {(f.options.length ? f.options : [...byId.keys()])
            .filter((o) => o !== "all")
            .map((o) => {
              const c = byId.get(o);
              const title = c?.title ?? CHANNEL_TITLES[o] ?? o;
              return <option key={o} value={o}>
                {title}{c?.configured === false ? " — not configured" : ""}
              </option>;
            })}
        </select>
        {unconfigured && (
          <div className="callout warn small row spread" style={{ marginTop: 6 }}>
            <span>{byId.get(chosen)?.title ?? chosen} is not configured.</span>
            {onNavigate && (
              <button className="small" onClick={() => onNavigate("connectors")}>
                Configure</button>
            )}
          </div>
        )}
        {f.help && <div className="small muted">{f.help}</div>}
      </div>
    );
  }

  /* kb_sync's "Connector": document connectors only. Unconfigured ones stay
     selectable but say so — the same treatment notify gets above, because a
     scheduled sync against a connector with no credentials fails at run time
     rather than at design time. */
  if (f.source === "doc_connectors") {
    const docs = connectors.filter((c) => c.kind === "docs");
    const chosen = value || String(f.default ?? "");
    const picked = docs.find((c) => c.id === chosen);
    return (
      <div className={err ? "field invalid" : "field"}>
        <label>{f.label}{f.required ? " *" : ""}
          {err && <span className="field-err">{err}</span>}</label>
        <select value={chosen} onChange={(e) => patchConfig(f.name, e.target.value)}>
          <option value="">choose a connector…</option>
          {docs.map((c) => (
            <option key={c.id} value={c.id}>
              {c.title}{c.configured === false ? " — not configured" : ""}
            </option>
          ))}
          {chosen && !docs.some((c) => c.id === chosen) && (
            <option value={chosen}>{chosen}</option>
          )}
        </select>
        {picked?.configured === false && (
          <div className="callout warn small row spread" style={{ marginTop: 6 }}>
            <span>{picked.title} is not configured.</span>
            {onNavigate && (
              <button className="small" onClick={() => onNavigate("connectors")}>
                Configure</button>
            )}
          </div>
        )}
        {f.help && <div className="small muted">{f.help}</div>}
      </div>
    );
  }

  return (
    <div className={err ? "field invalid" : "field"}>
      <label>{f.label}{f.required ? " *" : ""}
        {err && <span className="field-err">{err}</span>}</label>
      {f.kind === "textarea" ? (
        <textarea rows={3} className={JSON_FIELDS.has(f.name) ? "mono" : ""}
          value={value} onChange={(e) => patchConfig(f.name, e.target.value)} />
      ) : f.kind === "bool" ? (
        <select value={String(node.config[f.name] ?? f.default)}
          onChange={(e) => patchConfig(f.name, e.target.value === "true")}>
          <option value="true">yes</option>
          <option value="false">no</option>
        </select>
      ) : f.source === "prompts" && prompts.length > 0 ? (
        <select value={value} onChange={(e) => patchConfig(f.name, e.target.value)}>
          <option value="">choose a prompt…</option>
          {prompts.map((p) => <option key={p.id} value={p.name}>{p.name}</option>)}
          {value && !prompts.some((p) => p.name === value || p.id === value) && (
            <option value={value}>{value}</option>
          )}
        </select>
      ) : f.kind === "select" && f.options.length > 0 ? (
        <select value={value || String(f.default ?? "")}
          onChange={(e) => patchConfig(f.name, e.target.value)}>
          {f.options.map((o) => <option key={o} value={o}>{o.replace(/_/g, " ")}</option>)}
          {value && !f.options.includes(value) && <option value={value}>{value}</option>}
        </select>
      ) : <>
        {/* text even for number fields so URLs and {{templates}} paste cleanly */}
        <input type="text" value={value}
          onChange={(e) => patchConfig(f.name,
            f.kind === "number" && /^-?\d+(\.\d+)?$/.test(e.target.value)
              ? Number(e.target.value) : e.target.value)}
          onBlur={(e) => smartResolve(node.id, f.name, e.target.value)}
          onPaste={(e) => {
            const text = e.clipboardData.getData("text");
            setTimeout(() => smartResolve(node.id, f.name, text), 0);
          }} />
        {f.name === "repo_id" && repos.length > 0 && (
          <select value="" className="small" title="fill with an indexed repository"
            onChange={(e) => e.target.value && patchConfig(f.name, e.target.value)}>
            <option value="">use indexed repo…</option>
            {repos.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
          </select>
        )}
      </>}
      {f.help && <div className="small muted">{f.help}</div>}
    </div>
  );
}

/* Recurring runs: list + create schedules for a flow. The spec stays tiny —
   hourly / daily / weekly / every-N-minutes — and inputs reuse the same
   {{start.*}} detection as the Run dialog. */
function ScheduleModal({ flowId, nodes, repos, onClose }: {
  flowId: string; nodes: FlowNode[]; repos: Repo[]; onClose: () => void;
}) {
  const keys = useMemo(() => {
    const found = new Set<string>();
    const re = /\{\{\s*start\.([A-Za-z_][\w]*)/g;
    const text = JSON.stringify(nodes.map((n) => n.config));
    for (let m = re.exec(text); m; m = re.exec(text)) found.add(m[1]);
    return [...found];
  }, [nodes]);

  const [schedules, setSchedules] = useState<FlowSchedule[]>([]);
  const [every, setEvery] = useState("week");
  const [weekday, setWeekday] = useState("0");
  const [at, setAt] = useState("09:00");
  const [minutes, setMinutes] = useState("30");
  const [vals, setVals] = useState<Record<string, string>>(() => {
    try { return JSON.parse(localStorage.getItem(`cf-run-${flowId}`) ?? "{}"); }
    catch { return {}; }
  });
  const [deliver, setDeliver] = useState(true);
  const [busy, setBusy] = useState(false);

  const reload = () =>
    api.get<FlowSchedule[]>(`/api/schedules?flow_id=${flowId}`)
      .then(setSchedules).catch(() => {});
  useEffect(() => { reload(); }, [flowId]);

  const create = async () => {
    const spec = every === "minutes" ? { every_minutes: Number(minutes) || 30 }
      : every === "hour" ? { every: "hour" }
      : every === "day" ? { every: "day", at }
      : { every: "week", weekday: Number(weekday), at };
    setBusy(true);
    try {
      await api.post("/api/schedules", {
        flow_id: flowId, spec, deliver,
        inputs: Object.fromEntries(keys.map((k) => [k, vals[k] ?? ""])),
      });
      toast("Schedule created", "success");
      reload();
    } catch (e) { toast(String(e), "error"); }
    finally { setBusy(false); }
  };

  const toggle = (s: FlowSchedule) =>
    api.put(`/api/schedules/${s.id}`, { enabled: !s.enabled })
      .then(reload).catch((e) => toast(String(e), "error"));
  const remove = (s: FlowSchedule) =>
    api.del(`/api/schedules/${s.id}`)
      .then(reload).catch((e) => toast(String(e), "error"));

  const WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Saturday", "Sunday"];

  return (
    <Modal title="Recurring runs" onClose={onClose}>
      {schedules.length > 0 && (
        <div style={{ marginBottom: 14 }}>
          {schedules.map((s) => (
            <div key={s.id} className="row spread" style={{ padding: "6px 0" }}>
              <span>
                <Icon name="clock" size={13} /> {s.describe}
                {s.deliver && <span className="muted small"> · delivers report</span>}
                {!s.enabled && <span className="badge"> paused</span>}
                {s.last_error && <span className="small" style={{ color: "var(--danger, #b91c1c)" }}>
                  {" "}— {s.last_error}</span>}
                {s.next_run_at && s.enabled && (
                  <span className="muted small">
                    {" "}· next {new Date(s.next_run_at * 1000).toLocaleString()}</span>
                )}
              </span>
              <span className="row">
                <button className="small" onClick={() => toggle(s)}>
                  {s.enabled ? "Pause" : "Resume"}</button>
                <button className="small" onClick={() => remove(s)}>Delete</button>
              </span>
            </div>
          ))}
        </div>
      )}
      {schedules.length === 0 && (
        <div className="muted small" style={{ marginBottom: 12 }}>
          No schedules yet — recurring runs execute unattended and pause at
          approval gates like any other run.</div>
      )}

      <label>Repeat</label>
      <div className="row">
        <select value={every} onChange={(e) => setEvery(e.target.value)}>
          <option value="hour">Hourly</option>
          <option value="day">Daily</option>
          <option value="week">Weekly</option>
          <option value="minutes">Every N minutes</option>
        </select>
        {every === "week" && (
          <select value={weekday} onChange={(e) => setWeekday(e.target.value)}>
            {WEEKDAYS.map((d, i) => <option key={d} value={i}>{d}</option>)}
          </select>
        )}
        {(every === "day" || every === "week") && (
          <input type="time" value={at} style={{ width: 110 }}
            onChange={(e) => setAt(e.target.value)} />
        )}
        {every === "minutes" && (
          <input type="number" min={1} value={minutes} style={{ width: 90 }}
            onChange={(e) => setMinutes(e.target.value)} />
        )}
      </div>
      {keys.map((k) => (
        <div key={k}>
          <label>{k.replace(/_/g, " ")}</label>
          {k.toLowerCase().includes("repo") && repos.length > 0 ? (
            <select value={vals[k] ?? ""}
              onChange={(e) => setVals({ ...vals, [k]: e.target.value })}>
              <option value="">choose a repository…</option>
              {repos.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
            </select>
          ) : (
            <input value={vals[k] ?? ""} placeholder={`{{start.${k}}}`}
              onChange={(e) => setVals({ ...vals, [k]: e.target.value })} />
          )}
        </div>
      ))}
      <label className="row" style={{ gap: 6, marginTop: 10, cursor: "pointer" }}>
        <input type="checkbox" checked={deliver}
          onChange={(e) => setDeliver(e.target.checked)} />
        Send the run report via configured notifiers when done
      </label>
      <div className="row spread" style={{ marginTop: 14 }}>
        <span className="muted small">Runs start on the server — no browser needed.</span>
        <span className="row">
          <button onClick={onClose}>Close</button>
          <button className="primary" disabled={busy} onClick={create}>
            <Icon name="clock" /> Add schedule</button>
        </span>
      </div>
    </Modal>
  );
}

/* Run dialog: detects {{start.*}} inputs used by the flow and renders one
   labeled field per input (repo inputs become a repo picker); values are
   remembered per flow. Raw JSON stays available for anything unusual. */
function RunModal({ flowId, nodes, repos, busy, onClose, onStart }: {
  flowId: string; nodes: FlowNode[]; repos: Repo[]; busy: boolean;
  onClose: () => void; onStart: (inputs: Record<string, string>) => void;
}) {
  const keys = useMemo(() => {
    const found = new Set<string>();
    const re = /\{\{\s*start\.([A-Za-z_][\w]*)/g;
    const text = JSON.stringify(nodes.map((n) => n.config));
    for (let m = re.exec(text); m; m = re.exec(text)) found.add(m[1]);
    return [...found];
  }, [nodes]);

  const storageKey = `cf-run-${flowId}`;
  const [vals, setVals] = useState<Record<string, string>>(() => {
    try { return JSON.parse(localStorage.getItem(storageKey) ?? "{}"); } catch { return {}; }
  });
  const [rawMode, setRawMode] = useState(keys.length === 0);
  const [raw, setRaw] = useState("{}");

  const start = () => {
    let inputs: Record<string, string>;
    if (rawMode) {
      try { inputs = JSON.parse(raw || "{}"); }
      catch { toast("Inputs must be valid JSON", "error"); return; }
    } else {
      inputs = Object.fromEntries(keys.map((k) => [k, vals[k] ?? ""]));
      localStorage.setItem(storageKey, JSON.stringify(inputs));
    }
    onStart(inputs);
  };

  return (
    <Modal title="Run workflow" onClose={onClose}>
      {!rawMode && keys.map((k) => (
        <div key={k}>
          <label>{k.replace(/_/g, " ")}</label>
          {k.toLowerCase().includes("repo") && repos.length > 0 ? (
            <select value={vals[k] ?? ""}
              onChange={(e) => setVals({ ...vals, [k]: e.target.value })}>
              <option value="">choose a repository…</option>
              {repos.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
            </select>
          ) : (
            <input value={vals[k] ?? ""} placeholder={`{{start.${k}}}`}
              onChange={(e) => setVals({ ...vals, [k]: e.target.value })} />
          )}
        </div>
      ))}
      {!rawMode && keys.length === 0 && (
        <div className="muted small">This flow takes no inputs.</div>
      )}
      {rawMode && <>
        <label>Inputs (JSON)</label>
        <textarea rows={4} className="mono" value={raw}
          onChange={(e) => setRaw(e.target.value)}
          placeholder='{"repo_id": "…", "goal": "…"}' />
      </>}
      <div className="row spread" style={{ marginTop: 14 }}>
        <button className="ghost small" onClick={() => setRawMode(!rawMode)}>
          {rawMode ? "Use form" : "Edit as JSON"}</button>
        <span className="row">
          <button onClick={onClose}>Cancel</button>
          <button className="primary" disabled={busy} onClick={start}>
            <Icon name="play" /> Start run</button>
        </span>
      </div>
    </Modal>
  );
}

/* ================= run activity console ================= */

interface ActivityLine { id: string; ts: number; kind: "ok" | "err" | "warn" | "info"; text: string }

/* One event-bus item → one human log line. flow.* events are matched to this
   run; workflow.* (the inner coding engine) transitions that fire while the
   run executes are shown too, tagged with their workflow id. */
function describeEvent(e: BusEvent, runId: string, startedAt: number): ActivityLine | null {
  const line = (kind: ActivityLine["kind"], text: string): ActivityLine =>
    ({ id: e.id, ts: e.ts, kind, text });
  if (e.topic.startsWith("flow.")) {
    if (e.run_id !== runId) return null;
    if (e.topic === "flow.started") return line("info", `run started — ${e.flow_name ?? ""}`);
    if (e.topic === "flow.resumed") return line("info", "run resumed");
    if (e.topic === "flow.paused") return line("warn", "run paused — will stop at the next step boundary");
    if (e.topic === "flow.node.retry")
      return line("warn", `${e.node_id} failed (attempt ${e.attempt}/${e.max_attempts}) — retrying${e.error ? `: ${e.error}` : ""}`);
    if (e.topic === "flow.node.started") return line("info", `${e.node_id} started (${e.type})`);
    if (e.topic === "flow.node.finished")
      return line("ok", `${e.node_id} ${e.status ?? "done"}${e.detail ? ` — ${e.detail}` : ""}`);
    if (e.topic === "flow.awaiting_approval")
      return line("warn", `waiting for approval — ${e.message || e.node_id}`);
    if (e.topic === "flow.finished")
      return line(e.status === "completed" ? "ok" : "err",
        `run ${e.status}${e.error ? ` — ${e.error}` : ""}`);
    return null;
  }
  if (e.topic.startsWith("workflow.") && e.ts >= startedAt) {
    const wf = `coding workflow ${e.workflow_id ?? ""}`;
    if (e.topic === "workflow.transition") {
      const kind = e.to_state === "FAILED" ? "err"
        : e.to_state === "COMPLETED" ? "ok"
        : (e.to_state ?? "").startsWith("AWAITING") ? "warn" : "info";
      return line(kind, `${wf}: ${e.to_state}${e.detail ? ` — ${e.detail}` : ""}`);
    }
    if (e.topic === "workflow.progress")
      return line(String(e.detail ?? "").includes("FAILED") ? "err" : "info",
        `${wf}: ${e.detail ?? ""}`);
    if (e.topic === "workflow.awaiting_approval")
      return line("warn", `${wf}: awaiting ${e.gate} approval`);
    if (e.topic === "workflow.completed") return line("ok", `${wf}: completed`);
  }
  return null;
}

/* Union by event id, oldest first, capped — the log can be fed from both the
   seed fetch and the push stream, and neither may duplicate the other. */
function mergeEvents(cur: BusEvent[], more: BusEvent[], cap = 600): BusEvent[] {
  if (!more.length) return cur;
  const seen = new Set(cur.map((e) => e.id));
  const fresh = more.filter((e) => !seen.has(e.id));
  if (!fresh.length) return cur;
  const all = cur.concat(fresh).sort((a, b) => a.ts - b.ts);
  return all.length > cap ? all.slice(all.length - cap) : all;
}

function ActivityLog({ run }: { run: FlowRun }) {
  const [events, setEvents] = useState<BusEvent[]>([]);
  const [open, setOpen] = useLocalStorage("cf-activity-open", "1");
  const boxRef = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);

  const live = !["completed", "failed", "rejected", "cancelled"].includes(run.status);

  // Seeded from the ring buffer once, then fed by the push stream. The old
  // loop re-fetched 300 events every second for as long as a run was open —
  // the single busiest request in the whole API. The 1 s poll remains only as
  // the fallback when the stream is unavailable.
  const load = () =>
    api.get<BusEvent[]>("/api/events?limit=300").then((evs) =>
      setEvents((cur) => mergeEvents(cur, evs))).catch(() => {});
  useLiveRefresh(load, { topics: [], fallbackMs: 1000, safetyMs: 60000,
    enabled: live, filter: () => false }, [run.id]);
  useEffect(() => { if (!live) load(); }, [run.id]);  // eslint-disable-line
  useLiveEvents(["flow.", "workflow."], (e) => {
    if (live) setEvents((cur) => mergeEvents(cur, [e]));
  }, [live]);

  const lines = useMemo(() => {
    const out: ActivityLine[] = [];
    const seen = new Set<string>();
    for (const e of events) {
      const l = describeEvent(e, run.id, run.started_at);
      if (l && !seen.has(l.id)) { seen.add(l.id); out.push(l); }
    }
    return out.sort((a, b) => a.ts - b.ts);
  }, [events, run.id, run.started_at]);

  // stay pinned to the newest line unless the user scrolled up
  useEffect(() => {
    const el = boxRef.current;
    if (el && pinned.current) el.scrollTop = el.scrollHeight;
  }, [lines.length, open]);

  return (
    <div className={`card activity ${open === "1" ? "" : "collapsed"}`}>
      <div className="row spread ctx-head" onClick={() => setOpen(open === "1" ? "0" : "1")}>
        <span className="row" style={{ gap: 8 }}>
          <Icon name={open === "1" ? "chevron-down" : "chevron-right"} size={14} />
          <strong>Activity</strong>
          {live && <Icon name="loader" spin size={13} />}
          <span className="badge">{lines.length}</span>
        </span>
        <span className="small muted">live log of every node and coding-workflow step</span>
      </div>
      {open === "1" && (
        <div className="activity-box" ref={boxRef}
          onScroll={(e) => {
            const el = e.currentTarget;
            pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 32;
          }}>
          {lines.map((l) => (
            <div key={l.id} className={`activity-line ${l.kind}`}>
              <span className="ts">{new Date(l.ts * 1000).toLocaleTimeString()}</span>
              <span className="dot" />
              <span className="txt">{l.text}</span>
            </div>
          ))}
          {lines.length === 0 && (
            <div className="muted small" style={{ padding: 6 }}>
              {live ? "Waiting for activity…" : "No recorded activity for this run — the "
                + "event feed keeps the most recent 500 events."}
            </div>
          )}
          {live && lines.length > 0 && (
            <div className="activity-line info">
              <span className="ts" /><Icon name="loader" spin size={11} />
              <span className="txt muted">working…</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/* ================= run monitor ================= */

const fmtTok = (n: number) =>
  n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);

/* Costed execution trace (GET /api/flow-runs/{id}/trace): per-node duration
   plus the LLM calls/tokens/cost the node incurred. Collapsed by default. */
function RunTraceCard({ runId, status }: { runId: string; status: string }) {
  const [trace, setTrace] = useState<RunTrace | null>(null);

  const running = !["completed", "failed", "rejected", "cancelled"].includes(status);
  const load = () => api.get<RunTrace>(`/api/flow-runs/${runId}/trace`)
    .then(setTrace).catch(() => {});
  // refreshed as nodes finish while the run is live; one final fetch after
  useLiveRefresh(load, { topics: ["flow.node."], fallbackMs: 3000, safetyMs: 30000,
    enabled: running, filter: (e) => e.run_id === runId }, [runId]);
  useEffect(() => { if (!running) load(); }, [runId, status]);  // eslint-disable-line

  if (!trace) return null;
  const executed = trace.steps.filter((s) =>
    !["pending", "skipped"].includes(s.status));

  return (
    <details className="card" style={{ marginTop: 12 }}>
      <summary style={{ cursor: "pointer" }}>
        <strong>Trace</strong>
        <span className="small muted">
          {" "}{trace.llm_totals.calls} LLM call{trace.llm_totals.calls === 1 ? "" : "s"}
          {" · "}{fmtTok(trace.llm_totals.prompt_tokens + trace.llm_totals.completion_tokens)} tokens
          {trace.llm_totals.cost > 0 && ` · ~$${trace.llm_totals.cost.toFixed(4)}`}
        </span>
      </summary>
      <table style={{ marginTop: 8 }}>
        <thead><tr><th>Node</th><th>Status</th><th>Duration</th>
          <th>LLM calls</th><th>Tokens</th><th>Est. cost</th></tr></thead>
        <tbody>
          {executed.map((s) => (
            <tr key={s.node_id}>
              <td>{s.label || s.node_id}
                <span className="muted small"> {s.type}</span></td>
              <td><span className={`badge ${statusBadge[s.status] ??
                (s.status === "done" ? "green" : "")}`}>{s.status}</span></td>
              <td className="small">{s.duration_ms ? `${s.duration_ms} ms` : "—"}</td>
              <td className="small">{s.llm ? s.llm.calls : "—"}</td>
              <td className="small">{s.llm
                ? fmtTok(s.llm.prompt_tokens + s.llm.completion_tokens) : "—"}</td>
              <td className="small">{s.llm && s.llm.cost > 0
                ? `$${s.llm.cost.toFixed(4)}` : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="muted small" style={{ marginTop: 6 }}>{trace.note}</div>
    </details>
  );
}

/* Surfaces a running coding_workflow node's approval gate at the top of the
   run monitor, so gates are approvable without hunting for the node. The
   child workflow id lands in the run context as soon as the node creates it. */
function ChildGateBanner({ workflowId, onReview }: {
  workflowId: string; onReview: () => void;
}) {
  const [wf, setWf] = useState<Workflow | null>(null);

  useLiveRefresh(() => {
    api.get<Workflow>(`/api/workflows/${workflowId}`).then(setWf).catch(() => {});
  }, { topics: ["workflow.transition", "workflow.awaiting_approval"], fallbackMs: 1500,
       safetyMs: 20000, filter: (e) => e.workflow_id === workflowId }, [workflowId]);

  if (!wf || !wf.state.startsWith("AWAITING")) return null;
  const gate = wf.state === "AWAITING_PLAN_APPROVAL"
    ? { label: "implementation plan", action: "approve-plan" }
    : wf.state === "AWAITING_DIFF_APPROVAL"
      ? { label: "generated diff", action: "approve-diff" }
      : { label: "pull request", action: "approve-pr" };
  return (
    <div className="callout warn">
      <strong>Approval needed — {gate.label}</strong>
      <div className="small" style={{ margin: "4px 0" }}>
        coding workflow: {wf.goal.slice(0, 120)}</div>
      <div className="row">
        <button className="success"
          onClick={() => api.post(`/api/workflows/${wf.id}/${gate.action}`)
            .then(() => toast(`${gate.label} approved`, "success"))
            .catch((e) => toast(e, "error"))}>
          <Icon name="check" /> Approve</button>
        <button className="danger" onClick={async () => {
          const reason = await promptDialog("Why reject?", { confirmLabel: "Reject",
            danger: true, placeholder: "Reason (optional, recorded with the decision)" });
          if (reason === null) return;             // cancelled — do not reject
          api.post(`/api/workflows/${wf.id}/reject`, { reason })
            .catch((e) => toast(e, "error"));
        }}>Reject</button>
        <button className="ghost" onClick={onReview}>Review details</button>
      </div>
    </div>
  );
}

function RunMonitor({ runId, nodeTypes, onBack, onRun }: {
  runId: string; nodeTypes: NodeType[]; onBack: () => void;
  onRun: (runId: string) => void;
}) {
  const [run, setRun] = useState<FlowRun | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const [note, setNote] = useState("");
  // bumped when the run is resumed so polling restarts after it stopped
  // on the terminal (failed) status
  const [pollEpoch, setPollEpoch] = useState(0);
  const nodeMeta = useMemo(() => metaFor(nodeTypes), [nodeTypes]);

  // Refreshed by this run's own flow.* events; the 1 s poll is the fallback
  // for when the push stream is unavailable. Polling stops once the run is
  // terminal — otherwise a tab left open on a finished run polls forever.
  const terminal = !!run && ["completed", "failed", "rejected", "cancelled"]
    .includes(run.status);
  const loadRun = () =>
    api.get<FlowRun>(`/api/flow-runs/${runId}`).then(setRun).catch(() => {});
  useLiveRefresh(loadRun, { topics: ["flow."], fallbackMs: 1000, safetyMs: 15000,
    enabled: !terminal, filter: (e) => e.run_id === runId }, [runId]);
  // a resume bumps the epoch: fetch once so a terminal run turns live again
  useEffect(() => { if (pollEpoch) loadRun(); }, [pollEpoch]);  // eslint-disable-line

  if (!run) {
    return <div><Skeleton h={30} w={340} /><div style={{ marginTop: 12 }}>
      <Skeleton h={420} /></div></div>;
  }
  const sel = selected[0] ?? "";
  const output = sel ? run.context[sel] : null;
  // a coding_workflow node's output points at the inner engine run — render
  // the full approval console (plan/diff/PR gates) inline instead of raw JSON
  const workflowId = output && typeof output.workflow_id === "string"
    ? output.workflow_id : "";

  return (
    <div>
      <div className="studio-bar">
        <button className="ghost" onClick={onBack}><Icon name="arrow-left" /></button>
        <strong>{run.flow_name}</strong>
        <span className="small muted">run {run.id} · v{run.flow_version}</span>
        <span className={`badge ${statusBadge[run.status] ?? ""}`}>{run.status}</span>
        <span style={{ flex: 1 }} />
        {!["completed", "failed", "rejected", "cancelled"].includes(run.status) ? (
          <>
            {run.status === "running" && (
              <button title="stop at the next step boundary — the step in flight finishes and checkpoints first"
                onClick={() => api.post(`/api/flow-runs/${runId}/pause`)
                  .then(() => toast("Run will pause at the next step boundary"))
                  .catch((e) => toast(e, "error"))}>
                <Icon name="pause" /> Pause</button>
            )}
            {run.status === "paused" && (
              <button className="primary" title="continue from where the run stopped"
                onClick={async () => {
                  try {
                    await api.post(`/api/flow-runs/${runId}/resume`);
                    toast("Run resumed", "success");
                    setPollEpoch((e) => e + 1);
                  } catch (e) { toast(e, "error"); }
                }}><Icon name="play" /> Resume</button>
            )}
            <button className="danger"
              onClick={() => api.post(`/api/flow-runs/${runId}/cancel`)
                .then(() => toast("Run cancelled")).catch((e) => toast(e, "error"))}>
              Cancel</button>
          </>
        ) : (
          <>
            {run.status === "failed" && (
              <button className="primary" title="re-run the failed node, keeping every completed step"
                onClick={async () => {
                  try {
                    await api.post(`/api/flow-runs/${runId}/resume`);
                    toast("Run resumed from the failed step", "success");
                    setPollEpoch((e) => e + 1);
                  } catch (e) { toast(e, "error"); }
                }}><Icon name="play" /> Resume</button>
            )}
            <button title="open the shareable client report (signed 30-day link)"
              onClick={async () => {
                try {
                  const r = await api.post<{ url: string }>(
                    `/api/flow-runs/${runId}/report/link`);
                  window.open(r.url, "_blank");
                } catch (e) { toast(e, "error"); }
              }}><Icon name="file" /> Report</button>
            <button onClick={async () => {
              try {
                const r = await api.post<FlowRun>(`/api/flows/${run.flow_id}/run`,
                  { inputs: run.inputs });
                toast("Run restarted with the same inputs", "success");
                onRun(r.id);
              } catch (e) { toast(e, "error"); }
            }}><Icon name="redo" /> Restart</button>
          </>
        )}
      </div>

      {run.error && <div className="callout err">{run.error}</div>}

      {run.status === "running" && (() => {
        // a coding_workflow node mid-execution: its child workflow id is in
        // the run context — surface the child's approval gates up here
        const nid = Object.keys(run.node_states).find((k) =>
          run.node_states[k]?.status === "running"
          && typeof run.context[k]?.workflow_id === "string");
        return nid ? <ChildGateBanner
          workflowId={run.context[nid].workflow_id as string}
          onReview={() => setSelected([nid])} /> : null;
      })()}

      {run.status === "waiting_approval" && run.waiting && (
        <div className="callout warn">
          <strong>Approval needed — {run.waiting.label}</strong>
          <div style={{ margin: "6px 0" }}>{run.waiting.message}</div>
          <div className="row">
            <input style={{ flex: 1 }} placeholder="note (optional)" value={note}
              onChange={(e) => setNote(e.target.value)} />
            <button className="success"
              onClick={() => api.post(`/api/flow-runs/${runId}/approve`, { note })
                .catch((e) => toast(e, "error"))}>
              <Icon name="check" /> Approve</button>
            <button className="danger"
              onClick={() => api.post(`/api/flow-runs/${runId}/reject`, { reason: note })
                .catch((e) => toast(e, "error"))}>Reject</button>
          </div>
        </div>
      )}

      <div className="flow-shell with-context">
        <FlowCanvas nodes={run.nodes} edges={run.edges} selected={selected}
          states={run.node_states} nodeMeta={nodeMeta} readOnly
          onSelect={(ids) => setSelected(ids.slice(0, 1))} />
        <div className={`flow-config${workflowId ? " wide" : ""}`}>
          {!sel && <div className="muted small">
            Click a node to inspect its output. Inputs:
            <pre className="small">{JSON.stringify(run.inputs, null, 2)}</pre>
            {(run.flow_context?.length ?? 0) > 0 && <>
              Workflow context:
              <ContextChips sources={run.flow_context ?? []} />
            </>}
          </div>}
          {sel && <>
            <strong>{sel}</strong>{" "}
            <span className="badge">{run.node_states[sel]?.status}</span>
            {run.node_states[sel]?.duration_ms !== undefined && (
              <span className="small muted"> {run.node_states[sel].duration_ms} ms</span>
            )}
            {run.node_states[sel]?.error && (
              <div className="callout err small">{run.node_states[sel].error}</div>
            )}
            {workflowId ? (
              <>
                <WorkflowDetail workflowId={workflowId} />
                <details style={{ marginTop: 8 }}>
                  <summary className="small muted">raw node output</summary>
                  <pre className="small" style={{ whiteSpace: "pre-wrap",
                    overflow: "auto", maxHeight: 300 }}>
                    {JSON.stringify(output, null, 2)}
                  </pre>
                </details>
              </>
            ) : (
              <pre className="small" style={{ whiteSpace: "pre-wrap", overflow: "auto",
                maxHeight: 500 }}>
                {output ? JSON.stringify(output, null, 2) : "(no output yet)"}
              </pre>
            )}
          </>}
        </div>
      </div>

      <RunTraceCard runId={run.id} status={run.status} />
      <ActivityLog run={run} />
    </div>
  );
}
