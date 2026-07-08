import { useEffect, useMemo, useRef, useState } from "react";
import { api, FlowDef, FlowEdge, FlowNode, FlowRun, FlowTemplate, NodeType } from "../api";

/* Workflow Studio: flow list + template gallery, a drag-and-drop designer over
   the node/edge model, and a live run monitor with approval gates.
   All logic lives server-side; this file only edits and displays the graph. */

type View = { kind: "list" } | { kind: "edit"; flowId: string }
  | { kind: "run"; runId: string };

const CATEGORY_ORDER = ["flow", "agent", "code", "knowledge", "connector"];

const statusBadge: Record<string, string> = {
  completed: "green", running: "blue", waiting_approval: "yellow",
  failed: "red", rejected: "red", cancelled: "",
};

export default function Flows() {
  const [view, setView] = useState<View>({ kind: "list" });
  const [nodeTypes, setNodeTypes] = useState<NodeType[]>([]);

  useEffect(() => {
    api.get<NodeType[]>("/api/flows/node-types").then(setNodeTypes).catch(() => {});
  }, []);

  if (view.kind === "edit")
    return <Designer flowId={view.flowId} nodeTypes={nodeTypes}
      onBack={() => setView({ kind: "list" })}
      onRun={(runId) => setView({ kind: "run", runId })} />;
  if (view.kind === "run")
    return <RunMonitor runId={view.runId} nodeTypes={nodeTypes}
      onBack={() => setView({ kind: "list" })} />;
  return <FlowList onEdit={(id) => setView({ kind: "edit", flowId: id })}
    onRun={(runId) => setView({ kind: "run", runId })} />;
}

/* ---------------- list + templates + runs ---------------- */

function FlowList({ onEdit, onRun }: {
  onEdit: (flowId: string) => void; onRun: (runId: string) => void;
}) {
  const [flows, setFlows] = useState<FlowDef[]>([]);
  const [templates, setTemplates] = useState<FlowTemplate[]>([]);
  const [runs, setRuns] = useState<FlowRun[]>([]);

  const refresh = () => {
    api.get<FlowDef[]>("/api/flows").then(setFlows).catch(() => {});
    api.get<FlowRun[]>("/api/flow-runs").then(setRuns).catch(() => {});
  };
  useEffect(() => {
    refresh();
    api.get<FlowTemplate[]>("/api/flows/library").then(setTemplates).catch(() => {});
    const t = setInterval(refresh, 3000);
    return () => clearInterval(t);
  }, []);

  const install = async (tid: string) => {
    try {
      const flow = await api.post<FlowDef>(`/api/flows/library/${tid}/install`);
      onEdit(flow.id);
    } catch (e) { alert(e); }
  };

  const create = async () => {
    try {
      const flow = await api.post<FlowDef>("/api/flows", {
        name: "New workflow",
        nodes: [{ id: "start", type: "start", label: "Start", x: 60, y: 200, config: {} },
                { id: "end", type: "end", label: "End", x: 460, y: 200, config: {} }],
        edges: [{ source: "start", target: "end" }],
      });
      onEdit(flow.id);
    } catch (e) { alert(e); }
  };

  const remove = async (f: FlowDef) => {
    if (!confirm(`Delete workflow "${f.name}" and its history?`)) return;
    try { await api.del(`/api/flows/${f.id}`); refresh(); } catch (e) { alert(e); }
  };

  return (
    <div>
      <div className="row spread">
        <h1>Workflow Studio</h1>
        <button className="primary" onClick={create}>+ New workflow</button>
      </div>

      {flows.length > 0 && <>
        <h2>Your workflows</h2>
        <div className="grid cols3">
          {flows.map((f) => (
            <div key={f.id} className="card">
              <div className="row spread">
                <strong>{f.name}</strong>
                <span className="badge blue">v{f.version}</span>
              </div>
              <div className="small muted" style={{ margin: "6px 0" }}>
                {f.description || `${f.node_count} node(s)`}
              </div>
              <div className="row">
                <button className="primary" onClick={() => onEdit(f.id)}>Open</button>
                <button onClick={() => remove(f)}>Delete</button>
              </div>
            </div>
          ))}
        </div>
      </>}

      <h2>Template library</h2>
      <div className="grid cols3">
        {templates.map((t) => (
          <div key={t.id} className="card">
            <strong>{t.name}</strong>
            <div className="small muted" style={{ margin: "6px 0" }}>{t.description}</div>
            <div className="row spread">
              <span className="small muted">
                inputs: {t.inputs.join(", ") || "none"} · {t.node_count} nodes
              </span>
              <button onClick={() => install(t.id)}>Install</button>
            </div>
          </div>
        ))}
      </div>

      {runs.length > 0 && <>
        <h2>Recent runs</h2>
        {runs.map((r) => (
          <div key={r.id} className="card" style={{ cursor: "pointer" }}
            onClick={() => onRun(r.id)}>
            <div className="row spread">
              <span><strong>{r.flow_name}</strong>
                <span className="small muted"> v{r.flow_version} · {r.id}</span></span>
              <span className="row">
                <span className="small muted">{r.nodes_done}/{r.nodes_total} nodes</span>
                <span className={`badge ${statusBadge[r.status] ?? ""}`}>{r.status}</span>
              </span>
            </div>
            {r.error && <div className="small error-text">{r.error}</div>}
          </div>
        ))}
      </>}
    </div>
  );
}

/* ---------------- shared canvas ---------------- */

function edgePath(a: FlowNode, b: FlowNode): string {
  const x1 = a.x + 170, y1 = a.y + 28, x2 = b.x, y2 = b.y + 28;
  const dx = Math.max(40, Math.abs(x2 - x1) / 2);
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
}

function Canvas({ nodes, edges, selected, states, onSelect, onMove, connecting,
  onPortClick, onNodeClickForConnect, onEdgeClick }: {
  nodes: FlowNode[]; edges: FlowEdge[]; selected: string;
  states?: Record<string, { status: string }>;
  onSelect: (id: string) => void;
  onMove?: (id: string, x: number, y: number) => void;
  connecting?: string;
  onPortClick?: (id: string) => void;
  onNodeClickForConnect?: (id: string) => void;
  onEdgeClick?: (index: number) => void;
}) {
  const drag = useRef<{ id: string; dx: number; dy: number } | null>(null);
  const canvasRef = useRef<HTMLDivElement>(null);

  const pointerMove = (e: React.PointerEvent) => {
    if (!drag.current || !onMove || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    onMove(drag.current.id,
      Math.max(0, e.clientX - rect.left - drag.current.dx),
      Math.max(0, e.clientY - rect.top - drag.current.dy));
  };

  return (
    <div className="flow-canvas-wrap">
      <div className="flow-canvas" ref={canvasRef}
        onPointerMove={pointerMove}
        onPointerUp={() => { drag.current = null; }}
        onClick={(e) => { if (e.target === canvasRef.current) onSelect(""); }}>
        <svg width="2000" height="1400"
          style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
          {edges.map((e, i) => {
            const a = nodes.find((n) => n.id === e.source);
            const b = nodes.find((n) => n.id === e.target);
            if (!a || !b) return null;
            const mx = (a.x + 170 + b.x) / 2, my = (a.y + b.y) / 2 + 24;
            return (
              <g key={i} style={{ pointerEvents: onEdgeClick ? "stroke" : "none" }}>
                <path d={edgePath(a, b)} fill="none"
                  stroke={e.when === "true" ? "var(--green)"
                    : e.when === "false" ? "var(--red)" : "var(--border)"}
                  strokeWidth={onEdgeClick ? 6 : 1.5} strokeOpacity={onEdgeClick ? 0 : 1}
                  style={{ cursor: "pointer", pointerEvents: "stroke" }}
                  onClick={() => onEdgeClick && onEdgeClick(i)} />
                <path d={edgePath(a, b)} fill="none"
                  stroke={e.when === "true" ? "var(--green)"
                    : e.when === "false" ? "var(--red)" : "var(--fg2)"}
                  strokeWidth={1.5} />
                {e.when && <text className="edge-label" x={mx} y={my}>{e.when}</text>}
              </g>
            );
          })}
        </svg>
        {nodes.map((n) => {
          const st = states?.[n.id]?.status ?? "";
          return (
            <div key={n.id}
              className={`flow-node ${selected === n.id ? "selected" : ""} ${st ? `st-${st}` : ""}`}
              style={{ left: n.x, top: n.y }}
              onPointerDown={(e) => {
                if (!onMove) return;
                const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
                drag.current = { id: n.id, dx: e.clientX - rect.left, dy: e.clientY - rect.top };
              }}
              onClick={(e) => {
                e.stopPropagation();
                if (connecting && onNodeClickForConnect) onNodeClickForConnect(n.id);
                else onSelect(n.id);
              }}>
              <div className="nt">{n.type}{st && ` · ${st}`}</div>
              <div className="nl">{n.label || n.id}</div>
              {onPortClick && n.type !== "end" && (
                <div className={`flow-port ${connecting === n.id ? "connecting" : ""}`}
                  title="connect to…"
                  onClick={(e) => { e.stopPropagation(); onPortClick(n.id); }}>→</div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ---------------- designer ---------------- */

function Designer({ flowId, nodeTypes, onBack, onRun }: {
  flowId: string; nodeTypes: NodeType[];
  onBack: () => void; onRun: (runId: string) => void;
}) {
  const [flow, setFlow] = useState<FlowDef | null>(null);
  const [nodes, setNodes] = useState<FlowNode[]>([]);
  const [edges, setEdges] = useState<FlowEdge[]>([]);
  const [name, setName] = useState("");
  const [selected, setSelected] = useState("");
  const [connecting, setConnecting] = useState("");
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [showRunDialog, setShowRunDialog] = useState(false);
  const [runInputs, setRunInputs] = useState("{}");

  useEffect(() => {
    api.get<FlowDef>(`/api/flows/${flowId}`).then((f) => {
      setFlow(f); setNodes(f.nodes); setEdges(f.edges); setName(f.name);
    }).catch((e) => alert(e));
  }, [flowId]);

  const byCategory = useMemo(() => {
    const groups: Record<string, NodeType[]> = {};
    nodeTypes.forEach((t) => { (groups[t.category] ??= []).push(t); });
    return groups;
  }, [nodeTypes]);

  const spec = nodeTypes.find((t) => t.type === nodes.find((n) => n.id === selected)?.type);
  const node = nodes.find((n) => n.id === selected);

  const addNode = (t: NodeType) => {
    const base = t.type.replace("agent.", "");
    let id = base, i = 2;
    while (nodes.some((n) => n.id === id)) id = `${base}${i++}`;
    const config: Record<string, unknown> = {};
    t.fields.forEach((f) => { if (f.default !== "") config[f.name] = f.default; });
    setNodes([...nodes, { id, type: t.type, label: t.title, x: 260, y: 80, config }]);
    setSelected(id);
    setDirty(true);
  };

  const patchNode = (patch: Partial<FlowNode>) => {
    setNodes(nodes.map((n) => (n.id === selected ? { ...n, ...patch } : n)));
    setDirty(true);
  };

  const patchConfig = (key: string, value: unknown) => {
    if (!node) return;
    patchNode({ config: { ...node.config, [key]: value } });
  };

  const removeNode = () => {
    setNodes(nodes.filter((n) => n.id !== selected));
    setEdges(edges.filter((e) => e.source !== selected && e.target !== selected));
    setSelected("");
    setDirty(true);
  };

  const connect = (target: string) => {
    if (connecting && connecting !== target
        && !edges.some((e) => e.source === connecting && e.target === target)) {
      setEdges([...edges, { source: connecting, target }]);
      setDirty(true);
    }
    setConnecting("");
  };

  const editEdge = (index: number) => {
    const e = edges[index];
    const when = prompt(
      `Edge ${e.source} → ${e.target}\n\nCondition label ("true", "false", or empty = always).\nType "delete" to remove the edge.`,
      e.when || "");
    if (when === null) return;
    if (when.trim().toLowerCase() === "delete") {
      setEdges(edges.filter((_, i) => i !== index));
    } else {
      setEdges(edges.map((x, i) => (i === index ? { ...x, when: when.trim() } : x)));
    }
    setDirty(true);
  };

  const save = async () => {
    setBusy(true);
    try {
      const saved = await api.put<FlowDef>(`/api/flows/${flowId}`,
        { name, nodes, edges, change_note: "designer edit" });
      setFlow(saved);
      setDirty(false);
    } catch (e) { alert(e); } finally { setBusy(false); }
  };

  const run = async () => {
    let inputs: Record<string, string>;
    try { inputs = JSON.parse(runInputs || "{}"); }
    catch { alert("Inputs must be valid JSON"); return; }
    setBusy(true);
    try {
      if (dirty) await save();
      const r = await api.post<FlowRun>(`/api/flows/${flowId}/run`, { inputs });
      onRun(r.id);
    } catch (e) { alert(e); } finally { setBusy(false); }
  };

  if (!flow) return <div className="muted">Loading…</div>;

  return (
    <div>
      <div className="row" style={{ marginBottom: 10 }}>
        <button onClick={onBack}>← Back</button>
        <input style={{ flex: 1, fontWeight: 600 }} value={name}
          onChange={(e) => { setName(e.target.value); setDirty(true); }} />
        <span className="badge blue">v{flow.version}</span>
        <button className="primary" disabled={busy || !dirty} onClick={save}>
          {dirty ? "Save" : "Saved"}
        </button>
        <button className="success" disabled={busy}
          onClick={() => setShowRunDialog(!showRunDialog)}>Run…</button>
      </div>

      {showRunDialog && (
        <div className="card">
          <div className="row">
            <span className="small muted">Inputs (JSON):</span>
            <input style={{ flex: 1 }} className="mono" value={runInputs}
              onChange={(e) => setRunInputs(e.target.value)}
              placeholder='{"repo_id": "…", "goal": "…"}' />
            <button className="success" disabled={busy} onClick={run}>Start run</button>
          </div>
        </div>
      )}
      {connecting && (
        <div className="callout warn" style={{ marginBottom: 8 }}>
          Connecting from <strong>{connecting}</strong> — click a target node,
          or <button className="small" onClick={() => setConnecting("")}>cancel</button>
        </div>
      )}

      <div className="flow-shell">
        <div className="flow-palette">
          {CATEGORY_ORDER.filter((c) => byCategory[c]).map((cat) => (
            <div key={cat}>
              <h4>{cat}</h4>
              {byCategory[cat].map((t) => (
                <div key={t.type} className="palette-item" title={t.description}
                  onClick={() => addNode(t)}>{t.title}</div>
              ))}
            </div>
          ))}
        </div>

        <Canvas nodes={nodes} edges={edges} selected={selected}
          onSelect={setSelected}
          onMove={(id, x, y) => {
            setNodes((ns) => ns.map((n) => (n.id === id ? { ...n, x, y } : n)));
            setDirty(true);
          }}
          connecting={connecting}
          onPortClick={(id) => setConnecting(connecting === id ? "" : id)}
          onNodeClickForConnect={connect}
          onEdgeClick={editEdge} />

        <div className="flow-config">
          {!node && <div className="muted small">
            Select a node to configure it.<br /><br />
            · Click a palette entry to add a node<br />
            · Drag nodes to arrange them<br />
            · Click a node's → port, then a target, to connect<br />
            · Click an edge to label it (true/false) or delete it
          </div>}
          {node && spec && <>
            <div className="row spread">
              <strong>{spec.title}</strong>
              <button className="danger" onClick={removeNode}
                disabled={node.type === "start"}>Delete</button>
            </div>
            <div className="small muted">{spec.description}</div>
            <label>Label</label>
            <input value={node.label}
              onChange={(e) => patchNode({ label: e.target.value })} />
            {spec.fields.map((f) => (
              <div key={f.name}>
                <label>{f.label}{f.required ? " *" : ""}</label>
                {f.kind === "textarea"
                  ? <textarea rows={3} value={String(node.config[f.name] ?? "")}
                      onChange={(e) => patchConfig(f.name, e.target.value)} />
                  : f.kind === "bool"
                  ? <select value={String(node.config[f.name] ?? f.default)}
                      onChange={(e) => patchConfig(f.name, e.target.value === "true")}>
                      <option value="true">yes</option>
                      <option value="false">no</option>
                    </select>
                  : <input type={f.kind === "number" ? "number" : "text"}
                      value={String(node.config[f.name] ?? "")}
                      onChange={(e) => patchConfig(f.name,
                        f.kind === "number" ? Number(e.target.value) : e.target.value)} />}
                {f.help && <div className="small muted">{f.help}</div>}
              </div>
            ))}
          </>}
        </div>
      </div>
    </div>
  );
}

/* ---------------- run monitor ---------------- */

function RunMonitor({ runId, nodeTypes, onBack }: {
  runId: string; nodeTypes: NodeType[]; onBack: () => void;
}) {
  const [run, setRun] = useState<FlowRun | null>(null);
  const [selected, setSelected] = useState("");
  const [note, setNote] = useState("");

  useEffect(() => {
    const load = () =>
      api.get<FlowRun>(`/api/flow-runs/${runId}`).then(setRun).catch(() => {});
    load();
    const t = setInterval(load, 1000);
    return () => clearInterval(t);
  }, [runId]);

  if (!run) return <div className="muted">Loading…</div>;
  const output = selected ? run.context[selected] : null;

  return (
    <div>
      <div className="row" style={{ marginBottom: 10 }}>
        <button onClick={onBack}>← Back</button>
        <strong>{run.flow_name}</strong>
        <span className="small muted">run {run.id} · v{run.flow_version}</span>
        <span className={`badge ${statusBadge[run.status] ?? ""}`}>{run.status}</span>
        <span style={{ flex: 1 }} />
        {!["completed", "failed", "rejected", "cancelled"].includes(run.status) && (
          <button className="danger"
            onClick={() => api.post(`/api/flow-runs/${runId}/cancel`)}>Cancel</button>
        )}
      </div>

      {run.error && <div className="callout err">{run.error}</div>}

      {run.status === "waiting_approval" && run.waiting && (
        <div className="callout warn">
          <strong>Approval needed — {run.waiting.label}</strong>
          <div style={{ margin: "6px 0" }}>{run.waiting.message}</div>
          <div className="row">
            <input style={{ flex: 1 }} placeholder="note (optional)" value={note}
              onChange={(e) => setNote(e.target.value)} />
            <button className="success"
              onClick={() => api.post(`/api/flow-runs/${runId}/approve`, { note })}>
              Approve
            </button>
            <button className="danger"
              onClick={() => api.post(`/api/flow-runs/${runId}/reject`,
                { reason: note })}>Reject</button>
          </div>
        </div>
      )}

      <div className="flow-shell">
        <Canvas nodes={run.nodes} edges={run.edges} selected={selected}
          states={run.node_states} onSelect={setSelected} />
        <div className="flow-config">
          {!selected && <div className="muted small">
            Click a node to inspect its output. Inputs:
            <pre className="small">{JSON.stringify(run.inputs, null, 2)}</pre>
          </div>}
          {selected && <>
            <strong>{selected}</strong>{" "}
            <span className="badge">{run.node_states[selected]?.status}</span>
            {run.node_states[selected]?.duration_ms !== undefined && (
              <span className="small muted"> {run.node_states[selected].duration_ms} ms</span>
            )}
            {run.node_states[selected]?.error && (
              <div className="callout err small">{run.node_states[selected].error}</div>
            )}
            <pre className="small" style={{ whiteSpace: "pre-wrap", overflow: "auto",
              maxHeight: 500 }}>
              {output ? JSON.stringify(output, null, 2) : "(no output yet)"}
            </pre>
          </>}
        </div>
      </div>
    </div>
  );
}
