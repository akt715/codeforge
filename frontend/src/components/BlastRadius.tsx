import { useMemo, useState } from "react";
import { api, ImpactResult, WorkflowImpact } from "../api";
import { useLiveRefresh } from "../live";
import { Icon, toast } from "./ui";

/* Blast radius: what a change can break, from the persistent code graph.

   Shown at the plan and diff gates so the approver sees the change's reach —
   who depends on the touched files, how far that ripples, whether any test
   would notice — before saying yes. The radial map puts the changed files at
   the centre and each ring one dependency hop further out. */

const LEVEL_COLOR: Record<string, string> = {
  low: "var(--green)", medium: "var(--yellow)", high: "var(--red)",
};

export function RiskGauge({ score, level, size = 92 }: {
  score: number; level: string; size?: number;
}) {
  // 180° arc gauge; the filled sweep is proportional to the score.
  const r = 36, cx = 46, cy = 46;
  const angle = Math.PI * (1 - Math.max(0, Math.min(100, score)) / 100);
  const x = cx + r * Math.cos(angle), y = cy - r * Math.sin(angle);
  const color = LEVEL_COLOR[level] ?? "var(--blue)";
  return (
    <svg width={size} height={size * 0.62} viewBox="0 0 92 57" role="img"
      aria-label={`Risk ${score} of 100, ${level}`}>
      <path d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
        fill="none" stroke="var(--bg3)" strokeWidth="9" strokeLinecap="round" />
      {score > 0 && (
        <path d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${x.toFixed(2)} ${y.toFixed(2)}`}
          fill="none" stroke={color} strokeWidth="9" strokeLinecap="round" />
      )}
      <text x={cx} y={cy - 4} textAnchor="middle" fontSize="19" fontWeight="700"
        fill="var(--fg)">{score}</text>
      <text x={cx} y={cy + 9} textAnchor="middle" fontSize="8.5" fill="var(--fg2)"
        style={{ textTransform: "uppercase", letterSpacing: "0.08em" }}>{level} risk</text>
    </svg>
  );
}

interface Placed { key: string; x: number; y: number; r: number; kind: string;
  label: string; depth: number; parent?: string }

/* Radial layout: ring = hop count; within a ring nodes are ordered by their
   parent's angle, then spread evenly — children sit near the file they reach
   the change through, and nothing overlaps. */
function layout(impact: ImpactResult, perRing = 44): { nodes: Placed[]; more: number[] } {
  const size = 460, c = size / 2;
  const rings = [0, 78, 132, 178, 214];
  const nodes: Placed[] = [];
  const angleOf: Record<string, number> = {};
  const untested = new Set(impact.untested);
  const changed = impact.changed.slice(0, 12);
  changed.forEach((f, i) => {
    const a = (2 * Math.PI * i) / Math.max(1, changed.length) - Math.PI / 2;
    const rr = changed.length === 1 ? 0 : Math.min(30, 12 + changed.length * 3);
    angleOf[f.path] = a;
    nodes.push({ key: f.path, x: c + rr * Math.cos(a), y: c + rr * Math.sin(a), r: 8,
      kind: untested.has(f.path) ? "changed-untested" : "changed",
      label: f.path, depth: 0 });
  });
  const more: number[] = [];
  const maxDepth = Math.min(4, impact.max_depth || 4);
  for (let d = 1; d <= maxDepth; d++) {
    const ring = impact.dependents.filter((x) => x.depth === d);
    const shown = ring.slice(0, perRing);
    more[d] = ring.length - shown.length;
    shown.sort((a, b) => (angleOf[a.via] ?? 0) - (angleOf[b.via] ?? 0)
      || a.path.localeCompare(b.path));
    const offset = shown.length ? (angleOf[shown[0].via] ?? 0) : 0;
    shown.forEach((dep, i) => {
      const a = offset + (2 * Math.PI * i) / shown.length;
      angleOf[dep.path] = a;
      nodes.push({ key: dep.path, x: c + rings[d] * Math.cos(a),
        y: c + rings[d] * Math.sin(a),
        r: dep.is_test ? 3.6 : 2.6 + 3.6 * (dep.centrality_pct / 100),
        kind: dep.is_test ? "test" : "dep", label: dep.path, depth: d, parent: dep.via });
    });
  }
  return { nodes, more };
}

export function ImpactMap({ impact }: { impact: ImpactResult }) {
  const { nodes, more } = useMemo(() => layout(impact), [impact]);
  const [hover, setHover] = useState<Placed | null>(null);
  const pos = useMemo(() => Object.fromEntries(nodes.map((n) => [n.key, n])), [nodes]);
  const rings = [78, 132, 178, 214].slice(0, Math.min(4, impact.max_depth || 4));
  return (
    <div className="impact-map">
      <svg viewBox="0 0 460 460" role="img"
        aria-label={`Blast radius map: ${impact.totals.transitive} dependent files`}>
        {rings.map((r, i) => (
          <g key={r}>
            <circle cx={230} cy={230} r={r} className="impact-ring" />
            <text x={230} y={230 - r - 4} className="impact-ring-label" textAnchor="middle">
              {i + 1} hop{i ? "s" : ""}{more[i + 1] ? ` · +${more[i + 1]} more` : ""}</text>
          </g>
        ))}
        {nodes.filter((n) => n.parent && pos[n.parent]).map((n) => {
          const p = pos[n.parent!];
          const lit = hover && (hover.key === n.key || hover.key === n.parent);
          return <line key={`e:${n.key}`} x1={p.x} y1={p.y} x2={n.x} y2={n.y}
            className={`impact-edge ${n.kind === "test" ? "test" : ""} ${lit ? "lit" : ""}`} />;
        })}
        {nodes.map((n) => (
          <circle key={n.key} cx={n.x} cy={n.y} r={n.r}
            className={`impact-node ${n.kind} ${hover?.key === n.key ? "hover" : ""}`}
            onMouseEnter={() => setHover(n)} onMouseLeave={() => setHover(null)}>
            <title>{n.label}{n.depth ? ` — ${n.depth} hop${n.depth > 1 ? "s" : ""}` : " (changed)"}</title>
          </circle>
        ))}
      </svg>
      <div className="impact-hover mono small">
        {hover ? <>{hover.label}<span className="muted">
          {hover.depth ? ` · ${hover.depth} hop${hover.depth > 1 ? "s" : ""} away`
            + (hover.parent ? ` via ${hover.parent.split("/").pop()}` : "")
            : " · changed"}</span></>
          : <span className="muted">hover a node to see the file</span>}
      </div>
      <div className="impact-legend small muted">
        <span><i className="dot changed" /> changed</span>
        <span><i className="dot dep" /> depends on it</span>
        <span><i className="dot test" /> test that reaches it</span>
        <span><i className="dot changed-untested" /> changed, no test reaches it</span>
      </div>
    </div>
  );
}

export function ImpactView({ impact, title = "Blast radius" }: {
  impact: ImpactResult; title?: string;
}) {
  const t = impact.totals;
  const testCmd = impact.tests.length
    ? `pytest ${impact.tests.slice(0, 20).map((x) => x.path).join(" ")}` : "";
  const hasPython = impact.tests.some((x) => x.path.endsWith(".py"));
  return (
    <div className="card impact-card">
      <div className="row spread">
        <h3 style={{ margin: 0 }}><Icon name="radar" /> {title}</h3>
        <span className="small muted">
          {impact.coverage.files_indexed} files indexed · computed in {impact.duration_ms} ms
          {!impact.coverage.git_history && " · no git history (churn/owners unavailable)"}
        </span>
      </div>
      <div className="impact-body">
        <ImpactMap impact={impact} />
        <div className="impact-side">
          <div className="row" style={{ gap: 14, alignItems: "center" }}>
            <RiskGauge score={impact.risk.score} level={impact.risk.level} />
            <div className="impact-stats">
              <div><strong>{t.direct}</strong><span>direct dependents</span></div>
              <div><strong>{t.transitive}</strong><span>files reached</span></div>
              <div><strong>{t.tests}</strong><span>tests reach it</span></div>
            </div>
          </div>
          <ul className="impact-reasons">
            {impact.risk.reasons.map((r, i) => (
              <li key={i}>{r.split("`").map((part, j) =>
                j % 2 ? <code key={j} className="inline-code">{part}</code> : part)}</li>
            ))}
          </ul>
          {impact.suggested_reviewers.length > 0 && (
            <div className="small" style={{ marginTop: 6 }}>
              <span className="muted">Knows this code: </span>
              {impact.suggested_reviewers.map((r) => (
                <span key={r.name} className="badge" style={{ marginRight: 4 }}>
                  {r.name} · {r.commits}</span>
              ))}
            </div>
          )}
          {testCmd && hasPython && (
            <div className="impact-tests small">
              <span className="muted">Tests that exercise this change:</span>
              <div className="row" style={{ gap: 6, flexWrap: "nowrap" }}>
                <code className="inline-code ellipsis" style={{ flex: 1 }}>{testCmd}</code>
                <button className="ghost" title="copy"
                  onClick={() => navigator.clipboard?.writeText(testCmd)
                    .then(() => toast("Copied", "success")).catch(() => {})}>
                  <Icon name="copy" size={13} /></button>
              </div>
            </div>
          )}
        </div>
      </div>
      <details style={{ marginTop: 8 }}>
        <summary className="small" style={{ cursor: "pointer" }}>
          Per-file detail ({impact.changed.length} changed)</summary>
        <table style={{ marginTop: 6 }}>
          <thead><tr><th>File</th><th>Direct</th><th>Reach</th><th>Tests</th>
            <th>Centrality</th><th>Churn</th><th>Changed symbols → callers</th></tr></thead>
          <tbody>
            {impact.changed.map((f) => (
              <tr key={f.path}>
                <td className="mono small">{f.path}
                  {!f.in_graph && <span className="badge" style={{ marginLeft: 6 }}>new</span>}
                  {f.in_graph && !f.is_test && f.test_count === 0 &&
                    <span className="badge red" style={{ marginLeft: 6 }}>untested</span>}
                </td>
                <td>{f.direct_dependents}</td>
                <td>{f.transitive_dependents}</td>
                <td>{f.test_count}</td>
                <td>{f.in_graph ? `${Math.round(f.centrality_pct)}th pct` : "—"}</td>
                <td>{f.churn_commits || "—"}</td>
                <td className="small">{f.symbols.length === 0 ? <span className="muted">—</span>
                  : f.symbols.slice(0, 4).map((s) => (
                    <div key={s.qualified_name}>
                      <code className="inline-code">{s.name}</code>
                      <span className="muted"> → {s.caller_count
                        ? s.caller_files.slice(0, 3).map((p) => p.split("/").pop()).join(", ")
                          + (s.caller_count > 3 ? ` +${s.caller_count - 3}` : "")
                        : "no callers outside the file"}</span>
                    </div>))}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}

/* The gate-side wrapper: loads what the workflow recorded at `stage`, and
   refreshes when the workflow moves (a diff impact appears after review). */
export function WorkflowBlastRadius({ workflowId, stage }: {
  workflowId: string; stage: "plan" | "diff";
}) {
  const [data, setData] = useState<WorkflowImpact | null>(null);
  const [error, setError] = useState("");
  useLiveRefresh(() => {
    api.get<WorkflowImpact>(`/api/workflows/${workflowId}/impact`)
      .then((d) => { setData(d); setError(""); })
      .catch((e) => setError(String(e)));
  }, { topics: ["workflow.transition"], fallbackMs: 15000, safetyMs: 120000,
       filter: (e) => e.workflow_id === workflowId }, [workflowId]);
  if (error) return null;                 // advisory: never block the gate UI
  const impact = data?.[stage];
  if (!impact) return null;
  return <ImpactView impact={impact}
    title={stage === "plan" ? "Blast radius — what the plan will touch"
      : "Blast radius — what this diff can break"} />;
}
