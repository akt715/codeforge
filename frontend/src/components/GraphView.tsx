import { useEffect, useRef, useState } from "react";
import { api, GraphData, Repo } from "../api";

const KIND_COLORS: Record<string, string> = {
  Repository: "#f778ba", Folder: "#8b949e", File: "#58a6ff", Class: "#bc8cff",
  Interface: "#d2a8ff", Function: "#3fb950", Method: "#56d364", Variable: "#d29922",
  ExternalModule: "#484f58",
};

interface SimNode { id: string; kind: string; name: string; x: number; y: number;
  vx: number; vy: number; }

export default function GraphView({ repo }: { repo: Repo | null }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [data, setData] = useState<GraphData | null>(null);
  const [center, setCenter] = useState("");
  const [selected, setSelected] = useState<SimNode | null>(null);
  const simRef = useRef<{ nodes: SimNode[]; raf: number }>({ nodes: [], raf: 0 });

  useEffect(() => {
    if (!repo) return;
    const url = `/api/repos/${repo.id}/graph?depth=2&max_nodes=250${center ? `&center=${encodeURIComponent(center)}` : ""}`;
    api.get<GraphData>(url).then(setData).catch(() => {});
  }, [repo?.id, center]);

  useEffect(() => {
    if (!data || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d")!;
    const W = (canvas.width = canvas.clientWidth * 2);
    const H = (canvas.height = 560 * 2);
    canvas.style.height = "560px";

    const nodes: SimNode[] = data.nodes.map((n, i) => ({
      ...n, x: W / 2 + 300 * Math.cos((i / data.nodes.length) * Math.PI * 2),
      y: H / 2 + 300 * Math.sin((i / data.nodes.length) * Math.PI * 2), vx: 0, vy: 0,
    }));
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const edges = data.edges.filter((e) => byId.has(e.src) && byId.has(e.dst));
    simRef.current.nodes = nodes;

    let ticks = 0;
    const step = () => {
      // simple force simulation: repulsion + spring + centering
      for (const a of nodes) {
        let fx = (W / 2 - a.x) * 0.0005, fy = (H / 2 - a.y) * 0.0005;
        for (const b of nodes) {
          if (a === b) continue;
          const dx = a.x - b.x, dy = a.y - b.y;
          const d2 = dx * dx + dy * dy + 0.01;
          if (d2 < 90000) { const f = 1200 / d2; fx += dx * f; fy += dy * f; }
        }
        a.vx = (a.vx + fx) * 0.85; a.vy = (a.vy + fy) * 0.85;
      }
      for (const e of edges) {
        const s = byId.get(e.src)!, t = byId.get(e.dst)!;
        const dx = t.x - s.x, dy = t.y - s.y;
        const d = Math.sqrt(dx * dx + dy * dy) || 1;
        const f = (d - 120) * 0.002;
        s.vx += (dx / d) * f; s.vy += (dy / d) * f;
        t.vx -= (dx / d) * f; t.vy -= (dy / d) * f;
      }
      for (const n of nodes) { n.x += n.vx; n.y += n.vy; }

      ctx.clearRect(0, 0, W, H);
      ctx.lineWidth = 1;
      for (const e of edges) {
        const s = byId.get(e.src)!, t = byId.get(e.dst)!;
        ctx.strokeStyle = e.kind === "CONTAINS" ? "#21262d" : "#30363d88";
        ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(t.x, t.y); ctx.stroke();
      }
      for (const n of nodes) {
        const r = n.kind === "Repository" ? 14 : n.kind === "File" ? 9 : 6;
        ctx.fillStyle = KIND_COLORS[n.kind] ?? "#8b949e";
        ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, Math.PI * 2); ctx.fill();
        if (["Repository", "File", "Class"].includes(n.kind) || nodes.length < 60) {
          ctx.fillStyle = "#8b949e"; ctx.font = "18px monospace";
          ctx.fillText(n.name.slice(0, 24), n.x + r + 4, n.y + 5);
        }
      }
      if (++ticks < 300) simRef.current.raf = requestAnimationFrame(step);
    };
    step();
    return () => cancelAnimationFrame(simRef.current.raf);
  }, [data]);

  const onClick = (evt: React.MouseEvent) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((evt.clientY - rect.top) / rect.height) * canvas.height;
    const hit = simRef.current.nodes.find((n) => (n.x - x) ** 2 + (n.y - y) ** 2 < 400);
    setSelected(hit ?? null);
  };

  if (!repo) return <div className="muted">Add a repository first.</div>;

  return (
    <div>
      <h1>Knowledge Graph — {repo.name}</h1>
      <div className="row" style={{ marginBottom: 10 }}>
        <input style={{ flex: 1 }} placeholder="Center on node id (click a node to see its id) — empty for overview"
          value={center} onChange={(e) => setCenter(e.target.value)} />
        <span className="muted small">{data?.nodes.length ?? 0} nodes · {data?.edges.length ?? 0} edges</span>
      </div>
      <div className="row" style={{ gap: 10, marginBottom: 8 }}>
        {Object.entries(KIND_COLORS).map(([kind, color]) => (
          <span key={kind} className="small" style={{ color }}>&#9679; {kind}</span>
        ))}
      </div>
      <canvas ref={canvasRef} className="graph" onClick={onClick} />
      {selected && (
        <div className="card" style={{ marginTop: 10 }}>
          <div className="row spread">
            <strong>{selected.name}</strong>
            <span className="badge purple">{selected.kind}</span>
          </div>
          <div className="mono small muted">{selected.id}</div>
          <button style={{ marginTop: 6 }} onClick={() => setCenter(selected.id)}>
            Center graph here
          </button>
        </div>
      )}
    </div>
  );
}
