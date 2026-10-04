import { useState } from "react";
import { api, Repo, Snippet } from "../api";
import { toast } from "./ui";

export default function Search({ repo }: { repo: Repo | null }) {
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<Snippet[]>([]);
  const [busy, setBusy] = useState(false);

  const run = async () => {
    if (!repo || !query.trim()) return;
    setBusy(true);
    try { setHits(await api.post<Snippet[]>(`/api/repos/${repo.id}/search`, { query, k: 12 })); }
    catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  if (!repo) return <div className="muted">Add a repository first.</div>;

  return (
    <div>
      <h1>Semantic Search — {repo.name}</h1>
      <div className="row" style={{ marginBottom: 14 }}>
        <input style={{ flex: 1 }} placeholder="payment retry logic…" value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && run()} />
        <button className="primary" disabled={busy} onClick={run}>Search</button>
      </div>
      {hits.map((h, i) => (
        <div key={i} className="card">
          <div className="row spread">
            <span className="mono">{h.path}:{h.start_line}-{h.end_line}</span>
            <span className="row">
              <span className="badge purple">{h.kind}</span>
              <span className="badge">{h.why}</span>
            </span>
          </div>
          <pre className="small" style={{ overflow: "auto", maxHeight: 220 }}>{h.text}</pre>
        </div>
      ))}
    </div>
  );
}
