import { useState } from "react";
import { api, Repo } from "../api";

export default function Dashboard({ repos, onChanged, onOpen }:
  { repos: Repo[]; onChanged: () => void; onOpen: (id: string) => void }) {
  const [url, setUrl] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const addRepo = async () => {
    setBusy(true); setErr("");
    try {
      const repo = await api.post<Repo>("/api/repos", { url, local_path: localPath });
      await api.post(`/api/repos/${repo.id}/runs`, { kind: "full" });
      setUrl(""); setLocalPath("");
      onChanged();
      onOpen(repo.id);
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  };

  return (
    <div>
      <h1>Repository Dashboard</h1>
      <div className="card">
        <h3>Add repository</h3>
        <div className="row">
          <input style={{ flex: 2 }} placeholder="GitHub URL (https://github.com/org/repo)"
            value={url} onChange={(e) => setUrl(e.target.value)} />
          <span className="muted">or</span>
          <input style={{ flex: 2 }} placeholder="Local path (/path/to/repo)"
            value={localPath} onChange={(e) => setLocalPath(e.target.value)} />
          <button className="primary" disabled={busy || (!url && !localPath)} onClick={addRepo}>
            {busy ? "Cloning…" : "Ingest"}
          </button>
        </div>
        {err && <div className="error-text small" style={{ marginTop: 8 }}>{err}</div>}
      </div>

      <div className="grid cols3">
        {repos.map((r) => (
          <div key={r.id} className="card" style={{ cursor: "pointer" }} onClick={() => onOpen(r.id)}>
            <div className="row spread">
              <strong>{r.name}</strong>
              <span className="badge blue">{r.default_branch}</span>
            </div>
            <div className="muted small mono" style={{ margin: "6px 0" }}>
              {r.url || r.local_path}
            </div>
            <div className="row" style={{ gap: 16 }}>
              <div className="stat"><div className="value">{r.graph?.total_nodes ?? 0}</div>
                <div className="label">nodes</div></div>
              <div className="stat"><div className="value">{r.graph?.total_edges ?? 0}</div>
                <div className="label">edges</div></div>
              <div className="stat"><div className="value">{r.embeddings ?? 0}</div>
                <div className="label">embeddings</div></div>
            </div>
            <div className="row spread">
              <span className="small muted">
                {r.last_indexed_commit ? `@ ${r.last_indexed_commit.slice(0, 8)}` : "not indexed"}
              </span>
              <span className="row" style={{ gap: 6 }}>
                <button onClick={(e) => { e.stopPropagation();
                  api.post(`/api/repos/${r.id}/sync`).then(onChanged).catch((x) => alert(x)); }}>
                  Sync
                </button>
                <button className="danger" onClick={(e) => { e.stopPropagation();
                  if (confirm(`Delete ${r.name} from the index?`))
                    api.del(`/api/repos/${r.id}`).then(onChanged); }}>
                  Delete
                </button>
              </span>
            </div>
          </div>
        ))}
        {repos.length === 0 && <div className="muted">No repositories yet — add one above.</div>}
      </div>
    </div>
  );
}
