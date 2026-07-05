import { useEffect, useState } from "react";
import { api, Repo } from "../api";

export default function Files({ repo }: { repo: Repo | null }) {
  const [files, setFiles] = useState<{ path: string; language: string; loc: number }[]>([]);
  const [filter, setFilter] = useState("");
  const [active, setActive] = useState("");
  const [content, setContent] = useState("");

  useEffect(() => {
    if (!repo) return;
    api.get<typeof files>(`/api/repos/${repo.id}/files`).then(setFiles).catch(() => {});
  }, [repo?.id]);

  useEffect(() => {
    if (!repo || !active) return;
    api.get<{ content: string }>(`/api/repos/${repo.id}/file?path=${encodeURIComponent(active)}`)
      .then((r) => setContent(r.content)).catch((e) => setContent(String(e)));
  }, [active]);

  if (!repo) return <div className="muted">Add a repository first.</div>;
  const visible = files.filter((f) => f.path.includes(filter)).slice(0, 500);

  return (
    <div>
      <h1>File Explorer — {repo.name}</h1>
      <div className="row" style={{ alignItems: "flex-start" }}>
        <div style={{ width: 340, flexShrink: 0 }}>
          <input style={{ width: "100%", marginBottom: 8 }} placeholder="Filter…"
            value={filter} onChange={(e) => setFilter(e.target.value)} />
          <div className="file-tree card" style={{ padding: 6 }}>
            {visible.map((f) => (
              <div key={f.path} className={`file-item ${f.path === active ? "active" : ""}`}
                onClick={() => setActive(f.path)}>
                {f.path} <span className="muted">({f.loc})</span>
              </div>
            ))}
            {visible.length === 0 && <div className="muted small">No indexed files.</div>}
          </div>
        </div>
        <div style={{ flex: 1, minWidth: 0 }}>
          {active ? (
            <div className="code-view">
              <div className="mono muted small" style={{ marginBottom: 6 }}>{active}</div>
              <pre>{content.split("\n").map((line, i) =>
                `${String(i + 1).padStart(4)}  ${line}`).join("\n")}</pre>
            </div>
          ) : <div className="muted">Select a file.</div>}
        </div>
      </div>
    </div>
  );
}
