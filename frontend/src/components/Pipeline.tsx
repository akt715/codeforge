import { useEffect, useState } from "react";
import { api, FileTask, Repo, Run } from "../api";

function fmtDur(s?: number | null): string {
  if (s == null) return "—";
  if (s < 60) return `${s}s`;
  return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
}

const STATUS_BADGE: Record<string, string> = {
  running: "blue", paused: "yellow", completed: "green", failed: "red",
  cancelled: "red", stopped: "yellow", pending: "", stopping: "yellow",
};

export default function Pipeline({ repo }: { repo: Repo | null }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<string>("");
  const [files, setFiles] = useState<FileTask[]>([]);
  const [fileFilter, setFileFilter] = useState<string>("");

  const refresh = () => {
    if (!repo) return;
    api.get<Run[]>(`/api/runs?repo_id=${repo.id}`).then((rs) => {
      setRuns(rs);
      if (rs.length && !rs.find((r) => r.id === selected)) setSelected(rs[0].id);
    }).catch(() => {});
  };

  useEffect(() => { refresh(); const t = setInterval(refresh, 1500); return () => clearInterval(t); },
    [repo?.id]);

  useEffect(() => {
    if (!selected) return;
    const load = () => api.get<FileTask[]>(
      `/api/runs/${selected}/files${fileFilter ? `?status=${fileFilter}` : ""}`)
      .then(setFiles).catch(() => {});
    load();
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, [selected, fileFilter]);

  if (!repo) return <div className="muted">Add a repository first.</div>;
  const run = runs.find((r) => r.id === selected);

  const act = (action: string) =>
    api.post(`/api/runs/${selected}/${action}`).then(refresh).catch((e) => alert(e));

  return (
    <div>
      <h1>Pipeline — {repo.name}</h1>

      <div className="row" style={{ marginBottom: 12 }}>
        <select value={selected} onChange={(e) => setSelected(e.target.value)}>
          {runs.map((r) => (
            <option key={r.id} value={r.id}>
              {r.kind} · {new Date((r as any).created_at * 1000).toLocaleString()} · {r.status}
            </option>
          ))}
        </select>
        <button className="primary" onClick={() =>
          api.post(`/api/repos/${repo.id}/runs`, { kind: "full" }).then(refresh).catch((e) => alert(e))}>
          New full run
        </button>
        <button onClick={() =>
          api.post(`/api/repos/${repo.id}/sync`).then(refresh).catch((e) => alert(e))}>
          Incremental sync
        </button>
      </div>

      {run && (
        <>
          <div className="card">
            <div className="row spread">
              <div className="row">
                <span className={`badge ${STATUS_BADGE[run.status] ?? ""}`}>{run.status}</span>
                <span className="muted small">{run.kind} run · {run.id}</span>
              </div>
              <div className="row">
                {run.status === "running" && <button onClick={() => act("pause")}>Pause</button>}
                {run.status === "paused" && <button className="success" onClick={() => act("resume")}>Resume</button>}
                {["running", "paused"].includes(run.status) && (
                  <>
                    <button onClick={() => act("stop")}>Stop</button>
                    <button className="danger" onClick={() => act("cancel")}>Cancel</button>
                  </>
                )}
                {run.failed > 0 && <button onClick={() => act("retry-failed")}>Retry failed</button>}
                <button onClick={() => act("restart")}>Restart</button>
              </div>
            </div>

            <div style={{ margin: "12px 0" }}>
              <div className="progress-outer"><div className="progress-inner"
                style={{ width: `${run.percent}%` }} /></div>
            </div>

            <div className="row" style={{ gap: 4, justifyContent: "space-between" }}>
              {[
                ["Total", run.total_files], ["Completed", run.completed],
                ["Remaining", run.remaining], ["Skipped", run.skipped],
                ["Failed", run.failed], ["Queue", run.queue_size],
                ["Files/min", run.throughput_files_per_min ?? "—"],
                ["Elapsed", fmtDur(run.elapsed_seconds)],
                ["ETA", fmtDur(run.eta_seconds)],
                ["Mem MB", run.resources?.memory_mb ?? "—"],
                ["CPU %", run.resources?.cpu_percent ?? "—"],
              ].map(([label, value]) => (
                <div className="stat" key={String(label)}>
                  <div className="value" style={{ fontSize: 17 }}>{String(value)}</div>
                  <div className="label">{label}</div>
                </div>
              ))}
            </div>

            {run.status === "running" && (
              <div className="small" style={{ marginTop: 8 }}>
                <span className="muted">Current: </span>
                <span className="mono">{run.current_file || "…"}</span>
                <span className="badge purple" style={{ marginLeft: 8 }}>{run.current_stage || "…"}</span>
              </div>
            )}
            {run.error && <div className="error-text small" style={{ marginTop: 8 }}>{run.error}</div>}
          </div>

          <div className="card">
            <div className="row spread">
              <h3 style={{ margin: 0 }}>Files</h3>
              <select value={fileFilter} onChange={(e) => setFileFilter(e.target.value)}>
                <option value="">all</option>
                {["pending", "processing", "completed", "failed", "skipped"].map((s) =>
                  <option key={s} value={s}>{s}</option>)}
              </select>
            </div>
            <table>
              <thead><tr><th>Path</th><th>Status</th><th>Attempts</th><th>ms</th><th>Error</th><th /></tr></thead>
              <tbody>
                {files.map((f) => (
                  <tr key={f.path}>
                    <td className="mono">{f.path}</td>
                    <td><span className={`badge ${f.status === "completed" ? "green"
                      : f.status === "failed" ? "red" : f.status === "skipped" ? "yellow" : ""}`}>
                      {f.status}</span></td>
                    <td>{f.attempts}</td>
                    <td>{f.duration_ms ?? ""}</td>
                    <td className="error-text small">{f.error?.slice(0, 80)}</td>
                    <td className="row" style={{ gap: 4 }}>
                      <button className="small" onClick={() =>
                        api.post(`/api/runs/${selected}/reprocess`, { paths: [f.path] })
                          .then(refresh).catch((e) => alert(e))}>↻</button>
                      {["pending", "failed"].includes(f.status) && (
                        <button className="small" onClick={() =>
                          api.post(`/api/runs/${selected}/skip`, { paths: [f.path] })
                            .then(refresh).catch((e) => alert(e))}>skip</button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="row" style={{ marginTop: 10 }}>
              <input placeholder="Reprocess folder (e.g. src/services)" id="folder-input"
                style={{ flex: 1 }} />
              <button onClick={() => {
                const el = document.getElementById("folder-input") as HTMLInputElement;
                api.post(`/api/runs/${selected}/reprocess`, { folder: el.value })
                  .then(refresh).catch((e) => alert(e));
              }}>Reprocess folder</button>
            </div>
          </div>
        </>
      )}
      {!run && <div className="muted">No pipeline runs yet.</div>}
    </div>
  );
}
