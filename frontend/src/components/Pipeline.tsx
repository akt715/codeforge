import { useEffect, useState } from "react";
import { api, FileTask, Repo, Run } from "../api";
import { Icon, toast, confirmDialog } from "./ui";

function fmtDur(s?: number | null): string {
  if (s == null) return "—";
  if (s < 60) return `${s}s`;
  return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
}

const STATUS_BADGE: Record<string, string> = {
  running: "blue", paused: "yellow", completed: "green", failed: "red",
  cancelled: "red", stopped: "yellow", pending: "", stopping: "yellow",
};

// A run in one of these states can still change on its own — only then is
// polling worthwhile. A terminal run (completed/failed/cancelled/stopped) is
// frozen, so we stop hitting the server for it.
const ACTIVE = new Set(["pending", "running", "paused", "stopping"]);

export default function Pipeline({ repo }: { repo: Repo | null }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<string>("");
  const [files, setFiles] = useState<FileTask[]>([]);
  const [fileFilter, setFileFilter] = useState<string>("");
  const [busy, setBusy] = useState(false);
  // Bumped after start/cancel so the (idle-quiescent) poll loop re-arms.
  const [pollEpoch, setPollEpoch] = useState(0);

  const refresh = () => {
    if (!repo) return Promise.resolve<Run[]>([]);
    return api.get<Run[]>(`/api/runs?repo_id=${repo.id}`).then((rs) => {
      setRuns(rs);
      if (rs.length && !rs.find((r) => r.id === selected)) setSelected(rs[0].id);
      return rs;
    }).catch(() => [] as Run[]);
  };

  // Self-scheduling poll: after each fetch, only queue the next tick while some
  // run is still active. Once everything is terminal the loop goes quiet
  // instead of firing GET /api/runs forever (a large repo's linking pass keeps
  // a run "running" for minutes — the old fixed interval never let up).
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    let stopped = false;
    const tick = () => refresh().then((rs) => {
      if (stopped) return;
      if (rs.some((r) => ACTIVE.has(r.status))) timer = setTimeout(tick, 1500);
    });
    tick();
    return () => { stopped = true; clearTimeout(timer); };
  }, [repo?.id, pollEpoch]);

  const run = runs.find((r) => r.id === selected);
  const runActive = run ? ACTIVE.has(run.status) : false;
  // Only one run per repo can be active at a time (the API enforces it), so
  // there is at most one — this is the run that would 409 a new start.
  const activeRun = runs.find((r) => ACTIVE.has(r.status)) ?? null;

  useEffect(() => {
    if (!selected) return;
    let timer: ReturnType<typeof setTimeout>;
    let stopped = false;
    const load = () => api.get<FileTask[]>(
      `/api/runs/${selected}/files${fileFilter ? `?status=${fileFilter}` : ""}`)
      .then((fs) => {
        setFiles(fs);
        // Keep refreshing the file table only while the run is live.
        if (!stopped && runActive) timer = setTimeout(load, 3000);
      }).catch(() => {});
    load();
    return () => { stopped = true; clearTimeout(timer); };
  }, [selected, fileFilter, runActive]);

  if (!repo) return <div className="muted">Add a repository first.</div>

  const act = (action: string) =>
    api.post(`/api/runs/${selected}/${action}`).then(refresh).catch((e) => toast(e, "error"));

  // Start a full re-index or an incremental sync. If a previous run is wedged
  // active (e.g. stuck in the linking stage), the API returns 409 — offer to
  // cancel the blocker and retry once, rather than dead-ending on the error.
  const startRun = async (kind: "full" | "incremental") => {
    if (!repo) return;
    // An incremental sync with no changed files returns {id: null, message:
    // "no changes to index"} — a real, successful outcome, not a started run.
    // Report it explicitly; otherwise the click looks like it did nothing.
    const fire = () => kind === "full"
      ? api.post<{ id: string | null; message?: string }>(
          `/api/repos/${repo.id}/runs`, { kind: "full" })
      : api.post<{ id: string | null; message?: string }>(`/api/repos/${repo.id}/sync`);
    setBusy(true);
    try {
      const r = await fire();
      if (r && r.id == null) {
        toast(r.message || "Already up to date — no changes to index", "info");
      } else {
        toast(kind === "full" ? "Full re-index started" : "Incremental sync started",
              "success");
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (msg.startsWith("409")) {
        const blocker = runs.find((r) => ACTIVE.has(r.status));
        const ok = await confirmDialog(
          `A ${blocker?.kind ?? ""} run is already in progress for this repo`
          + `${blocker ? ` (${blocker.status})` : ""}.\n\n`
          + "Cancel it and start a new run?", { confirmLabel: "Cancel it and restart",
            danger: true });
        if (ok && blocker) {
          try {
            await api.post(`/api/runs/${blocker.id}/cancel`);
            const r = await fire();
            toast(r && r.id == null
              ? (r.message || "Already up to date — no changes to index")
              : "Started a new run",
              r && r.id == null ? "info" : "success");
          } catch (e2) { toast(e2, "error"); }
        }
      } else {
        toast(e, "error");
      }
    } finally {
      setBusy(false);
      setPollEpoch((n) => n + 1);   // re-arm the poll for the new run
      refresh();
    }
  };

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
        <button className="primary" disabled={busy || activeRun != null}
          title={activeRun ? "a run is already in progress — cancel it first" : ""}
          onClick={() => startRun("full")}>
          New full run
        </button>
        <button disabled={busy || activeRun != null}
          title={activeRun ? "a run is already in progress — cancel it first" : ""}
          onClick={() => startRun("incremental")}>
          Incremental sync
        </button>
        {activeRun && (
          // The API refuses a new run while one is active (409). Surface the
          // blocker and let the user cancel it right here instead of hitting a
          // raw error — the usual cause is a previous run wedged in the linking
          // stage on a large repo.
          <span className="row small" style={{ gap: 6 }}>
            <span className="muted">
              {activeRun.kind} run in progress ({activeRun.status})
            </span>
            <button className="danger small" disabled={busy}
              onClick={async () => {
                setBusy(true);
                try {
                  await api.post(`/api/runs/${activeRun.id}/cancel`);
                  toast("Cancelled the in-progress run", "success");
                  await refresh();
                } catch (e) { toast(e, "error"); } finally {
                  setBusy(false);
                  setPollEpoch((n) => n + 1);
                }
              }}>Cancel it</button>
          </span>
        )}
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
              run.remaining === 0 && run.processing === 0 ? (
                // All files are indexed; the run is now in the cross-file link
                // pass (resolve externals / OVERRIDES / DOCUMENTED_BY). This has
                // no per-file progress, so surface it explicitly — otherwise the
                // banner reads "running" with an empty current file and a
                // "pending" filter shows nothing, which looks stuck.
                <div className="small row" style={{ marginTop: 8, gap: 6 }}>
                  <Icon name="loader" spin size={13} />
                  <span className="muted">All files indexed — </span>
                  <span className="mono">linking the graph</span>
                  <span className="muted"> (resolving cross-file references); this can take a bit on large repos.</span>
                </div>
              ) : (
                <div className="small" style={{ marginTop: 8 }}>
                  <span className="muted">Current: </span>
                  <span className="mono">{run.current_file || "…"}</span>
                  <span className="badge purple" style={{ marginLeft: 8 }}>{run.current_stage || "…"}</span>
                </div>
              )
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
                          .then(refresh).catch((e) => toast(e, "error"))}>↻</button>
                      {["pending", "failed"].includes(f.status) && (
                        <button className="small" onClick={() =>
                          api.post(`/api/runs/${selected}/skip`, { paths: [f.path] })
                            .then(refresh).catch((e) => toast(e, "error"))}>skip</button>
                      )}
                    </td>
                  </tr>
                ))}
                {files.length === 0 && (
                  <tr><td colSpan={6} className="muted small" style={{ textAlign: "center", padding: 16 }}>
                    {fileFilter
                      ? `No ${fileFilter} files.${runActive && (fileFilter === "pending" || fileFilter === "processing")
                          ? " Every file is indexed — the run is now linking the graph."
                          : ""}`
                      : "No files in this run."}
                  </td></tr>
                )}
              </tbody>
            </table>
            <div className="row" style={{ marginTop: 10 }}>
              <input placeholder="Reprocess folder (e.g. src/services)" id="folder-input"
                style={{ flex: 1 }} />
              <button onClick={() => {
                const el = document.getElementById("folder-input") as HTMLInputElement;
                api.post(`/api/runs/${selected}/reprocess`, { folder: el.value })
                  .then(refresh).catch((e) => toast(e, "error"));
              }}>Reprocess folder</button>
            </div>
          </div>
        </>
      )}
      {!run && <div className="muted">No pipeline runs yet.</div>}
    </div>
  );
}
