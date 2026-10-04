import { useEffect, useRef, useState } from "react";
import { api, OrgOverviewData, pollWhileVisible, Repo } from "../api";
import { Icon, toast, useLocalStorage, confirmDialog } from "./ui";

/* Portfolio rollup across every repo: latest review verdict, open findings by
   severity, and recurring-run status. Hidden until there's a review to show,
   so single-repo users never see it. The retainer control panel. */
function OrgOverview({ onOpen, onNavigate }:
  { onOpen: (id: string) => void; onNavigate?: (page: string) => void }) {
  const [data, setData] = useState<OrgOverviewData | null>(null);
  useEffect(() => {
    const load = () => api.get<OrgOverviewData>("/api/org/overview")
      .then(setData).catch(() => {});
    return pollWhileVisible(load, 8000);
  }, []);

  const reviewed = data?.repos.filter((r) => r.verdict || r.schedules) ?? [];
  if (reviewed.length < 2) return null;   // rollup earns its space at 2+ repos

  const V_COLOR: Record<string, string> = {
    approve: "green", concerns: "amber", block: "red", out_of_domain: "" };
  const fmtNext = (t: number | null) =>
    t ? new Date(t * 1000).toLocaleDateString(undefined,
      { month: "short", day: "numeric" }) : "—";

  return (
    <div className="card">
      <div className="row spread">
        <h3>Portfolio — {data!.totals.repos} repos ·{" "}
          {data!.totals.with_schedules} on a schedule</h3>
        <span className="row" style={{ gap: 10 }}>
          {(["high", "medium", "low"] as const).map((s) => (
            <span key={s} className={`badge ${s === "high" ? "red"
              : s === "medium" ? "amber" : ""}`}>
              {data!.totals.findings[s]} {s}</span>
          ))}
        </span>
      </div>
      <div style={{ overflowX: "auto", marginTop: 10 }}>
        <table className="rollup">
          <thead><tr>
            <th>Repository</th><th>Latest verdict</th><th>Open findings</th>
            <th>Schedule</th><th>Next run</th>
          </tr></thead>
          <tbody>
            {reviewed.map((r) => (
              <tr key={r.repo_id} style={{ cursor: "pointer" }}
                onClick={() => r.last_run_id
                  ? onNavigate?.("flows") : onOpen(r.repo_id)}>
                <td><strong>{r.name}</strong></td>
                <td>{r.verdict
                  ? <span className={`badge ${V_COLOR[r.verdict] ?? ""}`}>
                      {r.verdict}</span>
                  : <span className="muted small">not reviewed</span>}</td>
                <td className="small">
                  {r.findings.high + r.findings.medium + r.findings.low === 0
                    ? <span className="muted">none</span>
                    : `${r.findings.high}H · ${r.findings.medium}M · ${r.findings.low}L`}
                </td>
                <td className="small">
                  {r.schedules
                    ? <>{r.schedules}× {r.delivers && <Icon name="file" size={12} />}</>
                    : <span className="muted">—</span>}</td>
                <td className="small muted">{fmtNext(r.next_run_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* First-run checklist driven by live platform state — each step knows
   whether it is already done and where to go to do it. Dismissible. */
function GettingStarted({ repos, onNavigate }:
  { repos: Repo[]; onNavigate: (page: string) => void }) {
  const [dismissed, setDismissed] = useLocalStorage("cf-onboarding-dismissed", "0");
  const [provider, setProvider] = useState("");
  const [connected, setConnected] = useState(0);
  const [flowCount, setFlowCount] = useState(0);

  // These drive the first-run checklist and only need reading once — keying on
  // repos.length re-fired all three every time the repo poll changed the count.
  useEffect(() => {
    api.get<{ llm_provider?: string }>("/api/settings")
      .then((s) => setProvider(String(s.llm_provider ?? ""))).catch(() => {});
    api.get<{ configured: boolean }[]>("/api/connectors")
      .then((cs) => setConnected(cs.filter((c) => c.configured).length))
      .catch(() => {});
    api.get<unknown[]>("/api/flows").then((f) => setFlowCount(f.length))
      .catch(() => {});
  }, []);

  const steps = [
    { done: repos.length > 0, label: "Add a repository", page: "",
      hint: "paste a GitHub URL or local path above — CodeForge indexes it into a code graph" },
    { done: provider !== "" && provider !== "mock", label: "Pick your LLM provider",
      page: "settings",
      hint: "Anthropic, OpenAI, Gemini, local Ollama, or the Claude/Codex bridge" },
    { done: connected > 0, label: "Connect a service", page: "connectors",
      hint: "GitHub, Jira, Slack, Confluence… connections work in flows and chat instantly" },
    { done: flowCount > 0, label: "Create a workflow", page: "flows",
      hint: "start from a template in the Workflow Studio library" },
  ];
  const remaining = steps.filter((s) => !s.done).length;

  if (dismissed === "1" || remaining === 0) return null;

  return (
    <div className="card">
      <div className="row spread">
        <h3 style={{ margin: 0 }}>
          Getting started · {steps.length - remaining}/{steps.length}
        </h3>
        <button className="ghost small" title="dismiss"
          onClick={() => setDismissed("1")}><Icon name="x" size={13} /></button>
      </div>
      <div className="progress-outer" style={{ height: 4, marginTop: 10 }}>
        <div className="progress-inner"
          style={{ width: `${((steps.length - remaining) / steps.length) * 100}%` }} />
      </div>
      <div style={{ marginTop: 8 }}>
        {steps.map((s) => (
          <div key={s.label} className={`gs-step${s.done ? " done" : ""}`}
            style={{ cursor: s.page && !s.done ? "pointer" : "default" }}
            onClick={() => s.page && !s.done && onNavigate(s.page)}>
            <span className="gs-dot"><Icon name={s.done ? "check" : "chevron-right"} size={12} /></span>
            <span style={{ flex: 1, minWidth: 0,
              textDecoration: s.done ? "line-through" : "none" }}>
              <strong>{s.label}</strong>
              <span className="muted small"> — {s.hint}</span>
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function Dashboard({ repos, onChanged, onOpen, onNavigate }:
  { repos: Repo[]; onChanged: () => void; onOpen: (id: string) => void;
    onNavigate?: (page: string) => void }) {
  const [url, setUrl] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [starting, setStarting] = useState<Record<string, boolean>>({});

  // Live sync progress. Syncing a large repo takes minutes, and a Sync click
  // used to refresh the list exactly once — the moment the POST returned, i.e.
  // before the worker had indexed a single file — so the card sat frozen until
  // App's 30s background poll happened to come round. While any run is in
  // flight, refresh every 2s; when none is, this stays quiet and the slow
  // background poll is enough.
  const anyActive = repos.some((r) => r.active_run);
  const changed = useRef(onChanged);
  changed.current = onChanged;
  useEffect(() => {
    if (!anyActive) return;
    return pollWhileVisible(() => changed.current(), 2000);
  }, [anyActive]);

  // Planning a managed sync fetches the remote before the run row exists, so
  // on a big repo the POST itself takes a while — track it per repo to keep
  // the button honest during that window.
  const syncRepo = async (repoId: string) => {
    setStarting((s) => ({ ...s, [repoId]: true }));
    try {
      const run = await api.post<{ id: string | null; message?: string }>(
        `/api/repos/${repoId}/sync`);
      if (!run.id) toast(run.message || "Already up to date", "info");
    } catch (e) {
      toast(e, "error");
    } finally {
      setStarting((s) => { const next = { ...s }; delete next[repoId]; return next; });
      onChanged();
    }
  };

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
      {onNavigate && <GettingStarted repos={repos} onNavigate={onNavigate} />}
      <OrgOverview onOpen={onOpen} onNavigate={onNavigate} />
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
            {r.active_run && (
              <div style={{ margin: "8px 0" }} onClick={(e) => e.stopPropagation()}>
                <div className="progress-outer">
                  <div className="progress-inner" style={{ width: `${r.active_run.percent}%` }} />
                </div>
                <div className="row spread small muted" style={{ marginTop: 4 }}>
                  <span>{r.active_run.kind} · {r.active_run.status}</span>
                  <span>{r.active_run.done}/{r.active_run.total_files} files
                    {" "}({r.active_run.percent}%)</span>
                </div>
                {r.active_run.current_file && (
                  <div className="small muted mono ellipsis" title={r.active_run.current_file}>
                    {r.active_run.current_file}
                  </div>
                )}
              </div>
            )}

            <div className="row spread">
              <span className="small muted">
                {r.last_indexed_commit ? `@ ${r.last_indexed_commit.slice(0, 8)}` : "not indexed"}
              </span>
              <span className="row" style={{ gap: 6 }}>
                <button disabled={!!r.active_run || !!starting[r.id]}
                  title={r.active_run ? "a run is already in progress for this repo" : ""}
                  onClick={(e) => { e.stopPropagation(); syncRepo(r.id); }}>
                  {r.active_run || starting[r.id] ? "Syncing…" : "Sync"}
                </button>
                <button className="danger" onClick={async (e) => { e.stopPropagation();
                  if (await confirmDialog(`Delete ${r.name} from the index?`))
                    api.del(`/api/repos/${r.id}`).then(onChanged)
                      .catch((err) => toast(err, "error")); }}>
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
