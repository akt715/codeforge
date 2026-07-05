import { useEffect, useState } from "react";
import { api } from "../api";

type SettingsMap = Record<string, string | number | boolean>;

function Val({ v }: { v: string | number | boolean }) {
  if (typeof v === "boolean")
    return <span className={`badge ${v ? "green" : ""}`}>{v ? "yes" : "no"}</span>;
  return <span className="mono">{String(v) || "—"}</span>;
}

function KvCard({ title, data, note }: { title: string; data: SettingsMap; note?: string }) {
  return (
    <div className="card">
      <h2>{title}</h2>
      {note && <div className="muted small" style={{ marginBottom: 8 }}>{note}</div>}
      <div className="kv">
        {Object.entries(data).map(([k, v]) => (
          <>
            <span className="k" key={`${k}-k`}>{k}</span>
            <Val key={`${k}-v`} v={v} />
          </>
        ))}
      </div>
    </div>
  );
}

export default function Settings() {
  const [settings, setSettings] = useState<SettingsMap | null>(null);
  const [metrics, setMetrics] = useState<SettingsMap | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.get<SettingsMap>("/api/settings").then(setSettings)
      .catch((e) => setError(String(e)));
    const load = () =>
      api.get<Record<string, number>>("/api/metrics").then(setMetrics).catch(() => {});
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, []);

  if (error) return <div className="error-text">{error}</div>;
  if (!settings) return <div className="muted">Loading…</div>;

  const pick = (keys: string[]): SettingsMap =>
    Object.fromEntries(keys.filter((k) => k in settings).map((k) => [k, settings[k]]));

  return (
    <div>
      <h1>Settings</h1>
      <div className="grid">
        <KvCard title="Backends"
          note="Configured via CODEFORGE_* environment variables — read-only here."
          data={pick(["graph_backend", "vector_backend", "embedding_provider",
            "llm_provider", "llm_model", "data_dir"])} />
        <KvCard title="Pipeline"
          data={pick(["pipeline_concurrency", "sync_interval_minutes", "include_git_history"])} />
        <KvCard title="Validation commands"
          note="Run inside the workflow workspace before the diff gate."
          data={pick(["format_command", "test_command", "lint_command",
            "static_analysis_command"])} />
        <KvCard title="Integrations & security"
          data={pick(["github_configured", "jira_configured", "slack_configured",
            "auth_enabled"])} />
        {metrics && Object.keys(metrics).length > 0 && (
          <KvCard title="Metrics" note="Live counters — also at /metrics (Prometheus)."
            data={metrics} />
        )}
      </div>
    </div>
  );
}
