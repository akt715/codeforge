/* Connectors page: searchable card grid of every integration, grouped by
   kind, with connection + auth status, inline configuration, live health
   checks (POST /api/connectors/{id}/test), and a disconnect/reconnect flow.
   Config values are write-only — the server never echoes secrets back. */

import { Fragment, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { Icon, toast, EmptyState } from "./ui";

interface Connector {
  id: string; kind: string; title: string; capabilities: string[];
  config: { setting: string; secret: boolean; required: boolean; set: boolean }[];
  sdk_only: boolean; configured: boolean; active: boolean; disabled?: boolean;
}

interface ProbeResult {
  ok: boolean | null; detail: string; latency_ms: number; connector: string;
}

const KIND_META: Record<string, { label: string; icon: string; blurb: string }> = {
  agents: { label: "Coding agents", icon: "cpu",
            blurb: "account-login CLIs (Claude, ChatGPT, GitHub) — no API keys; assign per agent on the Agents page" },
  git: { label: "Git providers", icon: "github",
         blurb: "repository hosting — PRs, issues, remotes" },
  issues: { label: "Issue trackers", icon: "flag",
            blurb: "tickets in and out of workflows" },
  cicd: { label: "CI / CD", icon: "zap",
          blurb: "trigger pipelines and gate on their results" },
  docs: { label: "Documentation", icon: "book",
          blurb: "sync pages into the knowledge base" },
  notify: { label: "Notifications", icon: "bell",
            blurb: "approval requests and run updates" },
};
const KIND_ORDER = ["agents", "git", "issues", "cicd", "docs", "notify"];

function StatusBadge({ c }: { c: Connector }) {
  if (c.disabled) return <span className="badge red">disabled by policy</span>;
  if (c.active) return <span className="badge blue">active</span>;
  if (c.configured) return <span className="badge green">configured</span>;
  if (c.sdk_only) return <span className="badge">SDK only</span>;
  return <span className="badge">not connected</span>;
}

function ConnectorCard({ c, onSaved }: { c: Connector; onSaved: () => void }) {
  const [open, setOpen] = useState(false);
  const [values, setValues] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState<"" | "save" | "test" | "disconnect">("");
  const [probe, setProbe] = useState<ProbeResult | null>(null);
  const [error, setError] = useState("");

  const save = async () => {
    const payload = Object.fromEntries(
      Object.entries(values).filter(([, v]) => v !== ""));
    if (Object.keys(payload).length === 0) {
      toast("Nothing to save — fill in at least one field", "info");
      return;
    }
    setBusy("save"); setError("");
    try {
      await api.put(`/api/connectors/${c.id}`, payload);
      setValues({});
      toast(`${c.title} saved`, "success");
      onSaved();
    } catch (e) { setError(String(e)); toast(e, "error"); }
    finally { setBusy(""); }
  };

  const disconnect = async () => {
    setBusy("disconnect"); setError("");
    try {
      await api.put(`/api/connectors/${c.id}`,
        Object.fromEntries(c.config.map((f) => [f.setting, ""])));
      setValues({}); setProbe(null); setOpen(false);
      toast(`${c.title} disconnected`, "success");
      onSaved();
    } catch (e) { setError(String(e)); toast(e, "error"); }
    finally { setBusy(""); }
  };

  const test = async () => {
    setBusy("test"); setProbe(null);
    try {
      setProbe(await api.post<ProbeResult>(`/api/connectors/${c.id}/test`));
    } catch (e) { toast(e, "error"); }
    finally { setBusy(""); }
  };

  const requiredSet = c.config.filter((f) => f.required && f.set).length;
  const requiredTotal = c.config.filter((f) => f.required).length;
  // Zero-config connectors (account-login CLIs) have nothing to fill in —
  // their status comes from auto-detection (binary on PATH + login session),
  // not from a form. No Configure/Disconnect affordance for these.
  const zeroConfig = c.config.length === 0 && !c.sdk_only;

  return (
    <div className={`card connector-card ${c.disabled ? "dimmed" : ""}`}>
      <div className="row spread">
        <span className="row" style={{ gap: 8 }}>
          <Icon name={KIND_META[c.kind]?.icon ?? "box"} size={15} />
          <strong>{c.title}</strong>
        </span>
        <StatusBadge c={c} />
      </div>
      <div className="muted small" style={{ margin: "6px 0" }}>
        {c.capabilities.join(" · ")}
      </div>
      {requiredTotal > 0 && !c.configured && !c.sdk_only && (
        <div className="muted small">
          {requiredSet}/{requiredTotal} required credentials set
        </div>
      )}
      {zeroConfig && !c.configured && (
        <div className="muted small">
          not detected — sign in with the CLI, CodeForge picks it up automatically
        </div>
      )}

      <div className="row" style={{ marginTop: 8, gap: 6 }}>
        {!c.sdk_only && !zeroConfig && (
          <button className="small" onClick={() => setOpen(!open)}>
            <Icon name="sliders" size={12} /> {open ? "Close" : "Configure"}
          </button>
        )}
        {(c.configured || zeroConfig) && (
          <button className="small" disabled={busy !== ""} onClick={test}>
            {busy === "test"
              ? <Icon name="loader" spin size={12} />
              : <Icon name="zap" size={12} />} Test
          </button>
        )}
        {c.configured && !c.sdk_only && !zeroConfig && (
          <button className="small danger" disabled={busy !== ""} onClick={disconnect}>
            Disconnect
          </button>
        )}
      </div>

      {probe && (
        <div className={`callout small ${probe.ok === true ? "ok"
          : probe.ok === false ? "err" : "warn"}`} style={{ marginTop: 8 }}>
          {probe.ok === true && `✓ ${probe.detail} (${probe.latency_ms} ms)`}
          {probe.ok === false && `✗ ${probe.detail}`}
          {probe.ok === null && `— ${probe.detail}`}
        </div>
      )}

      {open && (
        <div style={{ marginTop: 10 }}>
          <div className="form-grid">
            {c.config.map((f) => (
              <Fragment key={f.setting}>
                <label>{f.setting.replace(/_/g, " ")}</label>
                <input type={f.secret ? "password" : "text"}
                  value={values[f.setting] || ""}
                  placeholder={f.set ? "•••• saved — type to replace"
                    : (f.required ? "required" : "optional")}
                  onChange={(e) =>
                    setValues({ ...values, [f.setting]: e.target.value })} />
              </Fragment>
            ))}
          </div>
          <div className="row" style={{ marginTop: 10 }}>
            <button className="primary small" disabled={busy !== ""} onClick={save}>
              {busy === "save" ? "Saving…" : "Save & connect"}
            </button>
          </div>
          {error && <div className="error-text small" style={{ marginTop: 8 }}>{error}</div>}
        </div>
      )}
    </div>
  );
}

export default function Connectors() {
  const [connectors, setConnectors] = useState<Connector[]>([]);
  const [query, setQuery] = useState("");
  const [kindFilter, setKindFilter] = useState("");
  const [error, setError] = useState("");

  const load = () =>
    api.get<Connector[]>("/api/connectors").then(setConnectors)
      .catch((e) => setError(String(e)));
  useEffect(() => { load(); }, []);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return connectors.filter((c) =>
      (!kindFilter || c.kind === kindFilter)
      && (!q || c.title.toLowerCase().includes(q) || c.id.includes(q)
          || c.capabilities.some((cap) => cap.toLowerCase().includes(q))));
  }, [connectors, query, kindFilter]);

  const kinds = KIND_ORDER.filter((k) => connectors.some((c) => c.kind === k));
  const connected = connectors.filter((c) => c.configured).length;

  if (error) return <div className="error-text">{error}</div>;

  return (
    <div>
      <div className="row spread" style={{ marginBottom: 4 }}>
        <h1>Connectors</h1>
        <span className="muted small">
          {connected}/{connectors.length} connected · secrets never leave the server
        </span>
      </div>
      <div className="muted small" style={{ marginBottom: 12 }}>
        Wire CodeForge into your stack. Configure here or via CODEFORGE_*
        environment variables; every connected service becomes available to
        flows and Agent Chat automatically.
      </div>

      <div className="row" style={{ marginBottom: 14, gap: 8 }}>
        <div className="row" style={{ flex: 1, maxWidth: 360, gap: 6 }}>
          <Icon name="search" size={14} />
          <input style={{ flex: 1 }} placeholder="search connectors…"
            value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
        <button className={`small ${kindFilter === "" ? "primary" : ""}`}
          onClick={() => setKindFilter("")}>All</button>
        {kinds.map((k) => (
          <button key={k} className={`small ${kindFilter === k ? "primary" : ""}`}
            onClick={() => setKindFilter(kindFilter === k ? "" : k)}>
            {KIND_META[k].label}
          </button>
        ))}
      </div>

      {kinds.filter((k) => !kindFilter || k === kindFilter).map((kind) => {
        const items = filtered.filter((c) => c.kind === kind);
        if (items.length === 0) return null;
        return (
          <div key={kind} style={{ marginBottom: 20 }}>
            <div className="row" style={{ gap: 8, marginBottom: 8 }}>
              <Icon name={KIND_META[kind].icon} size={15} />
              <h2 style={{ margin: 0 }}>{KIND_META[kind].label}</h2>
              <span className="muted small">{KIND_META[kind].blurb}</span>
            </div>
            <div className="connector-grid">
              {items.map((c) => <ConnectorCard key={c.id} c={c} onSaved={load} />)}
            </div>
          </div>
        );
      })}

      {filtered.length === 0 && (
        <EmptyState icon="search" title="No connectors match">
          Try a different search term or clear the kind filter.
        </EmptyState>
      )}
    </div>
  );
}
