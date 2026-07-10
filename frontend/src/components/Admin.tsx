/* Admin page: access keys (RBAC), org policies, the audit trail, and LLM
   usage/cost. Everything here talks to the Phase 5/6 endpoints; the server
   stays open (no auth) until the first key or auth_token exists. */

import { useEffect, useState } from "react";
import {
  api, ApiKey, AuditEntry, Connector, getApiToken, NodeType, Policy,
  setApiToken, UsageAgg, UsageSnapshot,
} from "../api";
import { Icon, toast } from "./ui";

const TABS = [
  ["keys", "Access keys"],
  ["policies", "Policies"],
  ["audit", "Audit trail"],
  ["usage", "LLM usage"],
] as const;

type TabId = (typeof TABS)[number][0];

const when = (ts: number | null | undefined) =>
  ts ? new Date(ts * 1000).toLocaleString() : "—";

/* ---------------- access keys ---------------- */

function KeysTab() {
  const [keys, setKeys] = useState<ApiKey[]>([]);
  const [name, setName] = useState("");
  const [role, setRole] = useState("operator");
  const [minted, setMinted] = useState<ApiKey | null>(null);
  const [browserToken, setBrowserToken] = useState(getApiToken());
  const [error, setError] = useState("");

  const load = () =>
    api.get<ApiKey[]>("/api/keys").then(setKeys).catch((e) => setError(String(e)));
  useEffect(() => { load(); }, []);

  const create = async () => {
    try {
      const key = await api.post<ApiKey>("/api/keys", { name, role });
      setMinted(key); setName("");
      load();
    } catch (e) { toast(e, "error"); }
  };

  const revoke = async (k: ApiKey) => {
    if (!confirm(`Revoke key “${k.name}”? Clients using it lose access immediately.`)) return;
    try { await api.del(`/api/keys/${k.key_id}`); load(); }
    catch (e) { toast(e, "error"); }
  };

  return (
    <div className="grid">
      <div className="card">
        <h2>API keys</h2>
        <div className="muted small" style={{ marginBottom: 8 }}>
          Roles: <b>viewer</b> (read) &lt; <b>operator</b> (run/change) &lt;{" "}
          <b>admin</b> (settings, keys, policies, audit). Creating the first
          key turns authentication ON for every client — including this UI, so
          save an admin token under “This browser” below first.
        </div>
        {error && <div className="callout err small">{error}</div>}
        {keys.length > 0 && (
          <table>
            <thead><tr><th>Name</th><th>Role</th><th>Prefix</th><th>Created</th>
              <th>Last used</th><th /></tr></thead>
            <tbody>
              {keys.map((k) => (
                <tr key={k.key_id}>
                  <td>{k.name}</td>
                  <td><span className="badge blue">{k.role}</span></td>
                  <td className="mono small">{k.prefix}…</td>
                  <td className="small muted">{when(k.created_at)}</td>
                  <td className="small muted">{when(k.last_used_at)}</td>
                  <td><button className="danger small" onClick={() => revoke(k)}>
                    revoke</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <div className="row" style={{ marginTop: 10 }}>
          <input style={{ flex: 1 }} placeholder="key name, e.g. ci-bot" value={name}
            onChange={(e) => setName(e.target.value)} />
          <select value={role} onChange={(e) => setRole(e.target.value)}>
            <option value="viewer">viewer</option>
            <option value="operator">operator</option>
            <option value="admin">admin</option>
          </select>
          <button className="primary" disabled={!name.trim()} onClick={create}>
            <Icon name="plus" /> Create key
          </button>
        </div>
        {minted?.token && (
          <div className="callout warn" style={{ marginTop: 10 }}>
            <b>Copy this token now — it is never shown again:</b>
            <div className="row" style={{ marginTop: 6 }}>
              <code className="mono small" style={{ flex: 1, wordBreak: "break-all" }}>
                {minted.token}</code>
              <button className="small" onClick={() => {
                navigator.clipboard.writeText(minted.token!);
                toast("Token copied", "success");
              }}><Icon name="copy" /></button>
              <button className="small" onClick={() => {
                setApiToken(minted.token!); setBrowserToken(minted.token!);
                toast("This browser now uses the new token", "success");
              }}>Use in this browser</button>
            </div>
          </div>
        )}
      </div>

      <div className="card">
        <h2>This browser</h2>
        <div className="muted small" style={{ marginBottom: 8 }}>
          Token attached to every request from this UI (stored locally, sent as
          a bearer header). Required once authentication is on.
        </div>
        <div className="row">
          <input style={{ flex: 1 }} type="password" placeholder="cfk_… or the auth_token"
            value={browserToken} onChange={(e) => setBrowserToken(e.target.value)} />
          <button className="primary" onClick={() => {
            setApiToken(browserToken.trim());
            toast(browserToken.trim() ? "Token saved" : "Token cleared", "success");
          }}>Save</button>
          <button onClick={() => { setApiToken(""); setBrowserToken(""); toast("Token cleared"); }}>
            Clear</button>
        </div>
      </div>
    </div>
  );
}

/* ---------------- policies ---------------- */

function CheckGrid({ items, disabled, onToggle }: {
  items: { id: string; label: string; hint?: string }[];
  disabled: Set<string>; onToggle: (id: string) => void;
}) {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(210px, 1fr))", gap: 4 }}>
      {items.map((it) => (
        <label key={it.id} className="row small" style={{ cursor: "pointer", gap: 6 }}>
          <input type="checkbox" checked={!disabled.has(it.id)}
            onChange={() => onToggle(it.id)} />
          <span>{it.label}</span>
          {it.hint && <span className="muted">{it.hint}</span>}
        </label>
      ))}
    </div>
  );
}

function PoliciesTab() {
  const [connectors, setConnectors] = useState<Connector[]>([]);
  const [nodeTypes, setNodeTypes] = useState<NodeType[]>([]);
  const [disabledConn, setDisabledConn] = useState<Set<string>>(new Set());
  const [disabledNodes, setDisabledNodes] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.get<Connector[]>("/api/connectors").then(setConnectors).catch(() => {});
    api.get<NodeType[]>("/api/flows/node-types").then(setNodeTypes).catch(() => {});
    api.get<Policy>("/api/policies").then((p) => {
      setDisabledConn(new Set(p.disabled_connectors));
      setDisabledNodes(new Set(p.disabled_node_types));
    }).catch((e) => toast(e, "error"));
  }, []);

  const flip = (set: Set<string>, apply: (s: Set<string>) => void) => (id: string) => {
    const next = new Set(set);
    if (next.has(id)) next.delete(id); else next.add(id);
    apply(next);
  };

  const save = async () => {
    setBusy(true);
    try {
      await api.put("/api/policies", {
        disabled_connectors: [...disabledConn],
        disabled_node_types: [...disabledNodes],
      });
      toast("Policies applied — they take effect immediately", "success");
    } catch (e) { toast(e, "error"); }
    finally { setBusy(false); }
  };

  const categories = [...new Set(nodeTypes.map((t) => t.category))];

  return (
    <div className="grid">
      <div className="card">
        <h2>Connectors</h2>
        <div className="muted small" style={{ marginBottom: 8 }}>
          Unchecked connectors are disabled org-wide: flows and notifications
          treat them as “not configured”, even with credentials saved.
        </div>
        <CheckGrid disabled={disabledConn} onToggle={flip(disabledConn, setDisabledConn)}
          items={connectors.map((c) => ({ id: c.id, label: c.title, hint: c.kind }))} />
      </div>
      <div className="card">
        <h2>Flow node types</h2>
        <div className="muted small" style={{ marginBottom: 8 }}>
          A run that reaches a disabled node type fails with “disabled by org
          policy”.
        </div>
        {categories.map((cat) => (
          <div key={cat} style={{ marginBottom: 8 }}>
            <h3>{cat}</h3>
            <CheckGrid disabled={disabledNodes} onToggle={flip(disabledNodes, setDisabledNodes)}
              items={nodeTypes.filter((t) => t.category === cat)
                .map((t) => ({ id: t.type, label: t.title }))} />
          </div>
        ))}
        <button className="primary" onClick={save} disabled={busy} style={{ marginTop: 6 }}>
          {busy ? "Saving…" : "Save policies"}
        </button>
      </div>
    </div>
  );
}

/* ---------------- audit ---------------- */

function AuditTab() {
  const [entries, setEntries] = useState<AuditEntry[]>([]);
  const [actor, setActor] = useState("");
  const [error, setError] = useState("");

  const load = () =>
    api.get<AuditEntry[]>(`/api/audit?limit=300${actor ? `&actor=${encodeURIComponent(actor)}` : ""}`)
      .then(setEntries).catch((e) => setError(String(e)));
  useEffect(() => { load(); }, [actor]);

  return (
    <div className="card">
      <div className="row spread">
        <h2>Audit trail</h2>
        <div className="row">
          <input placeholder="filter by actor" value={actor}
            onChange={(e) => setActor(e.target.value)} />
          <button onClick={load}><Icon name="redo" /> Refresh</button>
        </div>
      </div>
      <div className="muted small" style={{ margin: "4px 0 8px" }}>
        Every mutating API call and one-click approval, newest first. Reads
        and request bodies are never recorded.
      </div>
      {error && <div className="callout err small">{error}</div>}
      {entries.length === 0 && !error && <div className="muted small">No entries yet.</div>}
      {entries.length > 0 && (
        <table>
          <thead><tr><th>When</th><th>Actor</th><th>Action</th><th>Status</th></tr></thead>
          <tbody>
            {entries.map((e) => (
              <tr key={e.id}>
                <td className="small muted" style={{ whiteSpace: "nowrap" }}>{when(e.ts)}</td>
                <td>{e.actor}</td>
                <td className="mono small">{e.action}</td>
                <td><span className={`badge ${e.status.startsWith("2") || e.status === "ok"
                  ? "green" : "red"}`}>{e.status}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

/* ---------------- usage ---------------- */

const fmtTokens = (n: number) =>
  n >= 1_000_000 ? `${(n / 1_000_000).toFixed(1)}M` :
  n >= 1_000 ? `${(n / 1_000).toFixed(1)}k` : String(n);

function AggTable({ rows }: { rows: [string, UsageAgg][] }) {
  return (
    <table>
      <thead><tr><th /><th>Calls</th><th>Tokens in</th><th>Tokens out</th>
        <th>Est. cost</th></tr></thead>
      <tbody>
        {rows.map(([k, v]) => (
          <tr key={k}>
            <td className="mono small">{k}</td>
            <td>{v.calls}</td>
            <td>{fmtTokens(v.prompt_tokens)}</td>
            <td>{fmtTokens(v.completion_tokens)}</td>
            <td>${v.cost.toFixed(4)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function UsageTab() {
  const [usage, setUsage] = useState<UsageSnapshot | null>(null);

  useEffect(() => {
    const load = () =>
      api.get<UsageSnapshot>("/api/usage").then(setUsage).catch(() => {});
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, []);

  if (!usage) return <div className="muted">Loading…</div>;
  const t = usage.totals;
  const byModel = Object.entries(usage.by_model).sort((a, b) => b[1].cost - a[1].cost);
  const byContext = Object.entries(usage.by_context)
    .sort((a, b) => b[1].cost - a[1].cost || b[1].calls - a[1].calls).slice(0, 20);

  return (
    <div className="grid">
      <div className="card">
        <h2>Totals (since last restart)</h2>
        <div className="row" style={{ gap: 20 }}>
          <div className="stat"><div className="value">{t.calls}</div>
            <div className="label">LLM calls</div></div>
          <div className="stat"><div className="value">{fmtTokens(t.prompt_tokens)}</div>
            <div className="label">tokens in</div></div>
          <div className="stat"><div className="value">{fmtTokens(t.completion_tokens)}</div>
            <div className="label">tokens out</div></div>
          <div className="stat"><div className="value">${t.cost.toFixed(4)}</div>
            <div className="label">est. cost</div></div>
          <div className="stat"><div className="value">{t.errors}</div>
            <div className="label">errors</div></div>
        </div>
        <div className="muted small" style={{ marginTop: 6 }}>{usage.note}</div>
      </div>
      {byModel.length > 0 && (
        <div className="card"><h2>By model</h2><AggTable rows={byModel} /></div>
      )}
      {byContext.length > 0 && (
        <div className="card">
          <h2>By context</h2>
          <div className="muted small" style={{ marginBottom: 6 }}>
            <span className="mono">flow:&lt;run&gt;:&lt;node&gt;</span> entries
            attribute cost to a flow node; “platform” is everything else
            (chat, planning, reviews).
          </div>
          <AggTable rows={byContext} />
        </div>
      )}
    </div>
  );
}

/* ---------------- page ---------------- */

export default function Admin() {
  const [tab, setTab] = useState<TabId>("keys");
  return (
    <div>
      <h1>Admin</h1>
      <div className="row" style={{ marginBottom: 14 }}>
        {TABS.map(([id, label]) => (
          <button key={id} className={tab === id ? "primary" : "ghost"}
            onClick={() => setTab(id)}>{label}</button>
        ))}
      </div>
      {tab === "keys" && <KeysTab />}
      {tab === "policies" && <PoliciesTab />}
      {tab === "audit" && <AuditTab />}
      {tab === "usage" && <UsageTab />}
    </div>
  );
}
