import { useEffect, useState } from "react";
import { api } from "../api";

type SettingsMap = Record<string, string | number | boolean>;

interface Catalog {
  llm_providers: string[];
  llm_models: Record<string, string[]>;
  graph_backends: string[];
  vector_backends: string[];
  embedding_providers: string[];
  document_backends: string[];
  cache_backends: string[];
}

type StorageMap = Record<string, { kind: string; backend: string }>;

interface SettingsSnapshot {
  catalog: Catalog;
  pending_restart: Record<string, string>;
  storage: StorageMap;
  [key: string]: string | number | boolean | Catalog | StorageMap | Record<string, string>;
}

interface Connector {
  id: string; kind: string; title: string; capabilities: string[];
  config: { setting: string; secret: boolean; required: boolean; set: boolean }[];
  sdk_only: boolean; configured: boolean; active: boolean;
}

interface TestResult {
  ok: boolean; provider: string; model?: string;
  latency_ms?: number; sample?: string; error?: string;
}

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

// Editable LLM provider card: switch provider/model at runtime (incl. the
// VS Code bridge), test the connection, and save. Persists across restarts.
function LLMCard({ s, onSaved }: { s: SettingsSnapshot; onSaved: () => void }) {
  const [provider, setProvider] = useState(String(s.llm_provider));
  const [model, setModel] = useState(String(s.llm_model));
  const [chatModel, setChatModel] = useState(String(s.chat_model ?? ""));
  const [bridgeUrl, setBridgeUrl] = useState(String(s.bridge_url));
  const [apiKey, setApiKey] = useState("");
  const [busy, setBusy] = useState<"" | "test" | "save">("");
  const [test, setTest] = useState<TestResult | null>(null);
  const [error, setError] = useState("");

  const needsKey = provider === "anthropic" || provider === "openai";
  const keyAlreadySet =
    (provider === "anthropic" && s.anthropic_key_set) ||
    (provider === "openai" && s.openai_key_set);

  const payload = () => {
    const p: Record<string, string> = { provider, model, chat_model: chatModel };
    if (provider === "bridge" || provider === "codex") p.bridge_url = bridgeUrl;
    if (needsKey && apiKey) {
      p[provider === "anthropic" ? "anthropic_api_key" : "openai_api_key"] = apiKey;
    }
    return p;
  };

  const runTest = async () => {
    setBusy("test"); setError(""); setTest(null);
    try {
      setTest(await api.post<TestResult>("/api/settings/llm/test", payload()));
    } catch (e) { setError(String(e)); }
    finally { setBusy(""); }
  };

  const save = async () => {
    setBusy("save"); setError("");
    try {
      await api.put("/api/settings/llm", payload());
      setApiKey("");
      onSaved();
    } catch (e) { setError(String(e)); }
    finally { setBusy(""); }
  };

  return (
    <div className="card">
      <h2>LLM provider</h2>
      <div className="muted small" style={{ marginBottom: 10 }}>
        Switch at runtime — takes effect immediately and persists across restarts.
      </div>
      <div className="form-grid">
        <label>Provider</label>
        <select value={provider} onChange={(e) => {
          const next = e.target.value;
          setProvider(next);
          // A faster Claude chat override is not a valid Codex model.  Clear
          // it so chat inherits the primary Codex model, and select the
          // bridge's model alias rather than passing a stale provider model.
          if (next === "codex") {
            setModel("codex");
            setChatModel("");
          }
          setTest(null);
        }}>
          {s.catalog.llm_providers.map((p) => <option key={p} value={p}>{p}</option>)}
        </select>

        <label>Model</label>
        <input value={model} onChange={(e) => setModel(e.target.value)}
          list="llm-model-options" placeholder="e.g. claude-opus-4-8" />
        <datalist id="llm-model-options">
          {(s.catalog.llm_models[provider] || []).map((m) => <option key={m} value={m} />)}
        </datalist>

        <label>Chat model</label>
        <input value={chatModel} onChange={(e) => setChatModel(e.target.value)}
          list="llm-model-options"
          placeholder="optional faster model for Agent Chat, e.g. claude-haiku-4-5" />

        {(provider === "bridge" || provider === "codex") && (
          <>
            <label>Bridge URL</label>
            <input value={bridgeUrl} onChange={(e) => setBridgeUrl(e.target.value)}
              placeholder="http://localhost:3999" />
          </>
        )}

        {needsKey && (
          <>
            <label>API key</label>
            <input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)}
              placeholder={keyAlreadySet ? "•••• (saved — leave blank to keep)" : "required"} />
          </>
        )}
      </div>

      {(provider === "bridge" || provider === "codex") && (
        <div className="muted small" style={{ marginTop: 8 }}>
          Requires the local VS Code bridge running on that port. No API key needed.
        </div>
      )}

      <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
        <button onClick={runTest} disabled={busy !== ""}>
          {busy === "test" ? "Testing…" : "Test connection"}
        </button>
        <button className="primary" onClick={save} disabled={busy !== ""}>
          {busy === "save" ? "Saving…" : "Save & apply"}
        </button>
      </div>

      {test && (
        <div className={`callout ${test.ok ? "ok" : "err"}`} style={{ marginTop: 12 }}>
          {test.ok
            ? `✓ ${test.provider} reachable${test.latency_ms != null ? ` (${test.latency_ms} ms)` : ""}${test.sample ? ` — “${test.sample}”` : ""}`
            : `✗ ${test.provider} failed: ${test.error}`}
        </div>
      )}
      {error && <div className="error-text" style={{ marginTop: 10 }}>{error}</div>}
    </div>
  );
}

// Editable storage backends. These own live DB state so they cannot be
// hot-swapped — saving stages the change and the server applies it on restart.
function BackendsCard({ s, onSaved }: { s: SettingsSnapshot; onSaved: () => void }) {
  const [graph, setGraph] = useState(String(s.graph_backend));
  const [vector, setVector] = useState(String(s.vector_backend));
  const [embedding, setEmbedding] = useState(String(s.embedding_provider));
  const [documents, setDocuments] = useState(String(s.document_backend));
  const [cache, setCache] = useState(String(s.cache_backend));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const pending = s.pending_restart || {};

  const save = async () => {
    setBusy(true); setError("");
    try {
      await api.put("/api/settings/backends", {
        graph_backend: graph, vector_backend: vector, embedding_provider: embedding,
        document_backend: documents, cache_backend: cache,
      });
      onSaved();
    } catch (e) { setError(String(e)); }
    finally { setBusy(false); }
  };

  const Row = ({ label, value, set, opts }: {
    label: string; value: string; set: (v: string) => void; opts: string[];
  }) => (
    <>
      <label>{label}</label>
      <select value={value} onChange={(e) => set(e.target.value)}>
        {opts.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </>
  );

  return (
    <div className="card">
      <h2>Storage backends</h2>
      <div className="muted small" style={{ marginBottom: 10 }}>
        Applied on the next server restart (they hold live indexed data).
      </div>
      <div className="form-grid">
        <Row label="Graph" value={graph} set={setGraph} opts={s.catalog.graph_backends} />
        <Row label="Vectors" value={vector} set={setVector} opts={s.catalog.vector_backends} />
        <Row label="Embeddings" value={embedding} set={setEmbedding}
          opts={s.catalog.embedding_providers} />
        <Row label="Documents" value={documents} set={setDocuments}
          opts={s.catalog.document_backends} />
        <Row label="Cache" value={cache} set={setCache} opts={s.catalog.cache_backends} />
      </div>
      {s.storage && (
        <div className="muted small" style={{ marginTop: 10 }}>
          Purpose map:{" "}
          {Object.entries(s.storage).map(([p, v]) => `${p}→${v.backend}`).join("  ·  ")}
          {String(s.storage_purposes || "") === "" &&
            " (override per purpose via CODEFORGE_STORAGE_PURPOSES)"}
        </div>
      )}
      {Object.keys(pending).length > 0 && (
        <div className="callout warn" style={{ marginTop: 12 }}>
          Pending restart: {Object.entries(pending).map(([k, v]) => `${k} → ${v}`).join(", ")}
        </div>
      )}
      <div style={{ marginTop: 12 }}>
        <button className="primary" onClick={save} disabled={busy}>
          {busy ? "Saving…" : "Save (restart to apply)"}
        </button>
      </div>
      {error && <div className="error-text" style={{ marginTop: 10 }}>{error}</div>}
    </div>
  );
}

const KIND_LABELS: Record<string, string> = {
  git: "Source control", issues: "Issue trackers", notify: "Notifications",
};

// One connector row: status badges + expandable credential form. Secrets are
// write-only — the server reports presence, never values.
function ConnectorRow({ c, onSaved }: { c: Connector; onSaved: () => void }) {
  const [open, setOpen] = useState(false);
  const [values, setValues] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const save = async (clearAll = false) => {
    const payload = clearAll
      ? Object.fromEntries(c.config.map((f) => [f.setting, ""]))
      : Object.fromEntries(Object.entries(values).filter(([, v]) => v !== ""));
    if (Object.keys(payload).length === 0) return;
    setBusy(true); setError("");
    try {
      await api.put(`/api/connectors/${c.id}`, payload);
      setValues({}); setOpen(false);
      onSaved();
    } catch (e) { setError(String(e)); }
    finally { setBusy(false); }
  };

  return (
    <div style={{ marginBottom: 6 }}>
      <div className="row">
        <span style={{ minWidth: 130 }}>{c.title}</span>
        {c.active && <span className="badge blue">active</span>}
        {!c.active && c.configured && <span className="badge green">configured</span>}
        {!c.active && !c.configured && (
          <span className="badge">{c.sdk_only ? "SDK only" : "not configured"}</span>
        )}
        <span className="muted small" style={{ flex: 1 }}>{c.capabilities.join(", ")}</span>
        {!c.sdk_only && (
          <button className="small" onClick={() => setOpen(!open)}>
            {open ? "close" : "configure"}
          </button>
        )}
      </div>
      {open && (
        <div className="card" style={{ margin: "6px 0 8px", padding: 10 }}>
          <div className="form-grid">
            {c.config.map((f) => (
              <>
                <label key={`${f.setting}-l`}>{f.setting.replace(/_/g, " ")}</label>
                <input key={`${f.setting}-i`} type={f.secret ? "password" : "text"}
                  value={values[f.setting] || ""}
                  placeholder={f.set ? "•••• saved — type to replace" : (f.required ? "required" : "")}
                  onChange={(e) => setValues({ ...values, [f.setting]: e.target.value })} />
              </>
            ))}
          </div>
          <div className="row" style={{ marginTop: 10 }}>
            <button className="primary" disabled={busy} onClick={() => save(false)}>
              {busy ? "Saving…" : "Save & connect"}
            </button>
            {c.configured && (
              <button className="danger" disabled={busy} onClick={() => save(true)}>
                Disconnect
              </button>
            )}
          </div>
          {error && <div className="error-text small" style={{ marginTop: 8 }}>{error}</div>}
        </div>
      )}
    </div>
  );
}

// Connector catalog with inline runtime configuration (persists across restarts).
function ConnectorsCard({ connectors, onSaved }:
  { connectors: Connector[]; onSaved: () => void }) {
  const kinds = [...new Set(connectors.map((c) => c.kind))];
  return (
    <div className="card">
      <h2>Connectors</h2>
      <div className="muted small" style={{ marginBottom: 8 }}>
        Configure here or via CODEFORGE_* environment variables; secrets never leave the server.
      </div>
      {kinds.map((kind) => (
        <div key={kind} style={{ marginBottom: 10 }}>
          <h3>{KIND_LABELS[kind] || kind}</h3>
          {connectors.filter((c) => c.kind === kind).map((c) => (
            <ConnectorRow key={c.id} c={c} onSaved={onSaved} />
          ))}
        </div>
      ))}
    </div>
  );
}

export default function Settings() {
  const [settings, setSettings] = useState<SettingsSnapshot | null>(null);
  const [connectors, setConnectors] = useState<Connector[]>([]);
  const [metrics, setMetrics] = useState<SettingsMap | null>(null);
  const [error, setError] = useState("");

  const loadSettings = () =>
    api.get<SettingsSnapshot>("/api/settings").then(setSettings)
      .catch((e) => setError(String(e)));
  const loadConnectors = () =>
    api.get<Connector[]>("/api/connectors").then(setConnectors).catch(() => {});

  useEffect(() => {
    loadSettings();
    loadConnectors();
    const load = () =>
      api.get<Record<string, number>>("/api/metrics").then(setMetrics).catch(() => {});
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, []);

  if (error) return <div className="error-text">{error}</div>;
  if (!settings) return <div className="muted">Loading…</div>;

  const pick = (keys: string[]): SettingsMap =>
    Object.fromEntries(keys.filter((k) => k in settings)
      .map((k) => [k, settings[k] as string | number | boolean]));

  return (
    <div>
      <h1>Settings</h1>
      <div className="grid">
        <LLMCard s={settings} onSaved={loadSettings} />
        <BackendsCard s={settings} onSaved={loadSettings} />
        {connectors.length > 0 && (
          <ConnectorsCard connectors={connectors}
            onSaved={() => { loadConnectors(); loadSettings(); }} />
        )}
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
