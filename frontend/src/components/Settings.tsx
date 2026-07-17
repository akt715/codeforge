import { Fragment, useEffect, useState } from "react";
import { api } from "../api";
import { toast } from "./ui";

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
          <Fragment key={k}>
            <span className="k">{k}</span>
            <Val v={v} />
          </Fragment>
        ))}
      </div>
    </div>
  );
}

/* Model picker: a real dropdown of the provider's catalog models plus a
   "Custom…" escape hatch for ids not in the catalog. Mount with
   key={provider} so switching provider resets the custom/list mode. */
function ModelField({ value, options, onChange, allowEmpty = false, emptyLabel = "", placeholder = "" }: {
  value: string; options: string[]; onChange: (v: string) => void;
  allowEmpty?: boolean; emptyLabel?: string; placeholder?: string;
}) {
  const listed = options.includes(value) || (allowEmpty && value === "");
  const [custom, setCustom] = useState(!listed && value !== "");
  if (custom || (!listed && value !== "")) {
    return (
      <span className="row" style={{ gap: 6 }}>
        <input style={{ flex: 1 }} value={value} autoFocus={custom && value === ""}
          placeholder={placeholder || "model id"}
          onChange={(e) => onChange(e.target.value)} />
        <button className="small" title="Back to the model list"
          onClick={() => { setCustom(false); onChange(allowEmpty ? "" : options[0] ?? ""); }}>
          list
        </button>
      </span>
    );
  }
  return (
    <select value={value} onChange={(e) => {
      if (e.target.value === "__custom__") { setCustom(true); onChange(""); }
      else onChange(e.target.value);
    }}>
      {allowEmpty && <option value="">{emptyLabel || "(default)"}</option>}
      {options.map((m) => <option key={m} value={m}>{m}</option>)}
      <option value="__custom__">Custom…</option>
    </select>
  );
}

// Editable LLM provider card: switch provider/model at runtime (incl. the
// VS Code bridge), test the connection, and save. Persists across restarts.
function LLMCard({ s, onSaved }: { s: SettingsSnapshot; onSaved: () => void }) {
  const [provider, setProvider] = useState(String(s.llm_provider));
  const [model, setModel] = useState(String(s.llm_model));
  const [chatModel, setChatModel] = useState(String(s.chat_model ?? ""));
  const [bridgeUrl, setBridgeUrl] = useState(String(s.bridge_url));
  const [ollamaUrl, setOllamaUrl] = useState(String(s.ollama_url ?? "http://localhost:11434"));
  const [apiKey, setApiKey] = useState("");
  const [busy, setBusy] = useState<"" | "test" | "save">("");
  const [test, setTest] = useState<TestResult | null>(null);
  const [error, setError] = useState("");

  const keyField: Record<string, string> = {
    anthropic: "anthropic_api_key", openai: "openai_api_key", gemini: "gemini_api_key",
  };
  const needsKey = provider in keyField;
  const viaBridge = provider === "bridge" || provider === "codex" || provider === "copilot";
  const isLocalCli = provider === "claude_local" || provider === "codex_local";
  const isOllama = provider === "ollama";
  const keyAlreadySet =
    (provider === "anthropic" && s.anthropic_key_set) ||
    (provider === "openai" && s.openai_key_set) ||
    (provider === "gemini" && s.gemini_key_set);

  const payload = () => {
    const p: Record<string, string> = { provider, model, chat_model: chatModel };
    if (viaBridge) p.bridge_url = bridgeUrl;
    if (isOllama) p.ollama_url = ollamaUrl;
    if (needsKey && apiKey) p[keyField[provider]] = apiKey;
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
      toast(`LLM settings saved — now using ${provider} / ${model}`, "success");
      onSaved();
    } catch (e) { setError(String(e)); toast(e, "error"); }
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
          // The previous provider's model id is never valid for the new one:
          // restore the saved values when returning to the saved provider,
          // otherwise default to the new provider's first catalog model.
          if (next === String(s.llm_provider)) {
            setModel(String(s.llm_model));
            setChatModel(String(s.chat_model ?? ""));
          } else {
            setModel(s.catalog.llm_models[next]?.[0] ?? "");
            setChatModel("");
          }
          setTest(null);
        }}>
          {s.catalog.llm_providers.map((p) => <option key={p} value={p}>{p}</option>)}
        </select>

        <label>Model</label>
        <ModelField key={`m-${provider}`} value={model} onChange={setModel}
          options={s.catalog.llm_models[provider] || []}
          placeholder="e.g. claude-opus-4-8" />

        <label>Chat model</label>
        <ModelField key={`c-${provider}`} value={chatModel} onChange={setChatModel}
          options={s.catalog.llm_models[provider] || []}
          allowEmpty emptyLabel="(same as model)"
          placeholder="faster model for Agent Chat, e.g. claude-haiku-4-5" />

        {viaBridge && (
          <>
            <label>Bridge URL</label>
            <input value={bridgeUrl} onChange={(e) => setBridgeUrl(e.target.value)}
              placeholder="http://localhost:3999" />
          </>
        )}

        {isOllama && (
          <>
            <label>Ollama URL</label>
            <input value={ollamaUrl} onChange={(e) => setOllamaUrl(e.target.value)}
              placeholder="http://localhost:11434" />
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

      {viaBridge && (
        <div className="muted small" style={{ marginTop: 8 }}>
          Requires the local bridge (claude_bridge.js) running on that port with the
          {" "}{provider === "copilot" ? "GitHub Copilot CLI" : provider === "codex" ? "Codex extension" : "Claude Code extension"}
          {" "}signed in. No API key needed.
        </div>
      )}

      {isLocalCli && (
        <div className="muted small" style={{ marginTop: 8 }}>
          Spawns your locally installed{" "}
          <span className="mono">{provider === "codex_local" ? "codex" : "claude"}</span> CLI
          directly — sign in once with{" "}
          <span className="mono">{provider === "codex_local" ? "codex login" : "claude login"}</span>
          {provider === "codex_local" ? " (ChatGPT account)" : ""}. No bridge server,
          no port, no API key.
        </div>
      )}

      {isOllama && (
        <div className="muted small" style={{ marginTop: 8 }}>
          Requires a local Ollama server (<span className="mono">ollama serve</span>) with the
          model pulled (<span className="mono">ollama pull {model || "llama3.3"}</span>).
          Runs fully offline — no API key needed.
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

// Hoisted out of BackendsCard: defining it inline re-created the component
// type every render, so React unmounted/remounted the selects on each change.
function BackendRow({ label, value, set, opts }: {
  label: string; value: string; set: (v: string) => void; opts: string[];
}) {
  return (
    <>
      <label>{label}</label>
      <select value={value} onChange={(e) => set(e.target.value)}>
        {opts.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </>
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
      toast("Storage backends saved — restart the server to apply", "success");
      onSaved();
    } catch (e) { setError(String(e)); toast(e, "error"); }
    finally { setBusy(false); }
  };

  return (
    <div className="card">
      <h2>Storage backends</h2>
      <div className="muted small" style={{ marginBottom: 10 }}>
        Applied on the next server restart (they hold live indexed data).
      </div>
      <div className="form-grid">
        <BackendRow label="Graph" value={graph} set={setGraph} opts={s.catalog.graph_backends} />
        <BackendRow label="Vectors" value={vector} set={setVector} opts={s.catalog.vector_backends} />
        <BackendRow label="Embeddings" value={embedding} set={setEmbedding}
          opts={s.catalog.embedding_providers} />
        <BackendRow label="Documents" value={documents} set={setDocuments}
          opts={s.catalog.document_backends} />
        <BackendRow label="Cache" value={cache} set={setCache} opts={s.catalog.cache_backends} />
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

/* White-label card: product name (UI sidebar, browser tab, client reports)
   and accent color. Applied live on save; reload to see the sidebar update. */
function BrandingCard({ s, onSaved }: {
  s: SettingsSnapshot; onSaved: () => void;
}) {
  const [name, setName] = useState(String(s.brand_name ?? "CodeForge"));
  const [accent, setAccent] = useState(String(s.brand_accent ?? "") || "#4F46E5");
  const [busy, setBusy] = useState(false);

  const save = async () => {
    setBusy(true);
    try {
      await api.put("/api/settings/branding",
        { brand_name: name, brand_accent: accent });
      toast("Branding saved — reload to apply everywhere", "success");
      onSaved();
    } catch (e) { toast(String(e), "error"); }
    finally { setBusy(false); }
  };

  return (
    <div className="card">
      <h2>Branding</h2>
      <div className="muted small" style={{ marginBottom: 8 }}>
        White-label this deployment: the name and accent appear in the UI,
        browser tab, notifications, and client-facing run reports.
      </div>
      <label>Product name</label>
      <input value={name} maxLength={60}
        onChange={(e) => setName(e.target.value)} />
      <label>Accent color</label>
      <div className="row">
        <input type="color" value={accent} style={{ width: 44, padding: 2 }}
          onChange={(e) => setAccent(e.target.value)} />
        <input value={accent} style={{ width: 110 }}
          onChange={(e) => setAccent(e.target.value)} />
      </div>
      <div className="row" style={{ marginTop: 10 }}>
        <button className="primary" disabled={busy || !name.trim()} onClick={save}>
          Save</button>
      </div>
    </div>
  );
}

export default function Settings() {
  const [settings, setSettings] = useState<SettingsSnapshot | null>(null);
  const [metrics, setMetrics] = useState<SettingsMap | null>(null);
  const [error, setError] = useState("");

  const loadSettings = () =>
    api.get<SettingsSnapshot>("/api/settings").then(setSettings)
      .catch((e) => setError(String(e)));

  useEffect(() => {
    loadSettings();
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
        <BrandingCard s={settings} onSaved={loadSettings} />
        <BackendsCard s={settings} onSaved={loadSettings} />
        <div className="card">
          <h2>Connectors</h2>
          <div className="muted small">
            Connector configuration moved to the dedicated <strong>Connectors</strong> page
            in the sidebar — searchable catalog, connection status, and live
            health checks per integration.
          </div>
        </div>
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
