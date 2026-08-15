import { Fragment, useEffect, useState } from "react";
import { api } from "../api";
import { toast } from "./ui";

type SettingsMap = Record<string, string | number | boolean>;

interface EmbeddingModelInfo {
  id: string; dim: number; free: boolean; note: string;
  /** Token window. 0 = not applicable (the local hash embedder). A window
      narrower than the configured chunk size silently truncates every chunk. */
  context: number;
}

interface Catalog {
  llm_providers: string[];
  llm_models: Record<string, string[]>;
  graph_backends: string[];
  vector_backends: string[];
  embedding_providers: string[];
  embedding_models: Record<string, EmbeddingModelInfo[]>;
  document_backends: string[];
  cache_backends: string[];
  rerank_providers: string[];
}

/* What the server reports is *actually* running. Every stage of retrieval
   degrades silently by design (no sqlite-vec → brute force, no key → local hash
   embedder, mock LLM → no reranking), so the UI must show the live truth rather
   than echo back the saved settings. */
interface RetrievalStatus {
  embedder: string; dim: number; vector_backend: string; hybrid: boolean;
  reranker: string; candidates: number; neighbor_expansion: number;
  vector_status: { dense?: string; lexical?: string; fusion?: string };
  chunking: { target: number; max: number; overlap: number; contextualized: boolean };
}

interface EmbeddingTest {
  ok: boolean; provider: string; model?: string; dim?: number;
  latency_ms?: number; normalized?: boolean; asymmetric?: boolean;
  task_types_active?: boolean | null; rpm?: number; tpm?: number;
  local?: boolean; context_window?: number; window_warning?: string;
  reindex_required?: boolean; note?: string; error?: string;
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

const LLM_PROVIDER_LABELS: Record<string, string> = {
  ollama_cloud: "Ollama Cloud (API key)",
};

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
    ollama_cloud: "ollama_api_key",
  };
  const needsKey = provider in keyField;
  const viaBridge = provider === "bridge" || provider === "codex" || provider === "copilot";
  const isLocalCli = provider === "claude_local" || provider === "codex_local";
  const isOllama = provider === "ollama";
  const keyAlreadySet =
    (provider === "anthropic" && s.anthropic_key_set) ||
    (provider === "openai" && s.openai_key_set) ||
    (provider === "gemini" && s.gemini_key_set) ||
    (provider === "ollama_cloud" && s.ollama_key_set);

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
          {s.catalog.llm_providers.map((p) => <option key={p} value={p}>{LLM_PROVIDER_LABELS[p] ?? p}</option>)}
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

      {provider === "ollama_cloud" && (
        <div className="muted small" style={{ marginTop: 8 }}>
          Uses Ollama Cloud at <span className="mono">ollama.com</span>. Enter an
          Ollama API key above and choose a cloud model such as <span className="mono">gpt-oss:120b</span>.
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

/* ------------------------------------------------------------------ RAG ---
   Retrieval is configured across two cards on purpose, split by whether a
   change is safe to apply immediately:

   - EmbeddingsCard owns the *vector space*. Changing provider/model/dimension
     invalidates every stored vector and the ANN index is typed to a fixed
     dimension, so those changes are staged for restart and need a reindex.
     Credentials and rate limits do not touch the vector space, so they apply
     live.
   - RetrievalCard owns *query-time behaviour* (hybrid, reranking, candidate
     depth) plus chunk sizing. All hot-applied; chunk sizing affects only newly
     ingested documents, which is why it offers a reindex.                    */

function Num({ label, value, set, min, max, step = 1, hint }: {
  label: string; value: number; set: (n: number) => void;
  min?: number; max?: number; step?: number; hint?: string;
}) {
  return (
    <>
      <label title={hint}>{label}</label>
      <span className="row" style={{ gap: 8, alignItems: "center" }}>
        <input type="number" value={value} min={min} max={max} step={step}
          style={{ width: 110 }}
          onChange={(e) => set(Number(e.target.value))} />
        {hint && <span className="muted small">{hint}</span>}
      </span>
    </>
  );
}

function Toggle({ label, value, set, hint }: {
  label: string; value: boolean; set: (b: boolean) => void; hint?: string;
}) {
  return (
    <>
      <label>{label}</label>
      <span className="row" style={{ gap: 8, alignItems: "center" }}>
        <input type="checkbox" checked={value} style={{ width: 16 }}
          onChange={(e) => set(e.target.checked)} />
        {hint && <span className="muted small">{hint}</span>}
      </span>
    </>
  );
}

function EmbeddingsCard({ s, live, onSaved }: {
  s: SettingsSnapshot; live: RetrievalStatus | null; onSaved: () => void;
}) {
  const catalog = s.catalog.embedding_models || {};
  const [provider, setProvider] = useState(String(s.embedding_provider));
  const [model, setModel] = useState(String(s.embedding_model));
  const [dim, setDim] = useState(Number(s.embedding_dim ?? 0));
  const [apiKey, setApiKey] = useState("");
  const [ollamaUrl, setOllamaUrl] = useState(
    String(s.ollama_url ?? "http://localhost:11434"));
  const [tpm, setTpm] = useState(Number(s.embedding_tpm ?? 0));
  const [busy, setBusy] = useState<"" | "test" | "save">("");
  const [test, setTest] = useState<EmbeddingTest | null>(null);
  const [error, setError] = useState("");

  const models = catalog[provider] || [];
  const chosen = models.find((m) => m.id === model);
  const keyField: Record<string, string> = {
    openai: "openai_key_set", gemini: "gemini_key_set",
  };
  const needsKey = provider in keyField;
  const keySet = needsKey && Boolean(s[keyField[provider]]);
  const paced = provider === "gemini";
  const isOllama = provider === "ollama";

  // A model window narrower than the chunk target means every chunk is clipped.
  // mxbai-embed-large's 512 tokens is the usual trap — it is smaller than the
  // default 512-token target once the contextual prefix is added.
  const chunkTarget = Number(s.chunk_target_tokens ?? 512);
  const windowTooSmall = Boolean(chosen?.context) && chosen!.context < chunkTarget + 64;
  // Only the embedding-related staged changes; the shared pending_restart map
  // also carries graph/document/cache edits owned by another card.
  const embeddingPending = Object.entries(s.pending_restart || {})
    .filter(([k]) => k.startsWith("embedding_"))
    .map(([k, v]) => `${k.replace("embedding_", "")} → ${v}`);

  // Changing the space is the expensive path — surface it before they click.
  const spaceChanged = provider !== String(s.embedding_provider)
    || model !== String(s.embedding_model)
    || dim !== Number(s.embedding_dim ?? 0);

  const switchProvider = (next: string) => {
    setProvider(next);
    setTest(null);
    if (next === String(s.embedding_provider)) {
      setModel(String(s.embedding_model));
      setDim(Number(s.embedding_dim ?? 0));
    } else {
      const first = (catalog[next] || [])[0];
      setModel(first?.id ?? "");
      setDim(first?.dim ?? 0);
    }
  };

  const runTest = async () => {
    setBusy("test"); setError(""); setTest(null);
    try {
      setTest(await api.post<EmbeddingTest>("/api/settings/embeddings/test",
        { provider, model, api_key: apiKey, dim, base_url: isOllama ? ollamaUrl : "" }));
    } catch (e) { setError(String(e)); }
    finally { setBusy(""); }
  };

  const save = async () => {
    setBusy("save"); setError("");
    try {
      const r = await api.put<{ restart_required: boolean; reindex_required: boolean }>(
        "/api/settings/embeddings",
        { provider, model, dim, api_key: apiKey, tpm,
          base_url: isOllama ? ollamaUrl : "" });
      setApiKey("");
      toast(r.restart_required
        ? "Saved — restart the server, then reindex to rebuild vectors"
        : "Embedding settings applied", r.restart_required ? "info" : "success");
      onSaved();
    } catch (e) { setError(String(e)); toast(e, "error"); }
    finally { setBusy(""); }
  };

  return (
    <div className="card">
      <h2>Embeddings (RAG)</h2>
      <div className="muted small" style={{ marginBottom: 10 }}>
        The model that turns text into vectors. Credentials and rate limits apply
        immediately; changing provider, model or dimension changes the vector
        space, so it applies on restart and needs a reindex.
      </div>

      {live && (
        <div className="callout" style={{ marginBottom: 12 }}>
          <strong>Live:</strong>{" "}
          <span className="mono">{live.embedder}</span> · {live.dim}d
          {live.embedder.startsWith("local-hash") && (
            <span className="badge" style={{ marginLeft: 8 }}>lexical only</span>
          )}
        </div>
      )}

      <div className="form-grid">
        <label>Provider</label>
        <select value={provider} onChange={(e) => switchProvider(e.target.value)}>
          {s.catalog.embedding_providers.map((p) => (
            <option key={p} value={p}>{p}</option>
          ))}
        </select>

        <label>Model</label>
        <select value={model} onChange={(e) => {
          setModel(e.target.value);
          const info = models.find((m) => m.id === e.target.value);
          if (info) setDim(info.dim);
          setTest(null);
        }}>
          {models.length === 0 && <option value={model}>{model}</option>}
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.id} — {m.dim}d {m.free ? "(free)" : ""}
            </option>
          ))}
        </select>

        <Num label="Dimensions" value={dim} set={setDim} min={0} max={4096}
          hint={chosen ? `native ${chosen.dim} — lower truncates (Matryoshka)` : ""} />

        {needsKey && (
          <>
            <label>API key</label>
            <input type="password" value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={keySet ? "•••• (saved — leave blank to keep)" : "required"} />
          </>
        )}

        {isOllama && (
          <>
            <label>Ollama URL</label>
            <input value={ollamaUrl} onChange={(e) => setOllamaUrl(e.target.value)}
              placeholder="http://localhost:11434" />
          </>
        )}

        {paced && (
          <Num label="Tokens / min" value={tpm} set={setTpm} min={-1} max={100000000}
            hint="0 = free-tier default (~27k), -1 = unlimited (paid tier)" />
        )}
      </div>

      {chosen && (
        <div className="muted small" style={{ marginTop: 8 }}>{chosen.note}</div>
      )}

      {provider === "local" && (
        <div className="callout warn" style={{ marginTop: 10 }}>
          The local embedder is a hash of tokens, not a semantic model — it cannot
          match a paraphrase. Fine for offline demos and tests. If you run Ollama,
          switch to it: free, offline, unmetered, and actually semantic.
        </div>
      )}

      {isOllama && (
        <div className="muted small" style={{ marginTop: 8 }}>
          Requires a running Ollama (<span className="mono">ollama serve</span>) with the
          model pulled: <span className="mono">ollama pull {model || "nomic-embed-text"}</span>.
          Free, unmetered, and nothing leaves this machine.
        </div>
      )}

      {windowTooSmall && (
        <div className="callout warn" style={{ marginTop: 10 }}>
          <strong>{model}</strong> has a {chosen!.context}-token window, but chunks target{" "}
          {chunkTarget} tokens — every chunk would be truncated. Lower{" "}
          <strong>Chunk size</strong> to about {Math.max(64, chosen!.context - 128)} in
          Retrieval &amp; reranking, or pick a model with a larger window.
        </div>
      )}

      {spaceChanged && (
        <div className="callout warn" style={{ marginTop: 10 }}>
          Vector space change. Existing vectors become unusable — after
          restarting, run <strong>Reindex</strong> below to rebuild them.
        </div>
      )}

      {embeddingPending.length > 0 && (
        <div className="callout warn" style={{ marginTop: 10 }}>
          Waiting for restart: {embeddingPending.join(", ")}. The API key, if you
          changed one, is already saved and live.
        </div>
      )}

      <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
        <button onClick={runTest} disabled={busy !== ""}>
          {busy === "test" ? "Testing…" : "Test"}
        </button>
        <button className="primary" onClick={save} disabled={busy !== ""}>
          {busy === "save" ? "Saving…" : spaceChanged ? "Save (restart to apply)" : "Save & apply"}
        </button>
      </div>

      {test && (
        <div className={`callout ${test.ok ? "ok" : "err"}`} style={{ marginTop: 12 }}>
          {test.ok ? (
            <>
              ✓ {test.model} · {test.dim}d
              {test.latency_ms != null && ` · ${test.latency_ms} ms`}
              {test.normalized === false && " · ⚠ not unit-normalized"}
              {test.asymmetric && (
                <> · query/document aware{test.task_types_active === false && " ⚠ (hint ignored)"}</>
              )}
              {test.local && " · local, free"}
              {Boolean(test.context_window) && ` · ${test.context_window!.toLocaleString()}-token window`}
              {Boolean(test.tpm) && ` · paced to ${test.tpm!.toLocaleString()} tok/min`}
              {test.window_warning && (
                <div className="muted small" style={{ marginTop: 6 }}>⚠ {test.window_warning}</div>
              )}
              {test.note && <div className="muted small" style={{ marginTop: 6 }}>{test.note}</div>}
            </>
          ) : `✗ ${test.error}`}
        </div>
      )}
      {error && <div className="error-text" style={{ marginTop: 10 }}>{error}</div>}
    </div>
  );
}

function RetrievalCard({ s, live, onSaved }: {
  s: SettingsSnapshot; live: RetrievalStatus | null; onSaved: () => void;
}) {
  const [vector, setVector] = useState(String(s.vector_backend));
  const [hybrid, setHybrid] = useState(Boolean(s.retrieval_hybrid));
  const [candidates, setCandidates] = useState(Number(s.retrieval_candidates ?? 50));
  const [expand, setExpand] = useState(Number(s.retrieval_neighbor_expansion ?? 1));
  const [denseW, setDenseW] = useState(Number(s.hybrid_dense_weight ?? 1));
  const [lexW, setLexW] = useState(Number(s.hybrid_lexical_weight ?? 1));
  const [rerank, setRerank] = useState(String(s.rerank_provider ?? "none"));
  const [rerankModel, setRerankModel] = useState(String(s.rerank_model ?? ""));
  const [rerankMin, setRerankMin] = useState(Number(s.rerank_min_score ?? 2));
  const [target, setTarget] = useState(Number(s.chunk_target_tokens ?? 512));
  const [overlap, setOverlap] = useState(Number(s.chunk_overlap_tokens ?? 64));
  const [ctxPrefix, setCtxPrefix] = useState(Boolean(s.chunk_contextualize ?? true));
  const [busy, setBusy] = useState<"" | "save" | "vector" | "reindex">("");
  const [error, setError] = useState("");

  const llmModels = s.catalog.llm_models[String(s.llm_provider)] || [];
  const mockLlm = String(s.llm_provider) === "mock";
  const backendHasHybrid = vector === "sqlite-hybrid";

  const save = async () => {
    setBusy("save"); setError("");
    try {
      const r = await api.put<{ reindex_recommended: boolean }>("/api/settings/retrieval", {
        retrieval_hybrid: hybrid, retrieval_candidates: candidates,
        retrieval_neighbor_expansion: expand,
        hybrid_dense_weight: denseW, hybrid_lexical_weight: lexW,
        rerank_provider: rerank, rerank_model: rerankModel,
        rerank_min_score: rerankMin,
        chunk_target_tokens: target, chunk_overlap_tokens: overlap,
        chunk_contextualize: ctxPrefix,
      });
      toast(r.reindex_recommended
        ? "Applied — chunking changed, reindex to rebuild existing documents"
        : "Retrieval settings applied", "success");
      onSaved();
    } catch (e) { setError(String(e)); toast(e, "error"); }
    finally { setBusy(""); }
  };

  const saveVector = async () => {
    setBusy("vector"); setError("");
    try {
      await api.put("/api/settings/backends", { vector_backend: vector });
      toast("Vector backend saved — restart to apply", "info");
      onSaved();
    } catch (e) { setError(String(e)); toast(e, "error"); }
    finally { setBusy(""); }
  };

  const reindex = async () => {
    setBusy("reindex"); setError("");
    try {
      const r = await api.post<{ documents: number; chunks: number; failed: number }>(
        "/api/knowledge/reindex", { scope: "" });
      toast(`Reindexed ${r.documents} documents into ${r.chunks} chunks`
        + (r.failed ? ` (${r.failed} failed)` : ""), r.failed ? "error" : "success");
      onSaved();
    } catch (e) { setError(String(e)); toast(e, "error"); }
    finally { setBusy(""); }
  };

  return (
    <div className="card">
      <h2>Retrieval &amp; reranking</h2>
      <div className="muted small" style={{ marginBottom: 10 }}>
        How a search finds passages. Applied immediately — chunk sizing affects
        newly ingested documents only.
      </div>

      {live && (
        <div className="callout" style={{ marginBottom: 12 }}>
          <strong>Live:</strong> dense{" "}
          <span className="mono">{live.vector_status.dense ?? "—"}</span> · keyword{" "}
          <span className="mono">{live.vector_status.lexical ?? "—"}</span> · fusion{" "}
          <span className="mono">{live.vector_status.fusion ?? "—"}</span> · reranker{" "}
          <span className="mono">{live.reranker}</span>
        </div>
      )}

      <div className="form-grid">
        <label>Vector store</label>
        <span className="row" style={{ gap: 6 }}>
          <select value={vector} style={{ flex: 1 }}
            onChange={(e) => setVector(e.target.value)}>
            {s.catalog.vector_backends.map((b) => <option key={b} value={b}>{b}</option>)}
          </select>
          {vector !== String(s.vector_backend) && (
            <button className="small" onClick={saveVector} disabled={busy !== ""}>
              {busy === "vector" ? "…" : "stage"}
            </button>
          )}
        </span>

        <Toggle label="Hybrid search" value={hybrid} set={setHybrid}
          hint="dense + BM25 keyword, fused by rank (RRF)" />

        <Num label="Candidate depth" value={candidates} set={setCandidates}
          min={1} max={500} hint="fetched per leg before fusion / reranking" />

        <Num label="Neighbour expansion" value={expand} set={setExpand} min={0} max={5}
          hint="adjacent chunks included around each hit" />

        <Num label="Dense weight" value={denseW} set={setDenseW}
          min={0} max={10} step={0.1} hint="RRF bias toward semantic matches" />

        <Num label="Keyword weight" value={lexW} set={setLexW}
          min={0} max={10} step={0.1} hint="RRF bias toward exact terms" />

        <label>Reranker</label>
        <select value={rerank} onChange={(e) => setRerank(e.target.value)}>
          {(s.catalog.rerank_providers || ["none", "llm"]).map((p) => (
            <option key={p} value={p}>{p === "llm" ? "llm (one call per search)" : p}</option>
          ))}
        </select>

        {rerank === "llm" && (
          <>
            <label>Rerank model</label>
            <ModelField key={`rr-${s.llm_provider}`} value={rerankModel}
              onChange={setRerankModel} options={llmModels}
              allowEmpty emptyLabel="(platform LLM model)"
              placeholder="a small fast model is ideal" />

            <Num label="Min score" value={rerankMin} set={setRerankMin}
              min={0} max={10} step={0.5} hint="0-10; below this a passage is dropped" />
          </>
        )}

        <Num label="Chunk size" value={target} set={setTarget} min={64} max={4000}
          hint="target tokens per chunk" />

        <Num label="Chunk overlap" value={overlap} set={setOverlap} min={0} max={1000}
          hint="tokens repeated from the previous chunk" />

        <Toggle label="Context prefix" value={ctxPrefix} set={setCtxPrefix}
          hint="prepend title + section breadcrumb to each chunk" />
      </div>

      {hybrid && !backendHasHybrid && (
        <div className="callout warn" style={{ marginTop: 10 }}>
          Hybrid is on but <span className="mono">{vector}</span> has no keyword
          index — searches stay dense-only. Switch the vector store to{" "}
          <span className="mono">sqlite-hybrid</span> and restart.
        </div>
      )}

      {rerank === "llm" && mockLlm && (
        <div className="callout warn" style={{ marginTop: 10 }}>
          The LLM provider is <span className="mono">mock</span>, so reranking stays
          off — a deterministic mock's relevance scores would be noise. Configure a
          real LLM provider above.
        </div>
      )}

      <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
        <button className="primary" onClick={save} disabled={busy !== ""}>
          {busy === "save" ? "Applying…" : "Save & apply"}
        </button>
        <button onClick={reindex} disabled={busy !== ""}
          title="Re-chunk and re-embed every stored document with the current settings">
          {busy === "reindex" ? "Reindexing…" : "Reindex knowledge"}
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
  const [retrieval, setRetrieval] = useState<RetrievalStatus | null>(null);
  const [metrics, setMetrics] = useState<SettingsMap | null>(null);
  const [error, setError] = useState("");

  const loadSettings = () => {
    // The live retrieval status is fetched alongside the snapshot because it can
    // disagree with it: settings say what was requested, this says what the
    // server managed to build.
    api.get<RetrievalStatus>("/api/knowledge/retrieval")
      .then(setRetrieval).catch(() => setRetrieval(null));
    return api.get<SettingsSnapshot>("/api/settings").then(setSettings)
      .catch((e) => setError(String(e)));
  };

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
        <EmbeddingsCard s={settings} live={retrieval} onSaved={loadSettings} />
        <RetrievalCard s={settings} live={retrieval} onSaved={loadSettings} />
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
