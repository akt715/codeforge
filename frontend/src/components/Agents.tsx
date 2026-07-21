/* Agents page: every flow agent (8 specialists + the test agent) with its
   own LLM routing, availability toggle, and extra focus areas. Resolution
   order for the provider serving a call: node config > this profile >
   platform default (Settings → LLM provider). */

import { useEffect, useState } from "react";
import { api, AgentInfo, AgentProbe } from "../api";
import { Icon, toast } from "./ui";

interface Catalog { llm_providers: string[]; llm_models: Record<string, string[]> }

/* Account-login CLI backends get a friendly name; API-key providers keep
   their id. Keep in sync with integrations/agent_clis.py. */
const PROVIDER_LABELS: Record<string, string> = {
  claude_local: "claude_local — Claude Code CLI (account login)",
  codex_local: "codex_local — Codex CLI (ChatGPT login)",
  bridge: "bridge — Claude Code via bridge",
  codex: "codex — ChatGPT login via bridge",
  copilot: "copilot — GitHub login",
};

function AgentCard({ agent, catalog, onSaved }: {
  agent: AgentInfo; catalog: Catalog | null; onSaved: () => void;
}) {
  const p = agent.profile;
  const [provider, setProvider] = useState(p.provider);
  const [model, setModel] = useState(p.model);
  const [maxTokens, setMaxTokens] = useState(p.max_tokens ? String(p.max_tokens) : "");
  const [extraFocus, setExtraFocus] = useState(p.extra_focus);
  const [maxSteps, setMaxSteps] = useState(p.max_steps ? String(p.max_steps) : "");
  const [busy, setBusy] = useState<"" | "save" | "test">("");
  const [probe, setProbe] = useState<AgentProbe | null>(null);
  // the test agent runs suites, not an investigation tool loop — no turns knob
  const hasTurns = agent.role !== "test";

  const dirty = provider !== p.provider || model !== p.model
    || extraFocus !== p.extra_focus
    || (maxTokens ? Number(maxTokens) : 0) !== p.max_tokens
    || (maxSteps ? Number(maxSteps) : 0) !== (p.max_steps || 0);
  const custom = p.provider || p.model;
  // Progressive disclosure: an untouched, enabled agent is the common case
  // (12 of these render at once) — collapse it to a one-line summary. Open
  // by default only the ones that already need a look: customized routing
  // or disabled. Once a user opens a card by hand, respect that instead of
  // re-collapsing it on save.
  const [open, setOpen] = useState(Boolean(custom) || !p.enabled);

  const save = async (changes?: Record<string, unknown>) => {
    setBusy("save");
    try {
      await api.put(`/api/agents/${agent.role}`, changes ?? {
        provider, model, max_tokens: maxTokens ? Number(maxTokens) : 0,
        extra_focus: extraFocus,
        ...(hasTurns ? { max_steps: maxSteps ? Math.min(Number(maxSteps), 32) : 0 } : {}),
      });
      toast(`${agent.title} updated`, "success");
      onSaved();
    } catch (e) { toast(e, "error"); }
    finally { setBusy(""); }
  };

  const runProbe = async () => {
    setBusy("test"); setProbe(null);
    try { setProbe(await api.post<AgentProbe>(`/api/agents/${agent.role}/test`)); }
    catch (e) { toast(e, "error"); }
    finally { setBusy(""); }
  };

  return (
    <div className="card agent-card" style={{ opacity: p.enabled ? 1 : 0.55 }}>
      <div className="row spread agent-card-head" onClick={() => setOpen((o) => !o)}>
        <div className="row" style={{ gap: 8, minWidth: 0 }}>
          <Icon name="chevron-right" size={13}
            className={`agent-caret ${open ? "open" : ""}`} />
          <div style={{ minWidth: 0 }}>
            <strong>{agent.title}</strong>{" "}
            <span className="badge purple">{agent.node_type}</span>{" "}
            {custom ? <span className="badge blue">custom LLM</span>
              : <span className="badge">platform default</span>}
            {!p.enabled && <span className="badge red"> disabled</span>}
            {!open && <div className="muted small agent-focus-collapsed">{agent.focus}</div>}
          </div>
        </div>
        <label className="row small" style={{ cursor: "pointer", gap: 6, flexShrink: 0 }}
          onClick={(e) => e.stopPropagation()}>
          <input type="checkbox" checked={p.enabled}
            onChange={(e) => save({ enabled: e.target.checked })} />
          enabled
        </label>
      </div>

      {open && (<>
      <div className="muted small" style={{ margin: "4px 0 10px" }}>{agent.focus}</div>

      <div className="form-grid">
        <label>Provider</label>
        <div>
          <select value={provider} style={{ width: "100%" }}
            onChange={(e) => { setProvider(e.target.value); setProbe(null); }}>
            <option value="">(platform default)</option>
            {(catalog?.llm_providers ?? []).map((x) =>
              <option key={x} value={x}>{PROVIDER_LABELS[x] ?? x}</option>)}
          </select>
          {["claude_local", "codex_local"].includes(provider) && (
            <div className="muted small" style={{ marginTop: 4 }}>
              spawns your locally signed-in CLI directly — account login, no
              API key, no bridge (see Connectors → Coding agents)
            </div>
          )}
          {["bridge", "codex", "copilot"].includes(provider) && (
            <div className="muted small" style={{ marginTop: 4 }}>
              runs your locally logged-in CLI through the bridge — account
              login, no API key (see Connectors → Coding agents)
            </div>
          )}
        </div>

        <label>Model</label>
        <input value={model} onChange={(e) => setModel(e.target.value)}
          list={`agent-models-${agent.role}`}
          placeholder="(platform default)" />
        <datalist id={`agent-models-${agent.role}`}>
          {(catalog?.llm_models[provider || ""] ?? []).map((m) =>
            <option key={m} value={m} />)}
        </datalist>

        <label>Max tokens</label>
        <input value={maxTokens} onChange={(e) => setMaxTokens(e.target.value.replace(/\D/g, ""))}
          placeholder="2000" />

        {hasTurns && (<>
          <label title="Tool calls the agent may spend investigating the repository before its final report. Raise it for deeper coverage of large repos; costs more LLM calls.">
            Investigation turns</label>
          <input value={maxSteps} onChange={(e) => setMaxSteps(e.target.value.replace(/\D/g, ""))}
            placeholder="6 (max 32)" />
        </>)}

        <label>Extra focus</label>
        <input value={extraFocus} onChange={(e) => setExtraFocus(e.target.value)}
          placeholder="e.g. PCI-DSS scope — appended to the specialty" />
      </div>

      <div className="row" style={{ marginTop: 10 }}>
        <button onClick={runProbe} disabled={busy !== ""}>
          {busy === "test" ? "Testing…" : "Test"}
        </button>
        <button className="primary" onClick={() => save()} disabled={busy !== "" || !dirty}>
          {busy === "save" ? "Saving…" : "Save"}
        </button>
      </div>

      {probe && (
        <div className={`callout ${probe.ok ? "ok" : "err"} small`} style={{ marginTop: 10 }}>
          {probe.ok
            ? `✓ ${probe.provider}${probe.model ? ` / ${probe.model}` : ""} reachable` +
              `${probe.latency_ms != null ? ` (${probe.latency_ms} ms)` : ""}`
            : `✗ ${probe.provider} failed: ${probe.error}`}
        </div>
      )}
      </>)}
    </div>
  );
}

export default function Agents() {
  const [agents, setAgents] = useState<AgentInfo[]>([]);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [error, setError] = useState("");

  const load = () =>
    api.get<AgentInfo[]>("/api/agents").then(setAgents)
      .catch((e) => setError(String(e)));

  useEffect(() => {
    load();
    api.get<{ catalog: Catalog }>("/api/settings")
      .then((s) => setCatalog(s.catalog)).catch(() => {});
  }, []);

  if (error) return <div className="error-text">{error}</div>;

  return (
    <div>
      <h1>Agents</h1>
      <div className="muted small" style={{ marginBottom: 12 }}>
        <Icon name="cpu" size={13} /> Each agent can run on its own LLM and is
        locked to its domain — off-topic subjects come back as
        <span className="mono"> out_of_domain</span>. A node-level
        provider/model in the designer overrides the profile here; blank
        fields inherit the platform default.
      </div>
      <div className="grid cols3">
        {agents.map((a) => (
          <AgentCard key={a.role} agent={a} catalog={catalog} onSaved={load} />
        ))}
      </div>
    </div>
  );
}
