import { lazy, Suspense, useEffect, useState } from "react";
import { api, GatePolicy, ImpactResult, JuryConfig, Repo, TrustOverview } from "../api";
import { useLiveRefresh } from "../live";
import { ImpactView, RiskGauge } from "./BlastRadius";
import type { StudioView } from "./Flows";
import { JurorChip } from "./Jury";
import { EmptyState, Icon, Skeleton, toast } from "./ui";
import { WF_STATE_BADGE } from "./WorkflowDetail";

const Canary = lazy(() => import("./Canary"));
const Evidence = lazy(() => import("./Evidence"));

/* Trust Center — the four answers a careful approver needs before saying yes
   to an AI-written change, and an auditor needs afterwards:

     Blast radius  what can this change break?           (code graph)
     Review jury   would another model agree?            (cross-vendor review)
     Canary        does the reviewer catch real bugs?    (planted in our code)
     Evidence      can we prove what happened?           (signed, hash-chained)

   Tabs are addressable (#/trust/<tab>) so a link can open straight onto one. */

type Tab = "overview" | "impact" | "canary" | "evidence" | "settings";
const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: "overview", label: "Overview", icon: "activity" },
  { id: "impact", label: "Blast radius", icon: "radar" },
  { id: "canary", label: "Reviewer canary", icon: "bug" },
  { id: "evidence", label: "Evidence", icon: "shield-check" },
  { id: "settings", label: "Jury & gates", icon: "sliders" },
];

const PILLARS: { tab: Tab; icon: string; title: string; question: string; body: string }[] = [
  { tab: "impact", icon: "radar", title: "Blast radius", question: "What can this change break?",
    body: "Dependents, transitive reach, covering tests, centrality, churn and owners — read off the code graph at every gate." },
  { tab: "settings", icon: "scale", title: "Review jury", question: "Would another model agree?",
    body: "The same diff judged by models from different vendors. Disagreement is surfaced, never averaged away." },
  { tab: "canary", icon: "bug", title: "Reviewer canary", question: "Does the reviewer catch real bugs?",
    body: "Known bugs planted in your own code. Each model gets a catch rate and a false-alarm rate — on this repository." },
  { tab: "evidence", icon: "shield-check", title: "Evidence packs", question: "Can we prove what happened?",
    body: "Every change signed (Ed25519) and hash-chained: request, diff, models, findings, and who approved each gate." },
];

export default function Trust({ repo, repos, onOpenStudio, tab, onTab }: {
  repo: Repo | null; repos: Repo[]; onOpenStudio: (v: StudioView) => void;
  tab?: string; onTab?: (t: string) => void;
}) {
  const current: Tab = (TABS.some((t) => t.id === tab) ? tab : "overview") as Tab;
  const go = (t: Tab) => onTab?.(t);
  return (
    <div className="trust-page">
      <div className="trust-hero">
        <div>
          <h1 style={{ marginBottom: 4 }}><Icon name="shield" size={20} /> Trust Center</h1>
          <p className="muted" style={{ margin: 0, maxWidth: 760 }}>
            Evidence the people at your approval gates can act on — and that someone who was
            not in the room can check later. Works with any mix of model vendors, fully offline
            if you need it.</p>
        </div>
      </div>
      <div className="pillars">
        {PILLARS.map((p) => (
          <button key={p.title} className={`pillar ${current === p.tab ? "active" : ""}`}
            onClick={() => go(p.tab)}>
            <span className="pillar-icon"><Icon name={p.icon} size={16} /></span>
            <span className="pillar-title">{p.title}</span>
            <span className="pillar-q">{p.question}</span>
            <span className="pillar-body">{p.body}</span>
          </button>
        ))}
      </div>
      <div className="tabs" role="tablist">
        {TABS.map((t) => (
          <button key={t.id} role="tab" aria-selected={current === t.id}
            className={`tab ${current === t.id ? "active" : ""}`} onClick={() => go(t.id)}>
            <Icon name={t.icon} size={14} /> {t.label}
          </button>
        ))}
      </div>
      <Suspense fallback={<Skeleton h={200} />}>
        {current === "overview" && <Overview repo={repo} onOpenStudio={onOpenStudio}
          onTab={go} />}
        {current === "impact" && <WhatIf repo={repo} repos={repos} />}
        {current === "canary" && <Canary repo={repo} />}
        {current === "evidence" && <Evidence onOpenStudio={onOpenStudio} />}
        {current === "settings" && <Settings />}
      </Suspense>
    </div>
  );
}

/* ================= overview ================= */

function Kpi({ value, label, sub, tone }: {
  value: React.ReactNode; label: string; sub?: React.ReactNode; tone?: string;
}) {
  return (
    <div className={`kpi ${tone ?? ""}`}>
      <div className="kpi-value">{value}</div>
      <div className="kpi-label">{label}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  );
}

const CONSENSUS_BADGE: Record<string, [string, string]> = {
  approve: ["green", "approve"], request_changes: ["red", "changes"],
  split: ["yellow", "split"], no_quorum: ["", "no verdict"],
};

function Overview({ repo, onOpenStudio, onTab }: {
  repo: Repo | null; onOpenStudio: (v: StudioView) => void; onTab: (t: Tab) => void;
}) {
  const [data, setData] = useState<TrustOverview | null>(null);
  const [allRepos, setAllRepos] = useState(false);
  const load = () => api.get<TrustOverview>(
    `/api/trust/overview${!allRepos && repo ? `?repo_id=${repo.id}` : ""}`)
    .then(setData).catch((e) => toast(e, "error"));
  useLiveRefresh(load, { topics: ["workflow.transition", "trust."], fallbackMs: 20000,
    safetyMs: 60000, debounceMs: 600 }, [repo?.id, allRepos]);

  if (!data) return <Skeleton h={260} />;
  const riskTotal = data.risk.low + data.risk.medium + data.risk.high;
  const humans = data.gates.approved_by_humans, autos = data.gates.approved_by_automation;
  return (
    <>
      <div className="row spread" style={{ margin: "4px 0 10px" }}>
        <span className="small muted">
          {allRepos || !repo ? "All repositories" : repo.name} · last {data.workflows} code
          change{data.workflows === 1 ? "" : "s"}</span>
        {repo && (
          <label className="small row" style={{ gap: 6 }}>
            <input type="checkbox" checked={allRepos} onChange={(e) => setAllRepos(e.target.checked)} />
            all repositories</label>
        )}
      </div>
      <div className="kpi-grid">
        <Kpi value={data.with_diff} label="changes with a diff"
          sub={`${data.workflows} code changes started`} />
        <Kpi value={data.risk.mean ?? "—"} label="mean blast-radius risk"
          sub={<RiskSplit risk={data.risk} total={riskTotal} />} />
        {data.policy.enabled
          ? <Kpi value={data.risk.over_threshold} label="changes the gate policy governs"
              tone={data.risk.over_threshold ? "warn" : ""}
              sub={`risk ≥ ${data.policy.risk_threshold} · ${data.risk.high} rated high`} />
          : <Kpi value={data.risk.high} label="high-risk changes" tone={data.risk.high ? "warn" : ""}
              sub="risk-adaptive gates are off" />}
        <Kpi value={humans + autos ? `${Math.round((100 * humans) / (humans + autos))}%` : "—"}
          label="gate approvals by people"
          sub={`${humans} by people · ${autos} automated · ${data.gates.rejected} rejected`} />
        <Kpi value={data.juries.convened} label="juries convened"
          sub={`${data.juries.unanimous} unanimous · ${data.juries.disputed_findings} disputed findings`} />
        <Kpi value={data.evidence.packs} label="evidence packs signed"
          sub={<>key <code className="inline-code">{data.evidence.key_id}</code></>} />
      </div>

      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 2fr) minmax(260px, 1fr)",
        alignItems: "start", marginTop: 12 }}>
        <div className="card" style={{ marginBottom: 0 }}>
          <div className="row spread">
            <h3 style={{ margin: 0 }}>Recent code changes</h3>
            <span className="small muted">risk at the diff gate · jury verdict</span>
          </div>
          {data.recent.length === 0 ? (
            <EmptyState icon="code" title="No code changes yet">
              Start one from Workflow Studio or Agent Chat — every gate records its blast
              radius here, and every finished change gets a signed evidence pack.
            </EmptyState>
          ) : (
            <table style={{ marginTop: 6 }}>
              <thead><tr><th>Change</th><th>State</th><th>Risk</th><th>Jury</th></tr></thead>
              <tbody>
                {data.recent.map((w) => (
                  <tr key={w.id} className="clickable"
                    onClick={() => onOpenStudio({ kind: "workflow", workflowId: w.id })}>
                    <td className="ellipsis" style={{ maxWidth: 380 }}>{w.goal}</td>
                    <td><span className={`badge ${WF_STATE_BADGE[w.state] ?? "blue"}`}>
                      {w.state.toLowerCase().replace(/_/g, " ")}</span></td>
                    <td>{w.risk ? <RiskPill score={w.risk.score} level={w.risk.level}
                      stage={w.risk.stage} /> : <span className="muted">—</span>}</td>
                    <td>{w.jury ? <span className={`badge ${CONSENSUS_BADGE[w.jury.consensus]?.[0] ?? ""}`}>
                      {CONSENSUS_BADGE[w.jury.consensus]?.[1] ?? w.jury.consensus}
                      {w.jury.disputed ? ` · ${w.jury.disputed} disputed` : ""}</span>
                      : <span className="muted">—</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
        <div>
          <div className="card">
            <div className="row spread">
              <h3 style={{ margin: 0 }}><Icon name="shield" size={14} /> Gate policy</h3>
              <span className={`badge ${data.policy.enabled ? "green" : ""}`}>
                {data.policy.enabled ? "on" : "off"}</span>
            </div>
            <p className="small" style={{ margin: "8px 0" }}>
              {data.policy.enabled
                ? <>Changes with risk ≥ <strong>{data.policy.risk_threshold}</strong> need
                  {[data.policy.require_jury && " a jury verdict",
                    data.policy.min_role !== "viewer" && ` an ${data.policy.min_role} approver`,
                    data.policy.two_person && " two different people",
                    data.policy.block_automation && " no auto-approval"]
                    .filter(Boolean).join(",")}.</>
                : "Every change goes through the same gates, whatever it can break."}
            </p>
            <button className="small" onClick={() => onTab("settings")}>
              <Icon name="sliders" size={12} /> Configure</button>
          </div>
          <div className="card">
            <h3 style={{ margin: "0 0 8px" }}><Icon name="scale" size={14} /> Jury</h3>
            <div className="row" style={{ gap: 6 }}>
              {data.jury_config.jurors.map((j) => <JurorChip key={j.label} label={j.label}
                vendor={j.vendor} mock={j.provider === "mock"} />)}
            </div>
            <div className="small muted" style={{ marginTop: 6 }}>
              {data.jury_config.jurors.length} juror{data.jury_config.jurors.length === 1 ? "" : "s"}
              {" "}· {data.jury_config.vendor_count} vendor{data.jury_config.vendor_count === 1 ? "" : "s"}
              {" "}· {data.jury_config.auto ? "convenes automatically at every diff gate"
                : "convened on demand"}
            </div>
          </div>
          {data.gates.approvers.length > 0 && (
            <div className="card">
              <h3 style={{ margin: "0 0 6px" }}><Icon name="user-check" size={14} /> Approvers</h3>
              {data.gates.approvers.map((a) => (
                <div key={a.actor} className="row spread small" style={{ padding: "2px 0" }}>
                  <span>{a.actor}</span><span className="muted">{a.approvals} approvals</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </>
  );
}

function RiskSplit({ risk, total }: { risk: TrustOverview["risk"]; total: number }) {
  if (!total) return <span>no diffs yet</span>;
  return (
    <span className="risk-split" title={`${risk.low} low · ${risk.medium} medium · ${risk.high} high`}>
      <i className="low" style={{ flex: risk.low }} />
      <i className="medium" style={{ flex: risk.medium }} />
      <i className="high" style={{ flex: risk.high }} />
    </span>
  );
}

export function RiskPill({ score, level, stage }: { score: number; level: string; stage?: string }) {
  const cls = level === "high" ? "red" : level === "medium" ? "yellow" : "green";
  return <span className={`badge ${cls}`} title={stage ? `at the ${stage} gate` : undefined}>
    {score} · {level}</span>;
}

/* ================= what-if blast radius ================= */

function WhatIf({ repo, repos }: { repo: Repo | null; repos: Repo[] }) {
  const [repoId, setRepoId] = useState(repo?.id ?? "");
  const [input, setInput] = useState("");
  const [depth, setDepth] = useState(4);
  const [result, setResult] = useState<ImpactResult | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (repo && !repoId) setRepoId(repo.id); }, [repo, repoId]);

  if (!repos.length) {
    return <EmptyState icon="git-branch" title="No repository indexed">
      Blast radius reads the code graph — index a repository from the Dashboard first.
    </EmptyState>;
  }
  const isDiff = /^(diff --git|--- |@@ )/m.test(input);
  const run = async () => {
    setBusy(true);
    try {
      const body = isDiff ? { diff: input, max_depth: depth }
        : { paths: input.split(/[\n,]/).map((p) => p.trim()).filter(Boolean), max_depth: depth };
      setResult(await api.post<ImpactResult>(`/api/repos/${repoId}/impact`, body));
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };
  return (
    <>
      <div className="card">
        <h3 style={{ marginTop: 0 }}>What would this change break?</h3>
        <p className="small muted" style={{ marginTop: 0 }}>
          Before anyone writes code: list the files you plan to touch, or paste a diff to get
          the functions it changes and who calls them. Computed from the code graph in
          milliseconds — no model call.</p>
        <div className="row" style={{ marginBottom: 8 }}>
          <select value={repoId} onChange={(e) => setRepoId(e.target.value)}
            aria-label="Repository">
            {repos.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
          </select>
          <label className="small row" style={{ gap: 6 }}>walk depth
            <select value={depth} onChange={(e) => setDepth(Number(e.target.value))}>
              {[1, 2, 3, 4, 5, 6].map((d) => <option key={d} value={d}>{d} hop{d > 1 ? "s" : ""}</option>)}
            </select></label>
          <span className="small muted">{isDiff ? "unified diff detected" : "file paths, one per line"}</span>
        </div>
        <textarea rows={6} value={input} onChange={(e) => setInput(e.target.value)}
          className="mono" placeholder={"src/payments/processor.py\nsrc/payments/models.py\n\n— or paste a unified diff"} />
        <div className="row" style={{ marginTop: 8 }}>
          <button className="primary" disabled={busy || !input.trim() || !repoId} onClick={run}>
            <Icon name="radar" size={13} /> {busy ? "Walking the graph…" : "Analyze blast radius"}</button>
        </div>
      </div>
      {result && <ImpactView impact={result} title="Blast radius — what-if" />}
    </>
  );
}

/* ================= jury + gate settings ================= */

const JUROR_EXAMPLES: [string, string][] = [
  ["anthropic:claude-sonnet-5", "Anthropic API"],
  ["openai:gpt-4.1", "OpenAI API"],
  ["gemini:gemini-2.5-pro", "Google"],
  ["ollama:qwen3-coder=Qwen (local)", "open weights, offline"],
  ["claude_local", "your Claude Code sign-in"],
  ["codex_local", "your Codex sign-in"],
  ["mock:strict=Strict (offline demo)", "objects to everything"],
];

function Settings() {
  const [cfg, setCfg] = useState<JuryConfig | null>(null);
  const [spec, setSpec] = useState("");
  const [auto, setAuto] = useState(false);
  const [checked, setChecked] = useState<JuryConfig | null>(null);
  const [policy, setPolicy] = useState<GatePolicy | null>(null);
  const [saving, setSaving] = useState("");

  useEffect(() => {
    api.get<JuryConfig>("/api/trust/jury/config").then((c) => {
      setCfg(c); setSpec(c.spec); setAuto(c.auto); setChecked(c);
    }).catch((e) => toast(e, "error"));
    api.get<GatePolicy>("/api/trust/gate-policy").then(setPolicy).catch(() => {});
  }, []);

  const check = async () => {
    try { setChecked(await api.post<JuryConfig>("/api/trust/jury/check", { jurors: spec })); }
    catch (e) { toast(e, "error"); }
  };
  const saveJury = async () => {
    setSaving("jury");
    try {
      const c = await api.put<JuryConfig>("/api/settings/trust", { jury_jurors: spec, jury_auto: auto });
      setCfg(c); setChecked(c); toast("Jury saved", "success");
    } catch (e) { toast(e, "error"); } finally { setSaving(""); }
  };
  const savePolicy = async (next: GatePolicy) => {
    setSaving("policy");
    try {
      setPolicy(await api.put<GatePolicy>("/api/policies/gates", next));
      toast("Gate policy saved", "success");
    } catch (e) { toast(e, "error"); } finally { setSaving(""); }
  };
  if (!cfg) return <Skeleton h={220} />;
  const dirty = spec !== cfg.spec || auto !== cfg.auto;
  const shown = checked ?? cfg;
  return (
    <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(380px, 1fr))",
      alignItems: "start" }}>
      <div className="card">
        <h3 style={{ marginTop: 0 }}><Icon name="scale" size={14} /> Review jury</h3>
        <p className="small muted" style={{ marginTop: 0 }}>
          One juror per line or comma: <code className="inline-code">provider:model=label</code>.
          Empty means the platform model alone. Mix vendors — models from one vendor tend to
          share blind spots. Each juror is one full-diff review call.</p>
        <textarea rows={4} className="mono" value={spec} onChange={(e) => setSpec(e.target.value)}
          placeholder="anthropic:claude-sonnet-5, openai:gpt-4.1, ollama:qwen3-coder=Qwen" />
        <div className="row" style={{ gap: 4, margin: "6px 0 10px" }}>
          {JUROR_EXAMPLES.map(([ex, hint]) => (
            <button key={ex} className="ghost small chip-btn" title={hint}
              onClick={() => setSpec((s) => (s.trim() ? `${s.trim()}, ${ex}` : ex))}>
              + {ex.split("=")[0]}</button>
          ))}
        </div>
        <label className="row small" style={{ gap: 6 }}>
          <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />
          Convene automatically at every diff gate (costs one call per juror per change)</label>
        <div className="row" style={{ marginTop: 10 }}>
          <button onClick={check}><Icon name="check" size={13} /> Check jurors</button>
          <button className="primary" disabled={!dirty || saving === "jury"} onClick={saveJury}>
            <Icon name="save" size={13} /> Save</button>
          <span className="small muted">saving needs the admin role</span>
        </div>
        {shown.errors.length > 0 && (
          <div className="callout err" style={{ marginTop: 10 }}>{shown.errors.join("; ")}</div>)}
        <table style={{ marginTop: 10 }}>
          <thead><tr><th>Juror</th><th>Vendor</th><th>Ready</th></tr></thead>
          <tbody>
            {shown.jurors.map((j) => (
              <tr key={j.label}>
                <td><JurorChip label={j.label} vendor={j.vendor} mock={j.provider === "mock"} />
                  <div className="small muted mono">{j.provider}{j.model ? `:${j.model}` : ""}</div></td>
                <td className="small">{j.vendor}</td>
                <td>{j.available === undefined ? <span className="muted">—</span>
                  : j.available ? <span className="badge green">ready</span>
                    : <span className="badge red" title={j.error}>not configured</span>}
                  {j.available === false && <div className="small error-text">{j.error}</div>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="small muted" style={{ marginTop: 6 }}>
          {shown.vendor_count} distinct vendor{shown.vendor_count === 1 ? "" : "s"}</div>
      </div>

      {policy && <PolicyCard policy={policy} saving={saving === "policy"} onSave={savePolicy} />}
    </div>
  );
}

function PolicyCard({ policy, saving, onSave }: {
  policy: GatePolicy; saving: boolean; onSave: (p: GatePolicy) => void;
}) {
  const [p, setP] = useState(policy);
  useEffect(() => setP(policy), [policy]);
  const dirty = JSON.stringify(p) !== JSON.stringify(policy);
  const toggle = (key: keyof GatePolicy, label: string, help: string) => (
    <label className="policy-row">
      <input type="checkbox" checked={Boolean(p[key])} disabled={!p.enabled}
        onChange={(e) => setP({ ...p, [key]: e.target.checked })} />
      <span><strong>{label}</strong><span className="small muted"> — {help}</span></span>
    </label>
  );
  return (
    <div className="card">
      <div className="row spread">
        <h3 style={{ margin: 0 }}><Icon name="shield" size={14} /> Risk-adaptive gates</h3>
        <label className="row small" style={{ gap: 6 }}>
          <input type="checkbox" checked={p.enabled}
            onChange={(e) => setP({ ...p, enabled: e.target.checked })} /> enabled</label>
      </div>
      <p className="small muted">
        A one-line fix and a change to the most central module should not face the same
        "Approve" button. Changes at or above the risk threshold must satisfy every rule below
        at the diff and PR gates; everything else is untouched.</p>
      <div className="row" style={{ gap: 14, alignItems: "center", margin: "6px 0 12px" }}>
        <RiskGauge score={p.risk_threshold}
          level={p.risk_threshold >= 60 ? "high" : p.risk_threshold >= 30 ? "medium" : "low"}
          size={84} />
        <div style={{ flex: 1 }}>
          <div className="small">Risk threshold: <strong>{p.risk_threshold}</strong></div>
          <input type="range" min={0} max={100} step={5} value={p.risk_threshold}
            disabled={!p.enabled} style={{ width: "100%" }}
            onChange={(e) => setP({ ...p, risk_threshold: Number(e.target.value) })} />
          <div className="small muted">0 governs every change · 60 ≈ central code with thin
            test coverage · 100 governs nothing</div>
        </div>
      </div>
      {toggle("require_jury", "Require a jury", "convened automatically for high-risk diffs; overriding a jury that asks for changes needs a written reason")}
      {toggle("two_person", "Two people", "whoever approved the plan cannot approve the code")}
      {toggle("block_automation", "No auto-approval", "a flow's auto_approve stops at the gate and waits for a person")}
      <label className="policy-row">
        <span style={{ width: 16 }} />
        <span><strong>Minimum approver role</strong>{" "}
          <select value={p.min_role} disabled={!p.enabled}
            onChange={(e) => setP({ ...p, min_role: e.target.value })}>
            {["viewer", "operator", "admin"].map((r) => <option key={r}>{r}</option>)}
          </select></span>
      </label>
      <div className="row" style={{ marginTop: 10 }}>
        <button className="primary" disabled={!dirty || saving} onClick={() => onSave(p)}>
          <Icon name="save" size={13} /> Save policy</button>
        <span className="small muted">admin only</span>
      </div>
    </div>
  );
}
