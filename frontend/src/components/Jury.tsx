import { useEffect, useMemo, useState } from "react";
import { api, GateCheck, Jury, JuryConfig, JuryFinding, JurorResult } from "../api";
import { useLiveRefresh } from "../live";
import { Icon, toast } from "./ui";

/* Review jury: the same diff judged by several models, ideally from different
   vendors. The point is the disagreement — a serious finding only one model
   raises is exactly what the approver should look at — so the panel leads
   with who agreed, and never hides a minority view. */

const CONSENSUS: Record<string, { label: string; cls: string; icon: string }> = {
  approve: { label: "Jury approves", cls: "green", icon: "check" },
  request_changes: { label: "Jury requests changes", cls: "red", icon: "alert" },
  split: { label: "Split verdict", cls: "yellow", icon: "scale" },
  no_quorum: { label: "No verdict", cls: "", icon: "alert" },
};

const SEV_CLS: Record<string, string> = { high: "red", medium: "yellow", low: "" };

export function vendorInitials(vendor: string) {
  const w = vendor.replace(/\(.*\)/, "").trim().split(/\s+/);
  return (w.length > 1 ? w[0][0] + w[1][0] : vendor.slice(0, 2)).toUpperCase();
}

function VerdictMark({ j }: { j: JurorResult }) {
  if (j.status === "pending") return <Icon name="loader" spin size={13} />;
  if (j.status !== "ok") return <span className="badge red" title={j.error}>{j.status}</span>;
  if (j.verdict === "approve") return <span className="badge green"><Icon name="check" size={11} /> approve</span>;
  if (j.verdict === "request_changes") return <span className="badge red"><Icon name="x" size={11} /> changes</span>;
  return <span className="badge" title="the model's review could not be read">abstain</span>;
}

/* A stable hue per vendor, so the same vendor reads as the same colour on
   every card, table and heatmap column. */
export function vendorHue(vendor: string) {
  let h = 0;
  for (const ch of vendor) h = (h * 31 + ch.charCodeAt(0)) % 360;
  return h;
}

export function JurorChip({ label, vendor, mock }: { label: string; vendor: string; mock?: boolean }) {
  return (
    <span className="juror-chip" title={vendor}>
      <span className={`juror-avatar ${mock ? "mock" : ""}`}
        style={mock ? undefined : { background: `hsl(${vendorHue(vendor)} 55% 46%)` }}>
        {vendorInitials(vendor)}</span>
      <span className="ellipsis">{label}</span>
    </span>
  );
}

function SupportDots({ f, n }: { f: JuryFinding; n: number }) {
  return (
    <span className="support-dots" title={`${f.support} of ${n} jurors raised this`}>
      {Array.from({ length: Math.max(n, f.support) }, (_, i) =>
        <i key={i} className={i < f.support ? "on" : ""} />)}
    </span>
  );
}

function FindingRow({ f, n }: { f: JuryFinding; n: number }) {
  const [open, setOpen] = useState(false);
  return (
    <div className={`jury-finding ${f.disputed ? "disputed" : ""}`}>
      <div className="row" style={{ gap: 8, flexWrap: "nowrap", alignItems: "flex-start" }}>
        <SupportDots f={f} n={n} />
        <span className={`badge ${SEV_CLS[f.severity] ?? ""}`}>{f.severity}</span>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div>
            {f.file && <code className="inline-code">{f.file}{f.line ? `:${f.line}` : ""}</code>}{" "}
            {f.issue}
          </div>
          {f.disputed && (
            <div className="small dispute-note">
              <Icon name="alert" size={12} /> Only {f.jurors.join(" and ")} raised this —
              the other jurors did not. Check it yourself before approving.
            </div>
          )}
          {f.suggestion && <div className="small muted">{f.suggestion}</div>}
          {f.members.length > 1 && (
            <button className="ghost small" style={{ padding: "0 4px" }}
              onClick={() => setOpen(!open)}>
              {open ? "hide" : `how each juror put it (${f.members.length})`}
            </button>
          )}
          {open && f.members.map((m, i) => (
            <div key={i} className="small jury-member">
              <strong>{m.juror}</strong> <span className="muted">({m.severity}
                {m.line ? `, line ${m.line}` : ""})</span>: {m.issue}
            </div>
          ))}
        </div>
        <span className={`badge ${f.level === "consensus" ? "green" : f.level === "majority"
          ? "blue" : ""}`}>{f.level}</span>
      </div>
    </div>
  );
}

export function JuryPanel({ workflowId, live }: { workflowId: string; live: boolean }) {
  const [data, setData] = useState<{ jury: Jury | null; config: JuryConfig } | null>(null);
  const [busy, setBusy] = useState(false);
  const running = data?.jury?.status === "running";
  const load = () => api.get<{ jury: Jury | null; config: JuryConfig }>(
    `/api/workflows/${workflowId}/jury`).then(setData).catch(() => {});
  useLiveRefresh(load, { topics: ["trust.jury."], fallbackMs: running ? 2000 : 30000,
    safetyMs: running ? 10000 : 120000, filter: (e) => e.workflow_id === workflowId },
    [workflowId, running]);

  const convene = async () => {
    setBusy(true);
    try {
      await api.post(`/api/workflows/${workflowId}/jury`);
      toast("Jury convened — each juror reviews independently", "success");
      load();
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  if (!data) return null;
  const { jury, config } = data;
  const res = jury?.result;
  const done = jury?.status === "completed" && res?.consensus;
  const reviewing = (res?.jurors ?? []).filter((j) => j.status === "ok"
    && j.verdict !== "inconclusive").length;
  const meta = CONSENSUS[res?.consensus ?? ""] ?? null;

  return (
    <div className="card jury">
      <div className="row spread">
        <h3 style={{ margin: 0 }}><Icon name="scale" /> Review jury</h3>
        <div className="row" style={{ gap: 6 }}>
          {jury && <span className="small muted">
            {jury.requested_by ? `convened by ${jury.requested_by}` : ""}</span>}
          {(live || jury) && !running && (
            <button onClick={convene} disabled={busy}
              title={`${config.jurors.length} review call${config.jurors.length === 1 ? "" : "s"}`}>
              <Icon name={jury ? "redo" : "play"} size={13} />
              {jury ? " Convene again" : " Convene jury"}</button>
          )}
        </div>
      </div>

      {!jury && (
        <div style={{ marginTop: 8 }}>
          <p className="small" style={{ margin: "0 0 8px" }}>
            Have {config.jurors.length === 1 ? "another model" : `${config.jurors.length} models`}
            {config.vendor_count > 1 ? ` from ${config.vendor_count} vendors` : ""} review this
            diff independently. Findings are merged and every disagreement is shown — a serious
            issue only one juror sees is flagged for you, never averaged away.
          </p>
          <div className="row" style={{ gap: 6 }}>
            {config.jurors.map((j) => <JurorChip key={j.label} label={j.label}
              vendor={j.vendor} mock={j.provider === "mock"} />)}
          </div>
          {config.jurors.length < 2 && (
            <div className="small muted" style={{ marginTop: 6 }}>
              A jury of one is only the platform model again. Add jurors from other vendors
              under Trust Center → Jury &amp; gates.
            </div>
          )}
        </div>
      )}

      {jury?.stale && (
        <div className="callout warn" style={{ marginTop: 8 }}>
          The diff changed after this jury sat — its verdict is about code that no longer
          exists. Convene it again.
        </div>
      )}
      {jury?.status === "failed" && (
        <div className="callout err" style={{ marginTop: 8 }}>
          The jury did not finish: {res?.error ?? "unknown error"}</div>
      )}

      {jury && (
        <>
          {done && meta && (
            <div className="jury-verdict">
              <span className={`badge ${meta.cls}`} style={{ fontSize: 12.5 }}>
                <Icon name={meta.icon} size={12} /> {meta.label}
                {res?.unanimous && res.consensus !== "no_quorum" ? " · unanimous" : ""}
              </span>
              <span className="jury-headline">{res?.headline}</span>
            </div>
          )}
          {done && res?.tally && (res.jurors_voting ?? 0) > 0 && (
            <div className="agreement-bar" title="how the jurors voted">
              <span className="approve" style={{ flex: res.tally.approve }} />
              <span className="request" style={{ flex: res.tally.request_changes }} />
              <span className="abstain" style={{ flex: res.tally.abstain + res.tally.failed }} />
            </div>
          )}
          <div className="juror-grid">
            {res?.jurors.map((j) => (
              <div key={j.label} className={`juror-card ${j.status}`}>
                <div className="row spread" style={{ flexWrap: "nowrap" }}>
                  <JurorChip label={j.label} vendor={j.vendor} mock={j.provider === "mock"} />
                  <VerdictMark j={j} />
                </div>
                <div className="small muted" style={{ marginTop: 4 }}>
                  {j.vendor}{j.model ? ` · ${j.model}` : ""}
                  {j.score != null && j.status === "ok" ? ` · ${j.score}/10` : ""}
                  {j.latency_ms ? ` · ${(j.latency_ms / 1000).toFixed(1)}s` : ""}
                </div>
                {j.status !== "ok" && j.error && (
                  <div className="small error-text" style={{ marginTop: 4 }}>{j.error}</div>)}
                {j.summary && <div className="small juror-summary">{j.summary}</div>}
              </div>
            ))}
          </div>
          {done && (res?.findings?.length ?? 0) > 0 && (
            <div style={{ marginTop: 10 }}>
              <div className="small muted" style={{ marginBottom: 4 }}>
                {res!.findings!.length} merged finding{res!.findings!.length === 1 ? "" : "s"}
                {res!.consensus_findings ? ` · ${res!.consensus_findings} everyone agrees on` : ""}
                {res!.disputed_findings ? ` · ${res!.disputed_findings} disputed` : ""}
              </div>
              {res!.findings!.map((f, i) => <FindingRow key={i} f={f} n={reviewing} />)}
            </div>
          )}
          {done && (res?.vendor_count ?? 0) === 1 && (res?.jurors.length ?? 0) > 1 && (
            <div className="small muted" style={{ marginTop: 8 }}>
              Every juror is from {res!.vendors![0]} — models from one vendor tend to share
              blind spots. Mix vendors for an independent second opinion.
            </div>
          )}
        </>
      )}
    </div>
  );
}

/* What approving this gate requires of the current user under the
   risk-adaptive gate policy. Renders nothing when the policy does not apply
   (low risk, policy off, ungoverned gate). */
export function GateChecklist({ workflowId, state, note, onBlocked }: {
  workflowId: string; state: string; note: string; onBlocked?: (blocked: boolean) => void;
}) {
  const [check, setCheck] = useState<GateCheck | null>(null);
  useLiveRefresh(() => {
    api.get<GateCheck>(`/api/workflows/${workflowId}/gate-check`)
      .then(setCheck).catch(() => {});
  }, { topics: ["trust.jury.", "workflow.transition"], fallbackMs: 15000,
       safetyMs: 60000, filter: (e) => e.workflow_id === workflowId }, [workflowId, state]);

  // The override requirement is re-judged locally as the note is typed; the
  // server applies the same rule when the approval is actually sent.
  const reqs = useMemo(() => (check?.requirements ?? []).map((r) =>
    r.id === "override" ? { ...r, ok: note.trim().length >= 15 } : r), [check, note]);
  const blocked = !!check?.applies && reqs.some((r) => !r.ok);
  useEffect(() => { onBlocked?.(blocked); }, [blocked]);  // eslint-disable-line
  if (!check?.applies) return null;
  return (
    <div className="gate-check">
      <div className="row" style={{ gap: 6 }}>
        <Icon name="shield" size={14} />
        <strong>High-risk change</strong>
        <span className="small muted">risk {check.risk?.score}/100 ≥ policy threshold {check.policy.risk_threshold} —
          this gate needs:</span>
      </div>
      <ul>
        {reqs.map((r) => (
          <li key={r.id} className={r.ok ? "ok" : "todo"}>
            <Icon name={r.ok ? "check" : "x"} size={13} /> {r.label}
            {r.detail && <span className="muted"> — {r.detail}</span>}
          </li>
        ))}
      </ul>
    </div>
  );
}
