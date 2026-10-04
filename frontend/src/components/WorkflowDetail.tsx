import { useEffect, useState } from "react";
import { useLiveEvents, useLiveRefresh } from "../live";
import { api, BusEvent, downloadJson, openHtml, Workflow, WorkflowDecision } from "../api";
import { WorkflowBlastRadius } from "./BlastRadius";
import { GateChecklist, JuryPanel } from "./Jury";
import LiveDiff from "./LiveDiff";
import { Icon, promptDialog, toast } from "./ui";

/* Self-polling detail + approval console for one coding-workflow run:
   context/explainability, plan, validation, agent review, diff, and PR cards,
   with the human approval gates. Rendered inside Workflow Studio — both for
   standalone code changes and embedded in a flow run's node inspector. */

export const WF_STATE_BADGE: Record<string, string> = {
  COMPLETED: "green", FAILED: "red", REJECTED: "red", CANCELLED: "red",
  AWAITING_PLAN_APPROVAL: "yellow", AWAITING_DIFF_APPROVAL: "yellow",
  AWAITING_PR_APPROVAL: "yellow",
};

function Diff({ text }: { text: string }) {
  return (
    <div className="diff">
      {text.split("\n").map((line, i) => {
        let cls = "line";
        if (line.startsWith("+++") || line.startsWith("---") || line.startsWith("diff ")) cls += " file";
        else if (line.startsWith("@@")) cls += " hunk";
        else if (line.startsWith("+")) cls += " add";
        else if (line.startsWith("-")) cls += " del";
        return <div key={i} className={cls}>{line || " "}</div>;
      })}
    </div>
  );
}

const TERMINAL_STATES = ["COMPLETED", "FAILED", "REJECTED", "CANCELLED"];

export default function WorkflowDetail({ workflowId, onRestarted }: {
  workflowId: string; onRestarted?: (newId: string) => void;
}) {
  const [wf, setWf] = useState<Workflow | null>(null);
  const [activity, setActivity] = useState<BusEvent[]>([]);
  const [error, setError] = useState("");
  // Approval note: recorded with the gate decision and signed into the
  // evidence pack; required to override a jury that asked for changes.
  const [note, setNote] = useState("");
  const [gateBlocked, setGateBlocked] = useState(false);
  useEffect(() => { setGateBlocked(false); }, [workflowId]);

  const terminal = wf != null && TERMINAL_STATES.includes(wf.state);
  // Refetched when this workflow transitions (pushed), not on a 2 s timer.
  useLiveRefresh(() => {
    api.get<Workflow>(`/api/workflows/${workflowId}`)
      .then((w) => { setWf(w); setError(""); })
      .catch((e) => setError(String(e)));
  }, { topics: ["workflow."], fallbackMs: 2000, safetyMs: 20000,
       enabled: !terminal || wf?.id !== workflowId,
       filter: (e) => e.workflow_id === workflowId && e.topic !== "workflow.progress" },
     [workflowId]);

  // Live sub-step feed while an agent stage runs (plan/edit/validate/review/PR):
  // the state badge alone leaves minutes of silence during long stages.
  // Seeded once from the ring buffer, then appended from the push stream.
  const working = wf != null && !TERMINAL_STATES.includes(wf.state)
    && !wf.state.startsWith("AWAITING");
  useLiveRefresh(() => {
    api.get<BusEvent[]>("/api/events?topic=workflow.progress&limit=200")
      .then((evs) => setActivity(evs.filter((e) => e.workflow_id === workflowId)))
      .catch(() => {});
  }, { topics: [], fallbackMs: 1500, safetyMs: 60000, enabled: working,
       filter: () => false }, [workflowId]);
  useEffect(() => { if (!working) setActivity([]); }, [working]);
  useLiveEvents(["workflow.progress"], (e) => {
    if (working && e.workflow_id === workflowId) {
      setActivity((cur) => cur.some((x) => x.id === e.id) ? cur
        : [...cur, e].slice(-200));
    }
  }, [working, workflowId]);

  if (error) return <div className="error-text">{error}</div>;
  if (!wf) return <div className="muted">Loading workflow…</div>;

  const action = (path: string, body?: unknown) =>
    api.post(`/api/workflows/${wf.id}/${path}`, body)
      .then(() => {
        toast(path.startsWith("approve") ? "Approved" : "Done", "success");
        if (path.startsWith("approve")) setNote("");
      })
      .catch((e) => toast(e, "error"));

  const gateNote = (
    <input className="gate-note" value={note} onChange={(e) => setNote(e.target.value)}
      placeholder="Note for the record (optional — signed into the evidence pack)"
      maxLength={1000} />
  );

  return (
    <>
      <div className="card">
        <div className="row spread">
          <strong>{wf.goal}</strong>
          <span className={`badge ${WF_STATE_BADGE[wf.state] ?? "blue"}`}>{wf.state}</span>
        </div>
        <div className="mono small muted">branch {wf.branch} · id {wf.id}</div>
        {wf.error && <div className="error-text" style={{ marginTop: 6 }}>{wf.error}</div>}
        {working && activity.length > 0 && (
          <div style={{ marginTop: 8 }}>
            <div className="row small" style={{ gap: 6 }}>
              <Icon name="loader" spin />
              <span>{activity[activity.length - 1].detail}</span>
            </div>
            {activity.length > 1 && (
              <details className="small" style={{ marginTop: 4 }}>
                <summary className="muted">recent activity ({activity.length})</summary>
                {activity.slice(-12).map((e) => (
                  <div key={e.id} className="mono small muted">
                    {new Date(e.ts * 1000).toLocaleTimeString()} — {e.detail}
                  </div>
                ))}
              </details>
            )}
          </div>
        )}
        {!TERMINAL_STATES.includes(wf.state) ? (
          <div className="row" style={{ marginTop: 8 }}>
            <button className="danger" onClick={async () => {
              // Cancel means cancel: the native prompt returned null and the
              // old code rejected anyway (`?? ""`) — an irreversible step.
              const reason = await promptDialog("Reason (optional)", { initial: note,
                placeholder: "Reason (optional, recorded with the decision)",
                confirmLabel: "Reject", danger: true });
              if (reason !== null) action("reject", { reason });
            }}>Reject / abort</button>
          </div>
        ) : (
          <div className="row" style={{ marginTop: 8 }}>
            {wf.state === "FAILED" && wf.timeline.some((t) =>
              ["DRAFTING_PR", "AWAITING_PR_APPROVAL", "CREATING_PR"].includes(t.to_state)) && (
              <button className="success" title="retry only the push/PR step — plan, edits, and review are kept"
                onClick={async () => {
                  try {
                    await api.post(`/api/workflows/${wf.id}/retry-pr`);
                    toast("Retrying push/PR creation…", "success");
                  } catch (e) { toast(e, "error"); }
                }}><Icon name="redo" /> Retry PR only</button>
            )}
            <button onClick={async () => {
              try {
                const nw = await api.post<Workflow>(`/api/workflows/${wf.id}/restart`);
                toast(`Restarted as ${nw.id}`, "success");
                onRestarted?.(nw.id);
              } catch (e) { toast(e, "error"); }
            }}><Icon name="redo" /> Restart from scratch</button>
          </div>
        )}
      </div>

      {(wf.context_sources.length > 0 || wf.context) && (
        <div className="card">
          <div className="row spread">
            <h3 style={{ margin: 0 }}>Context</h3>
            {wf.context && (
              <span className="badge blue">confidence: {wf.context.confidence}</span>
            )}
          </div>
          {wf.context_sources.length > 0 && (
            <div className="small" style={{ marginTop: 6 }}>
              <span className="muted">Attached: </span>
              {wf.context_sources.map((s, i) => (
                <span key={i} className="badge" style={{ marginRight: 4 }}>
                  {s.kind}:{s.label || s.ref}
                  {s.pinned ? " 📌" : ""}
                  {s.enabled === false ? " (off)" : ""}
                </span>
              ))}
            </div>
          )}
          {wf.context && wf.context.sources_consulted.length > 0 && (
            <table style={{ marginTop: 8 }}>
              <thead><tr><th>Source consulted</th><th>Snippets</th><th>Top score</th></tr></thead>
              <tbody>
                {wf.context.sources_consulted.map((s, i) => (
                  <tr key={i}>
                    <td><span className="badge">{s.kind}</span> {s.label || s.ref}</td>
                    <td>{s.count}</td>
                    <td>{s.top_score}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {wf.plan && (
        <div className="card">
          <div className="row spread">
            <h3 style={{ margin: 0 }}>Implementation plan</h3>
            <span className="row">
              <span className="badge purple">complexity: {wf.plan.estimated_complexity}</span>
              <span className="badge blue">confidence: {wf.plan.confidence}</span>
            </span>
          </div>
          <p>{wf.plan.summary}</p>
          <table>
            <thead><tr><th>File</th><th>Action</th><th>Why</th><th>Impact</th></tr></thead>
            <tbody>
              {wf.plan.files_to_change.map((f) => (
                <tr key={f.path}>
                  <td className="mono">{f.path}</td>
                  <td><span className="badge">{f.action}</span></td>
                  <td>{f.reason}</td><td>{f.expected_impact}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="kv" style={{ marginTop: 10 }}>
            <span className="k">Risks</span><span>{wf.plan.risks?.join("; ") || "—"}</span>
            <span className="k">Dependencies</span><span>{wf.plan.dependencies?.join("; ") || "—"}</span>
            <span className="k">Test strategy</span><span>{wf.plan.test_strategy || "—"}</span>
            <span className="k">Migrations</span><span>{wf.plan.migration_requirements || "—"}</span>
            <span className="k">Breaking changes</span><span>{wf.plan.breaking_changes?.join("; ") || "None"}</span>
          </div>
          {wf.state === "AWAITING_PLAN_APPROVAL" && (
            <div className="row" style={{ marginTop: 12 }}>
              {gateNote}
              <button className="success" onClick={() => action("approve-plan", { note })}>
                Approve plan — start implementation
              </button>
              <button className="danger" onClick={async () => {
              // Cancel means cancel: the native prompt returned null and the
              // old code rejected anyway (`?? ""`) — an irreversible step.
              const reason = await promptDialog("Why reject?", { initial: note,
                placeholder: "Reason (optional, recorded with the decision)",
                confirmLabel: "Reject", danger: true });
              if (reason !== null) action("reject", { reason });
            }}>Reject</button>
            </div>
          )}
        </div>
      )}

      {wf.plan && !wf.diff_text && <WorkflowBlastRadius workflowId={wf.id} stage="plan" />}

      {["EDITING", "VALIDATING", "REVIEWING", "COMMITTING"].includes(wf.state) && (
        <LiveDiff workflowId={wf.id} state={wf.state} />
      )}

      {wf.validation && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Validation
            {" "}<span className={`badge ${wf.validation.passed ? "green" : "red"}`}>
              {wf.validation.passed ? "passed" : "failed"}</span></h3>
          {wf.validation.steps.map((s) => (
            <details key={s.step} style={{ marginBottom: 6 }}>
              <summary>
                {s.step} {s.skipped ? <span className="badge">skipped</span>
                  : <span className={`badge ${s.ok ? "green" : "red"}`}>
                    {s.ok ? "ok" : `exit ${s.exit_code}`}</span>}
                {s.duration_s != null && <span className="muted small"> {s.duration_s}s</span>}
              </summary>
              {!s.skipped && <pre className="small" style={{ overflow: "auto" }}>
                {(s.stdout || "") + (s.stderr || "") || "(no output)"}</pre>}
            </details>
          ))}
        </div>
      )}

      {wf.review && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Agent review
            {" "}<span className={`badge ${wf.review.verdict === "approve" ? "green" : "yellow"}`}>
              {wf.review.verdict} · {wf.review.score}/10</span></h3>
          <p className="small">{wf.review.summary}</p>
          {wf.review.findings?.map((f, i) => (
            <div key={i} className="small" style={{ marginBottom: 4 }}>
              <span className={`badge ${f.severity === "high" ? "red" : f.severity === "medium" ? "yellow" : ""}`}>
                {f.severity}</span> <span className="mono">{f.file}</span>: {f.issue}
              {f.suggestion && <span className="muted"> — {f.suggestion}</span>}
            </div>
          ))}
        </div>
      )}

      {wf.diff_text && <WorkflowBlastRadius workflowId={wf.id} stage="diff" />}
      {wf.diff_text && <JuryPanel workflowId={wf.id}
        live={wf.state === "AWAITING_DIFF_APPROVAL"} />}

      {wf.diff_text && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Generated diff</h3>
          <Diff text={wf.diff_text} />
          {wf.state === "AWAITING_DIFF_APPROVAL" && (
            <GateChecklist workflowId={wf.id} state={wf.state} note={note}
              onBlocked={setGateBlocked} />
          )}
          {wf.state === "AWAITING_DIFF_APPROVAL" && (
            <div className="row" style={{ marginTop: 12 }}>
              {gateNote}
              <button className="success" onClick={() => action("approve-diff", { note })}
                disabled={gateBlocked}
                title={gateBlocked ? "the gate policy has unmet requirements (listed above)"
                  : undefined}>
                Approve diff — commit changes
              </button>
              <button className="danger" onClick={async () => {
              // Cancel means cancel: the native prompt returned null and the
              // old code rejected anyway (`?? ""`) — an irreversible step.
              const reason = await promptDialog("Why reject?", { initial: note,
                placeholder: "Reason (optional, recorded with the decision)",
                confirmLabel: "Reject", danger: true });
              if (reason !== null) action("reject", { reason });
            }}>Reject</button>
            </div>
          )}
        </div>
      )}

      {wf.pr?.content && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Pull request</h3>
          <div className="kv">
            <span className="k">Title</span><strong>{wf.pr.content.title}</strong>
            <span className="k">Description</span><span style={{ whiteSpace: "pre-wrap" }}>{wf.pr.content.description}</span>
            <span className="k">Testing notes</span><span>{wf.pr.content.testing_notes}</span>
            <span className="k">Rollout</span><span>{wf.pr.content.rollout_notes}</span>
            <span className="k">Rollback</span><span>{wf.pr.content.rollback_notes}</span>
            <span className="k">Release notes</span><span>{wf.pr.content.release_notes}</span>
          </div>
          {wf.state === "AWAITING_PR_APPROVAL" && (
            <GateChecklist workflowId={wf.id} state={wf.state} note={note} />
          )}
          {wf.state === "AWAITING_PR_APPROVAL" && (
            <div className="row" style={{ marginTop: 12 }}>
              <span>Would you like me to create the Pull Request?</span>
              {gateNote}
              <button className="success" onClick={() => action("approve-pr", { note })}>
                Yes — create PR
              </button>
              <button className="danger" onClick={async () => {
              // Cancel means cancel: the native prompt returned null and the
              // old code rejected anyway (`?? ""`) — an irreversible step.
              const reason = await promptDialog("Why not?", { initial: note,
                placeholder: "Reason (optional, recorded with the decision)",
                confirmLabel: "Reject", danger: true });
              if (reason !== null) action("reject", { reason });
            }}>No</button>
            </div>
          )}
          {wf.pr.created && (
            <div style={{ marginTop: 10 }}>
              {wf.pr.created.url
                ? <a href={wf.pr.created.url} target="_blank" style={{ color: "var(--primary)" }}>
                    PR #{wf.pr.created.number} ↗</a>
                : <span className="muted">{wf.pr.created.note}</span>}
            </div>
          )}
        </div>
      )}

      <div className="card">
        <h3 style={{ marginTop: 0 }}>Execution timeline</h3>
        <Decisions workflowId={wf.id} state={wf.state} />
        <div className="timeline">
          {wf.timeline.map((t, i) => (
            <div className="tl-item" key={i}>
              <div className="tl-time">{new Date(t.ts * 1000).toLocaleTimeString()}</div>
              <div><strong>{t.to_state}</strong>
                <span className="muted small"> {t.detail}</span></div>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}

/* Who decided each gate — the human-oversight record an evidence pack signs.
   Automated approvals (a flow's auto_approve) are labelled as such, never
   passed off as a person. */
function Decisions({ workflowId, state }: { workflowId: string; state: string }) {
  const [rows, setRows] = useState<WorkflowDecision[]>([]);
  useEffect(() => {
    api.get<WorkflowDecision[]>(`/api/workflows/${workflowId}/decisions`)
      .then(setRows).catch(() => {});
  }, [workflowId, state]);
  return (
    <div className="decisions small">
      {rows.map((d, i) => (
        <span key={i} className={`badge ${d.decision === "approved" ? "green" : "red"}`}
          title={d.note || undefined}>
          <Icon name={d.role === "automation" ? "cpu" : "user-check"} size={11} />{" "}
          {d.gate} {d.decision} by {d.actor}{d.role ? ` (${d.role})` : ""}
        </span>
      ))}
      <span className="evidence-actions">
        <button className="ghost small" title="Signed, tamper-evident record of this change: models, findings, approvals — verified by this server"
          onClick={() => openHtml("GET", `/api/workflows/${workflowId}/evidence?format=html`)
            .catch((e) => toast(e, "error"))}>
          <Icon name="shield-check" size={12} /> Evidence pack</button>
        <button className="ghost small" title="Download the signed pack (JSON) — verifiable offline"
          onClick={() => api.get<{ payload: { issued: { ledger: { seq: number } } } }>(
            `/api/workflows/${workflowId}/evidence`)
            .then((p) => downloadJson(
              `evidence-${workflowId}-${p.payload.issued.ledger.seq}.json`, p))
            .catch((e) => toast(e, "error"))}>
          <Icon name="download" size={12} /> JSON</button>
      </span>
    </div>
  );
}
