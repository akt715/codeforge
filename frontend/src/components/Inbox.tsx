import { useState } from "react";
import { api, Attention, AttentionItem } from "../api";
import { EmptyState, Icon, toast } from "./ui";
import type { StudioView } from "./Flows";
import { useLiveRefresh } from "../live";

/* Inbox — everything competing for the operator's attention, from
   GET /api/attention: open approval gates (flow runs + coding workflows),
   recent failures, and what is running right now. Gates can be approved or
   rejected inline; Review deep-links into the Workflow Studio. */

const WF_APPROVE: Record<string, string> = {
  plan: "approve-plan", diff: "approve-diff", PR: "approve-pr",
};

function ago(ts: number): string {
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

export default function Inbox({ onOpenStudio }: {
  onOpenStudio: (view: StudioView) => void;
}) {
  const [data, setData] = useState<Attention | null>(null);

  const refresh = () =>
    api.get<Attention>("/api/attention").then(setData).catch(() => {});
  // A gate lands here the moment it opens (pushed), not up to 4 s later.
  useLiveRefresh(refresh, { topics: ["workflow.", "flow."], fallbackMs: 4000,
    safetyMs: 30000, filter: (e) => e.topic !== "workflow.progress" });

  // flow_gate / flow_failed / flow_run open the run monitor; workflow items
  // open the code-change console.
  const open = (i: AttentionItem) =>
    onOpenStudio(i.kind.startsWith("flow")
      ? { kind: "run", runId: i.id }
      : { kind: "workflow", workflowId: i.id });

  const act = async (label: string, fn: () => Promise<unknown>) => {
    try { await fn(); toast(label, "success"); } catch (e) { toast(e, "error"); }
    refresh();
  };
  const approve = (i: AttentionItem) => i.kind === "flow_gate"
    ? act("Approved", () => api.post(`/api/flow-runs/${i.id}/approve`, {}))
    : act("Approved", () =>
        api.post(`/api/workflows/${i.id}/${WF_APPROVE[i.gate ?? ""]}`));
  const reject = (i: AttentionItem) => i.kind === "flow_gate"
    ? act("Rejected", () =>
        api.post(`/api/flow-runs/${i.id}/reject`, { reason: "rejected from Inbox" }))
    : act("Rejected", () =>
        api.post(`/api/workflows/${i.id}/reject`, { reason: "rejected from Inbox" }));

  if (!data) return <div className="muted">Loading…</div>;
  const empty = !data.gates.length && !data.failures.length && !data.running.length;

  return (
    <div>
      <h1>Inbox</h1>
      {empty && (
        <EmptyState icon="check" title="All clear">
          Nothing needs your review — approval gates, failures, and live runs
          show up here.
        </EmptyState>
      )}

      {data.gates.length > 0 && (
        <>
          <h2><Icon name="user-check" /> Needs your review
            <span className="badge yellow" style={{ marginLeft: 8 }}>
              {data.gates.length}</span></h2>
          {data.gates.map((i) => (
            <div key={`${i.kind}:${i.id}`} className="card inbox-item">
              <div style={{ flex: 1, minWidth: 0 }}>
                <div className="row">
                  <b>{i.title}</b>
                  <span className="badge yellow">{i.gate}</span>
                  <span className="small muted">{ago(i.since)}</span>
                </div>
                {i.detail && <div className="small muted ellipsis">{i.detail}</div>}
              </div>
              <button className="small" onClick={() => reject(i)}>Reject</button>
              <button className="small" onClick={() => approve(i)}>Approve</button>
              <button className="small primary" onClick={() => open(i)}>Review</button>
            </div>
          ))}
        </>
      )}

      {data.failures.length > 0 && (
        <>
          <h2><Icon name="alert" /> Failures</h2>
          {data.failures.map((i) => (
            <div key={`${i.kind}:${i.id}`} className="card inbox-item">
              <div style={{ flex: 1, minWidth: 0 }}>
                <div className="row">
                  <b>{i.title}</b>
                  <span className="badge red">failed</span>
                  <span className="small muted">{ago(i.since)}</span>
                </div>
                {i.detail && <div className="small muted ellipsis">{i.detail}</div>}
              </div>
              <button className="small" onClick={() => open(i)}>Open</button>
            </div>
          ))}
        </>
      )}

      {data.running.length > 0 && (
        <>
          <h2><Icon name="loader" spin /> Running now</h2>
          {data.running.map((i) => (
            <div key={`${i.kind}:${i.id}`} className="card inbox-item">
              <div style={{ flex: 1, minWidth: 0 }}>
                <div className="row">
                  <b>{i.title}</b>
                  <span className="badge blue">{i.status}</span>
                  <span className="small muted">started {ago(i.since)}</span>
                </div>
              </div>
              <button className="small" onClick={() => open(i)}>Watch</button>
            </div>
          ))}
        </>
      )}
    </div>
  );
}
