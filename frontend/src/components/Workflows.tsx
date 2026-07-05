import { useEffect, useState } from "react";
import { api, Repo, Workflow } from "../api";

const STATE_BADGE: Record<string, string> = {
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

export default function Workflows({ repo }: { repo: Repo | null }) {
  const [workflows, setWorkflows] = useState<Workflow[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [goal, setGoal] = useState("");
  const [ticket, setTicket] = useState("");
  const [busy, setBusy] = useState(false);

  const refresh = () => {
    if (!repo) return;
    api.get<Workflow[]>(`/api/workflows?repo_id=${repo.id}`).then(setWorkflows).catch(() => {});
  };
  useEffect(() => { refresh(); const t = setInterval(refresh, 2000); return () => clearInterval(t); },
    [repo?.id]);

  if (!repo) return <div className="muted">Add a repository first.</div>;
  const wf = workflows.find((w) => w.id === selectedId);

  const create = async () => {
    setBusy(true);
    try {
      const created = await api.post<Workflow>("/api/workflows",
        { repo_id: repo.id, goal, ticket_key: ticket });
      setGoal(""); setTicket("");
      setSelectedId(created.id);
      refresh();
    } catch (e) { alert(e); } finally { setBusy(false); }
  };

  const action = (path: string, body?: unknown) =>
    api.post(`/api/workflows/${wf!.id}/${path}`, body).then(refresh).catch((e) => alert(e));

  return (
    <div>
      <h1>Agent Workflows — {repo.name}</h1>

      <div className="card">
        <h3>New task</h3>
        <div className="row">
          <input style={{ flex: 3 }} placeholder='Goal — e.g. "Fix ticket ABC-123" or "Add rate limiting to the API"'
            value={goal} onChange={(e) => setGoal(e.target.value)} />
          <input style={{ flex: 1 }} placeholder="Ticket key (optional)"
            value={ticket} onChange={(e) => setTicket(e.target.value)} />
          <button className="primary" disabled={busy || !goal.trim()} onClick={create}>
            Plan
          </button>
        </div>
        <div className="muted small" style={{ marginTop: 6 }}>
          The agent retrieves context and produces a plan. Nothing is edited until you approve it.
        </div>
      </div>

      <div className="row" style={{ alignItems: "flex-start" }}>
        <div style={{ width: 320, flexShrink: 0 }}>
          {workflows.map((w) => (
            <div key={w.id} className="card" style={{ cursor: "pointer", padding: 10,
              borderColor: w.id === selectedId ? "#58a6ff" : undefined }}
              onClick={() => setSelectedId(w.id)}>
              <div className="small" style={{ marginBottom: 4 }}>{w.goal.slice(0, 70)}</div>
              <span className={`badge ${STATE_BADGE[w.state] ?? "blue"}`}>{w.state}</span>
            </div>
          ))}
          {workflows.length === 0 && <div className="muted">No workflows yet.</div>}
        </div>

        <div style={{ flex: 1, minWidth: 0 }}>
          {wf ? (
            <>
              <div className="card">
                <div className="row spread">
                  <strong>{wf.goal}</strong>
                  <span className={`badge ${STATE_BADGE[wf.state] ?? "blue"}`}>{wf.state}</span>
                </div>
                <div className="mono small muted">branch {wf.branch} · id {wf.id}</div>
                {wf.error && <div className="error-text" style={{ marginTop: 6 }}>{wf.error}</div>}
                {!["COMPLETED", "FAILED", "REJECTED", "CANCELLED"].includes(wf.state) && (
                  <div className="row" style={{ marginTop: 8 }}>
                    <button className="danger" onClick={() => {
                      const reason = prompt("Reason (optional)") ?? "";
                      action("reject", { reason });
                    }}>Reject / abort</button>
                  </div>
                )}
              </div>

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
                      <button className="success" onClick={() => action("approve-plan")}>
                        Approve plan — start implementation
                      </button>
                      <button className="danger" onClick={() => {
                        const reason = prompt("Why reject?") ?? "";
                        action("reject", { reason });
                      }}>Reject</button>
                    </div>
                  )}
                </div>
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

              {wf.diff_text && (
                <div className="card">
                  <h3 style={{ marginTop: 0 }}>Generated diff</h3>
                  <Diff text={wf.diff_text} />
                  {wf.state === "AWAITING_DIFF_APPROVAL" && (
                    <div className="row" style={{ marginTop: 12 }}>
                      <button className="success" onClick={() => action("approve-diff")}>
                        Approve diff — commit changes
                      </button>
                      <button className="danger" onClick={() => {
                        const reason = prompt("Why reject?") ?? "";
                        action("reject", { reason });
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
                    <div className="row" style={{ marginTop: 12 }}>
                      <span>Would you like me to create the Pull Request?</span>
                      <button className="success" onClick={() => action("approve-pr")}>
                        Yes — create PR
                      </button>
                      <button className="danger" onClick={() => {
                        const reason = prompt("Why not?") ?? "";
                        action("reject", { reason });
                      }}>No</button>
                    </div>
                  )}
                  {wf.pr.created && (
                    <div style={{ marginTop: 10 }}>
                      {wf.pr.created.url
                        ? <a href={wf.pr.created.url} target="_blank" style={{ color: "#58a6ff" }}>
                            PR #{wf.pr.created.number} ↗</a>
                        : <span className="muted">{wf.pr.created.note}</span>}
                    </div>
                  )}
                </div>
              )}

              <div className="card">
                <h3 style={{ marginTop: 0 }}>Execution timeline</h3>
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
          ) : <div className="muted">Select a workflow.</div>}
        </div>
      </div>
    </div>
  );
}
