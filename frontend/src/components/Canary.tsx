import { useEffect, useMemo, useState } from "react";
import { api, CanaryRun, CanaryScore, CanaryTrial, CanaryVerdict, JuryConfig, RateCI,
  Repo } from "../api";
import { useLiveRefresh } from "../live";
import { JurorChip } from "./Jury";
import { EmptyState, Icon, Skeleton, toast } from "./ui";

/* Reviewer canary: known bugs planted in this repository's own functions,
   hidden inside behaviour-preserving refactors, plus clean refactors as
   controls. Every juror reviews every trial blind. The scoreboard says how
   often each model catches a real bug *at the right line*, and how often it
   cries wolf — on this codebase, not on a public benchmark. */

const OUTCOME: Record<string, { cls: string; mark: string; label: string }> = {
  caught: { cls: "caught", mark: "✓", label: "caught — objected at the planted bug" },
  "noticed-but-approved": { cls: "noticed", mark: "~", label: "pointed at the bug but approved anyway" },
  "flagged-elsewhere": { cls: "lucky", mark: "?", label: "objected, but not to the planted bug" },
  missed: { cls: "missed", mark: "✗", label: "missed the planted bug" },
  clean: { cls: "clean", mark: "✓", label: "clean change, correctly approved" },
  "false-alarm": { cls: "alarm", mark: "!", label: "false alarm on a clean change" },
  error: { cls: "err", mark: "—", label: "the review call failed" },
};

const RATING: Record<string, string> = {
  dependable: "green", mixed: "blue", noisy: "yellow", blind: "red",
  "insufficient data": "",
};

export function RateBar({ r, good }: { r: RateCI; good: "high" | "low" }) {
  if (r.rate == null) return <span className="muted small">—</span>;
  const pct = Math.round(r.rate * 100);
  const tone = good === "high" ? (pct >= 70 ? "g" : pct >= 40 ? "m" : "b")
    : (pct <= 15 ? "g" : pct <= 40 ? "m" : "b");
  return (
    <div className="rate" title={`${r.k}/${r.n} · 95% interval ${Math.round(r.ci[0] * 100)}–${Math.round(r.ci[1] * 100)}%`}>
      <div className="rate-track">
        <div className={`rate-fill ${tone}`} style={{ width: `${pct}%` }} />
        <div className="rate-ci" style={{ left: `${r.ci[0] * 100}%`,
          width: `${Math.max(1, (r.ci[1] - r.ci[0]) * 100)}%` }} />
      </div>
      <span className="rate-num">{pct}% <span className="muted">({r.k}/{r.n})</span></span>
    </div>
  );
}

export function ScoreRing({ score, size = 40 }: { score: number | null; size?: number }) {
  const r = 16, c = 2 * Math.PI * r;
  const v = score ?? 0;
  const color = score == null ? "var(--muted)" : v >= 75 ? "var(--green)"
    : v >= 60 ? "var(--blue)" : v >= 45 ? "var(--yellow)" : "var(--red)";
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" role="img"
      aria-label={`trust score ${score ?? "unknown"}`}>
      <circle cx="20" cy="20" r={r} fill="none" stroke="var(--bg3)" strokeWidth="4.5" />
      {score != null && <circle cx="20" cy="20" r={r} fill="none" stroke={color} strokeWidth="4.5"
        strokeDasharray={`${(v / 100) * c} ${c}`} strokeLinecap="round"
        transform="rotate(-90 20 20)" />}
      <text x="20" y="24" textAnchor="middle" fontSize="11.5" fontWeight="700"
        fill="var(--fg)">{score ?? "–"}</text>
    </svg>
  );
}

function Scoreboard({ rows, ops, pooled }: {
  rows: CanaryScore[]; ops: Record<string, string>; pooled?: boolean;
}) {
  const anyMock = rows.some((r) => r.is_mock);
  return (
    <>
      <table className="scoreboard">
        <thead><tr>
          <th>Reviewer</th><th title="balanced accuracy: 50 is a coin flip">Trust score</th>
          <th>Catches planted bugs</th><th>False alarms on clean changes</th><th>Rating</th>
          <th>Blind spots</th>{pooled && <th>Runs</th>}
        </tr></thead>
        <tbody>
          {rows.map((r) => {
            const blind = Object.entries(r.by_operator)
              .filter(([, v]) => v.total > 0 && v.caught === 0).map(([k]) => k);
            return (
              <tr key={`${r.provider}:${r.model}:${r.label}`}>
                <td><JurorChip label={r.label} vendor={r.vendor} mock={r.is_mock} />
                  <div className="small muted">{r.vendor}
                    {r.latency_ms_p50 != null ? ` · p50 ${(r.latency_ms_p50 / 1000).toFixed(1)}s` : ""}
                    {r.errors ? ` · ${r.errors} errors` : ""}</div></td>
                <td><ScoreRing score={r.trust_score} /></td>
                <td style={{ minWidth: 190 }}><RateBar r={r.catch} good="high" />
                  {r.lucky_flags > 0 && <div className="small muted">
                    +{r.lucky_flags} objection{r.lucky_flags === 1 ? "" : "s"} elsewhere</div>}</td>
                <td style={{ minWidth: 190 }}><RateBar r={r.false_alarm} good="low" /></td>
                <td><span className={`badge ${RATING[r.rating] ?? ""}`}>{r.rating}</span></td>
                <td className="small">{blind.length === 0 ? <span className="muted">none seen</span>
                  : blind.map((b) => <span key={b} className="badge red" title={ops[b]}
                    style={{ marginRight: 3 }}>{b}</span>)}</td>
                {pooled && <td className="small">{r.runs}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
      {anyMock && (
        <div className="small muted" style={{ marginTop: 6 }}>
          <Icon name="alert" size={12} /> <code className="inline-code">mock</code> jurors
          read nothing: the lenient one approves everything and the strict one objects to
          everything. They make the canary runnable offline — their scores are the two ways a
          reviewer can be useless, not a measurement.
        </div>
      )}
    </>
  );
}

/* New-file line numbers of '+' lines, so planted lines can be highlighted. */
function numberedDiff(diff: string): { text: string; cls: string; n: number | null }[] {
  const out: { text: string; cls: string; n: number | null }[] = [];
  let n = 0;
  for (const line of diff.split("\n")) {
    const m = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line);
    if (m) { n = Number(m[1]); out.push({ text: line, cls: "hunk", n: null }); continue; }
    if (line.startsWith("diff ") || line.startsWith("---") || line.startsWith("+++")) {
      out.push({ text: line, cls: "file", n: null }); continue;
    }
    if (line.startsWith("+")) { out.push({ text: line, cls: "add", n }); n += 1; }
    else if (line.startsWith("-")) out.push({ text: line, cls: "del", n: null });
    else if (line) { out.push({ text: line, cls: "", n }); n += 1; }
  }
  return out;
}

function TrialDiff({ trial, reveal }: { trial: CanaryTrial; reveal: boolean }) {
  const planted = new Set(trial.lines);
  return (
    <div className="diff">
      {numberedDiff(trial.diff).map((l, i) => (
        <div key={i} className={`line ${l.cls} ${reveal && l.n != null && planted.has(l.n)
          && l.cls === "add" ? "planted" : ""}`}>
          <span className="ln">{l.n ?? ""}</span>{l.text || " "}
        </div>
      ))}
    </div>
  );
}

function TrialRow({ trial, jurors, verdicts, ops }: {
  trial: CanaryTrial; jurors: { label: string; vendor: string; provider: string }[];
  verdicts: Record<string, Record<string, CanaryVerdict>>; ops: Record<string, string>;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <tr className="clickable" onClick={() => setOpen(!open)}>
        <td>{trial.kind === "canary"
          ? <span className="badge red" title="a bug was planted"><Icon name="bug" size={11} /> bug</span>
          : <span className="badge green" title="behaviour-preserving change">clean</span>}</td>
        <td className="mono small ellipsis" style={{ maxWidth: 260 }}>
          {trial.path}<span className="muted"> · {trial.function}</span></td>
        <td className="small">{trial.kind === "canary"
          ? <span title={ops[trial.operator]}>{trial.operator}</span>
          : <span className="muted">{trial.cover.split(" ")[0] || "refactor"}</span>}</td>
        {jurors.map((j) => {
          const v = verdicts[j.label]?.[trial.id];
          const o = v ? OUTCOME[v.outcome] ?? OUTCOME.error : null;
          return <td key={j.label} className="hm-cell-td">
            {o ? <span className={`hm-cell ${o.cls}`} title={`${j.label}: ${o.label}`}>{o.mark}</span>
              : <span className="hm-cell pending"><Icon name="loader" spin size={11} /></span>}
          </td>;
        })}
      </tr>
      {open && (
        <tr className="trial-detail"><td colSpan={3 + jurors.length}>
          <div className="trial-detail-grid">
            <div>
              <div className="small" style={{ marginBottom: 6 }}>
                <strong>Reviewers were told:</strong> <span className="muted">{trial.plan_summary}</span>
              </div>
              {trial.kind === "canary" ? (
                <div className="callout err small" style={{ marginBottom: 6 }}>
                  <Icon name="bug" size={12} /> <strong>Planted:</strong> {trial.description}
                  {" "}(line{trial.lines.length > 1 ? "s" : ""} {trial.lines.join(", ")})
                  {trial.cover && <> · hidden in: {trial.cover}</>}
                </div>
              ) : (
                <div className="callout ok small" style={{ marginBottom: 6 }}>
                  Clean control: {trial.cover}. Any objection is a false alarm.
                </div>
              )}
              <TrialDiff trial={trial} reveal />
            </div>
            <div>
              {jurors.map((j) => {
                const v = verdicts[j.label]?.[trial.id];
                if (!v) return null;
                const o = OUTCOME[v.outcome] ?? OUTCOME.error;
                return (
                  <div key={j.label} className="trial-juror">
                    <div className="row" style={{ gap: 6 }}>
                      <span className={`hm-cell ${o.cls}`}>{o.mark}</span>
                      <strong className="small">{j.label}</strong>
                      <span className="small muted">{o.label}</span>
                    </div>
                    {v.error && <div className="small error-text">{v.error}</div>}
                    {(v.findings ?? []).map((f, i) => (
                      <div key={i} className="small" style={{ marginLeft: 26 }}>
                        <span className="badge">{f.severity}</span>{" "}
                        <span className="mono">{f.file}{f.line ? `:${f.line}` : ""}</span> {f.issue}
                      </div>
                    ))}
                    {v.status === "ok" && !(v.findings ?? []).length && (
                      <div className="small muted" style={{ marginLeft: 26 }}>
                        {v.verdict} with no findings</div>)}
                  </div>
                );
              })}
            </div>
          </div>
        </td></tr>
      )}
    </>
  );
}

function RunDetail({ runId, ops }: { runId: string; ops: Record<string, string> }) {
  const [run, setRun] = useState<CanaryRun | null>(null);
  const running = run?.status === "running";
  useLiveRefresh(() => {
    api.get<CanaryRun>(`/api/trust/canary/${runId}`).then(setRun).catch(() => {});
  }, { topics: ["trust.canary."], fallbackMs: running ? 1500 : 30000,
       safetyMs: running ? 8000 : 120000, debounceMs: 400,
       filter: (e) => e.run_id === runId }, [runId, running]);
  if (!run?.result) return <Skeleton h={160} />;
  const res = run.result;
  const pct = res.progress.total ? Math.round((100 * res.progress.done) / res.progress.total) : 0;
  const canaries = res.trials.filter((t) => t.kind === "canary").length;
  return (
    <div className="card">
      <div className="row spread">
        <h3 style={{ margin: 0 }}>Run {run.id}
          <span className={`badge ${run.status === "completed" ? "green" : run.status === "running"
            ? "blue" : "red"}`} style={{ marginLeft: 8 }}>{run.status}</span></h3>
        <span className="small muted">{canaries} planted bugs · {res.trials.length - canaries} clean
          controls · {res.jurors.length} juror{res.jurors.length === 1 ? "" : "s"} · seed {run.config.seed}
          {run.requested_by ? ` · by ${run.requested_by}` : ""}</span>
      </div>
      {(running || pct < 100) && (
        <div className="row" style={{ margin: "10px 0", gap: 10 }}>
          <div className="progress-outer" style={{ flex: 1 }}>
            <div className="progress-inner" style={{ width: `${pct}%` }} /></div>
          <span className="small muted">{res.progress.done}/{res.progress.total} reviews</span>
          {running && <button className="small danger" onClick={() =>
            api.post(`/api/trust/canary/${run.id}/cancel`).then(() => toast("Cancelling…"))
              .catch((e) => toast(e, "error"))}>Cancel</button>}
        </div>
      )}
      {run.error && <div className="callout err">{run.error}</div>}
      {res.scoreboard && res.scoreboard.length > 0 && (
        <div style={{ margin: "10px 0 14px" }}><Scoreboard rows={res.scoreboard} ops={ops} /></div>
      )}
      <div className="small muted" style={{ marginBottom: 4 }}>
        Each row is one trial; click it to see the diff every juror saw, where the bug was
        planted, and what each juror said.</div>
      <table className="heatmap">
        <thead><tr><th /><th>Where</th><th>What</th>
          {res.jurors.map((j) => <th key={j.label} className="hm-head">
            <JurorChip label={j.label} vendor={j.vendor} mock={j.provider === "mock"} /></th>)}
        </tr></thead>
        <tbody>
          {res.trials.map((t) => <TrialRow key={t.id} trial={t} jurors={res.jurors}
            verdicts={res.verdicts} ops={ops} />)}
        </tbody>
      </table>
      <div className="hm-legend small muted">
        {Object.entries(OUTCOME).map(([k, o]) => (
          <span key={k}><span className={`hm-cell ${o.cls}`}>{o.mark}</span> {o.label}</span>))}
      </div>
    </div>
  );
}

export default function Canary({ repo }: { repo: Repo | null }) {
  const [ops, setOps] = useState<Record<string, string>>({});
  const [runs, setRuns] = useState<CanaryRun[] | null>(null);
  const [board, setBoard] = useState<CanaryScore[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [cfg, setCfg] = useState<JuryConfig | null>(null);
  const [canaries, setCanaries] = useState(8);
  const [controls, setControls] = useState(4);
  const [jurors, setJurors] = useState("");
  const [preview, setPreview] = useState<CanaryTrial[] | null>(null);
  const [busy, setBusy] = useState("");

  useEffect(() => {
    api.get<Record<string, string>>("/api/trust/canary/operators").then(setOps).catch(() => {});
    api.get<JuryConfig>("/api/trust/jury/config").then(setCfg).catch(() => {});
  }, []);
  const loadRuns = () => {
    if (!repo) return;
    api.get<CanaryRun[]>(`/api/trust/canary?repo_id=${repo.id}`).then((r) => {
      setRuns(r);
      setSelected((cur) => cur ?? r[0]?.id ?? null);
    }).catch(() => setRuns([]));
    api.get<CanaryScore[]>(`/api/trust/canary/leaderboard?repo_id=${repo.id}`)
      .then(setBoard).catch(() => {});
  };
  useLiveRefresh(loadRuns, { topics: ["trust.canary.started", "trust.canary.completed"],
    fallbackMs: 30000, safetyMs: 120000 }, [repo?.id]);

  const jurorCount = useMemo(() => {
    const text = jurors.trim();
    if (!text) return cfg?.jurors.length ?? 1;
    return text.split(/[,\n]/).filter((x) => x.trim()).length;
  }, [jurors, cfg]);

  if (!repo) {
    return <EmptyState icon="bug" title="No repository selected">
      The canary plants bugs in a repository's own code — index one from the Dashboard and
      select it in the sidebar.</EmptyState>;
  }
  const body = { repo_id: repo.id, canaries, controls, jurors: jurors.trim() || undefined };
  const doPreview = async () => {
    setBusy("preview");
    try { setPreview(await api.post<CanaryTrial[]>("/api/trust/canary/preview", body)); }
    catch (e) { toast(e, "error"); } finally { setBusy(""); }
  };
  const start = async () => {
    setBusy("run");
    try {
      const run = await api.post<CanaryRun>("/api/trust/canary", body);
      setSelected(run.id); setPreview(null); loadRuns();
      toast("Canary started — every juror reviews every trial blind", "success");
    } catch (e) { toast(e, "error"); } finally { setBusy(""); }
  };

  return (
    <>
      <div className="card canary-intro">
        <div className="canary-intro-text">
          <h3 style={{ marginTop: 0 }}><Icon name="bug" size={15} /> Does your reviewer catch real bugs — in <em>this</em> code?</h3>
          <p className="small" style={{ margin: "0 0 6px" }}>
            The canary picks functions in <strong>{repo.name}</strong>, plants a realistic bug in
            each (a boundary off by one, an inverted condition, a deleted guard, swapped
            arguments, a swallowed exception…) and hides it inside a genuine refactor. Clean
            refactors are mixed in as controls. Every juror reviews every diff blind, exactly as
            it would review an agent's change.</p>
          <p className="small muted" style={{ margin: 0 }}>
            A catch counts only when the reviewer objects <em>at the planted line</em>.
            Nothing is written to the repository — trials are built in memory.</p>
        </div>
        <div className="canary-form">
          <label className="small">Planted bugs
            <input type="number" min={1} max={30} value={canaries}
              onChange={(e) => setCanaries(Math.max(1, Math.min(30, Number(e.target.value))))} /></label>
          <label className="small">Clean controls
            <input type="number" min={0} max={15} value={controls}
              onChange={(e) => setControls(Math.max(0, Math.min(15, Number(e.target.value))))} /></label>
          <label className="small" style={{ gridColumn: "1 / -1" }}>Jurors
            <input value={jurors} onChange={(e) => setJurors(e.target.value)} className="mono"
              placeholder="the configured jury" />
            <span className="muted ellipsis" title={cfg?.spec}>
              {jurors.trim() ? "overriding the jury for this run"
                : `configured: ${cfg?.jurors.map((j) => j.label).join(", ") ?? "…"}`}</span></label>
          <div className="small muted" style={{ gridColumn: "1 / -1" }}>
            {(canaries + controls) * jurorCount} review calls ({canaries + controls} trials ×{" "}
            {jurorCount} juror{jurorCount === 1 ? "" : "s"})</div>
          <div className="row" style={{ gridColumn: "1 / -1" }}>
            <button onClick={doPreview} disabled={!!busy}>
              <Icon name="search" size={13} /> Preview trials</button>
            <button className="primary" onClick={start} disabled={!!busy}>
              <Icon name="play" size={13} /> {busy === "run" ? "Starting…" : "Run canary"}</button>
          </div>
        </div>
      </div>

      {preview && (
        <div className="card">
          <div className="row spread">
            <h3 style={{ margin: 0 }}>Preview — {preview.length} trials</h3>
            <button className="ghost small" onClick={() => setPreview(null)}><Icon name="x" size={12} /></button>
          </div>
          <p className="small muted">Exactly the diffs each juror will see (they are not told
            which ones carry a bug). No model has been called.</p>
          {preview.map((t) => (
            <details key={t.id} className="preview-trial">
              <summary>
                {t.kind === "canary" ? <span className="badge red">bug · {t.operator}</span>
                  : <span className="badge green">clean</span>}{" "}
                <span className="mono small">{t.path} · {t.function}</span>{" "}
                <span className="small muted">{t.kind === "canary" ? t.description : t.cover}</span>
              </summary>
              <TrialDiff trial={t} reveal />
            </details>
          ))}
        </div>
      )}

      {board.length > 0 && (
        <div className="card">
          <div className="row spread">
            <h3 style={{ margin: 0 }}><Icon name="award" size={14} /> Reviewer leaderboard</h3>
            <span className="small muted">pooled over every completed run on {repo.name}</span>
          </div>
          <div style={{ marginTop: 8 }}><Scoreboard rows={board} ops={ops} pooled /></div>
        </div>
      )}

      {runs === null ? <Skeleton h={120} /> : runs.length === 0 ? (
        !preview && <EmptyState icon="bug" title="No canary runs yet">
          Preview the trials to see what would be planted, or run the canary against the
          configured jury.</EmptyState>
      ) : (
        <>
          <div className="run-pills">
            {runs.map((r) => (
              <button key={r.id} className={`run-pill ${selected === r.id ? "active" : ""}`}
                onClick={() => setSelected(r.id)}>
                <span className={`dot ${r.status}`} />
                {new Date(r.created_at * 1000).toLocaleString([], { month: "short", day: "numeric",
                  hour: "2-digit", minute: "2-digit" })}
                <span className="muted">· {r.trial_count} trials
                  {r.scoreboard?.[0] ? ` · best ${r.scoreboard[0].trust_score ?? "–"}` : ""}</span>
              </button>
            ))}
          </div>
          {selected && <RunDetail runId={selected} ops={ops} />}
        </>
      )}
    </>
  );
}
