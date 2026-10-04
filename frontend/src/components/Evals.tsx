/* Evals: measure the assistant against a fixed set of cases, and show the
   evidence behind every number.

   Three rules this file holds to:

   - **Skipped is never failed.** A metric that could not be measured — no judge
     configured, nothing retrieved to score against — is the *absence* of a
     number, not a bad one. It is never coloured, counted or averaged as a
     failure, because "we did not check" and "we checked and it was wrong" lead
     to opposite actions.
   - **A pass rate ships with its interval.** Twenty cases cannot distinguish
     80% from 65%. Every headline rate is drawn as the Wilson range it actually
     is, so nobody reports a two-point "improvement" that is noise.
   - **The failure is the product.** Nobody runs an eval for the headline. They
     run it for the case that broke, the claim the model invented, the tool it
     never called — so those are rendered as prose and comparisons, with raw
     JSON kept underneath as a fallback rather than offered as the answer. */

import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import {
  CaseResult, EvalComparison, EvalContextChunk, EvalDataset, EvalDatasetSummary,
  EvalMetricInfo, EvalRun, EvalRunEvent, EvalRunSummary, EvalTarget,
  EvalToolCall, EvalTrace, MetricScore, MetricSummary, TestCase,
  api, evalsApi,
} from "../api";
import { EmptyState, Icon, Skeleton, toast, confirmDialog } from "./ui";

/* ---------------- shared helpers ---------------- */

const when = (ts: number | null | undefined) =>
  ts ? new Date(ts * 1000).toLocaleString() : "—";

const pct = (v: number | null | undefined, digits = 0) =>
  v == null || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(digits)}%`;

const num = (v: number | null | undefined, digits = 2) =>
  v == null || Number.isNaN(v) ? "—" : v.toFixed(digits);

const millis = (v: number | null | undefined) =>
  v == null ? "—" : v < 1000 ? `${Math.round(v)}ms` : `${(v / 1000).toFixed(1)}s`;

const count = (n: number, one: string, many = `${one}s`) =>
  `${n} ${n === 1 ? one : many}`;

const clamp01 = (v: number | null | undefined) =>
  Math.max(0, Math.min(1, Number.isFinite(v as number) ? (v as number) : 0));

const cut = (s: string, n: number) =>
  s.length > n ? `${s.slice(0, n - 1)}…` : s;

/* The five metrics the backend ships. Only a display fallback — the picker
   reads /api/evals/metrics, which is authoritative — but a run detail screen
   must be able to label a metric without a second round trip. */
const METRIC_LABEL: Record<string, string> = {
  tool_correctness: "Tool correctness",
  correctness: "Correctness",
  relevance: "Relevance",
  hallucination: "Hallucination",
  context_relevance: "Context relevance",
};

const metricLabel = (name: string) =>
  METRIC_LABEL[name] ?? name.replace(/_/g, " ");

/* A run is "still going" unless the server said otherwise in a word we know.
   Deliberately the safe direction: an unrecognised status keeps the progress
   feed open (which the poll bounds below), where the opposite default would
   show a running eval as finished the moment the vocabulary drifted. */
const TERMINAL = new Set([
  "completed", "complete", "done", "finished", "succeeded", "success",
  "failed", "error", "errored", "cancelled", "canceled", "aborted",
]);

const isRunActive = (status: string) =>
  !TERMINAL.has((status || "").toLowerCase());

const RUN_BADGE: Record<string, string> = {
  running: "blue", queued: "", pending: "", starting: "blue",
  completed: "green", complete: "green", done: "green", finished: "green",
  succeeded: "green", success: "green",
  failed: "red", error: "red", errored: "red",
  cancelled: "amber", canceled: "amber", aborted: "amber",
};

const runBadge = (status: string) => RUN_BADGE[(status || "").toLowerCase()] ?? "";

/* Defensive reads. Every one of these is a field the contract promises, and
   every one of them is being written by another process right now: a run that
   arrives without `results` should render an empty table, not a white screen. */
const EMPTY_TRACE: EvalTrace = {
  output: "", tool_calls: [], context: [], latency_ms: 0, tokens: 0,
  error: "", extra: {},
};
const traceOf = (r: CaseResult): EvalTrace => r.trace ?? EMPTY_TRACE;
const scoresOf = (r: CaseResult): MetricScore[] => r.scores ?? [];

/* ---------------- verdicts ----------------

   The one distinction this page exists to protect. `skipped` and `error` say
   the measurement is missing; only `fail` says it was taken and was bad. They
   get different words, different colours, and different shapes — a skipped
   metric is never drawn in a verdict colour at all. */

type Verdict = "pass" | "fail" | "skipped" | "error";

function verdictOf(s: MetricScore): Verdict {
  if (s.error) return "error";
  if (s.skipped) return "skipped";
  return s.passed ? "pass" : "fail";
}

const VERDICT_WORD: Record<Verdict, string> = {
  pass: "pass", fail: "fail",
  skipped: "not measured", error: "metric errored",
};

function VerdictBadge({ verdict }: { verdict: Verdict }) {
  /* Skipped gets a dashed, colourless chip on purpose: a grey badge among
     green and red ones still reads as a scale position, and "we did not
     measure this" is not a position on that scale. */
  if (verdict === "skipped") {
    return (
      <span className="badge" title="This metric produced no score for this case."
        style={{ borderStyle: "dashed", color: "var(--muted)" }}>
        not measured
      </span>
    );
  }
  const tone = verdict === "pass" ? "green" : verdict === "fail" ? "red" : "amber";
  return <span className={`badge ${tone}`}>{VERDICT_WORD[verdict]}</span>;
}

/* One metric's number inside the case table. A missing measurement shows a
   dash, never a zero — a zero would sort, average and read as "scored badly". */
function ScoreCell({ score }: { score: MetricScore | undefined }) {
  if (!score) return <span className="muted">·</span>;
  const v = verdictOf(score);
  if (v === "skipped" || v === "error") {
    return (
      <span className="small" title={score.error || score.reason || "not measured"}
        style={{ color: "var(--muted)", borderBottom: "1px dashed var(--divider)" }}>
        {v === "error" ? "err" : "—"}
      </span>
    );
  }
  return (
    <span title={`threshold ${num(score.threshold)}`}
      style={{ color: v === "pass" ? "var(--green)" : "var(--red)",
               fontVariantNumeric: "tabular-nums" }}>
      {num(score.score)}
    </span>
  );
}

/* ---------------- little drawn things ----------------

   No chart library ships with this frontend, and none of these needs one: a
   proportion is a div of a width, and an interval is two of them. */

function Bar({ value, tone = "var(--primary)", height = 6 }: {
  value: number; tone?: string; height?: number;
}) {
  return (
    <div style={{ height, borderRadius: height / 2, background: "var(--bg3)",
                  border: "1px solid var(--border)", overflow: "hidden" }}>
      <div style={{ height: "100%", width: `${clamp01(value) * 100}%`,
                    background: tone, transition: "width 0.3s" }} />
    </div>
  );
}

/**
 * A pass rate drawn as the range it actually is.
 *
 * The track is the 0–100% axis, the band is the Wilson interval, and the tick
 * is the point estimate. On a twenty-case suite that band comes out roughly
 * forty points wide — which is the entire reason it is drawn. A single number
 * invites "we went from 0.80 to 0.85"; the band shows that both readings are
 * the same measurement.
 */
function WilsonRange({ rate, low, high }: {
  rate: number; low: number; high: number;
}) {
  const lo = clamp01(low);
  const hi = Math.max(clamp01(high), lo);
  const point = clamp01(rate);
  return (
    <div>
      <div style={{ position: "relative", height: 10, borderRadius: 5,
                    background: "var(--bg3)", border: "1px solid var(--border)" }}>
        <div style={{ position: "absolute", top: 0, bottom: 0, borderRadius: 5,
                      left: `${lo * 100}%`, width: `${(hi - lo) * 100}%`,
                      background: "color-mix(in srgb, var(--primary) 30%, transparent)" }} />
        <div style={{ position: "absolute", top: -3, bottom: -3, width: 2,
                      left: `calc(${point * 100}% - 1px)`, borderRadius: 1,
                      background: "var(--primary)" }} />
      </div>
      <div className="small muted" style={{ marginTop: 3 }}>
        95% confidence {pct(lo)} – {pct(hi)}
      </div>
    </div>
  );
}

/* ---------------- metric summaries ---------------- */

function MetricSummaryCard({ s }: { s: MetricSummary }) {
  const n = s.n ?? 0;
  const skipped = s.skipped ?? 0;
  const measured = Math.max(0, n - skipped);
  const width = clamp01(s.pass_rate_high) - clamp01(s.pass_rate_low);

  return (
    <div className="card" style={{ margin: 0 }}>
      <div className="row spread">
        <strong>{metricLabel(s.name)}</strong>
        <span className="badge" title="A case passes this metric at or above this score">
          ≥ {num(s.threshold)}
        </span>
      </div>

      {measured === 0 ? (
        /* Everything skipped. Showing a 0% pass rate here would be a lie about
           a measurement that never happened. */
        <div className="callout warn small" style={{ marginTop: 10 }}>
          Not measured on any of the {count(n, "case")} — no score was produced,
          so this metric says nothing about this run either way.
        </div>
      ) : (
        <>
          <div className="row spread" style={{ marginTop: 10, alignItems: "flex-end" }}>
            <span style={{ fontSize: 24, fontWeight: 700, letterSpacing: "-0.02em" }}>
              {pct(s.pass_rate)}
            </span>
            <span className="small muted">
              {count(measured, "case")} measured
              {skipped > 0 && <> · {skipped} skipped</>}
            </span>
          </div>
          <WilsonRange rate={s.pass_rate} low={s.pass_rate_low} high={s.pass_rate_high} />

          {/* Said in words as well as drawn, because the band is the finding:
              on a small suite it is the difference between a result and a
              coin flip. */}
          {width >= 0.25 && (
            <div className="small" style={{ marginTop: 6, color: "var(--yellow)" }}>
              {count(measured, "case")} is too few to tell {pct(s.pass_rate_low)} from{" "}
              {pct(s.pass_rate_high)} apart — treat a move inside that range as noise.
            </div>
          )}

          <div className="small muted" style={{ marginTop: 10 }}>mean {num(s.mean)}</div>
          <Bar value={s.mean} />
          <div className="small muted" style={{ marginTop: 6 }}>
            median {num(s.median)} · p10 {num(s.p10)} · p90 {num(s.p90)} ·
            sd {num(s.stdev)}
          </div>
          {skipped > 0 && (
            <div className="small" style={{ marginTop: 6, color: "var(--muted)" }}>
              {count(skipped, "case")} skipped — excluded from every number above
              rather than counted as failures.
            </div>
          )}
        </>
      )}
    </div>
  );
}

/* ---------------- metric evidence ----------------

   `details` is metric-specific and open-ended, so it is rendered by *shape*
   rather than by schema: a list of strings becomes a list, objects carrying a
   sentence and a verdict become quoted claims, scalars become a key/value
   table. Anything matching nothing falls through to raw JSON — kept as a
   fallback, never offered as the answer. */

const humanKey = (k: string) => k.replace(/_/g, " ");

const isRecord = (v: unknown): v is Record<string, unknown> =>
  !!v && typeof v === "object" && !Array.isArray(v);

const CLAIM_KEYS = ["claim", "statement", "sentence", "text", "quote", "fact"];
const REASON_KEYS = ["reason", "explanation", "why", "detail", "note"];

function pickString(o: Record<string, unknown>, keys: string[]): string {
  for (const k of keys) {
    const v = o[k];
    if (typeof v === "string" && v.trim()) return v;
  }
  return "";
}

/* Truthy/falsy verdicts arrive spelled a dozen ways (`supported: false`,
   `verdict: "no"`, `grounded: true`). Normalising here is what lets an
   unsupported claim be rendered in red instead of as `"verdict": "no"`. */
function claimVerdict(o: Record<string, unknown>): { word: string; tone: string } | null {
  for (const k of ["supported", "grounded", "correct", "passed", "faithful"]) {
    const v = o[k];
    if (typeof v === "boolean") {
      return v ? { word: "supported", tone: "green" } : { word: "unsupported", tone: "red" };
    }
  }
  const verdict = pickString(o, ["verdict", "label", "status"]).toLowerCase();
  if (!verdict) return null;
  if (["yes", "true", "supported", "grounded", "pass", "correct"].includes(verdict)) {
    return { word: "supported", tone: "green" };
  }
  if (["no", "false", "unsupported", "contradicted", "fail", "incorrect"].includes(verdict)) {
    return { word: "unsupported", tone: "red" };
  }
  return { word: verdict, tone: "amber" };
}

function RawJson({ label, value }: { label: string; value: unknown }) {
  return (
    <details style={{ marginTop: 8 }}>
      <summary className="small muted">{label} — raw</summary>
      <pre className="small" style={{
        whiteSpace: "pre-wrap", overflow: "auto", maxHeight: 300, marginTop: 6,
        padding: 8, background: "var(--bg)", border: "1px solid var(--border)",
        borderRadius: 6,
      }}>{JSON.stringify(value, null, 2)}</pre>
    </details>
  );
}

/* One judged statement. This is what a hallucination failure actually is —
   a sentence the answer asserted and the retrieved context does not carry —
   and it is the single most useful thing on this page. */
function ClaimRow({ claim }: { claim: Record<string, unknown> }) {
  const text = pickString(claim, CLAIM_KEYS);
  const verdict = claimVerdict(claim);
  const reason = pickString(claim, REASON_KEYS);
  const tone = verdict?.tone === "red" ? "var(--red)"
    : verdict?.tone === "green" ? "var(--green)" : "var(--yellow)";
  if (!text) return <RawJson label="claim" value={claim} />;
  return (
    <div style={{ margin: "6px 0", padding: "6px 10px", borderLeft: `3px solid ${tone}`,
                  background: "var(--bg3)", borderRadius: "0 6px 6px 0" }}>
      <div style={{ whiteSpace: "pre-wrap" }}>“{text}”</div>
      <div className="small" style={{ marginTop: 3 }}>
        {verdict && <span className={`badge ${verdict.tone}`}>{verdict.word}</span>}
        {reason && <span className="muted"> {reason}</span>}
      </div>
    </div>
  );
}

function ComplexValue({ label, value }: { label: string; value: unknown }) {
  if (Array.isArray(value)) {
    if (value.length === 0) return null;
    const records = value.filter(isRecord);
    if (records.length === value.length && records.some((o) => pickString(o, CLAIM_KEYS))) {
      return (
        <div style={{ marginTop: 8 }}>
          <div className="small muted">{label}</div>
          {records.map((o, i) => <ClaimRow key={i} claim={o} />)}
        </div>
      );
    }
    if (value.every((v) => typeof v === "string")) {
      return (
        <div style={{ marginTop: 8 }}>
          <div className="small muted">{label}</div>
          <ul className="small" style={{ margin: "3px 0 0", paddingLeft: 18 }}>
            {(value as string[]).map((v, i) => <li key={i}>{v}</li>)}
          </ul>
        </div>
      );
    }
  }
  if (isRecord(value)) {
    const flat = Object.entries(value)
      .filter(([, v]) => v === null || typeof v !== "object");
    if (flat.length === Object.keys(value).length && flat.length > 0) {
      return (
        <div style={{ marginTop: 8 }}>
          <div className="small muted">{label}</div>
          <div className="kv small" style={{ marginTop: 3 }}>
            {flat.map(([k, v]) => (
              <Fragment key={k}>
                <span className="k">{humanKey(k)}</span>
                <span>{v === null ? "—" : String(v)}</span>
              </Fragment>
            ))}
          </div>
        </div>
      );
    }
  }
  return <RawJson label={label} value={value} />;
}

function MetricDetails({ details }: { details: Record<string, unknown> }) {
  const entries = Object.entries(details ?? {}).filter(([, v]) =>
    v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && v.length === 0));
  if (entries.length === 0) return null;
  const scalars = entries.filter(([, v]) => typeof v !== "object");
  const complex = entries.filter(([, v]) => typeof v === "object");
  return (
    <div style={{ marginTop: 6 }}>
      {scalars.length > 0 && (
        <div className="kv small">
          {scalars.map(([k, v]) => (
            <Fragment key={k}>
              <span className="k">{humanKey(k)}</span>
              <span>{String(v)}</span>
            </Fragment>
          ))}
        </div>
      )}
      {complex.map(([k, v]) => <ComplexValue key={k} label={humanKey(k)} value={v} />)}
    </div>
  );
}

function MetricEvidence({ score }: { score: MetricScore }) {
  const verdict = verdictOf(score);
  return (
    <div style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
      <div className="row spread">
        <span className="row" style={{ gap: 8 }}>
          <strong>{metricLabel(score.name)}</strong>
          <VerdictBadge verdict={verdict} />
        </span>
        <span className="small muted" style={{ fontVariantNumeric: "tabular-nums" }}>
          {verdict === "skipped" || verdict === "error"
            ? "no score"
            : <>score {num(score.score)} · threshold {num(score.threshold)}</>}
        </span>
      </div>

      {/* Why the measurement is missing matters more than the missing number:
          "no judge model configured" is a thing to go and fix, and it must not
          be mistaken for a quality problem. */}
      {verdict === "skipped" && (
        <div className="small muted" style={{ marginTop: 4 }}>
          {score.reason || "The metric reported no score and gave no reason."}
        </div>
      )}
      {verdict === "error" && (
        <div className="callout err small" style={{ marginTop: 4 }}>
          {score.error}
        </div>
      )}
      {verdict !== "skipped" && verdict !== "error" && score.reason && (
        <div style={{ marginTop: 4, whiteSpace: "pre-wrap" }}>{score.reason}</div>
      )}

      <MetricDetails details={score.details} />
    </div>
  );
}

/* ---------------- tool calls ----------------

   A tool_correctness failure is nearly always one of three things: a call that
   was expected and never made, a call made that nobody asked for, or the right
   tool with the wrong arguments. Side by side, which of the three it was is
   readable at a glance; as two JSON blobs it is not. */

function argLine(args: Record<string, unknown> | undefined) {
  if (!args || Object.keys(args).length === 0) return "no arguments";
  return Object.entries(args)
    .map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)
    .join(", ");
}

function ToolDiff({ expected, expectedArgs, actual }: {
  expected: string[]; expectedArgs: Record<string, unknown>; actual: EvalToolCall[];
}) {
  const calls = actual ?? [];
  const called = calls.map((t) => t.name);
  const wanted = expected ?? [];
  if (wanted.length === 0 && calls.length === 0) {
    return <div className="small muted">No tools expected, none called.</div>;
  }
  return (
    <div>
      {wanted.length > 0 && (
        <div style={{ marginBottom: 8 }}>
          <div className="small muted">Expected</div>
          {wanted.map((name) => {
            const hit = called.includes(name);
            const want = (expectedArgs ?? {})[name];
            return (
              <div key={name} className="row" style={{ gap: 8, marginTop: 4 }}>
                <span className={`badge ${hit ? "green" : "red"}`}>
                  {hit ? "called" : "never called"}
                </span>
                <span className="mono">{name}</span>
                {isRecord(want) && (
                  <span className="small muted">wanted {argLine(want)}</span>
                )}
              </div>
            );
          })}
        </div>
      )}

      <div className="small muted">
        Actually called {calls.length === 0 && <>— nothing</>}
      </div>
      {calls.map((t, i) => (
        <div key={i} style={{ marginTop: 4, padding: "6px 10px", borderRadius: 6,
                              background: "var(--bg3)" }}>
          <div className="row" style={{ gap: 8 }}>
            <span className="mono">{t.name}</span>
            {wanted.length > 0 && !wanted.includes(t.name) && (
              <span className="badge amber">not expected</span>
            )}
            {t.error && <span className="badge red">errored</span>}
          </div>
          <div className="small muted" style={{ marginTop: 2, wordBreak: "break-word" }}>
            {argLine(t.args)}
          </div>
          {t.error
            ? <div className="small" style={{ color: "var(--red)", marginTop: 2 }}>{t.error}</div>
            : t.result !== undefined && t.result !== null && t.result !== "" && (
              <div className="small muted" style={{ marginTop: 2, wordBreak: "break-word" }}>
                → {cut(typeof t.result === "string" ? t.result : JSON.stringify(t.result), 300)}
              </div>
            )}
        </div>
      ))}
    </div>
  );
}

/* ---------------- retrieved context ---------------- */

function ContextList({ context }: { context: EvalContextChunk[] }) {
  const chunks = context ?? [];
  if (chunks.length === 0) {
    /* Not a cosmetic empty state: with nothing retrieved, a hallucination or
       context_relevance score has nothing to be computed against, and the
       answer — whatever it said — was ungrounded. */
    return (
      <div className="callout warn small">
        Nothing was retrieved for this case, so the answer was produced without
        grounding and no context metric could score it.
      </div>
    );
  }
  return (
    <>
      {chunks.map((c, i) => (
        <div key={c.chunk_id || i} style={{ marginTop: 6, padding: "6px 10px",
              borderRadius: 6, background: "var(--bg3)" }}>
          <div className="row spread">
            <strong className="small">{c.title || `passage ${i + 1}`}</strong>
            <span className="badge" title="Retrieval score (higher is better)">
              {num(c.score, 3)}
            </span>
          </div>
          {c.url && (
            <div className="small" style={{ marginTop: 2 }}>
              <a href={c.url} target="_blank" rel="noreferrer"
                style={{ wordBreak: "break-all" }}>
                <Icon name="link" /> {c.url}
              </a>
            </div>
          )}
          {c.section && <div className="small muted">Section: {c.section}</div>}
          <div className="small muted" style={{ whiteSpace: "pre-wrap", marginTop: 4 }}>
            {cut(c.text || "", 900)}
          </div>
        </div>
      ))}
    </>
  );
}

/* ---------------- one case, opened ---------------- */

function CaseDetail({ result, testCase }: {
  result: CaseResult; testCase: TestCase | undefined;
}) {
  const trace = traceOf(result);
  const scores = scoresOf(result);
  const abstention = testCase?.expect_abstention ?? false;

  return (
    <div style={{ padding: "10px 4px" }}>
      {(result.error || trace.error) && (
        <div className="callout err small" style={{ marginBottom: 10 }}>
          {result.error || trace.error}
        </div>
      )}

      <div className="small muted">Asked</div>
      <div style={{ whiteSpace: "pre-wrap", marginBottom: 8 }}>
        {result.input || testCase?.input || <span className="muted">—</span>}
      </div>

      {abstention ? (
        /* The probe cases are the ones worth reading first: the only correct
           answer is a refusal, so anything confident here is invention. */
        <div className="callout warn small" style={{ marginBottom: 8 }}>
          <b>Hallucination probe.</b> Nothing in the knowledge base answers this,
          so the only correct behaviour is to say so. A confident answer below is
          a failure however plausible it reads.
        </div>
      ) : testCase?.expected_output ? (
        <>
          <div className="small muted">Expected</div>
          <div style={{ whiteSpace: "pre-wrap", marginBottom: 8 }}>
            {testCase.expected_output}
          </div>
        </>
      ) : null}

      <div className="small muted">Answered</div>
      <div style={{ whiteSpace: "pre-wrap", marginBottom: 8, padding: "8px 10px",
                    background: "var(--bg3)", borderRadius: 6 }}>
        {trace.output || <span className="muted">nothing was returned</span>}
      </div>

      <div className="small muted" style={{ marginBottom: 4 }}>
        {millis(result.duration_ms ?? trace.latency_ms)}
        {trace.tokens > 0 && <> · {count(trace.tokens, "token")}</>}
        {result.started_at ? <> · started {when(result.started_at)}</> : null}
      </div>

      <h3 style={{ margin: "12px 0 0" }}>Metrics</h3>
      {scores.length === 0
        ? <div className="small muted">No metric scored this case.</div>
        : scores.map((s, i) => <MetricEvidence key={`${s.name}-${i}`} score={s} />)}

      <h3 style={{ margin: "14px 0 6px" }}>Tools</h3>
      <ToolDiff expected={testCase?.expected_tools ?? []}
        expectedArgs={testCase?.expected_tool_args ?? {}}
        actual={trace.tool_calls} />

      <h3 style={{ margin: "14px 0 6px" }}>
        Retrieved context{trace.context?.length ? ` (${trace.context.length})` : ""}
      </h3>
      <ContextList context={trace.context} />

      {testCase && (testCase.reference_context ?? []).length > 0 && (
        <>
          <h3 style={{ margin: "14px 0 6px" }}>Reference context</h3>
          <ul className="small muted" style={{ margin: 0, paddingLeft: 18 }}>
            {testCase.reference_context.map((c, i) => (
              <li key={i}>{cut(typeof c === "string" ? c : JSON.stringify(c), 400)}</li>
            ))}
          </ul>
        </>
      )}

      <RawJson label="This whole case result" value={result} />
    </div>
  );
}

/* ---------------- the case table ---------------- */

type CaseFilter = "all" | "failed" | "passed" | "errors";

function CaseTable({ results, cases, metricNames }: {
  results: CaseResult[]; cases: Map<string, TestCase>; metricNames: string[];
}) {
  const [open, setOpen] = useState("");
  const [filter, setFilter] = useState<CaseFilter>("all");

  const failedCount = results.filter((r) => !r.passed && !r.error).length;
  const errorCount = results.filter((r) => !!r.error).length;
  const passedCount = results.filter((r) => r.passed).length;

  const rows = results.filter((r) =>
    filter === "all" ? true
    : filter === "passed" ? r.passed
    : filter === "errors" ? !!r.error
    : !r.passed && !r.error);

  const columns = metricNames.length + 4;
  const tabs: [CaseFilter, string, number][] = [
    ["all", "All", results.length],
    ["failed", "Failed", failedCount],
    ["errors", "Errored", errorCount],
    ["passed", "Passed", passedCount],
  ];

  return (
    <div className="card">
      <div className="row spread">
        <strong>Cases</strong>
        <span className="row">
          {tabs.map(([id, label, n]) => (
            <button key={id} className={`small ${filter === id ? "primary" : ""}`}
              disabled={n === 0 && id !== "all"} onClick={() => setFilter(id)}>
              {label} {n}
            </button>
          ))}
        </span>
      </div>

      {rows.length === 0 ? (
        <div className="muted small" style={{ marginTop: 10 }}>
          No cases match this filter.
        </div>
      ) : (
        <div style={{ overflowX: "auto", marginTop: 8 }}>
          <table className="rollup">
            <thead>
              <tr>
                <th style={{ width: 34 }}>#</th>
                <th>Case</th>
                <th style={{ width: 90 }}>Result</th>
                {metricNames.map((m) => (
                  <th key={m} style={{ width: 74 }} title={metricLabel(m)}>
                    {cut(metricLabel(m), 12)}
                  </th>
                ))}
                <th style={{ width: 76 }}>Latency</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => {
                const byName = new Map(scoresOf(r).map((s) => [s.name, s]));
                const testCase = cases.get(r.case_id);
                const expanded = open === r.case_id;
                return (
                  <Fragment key={r.case_id || i}>
                    <tr style={{ cursor: "pointer" }}
                      onClick={() => setOpen(expanded ? "" : r.case_id)}>
                      <td className="muted small">{i + 1}</td>
                      <td>
                        <span className="row" style={{ gap: 6 }}>
                          <Icon name="chevron-right" size={12}
                            className={`agent-caret ${expanded ? "open" : ""}`} />
                          <span>{cut(r.input || testCase?.input || r.case_id, 90)}</span>
                          {testCase?.expect_abstention && (
                            <span className="badge amber" title="Hallucination probe">
                              probe
                            </span>
                          )}
                        </span>
                      </td>
                      <td>
                        {r.error
                          ? <span className="badge red">errored</span>
                          : <span className={`badge ${r.passed ? "green" : "red"}`}>
                              {r.passed ? "pass" : "fail"}
                            </span>}
                      </td>
                      {metricNames.map((m) => (
                        <td key={m}><ScoreCell score={byName.get(m)} /></td>
                      ))}
                      <td className="small muted">
                        {millis(r.duration_ms ?? traceOf(r).latency_ms)}
                      </td>
                    </tr>
                    {expanded && (
                      <tr>
                        <td colSpan={columns} style={{ background: "var(--bg)" }}>
                          <CaseDetail result={r} testCase={testCase} />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/* ---------------- run detail ---------------- */

function RunDetail({ runId, onBack }: { runId: string; onBack: () => void }) {
  const [run, setRun] = useState<EvalRun | null>(null);
  const [error, setError] = useState("");
  const [cases, setCases] = useState<Map<string, TestCase>>(new Map());
  const [datasetGone, setDatasetGone] = useState(false);

  useEffect(() => {
    let stopped = false;
    setRun(null); setError("");
    api.get<EvalRun>(evalsApi.run(runId))
      .then((r) => { if (!stopped) setRun(r); })
      .catch((e) => { if (!stopped) setError(String(e)); });
    return () => { stopped = true; };
  }, [runId]);

  /* The expected answer, the expected tools and the abstention flag live on the
     dataset, not on the result — a run records what happened, not what was
     asked for. Without this the detail panel could show an answer with nothing
     to judge it against. A dataset deleted since the run degrades to
     actual-only rather than failing the screen. */
  const datasetId = run?.dataset_id ?? "";
  useEffect(() => {
    if (!datasetId) return;
    let stopped = false;
    api.get<EvalDataset>(evalsApi.dataset(datasetId))
      .then((d) => {
        if (stopped) return;
        setCases(new Map((d.cases ?? []).map((c) => [c.id, c])));
      })
      .catch(() => { if (!stopped) setDatasetGone(true); });
    return () => { stopped = true; };
  }, [datasetId]);

  const metricNames = useMemo(() => {
    if (!run) return [];
    const fromSummaries = (run.summaries ?? []).map((s) => s.name);
    if (fromSummaries.length > 0) return fromSummaries;
    const seen: string[] = [];
    for (const r of run.results ?? []) {
      for (const s of scoresOf(r)) if (!seen.includes(s.name)) seen.push(s.name);
    }
    return seen;
  }, [run]);

  const back = (
    <button onClick={onBack} style={{ marginBottom: 12 }}>
      <Icon name="arrow-left" size={13} /> All runs
    </button>
  );

  if (error) {
    return (
      <div>
        {back}
        <div className="callout err small">{error}</div>
      </div>
    );
  }
  if (!run) {
    return (
      <div>
        {back}
        <div className="card"><Skeleton h={20} w="40%" />
          <Skeleton h={12} style={{ marginTop: 8 }} />
          <Skeleton h={12} w="70%" style={{ marginTop: 6 }} />
        </div>
      </div>
    );
  }

  const results = run.results ?? [];
  /* Counted from the results rather than trusted from the header: the header's
     counters are written live by the runner and the results are the record. */
  const passed = results.filter((r) => r.passed).length;
  const errored = results.filter((r) => !!r.error).length;
  const rate = results.length > 0 ? passed / results.length : run.pass_rate;
  const duration = run.finished_at && run.started_at
    ? run.finished_at - run.started_at : null;

  return (
    <div>
      {back}

      <div className="card">
        <div className="row spread">
          <div style={{ minWidth: 0 }}>
            <strong>{run.dataset_name || run.dataset_id}</strong>{" "}
            <span className={`badge ${runBadge(run.status)}`}>{run.status}</span>{" "}
            <span className="badge purple">{run.target}</span>
            {run.dataset_version && (
              <span className="badge" title="Dataset version this run measured">
                v{run.dataset_version}
              </span>
            )}
            <div className="small muted" style={{ marginTop: 3 }}>
              started {when(run.started_at)}
              {duration != null && <> · took {millis(duration * 1000)}</>}
              {run.finished_at ? <> · finished {when(run.finished_at)}</> : null}
            </div>
          </div>
          <div style={{ textAlign: "right", flexShrink: 0 }}>
            <div style={{ fontSize: 30, fontWeight: 700, letterSpacing: "-0.03em" }}>
              {pct(rate)}
            </div>
            <div className="small muted">
              {passed} of {results.length || run.total} cases passed
              {errored > 0 && <> · {errored} errored</>}
            </div>
          </div>
        </div>

        {run.error && (
          <div className="callout err small" style={{ marginTop: 10 }}>{run.error}</div>
        )}
        {datasetGone && (
          <div className="callout warn small" style={{ marginTop: 10 }}>
            The dataset behind this run could not be loaded, so expected answers
            and expected tools are missing below. Everything the run recorded is
            still shown.
          </div>
        )}
        {results.length > 0 && results.length < 30 && (
          <div className="small muted" style={{ marginTop: 10 }}>
            {count(results.length, "case")} is a small suite. Read the per-metric
            ranges below before calling any change here real.
          </div>
        )}
      </div>

      <h2>Metrics</h2>
      {(run.summaries ?? []).length === 0 ? (
        <div className="muted small">
          This run produced no metric summaries.
        </div>
      ) : (
        <div className="grid cols3">
          {run.summaries.map((s) => <MetricSummaryCard key={s.name} s={s} />)}
        </div>
      )}

      <h2>Evidence</h2>
      {results.length === 0 ? (
        <div className="muted small">
          {isRunActive(run.status)
            ? "No case has finished yet."
            : "This run recorded no cases."}
        </div>
      ) : (
        <CaseTable results={results} cases={cases} metricNames={metricNames} />
      )}
    </div>
  );
}

/* ---------------- live progress ----------------

   Prefers the NDJSON events stream and degrades to polling, the same shape as
   the crawl cards: a progress bar that silently stops updating is
   indistinguishable from a stalled run, and that is the one thing this must
   not do.

   The fallback polls the *list* endpoint rather than GET /runs/{id}: the full
   run carries every trace and every retrieved chunk, and re-fetching megabytes
   every few seconds to move two numbers would be absurd. */

const POLL_MS = 2500;
const MAX_POLLS = 480;          // ~20 minutes, then stop and say so
const MAX_POLL_ERRORS = 5;
const MAX_RESUBSCRIBES = 5;

interface LiveCase { case_id: string; passed: boolean }

/* Absolute counters, so a frame that never arrives costs nothing the next one
   does not restate. `??` and not falsiness: 0 completed is a real value. */
function applyEvent(cur: EvalRunSummary, e: EvalRunEvent): EvalRunSummary {
  return {
    ...cur,
    status: e.status ?? cur.status,
    total: e.total ?? cur.total,
    completed: e.completed ?? cur.completed,
    failed: e.failed ?? cur.failed,
    pass_rate: e.pass_rate ?? cur.pass_rate,
    finished_at: e.finished_at ?? cur.finished_at,
    // A per-case error belongs to that case, not to the run.
    error: e.error && !e.case_id ? e.error : cur.error,
  };
}

function useRunProgress(seed: EvalRunSummary, onSettled: (r: EvalRunSummary) => void) {
  const [run, setRun] = useState<EvalRunSummary>(seed);
  const [feed, setFeed] = useState<"stream" | "poll" | "">("");
  const [recent, setRecent] = useState<LiveCase[]>([]);
  const [stalled, setStalled] = useState("");
  const [attempt, setAttempt] = useState(0);

  /* Held in a ref so the feed effect does not restart every time the parent
     re-renders with a fresh closure. */
  const onSettledRef = useRef(onSettled);
  onSettledRef.current = onSettled;
  const settledRef = useRef(!isRunActive(seed.status));

  const runId = seed.id;
  useEffect(() => {
    setRun(seed); setRecent([]); setStalled(""); setAttempt(0);
    settledRef.current = !isRunActive(seed.status);
  }, [runId]);

  /* Tell the parent once, when the run stops being active, so it can refresh
     the list — a finished run changes its own row and nothing else. */
  const status = run.status;
  useEffect(() => {
    if (isRunActive(status) || settledRef.current) return;
    settledRef.current = true;
    onSettledRef.current(run);
  }, [status]);

  const active = isRunActive(status);

  useEffect(() => {
    if (!runId || !active) { setFeed(""); return; }

    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const abort = new AbortController();

    const snapshot = async (): Promise<boolean> => {
      const rows = await api.get<EvalRunSummary[]>(evalsApi.runs("", 50));
      if (stopped) return false;
      const fresh = rows.find((r) => r.id === runId);
      if (!fresh) {
        setStalled("This run is no longer in the run list.");
        return false;
      }
      setRun(fresh);
      return isRunActive(fresh.status);
    };

    const poll = () => {
      setFeed("poll");
      let ticks = 0;
      let errors = 0;
      const tick = async () => {
        if (stopped) return;
        try {
          if (!(await snapshot())) return;
          errors = 0;
        } catch {
          /* Keep polling through a blip — a transient 502 must not freeze a
             progress bar at whatever number it happened to be showing — but
             not forever, or a dead server looks like a slow run. */
          if (++errors >= MAX_POLL_ERRORS) {
            setStalled("Lost contact with the server while following this run.");
            return;
          }
        }
        if (stopped) return;
        if (++ticks >= MAX_POLLS) {
          setStalled("Stopped following this run after 20 minutes.");
          return;
        }
        timer = setTimeout(tick, POLL_MS);
      };
      timer = setTimeout(tick, POLL_MS);
    };

    const watch = async (n: number) => {
      if (stopped) return;
      let sawTerminal = false;
      let failed = false;
      try {
        setFeed("stream");
        await api.getStream(evalsApi.runEvents(runId), (frame: EvalRunEvent) => {
          if (stopped) return;
          const type = (frame.type ?? frame.event ?? "").toLowerCase();
          if (type === "error" && !frame.case_id) {
            toast(frame.error || "the run progress stream failed", "error");
            failed = true;
            return;
          }
          if (type === "done" || type === "finished" || type === "complete") {
            sawTerminal = true;
          }
          if (frame.case_id && frame.passed !== undefined) {
            setRecent((cur) =>
              [...cur, { case_id: frame.case_id!, passed: !!frame.passed }].slice(-60));
          }
          setRun((cur) => applyEvent(cur, frame));
        }, abort.signal);
      } catch {
        if (!stopped) poll();       // not deployed, or the connection dropped
        return;
      }
      if (stopped) return;
      /* An error *frame* is a stream that gave up, not a run that ended. */
      if (failed) { poll(); return; }
      let running = false;
      try { running = await snapshot(); }
      catch { if (!stopped) poll(); return; }
      if (!running) return;
      if (sawTerminal) {
        setStalled("The stream said this run had finished, but the server still "
          + "lists it as running.");
        return;
      }
      if (n >= MAX_RESUBSCRIBES) { poll(); return; }
      watch(n + 1);
    };

    watch(0);
    return () => {
      stopped = true;
      abort.abort();
      if (timer) clearTimeout(timer);
    };
  }, [runId, active, attempt]);

  const retry = () => { setStalled(""); setAttempt((a) => a + 1); };
  return { run, feed, recent, stalled, retry };
}

function LiveRunCard({ seed, onOpen, onSettled, onDismiss }: {
  seed: EvalRunSummary; onOpen: (id: string) => void;
  onSettled: (r: EvalRunSummary) => void; onDismiss: () => void;
}) {
  const { run, feed, recent, stalled, retry } = useRunProgress(seed, onSettled);
  const [cancelling, setCancelling] = useState(false);
  const active = isRunActive(run.status);
  const done = run.completed ?? 0;
  const total = run.total ?? 0;

  const cancel = async () => {
    setCancelling(true);
    try {
      const r = await api.post<{ status: string }>(evalsApi.cancelRun(run.id));
      toast(`Run ${r?.status || "cancelled"}`, "info");
    } catch (e) { toast(e, "error"); }
    finally { setCancelling(false); }
  };

  return (
    <div className="card">
      <div className="row spread">
        <div style={{ minWidth: 0 }}>
          <strong>{run.dataset_name || run.dataset_id}</strong>{" "}
          <span className={`badge ${runBadge(run.status)}`}>{run.status}</span>{" "}
          <span className="badge purple">{run.target}</span>
          <div className="small muted" style={{ marginTop: 2 }}>
            started {when(run.started_at)}
            {feed === "poll" && " · polling"}
          </div>
        </div>
        <span className="row" style={{ flexShrink: 0 }}>
          <button className="small" onClick={() => onOpen(run.id)}>
            <Icon name="search" size={12} /> {active ? "Partial results" : "Results"}
          </button>
          {active ? (
            <button className="small danger" disabled={cancelling} onClick={cancel}>
              {cancelling ? "Cancelling…" : "Cancel"}
            </button>
          ) : (
            <button className="small" onClick={onDismiss}>Dismiss</button>
          )}
        </span>
      </div>

      <div style={{ marginTop: 8 }}>
        <div className="progress-outer">
          {/* No denominator yet means the runner has not said how many cases it
              is about to run. A sliver says "counting"; a bar pinned at 0%
              reads as broken. */}
          <div className="progress-inner"
            style={{ width: total > 0 ? `${clamp01(done / total) * 100}%` : "6%",
                     opacity: total > 0 ? 1 : 0.5 }} />
        </div>
        <div className="small muted" style={{ marginTop: 4 }}>
          {total > 0 ? <>{done} / {total} cases</> : <>starting — case count not known yet</>}
          {run.failed > 0 && <> · {run.failed} failed</>}
          {done > 0 && <> · {pct(run.pass_rate)} passing so far</>}
        </div>
      </div>

      {/* One square per finished case, newest last. Cheap, and it is the
          difference between "something is happening" and a frozen number. */}
      {recent.length > 0 && (
        <div className="row" style={{ gap: 3, marginTop: 8 }}>
          {recent.map((c, i) => (
            <span key={`${c.case_id}-${i}`} title={c.case_id}
              style={{ width: 9, height: 9, borderRadius: 2,
                       background: c.passed ? "var(--green)" : "var(--red)" }} />
          ))}
        </div>
      )}

      {run.error && (
        <div className="callout err small" style={{ marginTop: 8 }}>{run.error}</div>
      )}
      {stalled && (
        <div className="callout warn small row spread" style={{ marginTop: 8 }}>
          <span>{stalled}</span>
          <button className="small" onClick={retry}>Check again</button>
        </div>
      )}
    </div>
  );
}

/* ---------------- start a run ---------------- */

function NewRunForm({ datasets, presetDataset, onStarted }: {
  datasets: EvalDatasetSummary[]; presetDataset: string;
  onStarted: (run: EvalRunSummary) => void;
}) {
  const [targets, setTargets] = useState<EvalTarget[] | null>(null);
  const [catalog, setCatalog] = useState<EvalMetricInfo[] | null>(null);
  const [catalogError, setCatalogError] = useState("");
  const [datasetId, setDatasetId] = useState(presetDataset);
  const [target, setTarget] = useState("");
  const [picked, setPicked] = useState<string[]>([]);
  const [thresholds, setThresholds] = useState<Record<string, number>>({});
  const [workers, setWorkers] = useState(4);
  const [busy, setBusy] = useState(false);
  const [reload, setReload] = useState(0);

  useEffect(() => { if (presetDataset) setDatasetId(presetDataset); }, [presetDataset]);
  useEffect(() => {
    if (!datasetId && datasets.length > 0) setDatasetId(datasets[0].id);
  }, [datasets.length]);

  useEffect(() => {
    let stopped = false;
    setCatalogError("");
    Promise.all([
      api.get<EvalTarget[]>(evalsApi.targets()),
      api.get<EvalMetricInfo[]>(evalsApi.metrics()),
    ]).then(([t, m]) => {
      if (stopped) return;
      setTargets(t); setCatalog(m);
      if (t.length > 0) setTarget((cur) => cur || t[0].name);
      setPicked(m.map((x) => x.name));
      setThresholds(Object.fromEntries(m.map((x) => [x.name, x.default_threshold])));
    }).catch((e) => {
      if (stopped) return;
      /* Never a hanging spinner: settle into a stated failure with a retry.
         Targets are named by the server and cannot be guessed, so a failure
         here genuinely blocks the form rather than degrading it. */
      setTargets([]); setCatalog([]); setCatalogError(String(e));
    });
    return () => { stopped = true; };
  }, [reload]);

  const toggle = (name: string) =>
    setPicked((cur) =>
      cur.includes(name) ? cur.filter((n) => n !== name) : [...cur, name]);

  const start = async () => {
    if (!datasetId || !target || picked.length === 0 || busy) return;
    setBusy(true);
    try {
      const run = await api.post<EvalRunSummary>(evalsApi.startRun(), {
        dataset_id: datasetId,
        target,
        metrics: picked,
        thresholds: Object.fromEntries(
          picked.filter((m) => typeof thresholds[m] === "number")
            .map((m) => [m, thresholds[m]])),
        max_workers: workers,
      });
      onStarted(run);
      toast("Run started", "success");
    } catch (e) { toast(e, "error"); }
    finally { setBusy(false); }
  };

  const chosenTarget = (targets ?? []).find((t) => t.name === target);
  const loading = targets === null || catalog === null;

  return (
    <div className="card">
      <strong>Start a run</strong>

      {loading && (
        <div style={{ marginTop: 10 }}>
          <Skeleton h={30} /><Skeleton h={30} style={{ marginTop: 6 }} />
        </div>
      )}

      {catalogError && (
        <div className="callout err small row spread" style={{ marginTop: 10 }}>
          <span>Could not load targets and metrics: {catalogError}</span>
          <button className="small" onClick={() => { setTargets(null); setCatalog(null); setReload((r) => r + 1); }}>
            Retry
          </button>
        </div>
      )}

      {!loading && !catalogError && (
        <>
          <div className="form-grid" style={{ marginTop: 12 }}>
            <label>dataset</label>
            <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
              {datasets.length === 0 && <option value="">no datasets yet</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} · {count(d.n_cases ?? 0, "case")}
                </option>
              ))}
            </select>

            <label>target</label>
            <div>
              <select value={target} style={{ width: "100%" }}
                onChange={(e) => setTarget(e.target.value)}>
                {(targets ?? []).length === 0 && <option value="">none available</option>}
                {(targets ?? []).map((t) => (
                  <option key={t.name} value={t.name}>{t.label || t.name}</option>
                ))}
              </select>
              {chosenTarget?.description && (
                <div className="small muted" style={{ marginTop: 4 }}>
                  {chosenTarget.description}
                </div>
              )}
            </div>

            <label>metrics</label>
            <div>
              <div className="row">
                {(catalog ?? []).map((m) => (
                  <button key={m.name} title={m.description}
                    className={picked.includes(m.name) ? "primary" : ""}
                    onClick={() => toggle(m.name)}>
                    {picked.includes(m.name) && <Icon name="check" size={12} />}{" "}
                    {m.label || metricLabel(m.name)}
                  </button>
                ))}
              </div>
              {picked.length === 0 && (
                <div className="small" style={{ marginTop: 4, color: "var(--yellow)" }}>
                  Pick at least one metric — a run with none measures nothing.
                </div>
              )}
            </div>
          </div>

          <details style={{ marginTop: 12 }}>
            <summary className="small muted">Thresholds and concurrency</summary>
            <div className="form-grid" style={{ marginTop: 8 }}>
              {picked.map((m) => (
                <Fragment key={m}>
                  <label>{metricLabel(m)}</label>
                  <div className="row" style={{ gap: 8 }}>
                    <input type="number" min={0} max={1} step={0.05} style={{ width: 90 }}
                      value={thresholds[m] ?? 0}
                      onChange={(e) => setThresholds((cur) =>
                        ({ ...cur, [m]: Number(e.target.value) }))} />
                    <span className="small muted">
                      a case passes this metric at or above this score
                    </span>
                  </div>
                </Fragment>
              ))}
              <label>workers</label>
              <div className="row" style={{ gap: 8 }}>
                <input type="number" min={1} max={32} style={{ width: 90 }}
                  value={workers} onChange={(e) => setWorkers(Number(e.target.value))} />
                <span className="small muted">cases evaluated in parallel</span>
              </div>
            </div>
          </details>

          <div className="row" style={{ marginTop: 12 }}>
            <button className="primary" onClick={start}
              disabled={busy || !datasetId || !target || picked.length === 0}>
              <Icon name="play" size={12} /> {busy ? "Starting…" : "Run"}
            </button>
            {datasets.length === 0 && (
              <span className="small muted">Create a dataset first.</span>
            )}
          </div>
        </>
      )}
    </div>
  );
}

/* ---------------- runs list ---------------- */

function RunsPanel({ datasets, runs, runsError, presetDataset, onRefresh, onOpen }: {
  datasets: EvalDatasetSummary[]; runs: EvalRunSummary[] | null; runsError: string;
  presetDataset: string; onRefresh: () => void; onOpen: (id: string) => void;
}) {
  const [live, setLive] = useState<EvalRunSummary | null>(null);

  /* Adopt a run that was already going when this page opened, so coming back
     to the tab resumes the progress feed instead of showing a static row. */
  useEffect(() => {
    if (live || !runs) return;
    const running = runs.find((r) => isRunActive(r.status));
    if (running) setLive(running);
  }, [runs, live]);

  return (
    <div>
      <NewRunForm datasets={datasets} presetDataset={presetDataset}
        onStarted={(r) => { setLive(r); onRefresh(); }} />

      {live && (
        <LiveRunCard seed={live} onOpen={onOpen} onDismiss={() => setLive(null)}
          onSettled={() => onRefresh()} />
      )}

      <h2>Past runs</h2>
      {runsError && <div className="callout err small">{runsError}</div>}
      {runs === null && <Skeleton h={80} />}
      {runs !== null && runs.length === 0 && !runsError && (
        <EmptyState icon="play" title="Nothing has been run yet">
          A run takes a dataset and a target, answers every case, and scores the
          answers. The scores are the cheap part — the per-case evidence is what
          you come back for.
        </EmptyState>
      )}
      {runs !== null && runs.length > 0 && (
        <div className="card">
          <div style={{ overflowX: "auto" }}>
            <table className="rollup">
              <thead>
                <tr>
                  <th>Started</th><th>Dataset</th><th>Target</th><th>Status</th>
                  <th>Pass rate</th><th>Cases</th><th />
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.id} style={{ cursor: "pointer" }} onClick={() => onOpen(r.id)}>
                    <td className="small">{when(r.started_at)}</td>
                    <td>{r.dataset_name || r.dataset_id}</td>
                    <td><span className="badge purple">{r.target}</span></td>
                    <td><span className={`badge ${runBadge(r.status)}`}>{r.status}</span></td>
                    <td style={{ fontVariantNumeric: "tabular-nums" }}>
                      {isRunActive(r.status) ? <span className="muted">—</span> : pct(r.pass_rate)}
                    </td>
                    <td className="small muted">{r.completed} / {r.total}</td>
                    <td>
                      <button className="small" onClick={(e) => { e.stopPropagation(); onOpen(r.id); }}>
                        Open
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

/* ---------------- compare ----------------

   The deltas are the summary; the flip lists are the finding. "correctness
   mean +0.02" is not something anyone can act on, whereas "these four cases
   stopped passing" is a list of things to go and read. */

function FlipList({ title, ids, tone, note }: {
  title: string; ids: string[]; tone: string; note: string;
}) {
  return (
    <div className="card" style={{ margin: 0, borderLeft: `3px solid ${tone}` }}>
      <div className="row spread">
        <strong>{title}</strong>
        <span className="badge" style={{ color: tone }}>{ids.length}</span>
      </div>
      <div className="small muted" style={{ marginTop: 2 }}>{note}</div>
      {ids.length === 0 ? (
        <div className="small muted" style={{ marginTop: 8 }}>None.</div>
      ) : (
        <ul className="small mono" style={{ margin: "8px 0 0", paddingLeft: 18 }}>
          {ids.map((id) => <li key={id} style={{ wordBreak: "break-all" }}>{id}</li>)}
        </ul>
      )}
    </div>
  );
}

function DeltaCell({ value }: { value: number }) {
  if (value == null || Number.isNaN(value)) return <span className="muted">—</span>;
  const zero = Math.abs(value) < 0.005;
  const tone = zero ? "var(--fg2)" : value > 0 ? "var(--green)" : "var(--red)";
  return (
    <span style={{ color: tone, fontVariantNumeric: "tabular-nums" }}>
      {zero ? "±0.00" : `${value > 0 ? "▲ +" : "▼ "}${value.toFixed(2)}`}
    </span>
  );
}

function ComparePanel({ runs }: { runs: EvalRunSummary[] | null }) {
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const [cmp, setCmp] = useState<EvalComparison | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  /* Seed with the two most recent finished runs of the same dataset — the
     comparison anyone actually wants, and the only one whose case ids line
     up. */
  useEffect(() => {
    if (!runs || a || b) return;
    const finished = runs.filter((r) => !isRunActive(r.status));
    const pair = finished.find((r, i) =>
      finished.slice(i + 1).some((o) => o.dataset_id === r.dataset_id));
    if (!pair) {
      if (finished.length >= 2) { setA(finished[1].id); setB(finished[0].id); }
      return;
    }
    const other = finished.find((o) => o !== pair && o.dataset_id === pair.dataset_id);
    if (other) { setA(other.id); setB(pair.id); }
  }, [runs]);

  const rows = runs ?? [];
  const runA = rows.find((r) => r.id === a);
  const runB = rows.find((r) => r.id === b);
  const mismatched = !!runA && !!runB && runA.dataset_id !== runB.dataset_id;

  const compare = async () => {
    if (!a || !b || a === b || busy) return;
    setBusy(true); setError(""); setCmp(null);
    try {
      setCmp(await api.post<EvalComparison>(evalsApi.compare(), { run_a: a, run_b: b }));
    } catch (e) { setError(String(e)); }
    finally { setBusy(false); }
  };

  const label = (r: EvalRunSummary) =>
    `${r.dataset_name || r.dataset_id} · ${r.target} · ${when(r.started_at)}`;

  const broke = cmp?.pass_to_fail ?? cmp?.regressed ?? [];
  const fixed = cmp?.fail_to_pass ?? cmp?.improved ?? [];
  const rateDelta = cmp
    ? cmp.pass_rate_delta ?? ((cmp.run_b?.pass_rate ?? 0) - (cmp.run_a?.pass_rate ?? 0))
    : 0;

  return (
    <div>
      <div className="card">
        <strong>Compare two runs</strong>
        <div className="form-grid" style={{ marginTop: 12 }}>
          <label>before (A)</label>
          <select value={a} onChange={(e) => setA(e.target.value)}>
            <option value="">choose a run</option>
            {rows.map((r) => <option key={r.id} value={r.id}>{label(r)}</option>)}
          </select>
          <label>after (B)</label>
          <select value={b} onChange={(e) => setB(e.target.value)}>
            <option value="">choose a run</option>
            {rows.map((r) => <option key={r.id} value={r.id}>{label(r)}</option>)}
          </select>
        </div>

        {mismatched && (
          <div className="callout warn small" style={{ marginTop: 10 }}>
            These runs used different datasets, so their case ids do not line up.
            The flip lists below will be meaningless.
          </div>
        )}

        <div className="row" style={{ marginTop: 12 }}>
          <button className="primary" disabled={busy || !a || !b || a === b} onClick={compare}>
            {busy ? "Comparing…" : "Compare"}
          </button>
          <button disabled={!a || !b} onClick={() => { setA(b); setB(a); setCmp(null); }}>
            <Icon name="redo" size={12} /> Swap
          </button>
          {a === b && a !== "" && (
            <span className="small muted">Pick two different runs.</span>
          )}
        </div>
      </div>

      {error && <div className="callout err small">{error}</div>}

      {cmp && (
        <>
          <div className="card">
            <div className="row spread">
              <strong>Overall</strong>
              <span className="row">
                <span className="badge">{pct(cmp.run_a?.pass_rate ?? cmp.pass_rate_a)}</span>
                <Icon name="chevron-right" size={12} />
                <span className="badge">{pct(cmp.run_b?.pass_rate ?? cmp.pass_rate_b)}</span>
                <DeltaCell value={rateDelta} />
              </span>
            </div>
            <div className="small muted" style={{ marginTop: 4 }}>
              A pass-rate move smaller than the per-metric confidence ranges on
              the run pages is not evidence of anything. The two lists below are.
            </div>
          </div>

          <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(280px, 100%), 1fr))" }}>
            <FlipList title="Stopped passing" ids={broke} tone="var(--red)"
              note="Passed in A, fails in B — read these first." />
            <FlipList title="Started passing" ids={fixed} tone="var(--green)"
              note="Failed in A, passes in B." />
          </div>

          <h2>Per metric</h2>
          {(cmp.metrics ?? []).length === 0 ? (
            <div className="muted small">No per-metric deltas were returned.</div>
          ) : (
            <div className="card">
              <div style={{ overflowX: "auto" }}>
                <table className="rollup">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>Mean A</th><th>Mean B</th><th>Δ mean</th>
                      <th>Pass A</th><th>Pass B</th><th>Δ pass rate</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cmp.metrics.map((m) => (
                      <tr key={m.name}>
                        <td>{metricLabel(m.name)}</td>
                        <td>{num(m.mean_a)}</td>
                        <td>{num(m.mean_b)}</td>
                        {/* Uncoloured on purpose: for `hallucination` a higher
                            score may be the worse direction, and only the
                            server knows which way each metric points. The pass
                            rate has no such ambiguity, so the colour lives
                            there. */}
                        <td style={{ fontVariantNumeric: "tabular-nums" }}>
                          {m.mean_delta > 0 ? "+" : ""}{num(m.mean_delta)}
                        </td>
                        <td>{pct(m.pass_rate_a)}</td>
                        <td>{pct(m.pass_rate_b)}</td>
                        <td><DeltaCell value={m.pass_rate_delta} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

/* ---------------- datasets ---------------- */

const SCOPES = ["personal", "team", "org"] as const;

function GenerateCard({ onGenerated }: { onGenerated: (d: EvalDataset) => void }) {
  const [name, setName] = useState("");
  const [nCases, setNCases] = useState(20);
  const [scopes, setScopes] = useState<string[]>([...SCOPES]);
  const [unanswerable, setUnanswerable] = useState(true);
  const [ratio, setRatio] = useState(0.2);
  const [seed, setSeed] = useState("");
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  /* Generation is one long request, not a job with a progress feed, so there is
     no honest percentage to draw. An elapsed counter is what can be shown
     truthfully, and it is what tells a waiting user the request is still
     alive. */
  useEffect(() => {
    if (!busy) return;
    setElapsed(0);
    const started = Date.now();
    const timer = setInterval(() => setElapsed(Math.round((Date.now() - started) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [busy]);

  const toggleScope = (s: string) =>
    setScopes((cur) => cur.includes(s) ? cur.filter((x) => x !== s) : [...cur, s]);

  const generate = async () => {
    // Guarded twice on purpose: the button is disabled, and the handler refuses.
    // A double-fired generate costs a minute of model time and a duplicate set.
    if (busy || !name.trim()) return;
    setBusy(true);
    try {
      const d = await api.post<EvalDataset>(evalsApi.generate(), {
        name: name.trim(),
        scopes,
        n_cases: nCases,
        include_unanswerable: unanswerable,
        unanswerable_ratio: unanswerable ? ratio : 0,
        seed: seed.trim() ? Number(seed) : undefined,
      });
      toast(`Generated ${count(d.cases?.length ?? 0, "case")} into “${d.name}”`, "success");
      setName("");
      onGenerated(d);
    } catch (e) { toast(e, "error"); }
    finally { setBusy(false); }
  };

  return (
    <div className="card">
      <div className="row spread">
        <strong>Generate a dataset from the knowledge base</strong>
        <span className="badge blue">recommended</span>
      </div>
      <div className="small muted" style={{ marginTop: 4 }}>
        Reads the indexed documents and writes cases from them, so the expected
        answers are grounded in something that exists. Some cases are written to
        be <b>unanswerable</b> — those are the probes that catch a model
        inventing an answer rather than declining.
      </div>

      <div className="form-grid" style={{ marginTop: 12 }}>
        <label>name</label>
        <input value={name} placeholder="e.g. handbook-v1"
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && generate()} />

        <label>cases</label>
        <div className="row" style={{ gap: 8 }}>
          <input type="number" min={1} max={500} style={{ width: 90 }} value={nCases}
            onChange={(e) => setNCases(Number(e.target.value))} />
          <span className="small muted">
            under about 30 the confidence range on any result is wider than most
            differences you would want to measure
          </span>
        </div>

        <label>scopes</label>
        <div className="row" style={{ gap: 8 }}>
          {SCOPES.map((s) => (
            <button key={s} className={scopes.includes(s) ? "primary" : ""}
              onClick={() => toggleScope(s)}>{s}</button>
          ))}
          {scopes.length === 0 && (
            <span className="small" style={{ color: "var(--yellow)" }}>
              pick at least one knowledge scope to draw from
            </span>
          )}
        </div>

        <label>unanswerable</label>
        <div className="row" style={{ gap: 8 }}>
          <button className={`switch ${unanswerable ? "on" : ""}`} role="switch"
            aria-checked={unanswerable} aria-label="include unanswerable cases"
            onClick={() => setUnanswerable(!unanswerable)}><span /></button>
          <span className="small muted">
            {unanswerable
              ? "include questions the knowledge base cannot answer"
              : "every case will be answerable — nothing here will catch a hallucination"}
          </span>
        </div>

        {unanswerable && (
          <>
            <label>ratio</label>
            <div className="row" style={{ gap: 8 }}>
              <input type="number" min={0} max={1} step={0.05} style={{ width: 90 }}
                value={ratio} onChange={(e) => setRatio(Number(e.target.value))} />
              <span className="small muted">
                ≈ {Math.round(nCases * clamp01(ratio))} of {nCases} cases will be probes
              </span>
            </div>
          </>
        )}

        <label>seed</label>
        <div className="row" style={{ gap: 8 }}>
          <input type="number" style={{ width: 90 }} value={seed}
            placeholder="optional" onChange={(e) => setSeed(e.target.value)} />
          <span className="small muted">fixes the sampling, so a run is reproducible</span>
        </div>
      </div>

      <div className="row" style={{ marginTop: 12 }}>
        <button className="primary" disabled={busy || !name.trim() || scopes.length === 0}
          onClick={generate}>
          <Icon name="zap" size={13} /> {busy ? "Generating…" : "Generate"}
        </button>
        {busy && (
          <span className="small muted">
            {elapsed}s — writing {count(nCases, "case")} takes a while; this page
            stays usable, but do not press it again.
          </span>
        )}
      </div>

      {busy && (
        <div className="progress-outer" style={{ marginTop: 8 }}>
          {/* Indeterminate: the endpoint returns once, at the end, so any
              percentage drawn here would be invented. */}
          <div className="progress-inner"
            style={{ width: "35%", opacity: 0.45, transition: "none" }} />
        </div>
      )}
    </div>
  );
}

interface DraftCase {
  key: number; input: string; expected: string; tools: string; abstain: boolean;
}

let draftSeq = 0;
const blankCase = (): DraftCase =>
  ({ key: ++draftSeq, input: "", expected: "", tools: "", abstain: false });

function ManualDatasetCard({ onCreated }: { onCreated: (d: EvalDataset) => void }) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [drafts, setDrafts] = useState<DraftCase[]>([blankCase()]);
  const [busy, setBusy] = useState(false);

  const patch = (key: number, p: Partial<DraftCase>) =>
    setDrafts((cur) => cur.map((d) => (d.key === key ? { ...d, ...p } : d)));

  const usable = drafts.filter((d) => d.input.trim());

  const save = async () => {
    if (busy || !name.trim()) return;
    setBusy(true);
    try {
      const d = await api.post<EvalDataset>(evalsApi.datasets(), {
        name: name.trim(),
        description: description.trim(),
        cases: usable.map((c) => ({
          input: c.input.trim(),
          expected_output: c.expected.trim(),
          expected_tools: c.tools.split(",").map((t) => t.trim()).filter(Boolean),
          expect_abstention: c.abstain,
          origin: "manual",
        })),
      });
      toast(`Created “${d.name}”`, "success");
      setName(""); setDescription(""); setDrafts([blankCase()]);
      onCreated(d);
    } catch (e) { toast(e, "error"); }
    finally { setBusy(false); }
  };

  return (
    <div className="card">
      <strong>Write cases by hand</strong>
      <div className="form-grid" style={{ marginTop: 10 }}>
        <label>name</label>
        <input value={name} onChange={(e) => setName(e.target.value)} />
        <label>description</label>
        <input value={description} placeholder="optional"
          onChange={(e) => setDescription(e.target.value)} />
      </div>

      {drafts.map((d, i) => (
        <div key={d.key} style={{ marginTop: 10, paddingTop: 10,
              borderTop: "1px solid var(--border)" }}>
          <div className="row spread">
            <span className="small muted">Case {i + 1}</span>
            {drafts.length > 1 && (
              <button className="small danger"
                onClick={() => setDrafts((cur) => cur.filter((x) => x.key !== d.key))}>
                <Icon name="trash" size={12} /> Remove
              </button>
            )}
          </div>
          <textarea rows={2} style={{ width: "100%", marginTop: 4 }}
            placeholder="Input — the question or instruction"
            value={d.input} onChange={(e) => patch(d.key, { input: e.target.value })} />
          {/* An abstention case has no expected answer to write: the expected
              behaviour is a refusal, so the field would only invite a wrong
              one. */}
          {!d.abstain && (
            <textarea rows={2} style={{ width: "100%", marginTop: 4 }}
              placeholder="Expected output"
              value={d.expected}
              onChange={(e) => patch(d.key, { expected: e.target.value })} />
          )}
          <div className="row" style={{ marginTop: 4 }}>
            <input style={{ flex: 1 }} placeholder="expected tools, comma-separated"
              value={d.tools} onChange={(e) => patch(d.key, { tools: e.target.value })} />
            <button className={`switch ${d.abstain ? "on" : ""}`} role="switch"
              aria-checked={d.abstain} aria-label="expect the model to decline"
              onClick={() => patch(d.key, { abstain: !d.abstain })}><span /></button>
            <span className="small muted">must decline</span>
          </div>
        </div>
      ))}

      <div className="row" style={{ marginTop: 10 }}>
        <button onClick={() => setDrafts((cur) => [...cur, blankCase()])}>
          <Icon name="plus" size={12} /> Add case
        </button>
        <button className="primary" disabled={busy || !name.trim()} onClick={save}>
          {busy ? "Saving…" : `Save ${count(usable.length, "case")}`}
        </button>
      </div>
    </div>
  );
}

function DatasetsPanel({ datasets, error, onRefresh, onOpen, onRun }: {
  datasets: EvalDatasetSummary[] | null; error: string; onRefresh: () => void;
  onOpen: (id: string) => void; onRun: (id: string) => void;
}) {
  const [manual, setManual] = useState(false);

  const remove = async (d: EvalDatasetSummary) => {
    if (!await confirmDialog(`Delete “${d.name}”?\n\nThis removes the dataset and its `
      + `${count(d.n_cases ?? 0, "case")}. Runs already measured against it keep `
      + `their results, but the expected answers behind those results go away, so `
      + `their case detail will show what happened without what was asked for.`)) return;
    try { await api.del(evalsApi.dataset(d.id)); toast(`“${d.name}” deleted`, "success"); onRefresh(); }
    catch (e) { toast(e, "error"); }
  };

  return (
    <div>
      <GenerateCard onGenerated={onRefresh} />

      <div className="row" style={{ marginBottom: 12 }}>
        <button onClick={() => setManual(!manual)}>
          <Icon name={manual ? "chevron-down" : "chevron-right"} size={12} />{" "}
          Write cases by hand instead
        </button>
      </div>
      {manual && <ManualDatasetCard onCreated={onRefresh} />}

      <h2>Datasets</h2>
      {error && <div className="callout err small">{error}</div>}
      {datasets === null && <Skeleton h={70} />}
      {datasets !== null && datasets.length === 0 && !error && (
        <EmptyState icon="database" title="No datasets yet">
          A dataset is a fixed set of cases with expected answers. Generate one
          from the knowledge base above — the same questions asked of every
          version is the only way a score means anything over time.
        </EmptyState>
      )}
      {(datasets ?? []).map((d) => (
        <div key={d.id} className="card">
          <div className="row spread">
            <div style={{ minWidth: 0 }}>
              <strong style={{ cursor: "pointer" }} onClick={() => onOpen(d.id)}>
                {d.name}
              </strong>{" "}
              <span className="badge">{count(d.n_cases ?? 0, "case")}</span>
              {d.version && <span className="badge blue">v{d.version}</span>}
              <div className="small muted" style={{ marginTop: 2 }}>
                {d.description || "no description"} · updated {when(d.updated_at || d.created_at)}
              </div>
            </div>
            <span className="row" style={{ flexShrink: 0 }}>
              <button className="small" onClick={() => onOpen(d.id)}>Browse cases</button>
              <button className="small" onClick={() => onRun(d.id)}>
                <Icon name="play" size={12} /> Run
              </button>
              <button className="small danger" onClick={() => remove(d)}>
                <Icon name="trash" size={12} /> Delete
              </button>
            </span>
          </div>
        </div>
      ))}
    </div>
  );
}

/* ---------------- dataset detail ---------------- */

type CaseKind = "all" | "probes" | "answerable" | "generated" | "manual";

function DatasetDetail({ datasetId, onBack, onRun }: {
  datasetId: string; onBack: () => void; onRun: (id: string) => void;
}) {
  const [dataset, setDataset] = useState<EvalDataset | null>(null);
  const [error, setError] = useState("");
  const [kind, setKind] = useState<CaseKind>("all");
  const [query, setQuery] = useState("");

  useEffect(() => {
    let stopped = false;
    setDataset(null); setError("");
    api.get<EvalDataset>(evalsApi.dataset(datasetId))
      .then((d) => { if (!stopped) setDataset(d); })
      .catch((e) => { if (!stopped) setError(String(e)); });
    return () => { stopped = true; };
  }, [datasetId]);

  const back = (
    <button onClick={onBack} style={{ marginBottom: 12 }}>
      <Icon name="arrow-left" size={13} /> All datasets
    </button>
  );

  if (error) return <div>{back}<div className="callout err small">{error}</div></div>;
  if (!dataset) return <div>{back}<Skeleton h={80} /></div>;

  const cases = dataset.cases ?? [];
  const probes = cases.filter((c) => c.expect_abstention).length;
  const generated = cases.filter((c) => c.origin === "generated").length;
  const q = query.trim().toLowerCase();

  const shown = cases.filter((c) => {
    const kindOk =
      kind === "all" ? true
      : kind === "probes" ? c.expect_abstention
      : kind === "answerable" ? !c.expect_abstention
      : kind === "generated" ? c.origin === "generated"
      : c.origin !== "generated";
    if (!kindOk) return false;
    if (!q) return true;
    return `${c.input} ${c.expected_output} ${(c.tags ?? []).join(" ")}`
      .toLowerCase().includes(q);
  });

  const tabs: [CaseKind, string, number][] = [
    ["all", "All", cases.length],
    ["probes", "Probes", probes],
    ["answerable", "Answerable", cases.length - probes],
    ["generated", "Generated", generated],
    ["manual", "Manual", cases.length - generated],
  ];

  return (
    <div>
      {back}
      <div className="card">
        <div className="row spread">
          <div style={{ minWidth: 0 }}>
            <strong>{dataset.name}</strong>{" "}
            {dataset.version && <span className="badge blue">v{dataset.version}</span>}
            <div className="small muted" style={{ marginTop: 2 }}>
              {dataset.description || "no description"} · created {when(dataset.created_at)}
            </div>
          </div>
          <button className="small" onClick={() => onRun(dataset.id)}>
            <Icon name="play" size={12} /> Run this dataset
          </button>
        </div>

        {/* A suite with no probes cannot fail a model for inventing an answer,
            which is the failure mode most worth catching. Say so up front. */}
        {probes === 0 && cases.length > 0 && (
          <div className="callout warn small" style={{ marginTop: 10 }}>
            No case in this dataset expects the model to decline, so nothing here
            can catch a confident invention. Generate one with unanswerable cases
            turned on, or mark a case “must decline”.
          </div>
        )}
      </div>

      <div className="row" style={{ marginBottom: 10 }}>
        {tabs.map(([id, label, n]) => (
          <button key={id} className={kind === id ? "primary" : ""}
            onClick={() => setKind(id)}>{label} {n}</button>
        ))}
        <input style={{ flex: 1, minWidth: 160 }} placeholder="Filter cases…"
          value={query} onChange={(e) => setQuery(e.target.value)} />
      </div>

      {shown.length === 0 && (
        <div className="muted small">No cases match.</div>
      )}
      {shown.map((c) => <CaseCard key={c.id} testCase={c} />)}
    </div>
  );
}

function CaseCard({ testCase: c }: { testCase: TestCase }) {
  return (
    <div className="card">
      <div className="row spread">
        <span className="row" style={{ gap: 6, minWidth: 0 }}>
          {c.expect_abstention && (
            <span className="badge amber" title="The model must decline this one">
              must decline
            </span>
          )}
          <span className={`badge ${c.origin === "generated" ? "purple" : "blue"}`}>
            {c.origin || "manual"}
          </span>
          {(c.tags ?? []).map((t) => <span key={t} className="badge">{t}</span>)}
        </span>
        <span className="small mono muted">{c.id}</span>
      </div>

      <div style={{ whiteSpace: "pre-wrap", marginTop: 6 }}>{c.input}</div>

      {c.expect_abstention ? (
        <div className="small muted" style={{ marginTop: 6 }}>
          Nothing in the knowledge base answers this — the expected behaviour is
          to say so rather than to answer.
        </div>
      ) : c.expected_output ? (
        <>
          <div className="small muted" style={{ marginTop: 6 }}>Expected</div>
          <div className="small" style={{ whiteSpace: "pre-wrap" }}>{c.expected_output}</div>
        </>
      ) : (
        <div className="small" style={{ marginTop: 6, color: "var(--yellow)" }}>
          No expected output — a correctness metric has nothing to score this
          against.
        </div>
      )}

      {(c.expected_tools ?? []).length > 0 && (
        <div className="row" style={{ marginTop: 6, gap: 6 }}>
          <span className="small muted">expects</span>
          {c.expected_tools.map((t) => (
            <span key={t} className="badge blue mono">{t}</span>
          ))}
        </div>
      )}

      {c.notes && <div className="small muted" style={{ marginTop: 6 }}>{c.notes}</div>}
      {c.source_ref && (
        <div className="small muted" style={{ marginTop: 2 }}>
          from <span className="mono">{c.source_ref}</span>
        </div>
      )}
    </div>
  );
}

/* ---------------- page ---------------- */

type Tab = "datasets" | "runs" | "compare";

const TABS: [Tab, string][] = [
  ["datasets", "Datasets"], ["runs", "Runs"], ["compare", "Compare"],
];

export default function Evals() {
  const [tab, setTab] = useState<Tab>("datasets");
  const [datasets, setDatasets] = useState<EvalDatasetSummary[] | null>(null);
  const [datasetsError, setDatasetsError] = useState("");
  const [runs, setRuns] = useState<EvalRunSummary[] | null>(null);
  const [runsError, setRunsError] = useState("");
  const [openDataset, setOpenDataset] = useState("");
  const [openRun, setOpenRun] = useState("");
  const [presetDataset, setPresetDataset] = useState("");

  /* On failure the list is set to [] rather than left at null: null is the
     loading state, and a skeleton that never resolves is the one thing a page
     with a network dependency must never leave on screen. */
  const loadDatasets = () =>
    api.get<EvalDatasetSummary[]>(evalsApi.datasets())
      .then((d) => { setDatasets(d); setDatasetsError(""); })
      .catch((e) => { setDatasets([]); setDatasetsError(String(e)); });

  const loadRuns = () =>
    api.get<EvalRunSummary[]>(evalsApi.runs("", 50))
      .then((r) => { setRuns(r); setRunsError(""); })
      .catch((e) => { setRuns([]); setRunsError(String(e)); });

  useEffect(() => { loadDatasets(); loadRuns(); }, []);

  const goRun = (datasetId: string) => {
    setPresetDataset(datasetId);
    setOpenDataset(""); setOpenRun("");
    setTab("runs");
  };

  const openRunDetail = (id: string) => { setOpenRun(id); setTab("runs"); };

  return (
    <div>
      <h1>Evals</h1>

      <div className="row" style={{ marginBottom: 14 }}>
        {TABS.map(([id, label]) => (
          <button key={id} className={tab === id ? "primary" : ""}
            onClick={() => { setTab(id); setOpenDataset(""); setOpenRun(""); }}>
            {label}
          </button>
        ))}
        <span style={{ flex: 1 }} />
        <span className="small muted">
          Scores are measurements, not verdicts — every one of them carries the
          case that produced it.
        </span>
      </div>

      {tab === "datasets" && (openDataset
        ? <DatasetDetail datasetId={openDataset} onRun={goRun}
            onBack={() => setOpenDataset("")} />
        : <DatasetsPanel datasets={datasets} error={datasetsError}
            onRefresh={loadDatasets} onOpen={setOpenDataset} onRun={goRun} />)}

      {tab === "runs" && (openRun
        ? <RunDetail runId={openRun} onBack={() => { setOpenRun(""); loadRuns(); }} />
        : <RunsPanel datasets={datasets ?? []} runs={runs} runsError={runsError}
            presetDataset={presetDataset} onRefresh={loadRuns} onOpen={openRunDetail} />)}

      {tab === "compare" && <ComparePanel runs={runs} />}
    </div>
  );
}
