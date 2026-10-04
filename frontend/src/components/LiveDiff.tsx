import { useEffect, useMemo, useRef, useState } from "react";
import { api, LiveDiffData } from "../api";
import { useLiveRefresh } from "../live";
import { Icon } from "./ui";

/* Live code preview: a VS Code-style diff of the agent's workspace that
   updates while the generator edits. File tabs with change badges, syntax
   highlighting, green/red inline decorations, auto-follow of the file being
   edited, pausable auto-scroll, and a progress header (files done/total,
   current action, ETA). Polls /api/workflows/{id}/live-diff. */

const WORKING_STATES = ["EDITING", "VALIDATING", "REVIEWING", "COMMITTING"];

/* ---- tiny language-aware tokenizer (keywords/strings/comments/numbers) ---- */

const KEYWORDS = new Set((
  "abstract as assert async await break case catch chan class const continue " +
  "def defer del elif else enum except export extends final finally fn for " +
  "from func function go if impl implements import in interface is lambda let " +
  "loop match mod module mut namespace new nil none not null or and pass " +
  "private protected public raise return self static struct super switch this " +
  "throw trait try type typeof use using var void while with yield true false " +
  "True False None const let var int float str bool string double").split(" "));

const HASH_COMMENT_EXTS = ["py", "rb", "sh", "bash", "yml", "yaml", "toml", "r", "pl"];

interface Tok { text: string; cls: string }

function tokenize(code: string, ext: string): Tok[] {
  let comment = "", rest = code;
  if (HASH_COMMENT_EXTS.includes(ext)) {
    const i = code.indexOf("#");
    if (i >= 0) { comment = code.slice(i); rest = code.slice(0, i); }
  } else {
    const m = /(^|[^:])\/\//.exec(code);      // skip "://" in URLs
    if (m) {
      const i = code.indexOf("//", m.index);
      comment = code.slice(i); rest = code.slice(0, i);
    }
  }
  const out: Tok[] = [];
  const re = /("(?:[^"\\]|\\.)*"?|'(?:[^'\\]|\\.)*'?|`(?:[^`\\]|\\.)*`?)|(\d[\w.]*)|([A-Za-z_]\w*)|(\s+|[^\sA-Za-z0-9_"'`]+)/g;
  let m2: RegExpExecArray | null;
  while ((m2 = re.exec(rest))) {
    if (m2[1]) out.push({ text: m2[1], cls: "tok-str" });
    else if (m2[2]) out.push({ text: m2[2], cls: "tok-num" });
    else if (m2[3]) out.push({ text: m2[3], cls: KEYWORDS.has(m2[3]) ? "tok-kw" : "" });
    else out.push({ text: m2[4], cls: "" });
  }
  if (comment) out.push({ text: comment, cls: "tok-com" });
  return out;
}

/* ---- unified-diff lines → rows with old/new line numbers ---- */

interface Row { kind: "hunk" | "add" | "del" | "ctx" | "meta"; old: number | null; new: number | null; text: string }

function buildRows(lines: string[]): Row[] {
  const rows: Row[] = [];
  let o = 0, n = 0;
  for (const line of lines) {
    if (line.startsWith("@@")) {
      const m = /@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(line);
      if (m) { o = parseInt(m[1], 10); n = parseInt(m[2], 10); }
      rows.push({ kind: "hunk", old: null, new: null, text: line });
    } else if (/^(\+\+\+|---|diff |index |new file|deleted file|rename |similarity |Binary )/.test(line)) {
      continue;                    // header noise — the tab already shows the status
    } else if (line.startsWith("+")) {
      rows.push({ kind: "add", old: null, new: n++, text: line.slice(1) });
    } else if (line.startsWith("-")) {
      rows.push({ kind: "del", old: o++, new: null, text: line.slice(1) });
    } else if (line.startsWith("\\")) {
      rows.push({ kind: "meta", old: null, new: null, text: line });
    } else {
      rows.push({ kind: "ctx", old: o++, new: n++, text: line.slice(1) });
    }
  }
  return rows;
}

const fmtEta = (s: number) =>
  s >= 90 ? `${Math.round(s / 60)}m left` : `${Math.max(Math.round(s), 1)}s left`;

export default function LiveDiff({ workflowId, state }: { workflowId: string; state: string }) {
  const [data, setData] = useState<LiveDiffData | null>(null);
  const [selected, setSelected] = useState("");     // manual tab choice
  const [follow, setFollow] = useState(true);       // auto-switch to the file being edited
  const [paused, setPaused] = useState(false);      // auto-scroll paused for inspection
  const boxRef = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);                      // stick to the newest line
  const seenLines = useRef<Record<string, number>>({});  // path -> rows already shown

  const live = WORKING_STATES.includes(state);

  // Each generated file publishes a workflow.progress event: refresh on those
  // (debounced) instead of a 1.2 s timer; the timer remains only as the
  // fallback when the live stream is down.
  useLiveRefresh(() => {
    api.get<LiveDiffData>(`/api/workflows/${workflowId}/live-diff`)
      .then(setData).catch(() => {});
  }, { topics: ["workflow.progress", "workflow.transition"], fallbackMs: 1200,
       safetyMs: 5000, debounceMs: 250, enabled: live,
       filter: (e) => e.workflow_id === workflowId }, [workflowId]);
  useEffect(() => {
    if (!live) api.get<LiveDiffData>(`/api/workflows/${workflowId}/live-diff`)
      .then(setData).catch(() => {});
  }, [workflowId, live]);

  const files = data?.files ?? [];
  const generating = data?.progress?.active ?? [];

  const activePath = useMemo(() => {
    if (!follow && selected && files.some((f) => f.path === selected)) return selected;
    const withDiff = generating.filter((p) => files.some((f) => f.path === p));
    if (withDiff.length) return withDiff[withDiff.length - 1];
    return files.length ? files[files.length - 1].path : "";
  }, [follow, selected, files, generating]);

  const file = files.find((f) => f.path === activePath) ?? null;
  const ext = (activePath.split(".").pop() || "").toLowerCase();

  const rows = useMemo(() => (file ? buildRows(file.lines) : []),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activePath, file?.lines.length, file?.additions, file?.deletions]);

  // lines beyond what was already on screen animate in (no layout shift —
  // fixed line height, background/opacity only)
  const firstNew = seenLines.current[activePath] ?? 0;
  useEffect(() => { seenLines.current[activePath] = rows.length; }, [activePath, rows.length]);

  useEffect(() => {
    const el = boxRef.current;
    if (el && live && !paused && pinned.current) el.scrollTop = el.scrollHeight;
  }, [rows.length, activePath, live, paused]);

  const rendered = useMemo(() => rows.map((r, i) => (
    <div key={i} className={`ld-line ${r.kind}${live && i >= firstNew ? " ld-line-in" : ""}`}>
      <span className="ld-no">{r.old ?? ""}</span>
      <span className="ld-no">{r.new ?? ""}</span>
      <span className="ld-sign">{r.kind === "add" ? "+" : r.kind === "del" ? "−" : " "}</span>
      <span className="ld-code">
        {r.kind === "hunk" || r.kind === "meta" ? r.text
          : tokenize(r.text, ext).map((t, j) =>
            t.cls ? <span key={j} className={t.cls}>{t.text}</span> : t.text)}
        {r.text === "" && " "}
      </span>
    </div>
    // eslint-disable-next-line react-hooks/exhaustive-deps
  )), [rows, ext, firstNew, live]);

  if (!data || (!live && files.length === 0)) return null;

  const p = data.progress ?? {};
  const total = p.files_total ?? 0;
  const done = Math.min(p.files_done ?? 0, total);
  const totalAdd = files.reduce((s, f) => s + f.additions, 0);
  const totalDel = files.reduce((s, f) => s + f.deletions, 0);
  const pct = total ? Math.round((done / total) * 100) : 0;
  const stepLabel =
    state === "EDITING" ? (p.current_action || "analyzing the plan…")
      : state === "VALIDATING" ? "running validation (tests/lint)…"
        : state === "REVIEWING" ? "agent reviewing the diff…"
          : state === "COMMITTING" ? "committing changes…" : "final changes";
  // files being generated that have no visible diff yet still get a tab
  const ghosts = generating.filter((g) => !files.some((f) => f.path === g));

  return (
    <div className="card livediff">
      <div className="row spread" style={{ flexWrap: "wrap", gap: 6 }}>
        <span className="row" style={{ gap: 8, minWidth: 0 }}>
          {live ? <Icon name="loader" spin size={14} /> : <Icon name="check" size={14} />}
          <strong>Live code changes</strong>
          <span className="small muted ld-step" title={stepLabel}>{stepLabel}</span>
        </span>
        <span className="row small muted" style={{ gap: 10 }}>
          {data.files_analyzed > 0 && <span>{data.files_analyzed} files analyzed</span>}
          {total > 0 && <span>{done}/{total} modified</span>}
          <span className="ld-plus">+{totalAdd}</span>
          <span className="ld-minus">−{totalDel}</span>
          {live && p.eta_seconds != null && p.eta_seconds > 0 && (
            <span className="row" style={{ gap: 3 }}>
              <Icon name="clock" size={11} />{fmtEta(p.eta_seconds)}</span>
          )}
        </span>
      </div>
      {live && total > 0 && (
        <div className="progress-outer" style={{ margin: "8px 0 0" }}>
          <div className="progress-inner" style={{ width: `${pct}%` }} />
        </div>
      )}

      <div className="ld-tabs">
        {files.map((f) => (
          <button key={f.path} title={f.path}
            className={`ld-tab ${f.path === activePath ? "active" : ""}`}
            onClick={() => { setSelected(f.path); setFollow(false); }}>
            <span className={`ld-dot ${f.status}`} />
            <span className="ld-name">{f.path.split("/").pop()}</span>
            <span className="ld-plus">+{f.additions}</span>
            <span className="ld-minus">−{f.deletions}</span>
            {generating.includes(f.path) && <Icon name="loader" spin size={10} />}
          </button>
        ))}
        {ghosts.map((g) => (
          <span key={g} className="ld-tab ghost" title={g}>
            <Icon name="loader" spin size={10} />
            <span className="ld-name">{g.split("/").pop()}</span>
          </span>
        ))}
        <span style={{ flex: 1 }} />
        {live && (
          <>
            <button className={`ld-ctl ${follow ? "on" : ""}`}
              title="automatically switch to the file being edited"
              onClick={() => { setFollow(!follow); if (!follow) setSelected(""); }}>
              <Icon name="zap" size={11} /> follow
            </button>
            <button className={`ld-ctl ${paused ? "on" : ""}`}
              title={paused ? "resume auto-scroll" : "pause auto-scroll to inspect the diff"}
              onClick={() => {
                setPaused(!paused);
                if (paused) {           // resuming: re-pin to the newest line
                  pinned.current = true;
                  const el = boxRef.current;
                  if (el) el.scrollTop = el.scrollHeight;
                }
              }}>
              <Icon name={paused ? "play" : "pause"} size={11} />
              {paused ? " resume" : " pause"}
            </button>
          </>
        )}
      </div>

      <div className="ld-box" ref={boxRef}
        onScroll={(e) => {
          const el = e.currentTarget;
          pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
        }}>
        {file ? rendered : (
          <div className="muted small" style={{ padding: 12 }}>
            <Icon name="loader" spin size={12} /> Waiting for the first edit to land
            in the workspace…
          </div>
        )}
        {file?.truncated && (
          <div className="muted small" style={{ padding: 8 }}>
            diff truncated for display — the full change is in the workspace
          </div>
        )}
      </div>
    </div>
  );
}
