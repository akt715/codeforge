import { ReactNode, useEffect, useRef, useState } from "react";

/* Shared UI primitives: SVG icon set, toast notifications, modal, command
   palette, context menu, empty states, skeletons. Dependency-free. */

/* ---------------- icons (Feather-style, stroke = currentColor) ---------------- */

const ICON_PATHS: Record<string, ReactNode> = {
  plus: <path d="M12 5v14M5 12h14" />,
  x: <path d="M18 6L6 18M6 6l12 12" />,
  check: <path d="M20 6L9 17l-5-5" />,
  trash: <path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2m3 0l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />,
  copy: <><rect x="9" y="9" width="13" height="13" rx="2" /><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" /></>,
  search: <><circle cx="11" cy="11" r="8" /><path d="M21 21l-4.35-4.35" /></>,
  play: <path d="M5 3l14 9-14 9V3z" />,
  pause: <path d="M6 4h4v16H6zM14 4h4v16h-4z" />,
  save: <><path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z" /><path d="M17 21v-8H7v8M7 3v5h8" /></>,
  undo: <path d="M9 14L4 9l5-5M4 9h12a5 5 0 0 1 5 5 5 5 0 0 1-5 5h-4" />,
  redo: <path d="M15 14l5-5-5-5M20 9H8a5 5 0 0 0-5 5 5 5 0 0 0 5 5h4" />,
  fit: <path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M16 21h3a2 2 0 0 0 2-2v-3M8 21H5a2 2 0 0 1-2-2v-3" />,
  minus: <path d="M5 12h14" />,
  "chevron-down": <path d="M6 9l6 6 6-6" />,
  "chevron-right": <path d="M9 18l6-6-6-6" />,
  "arrow-left": <path d="M19 12H5M12 19l-7-7 7-7" />,
  command: <path d="M18 3a3 3 0 0 0-3 3v12a3 3 0 0 0 3 3 3 3 0 0 0 3-3 3 3 0 0 0-3-3H6a3 3 0 0 0-3 3 3 3 0 0 0 3 3 3 3 0 0 0 3-3V6a3 3 0 0 0-3-3 3 3 0 0 0-3 3 3 3 0 0 0 3 3h12a3 3 0 0 0 3-3 3 3 0 0 0-3-3z" />,
  zap: <path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z" />,
  cloud: <path d="M18 10h-1.26A8 8 0 1 0 9 20h9a5 5 0 0 0 0-10z" />,
  sun: <><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" /></>,
  moon: <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />,
  monitor: <><rect x="2" y="3" width="20" height="14" rx="2" /><path d="M8 21h8M12 17v4" /></>,
  inbox: <><path d="M22 12h-6l-2 3h-4l-2-3H2" /><path d="M5.45 5.11L2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z" /></>,
  users: <><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" /><circle cx="9" cy="7" r="4" /><path d="M23 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75" /></>,
  "log-in": <><path d="M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4" /><polyline points="10 17 15 12 10 7" /><line x1="15" y1="12" x2="3" y2="12" /></>,
  "external-link": <><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" /><polyline points="15 3 21 3 21 9" /><line x1="10" y1="14" x2="21" y2="3" /></>,
  "git-branch": <><path d="M6 3v12" /><circle cx="18" cy="6" r="3" /><circle cx="6" cy="18" r="3" /><path d="M18 9a9 9 0 0 1-9 9" /></>,
  github: <path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77 5.44 5.44 0 0 0 3.5 8.55c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22" />,
  globe: <><circle cx="12" cy="12" r="10" /><path d="M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z" /></>,
  book: <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2zM22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z" />,
  database: <><ellipse cx="12" cy="5" rx="9" ry="3" /><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5" /></>,
  file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><path d="M14 2v6h6M16 13H8M16 17H8" /></>,
  folder: <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />,
  bookmark: <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" />,
  bell: <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9M13.73 21a2 2 0 0 1-3.46 0" />,
  clock: <><circle cx="12" cy="12" r="10" /><path d="M12 6v6l4 2" /></>,
  tag: <><path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z" /><path d="M7 7h.01" /></>,
  terminal: <path d="M4 17l6-6-6-6M12 19h8" />,
  cpu: <><rect x="4" y="4" width="16" height="16" rx="2" /><rect x="9" y="9" width="6" height="6" /><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3" /></>,
  code: <path d="M16 18l6-6-6-6M8 6l-6 6 6 6" />,
  flag: <path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1zM4 22v-7" />,
  "user-check": <><path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" /><circle cx="8.5" cy="7" r="4" /><path d="M17 11l2 2 4-4" /></>,
  link: <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" />,
  alert: <><circle cx="12" cy="12" r="10" /><path d="M12 8v4M12 16h.01" /></>,
  layout: <><rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" /></>,
  graph: <><circle cx="18" cy="5" r="3" /><circle cx="6" cy="12" r="3" /><circle cx="18" cy="19" r="3" /><path d="M8.59 13.51l6.83 3.98M15.41 6.51l-6.82 3.98" /></>,
  box: <><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z" /><path d="M3.27 6.96L12 12.01l8.73-5.05M12 22.08V12" /></>,
  message: <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />,
  sliders: <path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6" />,
  loader: <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83" />,
  pin: <path d="M12 17v5M9 3h6l1 7 3 2v2H5v-2l3-2 1-7z" />,
  shield: <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />,
  "shield-check": <><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" /><path d="M9 12l2 2 4-4" /></>,
  target: <><circle cx="12" cy="12" r="10" /><circle cx="12" cy="12" r="6" /><circle cx="12" cy="12" r="2" /></>,
  scale: <><path d="M12 3v18M5 21h14M3 7h18" /><path d="M6 7l-3 7a3 3 0 0 0 6 0L6 7zM18 7l-3 7a3 3 0 0 0 6 0l-3-7z" /></>,
  activity: <path d="M22 12h-4l-3 9L9 3l-3 9H2" />,
  lock: <><rect x="3" y="11" width="18" height="11" rx="2" /><path d="M7 11V7a5 5 0 0 1 10 0v4" /></>,
  award: <><circle cx="12" cy="8" r="7" /><path d="M8.21 13.89L7 23l5-3 5 3-1.21-9.12" /></>,
  bug: <><rect x="8" y="6" width="8" height="14" rx="4" /><path d="M19 7l-3 2M5 7l3 2M19 19l-3-2M5 19l3-2M20 13h-4M4 13h4M10 4l1 2M14 4l-1 2" /></>,
  download: <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3" />,
  radar: <><circle cx="12" cy="12" r="10" /><circle cx="12" cy="12" r="5" /><path d="M12 12l7-7" /></>,
  menu: <path d="M4 7h16M4 12h16M4 17h16" />,
  sidebar: <><rect x="3" y="3" width="18" height="18" rx="2" /><path d="M9 3v18" /></>,
};

export function Icon({ name, size = 15, className = "", spin = false }: {
  name: string; size?: number; className?: string; spin?: boolean;
}) {
  return (
    <svg className={`icon ${spin ? "spin" : ""} ${className}`} width={size} height={size}
      viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      {ICON_PATHS[name] ?? ICON_PATHS.box}
    </svg>
  );
}

/* ---------------- toasts ---------------- */

type ToastKind = "info" | "success" | "error";
interface ToastItem { id: number; kind: ToastKind; message: string }

let toastSeq = 0;
const toastListeners = new Set<(t: ToastItem) => void>();

export function toast(message: unknown, kind: ToastKind = "info") {
  const item = { id: ++toastSeq, kind, message: String(message).slice(0, 400) };
  toastListeners.forEach((fn) => fn(item));
}

export function Toaster() {
  const [items, setItems] = useState<ToastItem[]>([]);
  useEffect(() => {
    const push = (t: ToastItem) => {
      setItems((cur) => [...cur, t].slice(-5));
      setTimeout(() => setItems((cur) => cur.filter((x) => x.id !== t.id)), 4200);
    };
    toastListeners.add(push);
    return () => { toastListeners.delete(push); };
  }, []);
  const iconFor = { info: "message", success: "check", error: "alert" } as const;
  return (
    <div className="toaster">
      {items.map((t) => (
        <div key={t.id} className={`toast ${t.kind}`}>
          <Icon name={iconFor[t.kind]} />
          <span>{t.message}</span>
          <button className="ghost" aria-label="dismiss"
            onClick={() => setItems((cur) => cur.filter((x) => x.id !== t.id))}>
            <Icon name="x" size={13} />
          </button>
        </div>
      ))}
    </div>
  );
}

/* ---------------- modal ---------------- */

export function Modal({ title, onClose, children, width = 520 }: {
  title: ReactNode; onClose: () => void; children: ReactNode; width?: number;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal" style={{ width }}>
        <div className="modal-head">
          <strong>{title}</strong>
          <button className="ghost" onClick={onClose} aria-label="close">
            <Icon name="x" /></button>
        </div>
        {children}
      </div>
    </div>
  );
}

/* ---------------- dialogs: confirm / prompt ----------------
   Promise-returning replacements for window.confirm / window.prompt. The
   native ones block the whole tab (live updates freeze behind them), cannot be
   styled or themed, and some embedded browsers suppress them outright — which
   silently turns "Delete?" into "no" and "Why reject?" into an empty reason. */

interface DialogReq {
  id: number; title: string; message?: string; confirmLabel: string; danger: boolean;
  input?: { placeholder: string; initial: string; multiline: boolean };
  resolve: (v: string | null) => void;
}
let dialogSeq = 0;
const dialogListeners = new Set<(d: DialogReq) => void>();

function openDialog(req: Omit<DialogReq, "id" | "resolve">): Promise<string | null> {
  return new Promise((resolve) => {
    const d = { ...req, id: ++dialogSeq, resolve };
    if (dialogListeners.size === 0) {        // no host mounted (tests): fall back
      resolve(req.input ? window.prompt(req.title, req.input.initial)
        : (window.confirm(req.message ? `${req.title}\n\n${req.message}` : req.title) ? "" : null));
      return;
    }
    dialogListeners.forEach((fn) => fn(d));
  });
}

/** Styled confirm: resolves true when confirmed. */
export async function confirmDialog(text: string, opts: {
  message?: string; confirmLabel?: string; danger?: boolean } = {}): Promise<boolean> {
  // "Question?\n\nDetails…" (the window.confirm convention) → title + body
  const [title, ...rest] = text.split("\n\n");
  const verb = /^(delete|revoke|remove|cancel)\b/i.exec(title)?.[1];
  const r = await openDialog({ title, message: opts.message ?? (rest.join("\n\n") || undefined),
    confirmLabel: opts.confirmLabel ?? (verb ? verb[0].toUpperCase() + verb.slice(1).toLowerCase()
      : "Confirm"),
    danger: opts.danger ?? Boolean(verb && verb.toLowerCase() !== "cancel") });
  return r !== null;
}

/** Styled prompt: resolves the text, or null when cancelled. */
export function promptDialog(title: string, opts: {
  message?: string; placeholder?: string; initial?: string; confirmLabel?: string;
  danger?: boolean; multiline?: boolean } = {}): Promise<string | null> {
  return openDialog({ title, message: opts.message, confirmLabel: opts.confirmLabel ?? "OK",
    danger: opts.danger ?? false,
    input: { placeholder: opts.placeholder ?? "", initial: opts.initial ?? "",
      multiline: opts.multiline ?? false } });
}

export function DialogHost() {
  const [queue, setQueue] = useState<DialogReq[]>([]);
  const [text, setText] = useState("");
  useEffect(() => {
    const push = (d: DialogReq) => setQueue((q) => [...q, d]);
    dialogListeners.add(push);
    return () => { dialogListeners.delete(push); };
  }, []);
  const cur = queue[0];
  useEffect(() => { if (cur) setText(cur.input?.initial ?? ""); }, [cur?.id]);  // eslint-disable-line
  if (!cur) return null;
  const done = (v: string | null) => { cur.resolve(v); setQueue((q) => q.slice(1)); };
  return (
    <Modal title={cur.title} onClose={() => done(null)} width={460}>
      <form onSubmit={(e) => { e.preventDefault(); done(cur.input ? text : ""); }}>
        {cur.message && <p className="small" style={{ margin: "0 0 10px", whiteSpace: "pre-wrap",
          color: "var(--fg2)" }}>{cur.message}</p>}
        {cur.input && (cur.input.multiline
          ? <textarea autoFocus rows={3} value={text} placeholder={cur.input.placeholder}
              onChange={(e) => setText(e.target.value)} />
          : <input autoFocus style={{ width: "100%" }} value={text}
              placeholder={cur.input.placeholder} onChange={(e) => setText(e.target.value)} />)}
        <div className="row" style={{ justifyContent: "flex-end", marginTop: 12 }}>
          <button type="button" onClick={() => done(null)}>Cancel</button>
          <button type="submit" autoFocus={!cur.input}
            className={cur.danger ? "danger-solid" : "primary"}>{cur.confirmLabel}</button>
        </div>
      </form>
    </Modal>
  );
}

/* ---------------- command palette (Cmd/Ctrl+K) ---------------- */

export interface PaletteAction {
  id: string; title: string; section?: string; hint?: string; icon?: string;
  run: () => void;
}

/* ⌘K has two owners: the global palette (App) and any page that binds the
   shortcut for itself (the flow designer's node palette). A page claims it
   for as long as it is mounted; the global handler stands down meanwhile. */
let cmdKClaims = 0;
export const cmdKClaimed = () => cmdKClaims > 0;
export function useClaimCmdK() {
  useEffect(() => {
    cmdKClaims += 1;
    return () => { cmdKClaims -= 1; };
  }, []);
}

/* Word-prefix scoring: "wf st" matches "Workflow Studio"; an exact substring
   ranks above scattered word starts; section names match too, weakly. */
function paletteScore(a: PaletteAction, q: string): number {
  if (!q) return 1;
  const title = a.title.toLowerCase();
  if (title.startsWith(q)) return 100;
  if (title.includes(q)) return 60;
  const words = title.split(/[^a-z0-9]+/).filter(Boolean);
  const terms = q.split(/\s+/).filter(Boolean);
  if (terms.every((t) => words.some((w) => w.startsWith(t)))) return 40;
  if ((a.section ?? "").toLowerCase().includes(q)) return 10;
  return 0;
}

export function CommandPalette({ actions, onClose, placeholder }: {
  actions: PaletteAction[]; onClose: () => void; placeholder?: string;
}) {
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  useEffect(() => inputRef.current?.focus(), []);

  const q = query.trim().toLowerCase();
  const matches = q
    ? actions.map((a) => ({ a, s: paletteScore(a, q) })).filter((x) => x.s > 0)
        .sort((x, y) => y.s - x.s).map((x) => x.a)
    : actions;
  const active = Math.min(cursor, Math.max(0, matches.length - 1));

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setCursor((c) => Math.min(c + 1, matches.length - 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setCursor((c) => Math.max(c - 1, 0)); }
    else if (e.key === "Enter" && matches[active]) { onClose(); matches[active].run(); }
    else if (e.key === "Escape") onClose();
  };

  let lastSection = "";
  return (
    <div className="overlay top" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="palette-modal">
        <div className="palette-input">
          <Icon name="search" />
          <input ref={inputRef} value={query}
            placeholder={placeholder ?? "Type a command or node name…"}
            onChange={(e) => { setQuery(e.target.value); setCursor(0); }} onKeyDown={onKey} />
          <span className="kbd">esc</span>
        </div>
        <div className="palette-list">
          {matches.length === 0 && <div className="muted small" style={{ padding: 12 }}>No matches</div>}
          {matches.slice(0, 40).map((a, i) => {
            // Grouped headers only while browsing; ranked results interleave
            // sections, so a match shows its section inline instead.
            const header = !q && a.section && a.section !== lastSection ? a.section : "";
            lastSection = a.section ?? lastSection;
            return (
              <div key={a.id}>
                {header && <div className="palette-section">{header}</div>}
                <div className={`palette-row ${i === active ? "active" : ""}`}
                  ref={i === active ? (el) => el?.scrollIntoView({ block: "nearest" }) : undefined}
                  onMouseEnter={() => setCursor(i)}
                  onClick={() => { onClose(); a.run(); }}>
                  <Icon name={a.icon ?? "chevron-right"} />
                  <span style={{ flex: 1, minWidth: 0 }} className="ellipsis">{a.title}</span>
                  {q && a.section && <span className="muted small">{a.section}</span>}
                  {a.hint && <span className="kbd">{a.hint}</span>}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

/* ---------------- context menu ---------------- */

export interface MenuItem {
  label: string; icon?: string; danger?: boolean; disabled?: boolean; run: () => void;
}

export function ContextMenu({ x, y, items, onClose }: {
  x: number; y: number; items: MenuItem[]; onClose: () => void;
}) {
  useEffect(() => {
    const close = () => onClose();
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("pointerdown", close);
    window.addEventListener("keydown", onKey);
    return () => { window.removeEventListener("pointerdown", close);
      window.removeEventListener("keydown", onKey); };
  }, [onClose]);
  const style: React.CSSProperties = {
    left: Math.min(x, window.innerWidth - 200),
    top: Math.min(y, window.innerHeight - items.length * 32 - 16),
  };
  return (
    <div className="ctx-menu" style={style} onPointerDown={(e) => e.stopPropagation()}>
      {items.map((it) => (
        <div key={it.label}
          className={`ctx-menu-item ${it.danger ? "danger" : ""} ${it.disabled ? "disabled" : ""}`}
          onClick={() => { if (!it.disabled) { onClose(); it.run(); } }}>
          {it.icon && <Icon name={it.icon} size={14} />}
          {it.label}
        </div>
      ))}
    </div>
  );
}

/* ---------------- empty state & skeletons ---------------- */

export function EmptyState({ icon = "box", title, children, actions }: {
  icon?: string; title: string; children?: ReactNode; actions?: ReactNode;
}) {
  return (
    <div className="empty-state">
      <div className="empty-icon"><Icon name={icon} size={26} /></div>
      <strong>{title}</strong>
      {children && <div className="muted small" style={{ maxWidth: 420 }}>{children}</div>}
      {actions && <div className="row" style={{ marginTop: 12, justifyContent: "center" }}>{actions}</div>}
    </div>
  );
}

export function Skeleton({ h = 14, w = "100%", style = {} }: {
  h?: number; w?: number | string; style?: React.CSSProperties;
}) {
  return <div className="skel" style={{ height: h, width: w, ...style }} />;
}

export function useLocalStorage(key: string, initial: string): [string, (v: string) => void] {
  const [value, setValue] = useState(() => localStorage.getItem(key) ?? initial);
  return [value, (v: string) => { localStorage.setItem(key, v); setValue(v); }];
}
