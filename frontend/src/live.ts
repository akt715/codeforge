import { useEffect, useRef, useState } from "react";
import { api, BusEvent } from "./api";

/* One push connection to the server's event bus, shared by every component.

   GET /api/events/stream carries each bus event (workflow.*, flow.*, chat.*,
   pipeline.*) the moment it is published. Components subscribe by topic prefix
   and refresh when something relevant happens, instead of each polling its own
   endpoint on a timer. Polling is kept only as a slow safety net while the
   stream is live, and as the full-speed fallback when it is not (an older
   server without the route, or a proxy that buffers streams). */

export type LiveStatus = "connecting" | "live" | "offline";

type Listener = { prefixes: string[]; fn: (e: BusEvent) => void };

const listeners = new Set<Listener>();
const statusListeners = new Set<(s: LiveStatus) => void>();
let status: LiveStatus = "offline";
let started = false;
let unsupported = false;
let attempt = 0;
let lastEventTs = 0;

function setStatus(next: LiveStatus) {
  if (next === status) return;
  status = next;
  statusListeners.forEach((fn) => fn(next));
}

function dispatch(event: BusEvent) {
  if (event.ts) lastEventTs = Math.max(lastEventTs, event.ts);
  for (const l of listeners) {
    if (l.prefixes.length && !l.prefixes.some((p) => event.topic.startsWith(p))) continue;
    try { l.fn(event); } catch { /* one bad subscriber must not starve the rest */ }
  }
}

async function connect(): Promise<void> {
  if (unsupported) return;
  setStatus("connecting");
  // Replay what was published while the socket was down (server keeps a
  // ring buffer), so a reconnect never silently drops a gate.
  const since = lastEventTs ? `?since=${lastEventTs}` : "";
  let failed = false;
  let greeted = false;
  let farewell = false;
  try {
    await api.getStream(`/api/events/stream${since}`, (frame: any) => {
      if (frame?.type === "hello") { greeted = true; attempt = 0; setStatus("live"); return; }
      if (frame?.type === "bye") { farewell = true; return; }
      if (frame?.type === "ping") return;
      if (frame?.topic) dispatch(frame as BusEvent);
    });
    // Ending without the server's "bye" means something in between cut the
    // stream (a buffering proxy, a restart) — back off rather than spin.
    if (!greeted || !farewell) failed = true;
  } catch (err) {
    failed = true;
    const text = String(err);
    // An older server answers the route with the SPA (HTML) or a 404. That is
    // not going to change by retrying, so fall back to polling for good.
    if (text.includes("not registered") || text.startsWith("Error: 404")) {
      unsupported = true;
      setStatus("offline");
      return;
    }
  }
  setStatus("offline");
  // A clean end ("bye" after the server's lifetime cap) reconnects at once;
  // a failure backs off up to 15 s so a down server is not hammered.
  const delay = failed ? Math.min(15000, 1000 * 2 ** attempt++) : 250;
  setTimeout(connect, delay);
}

function ensureStarted() {
  if (started) return;
  started = true;
  void connect();
}

/** Subscribe to bus events whose topic starts with one of `prefixes`
    (empty = everything). Returns the unsubscribe function. */
export function subscribeLive(prefixes: string[], fn: (e: BusEvent) => void): () => void {
  ensureStarted();
  const entry = { prefixes, fn };
  listeners.add(entry);
  return () => { listeners.delete(entry); };
}

export function useLiveStatus(): LiveStatus {
  const [s, setS] = useState<LiveStatus>(status);
  useEffect(() => {
    ensureStarted();
    statusListeners.add(setS);
    setS(status);
    return () => { statusListeners.delete(setS); };
  }, []);
  return s;
}

/** Call `fn` for every live event matching `prefixes` (and `filter`). */
export function useLiveEvents(prefixes: string[], fn: (e: BusEvent) => void,
                              deps: unknown[] = []) {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => subscribeLive(prefixes, (e) => ref.current(e)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [prefixes.join(","), ...deps]);
}

/**
 * Keep something fresh with pushes instead of a tight poll.
 *
 * - runs `refresh` on mount and whenever `deps` change;
 * - re-runs it (debounced) when a matching event arrives;
 * - polls every `fallbackMs` while the stream is down, and only every
 *   `safetyMs` while it is live (a missed event heals within that window);
 * - never polls from a hidden tab, and refreshes once on becoming visible.
 */
export function useLiveRefresh(refresh: () => void, opts: {
  topics: string[]; fallbackMs: number; safetyMs?: number; debounceMs?: number;
  filter?: (e: BusEvent) => boolean; enabled?: boolean;
}, deps: unknown[] = []) {
  const live = useLiveStatus();
  const fnRef = useRef(refresh);
  fnRef.current = refresh;
  const filterRef = useRef(opts.filter);
  filterRef.current = opts.filter;
  const enabled = opts.enabled ?? true;

  // debounced refresh on matching events
  useEffect(() => {
    if (!enabled) return;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const off = subscribeLive(opts.topics, (e) => {
      if (filterRef.current && !filterRef.current(e)) return;
      if (timer) return;                       // leading-edge coalescing
      timer = setTimeout(() => { timer = null; fnRef.current(); },
        opts.debounceMs ?? 150);
    });
    return () => { off(); if (timer) clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [opts.topics.join(","), enabled, ...deps]);

  // interval: fast fallback when offline, slow safety net when live
  const every = live === "live" ? (opts.safetyMs ?? 60000) : opts.fallbackMs;
  useEffect(() => {
    if (!enabled) return;
    let timer: ReturnType<typeof setInterval> | null = null;
    const start = () => {
      if (timer == null) timer = setInterval(() => fnRef.current(), every);
    };
    const stop = () => { if (timer != null) { clearInterval(timer); timer = null; } };
    const onVis = () => {
      if (document.hidden) stop();
      else { fnRef.current(); start(); }
    };
    document.addEventListener("visibilitychange", onVis);
    if (!document.hidden) start();
    return () => { stop(); document.removeEventListener("visibilitychange", onVis); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [every, enabled, ...deps]);

  // initial load + reload when inputs change
  useEffect(() => {
    if (enabled) fnRef.current();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, ...deps]);
}
