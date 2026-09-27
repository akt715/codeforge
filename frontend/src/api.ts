// Thin API client — the UI contains no business logic; everything goes
// through the REST API.

const BASE = "";
const TOKEN_KEY = "cf-api-token";

/* Bearer token for this browser. Empty until the server has API keys/auth
   enabled (open dev mode); set one under Admin → Access keys. */
export const getApiToken = () => localStorage.getItem(TOKEN_KEY) ?? "";
export const setApiToken = (token: string) => {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
};

/**
 * Turn an error body into something worth showing a person.
 *
 * FastAPI wraps every raised HTTPException as `{"detail": …}`, and the detail
 * is the sentence the server actually wrote — "127.0.0.1 resolves to 127.0.0.1
 * (loopback)" reads as an explanation, while the raw envelope around it reads
 * as a crash. Validation errors arrive as a list of per-field objects, so those
 * are flattened to `field: message`.
 *
 * The status prefix is kept: callers do match on it (Pipeline checks for 409),
 * and it is the thing that distinguishes "you sent something wrong" from "the
 * server fell over".
 */
function errorText(status: number, raw: string): string {
  try {
    const body = JSON.parse(raw);
    const detail = body?.detail ?? body?.error ?? body;
    if (typeof detail === "string") return `${status}: ${detail}`;
    if (Array.isArray(detail)) {
      const lines = detail.map((d: any) => {
        const field = Array.isArray(d?.loc) ? d.loc.slice(1).join(".") : "";
        return field ? `${field}: ${d?.msg ?? ""}` : String(d?.msg ?? JSON.stringify(d));
      });
      return `${status}: ${lines.join("; ")}`;
    }
  } catch { /* not JSON — the raw text is the best we have */ }
  return `${status}: ${raw}`;
}

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const token = getApiToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const resp = await fetch(`${BASE}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!resp.ok) throw new Error(errorText(resp.status, await resp.text()));
  /* A 200 that is not JSON means the SPA catch-all answered: the route is not
     registered on the running server, usually because the backend gained it
     but the process has not been restarted. Say that, because the alternative
     is `Unexpected token '<'`, which sends people to look at the frontend for
     what is a deployment problem. */
  const type = resp.headers.get("content-type") ?? "";
  if (!type.includes("json")) {
    throw new Error(
      `${path} did not return JSON — the server answered with `
      + `${type || "an unknown content type"}. That route may not be registered `
      + `on the running server yet.`);
  }
  return resp.json();
}

/* Byte-level progress of one multipart upload. */
export interface UploadProgress { loaded: number; total: number; percent: number }

/**
 * multipart/form-data POST with real request-body progress.
 *
 * This is the one call that cannot use fetch(): fetch reports *download*
 * progress only, so an upload would sit at "pending" until the server answers.
 * XMLHttpRequest is the only browser API that exposes upload progress.
 *
 * Content-Type is deliberately NOT set — the browser must add it itself so the
 * multipart boundary matches the body it generates.
 */
function postForm<T>(path: string, form: FormData,
                     onProgress?: (p: UploadProgress) => void): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${BASE}${path}`);
    const token = getApiToken();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    if (onProgress) {
      xhr.upload.onprogress = (e) => {
        if (!e.lengthComputable) return;
        onProgress({ loaded: e.loaded, total: e.total,
                     percent: Math.round((e.loaded / e.total) * 100) });
      };
    }
    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(new Error(errorText(xhr.status, xhr.responseText)));
        return;
      }
      try { resolve(JSON.parse(xhr.responseText) as T); }
      catch { reject(new Error("upload succeeded but the response was not JSON")); }
    };
    xhr.onerror = () => reject(new Error("network error during upload"));
    xhr.onabort = () => reject(new Error("upload cancelled"));
    xhr.send(form);
  });
}

/**
 * Drain an NDJSON response body: one JSON object per line, dispatched as it
 * arrives. Shared by the POST (chat) and GET (crawl progress) stream helpers —
 * the framing is identical and only the request differs.
 *
 * A malformed line is skipped rather than thrown: these streams carry progress,
 * and one corrupt frame must not abort a crawl the user is watching. Frames
 * carry absolute counters, so skipping one loses nothing the next does not
 * restate.
 */
async function readNdjson(resp: Response, onEvent: (evt: any) => void) {
  if (!resp.ok || !resp.body) throw new Error(errorText(resp.status, await resp.text()));
  /* Same trap as `req`: an unregistered stream route is served by the SPA
     catch-all as a 200 of HTML, which would otherwise be parsed line by line
     as broken frames and look like a stream that produces nothing. Throwing
     here is what lets a caller fall back to polling. */
  const ctype = resp.headers.get("content-type") ?? "";
  if (ctype.includes("html")) {
    throw new Error("stream route not registered on the running server");
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  const emit = (line: string) => {
    if (!line.trim()) return;
    try { onEvent(JSON.parse(line)); } catch { /* skip a torn frame */ }
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() ?? "";
    for (const line of lines) emit(line);
  }
  emit(buf);
}

export const api = {
  get: <T>(p: string) => req<T>("GET", p),
  post: <T>(p: string, b?: unknown) => req<T>("POST", p, b),
  put: <T>(p: string, b?: unknown) => req<T>("PUT", p, b),
  del: <T>(p: string) => req<T>("DELETE", p),
  // multipart upload (see postForm above) — returns the parsed JSON body.
  postForm: <T>(p: string, form: FormData, onProgress?: (u: UploadProgress) => void) =>
    postForm<T>(p, form, onProgress),
  // NDJSON stream: one JSON object per line, e.g. {"type":"delta","text":"..."}
  // followed by {"type":"done"} or {"type":"error","error":"..."}.
  postStream: async (path: string, body: unknown, onEvent: (evt: any) => void) => {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    const token = getApiToken();
    if (token) headers.Authorization = `Bearer ${token}`;
    const resp = await fetch(`${BASE}${path}`, { method: "POST", headers, body: JSON.stringify(body) });
    await readNdjson(resp, onEvent);
  },
  /* Same framing over GET, for feeds that are subscriptions rather than
     submissions (crawl progress). `signal` is not optional in practice: a
     progress subscription holds a bounded queue open on the server until the
     socket drops, so a caller that unmounts must be able to abort it. */
  getStream: async (path: string, onEvent: (evt: any) => void, signal?: AbortSignal) => {
    const headers: Record<string, string> = {};
    const token = getApiToken();
    if (token) headers.Authorization = `Bearer ${token}`;
    const resp = await fetch(`${BASE}${path}`, { method: "GET", headers, signal });
    await readNdjson(resp, onEvent);
  },
  /* Non-JSON bodies (rendered HTML), authenticated like everything else — a
     plain <a href> would not carry the bearer token once auth is on. */
  text: async (method: "GET" | "POST", path: string, body?: unknown): Promise<string> => {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    const token = getApiToken();
    if (token) headers.Authorization = `Bearer ${token}`;
    const resp = await fetch(`${BASE}${path}`, {
      method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
    if (!resp.ok) throw new Error(errorText(resp.status, await resp.text()));
    return resp.text();
  },
};

/* Open server-rendered HTML (an evidence pack) in a new tab via a blob URL, so
   it works with auth on. The page is static — no scripts — so a blob origin
   loses nothing. */
export async function openHtml(method: "GET" | "POST", path: string, body?: unknown) {
  const win = window.open("", "_blank");
  try {
    const html = await api.text(method, path, body);
    const url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
    if (win) win.location.href = url; else window.open(url, "_blank");
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  } catch (e) {
    win?.close();
    throw e;
  }
}

/* Save a JSON value as a file. */
export function downloadJson(name: string, value: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)],
    { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

export interface Repo {
  id: string; name: string; url: string; local_path: string; default_branch: string;
  last_indexed_commit: string | null;
  graph?: { total_nodes: number; total_edges: number; nodes: Record<string, number>; edges: Record<string, number> };
  embeddings?: number;
  /* The in-flight run for this repo, if any — lets the dashboard show sync
     progress without a per-repo request. Null when nothing is running. */
  active_run?: ActiveRun | null;
}

export interface ActiveRun {
  id: string; repo_id: string; kind: string; status: string;
  total_files: number; done: number; percent: number;
  current_file: string; error?: string | null;
}

export interface Run {
  id: string; repo_id: string; kind: string; status: string; error?: string;
  total_files: number; completed: number; failed: number; skipped: number;
  processing: number; remaining: number; percent: number;
  current_file: string; current_stage: string;
  elapsed_seconds: number; eta_seconds: number | null;
  throughput_files_per_min: number | null; queue_size: number;
  resources: { memory_mb: number; cpu_percent: number | null };
}

export interface FileTask {
  path: string; status: string; stage?: string; error?: string;
  attempts: number; duration_ms?: number;
}

export interface PlanFile { path: string; action: string; reason: string; expected_impact?: string }
export interface Plan {
  summary: string; files_to_change: PlanFile[]; risks: string[]; dependencies?: string[];
  test_strategy?: string; migration_requirements?: string; breaking_changes?: string[];
  estimated_complexity?: string; confidence?: number; goal?: string;
}

export interface ValidationStep {
  step: string; skipped?: boolean; ok?: boolean; exit_code?: number;
  stdout?: string; stderr?: string; duration_s?: number; command?: string;
}

export interface ContextSource {
  kind: string; ref: string; enabled?: boolean; priority?: number;
  pinned?: boolean; label?: string;
}

export interface SourceConsulted {
  kind: string; ref: string; label: string; count: number; top_score: number;
}

export interface Workflow {
  id: string; repo_id: string; goal: string; state: string; branch: string; error?: string;
  plan?: Plan | null; diff_text?: string | null;
  validation?: { passed: boolean; steps: ValidationStep[] } | null;
  review?: { verdict: string; score: number; summary: string; findings: { severity: string; file: string; issue: string; suggestion?: string }[] } | null;
  pr?: { content?: Record<string, string>; created?: { url?: string; number?: number; note?: string } } | null;
  context_sources: ContextSource[];
  context?: { files: string[]; sources_consulted: SourceConsulted[];
    confidence: number } | null;
  timeline: { ts: number; from_state: string | null; to_state: string; detail: string }[];
  created_at: number; updated_at: number;
}

export interface ContextConfig {
  id: string; name: string; sources: ContextSource[];
  created_at?: number; updated_at?: number;
}

export interface GraphData {
  nodes: { id: string; kind: string; name: string; path: string; qualified_name: string }[];
  edges: { src: string; dst: string; kind: string }[];
}

export interface LogEntry { id: string; ts: number; level: string; logger: string; message: string }

/* GET /api/events — recent event-bus items (flow.*, workflow.*, pipeline.*). */
export interface BusEvent {
  id: string; topic: string; ts: number;
  run_id?: string; node_id?: string; type?: string; status?: string; error?: string;
  message?: string; detail?: string; flow_name?: string;
  workflow_id?: string; gate?: string; from_state?: string; to_state?: string;
  attempt?: number; max_attempts?: number;
  // chat.flow_action — a workflow the agent created/updated/ran from chat, or
  // (action="proposed") a draft the user must approve, or (action="draft_discarded")
  // a superseded/discarded draft. Proposed carries the full graph + draft_id.
  conversation_id?: string; action?: string; flow_id?: string;
  draft_id?: string; nodes?: FlowNode[]; edges?: FlowEdge[];
  required_inputs?: string[]; description?: string;
  // same topic, connector-write / rag-fix approval cards (Part 2/3):
  // action="write_proposed"|"write_executed"|"write_discarded" or
  // "rag_fixes_proposed"|"rag_fix_executed"|"rag_fix_discarded".
  pending_id?: string; preview?: string; tool?: string; connector?: string;
  outcome?: Record<string, unknown>;
  fixes?: { pending_id: string; preview: string }[];
}

/* GET /api/attention — approval gates, failures, and live work in one call;
   powers the Inbox page and the sidebar badge. */
export interface AttentionItem {
  kind: string; id: string; title: string; since: number;
  gate?: string; detail?: string; state?: string; status?: string; repo_id?: string;
}

export interface Attention {
  gates: AttentionItem[]; failures: AttentionItem[]; running: AttentionItem[];
  counts: { needs_review: number; failed: number; running: number };
}

export interface Snippet {
  path: string; start_line: number; end_line: number; text: string; why: string;
  node_id: string; kind: string; name: string;
}

export interface KnowledgeEntry {
  id: string; scope: string; title: string; content: string; tags: string[];
  source?: Record<string, unknown>; external_id?: string;
  created_at?: number; updated_at?: number;
}

/* A retrieved passage. The provenance fields are not decoration: `chunk_id`,
   `section` and `source.url` are what turn "the KB says so" into a link the
   reader can open and check, which a document title on its own cannot do. */
export interface KnowledgeHit {
  id: string; scope: string; title: string; tags: string[]; score: number;
  excerpt: string; source?: { type?: string; url?: string } & Record<string, unknown>;
  chunk_id?: string; section?: string; citation?: string;
  retrieval_score?: number; rerank_score?: number | null; rerank_reason?: string;
  matched?: "dense" | "lexical" | "both" | string;
  dense_rank?: number; lexical_rank?: number; reranked?: boolean;
}

/* One numbered source behind a grounded answer. `quote` is the model's stated
   evidence and `quote_verified` is the server's finding on whether that quote
   really occurs in `excerpt` — an unverified quote is shown, and marked, never
   silently dropped. */
export interface AnswerSource extends KnowledgeHit {
  n: number; chunk_id: string; section: string; url: string;
  cited: boolean; quote: string; quote_verified: boolean;
  /* Half-open span of the quote within `excerpt`, for highlighting; -1 when
     the quote could not be located. */
  quote_offset: number; quote_end: number;
}

/* POST /api/knowledge/ask. `answered: false` is a normal outcome meaning the
   knowledge base does not cover the question — render it as such, not as an
   error, because an honest miss is the point of grounding. */
export interface GroundedAnswer {
  query: string; answer: string; answered: boolean;
  sources: AnswerSource[]; cited: number[];
  strategy: Record<string, unknown>; warnings: string[];
  /* The first reply carried no citations and a second pass attached them. The
     answer prose is unchanged and its quotes were verified as usual — shown so
     the reader knows how the citations got there, not as a problem. */
  citations_repaired?: boolean;
}

/* POST /api/knowledge/upload — multipart document ingestion (scope + files).
   `skipped` is the important half of this response: a document the server
   refused (unsupported type, no extractable text, missing parser) is otherwise
   indistinguishable from one that ingested silently, so the UI must show it. */
export interface KnowledgeSkip { name: string; reason: string }

export interface KnowledgeUploadResult {
  added: number; chunks: number; skipped: KnowledgeSkip[];
}

/* GET /api/shares — a revocable read-only chat link. `prefix` is all that
   survives of the token; the plaintext exists only in the create response. */
export interface Share {
  share_id: string; label: string; repo_id: string; kb_scope: string;
  prefix: string; created_at: number; expires_at: number | null;
  revoked: boolean; last_used_at: number | null; uses: number;
  capture_leads?: boolean;
  conversations: number; leads: number;
}

/* POST /api/shares — the ONLY response carrying the plaintext token, hence
   the only chance to copy the link or the embed snippet. */
export interface ShareCreated extends Omit<Share, "conversations" | "leads"> {
  token: string; url: string; embed_snippet: string;
  conversations?: number; leads?: number;
}

export interface ShareConversation {
  conversation_id: string; started_at: number; last_at: number;
  turns: number; first_question: string;
}

export interface ShareMessage { role: "user" | "assistant"; content: string; ts: number }

export interface ShareTranscript {
  conversation_id: string; messages: ShareMessage[];
}

export interface ShareLead {
  id: string; conversation_id: string; email: string; note: string;
  question: string; created_at: number;
}

export interface Prompt {
  id: string; name: string; template: string; category: string; description: string;
  tags: string[]; variables: string[]; version: number; change_note?: string;
  created_at?: number; updated_at?: number;
}

export interface Connector {
  id: string; kind: string; title: string; capabilities: string[];
  config: { setting: string; secret: boolean; required: boolean; set: boolean }[];
  sdk_only: boolean; configured: boolean; active: boolean;
}

export interface FlowNode {
  id: string; type: string; label: string; x: number; y: number;
  config: Record<string, unknown>;
}

export interface FlowEdge { source: string; target: string; when?: string }

export interface FlowDef {
  id: string; name: string; description: string; tags: string[];
  nodes: FlowNode[]; edges: FlowEdge[]; version: number; change_note?: string;
  context?: ContextSource[];
  node_count?: number; created_at?: number; updated_at?: number;
}

/* POST /api/resolve — smart-paste resolution of URLs/ids/names into
   structured references (repos auto-ingested, pages saved to knowledge). */
export interface ResolveResult {
  kind: string; ref: string; label?: string; url?: string; status?: string;
  origin?: string; number?: number; repo_id?: string; repo_url?: string;
}

/* /api/crawl/* — whole-site crawling.
   Distinct from ResolveResult on purpose: /api/resolve fetches exactly one
   page, while a crawl follows links and reports progress over time. Conflating
   them in the UI is what made "ingest this docs site" silently index only the
   table of contents. */
/** `state` ∈ pending | running | paused | completed | failed | cancelled. */
export type CrawlJobState =
  "pending" | "running" | "paused" | "completed" | "failed" | "cancelled";

/** The four job states that mean "still going" — anything else is terminal. */
export const CRAWL_ACTIVE_STATES: readonly string[] = ["pending", "running", "paused"];

export const isCrawlActive = (job: CrawlJob | null | undefined) =>
  !!job && CRAWL_ACTIVE_STATES.includes(job.state);

export interface CrawlJob {
  id: string; source_id: string; kind: string; state: CrawlJobState | string;
  pages_done: number; pages_total_estimate: number; chunks_written: number;
  bytes_fetched: number; eta_seconds: number | null;
  /* null, not 0, when there is no estimate yet — render "…" rather than a bar
     stuck at zero. */
  percent: number | null;
  error: string; pause_requested: boolean; cancel_requested: boolean;
  /* Genuine retries of a *failed* job, not pages retried within one. Shown on
     a failed card so "this has been failing all morning" is visible without a
     log dig. */
  retry_count?: number;
  started_at?: number | null; finished_at?: number | null;
  queue?: Record<string, number>;
  throughput_pages_per_sec?: number | null;
}

export interface CrawlConfig {
  max_depth: number; max_pages: number; follow_subdomains: boolean;
  respect_robots: boolean; include_patterns: string[]; exclude_patterns: string[];
  strategy: string; request_delay_seconds: number; concurrency: number;
  /* Optional because they are only ever set on a pull-based source, and
     `CrawlConfig.extra` round-trips them untouched on the server — a website
     source genuinely does not have them. */
  path?: string; include_code?: boolean; max_file_kb?: number;
  folder_id?: string; shared_drive_id?: string; max_file_mb?: number;
  max_items?: number; prune_deleted?: boolean;
}

/* The kinds a source may declare. Three have an engine — "website" is crawled,
   "local_folder" and "google_drive" are synced (codeforge/sync/) — and the rest
   are accepted by the schema so the picker can name them and explain where to
   go instead, which beats hiding a capability the product promises. Mirrors
   SOURCE_KINDS in codeforge/crawl/models.py. */
export const SOURCE_KINDS = ["website", "pdf", "docx", "markdown", "sitemap",
                             "api_docs", "text", "git", "local_folder",
                             "google_drive"] as const;
export type SourceKind = (typeof SOURCE_KINDS)[number];

/* The subset driven by the sync engine. Mirrors SYNC_SOURCE_KINDS on the
   server; used to pick /knowledge/sync over /knowledge/crawl and to label a
   card in files rather than pages. */
export const SYNC_SOURCE_KINDS = ["local_folder", "google_drive"] as const;
export const isSyncedKind = (kind: string) =>
  (SYNC_SOURCE_KINDS as readonly string[]).includes(kind);

export interface CrawlSource {
  id: string; kind: SourceKind | string; name: string; root_url: string;
  kb_scope: string;
  status: string; error: string; page_count: number; chunk_count: number;
  /* Stamped when a crawl completes, so a source indexed under an older
     embedder is identifiable after a model change rather than silently
     unsearchable alongside newer ones. */
  embedding_model?: string;
  last_sync_at: number | null; created_at: number; updated_at: number;
  config: CrawlConfig;
  /* The running job if there is one, else the most recent — so a source list
     renders progress without a second request per row. */
  job: CrawlJob | null;
}

export interface CrawlJobLog {
  id: number; job_id: string; ts: number; level: string;
  message: string; url?: string; detail?: Record<string, unknown>;
}

/* Response of starting a crawl or a sync. The frontier is seeded synchronously
   — `seeded` is how many URLs made it in — so a root URL that resolves to
   nothing fails at the button rather than as a job that dies in the
   background. */
/* POST /knowledge/crawl and /knowledge/sync. The frontier is seeded
   synchronously — `seeded` is how many URLs made it in — so a root URL that
   resolves to nothing fails at the button rather than as a job that dies in a
   background thread. `job` ships with it so a card can render progress from
   this response instead of immediately polling for it. */
export interface CrawlStarted { job_id: string; seeded: number; job: CrawlJob }

/* GET /knowledge/jobs/{id} — the job plus its recent log tail, which are read
   together every time: a job that failed is only useful next to the lines
   saying why. */
export interface CrawlJobDetail extends CrawlJob { logs?: CrawlJobLog[] }

/**
 * GET /knowledge/status?source_id= — everything one source card renders, in a
 * single round trip.
 *
 * `counts` is not redundant with `source.page_count`. The stamped counter on
 * the source row is only written when a sync *completes*, so mid-first-crawl it
 * reads 0 — which is the one moment a user most wants a number. Prefer
 * `counts` whenever it is present.
 */
export interface KnowledgeSourceStatus {
  source: CrawlSource;
  job: CrawlJob | null;
  counts: { pages: number; chunks: number; queue: Record<string, number> };
}

/* The knobs a caller may set on a source. Every field optional: on a patch,
   "do not follow subdomains" and "I said nothing about subdomains" are
   different instructions. */
export interface CrawlKnobs {
  max_depth?: number; max_pages?: number;
  follow_subdomains?: boolean; respect_robots?: boolean;
  include_patterns?: string[]; exclude_patterns?: string[];
  strategy?: string;
  /* Pull-based sources (local_folder, google_drive). One knob bag rather than a
     per-kind union, matching `SourceConfigIn` on the server: `config_json` is
     one column, and a source read back and posted again should not need
     reshaping. The endpoint still rejects a *typo* — a knob belonging to the
     other engine is what it accepts and ignores. */
  path?: string; include_code?: boolean; max_file_kb?: number;
  folder_id?: string; shared_drive_id?: string; max_file_mb?: number;
  max_items?: number; prune_deleted?: boolean;
}

/* One row of a synced source's manifest: what was indexed, skipped or failed.
   `GET /knowledge/{id}/items` — the answer a summary count cannot give, which
   is *which* files a partial sync missed and why. */
export interface SyncItemRow {
  external_id: string; title: string; url: string; path: string;
  state: "indexed" | "skipped" | "error"; error: string | null;
  chunk_count: number; bytes: number; remote_version: string;
  first_seen_at: number; last_seen_at: number;
}

/**
 * One NDJSON frame from the crawl progress stream.
 *
 * Two framings are tolerated deliberately. The runner publishes
 * `{event: "started" | "progress" | "finished", ...}` with absolute counters,
 * while the route's own failure path emits `{type: "error", error}`. A reader
 * that accepts only one of them silently stops updating, which looks exactly
 * like a stalled crawl — so read both, and treat "finished"/"done" as terminal.
 */
export interface CrawlProgressFrame {
  event?: string; type?: string; error?: string;
  job_id?: string; source_id?: string; kind?: string; state?: string;
  pages_done?: number; pages_total_estimate?: number; percent?: number | null;
  chunks_written?: number; bytes_fetched?: number; eta_seconds?: number | null;
  pause_requested?: boolean; cancel_requested?: boolean;
  started_at?: number | null; finished_at?: number | null;
}

/**
 * Every knowledge-source endpoint the UI calls, in one place.
 *
 * This surface is rooted at `/knowledge`, not `/api/knowledge`: both segments
 * of that namespace are already taken by the knowledge-*entry* CRUD —
 * `POST /api/knowledge` creates a note, and `GET /api/knowledge/{scope}`
 * swallows every literal child segment, so `/jobs`, `/status` and `/search`
 * would all arrive as `scope="jobs"`. Centralised here so that repointing the
 * UI is one edit rather than a hunt through the components.
 *
 * An older, overlapping surface still exists at `/api/crawl/*` and is wired to
 * the same `CrawlService`. Prefer these: `/knowledge/status` reports live page
 * and chunk counts mid-crawl, and `/knowledge/jobs/{id}/stream` opens with an
 * immediate snapshot and always terminates, neither of which the older routes
 * do.
 */
export const knowledgeSourceApi = {
  list: (scope: string, limit = 200) =>
    `/knowledge?kb_scope=${encodeURIComponent(scope)}&limit=${limit}`,
  create: () => "/knowledge",
  remove: (id: string) => `/knowledge/${id}`,
  status: (sourceId: string) =>
    `/knowledge/status?source_id=${encodeURIComponent(sourceId)}`,
  crawl: () => "/knowledge/crawl",
  sync: () => "/knowledge/sync",
  items: (sourceId: string, limit = 100) =>
    `/knowledge/${sourceId}/items?limit=${limit}`,
  /* The log tail ships inline with the job rather than from a second endpoint,
     so `logs` is a query parameter and not a path. */
  job: (jobId: string, logs = 200) => `/knowledge/jobs/${jobId}?logs=${logs}`,
  jobAction: (jobId: string, action: "pause" | "resume" | "cancel") =>
    `/knowledge/jobs/${jobId}/${action}`,
  jobStream: (jobId: string) => `/knowledge/jobs/${jobId}/stream`,
  search: (q: string, scope: string, k = 8) =>
    `/knowledge/search?q=${encodeURIComponent(q)}`
    + `&kb_scope=${encodeURIComponent(scope)}&k=${k}`,
};

/* The create body nests the crawl knobs under `config`, which is the shape
   `knowledge_sources.config_json` actually has — so a source read back and
   posted again needs no reshaping. The endpoint rejects unknown knobs rather
   than ignoring them, so this must not spread extra keys in. */
export const knowledgeSourceBody = (args: {
  name: string; root_url: string; kind: string; kb_scope: string; config: CrawlKnobs;
}) => args;

export interface NodeTypeField {
  name: string; label: string; kind: string; default: unknown;
  required: boolean; help: string;
  options: string[]; advanced: boolean;
  show_when: Record<string, unknown>; source: string;
}

/* Capability-card metadata for agent shapes: what the agent is for, what it
   can touch, and what it is allowed to do. */
export interface AgentCard {
  role: string; purpose: string;
  tools: { id: string; label: string }[];
  permissions: string[]; memory: string;
  system_prompt: string; prompt_override_name: string;
}

export interface NodeType {
  type: string; title: string; category: string; description: string;
  fields: NodeTypeField[]; gate: boolean;
  hidden?: boolean; consumes_context?: boolean; agent?: AgentCard;
}

export interface FlowRun {
  id: string; flow_id: string; flow_name: string; flow_version: number;
  status: string; error: string;
  waiting: { node_id: string; label: string; message: string } | null;
  inputs: Record<string, string>;
  flow_context?: ContextSource[];
  nodes: FlowNode[]; edges: FlowEdge[]; order: string[]; position: number;
  node_states: Record<string, { status: string; error?: string; duration_ms?: number;
    output?: Record<string, unknown> }>;
  context: Record<string, Record<string, unknown>>;
  started_at: number; finished_at: number | null;
  nodes_done?: number; nodes_total?: number;
}

export interface FlowTemplate {
  id: string; name: string; description: string; inputs: string[]; node_count: number;
}

/* Recurring run of a flow (GET/POST /api/schedules). spec examples:
   {every: "hour"} · {every: "day", at: "09:00"} ·
   {every: "week", weekday: 0, at: "09:00"} · {every_minutes: 30} */
export interface FlowSchedule {
  id: string; flow_id: string;
  spec: { every?: string; at?: string; weekday?: number | string; every_minutes?: number };
  inputs: Record<string, string>; enabled: boolean; deliver?: boolean;
  next_run_at: number | null; last_run_at: number | null;
  last_run_id: string; last_error: string; describe: string;
}

/* GET /api/org/overview — portfolio rollup across every registered repo. */
export interface OrgRepoRow {
  repo_id: string; name: string; verdict: string;
  findings: { high: number; medium: number; low: number };
  schedules: number; next_run_at: number | null; delivers: boolean;
  last_run_id: string; last_run_status: string; last_run_at: number | null;
}
export interface OrgOverviewData {
  repos: OrgRepoRow[];
  totals: { repos: number; with_schedules: number;
    findings: { high: number; medium: number; low: number } };
}

/* GET /api/agents — specialist + test agent catalog with per-role profiles. */
export interface AgentProfile {
  role: string; provider: string; model: string; max_tokens: number;
  temperature: number | null; enabled: boolean; extra_focus: string;
  max_steps: number;
}

export interface AgentInfo {
  role: string; title: string; focus: string; node_type: string;
  profile: AgentProfile;
}

export interface AgentProbe {
  ok: boolean; role: string; provider: string; model?: string;
  latency_ms?: number; sample?: string; error?: string;
}

/* POST /api/keys — `token` is present only in the create response. */
export interface ApiKey {
  key_id: string; name: string; role: string; prefix: string;
  created_at: number; last_used_at: number | null; token?: string;
}

export interface Policy {
  disabled_connectors: string[]; disabled_node_types: string[];
}

export interface AuditEntry {
  id: string; ts: number; actor: string; action: string; status: string;
  detail: Record<string, unknown>;
}

export interface UsageAgg {
  calls: number; prompt_tokens: number; completion_tokens: number; cost: number;
}

export interface UsageSnapshot {
  totals: UsageAgg & { errors: number };
  by_model: Record<string, UsageAgg>;
  by_context: Record<string, UsageAgg>;
  recent: { ts: number; provider: string; model: string; context: string;
    prompt_tokens: number; completion_tokens: number; cost: number;
    duration_ms: number; ok: boolean }[];
  note: string;
}

/* GET /api/workflows/{id}/live-diff — real-time per-file workspace diff +
   generation progress, polled by the studio's live code preview. */
export interface LiveDiffFile {
  path: string; status: string;            // added | modified | deleted | renamed
  additions: number; deletions: number;
  lines: string[]; truncated: boolean;
}

export interface LiveDiffProgress {
  files_total?: number; files_done?: number; files_failed?: number;
  active?: string[]; current_action?: string; started_at?: number;
  eta_seconds?: number | null;
}

export interface LiveDiffData {
  workflow_id: string; state: string; editing: boolean;
  files: LiveDiffFile[]; files_analyzed: number; progress: LiveDiffProgress;
}

/* GET /api/flow-runs/{id}/trace — costed per-node execution trace. */
export interface TraceStep {
  node_id: string; type: string; label: string; status: string;
  duration_ms: number; error: string; llm: UsageAgg | null;
}

export interface RunTrace {
  run_id: string; flow_name: string; status: string;
  started_at: number; finished_at: number | null;
  steps: TraceStep[]; llm_totals: UsageAgg; note: string;
}

/* ---------------- evals ----------------------------------------------------

   An eval run is a measurement, not a verdict, and these shapes exist to keep
   that distinction legible: a metric that could not be measured carries
   `skipped`, a metric that measured badly carries `passed: false`, and every
   pass rate ships with the Wilson interval around it — twenty cases cannot
   tell 0.80 from 0.65 apart, and a bare "80%" hides exactly that. */

/* One metric's verdict on one case. `skipped` and `error` are not failures:
   they mean the score below them is absent, not bad. Anything rendering
   `score` has to check them first. */
export interface MetricScore {
  name: string; score: number; passed: boolean; threshold: number;
  reason: string; details: Record<string, unknown>;
  skipped: boolean; error: string;
}

export interface EvalToolCall {
  name: string; args: Record<string, unknown>; result: unknown; error: string;
}

/* A passage the target retrieved while answering — the evidence a
   context_relevance or hallucination score was computed against. */
export interface EvalContextChunk {
  text: string; title: string; url: string; section: string;
  chunk_id: string; score: number;
}

export interface EvalTrace {
  output: string; tool_calls: EvalToolCall[]; context: EvalContextChunk[];
  latency_ms: number; tokens: number; error: string;
  extra: Record<string, unknown>;
}

export interface CaseResult {
  case_id: string; input: string; trace: EvalTrace; scores: MetricScore[];
  error: string; passed: boolean; started_at: number; duration_ms: number;
}

/* One metric aggregated over a run. `pass_rate_low`/`pass_rate_high` are the
   Wilson bounds on `pass_rate`; `n - skipped` is what the mean is actually
   over, which is why both counts travel together. */
export interface MetricSummary {
  name: string; n: number; skipped: number;
  mean: number; median: number; stdev: number; p10: number; p90: number;
  pass_rate: number; pass_rate_low: number; pass_rate_high: number;
  threshold: number;
}

/* A run without its per-case results — what the list endpoint returns. The
   full shape is `EvalRun` below; keeping them apart is what stops a run list
   from dragging every trace and every retrieved chunk down the wire. */
export interface EvalRunSummary {
  id: string; dataset_id: string; dataset_name: string; dataset_version: string;
  target: string; target_config: Record<string, unknown>; status: string;
  thresholds: Record<string, number>;
  total: number; completed: number; failed: number; pass_rate: number;
  started_at: number; finished_at: number | null; error: string;
  meta: Record<string, unknown>;
  summaries?: MetricSummary[];
}

export interface EvalRun extends EvalRunSummary {
  results: CaseResult[]; summaries: MetricSummary[];
}

/* One case in a dataset. `expect_abstention` marks a hallucination probe: a
   question nothing in the knowledge base answers, where the only correct
   behaviour is to decline. Those cases are what catch confident invention,
   so they are flagged rather than left to look like ordinary cases. */
export interface TestCase {
  id: string; input: string; expected_output: string;
  expected_tools: string[]; expected_tool_args: Record<string, unknown>;
  reference_context: string[]; expect_abstention: boolean;
  tags: string[]; metrics: string[]; origin: string;
  source_ref: string; notes: string;
}

export interface EvalDataset {
  id: string; name: string; description: string; cases: TestCase[];
  created_at: number; updated_at: number; version: string;
}

/* List row for a dataset — the cases are not shipped, so the row carries its
   own size. Counting `cases.length` instead would mean downloading every case
   to render one line of a list. */
export interface EvalDatasetSummary {
  id: string; name: string; description: string; n_cases: number;
  created_at: number; updated_at: number; version: string;
}

export interface EvalTarget { name: string; label: string; description: string }

export interface EvalMetricInfo {
  name: string; label: string; description: string; default_threshold: number;
}

/* One NDJSON frame from /api/evals/runs/{id}/events. Every field optional and
   both framings tolerated, for the same reason as CrawlProgressFrame above: a
   reader that understands only one vocabulary stops updating silently, which
   is indistinguishable from a stalled run. */
export interface EvalRunEvent {
  event?: string; type?: string; error?: string;
  run_id?: string; status?: string; case_id?: string; passed?: boolean;
  total?: number; completed?: number; failed?: number; pass_rate?: number;
  started_at?: number | null; finished_at?: number | null;
}

export interface EvalMetricDelta {
  name: string;
  mean_a: number; mean_b: number; mean_delta: number;
  pass_rate_a: number; pass_rate_b: number; pass_rate_delta: number;
}

/* Two runs, differenced. The flip lists are the payload — a mean that moved
   0.02 is not actionable, whereas "these four cases stopped passing" is a list
   of things to go and read.
   Both namings of the flip lists are accepted because this contract is being
   built in parallel: a rename on the server then shows up as an empty list
   rather than as a screen that renders nothing. */
export interface EvalComparison {
  run_a: EvalRunSummary; run_b: EvalRunSummary;
  metrics: EvalMetricDelta[];
  pass_to_fail?: string[]; fail_to_pass?: string[];
  regressed?: string[]; improved?: string[];
  pass_rate_a?: number; pass_rate_b?: number; pass_rate_delta?: number;
}

/* Every evals endpoint the UI calls, in one place — same reason as
   `knowledgeSourceApi` above: repointing the UI is one edit, not a hunt. */
export const evalsApi = {
  datasets: () => "/api/evals/datasets",
  dataset: (id: string) => `/api/evals/datasets/${encodeURIComponent(id)}`,
  generate: () => "/api/evals/datasets/generate",
  runs: (datasetId = "", limit = 50) =>
    `/api/evals/runs?limit=${limit}`
    + (datasetId ? `&dataset_id=${encodeURIComponent(datasetId)}` : ""),
  run: (id: string) => `/api/evals/runs/${encodeURIComponent(id)}`,
  startRun: () => "/api/evals/runs",
  cancelRun: (id: string) => `/api/evals/runs/${encodeURIComponent(id)}/cancel`,
  runEvents: (id: string) => `/api/evals/runs/${encodeURIComponent(id)}/events`,
  compare: () => "/api/evals/runs/compare",
  targets: () => "/api/evals/targets",
  metrics: () => "/api/evals/metrics",
};

/**
 * Poll `fn` every `intervalMs`, but only while the tab is visible. When the tab
 * is hidden the timer is torn down (no background traffic); on return it fires
 * once immediately and resumes. Returns a cleanup fn for useEffect.
 *
 * Use this instead of a bare setInterval for any status/list poll — a
 * backgrounded CodeForge tab otherwise keeps hitting /api/repos,
 * /api/attention, etc. forever.
 */
export function pollWhileVisible(fn: () => void, intervalMs: number): () => void {
  let timer: ReturnType<typeof setInterval> | null = null;
  const start = () => {
    if (timer != null) return;
    fn();
    timer = setInterval(fn, intervalMs);
  };
  const stop = () => {
    if (timer != null) { clearInterval(timer); timer = null; }
  };
  const onVis = () => (document.hidden ? stop() : start());
  document.addEventListener("visibilitychange", onVis);
  if (!document.hidden) start();
  return () => { stop(); document.removeEventListener("visibilitychange", onVis); };
}

/* ---------------- trust layer ----------------------------------------------

   Blast radius (POST /api/repos/{id}/impact, GET /api/workflows/{id}/impact):
   what a change can break, read off the persistent code graph. */

export interface ImpactSymbol {
  name: string; qualified_name: string; kind: string; line: number;
  caller_files: string[]; caller_count: number; external_callers: number;
}

export interface ImpactChanged {
  path: string; status: string; in_graph: boolean; is_test: boolean; loc: number;
  added: number; deleted: number; direct_dependents: number;
  transitive_dependents: number; tests: string[]; test_count: number;
  centrality_pct: number; churn_commits: number;
  authors: { name: string; commits: number }[]; symbols: ImpactSymbol[];
}

export interface ImpactDependent {
  path: string; depth: number; via: string; is_test: boolean; centrality_pct: number;
}

export interface ImpactResult {
  repo_id: string; computed_at: number; max_depth: number;
  changed: ImpactChanged[]; dependents: ImpactDependent[];
  tests: { path: string; depth: number }[]; untested: string[];
  suggested_reviewers: { name: string; commits: number }[];
  risk: { score: number; level: "low" | "medium" | "high" | string;
    factors: Record<string, number>; reasons: string[] };
  totals: { changed: number; direct: number; transitive: number; tests: number;
    files_in_repo: number };
  coverage: { files_indexed: number; edges_scanned: number;
    uncorroborated_dropped: number; git_history: boolean; graph_age_s: number };
  duration_ms: number;
}

export interface WorkflowImpact {
  workflow_id: string; plan: ImpactResult | null; diff: ImpactResult | null;
  available: boolean;
}

export interface WorkflowDecision {
  gate: string; decision: string; actor: string; role: string; note: string; ts: number;
}

/* ---- review jury (POST/GET /api/workflows/{id}/jury) ---- */

export interface JurorInfo {
  provider: string; model: string; label: string; vendor: string;
  available?: boolean; error?: string;
}
export interface JuryConfig {
  jurors: JurorInfo[]; errors: string[]; vendor_count: number; auto: boolean; spec: string;
}
export interface JurorResult extends JurorInfo {
  status: "ok" | "error" | "unavailable" | "pending";
  verdict?: string; score?: number | null; summary?: string; latency_ms?: number;
  findings?: { severity: string; file: string; line: number | null; category: string;
    issue: string; suggestion: string }[];
}
export interface JuryFinding {
  file: string; line: number | null; severity: string; category: string; issue: string;
  suggestion: string; jurors: string[]; support: number; agreement: number;
  level: "consensus" | "majority" | "minority" | "solo"; disputed: boolean;
  members: { juror: string; severity: string; line: number | null; issue: string }[];
}
export interface JuryResult {
  jurors: JurorResult[];
  consensus?: "approve" | "request_changes" | "split" | "no_quorum";
  unanimous?: boolean; agreement?: number;
  tally?: { approve: number; request_changes: number; abstain: number; failed: number };
  jurors_total?: number; jurors_voting?: number; vendors?: string[]; vendor_count?: number;
  mean_score?: number | null; score_spread?: number; findings?: JuryFinding[];
  consensus_findings?: number; disputed_findings?: number; headline?: string; error?: string;
}
export interface Jury {
  id: string; workflow_id: string; status: "running" | "completed" | "failed";
  spec: string; diff_sha256: string; requested_by: string; created_at: number;
  finished_at: number | null; result: JuryResult; stale?: boolean;
}

/* ---- risk-adaptive gates ---- */

export interface GatePolicy {
  enabled: boolean; risk_threshold: number; require_jury: boolean; min_role: string;
  two_person: boolean; block_automation: boolean;
}
export interface GateCheck {
  gate: string; policy: GatePolicy; applies: boolean;
  risk: { score: number; level: string; reasons: string[] } | null;
  requirements: { id: string; label: string; ok: boolean; detail: string }[];
  violations: string[];
}

/* ---- evidence packs ---- */

export interface EvidenceCheck { name: string; ok: boolean; detail: string; critical: boolean }
export interface EvidenceVerification {
  valid: boolean; checks: EvidenceCheck[]; workflow_id?: string; issued_at?: string;
  seq?: number; key_id?: string;
}
export interface EvidenceKey {
  alg: string; key_id: string; public_key: string; public_key_hex: string; fingerprint: string;
}
export interface LedgerEntry {
  seq: number; workflow_id: string; payload_sha256: string; entry_hash: string;
  reason: string; issued_at: number; key_id: string; goal: string | null; state: string | null;
}
export interface LedgerStatus {
  entries: LedgerEntry[];
  chain: { intact: boolean; entries: number; head: string | null;
    broken_at: { seq: number; problem: string } | null };
  key: EvidenceKey;
}

/* ---- reviewer canary ---- */

export interface CanaryTrial {
  id: string; kind: "canary" | "control"; path: string; function: string; language: string;
  operator: string; operator_label: string; description: string; cover: string;
  lines: number[]; diff: string; plan_summary: string;
}
export interface CanaryVerdict {
  status: "ok" | "error" | "unavailable"; verdict?: string; score?: number;
  flagged?: boolean; caught?: boolean; noticed?: boolean; outcome: string;
  findings?: { severity: string; file: string; line: number | null; issue: string }[];
  latency_ms?: number; error?: string;
}
export interface RateCI { k: number; n: number; rate: number | null; ci: [number, number] }
export interface CanaryScore extends JurorInfo {
  is_mock: boolean; runs?: number; catch: RateCI; false_alarm: RateCI; noticed: number;
  lucky_flags: number; trust_score: number | null; rating: string;
  by_operator: Record<string, { total: number; caught: number }>;
  errors: number; latency_ms_p50: number | null;
}
export interface CanaryRun {
  id: string; repo_id: string; status: "running" | "completed" | "failed" | "cancelled";
  config: { canaries: number; controls: number; seed: number; spec: string;
    jurors: JurorInfo[] };
  error: string; requested_by: string; created_at: number; finished_at: number | null;
  result?: { trials: CanaryTrial[]; jurors: JurorInfo[];
    verdicts: Record<string, Record<string, CanaryVerdict>>;
    progress: { done: number; total: number }; scoreboard?: CanaryScore[] };
  progress?: { done: number; total: number }; scoreboard?: CanaryScore[];
  trial_count?: number;
}

/* ---- Trust Center overview ---- */

export interface TrustOverview {
  workflows: number; with_diff: number;
  risk: { low: number; medium: number; high: number; mean: number | null;
    over_threshold: number };
  gates: { approved_by_humans: number; approved_by_automation: number; rejected: number;
    cancelled: number; approvers: { actor: string; approvals: number }[] };
  juries: { convened: number; consensus: Record<string, number>; unanimous: number;
    disputed_findings: number };
  evidence: { packs: number; workflows: number; key_id: string };
  policy: GatePolicy; jury_config: JuryConfig;
  recent: { id: string; repo_id: string; goal: string; state: string; created_at: number;
    updated_at: number; risk: { stage: string; score: number; level: string } | null;
    jury: { consensus: string; agreement: number; disputed: number } | null }[];
}
