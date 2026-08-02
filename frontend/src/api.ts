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
};

export interface Repo {
  id: string; name: string; url: string; local_path: string; default_branch: string;
  last_indexed_commit: string | null;
  graph?: { total_nodes: number; total_edges: number; nodes: Record<string, number>; edges: Record<string, number> };
  embeddings?: number;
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

export interface KnowledgeHit {
  id: string; scope: string; title: string; tags: string[]; score: number;
  excerpt: string; source?: Record<string, unknown>;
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
}

/* The kinds a source may declare. Only "website" has a crawler behind it
   today; the rest are accepted by the schema so the picker can name them and
   explain where to go instead, which beats hiding a capability the product
   promises. Mirrors SOURCE_KINDS in codeforge/crawl/models.py. */
export const SOURCE_KINDS = ["website", "pdf", "docx", "markdown", "sitemap",
                             "api_docs", "text", "git"] as const;
export type SourceKind = (typeof SOURCE_KINDS)[number];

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
