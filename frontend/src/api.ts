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

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const token = getApiToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const resp = await fetch(`${BASE}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!resp.ok) throw new Error(`${resp.status}: ${await resp.text()}`);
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
        reject(new Error(`${xhr.status}: ${xhr.responseText}`));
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
    if (!resp.ok || !resp.body) throw new Error(`${resp.status}: ${await resp.text()}`);
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const line of lines) {
        if (line.trim()) onEvent(JSON.parse(line));
      }
    }
    if (buf.trim()) onEvent(JSON.parse(buf));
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
export interface CrawlJob {
  id: string; source_id: string; kind: string; state: string;
  pages_done: number; pages_total_estimate: number; chunks_written: number;
  bytes_fetched: number; eta_seconds: number | null;
  /* null, not 0, when there is no estimate yet — render "…" rather than a bar
     stuck at zero. */
  percent: number | null;
  error: string; pause_requested: boolean; cancel_requested: boolean;
  started_at?: number | null; finished_at?: number | null;
  queue?: Record<string, number>;
  throughput_pages_per_sec?: number | null;
}

export interface CrawlConfig {
  max_depth: number; max_pages: number; follow_subdomains: boolean;
  respect_robots: boolean; include_patterns: string[]; exclude_patterns: string[];
  strategy: string; request_delay_seconds: number; concurrency: number;
}

export interface CrawlSource {
  id: string; kind: string; name: string; root_url: string; kb_scope: string;
  status: string; error: string; page_count: number; chunk_count: number;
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
