/**
 * CodeForge TypeScript SDK — zero-dependency fetch client.
 *
 *   import { CodingAgentClient } from "@codeforge/sdk";
 *   const agent = new CodingAgentClient({ baseUrl: "http://localhost:8100" });
 *   const repo = await agent.ingest("https://github.com/org/repo");
 *   const wf = await agent.plan(repo.id, "Fix ticket ABC-123");
 *   await agent.approvePlan(wf.id);   // after a human reads the plan
 */

export interface RepoRecord {
  id: string;
  name: string;
  url: string;
  local_path: string;
  default_branch: string;
  run?: PipelineRun;
}

export interface PipelineRun {
  id: string | null;
  repo_id?: string;
  status: string;
  total_files?: number;
  completed?: number;
  failed?: number;
  skipped?: number;
  remaining?: number;
  percent?: number;
  current_file?: string;
  current_stage?: string;
  elapsed_seconds?: number;
  eta_seconds?: number | null;
  throughput_files_per_min?: number | null;
  queue_size?: number;
}

export interface Workflow {
  id: string;
  repo_id: string;
  goal: string;
  state: string;
  plan?: Plan | null;
  diff_text?: string | null;
  validation?: unknown;
  review?: unknown;
  pr?: { content?: Record<string, string>; created?: { url?: string } } | null;
  timeline: Array<{ ts: number; from_state: string | null; to_state: string; detail: string }>;
}

export interface Plan {
  summary: string;
  files_to_change: Array<{ path: string; action: string; reason: string; expected_impact?: string }>;
  risks: string[];
  test_strategy?: string;
  estimated_complexity?: string;
  confidence?: number;
}

/** Blast radius (subset of the fields the server returns). */
export interface ImpactResult {
  risk: { score: number; level: "low" | "medium" | "high"; reasons: string[] };
  totals: { changed: number; direct: number; transitive: number; tests: number };
  untested: string[];
  suggested_reviewers: Array<{ name: string; commits: number }>;
  dependents: Array<{ path: string; depth: number; via: string; is_test: boolean }>;
  [key: string]: unknown;
}

export interface Jury {
  id: string;
  workflow_id: string;
  status: "running" | "completed" | "failed";
  stale?: boolean;
  result: {
    consensus?: "approve" | "request_changes" | "split" | "no_quorum";
    unanimous?: boolean;
    agreement?: number;
    headline?: string;
    vendors?: string[];
    findings?: Array<{ file: string; line: number | null; severity: string; issue: string;
      jurors: string[]; support: number; level: string; disputed: boolean }>;
    [key: string]: unknown;
  };
}

export interface EvidencePack {
  payload: Record<string, unknown>;
  signature: { alg: "Ed25519"; key_id: string; public_key: string; payload_sha256: string;
    value: string; canonicalization: string };
}

export interface CanaryRun {
  id: string;
  repo_id: string;
  status: "running" | "completed" | "failed" | "cancelled";
  result?: { scoreboard?: Array<{ label: string; vendor: string; trust_score: number | null;
    rating: string; catch: { k: number; n: number; rate: number | null };
    false_alarm: { k: number; n: number; rate: number | null } }>;
    [key: string]: unknown };
  [key: string]: unknown;
}

export interface ClientOptions {
  baseUrl?: string;
  token?: string;
  fetchImpl?: typeof fetch;
}

export class CodeForgeError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export class CodingAgentClient {
  private baseUrl: string;
  private headers: Record<string, string>;
  private fetchImpl: typeof fetch;

  constructor(opts: ClientOptions = {}) {
    this.baseUrl = (opts.baseUrl ?? "http://127.0.0.1:8100").replace(/\/$/, "");
    this.headers = { "Content-Type": "application/json" };
    if (opts.token) this.headers["Authorization"] = `Bearer ${opts.token}`;
    this.fetchImpl = opts.fetchImpl ?? fetch;
  }

  private async req<T>(method: string, path: string, body?: unknown): Promise<T> {
    const resp = await this.fetchImpl(`${this.baseUrl}${path}`, {
      method,
      headers: this.headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!resp.ok) throw new CodeForgeError(resp.status, await resp.text());
    return (await resp.json()) as T;
  }

  // --- ingestion -------------------------------------------------------
  async ingest(repo: string, name = "", branch = ""): Promise<RepoRecord> {
    const key = /^(https?:\/\/|git@)/.test(repo) ? "url" : "local_path";
    const record = await this.req<RepoRecord>("POST", "/api/repos", { [key]: repo, name, branch });
    record.run = await this.req<PipelineRun>("POST", `/api/repos/${record.id}/runs`, { kind: "full" });
    return record;
  }

  sync(repoId: string): Promise<PipelineRun> {
    return this.req("POST", `/api/repos/${repoId}/sync`);
  }

  progress(runId: string): Promise<PipelineRun> {
    return this.req("GET", `/api/runs/${runId}`);
  }

  repos(): Promise<RepoRecord[]> {
    return this.req("GET", "/api/repos");
  }

  pauseRun(runId: string): Promise<PipelineRun> {
    return this.req("POST", `/api/runs/${runId}/pause`);
  }

  resumeRun(runId: string): Promise<PipelineRun> {
    return this.req("POST", `/api/runs/${runId}/resume`);
  }

  // --- knowledge ---------------------------------------------------------
  search(repoId: string, query: string, k = 8): Promise<unknown[]> {
    return this.req("POST", `/api/repos/${repoId}/search`, { query, k });
  }

  graph(repoId: string, center?: string, depth = 2): Promise<{ nodes: unknown[]; edges: unknown[] }> {
    const params = new URLSearchParams({ depth: String(depth) });
    if (center) params.set("center", center);
    return this.req("GET", `/api/repos/${repoId}/graph?${params}`);
  }

  // --- chat -----------------------------------------------------------------
  async chat(repoId: string, text: string, conversationId?: string): Promise<string> {
    if (!conversationId) {
      const convo = await this.req<{ id: string }>("POST", "/api/conversations", {
        repo_id: repoId,
        title: text.slice(0, 60),
      });
      conversationId = convo.id;
    }
    const out = await this.req<{ reply: string }>(
      "POST",
      `/api/conversations/${conversationId}/messages`,
      { text },
    );
    return out.reply;
  }

  // --- workflow (human-in-the-loop) ---------------------------------------
  plan(repoId: string, goal: string, ticketKey = ""): Promise<Workflow> {
    return this.req("POST", "/api/workflows", { repo_id: repoId, goal, ticket_key: ticketKey });
  }

  workflow(id: string): Promise<Workflow> {
    return this.req("GET", `/api/workflows/${id}`);
  }

  approvePlan(id: string): Promise<Workflow> {
    return this.req("POST", `/api/workflows/${id}/approve-plan`);
  }

  approveDiff(id: string): Promise<Workflow> {
    return this.req("POST", `/api/workflows/${id}/approve-diff`);
  }

  raisePr(id: string): Promise<Workflow> {
    return this.req("POST", `/api/workflows/${id}/approve-pr`);
  }

  reject(id: string, reason = ""): Promise<Workflow> {
    return this.req("POST", `/api/workflows/${id}/reject`, { reason });
  }

  // ---------------- trust layer ----------------------------------------

  /** Blast radius of a change you are considering: file paths, or a unified diff. */
  impact(repoId: string, change: { paths?: string[]; diff?: string; maxDepth?: number }):
      Promise<ImpactResult> {
    return this.req("POST", `/api/repos/${repoId}/impact`, {
      paths: change.paths ?? [], diff: change.diff ?? "", max_depth: change.maxDepth ?? 4 });
  }

  /** Several models review the workflow's diff independently; resolves with the merged verdict. */
  async conveneJury(id: string, jurors?: string, timeoutMs = 15 * 60 * 1000): Promise<Jury> {
    let jury = await this.req<Jury>("POST", `/api/workflows/${id}/jury`, { jurors: jurors ?? null });
    const deadline = Date.now() + timeoutMs;
    while (jury.status === "running" && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 1000));
      jury = (await this.req<{ jury: Jury }>("GET", `/api/workflows/${id}/jury`)).jury;
    }
    return jury;
  }

  /** The workflow's signed (Ed25519), hash-chained evidence pack. */
  evidence(id: string): Promise<EvidencePack> {
    return this.req("GET", `/api/workflows/${id}/evidence`);
  }

  verifyEvidence(pack: EvidencePack): Promise<{ valid: boolean; checks: Array<{
      name: string; ok: boolean; detail: string; critical: boolean }> }> {
    return this.req("POST", "/api/evidence/verify", pack);
  }

  /** Plant known bugs in the repository's own code and score each juror on catching them. */
  async runCanary(repoId: string, opts: { canaries?: number; controls?: number;
      jurors?: string; seed?: number } = {}, timeoutMs = 60 * 60 * 1000): Promise<CanaryRun> {
    let run = await this.req<CanaryRun>("POST", "/api/trust/canary", {
      repo_id: repoId, canaries: opts.canaries ?? 8, controls: opts.controls ?? 4,
      jurors: opts.jurors ?? null, seed: opts.seed ?? null });
    const deadline = Date.now() + timeoutMs;
    while (run.status === "running" && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 2000));
      run = await this.req<CanaryRun>("GET", `/api/trust/canary/${run.id}`);
    }
    return run;
  }

  /** Poll until the workflow reaches one of the given states. */
  async waitFor(id: string, states: string[], timeoutMs = 30 * 60 * 1000): Promise<Workflow> {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const wf = await this.workflow(id);
      if (states.includes(wf.state) || ["REJECTED", "CANCELLED", "FAILED"].includes(wf.state)) {
        return wf;
      }
      await new Promise((r) => setTimeout(r, 1000));
    }
    throw new CodeForgeError(408, `workflow ${id} did not reach ${states} in time`);
  }
}

export default CodingAgentClient;
