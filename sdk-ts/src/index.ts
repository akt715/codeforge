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
