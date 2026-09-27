"""CodeForge SDK.

Two ways to embed the agent:

1. `CodingAgent` — in-process. The host application owns the platform
   (its storage, pipeline, and workflow engine run inside your process).

       from codeforge import CodingAgent
       agent = CodingAgent()                       # or CodingAgent(settings=Settings(...))
       repo = agent.ingest("https://github.com/org/repo")
       agent.wait_for_ingestion(repo["id"])
       print(agent.chat(repo["id"], "Where is authentication handled?"))
       wf = agent.plan(repo["id"], "Fix ticket ABC-123")
       wf = agent.approve_plan(wf["id"])           # → agent edits, validates, reviews
       wf = agent.approve_diff(wf["id"])           # → commit + PR draft
       wf = agent.raise_pr(wf["id"])               # → PR created

2. `CodingAgentClient` — thin HTTP client for a remote CodeForge server;
   identical method surface, so switching in-process ↔ remote is one line.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from codeforge.config import Settings


class CodingAgent:
    """In-process SDK facade over the platform container."""

    def __init__(self, settings: Settings | None = None, **overrides):
        from codeforge.container import Container
        if settings is None and overrides:
            settings = Settings(**overrides)
        self._c = Container(settings)

    # --- ingestion ------------------------------------------------------
    def ingest(self, repo: str, name: str = "", branch: str = "") -> dict:
        """Register a repo (URL or local path) and start full ingestion."""
        kwargs = {"url": repo} if repo.startswith(("http://", "https://", "git@")) \
            else {"local_path": repo}
        record = self._c.pipeline.register_repo(name=name, branch=branch, **kwargs)
        self._c.retriever.set_repo_root(record["id"], record["local_path"])
        run = self._c.pipeline.start_run(record["id"], kind="full")
        record["run"] = run
        return record

    def sync(self, repo_id: str) -> dict:
        return self._c.pipeline.start_run(repo_id, kind="incremental")

    def progress(self, run_id: str) -> dict:
        return self._c.pipeline.run_status(run_id)

    def wait_for_ingestion(self, repo_id: str, timeout: float = 3600) -> dict:
        deadline = time.time() + timeout
        last: dict = {}
        while time.time() < deadline:
            runs = self._c.pipeline.list_runs(repo_id=repo_id, limit=1)
            if not runs:
                raise RuntimeError("no ingestion run found")
            last = runs[0]
            if last["status"] in ("completed", "failed", "cancelled", "stopped"):
                return last
            time.sleep(1)
        raise TimeoutError(f"ingestion still {last.get('status')} after {timeout}s")

    def repos(self) -> list[dict]:
        return self._c.pipeline.list_repos()

    # --- code search -------------------------------------------------------
    def search(self, repo_id: str, query: str, k: int = 8) -> list[dict]:
        return self._c.retriever.retrieve(repo_id, query, k=k).snippets

    def graph(self, repo_id: str, center: str | None = None, depth: int = 2) -> dict:
        return self._c.graph.subgraph(repo_id, center=center, depth=depth)

    # --- knowledge & memory ---------------------------------------------------
    def remember(self, content: str, scope: str = "personal", title: str = "",
                 tags: list[str] | None = None) -> dict:
        """Save any text (e.g. an AI response) to a knowledge scope."""
        return self._c.knowledge.save_message(scope, content, title=title, tags=tags)

    def recall(self, query: str, scopes: list[str] | None = None, k: int = 6) -> list[dict]:
        """Semantic search over the personal/team/org knowledge stores.

        One result per entry. Use `recall_chunks` when you want the specific
        passages and the reason each was retrieved.
        """
        return self._c.knowledge.search(query, scopes=scopes, k=k)

    def recall_chunks(self, query: str, scopes: list[str] | None = None, k: int = 8,
                      rerank: bool | None = None) -> list[dict]:
        """Chunk-level hybrid search: passages plus retrieval provenance.

        Each hit carries `citation`, `section`, `matched` (dense/lexical/both)
        and the per-leg ranks, so a disappointing result can be diagnosed rather
        than guessed at.
        """
        return self._c.knowledge.search_chunks(query, scopes=scopes, k=k, rerank=rerank)

    def retrieval_config(self) -> dict:
        """The retrieval stack actually in use (embedder, hybrid, reranker)."""
        return self._c.knowledge.describe_retrieval()

    def reindex_knowledge(self, scope: str = "") -> dict:
        """Re-chunk and re-embed stored documents with the current settings.

        Run after changing the embedding model or chunking: existing chunks keep
        whatever they were built with.
        """
        return self._c.knowledge.reindex(scope)

    def ingest_docs(self, folder: str, scope: str = "org",
                    include_code: bool = False) -> dict:
        """Index a folder of documents into a scope.

        `include_code=True` also indexes source files, chunked on definition
        boundaries rather than as flat text.
        """
        return self._c.knowledge.ingest_folder(scope, folder, include_code=include_code)

    def ingest_curriculum(self, root: str, scope: str = "org", **options) -> dict:
        """Ingest a cloned *AI Engineering from Scratch* checkout.

        Attaches phase/lesson/type/language structure to every chunk, which is
        what makes "the Rust tokenizer code in phase 10" a findable query.
        """
        from codeforge.ingestion.curriculum import ingest_curriculum
        return ingest_curriculum(self._c.knowledge, root, scope=scope, **options).as_dict()

    def sync_docs(self, connector: str, scope: str = "org", **options) -> dict:
        """Pull pages from a configured doc connector (confluence/notion)."""
        conn = next((d for d in self._c.doc_connectors if d.name == connector), None)
        if conn is None:
            raise ValueError(f"document connector {connector!r} is not configured")
        return self._c.knowledge.sync_documents(scope, conn.fetch(**options),
                                                connector=connector)

    # --- prompt library ---------------------------------------------------------
    def save_prompt(self, name: str, template: str, category: str = "general",
                    description: str = "", tags: list[str] | None = None) -> dict:
        return self._c.prompts.create(name, template, category=category,
                                      description=description, tags=tags)

    def render_prompt(self, prompt_id: str, variables: dict[str, str]) -> str:
        return self._c.prompts.render(prompt_id, variables)

    def run_prompt(self, prompt_id: str, variables: dict[str, str],
                   max_tokens: int = 1000) -> dict:
        return self._c.prompts.test(prompt_id, variables, max_tokens=max_tokens)

    # --- chat --------------------------------------------------------------
    def chat(self, repo_id: str, text: str, conversation_id: str | None = None) -> str:
        if conversation_id is None:
            conversation_id = self._c.chat.create(repo_id, title=text[:60])["id"]
        return self._c.chat.send(conversation_id, text, repo_id=repo_id)["reply"]

    # --- agent workflow ------------------------------------------------------
    def plan(self, repo_id: str, goal: str, ticket_text: str = "") -> dict:
        wf = self._c.workflows.create(repo_id, goal, ticket_text=ticket_text)
        return self._wait_for_states(wf["id"], {"AWAITING_PLAN_APPROVAL", "FAILED"})

    def execute(self, workflow_id: str) -> dict:
        """Approve the plan; runs edit → validate → review → diff gate."""
        self._c.workflows.approve_plan(workflow_id, actor="sdk")
        return self._wait_for_states(workflow_id, {"AWAITING_DIFF_APPROVAL", "FAILED"})

    approve_plan = execute

    def approve_diff(self, workflow_id: str) -> dict:
        self._c.workflows.approve_diff(workflow_id, actor="sdk")
        return self._wait_for_states(workflow_id, {"AWAITING_PR_APPROVAL", "FAILED"})

    def raise_pr(self, workflow_id: str) -> dict:
        self._c.workflows.approve_pr(workflow_id, actor="sdk")
        return self._wait_for_states(workflow_id, {"COMPLETED", "FAILED"})

    def reject(self, workflow_id: str, reason: str = "") -> dict:
        return self._c.workflows.reject(workflow_id, reason, actor="sdk")

    def workflow(self, workflow_id: str) -> dict:
        return self._c.workflows.get(workflow_id)

    def _wait_for_states(self, wf_id: str, states: set[str], timeout: float = 1800) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            wf = self._c.workflows.get(wf_id)
            if wf["state"] in states or wf["state"] in ("REJECTED", "CANCELLED"):
                return wf
            time.sleep(0.5)
        raise TimeoutError(f"workflow {wf_id} did not reach {states} in {timeout}s")

    # --- trust layer ---------------------------------------------------------
    def impact(self, repo_id: str, paths: list[str] | None = None, diff: str = "",
               max_depth: int = 4) -> dict:
        """Blast radius of a change you are considering: `paths` you intend to
        touch, or a unified `diff` (names changed functions and their callers)."""
        if diff.strip():
            return self._c.impact.for_diff(repo_id, diff, max_depth=max_depth)
        return self._c.impact.for_paths(repo_id, paths or [], max_depth=max_depth)

    def convene_jury(self, workflow_id: str, jurors: str | None = None,
                     wait: bool = True) -> dict:
        """Have several models (e.g. "anthropic:claude-sonnet-5, openai:gpt-4.1")
        review the workflow's diff independently; returns the merged verdict."""
        return self._c.jury.convene(workflow_id, spec_text=jurors, requested_by="sdk",
                                    background=not wait)

    def evidence(self, workflow_id: str) -> dict:
        """The workflow's signed, ledgered evidence pack."""
        return self._c.evidence.issue(workflow_id, reason="sdk request")

    def verify_evidence(self, pack: dict) -> dict:
        return self._c.evidence.verify(pack)

    def run_canary(self, repo_id: str, canaries: int = 8, controls: int = 4,
                   jurors: str | None = None, seed: int | None = None,
                   wait: bool = True) -> dict:
        """Plant known bugs in the repository's own code and score each juror
        on catching them; returns the run with its scoreboard."""
        return self._c.canary.start(repo_id, canaries, controls, spec_text=jurors,
                                    seed=seed, requested_by="sdk", background=not wait)

    # --- escape hatch ---------------------------------------------------------
    @property
    def container(self):
        """Access to the underlying services for advanced embedding."""
        return self._c


class CodingAgentClient:
    """HTTP client mirroring the CodingAgent surface against a remote server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8100", token: str = "",
                 timeout: float = 120):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.Client(base_url=base_url, headers=headers, timeout=timeout)

    def _req(self, method: str, path: str, **kwargs) -> Any:
        resp = self._http.request(method, path, **kwargs)
        resp.raise_for_status()
        return resp.json()

    def ingest(self, repo: str, name: str = "", branch: str = "") -> dict:
        body = {"name": name, "branch": branch}
        body["url" if repo.startswith(("http", "git@")) else "local_path"] = repo
        record = self._req("POST", "/api/repos", json=body)
        record["run"] = self._req("POST", f"/api/repos/{record['id']}/runs",
                                  json={"kind": "full"})
        return record

    def sync(self, repo_id: str) -> dict:
        return self._req("POST", f"/api/repos/{repo_id}/sync")

    def progress(self, run_id: str) -> dict:
        return self._req("GET", f"/api/runs/{run_id}")

    def repos(self) -> list[dict]:
        return self._req("GET", "/api/repos")

    def search(self, repo_id: str, query: str, k: int = 8) -> list[dict]:
        return self._req("POST", f"/api/repos/{repo_id}/search", json={"query": query, "k": k})

    def graph(self, repo_id: str, center: str | None = None, depth: int = 2) -> dict:
        params = {"depth": depth, **({"center": center} if center else {})}
        return self._req("GET", f"/api/repos/{repo_id}/graph", params=params)

    def remember(self, content: str, scope: str = "personal", title: str = "",
                 tags: list[str] | None = None) -> dict:
        return self._req("POST", "/api/knowledge/save-response",
                         json={"scope": scope, "content": content, "title": title,
                               "tags": tags or []})

    def recall(self, query: str, scopes: list[str] | None = None, k: int = 6) -> list[dict]:
        return self._req("POST", "/api/knowledge/search",
                         json={"query": query, "scopes": scopes, "k": k})

    def recall_chunks(self, query: str, scopes: list[str] | None = None, k: int = 8,
                      rerank: bool | None = None) -> list[dict]:
        return self._req("POST", "/api/knowledge/search-chunks",
                         json={"query": query, "scopes": scopes, "k": k,
                               "rerank": rerank})["hits"]

    def retrieval_config(self) -> dict:
        return self._req("GET", "/api/knowledge/retrieval")

    def reindex_knowledge(self, scope: str = "") -> dict:
        return self._req("POST", "/api/knowledge/reindex", json={"scope": scope})

    def ingest_docs(self, folder: str, scope: str = "org",
                    include_code: bool = False) -> dict:
        return self._req("POST", "/api/knowledge/ingest-folder",
                         json={"scope": scope, "folder": folder,
                               "include_code": include_code})

    def sync_docs(self, connector: str, scope: str = "org", **options) -> dict:
        return self._req("POST", f"/api/knowledge/sync/{connector}",
                         json={"scope": scope, "options": options})

    def save_prompt(self, name: str, template: str, category: str = "general",
                    description: str = "", tags: list[str] | None = None) -> dict:
        return self._req("POST", "/api/prompts",
                         json={"name": name, "template": template, "category": category,
                               "description": description, "tags": tags or []})

    def render_prompt(self, prompt_id: str, variables: dict[str, str]) -> str:
        return self._req("POST", f"/api/prompts/{prompt_id}/render",
                         json={"variables": variables})["rendered"]

    def run_prompt(self, prompt_id: str, variables: dict[str, str],
                   max_tokens: int = 1000) -> dict:
        return self._req("POST", f"/api/prompts/{prompt_id}/test",
                         json={"variables": variables, "max_tokens": max_tokens})

    def chat(self, repo_id: str, text: str, conversation_id: str | None = None) -> str:
        if conversation_id is None:
            conversation_id = self._req("POST", "/api/conversations",
                                        json={"repo_id": repo_id, "title": text[:60]})["id"]
        return self._req("POST", f"/api/conversations/{conversation_id}/messages",
                         json={"text": text})["reply"]

    def plan(self, repo_id: str, goal: str, ticket_key: str = "") -> dict:
        return self._req("POST", "/api/workflows",
                         json={"repo_id": repo_id, "goal": goal, "ticket_key": ticket_key})

    def workflow(self, workflow_id: str) -> dict:
        return self._req("GET", f"/api/workflows/{workflow_id}")

    def approve_plan(self, workflow_id: str) -> dict:
        return self._req("POST", f"/api/workflows/{workflow_id}/approve-plan")

    execute = approve_plan

    def approve_diff(self, workflow_id: str) -> dict:
        return self._req("POST", f"/api/workflows/{workflow_id}/approve-diff")

    def raise_pr(self, workflow_id: str) -> dict:
        return self._req("POST", f"/api/workflows/{workflow_id}/approve-pr")

    def reject(self, workflow_id: str, reason: str = "") -> dict:
        return self._req("POST", f"/api/workflows/{workflow_id}/reject",
                         json={"reason": reason})

    # --- trust layer ---------------------------------------------------------
    def impact(self, repo_id: str, paths: list[str] | None = None, diff: str = "",
               max_depth: int = 4) -> dict:
        return self._req("POST", f"/api/repos/{repo_id}/impact",
                         json={"paths": paths or [], "diff": diff, "max_depth": max_depth})

    def convene_jury(self, workflow_id: str, jurors: str | None = None,
                     wait: bool = True, timeout: float = 900) -> dict:
        jury = self._req("POST", f"/api/workflows/{workflow_id}/jury",
                         json={"jurors": jurors})
        deadline = time.time() + timeout
        while wait and jury.get("status") == "running" and time.time() < deadline:
            time.sleep(1)
            jury = self._req("GET", f"/api/workflows/{workflow_id}/jury")["jury"]
        return jury

    def evidence(self, workflow_id: str) -> dict:
        return self._req("GET", f"/api/workflows/{workflow_id}/evidence")

    def verify_evidence(self, pack: dict) -> dict:
        return self._req("POST", "/api/evidence/verify", json=pack)

    def run_canary(self, repo_id: str, canaries: int = 8, controls: int = 4,
                   jurors: str | None = None, seed: int | None = None,
                   wait: bool = True, timeout: float = 3600) -> dict:
        run = self._req("POST", "/api/trust/canary",
                        json={"repo_id": repo_id, "canaries": canaries,
                              "controls": controls, "jurors": jurors, "seed": seed})
        deadline = time.time() + timeout
        while wait and run.get("status") == "running" and time.time() < deadline:
            time.sleep(2)
            run = self._req("GET", f"/api/trust/canary/{run['id']}")
        return run
