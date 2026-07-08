"""REST API. The UI consumes ONLY these endpoints — no business logic in
the frontend. All logic lives in the services the routes delegate to."""

from __future__ import annotations

import hashlib
import hmac
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from codeforge import __version__
from codeforge.container import Container
from codeforge.observability import LOG_BUFFER, METRICS


# --------------- request/response models --------------------------------
class RepoCreate(BaseModel):
    url: str = ""
    local_path: str = ""
    name: str = ""
    branch: str = ""


class RunCreate(BaseModel):
    kind: str = Field("full", pattern="^(full|incremental)$")


class PathsBody(BaseModel):
    paths: list[str] = []
    folder: str | None = None


class WorkflowCreate(BaseModel):
    repo_id: str
    goal: str
    ticket_key: str = ""


class RejectBody(BaseModel):
    reason: str = ""


class ChatCreate(BaseModel):
    repo_id: str | None = None
    title: str = ""


class ChatMessage(BaseModel):
    text: str


class SearchBody(BaseModel):
    query: str
    k: int = 8


class LLMSettingsUpdate(BaseModel):
    """Runtime LLM reconfiguration. Omitted fields keep their current value;
    empty API-key strings are ignored so a saved key is never wiped by accident."""
    provider: str | None = None
    model: str | None = None
    max_tokens: int | None = None
    bridge_url: str | None = None
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None

    def to_changes(self) -> dict:
        m = {"llm_provider": self.provider, "llm_model": self.model,
             "llm_max_tokens": self.max_tokens, "bridge_url": self.bridge_url,
             "anthropic_api_key": self.anthropic_api_key or None,
             "openai_api_key": self.openai_api_key or None}
        return {k: v for k, v in m.items() if v is not None}


class KnowledgeCreate(BaseModel):
    scope: str = "personal"
    title: str
    content: str
    tags: list[str] = []


class KnowledgeSearchBody(BaseModel):
    query: str
    scopes: list[str] | None = None
    k: int = 6


class SaveResponseBody(BaseModel):
    scope: str = "personal"
    content: str
    title: str = ""
    conversation_id: str = ""
    tags: list[str] = []


class IngestFolderBody(BaseModel):
    scope: str = "org"
    folder: str


class DocSyncBody(BaseModel):
    scope: str = "org"
    options: dict[str, str] = {}


class PromptCreate(BaseModel):
    name: str
    template: str
    category: str = "general"
    description: str = ""
    tags: list[str] = []


class PromptUpdate(BaseModel):
    name: str | None = None
    template: str | None = None
    category: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    change_note: str = ""


class RollbackBody(BaseModel):
    version: int


class FlowCreate(BaseModel):
    name: str
    description: str = ""
    nodes: list[dict]
    edges: list[dict] = []
    tags: list[str] = []


class FlowUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    nodes: list[dict] | None = None
    edges: list[dict] | None = None
    tags: list[str] | None = None
    change_note: str = ""


class FlowRunCreate(BaseModel):
    inputs: dict[str, str] = {}


class FlowGateBody(BaseModel):
    note: str = ""
    reason: str = ""


class PromptRunBody(BaseModel):
    variables: dict[str, str] = {}
    max_tokens: int = 1000


class BackendSettingsUpdate(BaseModel):
    graph_backend: str | None = None
    vector_backend: str | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    document_backend: str | None = None
    cache_backend: str | None = None
    storage_purposes: str | None = None
    neo4j_uri: str | None = None
    neo4j_user: str | None = None
    neo4j_password: str | None = None


def create_app(container: Container | None = None) -> FastAPI:
    c = container or Container()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        c.start_background()
        yield

    app = FastAPI(title="CodeForge", version=__version__,
                  description="Embeddable coding-agent platform", lifespan=lifespan)
    app.state.container = c
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                       allow_headers=["*"])

    def auth(request: Request) -> None:
        token = c.settings.auth_token
        if not token:
            return
        header = request.headers.get("authorization", "")
        if header != f"Bearer {token}":
            raise HTTPException(401, "invalid or missing bearer token")

    dep = [Depends(auth)]

    # ---------------- system -------------------------------------------
    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "ts": time.time(),
                "graph_backend": c.settings.graph_backend,
                "llm_provider": c.settings.llm_provider}

    @app.get("/api/metrics", dependencies=dep)
    def metrics_json() -> dict:
        return METRICS.snapshot()

    @app.get("/metrics")
    def metrics_prometheus() -> Response:
        return Response(METRICS.prometheus(), media_type="text/plain")

    @app.get("/api/logs", dependencies=dep)
    def logs(limit: int = 200, level: str | None = None) -> list[dict]:
        return LOG_BUFFER.tail(limit=limit, level=level)

    @app.get("/api/events", dependencies=dep)
    def events(topic: str = "", limit: int = 100) -> list[dict]:
        return c.bus.recent(topic_prefix=topic, limit=limit)

    @app.get("/api/settings", dependencies=dep)
    def get_settings() -> dict:
        return c.settings_snapshot()

    @app.put("/api/settings/llm", dependencies=dep)
    def update_llm(body: LLMSettingsUpdate) -> dict:
        """Switch LLM provider/model at runtime (e.g. to the VS Code bridge).
        Takes effect immediately and persists across restarts."""
        try:
            return c.reconfigure_llm(**body.to_changes())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/settings/llm/test", dependencies=dep)
    def test_llm(body: LLMSettingsUpdate | None = None) -> dict:
        """Probe a provider (current settings, or the supplied overrides) without
        saving — lets the user confirm a bridge/key works before switching."""
        return c.test_llm(**(body.to_changes() if body else {}))

    @app.get("/api/connectors", dependencies=dep)
    def list_connectors() -> list[dict]:
        """Connector catalog: every registered integration with its kind,
        capabilities, config status (secrets redacted), and whether it is
        the active choice for its kind."""
        return c.connector_catalog()

    @app.put("/api/connectors/{connector_id}", dependencies=dep)
    def configure_connector(connector_id: str, body: dict[str, str]) -> dict:
        """Set a connector's credentials at runtime (empty string clears one).
        Only the fields declared in the connector's manifest are accepted."""
        from codeforge.integrations.manifest import get_manifest
        manifest = get_manifest(connector_id)
        if manifest is None:
            raise HTTPException(404, f"unknown connector '{connector_id}'")
        if manifest.sdk_only:
            raise HTTPException(422, f"{connector_id} is configurable via the SDK only")
        allowed = {f.setting for f in manifest.config}
        unknown = set(body) - allowed
        if unknown:
            raise HTTPException(422, f"fields not accepted by {connector_id}: "
                                     f"{sorted(unknown)}; allowed: {sorted(allowed)}")
        if not body:
            raise HTTPException(422, "no fields provided")
        catalog = c.reconfigure_connectors(**body)
        return next(x for x in catalog if x["id"] == connector_id)

    @app.put("/api/settings/backends", dependencies=dep)
    def update_backends(body: BackendSettingsUpdate) -> dict:
        """Persist storage-backend changes. These own live DB state, so they are
        applied on the next restart rather than hot-swapped."""
        changes = {k: v for k, v in body.model_dump().items() if v is not None}
        if not changes:
            raise HTTPException(422, "no backend fields provided")
        try:
            result = c.set_pending_backend_overrides(**changes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**result, "settings": c.settings_snapshot()}

    # ---------------- repositories --------------------------------------
    @app.get("/api/repos", dependencies=dep)
    def list_repos() -> list[dict]:
        return c.pipeline.list_repos()

    @app.post("/api/repos", dependencies=dep, status_code=201)
    def create_repo(body: RepoCreate) -> dict:
        if not body.url and not body.local_path:
            raise HTTPException(422, "either url or local_path is required")
        repo = c.pipeline.register_repo(url=body.url, local_path=body.local_path,
                                        name=body.name, branch=body.branch)
        c.retriever.set_repo_root(repo["id"], repo["local_path"])
        return repo

    @app.get("/api/repos/{repo_id}", dependencies=dep)
    def get_repo(repo_id: str) -> dict:
        try:
            repo = c.pipeline.get_repo(repo_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        repo["graph"] = c.graph.stats(repo_id)
        repo["embeddings"] = c.vectors.count(repo_id)
        return repo

    @app.delete("/api/repos/{repo_id}", dependencies=dep)
    def delete_repo(repo_id: str) -> dict:
        c.pipeline.delete_repo(repo_id)
        return {"deleted": repo_id}

    @app.get("/api/repos/{repo_id}/files", dependencies=dep)
    def repo_files(repo_id: str, prefix: str = "") -> list[dict]:
        nodes = c.graph.find_nodes(repo_id, kind="File", limit=20000)
        files = [{"path": n.path, "language": n.language,
                  "loc": n.metadata.get("loc", 0)} for n in nodes]
        if prefix:
            files = [f for f in files if f["path"].startswith(prefix)]
        return sorted(files, key=lambda f: f["path"])

    @app.get("/api/repos/{repo_id}/file", dependencies=dep)
    def repo_file_content(repo_id: str, path: str) -> dict:
        repo = c.pipeline.get_repo(repo_id)
        full = (Path(repo["local_path"]) / path).resolve()
        if not str(full).startswith(str(Path(repo["local_path"]).resolve())):
            raise HTTPException(400, "path escapes repository")
        if not full.exists():
            raise HTTPException(404, "file not found")
        return {"path": path, "content": full.read_text(encoding="utf-8", errors="replace")}

    # ---------------- pipeline -------------------------------------------
    @app.post("/api/repos/{repo_id}/runs", dependencies=dep, status_code=201)
    def start_run(repo_id: str, body: RunCreate) -> dict:
        try:
            return c.pipeline.start_run(repo_id, kind=body.kind)
        except (ValueError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/runs", dependencies=dep)
    def list_runs(repo_id: str | None = None) -> list[dict]:
        return c.pipeline.list_runs(repo_id=repo_id)

    @app.get("/api/runs/{run_id}", dependencies=dep)
    def run_status(run_id: str) -> dict:
        try:
            return c.pipeline.run_status(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/runs/{run_id}/files", dependencies=dep)
    def run_files(run_id: str, status: str | None = None, limit: int = 200) -> list[dict]:
        return c.pipeline.file_tasks(run_id, status=status, limit=limit)

    @app.post("/api/runs/{run_id}/pause", dependencies=dep)
    def pause_run(run_id: str) -> dict:
        return c.pipeline.pause(run_id)

    @app.post("/api/runs/{run_id}/resume", dependencies=dep)
    def resume_run(run_id: str) -> dict:
        return c.pipeline.resume(run_id)

    @app.post("/api/runs/{run_id}/stop", dependencies=dep)
    def stop_run(run_id: str) -> dict:
        return c.pipeline.stop(run_id)

    @app.post("/api/runs/{run_id}/cancel", dependencies=dep)
    def cancel_run(run_id: str) -> dict:
        return c.pipeline.cancel(run_id)

    @app.post("/api/runs/{run_id}/restart", dependencies=dep)
    def restart_run(run_id: str) -> dict:
        return c.pipeline.restart(run_id)

    @app.post("/api/runs/{run_id}/retry-failed", dependencies=dep)
    def retry_failed(run_id: str) -> dict:
        return c.pipeline.retry_failed(run_id)

    @app.post("/api/runs/{run_id}/skip", dependencies=dep)
    def skip_files(run_id: str, body: PathsBody) -> dict:
        if not body.paths:
            raise HTTPException(422, "paths required")
        return c.pipeline.skip_files(run_id, body.paths)

    @app.post("/api/runs/{run_id}/reprocess", dependencies=dep)
    def reprocess(run_id: str, body: PathsBody) -> dict:
        return c.pipeline.reprocess(run_id, paths=body.paths or None, folder=body.folder)

    @app.post("/api/repos/{repo_id}/truncate", dependencies=dep)
    def truncate_index(repo_id: str, body: PathsBody) -> dict:
        """Remove ingested graph/vector data for a folder (or the whole repo
        when no folder is given). Registration and run history are kept."""
        try:
            return c.pipeline.truncate_index(repo_id, folder=body.folder or "")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/repos/{repo_id}/sync", dependencies=dep)
    def manual_sync(repo_id: str) -> dict:
        try:
            return c.pipeline.start_run(repo_id, kind="incremental")
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    # ---------------- graph & search --------------------------------------
    @app.get("/api/repos/{repo_id}/graph", dependencies=dep)
    def graph_subgraph(repo_id: str, center: str | None = None, depth: int = 2,
                       max_nodes: int = Query(300, le=1000)) -> dict:
        return c.graph.subgraph(repo_id, center=center, depth=depth, max_nodes=max_nodes)

    @app.get("/api/repos/{repo_id}/graph/stats", dependencies=dep)
    def graph_stats(repo_id: str) -> dict:
        return c.graph.stats(repo_id)

    @app.get("/api/nodes/{node_id}", dependencies=dep)
    def get_node(node_id: str) -> dict:
        node = c.graph.get_node(node_id)
        if not node:
            raise HTTPException(404, "node not found")
        return {**node.__dict__,
                "neighbors": [{"id": a["node"].id, "name": a["node"].qualified_name,
                               "kind": a["node"].kind, "edge": a["edge_kind"],
                               "direction": a["direction"]}
                              for a in c.graph.neighbors(node_id, limit=50)]}

    @app.post("/api/repos/{repo_id}/search", dependencies=dep)
    def search(repo_id: str, body: SearchBody) -> list[dict]:
        ctx = c.retriever.retrieve(repo_id, body.query, k=body.k)
        return ctx.snippets

    # ---------------- chat --------------------------------------------------
    @app.post("/api/conversations", dependencies=dep, status_code=201)
    def create_conversation(body: ChatCreate) -> dict:
        return c.chat.create(body.repo_id, body.title)

    @app.get("/api/conversations", dependencies=dep)
    def list_conversations(repo_id: str | None = None) -> list[dict]:
        return c.chat.list(repo_id)

    @app.get("/api/conversations/{conversation_id}/messages", dependencies=dep)
    def conversation_history(conversation_id: str) -> list[dict]:
        return c.chat.history(conversation_id)

    @app.post("/api/conversations/{conversation_id}/messages", dependencies=dep)
    def send_message(conversation_id: str, body: ChatMessage) -> dict:
        try:
            return c.chat.send(conversation_id, body.text)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    # ---------------- knowledge ----------------------------------------------
    @app.post("/api/knowledge/search", dependencies=dep)
    def knowledge_search(body: KnowledgeSearchBody) -> list[dict]:
        try:
            return c.knowledge.search(body.query, scopes=body.scopes, k=body.k)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/knowledge/save-response", dependencies=dep, status_code=201)
    def knowledge_save_response(body: SaveResponseBody) -> dict:
        """'Save this AI response to memory' — from chat or any client."""
        try:
            return c.knowledge.save_message(body.scope, body.content, title=body.title,
                                            conversation_id=body.conversation_id,
                                            tags=body.tags or None)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/knowledge/ingest-folder", dependencies=dep)
    def knowledge_ingest_folder(body: IngestFolderBody) -> dict:
        """Index a local folder of Markdown/RST/TXT/PDF documents into a scope."""
        try:
            return c.knowledge.ingest_folder(body.scope, body.folder)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/knowledge/sync/{connector_id}", dependencies=dep)
    def knowledge_sync(connector_id: str, body: DocSyncBody) -> dict:
        """Pull pages from a configured document connector (Confluence, Notion)
        and upsert them into a knowledge scope."""
        conn = next((d for d in c.doc_connectors if d.name == connector_id), None)
        if conn is None:
            raise HTTPException(404, f"document connector '{connector_id}' is not "
                                     "configured (set its credentials in Settings)")
        try:
            docs = conn.fetch(**body.options)
        except Exception as exc:  # noqa: BLE001 — remote API failures → 502
            raise HTTPException(502, f"{connector_id} fetch failed: {exc}") from exc
        try:
            return c.knowledge.sync_documents(body.scope, docs, connector=connector_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/knowledge", dependencies=dep, status_code=201)
    def knowledge_add(body: KnowledgeCreate) -> dict:
        try:
            return c.knowledge.add(body.scope, body.title, body.content,
                                   tags=body.tags or None)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/knowledge/{scope}", dependencies=dep)
    def knowledge_list(scope: str, limit: int = 200) -> list[dict]:
        from codeforge.knowledge import SCOPES
        if scope not in SCOPES:
            raise HTTPException(422, f"unknown scope '{scope}'; allowed: {list(SCOPES)}")
        return c.knowledge.list(scope, limit=limit)

    @app.get("/api/knowledge/{scope}/{entry_id}", dependencies=dep)
    def knowledge_get(scope: str, entry_id: str) -> dict:
        try:
            return c.knowledge.get(scope, entry_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.delete("/api/knowledge/{scope}/{entry_id}", dependencies=dep)
    def knowledge_delete(scope: str, entry_id: str) -> dict:
        if not c.knowledge.delete(scope, entry_id):
            raise HTTPException(404, f"knowledge entry {entry_id} not found in {scope}")
        return {"deleted": entry_id, "scope": scope}

    # ---------------- prompt library ------------------------------------------
    @app.get("/api/prompts", dependencies=dep)
    def prompts_list(category: str | None = None) -> list[dict]:
        return c.prompts.list(category=category)

    @app.post("/api/prompts", dependencies=dep, status_code=201)
    def prompts_create(body: PromptCreate) -> dict:
        try:
            return c.prompts.create(body.name, body.template, category=body.category,
                                    description=body.description, tags=body.tags)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/prompts/export", dependencies=dep)
    def prompts_export() -> list[dict]:
        return c.prompts.export_bundle()

    @app.post("/api/prompts/import", dependencies=dep)
    def prompts_import(bundle: list[dict]) -> dict:
        return c.prompts.import_bundle(bundle)

    @app.get("/api/prompts/{prompt_id}", dependencies=dep)
    def prompts_get(prompt_id: str) -> dict:
        try:
            return c.prompts.get(prompt_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.put("/api/prompts/{prompt_id}", dependencies=dep)
    def prompts_update(prompt_id: str, body: PromptUpdate) -> dict:
        try:
            return c.prompts.update(prompt_id, template=body.template, name=body.name,
                                    category=body.category, description=body.description,
                                    tags=body.tags, change_note=body.change_note)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/api/prompts/{prompt_id}", dependencies=dep)
    def prompts_delete(prompt_id: str) -> dict:
        try:
            c.prompts.delete(prompt_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"deleted": prompt_id}

    @app.get("/api/prompts/{prompt_id}/versions", dependencies=dep)
    def prompts_versions(prompt_id: str) -> list[dict]:
        try:
            return c.prompts.versions(prompt_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/prompts/{prompt_id}/rollback", dependencies=dep)
    def prompts_rollback(prompt_id: str, body: RollbackBody) -> dict:
        try:
            return c.prompts.rollback(prompt_id, body.version)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/prompts/{prompt_id}/render", dependencies=dep)
    def prompts_render(prompt_id: str, body: PromptRunBody) -> dict:
        try:
            return {"rendered": c.prompts.render(prompt_id, body.variables)}
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/prompts/{prompt_id}/test", dependencies=dep)
    def prompts_test(prompt_id: str, body: PromptRunBody) -> dict:
        """Render with the given variables and run against the live LLM."""
        try:
            return c.prompts.test(prompt_id, body.variables, max_tokens=body.max_tokens)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    # ---------------- flows (workflow designer) --------------------------------
    @app.get("/api/flows/node-types", dependencies=dep)
    def flow_node_types() -> list[dict]:
        """Palette metadata for the visual designer."""
        from codeforge.flows.nodes import describe_node_types
        return describe_node_types()

    @app.get("/api/flows/library", dependencies=dep)
    def flow_library() -> list[dict]:
        from codeforge.flows.library import list_templates
        return list_templates()

    @app.post("/api/flows/library/{template_id}/install", dependencies=dep,
              status_code=201)
    def flow_install_template(template_id: str) -> dict:
        from codeforge.flows.library import install_template
        try:
            return install_template(c.flows, template_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/flows", dependencies=dep)
    def flows_list() -> list[dict]:
        return c.flows.list()

    @app.post("/api/flows", dependencies=dep, status_code=201)
    def flows_create(body: FlowCreate) -> dict:
        try:
            return c.flows.create(body.name, body.nodes, body.edges,
                                  description=body.description, tags=body.tags)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/flows/{flow_id}", dependencies=dep)
    def flows_get(flow_id: str) -> dict:
        try:
            return c.flows.get(flow_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.put("/api/flows/{flow_id}", dependencies=dep)
    def flows_update(flow_id: str, body: FlowUpdate) -> dict:
        try:
            return c.flows.update(flow_id, name=body.name, nodes=body.nodes,
                                  edges=body.edges, description=body.description,
                                  tags=body.tags, change_note=body.change_note)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/api/flows/{flow_id}", dependencies=dep)
    def flows_delete(flow_id: str) -> dict:
        try:
            c.flows.delete(flow_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"deleted": flow_id}

    @app.get("/api/flows/{flow_id}/versions", dependencies=dep)
    def flows_versions(flow_id: str) -> list[dict]:
        try:
            return c.flows.versions(flow_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/flows/{flow_id}/rollback", dependencies=dep)
    def flows_rollback(flow_id: str, body: RollbackBody) -> dict:
        try:
            return c.flows.rollback(flow_id, body.version)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/flows/{flow_id}/run", dependencies=dep, status_code=201)
    def flows_run(flow_id: str, body: FlowRunCreate) -> dict:
        try:
            return c.flow_runs.start(flow_id, dict(body.inputs))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/flow-runs", dependencies=dep)
    def flow_runs_list(flow_id: str | None = None, limit: int = 50) -> list[dict]:
        return c.flow_runs.list(flow_id=flow_id, limit=limit)

    @app.get("/api/flow-runs/{run_id}", dependencies=dep)
    def flow_runs_get(run_id: str) -> dict:
        try:
            return c.flow_runs.get(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/flow-runs/{run_id}/approve", dependencies=dep)
    def flow_runs_approve(run_id: str, body: FlowGateBody | None = None) -> dict:
        try:
            return c.flow_runs.approve(run_id, note=(body.note if body else ""))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/flow-runs/{run_id}/reject", dependencies=dep)
    def flow_runs_reject(run_id: str, body: FlowGateBody | None = None) -> dict:
        try:
            return c.flow_runs.reject(run_id, reason=(body.reason if body else ""))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/flow-runs/{run_id}/cancel", dependencies=dep)
    def flow_runs_cancel(run_id: str) -> dict:
        try:
            return c.flow_runs.cancel(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    # ---------------- workflows ----------------------------------------------
    @app.post("/api/workflows", dependencies=dep, status_code=201)
    def create_workflow(body: WorkflowCreate) -> dict:
        ticket_text = ""
        if body.ticket_key and c.issue_tracker:
            try:
                issue = c.issue_tracker.get_issue(body.ticket_key)
                ticket_text = f"{issue['title']}\n\n{issue['description']}"
            except Exception as exc:  # noqa: BLE001
                ticket_text = f"(failed to fetch ticket {body.ticket_key}: {exc})"
        return c.workflows.create(body.repo_id, body.goal, ticket_text=ticket_text)

    @app.get("/api/workflows", dependencies=dep)
    def list_workflows(repo_id: str | None = None) -> list[dict]:
        return c.workflows.list(repo_id)

    @app.get("/api/workflows/{wf_id}", dependencies=dep)
    def get_workflow(wf_id: str) -> dict:
        try:
            return c.workflows.get(wf_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/workflows/{wf_id}/approve-plan", dependencies=dep)
    def approve_plan(wf_id: str) -> dict:
        try:
            return c.workflows.approve_plan(wf_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/workflows/{wf_id}/approve-diff", dependencies=dep)
    def approve_diff(wf_id: str) -> dict:
        try:
            return c.workflows.approve_diff(wf_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/workflows/{wf_id}/approve-pr", dependencies=dep)
    def approve_pr(wf_id: str) -> dict:
        try:
            return c.workflows.approve_pr(wf_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/workflows/{wf_id}/reject", dependencies=dep)
    def reject_workflow(wf_id: str, body: RejectBody) -> dict:
        return c.workflows.reject(wf_id, body.reason)

    @app.post("/api/workflows/{wf_id}/cancel", dependencies=dep)
    def cancel_workflow(wf_id: str) -> dict:
        return c.workflows.cancel(wf_id)

    # ---------------- webhooks --------------------------------------------
    @app.post("/webhooks/github")
    async def github_webhook(request: Request) -> dict:
        body = await request.body()
        secret = c.settings.webhook_secret
        if secret:
            signature = request.headers.get("x-hub-signature-256", "")
            expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signature, expected):
                raise HTTPException(401, "bad signature")
        payload = await request.json()
        clone_url = (payload.get("repository") or {}).get("clone_url", "")
        html_url = (payload.get("repository") or {}).get("html_url", "")
        triggered = []
        for repo in c.pipeline.list_repos():
            if repo["url"] and repo["url"].rstrip(".git") in (clone_url.rstrip(".git"),
                                                              html_url):
                try:
                    triggered.append(c.pipeline.start_run(repo["id"], kind="incremental"))
                except ValueError:
                    pass
        return {"triggered": len(triggered)}

    # ---------------- static UI --------------------------------------------
    ui_dist = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
    if ui_dist.exists():
        app.mount("/assets", StaticFiles(directory=ui_dist / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            if full_path.startswith(("api/", "webhooks/", "metrics")):
                raise HTTPException(404)
            return FileResponse(ui_dist / "index.html")

    return app


def main() -> None:
    import uvicorn
    container = Container()
    uvicorn.run(create_app(container), host=container.settings.api_host,
                port=container.settings.api_port)


if __name__ == "__main__":
    main()
