"""Flow runner: executes a flow definition node-by-node in topological order,
persisting the run document after every step (crash-resumable, same philosophy
as the coding workflow engine — gates stay put, transient work re-runs).

Branching: a node runs when any incoming edge is *active* — its source node
completed and the edge's `when` label matches the source's `result` (edges
without a label always match). Unreached nodes are marked `skipped`.

Approval nodes pause the run (`waiting_approval`); POST approve/reject on the
run resumes or ends it. Everything is observable on the event bus under the
`flow.*` topics.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable

from codeforge import usage as usage_ctx
from codeforge.events import EventBus
from codeforge.flows.model import FlowStore, render_value, topological_order
from codeforge.flows.nodes import EXECUTORS, NODE_SPECS
from codeforge.observability import METRICS
from codeforge.storage.base import DocumentStore

log = logging.getLogger("codeforge.flows")

RUNS = "runs"
TERMINAL = {"completed", "failed", "rejected", "cancelled"}

# Which run a node executor is currently running under, so a long-running
# node (coding_workflow) can register the child resource it spawned and have
# it torn down if the run is cancelled mid-node — without threading run_id
# through every node executor's fixed (config, ctx, svc, node_def) signature.
_current_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "flow_current_run_id", default=None)


def current_run_id() -> str | None:
    return _current_run_id.get()


_child_workflows: dict[str, str] = {}   # run_id -> coding-workflow id
_child_workflows_lock = threading.Lock()

# Set by the runner around node execution so register_child_workflow can also
# persist the child id into the run document — the run monitor needs it while
# the node is still executing (to surface the child's approval gates), and
# resume() needs it to re-attach after a failure.
_child_sink: contextvars.ContextVar[Callable[[str, str, str], None] | None] = \
    contextvars.ContextVar("flow_child_sink", default=None)


def register_child_workflow(run_id: str, workflow_id: str, node_id: str = "") -> None:
    with _child_workflows_lock:
        _child_workflows[run_id] = workflow_id
    sink = _child_sink.get()
    if sink:
        try:
            sink(run_id, workflow_id, node_id)
        except Exception:  # noqa: BLE001 — bookkeeping must not kill the node
            log.exception("failed to record child workflow %s on run %s",
                          workflow_id, run_id)


def unregister_child_workflow(run_id: str) -> None:
    with _child_workflows_lock:
        _child_workflows.pop(run_id, None)


@dataclass
class FlowServices:
    """Everything node executors may touch. Notifiers/tracker/github are
    getters because the container rebuilds them on runtime reconfiguration."""
    retriever: object
    knowledge: object
    prompts: object
    specialists: object
    workflows: object
    get_notifiers: Callable[[], list]
    get_tracker: Callable[[], object | None]
    # Document connectors (Confluence / Notion / local folder), so a scheduled
    # flow can refresh the knowledge base without anyone logging in.
    get_doc_connectors: Callable[[], list] = lambda: []
    context_aggregator: object = None
    context_configs: object = None
    get_github: Callable[[], object | None] = lambda: None
    get_cicd: Callable[[], object | None] = lambda: None
    get_repo: Callable[[str], dict] | None = None
    resolver: object = None
    test_agent: object = None
    agent_profiles: object = None
    policies: object = None
    approval_tokens: object = None
    public_url: Callable[[str], str] | None = None


class FlowRunner:
    def __init__(self, store: DocumentStore, flows: FlowStore,
                 services: FlowServices, bus: EventBus):
        self.store = store
        self.flows = flows
        self.services = services
        self.bus = bus
        self._locks: dict[str, threading.Lock] = {}
        self._global = threading.Lock()

    # ---------------- public API ----------------------------------------
    def start(self, flow_id: str, inputs: dict | None = None,
              meta: dict | None = None) -> dict:
        """`meta` rides along on the run doc without entering templating —
        e.g. the scheduler tags runs it starts with schedule_id/deliver."""
        definition = self.flows.get(flow_id)
        order = topological_order(definition["nodes"], definition["edges"])
        run_id = uuid.uuid4().hex[:12]
        # Workflow-level context (the designer's Context section) rides along
        # under the reserved 'flow' context key: context-aware nodes merge
        # these sources automatically, and templates may reference
        # {{flow.context_sources}}.
        flow_context = [s for s in definition.get("context", [])
                        if s.get("enabled", True)]
        run = {
            "flow_id": flow_id, "flow_name": definition["name"],
            "flow_version": definition["version"],
            "status": "running", "error": "", "waiting": None,
            "inputs": inputs or {}, "meta": meta or {},
            "flow_context": flow_context,
            "nodes": definition["nodes"], "edges": definition["edges"],
            "order": order, "position": 0,
            "node_states": {nid: {"status": "pending"} for nid in order},
            "context": {"start": inputs or {},
                        "flow": {"context_sources": flow_context}},
            "started_at": time.time(), "finished_at": None,
        }
        self.store.put(RUNS, run_id, run)
        self.bus.publish("flow.started", run_id=run_id, flow_id=flow_id,
                         flow_name=definition["name"])
        self._spawn(run_id)
        return self.get(run_id)

    def get(self, run_id: str) -> dict:
        run = self.store.get(RUNS, run_id)
        if not run:
            raise KeyError(f"flow run {run_id} not found")
        return run

    def list(self, flow_id: str | None = None, limit: int = 50) -> list[dict]:
        filters = {"flow_id": flow_id} if flow_id else None
        rows = self.store.find(RUNS, filters=filters, limit=limit)
        slim = []
        for r in rows:
            slim.append({k: r[k] for k in
                         ("id", "flow_id", "flow_name", "flow_version", "status",
                          "error", "waiting", "inputs", "started_at", "finished_at")
                         if k in r}
                        | {"nodes_done": sum(1 for s in r["node_states"].values()
                                             if s["status"] == "done"),
                           "nodes_total": len(r["node_states"])})
        return slim

    def approve(self, run_id: str, note: str = "") -> dict:
        run = self.get(run_id)
        if run["status"] != "waiting_approval" or not run["waiting"]:
            raise ValueError(f"run is {run['status']}, not waiting for approval")
        node_id = run["waiting"]["node_id"]
        run["context"][node_id] = {"approved": True, "note": note}
        run["node_states"][node_id] = {"status": "done", "output": run["context"][node_id]}
        run["waiting"] = None
        run["status"] = "running"
        run["position"] += 1
        self.store.put(RUNS, run_id, run)
        self.bus.publish("flow.node.finished", run_id=run_id, node_id=node_id,
                         status="done", detail="approved by user")
        self._spawn(run_id)
        return self.get(run_id)

    def reject(self, run_id: str, reason: str = "") -> dict:
        run = self.get(run_id)
        if run["status"] in TERMINAL:
            return run
        if run["waiting"]:
            node_id = run["waiting"]["node_id"]
            run["node_states"][node_id] = {"status": "rejected"}
        run["status"] = "rejected"
        run["error"] = f"rejected: {reason[:300]}"
        run["waiting"] = None
        run["finished_at"] = time.time()
        self.store.put(RUNS, run_id, run)
        self.bus.publish("flow.finished", run_id=run_id, status="rejected")
        return run

    def cancel(self, run_id: str) -> dict:
        run = self.get(run_id)
        if run["status"] not in TERMINAL:
            run["status"] = "cancelled"
            run["waiting"] = None
            run["finished_at"] = time.time()
            self.store.put(RUNS, run_id, run)
            self.bus.publish("flow.finished", run_id=run_id, status="cancelled")
            # A coding_workflow node currently in flight is a separate engine
            # with its own long-running background thread — cancelling the
            # run alone leaves it running forever (orphaned, invisible,
            # still burning a real LLM call). Cancel it too.
            with _child_workflows_lock:
                child = _child_workflows.get(run_id)
            if child:
                try:
                    self.services.workflows.cancel(child)
                except Exception:
                    log.exception("failed to cancel child workflow %s for run %s",
                                  child, run_id)
        return run

    def pause(self, run_id: str) -> dict:
        """Pause a running run at the next node boundary. A node already in
        flight finishes and checkpoints its output (the CLI/LLM call cannot be
        interrupted mid-turn); the run then stops instead of advancing.
        Approval waits can't be paused — they're already stopped."""
        run = self.get(run_id)
        if run["status"] != "running":
            raise ValueError(f"run is {run['status']} — only running runs can be paused")
        run["status"] = "paused"
        self.store.put(RUNS, run_id, run)
        self.bus.publish("flow.paused", run_id=run_id, flow_id=run["flow_id"])
        return run

    def resume(self, run_id: str) -> dict:
        """Resume a paused run from where it stopped, or a failed run from the
        node it failed on. Completed nodes keep their outputs; a failed node
        re-executes. A coding_workflow node whose child is still alive (e.g.
        parked at an approval gate after the node timed out) re-attaches to it
        instead of starting over."""
        run = self.get(run_id)
        if run["status"] not in ("failed", "paused"):
            raise ValueError(f"run is {run['status']} — only failed or paused "
                             "runs can be resumed")
        if run["status"] == "failed" and run["position"] < len(run["order"]):
            node_id = run["order"][run["position"]]
            run["node_states"][node_id] = {"status": "pending"}
        run["status"] = "running"
        run["error"] = ""
        run["finished_at"] = None
        self.store.put(RUNS, run_id, run)
        self.bus.publish("flow.resumed", run_id=run_id, flow_id=run["flow_id"],
                         flow_name=run["flow_name"])
        self._spawn(run_id)
        return self.get(run_id)

    def resume_after_restart(self) -> None:
        """Waiting runs stay put; 'running' runs re-advance from their current
        position (the node at that position re-executes)."""
        for run in self.store.find(RUNS, filters={"status": "running"}, limit=100):
            log.info("resuming flow run %s at position %s", run["id"], run["position"])
            self._spawn(run["id"])

    def _record_child_workflow(self, run_id: str, workflow_id: str, node_id: str) -> None:
        """Persist a node's child coding-workflow id into the run context as
        soon as it exists — the monitor surfaces its approval gates live, and
        resume() re-attaches through it after a timeout/failure."""
        run = self.store.get(RUNS, run_id)
        if not run or run["status"] in TERMINAL:
            return
        nid = node_id or (run["order"][run["position"]]
                          if run["position"] < len(run["order"]) else "")
        if not nid:
            return
        existing = run["context"].get(nid)
        merged = dict(existing) if isinstance(existing, dict) else {}
        merged["workflow_id"] = workflow_id
        run["context"][nid] = merged
        self.store.put(RUNS, run_id, run)

    # ---------------- execution -------------------------------------------
    def _spawn(self, run_id: str) -> None:
        threading.Thread(target=self._advance_safe, args=(run_id,), daemon=True).start()

    def _advance_safe(self, run_id: str) -> None:
        with self._global:
            lock = self._locks.setdefault(run_id, threading.Lock())
        if not lock.acquire(blocking=False):
            return
        try:
            self._advance(run_id)
        except Exception as exc:  # noqa: BLE001 — engine bug or node crash
            log.exception("flow run %s crashed", run_id)
            run = self.store.get(RUNS, run_id)
            if run:
                run["status"] = "failed"
                run["error"] = str(exc)[:1000]
                run["finished_at"] = time.time()
                self.store.put(RUNS, run_id, run)
                self.bus.publish("flow.finished", run_id=run_id, status="failed",
                                 error=str(exc)[:300])
        finally:
            lock.release()

    def _advance(self, run_id: str) -> None:
        while True:
            run = self.get(run_id)
            if run["status"] != "running":
                return
            if run["position"] >= len(run["order"]):
                run["status"] = "completed"
                run["finished_at"] = time.time()
                self.store.put(RUNS, run_id, run)
                self.bus.publish("flow.finished", run_id=run_id, status="completed")
                return

            node_id = run["order"][run["position"]]
            node_def = next(n for n in run["nodes"] if n["id"] == node_id)
            spec = NODE_SPECS[node_def["type"]]

            if self.services.policies is not None \
                    and not self.services.policies.node_allowed(node_def["type"]):
                raise RuntimeError(f"node type '{node_def['type']}' is disabled "
                                   f"by org policy")

            if not self._is_reachable(run, node_id):
                run["node_states"][node_id] = {"status": "skipped"}
                run["position"] += 1
                self.store.put(RUNS, run_id, run)
                continue

            if spec.gate:
                message = render_value(node_def.get("config", {}).get("message", ""),
                                       run["context"])
                run["status"] = "waiting_approval"
                run["waiting"] = {"node_id": node_id,
                                  "label": node_def.get("label") or spec.title,
                                  "message": message}
                run["node_states"][node_id] = {"status": "waiting"}
                self.store.put(RUNS, run_id, run)
                self.bus.publish("flow.awaiting_approval", run_id=run_id,
                                 node_id=node_id, message=message)
                return

            # engine-level reliability knobs, read from the raw config (they
            # are not templates): retry a transient node failure in place
            # before failing the whole run.
            raw_config = node_def.get("config", {})
            max_attempts = 1 + max(0, int(raw_config.get("retries") or 0))
            retry_delay = max(0.0, float(raw_config.get("retry_delay_s") or 5))

            run["node_states"][node_id] = {"status": "running", "started_at": time.time()}
            self.store.put(RUNS, run_id, run)
            self.bus.publish("flow.node.started", run_id=run_id, node_id=node_id,
                             type=node_def["type"])
            started = time.time()
            # label LLM usage with this run/node so traces can be costed
            ctx_token = usage_ctx.set_context(f"flow:{run_id}:{node_id}")
            run_token = _current_run_id.set(run_id)
            sink_token = _child_sink.set(self._record_child_workflow)
            attempt = 0
            exec_ctx = self._node_context(run, spec)
            try:
                while True:
                    attempt += 1
                    try:
                        config = render_value(dict(node_def.get("config", {})),
                                              exec_ctx)
                        output = EXECUTORS[node_def["type"]](config, exec_ctx,
                                                             self.services, node_def)
                        break
                    except Exception as exc:  # noqa: BLE001 — retry, then fail the run
                        METRICS.inc("flow_node_failures_total")
                        if attempt < max_attempts:
                            self.bus.publish("flow.node.retry", run_id=run_id,
                                             node_id=node_id, attempt=attempt,
                                             max_attempts=max_attempts,
                                             error=str(exc)[:300])
                            run = self.get(run_id)
                            # a cancel/pause during backoff must win
                            if run["status"] != "running":
                                run["node_states"][node_id] = {
                                    "status": "pending", "attempts": attempt}
                                self.store.put(RUNS, run_id, run)
                                return
                            run["node_states"][node_id] = {
                                "status": "running", "started_at": started,
                                "attempts": attempt, "last_error": str(exc)[:300]}
                            self.store.put(RUNS, run_id, run)
                            time.sleep(retry_delay)
                            continue
                        run = self.get(run_id)   # a cancel may have landed mid-execution
                        run["node_states"][node_id] = {
                            "status": "failed", "error": str(exc)[:800],
                            "attempts": attempt,
                            "duration_ms": round((time.time() - started) * 1000)}
                        if run["status"] == "running":
                            run["status"] = "failed"
                            run["error"] = f"node '{node_def.get('label') or node_id}': {str(exc)[:500]}"
                            run["finished_at"] = time.time()
                            self.bus.publish("flow.finished", run_id=run_id, status="failed",
                                             node_id=node_id, error=str(exc)[:300])
                        self.store.put(RUNS, run_id, run)
                        return
            finally:
                usage_ctx.reset_context(ctx_token)
                _current_run_id.reset(run_token)
                _child_sink.reset(sink_token)
                unregister_child_workflow(run_id)

            METRICS.inc("flow_nodes_executed_total")
            METRICS.inc(f"flow_node_{node_def['type'].replace('.', '_')}_total")
            output = output if isinstance(output, dict) else {"value": output}
            # re-read before writing back: a cancel/reject may have landed while
            # the node executed — the stale copy must not resurrect the run
            run = self.get(run_id)
            run["context"][node_id] = output
            if node_def["type"] == "start":
                run["context"]["start"] = output
            run["node_states"][node_id] = {
                "status": "done", "output": output,
                "duration_ms": round((time.time() - started) * 1000),
                **({"attempts": attempt} if attempt > 1 else {})}
            if run["status"] != "running":
                if run["status"] == "paused":
                    # the node completed and checkpointed — resume must
                    # continue AFTER it, not re-execute it
                    run["position"] += 1
                self.store.put(RUNS, run_id, run)   # keep the terminal/paused status
                return
            run["position"] += 1
            self.store.put(RUNS, run_id, run)
            self.bus.publish("flow.node.finished", run_id=run_id, node_id=node_id,
                             status="done")

    def _node_context(self, run: dict, spec) -> dict:
        """The context view a node executes against. The flow's Context
        section is delivered only to shapes declared `consumes_context`;
        every other shape sees just its repo entries (kept for repository
        fallback), so knowledge/docs/notes never reach — or spend tokens
        on — shapes that have no use for them."""
        if spec.consumes_context:
            return run["context"]
        sources = run["context"].get("flow", {}).get("context_sources", [])
        repos_only = [s for s in sources if s.get("kind") == "repo"]
        if len(repos_only) == len(sources):
            return run["context"]
        ctx = dict(run["context"])
        ctx["flow"] = dict(ctx.get("flow", {}), context_sources=repos_only)
        return ctx

    def _is_reachable(self, run: dict, node_id: str) -> bool:
        incoming = [e for e in run["edges"] if e["target"] == node_id]
        if not incoming:      # start node (or detached node placed by the designer)
            node = next(n for n in run["nodes"] if n["id"] == node_id)
            return node["type"] == "start"
        for edge in incoming:
            src_state = run["node_states"].get(edge["source"], {})
            if src_state.get("status") != "done":
                continue
            when = str(edge.get("when", "") or "")
            if not when:
                return True
            result = run["context"].get(edge["source"], {}).get("result")
            if str(result).lower() == when.lower():
                return True
        return False
