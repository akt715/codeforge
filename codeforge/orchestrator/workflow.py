"""Workflow orchestrator: a persistent state machine with human approval gates.

Why not LangGraph/Temporal: see docs/adr/ADR-002. The requirements —
pause, resume, approval, checkpointing, retries, restart-survival — are
satisfied by an explicit state enum + SQLite checkpoints, with zero extra
infrastructure and full debuggability.

State diagram (happy path):

  CREATED → RETRIEVING → PLANNING → AWAITING_PLAN_APPROVAL
     → EDITING → VALIDATING → REVIEWING → AWAITING_DIFF_APPROVAL
     → COMMITTING → DRAFTING_PR → AWAITING_PR_APPROVAL
     → CREATING_PR → COMPLETED

Every transition is checkpointed to `workflows` + `workflow_events`.
AWAITING_* states only leave via an explicit approve/reject API call —
the agent can never edit code or open a PR on its own.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid

from codeforge.agents.chat import ConversationManager  # noqa: F401  (re-export convenience)
from codeforge.agents.context_aggregator import ContextAggregator
from codeforge.agents.executor import ExecutionEngine
from codeforge.agents.generator import CodeGenerator
from codeforge.agents.planner import Planner
from codeforge.agents.pr_manager import PRManager
from codeforge.agents.retriever import Retriever
from codeforge.agents.reviewer import Reviewer
from codeforge.agents.validator import Validator
from codeforge.db import Database
from codeforge.events import EventBus
from codeforge.observability import METRICS

log = logging.getLogger("codeforge.workflow")


class WF:
    CREATED = "CREATED"
    RETRIEVING = "RETRIEVING"
    PLANNING = "PLANNING"
    AWAITING_PLAN_APPROVAL = "AWAITING_PLAN_APPROVAL"
    EDITING = "EDITING"
    VALIDATING = "VALIDATING"
    REVIEWING = "REVIEWING"
    AWAITING_DIFF_APPROVAL = "AWAITING_DIFF_APPROVAL"
    COMMITTING = "COMMITTING"
    DRAFTING_PR = "DRAFTING_PR"
    AWAITING_PR_APPROVAL = "AWAITING_PR_APPROVAL"
    CREATING_PR = "CREATING_PR"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

    TERMINAL = {COMPLETED, REJECTED, FAILED, CANCELLED}
    AWAITING = {AWAITING_PLAN_APPROVAL, AWAITING_DIFF_APPROVAL, AWAITING_PR_APPROVAL}
    GATE_OF = {AWAITING_PLAN_APPROVAL: "plan", AWAITING_DIFF_APPROVAL: "diff",
               AWAITING_PR_APPROVAL: "pr"}


class WorkflowCancelled(Exception):
    """A step noticed the workflow reached a terminal state mid-flight."""


class WorkflowEngine:
    def __init__(self, db: Database, retriever: Retriever, planner: Planner,
                 generator: CodeGenerator, validator: Validator, reviewer: Reviewer,
                 pr_manager: PRManager, executor: ExecutionEngine, bus: EventBus,
                 get_repo, context_aggregator: ContextAggregator, max_retries: int = 2,
                 impact=None):
        self.db = db
        # Blast-radius analyzer (codeforge.trust.impact). Optional: when set,
        # every gate records what the change can reach, and the reviewer is
        # told who calls the code it is judging.
        self.impact_analyzer = impact
        # Optional gate policy (codeforge.trust.gates): called before any gate
        # decision is recorded; raises GatePolicyError to refuse an approval.
        self.gate_guard = None
        # Optional: wf_id -> markdown trust report for the PR description
        # (blast radius, jury, approvals, evidence hashes). Never blocks a PR.
        self.trust_report = None
        # wf_id -> retrieved context, handed from the retrieve step to the plan
        # step. Keyed per workflow: a single shared slot let two concurrent
        # workflows with the same goal plan against each other's context.
        self._ctx_cache: dict[str, object] = {}
        self.retriever = retriever
        self.context_aggregator = context_aggregator
        self.planner = planner
        self.generator = generator
        self.validator = validator
        self.reviewer = reviewer
        self.pr_manager = pr_manager
        self.executor = executor
        self.bus = bus
        self.get_repo = get_repo            # callable(repo_id) -> repo dict
        self.max_retries = max_retries
        self._locks: dict[str, threading.Lock] = {}
        self._global = threading.Lock()
        # wf_id -> in-flight generation progress for the live diff view
        # (files done/total, files currently generating, per-file durations).
        self._live: dict[str, dict] = {}
        self._live_lock = threading.Lock()

    # ------------- public API -------------------------------------------
    def create(self, repo_id: str, goal: str, ticket_text: str = "",
               context_sources: list[dict] | None = None) -> dict:
        wf_id = uuid.uuid4().hex[:12]
        now = time.time()
        self.db.execute(
            "INSERT INTO workflows (id, repo_id, goal, state, branch, "
            "context_sources_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
            (wf_id, repo_id, goal, WF.CREATED, f"codeforge/{wf_id}",
             json.dumps(context_sources or []), now, now))
        self._event(wf_id, None, WF.CREATED, goal[:200])
        if ticket_text:
            self.db.execute("INSERT INTO agent_memory (repo_id, kind, content, created_at) "
                            "VALUES (?,?,?,?)", (repo_id, f"ticket:{wf_id}", ticket_text, now))
        threading.Thread(target=self._advance_safe, args=(wf_id,), daemon=True).start()
        return self.get(wf_id)

    def get(self, wf_id: str) -> dict:
        row = self.db.query_one("SELECT * FROM workflows WHERE id=?", (wf_id,))
        if not row:
            raise KeyError(f"workflow {wf_id} not found")
        wf = dict(row)
        for col in ("plan_json", "validation_json", "review_json", "pr_json"):
            wf[col.replace("_json", "")] = json.loads(wf.pop(col) or "null")
        wf["context_sources"] = json.loads(wf.pop("context_sources_json", None) or "[]")
        ctx_row = self.db.query_one(
            "SELECT content FROM agent_memory WHERE kind=? ORDER BY id DESC LIMIT 1",
            (f"context:{wf_id}",))
        wf["context"] = json.loads(ctx_row["content"]) if ctx_row else None
        wf["timeline"] = [dict(r) for r in self.db.query(
            "SELECT ts, from_state, to_state, detail FROM workflow_events "
            "WHERE workflow_id=? ORDER BY id", (wf_id,))]
        return wf

    def list(self, repo_id: str | None = None, limit: int = 50) -> list[dict]:
        sql, params = "SELECT id FROM workflows", ()
        if repo_id:
            sql, params = sql + " WHERE repo_id=?", (repo_id,)
        rows = self.db.query(sql + " ORDER BY created_at DESC LIMIT ?", (*params, limit))
        return [self.get(r["id"]) for r in rows]

    #: Columns a list row needs. Deliberately excludes the heavy ones —
    #: `diff_text` alone averaged 2 KB per workflow and up to megabytes.
    SUMMARY_COLUMNS = ("id", "repo_id", "goal", "state", "branch", "error",
                       "attempts", "created_at", "updated_at")

    def list_summaries(self, repo_id: str | None = None, limit: int = 50,
                       states: tuple[str, ...] | None = None) -> list[dict]:
        """One query, no JSON decoding, no per-row timeline/context reads.

        `list()` materialises every workflow in full (plan, diff, review,
        timeline, context) — right for an export, wrong for anything polled.
        The Inbox badge, the attention feed and the studio's workflow list only
        ever render id/goal/state, so they read this instead.
        """
        where, params = [], []
        if repo_id:
            where.append("repo_id=?")
            params.append(repo_id)
        if states:
            where.append(f"state IN ({','.join('?' * len(states))})")
            params.extend(states)
        sql = f"SELECT {', '.join(self.SUMMARY_COLUMNS)} FROM workflows"
        if where:
            sql += " WHERE " + " AND ".join(where)
        rows = self.db.query(sql + " ORDER BY created_at DESC LIMIT ?", (*params, limit))
        return [dict(r) for r in rows]

    def approve_plan(self, wf_id: str, actor: str = "user", role: str = "",
                     note: str = "") -> dict:
        return self._approve(wf_id, WF.AWAITING_PLAN_APPROVAL, WF.EDITING, actor, role, note)

    def approve_diff(self, wf_id: str, actor: str = "user", role: str = "",
                     note: str = "") -> dict:
        return self._approve(wf_id, WF.AWAITING_DIFF_APPROVAL, WF.COMMITTING, actor, role,
                             note)

    def approve_pr(self, wf_id: str, actor: str = "user", role: str = "",
                   note: str = "") -> dict:
        return self._approve(wf_id, WF.AWAITING_PR_APPROVAL, WF.CREATING_PR, actor, role, note)

    def reject(self, wf_id: str, reason: str = "", actor: str = "user",
               role: str = "") -> dict:
        wf = self.get(wf_id)
        if wf["state"] in WF.TERMINAL:
            return wf
        self._record_decision(wf_id, WF.GATE_OF.get(wf["state"], wf["state"].lower()),
                              "rejected", actor, role, reason)
        self._set_state(wf_id, wf["state"], WF.REJECTED,
                        f"rejected by {actor}: {reason[:300]}")
        self.executor.cleanup(wf_id)
        return self.get(wf_id)

    def cancel(self, wf_id: str, actor: str = "user", role: str = "") -> dict:
        wf = self.get(wf_id)
        if wf["state"] not in WF.TERMINAL:
            self._record_decision(wf_id, WF.GATE_OF.get(wf["state"], wf["state"].lower()),
                                  "cancelled", actor, role, "")
            self._set_state(wf_id, wf["state"], WF.CANCELLED, f"cancelled by {actor}")
            self.executor.cleanup(wf_id)
        return self.get(wf_id)

    def decisions(self, wf_id: str) -> list[dict]:
        """Every human decision on this workflow's gates, oldest first."""
        return [dict(r) for r in self.db.query(
            "SELECT gate, decision, actor, role, note, ts FROM workflow_decisions "
            "WHERE workflow_id=? ORDER BY id", (wf_id,))]

    def _record_decision(self, wf_id: str, gate: str, decision: str, actor: str,
                         role: str, note: str) -> None:
        self.db.execute(
            "INSERT INTO workflow_decisions (workflow_id, gate, decision, actor, role, "
            "note, ts) VALUES (?,?,?,?,?,?,?)",
            (wf_id, gate, decision, actor or "user", role or "", (note or "")[:1000],
             time.time()))

    # ------------- model provenance ------------------------------------------
    def models(self, wf_id: str) -> list[dict]:
        """Which provider/model produced each step's output, in order. The
        platform model can be switched at runtime, so "the current setting" is
        not an answer to "which model wrote this code" — this is."""
        return [json.loads(r["content"]) for r in self.db.query(
            "SELECT content FROM agent_memory WHERE kind=? ORDER BY id", (f"models:{wf_id}",))]

    def _record_model(self, wf: dict, step: str, llm) -> None:
        try:
            provider = str(getattr(llm, "name", "") or "")
            model = str(getattr(llm, "model", "") or "")
        except Exception:                                   # noqa: BLE001
            provider, model = "", ""
        self.db.execute("INSERT INTO agent_memory (repo_id, kind, content, created_at) "
                        "VALUES (?,?,?,?)", (wf["repo_id"], f"models:{wf['id']}",
                                             json.dumps({"step": step, "provider": provider,
                                                         "model": model, "ts": time.time()}),
                                             time.time()))

    # ------------- blast radius ---------------------------------------------
    def impact(self, wf_id: str, refresh: bool = False) -> dict:
        """Blast radius recorded at each gate: `plan` (the files the plan
        names) and `diff` (the change actually produced). Computed on demand
        for a stage that has not recorded one yet (older workflows)."""
        wf = self.get(wf_id)
        out: dict = {"workflow_id": wf_id, "plan": None, "diff": None,
                     "available": self.impact_analyzer is not None}
        for stage in ("plan", "diff"):
            row = self.db.query_one(
                "SELECT content FROM agent_memory WHERE kind=? ORDER BY id DESC LIMIT 1",
                (f"impact:{stage}:{wf_id}",))
            if row and not refresh:
                out[stage] = json.loads(row["content"])
        if self.impact_analyzer is None:
            return out
        if out["plan"] is None and wf.get("plan"):
            out["plan"] = self._record_impact(wf, "plan")
        if out["diff"] is None and wf.get("diff_text"):
            out["diff"] = self._record_impact(wf, "diff")
        return out

    def _record_impact(self, wf: dict, stage: str, diff: str = "") -> dict | None:
        """Compute + persist one stage's blast radius. Never raises: impact is
        advice for the human, and a graph hiccup must not fail the workflow."""
        if self.impact_analyzer is None:
            return None
        try:
            if stage == "diff":
                result = self.impact_analyzer.for_diff(wf["repo_id"], diff or wf.get("diff_text") or "")
            else:
                paths = [f.get("path", "") for f in (wf.get("plan") or {}).get(
                    "files_to_change", []) if f.get("path")]
                result = self.impact_analyzer.for_paths(wf["repo_id"], paths)
        except Exception:                                   # noqa: BLE001
            log.warning("impact analysis failed for workflow %s (%s)", wf["id"], stage,
                        exc_info=True)
            return None
        now = time.time()
        self.db.execute("INSERT INTO agent_memory (repo_id, kind, content, created_at) "
                        "VALUES (?,?,?,?)", (wf["repo_id"], f"impact:{stage}:{wf['id']}",
                                             json.dumps(result), now))
        # A few bytes beside the full result (tens of KB): what dashboards
        # aggregate over hundreds of workflows without parsing every graph walk.
        self.db.execute("INSERT INTO agent_memory (repo_id, kind, content, created_at) "
                        "VALUES (?,?,?,?)", (wf["repo_id"], f"risk:{stage}:{wf['id']}",
                                             json.dumps({"score": result["risk"]["score"],
                                                         "level": result["risk"]["level"]}),
                                             now))
        return result

    def retry_pr(self, wf_id: str) -> dict:
        """Retry only the push/PR step after a FAILED workflow that had
        already committed — e.g. a push that 403'd for lack of upstream
        write access, now fixed by the fork fallback, or a transient
        network/API error. Skips plan/edit/validate/review/commit entirely:
        those already happened and were approved, and the committed branch
        is still sitting in the workspace (FAILED never triggers cleanup)."""
        wf = self.get(wf_id)
        if wf["state"] != WF.FAILED:
            raise ValueError(f"workflow is {wf['state']}, not FAILED")
        # only meaningful once a commit exists — earlier failures (plan,
        # generation, validation, review) have nothing to reuse
        reached_commit = any(e["to_state"] in (WF.DRAFTING_PR, WF.AWAITING_PR_APPROVAL,
                                               WF.CREATING_PR)
                             for e in wf["timeline"])
        if not reached_commit:
            raise ValueError("workflow failed before a commit existed — "
                             "use restart instead")
        ws = self.executor.workspace_path(wf_id)
        if not ws.exists():
            raise ValueError("workspace no longer exists — use restart instead")
        self.db.execute("UPDATE workflows SET state=?, error=?, updated_at=? WHERE id=?",
                        (WF.CREATING_PR, "", time.time(), wf_id))
        self._event(wf_id, WF.FAILED, WF.CREATING_PR, "retrying push/PR creation")
        threading.Thread(target=self._advance_safe, args=(wf_id,), daemon=True).start()
        return self.get(wf_id)

    def live_diff(self, wf_id: str) -> dict:
        """Real-time view of the agent's edits: the workspace's current diff
        split per file, plus generation progress (files done/total, files
        being generated right now, ETA). Falls back to the stored diff once
        the workspace is gone. Polled by the studio's live code preview."""
        wf = self.get(wf_id)
        ws = self.executor.workspace_path(wf_id)
        diff_text, live_ws = "", False
        if ws.exists():
            try:
                diff_text = self.executor.diff(wf_id)
                live_ws = True
            except Exception:  # noqa: BLE001 — mid-write git hiccup; next poll catches up
                log.debug("live diff unavailable for %s", wf_id, exc_info=True)
        if not diff_text:
            diff_text = wf.get("diff_text") or ""
        with self._live_lock:
            live = {k: (list(v) if isinstance(v, list) else v)
                    for k, v in (self._live.get(wf_id) or {}).items()}
        durations = live.pop("durations", [])
        eta = None
        if durations and live.get("files_total"):
            remaining = max(live["files_total"] - live.get("files_done", 0), 0)
            workers = max(len(live.get("active", [])), 1)
            eta = round(sum(durations) / len(durations) * remaining / workers)
        return {"workflow_id": wf_id, "state": wf["state"],
                "editing": live_ws and wf["state"] == WF.EDITING,
                "files": parse_unified_diff(diff_text),
                "files_analyzed": len((wf.get("context") or {}).get("files", [])),
                "progress": live | {"eta_seconds": eta}}

    def resume_all_after_restart(self) -> None:
        """Workflows survive restarts: AWAITING_* stay put; transient states re-run."""
        rows = self.db.query(
            "SELECT id, state FROM workflows WHERE state NOT IN "
            "('COMPLETED','REJECTED','FAILED','CANCELLED',"
            "'AWAITING_PLAN_APPROVAL','AWAITING_DIFF_APPROVAL','AWAITING_PR_APPROVAL')")
        for row in rows:
            log.info("resuming workflow %s from %s", row["id"], row["state"])
            threading.Thread(target=self._advance_safe, args=(row["id"],), daemon=True).start()

    # ------------- state machine ------------------------------------------
    def _approve(self, wf_id: str, expected: str, next_state: str, actor: str = "user",
                 role: str = "", note: str = "") -> dict:
        wf = self.get(wf_id)
        if wf["state"] != expected:
            raise ValueError(f"workflow is in {wf['state']}, not {expected}")
        if self.gate_guard is not None:
            self.gate_guard(wf_id, WF.GATE_OF[expected], actor or "user", role, note)
        self._record_decision(wf_id, WF.GATE_OF[expected], "approved", actor, role, note)
        self._set_state(wf_id, expected, next_state, f"approved by {actor or 'user'}")
        threading.Thread(target=self._advance_safe, args=(wf_id,), daemon=True).start()
        return self.get(wf_id)

    def _advance_safe(self, wf_id: str) -> None:
        with self._global:
            lock = self._locks.setdefault(wf_id, threading.Lock())
        if not lock.acquire(blocking=False):
            return
        try:
            self._advance(wf_id)
        except WorkflowCancelled as exc:
            log.info("workflow %s stopped mid-step: %s", wf_id, exc)
        except Exception as exc:
            log.exception("workflow %s failed", wf_id)
            # A step blowing up after a cancel/reject must not overwrite the
            # terminal state with FAILED.
            if self._is_terminal(wf_id):
                return
            self.db.execute("UPDATE workflows SET state=?, error=?, updated_at=? WHERE id=?",
                            (WF.FAILED, str(exc)[:1000], time.time(), wf_id))
            self._event(wf_id, None, WF.FAILED, str(exc)[:300])
            METRICS.inc("workflows_failed")
        finally:
            lock.release()

    def _is_terminal(self, wf_id: str) -> bool:
        row = self.db.query_one("SELECT state FROM workflows WHERE id=?", (wf_id,))
        return bool(row and row["state"] in WF.TERMINAL)

    def _advance(self, wf_id: str) -> None:
        while True:
            wf = self.get(wf_id)
            state = wf["state"]
            if state in WF.TERMINAL or state in WF.AWAITING:
                return
            handler = {
                WF.CREATED: self._do_retrieve,
                WF.RETRIEVING: self._do_retrieve,
                WF.PLANNING: self._do_plan,
                WF.EDITING: self._do_edit,
                WF.VALIDATING: self._do_validate,
                WF.REVIEWING: self._do_review,
                WF.COMMITTING: self._do_commit,
                WF.DRAFTING_PR: self._do_draft_pr,
                WF.CREATING_PR: self._do_create_pr,
            }[state]
            handler(wf)

    def _with_retry(self, wf: dict, step_name: str, fn):
        last = None
        for attempt in range(self.max_retries + 1):
            if self._is_terminal(wf["id"]):
                raise WorkflowCancelled(f"{step_name} aborted (workflow is terminal)")
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                last = exc
                log.warning("workflow %s step %s attempt %s failed: %s",
                            wf["id"], step_name, attempt + 1, exc)
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"{step_name} failed after {self.max_retries + 1} attempts: {last}")

    # ------------- steps -------------------------------------------------
    def _do_retrieve(self, wf: dict) -> None:
        self._set_state(wf["id"], wf["state"], WF.RETRIEVING, "retrieving context")
        repo = self.get_repo(wf["repo_id"])
        self.retriever.set_repo_root(wf["repo_id"], repo["local_path"])
        ctx = self._with_retry(wf, "retrieve", lambda: self.context_aggregator.gather(
            wf["repo_id"], wf["goal"], wf["context_sources"], k=10))
        self.db.execute("INSERT INTO agent_memory (repo_id, kind, content, created_at) VALUES (?,?,?,?)",
                        (wf["repo_id"], f"context:{wf['id']}",
                         json.dumps({"files": ctx.file_list(),
                                     "sources_consulted": ctx.sources_consulted,
                                     "confidence": ctx.confidence}), time.time()))
        self._ctx_cache[wf["id"]] = ctx
        self._set_state(wf["id"], WF.RETRIEVING, WF.PLANNING,
                        f"retrieved {len(ctx.snippets)} snippets from {len(ctx.file_list())} files "
                        f"across {len(ctx.sources_consulted)} source(s), confidence={ctx.confidence}")

    def _do_plan(self, wf: dict) -> None:
        ctx = self._ctx_cache.pop(wf["id"], None)
        if ctx is None or ctx.query != wf["goal"]:
            repo = self.get_repo(wf["repo_id"])
            self.retriever.set_repo_root(wf["repo_id"], repo["local_path"])
            ctx = self.context_aggregator.gather(wf["repo_id"], wf["goal"], wf["context_sources"], k=10)
        ticket = self.db.query_one(
            "SELECT content FROM agent_memory WHERE kind=? ORDER BY id DESC LIMIT 1",
            (f"ticket:{wf['id']}",))
        self._progress(wf["id"], "asking the model for an implementation plan…")
        plan = self._with_retry(wf, "plan", lambda: self.planner.plan(
            wf["goal"], ctx, ticket_text=ticket["content"] if ticket else ""))
        self.db.execute("UPDATE workflows SET plan_json=?, updated_at=? WHERE id=?",
                        (json.dumps(plan), time.time(), wf["id"]))
        self._record_model(wf, "plan", self.planner.llm)
        if not plan.get("files_to_change"):
            # The planner declining to name any file is a planning failure, not
            # something to march through EDITING/VALIDATING with a no-op plan
            # (auto-approve flows would otherwise fail much later with a
            # misleading "no changes were produced by the generator").
            raise RuntimeError(
                "planner produced no file changes: "
                f"{plan.get('summary', 'no reason given')[:500]}")
        # What the plan can reach, recorded before the gate opens so the
        # approver sees it with the plan (and the evidence pack can sign it).
        impact = self._record_impact({**wf, "plan": plan}, "plan")
        if impact:
            self._progress(wf["id"], f"blast radius: risk {impact['risk']['score']}/100 "
                                     f"({impact['risk']['level']})")
        self._set_state(wf["id"], WF.PLANNING, WF.AWAITING_PLAN_APPROVAL,
                        f"plan ready: {len(plan.get('files_to_change', []))} file(s), "
                        f"complexity={plan.get('estimated_complexity')}, "
                        f"confidence={plan.get('confidence')}")
        self.bus.publish("workflow.awaiting_approval", workflow_id=wf["id"], gate="plan")

    def _progress(self, wf_id: str, detail: str) -> None:
        """Live sub-step feed (workflow.progress) for the run monitor — the
        state transitions alone leave minutes of silence during editing."""
        self.bus.publish("workflow.progress", workflow_id=wf_id, detail=detail)

    def _do_edit(self, wf: dict) -> None:
        repo = self.get_repo(wf["repo_id"])
        self.retriever.set_repo_root(wf["repo_id"], repo["local_path"])
        self.executor.prepare(wf["id"], repo["local_path"], wf["branch"])
        total = len((wf["plan"] or {}).get("files_to_change", []))
        live = {"files_total": total, "files_done": 0, "files_failed": 0,
                "active": [], "current_action": "", "durations": [],
                "started_at": time.time()}
        with self._live_lock:
            self._live[wf["id"]] = live
        file_started: dict[str, float] = {}

        def on_file(info: dict) -> None:
            # structured per-file feed from the (possibly concurrent)
            # generator — feeds the live diff view's progress/ETA
            now = time.time()
            with self._live_lock:
                if info["status"] == "generating":
                    file_started[info["path"]] = now
                    if info["path"] not in live["active"]:
                        live["active"].append(info["path"])
                    live["current_action"] = f"{info['action']} {info['path']}"
                else:
                    live["files_done"] += 1
                    if info["status"] == "failed":
                        live["files_failed"] += 1
                    if info["path"] in live["active"]:
                        live["active"].remove(info["path"])
                    started = file_started.pop(info["path"], None)
                    if started is not None:
                        live["durations"].append(now - started)

        results = self.generator.apply_plan(wf["id"], wf["repo_id"], wf["plan"],
                                            on_progress=lambda d: self._progress(wf["id"], d),
                                            should_abort=lambda: self._is_terminal(wf["id"]),
                                            on_file=on_file)
        if self._is_terminal(wf["id"]):
            raise WorkflowCancelled("editing aborted (workflow is terminal)")
        self._record_model(wf, "edit", self.generator.llm)
        failures = [r for r in results if not r.get("ok")]
        if failures and len(failures) == len(results):
            raise RuntimeError(f"all file generations failed: {failures[:3]}")
        self._set_state(wf["id"], WF.EDITING, WF.VALIDATING,
                        f"edited {len(results) - len(failures)}/{len(results)} file(s)")

    def _do_validate(self, wf: dict) -> None:
        self._progress(wf["id"], "running validation (tests/lint) in the workspace…")
        validation = self.validator.validate(wf["id"])
        self.db.execute("UPDATE workflows SET validation_json=?, updated_at=? WHERE id=?",
                        (json.dumps(validation), time.time(), wf["id"]))
        detail = "validation " + ("passed" if validation["passed"] else "FAILED")
        attempts = wf["attempts"] or 0
        if not validation["passed"] and attempts < 1:
            # one self-heal attempt: regenerate with the failure in context
            self.db.execute("UPDATE workflows SET attempts=? WHERE id=?", (attempts + 1, wf["id"]))
            self._set_state(wf["id"], WF.VALIDATING, WF.EDITING, detail + " — retrying generation")
            return
        self._set_state(wf["id"], WF.VALIDATING, WF.REVIEWING, detail)

    def _do_review(self, wf: dict) -> None:
        diff = self.executor.diff(wf["id"])
        if not diff.strip():
            raise RuntimeError("no changes were produced by the generator")
        impact = self._record_impact(wf, "diff", diff=diff)
        impact_text = ""
        if impact:
            from codeforge.trust.impact import render_impact
            impact_text = render_impact(impact)
        self._progress(wf["id"], f"reviewing the diff ({len(diff.splitlines())} lines)…")
        review = self._with_retry(wf, "review", lambda: self.reviewer.review(
            wf["plan"], diff, wf["validation"] or {}, impact=impact_text))
        self.db.execute("UPDATE workflows SET review_json=?, diff_text=?, updated_at=? WHERE id=?",
                        (json.dumps(review), diff, time.time(), wf["id"]))
        self._record_model(wf, "review", self.reviewer.llm)
        self._set_state(wf["id"], WF.REVIEWING, WF.AWAITING_DIFF_APPROVAL,
                        f"review: {review.get('verdict')} (score {review.get('score')})")
        self.bus.publish("workflow.awaiting_approval", workflow_id=wf["id"], gate="diff")

    def _do_commit(self, wf: dict) -> None:
        title = (wf["plan"] or {}).get("summary", wf["goal"])[:70]
        commit = self.executor.commit(wf["id"], f"{title}\n\nWorkflow: {wf['id']}\nGoal: {wf['goal']}")
        self._set_state(wf["id"], WF.COMMITTING, WF.DRAFTING_PR, f"committed {commit[:10]}")

    def _do_draft_pr(self, wf: dict) -> None:
        self._progress(wf["id"], "drafting the pull-request title and description…")
        pr_content = self._with_retry(wf, "draft_pr", lambda: self.pr_manager.draft(
            wf["plan"] or {}, wf["diff_text"] or "", wf["validation"] or {}))
        self.db.execute("UPDATE workflows SET pr_json=?, updated_at=? WHERE id=?",
                        (json.dumps({"content": pr_content}), time.time(), wf["id"]))
        self._record_model(wf, "draft_pr", self.pr_manager.llm)
        self._set_state(wf["id"], WF.DRAFTING_PR, WF.AWAITING_PR_APPROVAL,
                        "PR drafted — awaiting approval: 'Would you like me to create the Pull Request?'")
        self.bus.publish("workflow.awaiting_approval", workflow_id=wf["id"], gate="pr")

    def _do_create_pr(self, wf: dict) -> None:
        repo = self.get_repo(wf["repo_id"])
        pr = wf["pr"] or {}
        content = pr.get("content", {})
        if repo["url"]:
            gp = self.pr_manager.git_provider
            push_url, head = repo["url"], wf["branch"]
            # Direct push requires write access to the upstream. Without it
            # (contributing to a third-party repo), use the fork flow: push
            # the branch to the token user's fork and open a cross-repo PR
            # with head "owner:branch".
            if gp is not None and hasattr(gp, "can_push") and hasattr(gp, "ensure_fork"):
                try:
                    direct = gp.can_push(repo["url"])
                except Exception:  # noqa: BLE001 — probe failed; try the direct path
                    log.warning("push-permission probe failed for %s; "
                                "attempting direct push", repo["url"], exc_info=True)
                    direct = True
                if not direct:
                    self._progress(wf["id"],
                                   "no write access to the upstream — forking and "
                                   "pushing the branch to the fork…")
                    fork = self._with_retry(wf, "ensure_fork",
                                            lambda: gp.ensure_fork(repo["url"]))
                    push_url = fork["url"]
                    head = f"{fork['owner']}:{wf['branch']}"
                    self._event(wf["id"], None, WF.CREATING_PR,
                                f"no write access to upstream — using fork {fork['slug']}")
            self.executor.push(wf["id"], push_url, wf["branch"],
                               token=gp.token if gp else "")
            if self.trust_report is not None:
                try:
                    content = {**content, "trust_report": self.trust_report(wf["id"])}
                except Exception:                           # noqa: BLE001
                    log.warning("trust report unavailable for %s", wf["id"], exc_info=True)
            created = self._with_retry(wf, "create_pr", lambda: self.pr_manager.create(
                repo["url"], head, repo["default_branch"], content))
        else:
            created = {"url": "", "number": None,
                       "note": "local repo — branch committed in workspace, no remote PR"}
        pr["created"] = created
        self.db.execute("UPDATE workflows SET pr_json=?, updated_at=? WHERE id=?",
                        (json.dumps(pr), time.time(), wf["id"]))
        self._set_state(wf["id"], WF.CREATING_PR, WF.COMPLETED,
                        f"PR created: {created.get('url') or created.get('note', '')}")
        METRICS.inc("workflows_completed")
        self.bus.publish("workflow.completed", workflow_id=wf["id"], pr=created)

    # ------------- persistence helpers ------------------------------------
    def _set_state(self, wf_id: str, from_state: str | None, to_state: str, detail: str = "") -> None:
        # A step finishing after a cancel/reject must not resurrect the workflow.
        # The guard is part of the UPDATE itself: a separate SELECT-then-UPDATE
        # let a cancel land between the two, and the step's write then
        # overwrote CANCELLED with RETRIEVING — the workflow ran on after the
        # user stopped it.
        if to_state in WF.TERMINAL:
            self.db.execute("UPDATE workflows SET state=?, updated_at=? WHERE id=?",
                            (to_state, time.time(), wf_id))
        else:
            terminal = tuple(WF.TERMINAL)
            cur = self.db.execute(
                "UPDATE workflows SET state=?, updated_at=? WHERE id=? "
                f"AND state NOT IN ({','.join('?' * len(terminal))})",
                (to_state, time.time(), wf_id, *terminal))
            if cur.rowcount == 0:
                return
        if to_state in WF.TERMINAL:
            with self._live_lock:
                self._live.pop(wf_id, None)
            self._ctx_cache.pop(wf_id, None)
        self._event(wf_id, from_state, to_state, detail)
        log.info("workflow %s: %s → %s (%s)", wf_id, from_state, to_state, detail,
                 extra={"workflow_id": wf_id})

    def _event(self, wf_id: str, from_state: str | None, to_state: str, detail: str) -> None:
        self.db.execute(
            "INSERT INTO workflow_events (workflow_id, ts, from_state, to_state, detail) "
            "VALUES (?,?,?,?,?)", (wf_id, time.time(), from_state, to_state, detail))
        self.bus.publish("workflow.transition", workflow_id=wf_id,
                         from_state=from_state, to_state=to_state, detail=detail)


def parse_unified_diff(diff_text: str, max_lines_per_file: int = 4000) -> list[dict]:
    """Split `git diff` output into per-file entries for the live diff view:
    path, status (added/modified/deleted/renamed), +/- counts, raw lines."""
    files: list[dict] = []
    cur: dict | None = None
    for line in diff_text.splitlines():
        if line.startswith("diff --git"):
            parts = line.split(" b/", 1)
            path = parts[1] if len(parts) == 2 else line.split()[-1]
            cur = {"path": path, "status": "modified", "additions": 0,
                   "deletions": 0, "lines": [], "truncated": False}
            files.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith("new file"):
            cur["status"] = "added"
        elif line.startswith("deleted file"):
            cur["status"] = "deleted"
        elif line.startswith("rename from"):
            cur["status"] = "renamed"
        if line.startswith("+") and not line.startswith("+++"):
            cur["additions"] += 1
        elif line.startswith("-") and not line.startswith("---"):
            cur["deletions"] += 1
        if len(cur["lines"]) < max_lines_per_file:
            cur["lines"].append(line)
        else:
            cur["truncated"] = True
    return files
