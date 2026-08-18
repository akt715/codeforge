"""Repository ingestion pipeline.

Design:
- Every run's per-file work queue lives in SQLite (file_tasks), so state
  survives restarts: on boot, runs stuck in 'running' are demoted to
  'paused' and can be resumed exactly where they left off.
- One worker thread per active run pulls pending tasks and processes them
  through stages: read → parse → link(graph) → embed. Control commands
  (pause/resume/stop/cancel) flip an in-memory flag *and* the DB status.
- Incremental syncs diff last_indexed_commit..HEAD with rename detection
  and only touch affected nodes.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from codeforge.config import Settings
from codeforge.db import Database
from codeforge.events import EventBus
from codeforge.graph.base import GraphStore
from codeforge.graph.schema import EdgeKind, GraphNode, NodeKind, node_id
from codeforge.ingestion import gitops
from codeforge.ingestion.linker import GraphLinker
from codeforge.observability import METRICS
from codeforge.parsing.base import get_parser_for, supported_extensions
from codeforge.vector.base import EmbeddingModel, VectorStore

log = logging.getLogger("codeforge.pipeline")

DOC_EXTENSIONS = {".md", ".rst", ".txt"}
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")

RUNNING, PAUSED, STOPPING, STOPPED = "running", "paused", "stopping", "stopped"
CANCELLED, COMPLETED, FAILED, PENDING = "cancelled", "completed", "failed", "pending"
ACTIVE_STATES = {PENDING, RUNNING, PAUSED, STOPPING}
# Immutable once reached. STOPPED is deliberately not terminal — stop() keeps
# the remaining queue precisely so resume() can pick the run back up.
TERMINAL_STATES = (COMPLETED, FAILED, CANCELLED)


class _RunControl:
    def __init__(self) -> None:
        self.pause = threading.Event()
        self.stop = threading.Event()      # graceful: finish current file, keep queue
        self.cancel = threading.Event()    # abort: mark run cancelled
        self.current_file: str = ""
        self.current_stage: str = ""
        self.recent_done: deque[float] = deque(maxlen=200)   # completion timestamps
        self.started_at: float = time.time()


class PipelineService:
    def __init__(self, settings: Settings, db: Database, graph: GraphStore,
                 vectors: VectorStore, embedder: EmbeddingModel, bus: EventBus):
        self.settings = settings
        self.db = db
        self.graph = graph
        self.vectors = vectors
        self.embedder = embedder
        self.bus = bus
        self._controls: dict[str, _RunControl] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        # Serialises the active-run check against its claim write in start_run.
        # Separate from _lock (which guards the thread/control registries) so
        # planning never contends with a running worker.
        self._start_lock = threading.Lock()
        self._planning: set[str] = set()
        self.recover_after_restart()

    # ================= repository registration =========================
    def register_repo(self, url: str = "", local_path: str = "", name: str = "",
                      branch: str = "") -> dict:
        repo_id = uuid.uuid4().hex[:12]
        if url and not local_path:
            name = name or url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
            dest = (self.settings.repos_dir / f"{name}-{repo_id}").resolve()
            log.info("cloning %s", url, extra={"repo_id": repo_id})
            gitops.clone(url, dest, depth=self.settings.clone_depth,
                         token=self.settings.github_token)
            local_path = str(dest)
            branch = branch or gitops.default_branch(dest)
        else:
            local_path = str(Path(local_path).resolve())
            name = name or Path(local_path).name
            if gitops.is_git_repo(Path(local_path)):
                branch = branch or gitops.default_branch(Path(local_path))
        now = time.time()
        self.db.execute(
            "INSERT INTO repos (id, name, url, local_path, default_branch, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (repo_id, name, url, local_path, branch or "main", now, now))
        self.graph.upsert_nodes([GraphNode(
            id=node_id(repo_id, NodeKind.REPOSITORY, repo_id), repo_id=repo_id,
            kind=NodeKind.REPOSITORY, name=name, qualified_name=name,
            metadata={"url": url, "branch": branch})])
        return self.get_repo(repo_id)

    def get_repo(self, repo_id: str) -> dict:
        row = self.db.query_one("SELECT * FROM repos WHERE id=?", (repo_id,))
        if not row:
            raise KeyError(f"repo {repo_id} not found")
        return dict(row)

    def list_repos(self) -> list[dict]:
        active = self.active_runs_by_repo()
        out = []
        for row in self.db.query("SELECT * FROM repos ORDER BY created_at DESC"):
            d = dict(row)
            d["graph"] = self.graph.stats(d["id"])
            d["embeddings"] = self.vectors.count(d["id"])
            d["active_run"] = active.get(d["id"])
            out.append(d)
        return out

    def active_runs_by_repo(self) -> dict[str, dict]:
        """Progress of the in-flight run per repo, so a repo list can show live
        sync state. Two queries regardless of repo count — the dashboard polls
        this every couple of seconds while a sync is running."""
        runs = [dict(r) for r in self.db.query(
            "SELECT id, repo_id, kind, status, total_files, error, created_at"
            " FROM pipeline_runs WHERE status IN ('pending','running','paused','stopping')"
            " ORDER BY created_at")]
        if not runs:
            return {}
        placeholders = ",".join("?" * len(runs))
        done = {r["run_id"]: r["c"] for r in self.db.query(
            f"SELECT run_id, COUNT(*) c FROM file_tasks WHERE run_id IN ({placeholders})"
            " AND status IN ('completed','failed','skipped') GROUP BY run_id",
            tuple(r["id"] for r in runs))}
        out: dict[str, dict] = {}
        for run in runs:
            total = run["total_files"] or 0
            run["done"] = done.get(run["id"], 0)
            run["percent"] = round(run["done"] / total * 100, 1) if total else 0.0
            ctl = self._controls.get(run["id"])
            run["current_file"] = ctl.current_file if ctl else ""
            out[run["repo_id"]] = run      # ORDER BY created_at: newest wins
        return out

    def delete_repo(self, repo_id: str) -> None:
        for run in self.db.query(
                "SELECT id FROM pipeline_runs WHERE repo_id=? AND status IN "
                "('pending','running','paused','stopping')", (repo_id,)):
            self.cancel(run["id"])
        self.graph.delete_repo(repo_id)
        self.vectors.delete_repo(repo_id)
        self.db.execute("DELETE FROM file_tasks WHERE run_id IN "
                        "(SELECT id FROM pipeline_runs WHERE repo_id=?)", (repo_id,))
        self.db.execute("DELETE FROM pipeline_runs WHERE repo_id=?", (repo_id,))
        self.db.execute("DELETE FROM repos WHERE id=?", (repo_id,))

    # ================= run lifecycle ====================================
    def start_run(self, repo_id: str, kind: str = "full",
                  only_paths: list[str] | None = None) -> dict:
        repo = self.get_repo(repo_id)
        # Claim the repo *before* planning the run. Planning a managed
        # incremental fetches the remote first, and on a large repo that takes
        # long enough (tens of seconds) for a second Sync click to sail past a
        # check-then-insert guard — which is how one repo ended up with two
        # concurrent runs grinding through the same 1810 files. The claim row
        # is written while holding the lock, so the loser of the race sees it
        # and gets the usual "already active" rejection.
        run_id = uuid.uuid4().hex[:12]
        now = time.time()
        with self._start_lock:
            active = self.db.query_one(
                "SELECT id FROM pipeline_runs WHERE repo_id=? AND status IN "
                "('pending','running','paused','stopping')", (repo_id,))
            if active:
                raise ValueError(f"run {active['id']} is already active for this repo")
            self.db.execute(
                "INSERT INTO pipeline_runs (id, repo_id, kind, status, total_files,"
                " created_at) VALUES (?,?,?,?,?,?)",
                (run_id, repo_id, kind, PENDING, 0, now))
            # Exempt from orphan-healing until the worker exists: the row is
            # legitimately PENDING-with-no-thread for as long as planning runs.
            self._planning.add(run_id)

        repo_dir = Path(repo["local_path"])
        try:
            if kind == "incremental" and repo["last_indexed_commit"] and gitops.is_git_repo(repo_dir):
                if repo["url"]:
                    # managed clone: mirror the remote, then diff commit → commit
                    gitops.fetch_and_update(repo_dir, repo["default_branch"])
                    new_commit = gitops.head_commit(repo_dir)
                    changes = gitops.diff_commits(repo_dir, repo["last_indexed_commit"], new_commit)
                else:
                    # developer working copy: the truth is on disk, not in HEAD —
                    # pick up uncommitted edits and untracked files too
                    new_commit = gitops.head_commit(repo_dir)
                    changes = gitops.diff_working_tree(repo_dir, repo["last_indexed_commit"])
                for path in changes.to_remove:
                    self._remove_file_from_index(repo_id, path)
                paths = [p for p in changes.to_index if self._indexable(repo_dir / p, p)]
                if not paths:
                    self.db.execute("UPDATE repos SET last_indexed_commit=?, updated_at=? WHERE id=?",
                                    (new_commit, time.time(), repo_id))
                    # Nothing to run — drop the claim rather than leaving an
                    # empty run in the history (and blocking the next sync).
                    self.db.execute("DELETE FROM pipeline_runs WHERE id=?", (run_id,))
                    return {"id": None, "status": COMPLETED, "message": "no changes to index",
                            "removed": len(changes.to_remove)}
            elif only_paths is not None:
                paths = [p for p in only_paths if self._indexable(repo_dir / p, p)]
                kind = "reprocess"
            else:
                kind = "full"
                paths = self._discover_files(repo_dir)

            self.db.execute("UPDATE pipeline_runs SET kind=?, total_files=? WHERE id=?",
                            (kind, len(paths), run_id))
            self.db.executemany(
                "INSERT INTO file_tasks (run_id, path, status) VALUES (?,?,?)",
                [(run_id, p, PENDING) for p in paths])
            self._spawn_worker(run_id, repo_id)
        except Exception as exc:
            # Anything that goes wrong before the worker is up leaves a claim
            # in 'pending', which would wedge the repo against every later run
            # — send it terminal with the reason attached instead (a failed
            # fetch is exactly what the dashboard should be able to show).
            self.db.execute("UPDATE pipeline_runs SET error=? WHERE id=?", (str(exc), run_id))
            self._set_status(run_id, FAILED, finished=True)
            raise
        finally:
            self._planning.discard(run_id)

        self.bus.publish("pipeline.started", run_id=run_id, repo_id=repo_id,
                         kind=kind, total=len(paths))
        return self.run_status(run_id)

    def pause(self, run_id: str) -> dict:
        run = self._run_row(run_id)
        ctl = self._controls.get(run_id)
        if ctl:
            ctl.pause.set()
        # only an in-flight run can pause — a pause click on a finished run
        # must not rewrite its status (the _set_status guard backstops the
        # race where the run completes between this read and the write)
        if run["status"] in (PENDING, RUNNING):
            self._set_status(run_id, PAUSED)
            self.bus.publish("pipeline.paused", run_id=run_id)
        return self.run_status(run_id)

    def resume(self, run_id: str) -> dict:
        run = self._run_row(run_id)
        ctl = self._controls.get(run_id)
        if ctl and run["status"] in (PAUSED, RUNNING):
            ctl.pause.clear()
            self._set_status(run_id, RUNNING)
        elif run["status"] in (PAUSED, STOPPED):
            self._set_status(run_id, PENDING)          # worker died (e.g. restart) — respawn
            self._spawn_worker(run_id, run["repo_id"])
        self.bus.publish("pipeline.resumed", run_id=run_id)
        return self.run_status(run_id)

    def stop(self, run_id: str) -> dict:
        """Graceful: finish the in-flight file, keep remaining queue for later resume."""
        ctl = self._controls.get(run_id)
        if ctl:
            ctl.stop.set()
            ctl.pause.clear()
        else:
            self._set_status(run_id, STOPPED)
        return self.run_status(run_id)

    def cancel(self, run_id: str) -> dict:
        ctl = self._controls.get(run_id)
        if ctl:
            ctl.cancel.set()
            ctl.pause.clear()
        self._set_status(run_id, CANCELLED, finished=True)
        self.bus.publish("pipeline.cancelled", run_id=run_id)
        return self.run_status(run_id)

    def restart(self, run_id: str) -> dict:
        run = self._run_row(run_id)
        if run["status"] in ACTIVE_STATES:
            self.cancel(run_id)
            for _ in range(50):
                if run_id not in self._threads or not self._threads[run_id].is_alive():
                    break
                time.sleep(0.1)
        return self.start_run(run["repo_id"], kind="full")

    def retry_failed(self, run_id: str) -> dict:
        self.db.execute("UPDATE file_tasks SET status='pending', error=NULL WHERE run_id=? "
                        "AND status='failed'", (run_id,))
        return self.resume(run_id)

    def skip_files(self, run_id: str, paths: list[str]) -> dict:
        placeholders = ",".join("?" * len(paths))
        self.db.execute(
            f"UPDATE file_tasks SET status='skipped' WHERE run_id=? AND path IN ({placeholders}) "
            "AND status IN ('pending','failed')", (run_id, *paths))
        return self.run_status(run_id)

    def reprocess(self, run_id: str, paths: list[str] | None = None,
                  folder: str | None = None) -> dict:
        run = self._run_row(run_id)
        if folder is not None:
            prefix = folder.strip("/") + "/" if folder.strip("/") else ""
            rows = self.db.query("SELECT path FROM file_tasks WHERE run_id=? AND path LIKE ?",
                                 (run_id, prefix + "%"))
            paths = [r["path"] for r in rows]
        if not paths:
            return self.run_status(run_id)
        if run["status"] in ACTIVE_STATES:
            placeholders = ",".join("?" * len(paths))
            self.db.execute(
                f"UPDATE file_tasks SET status='pending', error=NULL, attempts=0 "
                f"WHERE run_id=? AND path IN ({placeholders})", (run_id, *paths))
            return self.resume(run_id)
        return self.start_run(run["repo_id"], only_paths=paths)

    # ================= progress =========================================
    def run_status(self, run_id: str) -> dict:
        run = self._run_row(run_id)
        # Heal orphans: a run whose status says active but whose worker
        # thread no longer exists in this process can never progress or
        # finish (e.g. the process was SIGKILLed mid-run, or another process
        # sharing this DB died without its crash handler firing). Same remedy
        # as recover_after_restart: park it paused so Resume respawns it.
        # (Like restart recovery, this assumes one server process per DB.)
        # PAUSED itself is excluded — a paused run legitimately has no worker.
        if run["status"] in (PENDING, RUNNING, STOPPING):
            with self._lock:
                thread = self._threads.get(run_id)
                alive = thread is not None and thread.is_alive()
            # A run still inside start_run's planning phase has no worker yet
            # and is not an orphan — healing it would park a claim as paused
            # (and, on a slow fetch, the dashboard poll would hit that window
            # every time).
            if not alive and run_id not in self._planning:
                log.warning("run %s is %s with no live worker — healing to paused",
                            run_id, run["status"])
                self._set_status(run_id, PAUSED)
                self.db.execute("UPDATE file_tasks SET status='pending' "
                                "WHERE run_id=? AND status='processing'", (run_id,))
                run = self._run_row(run_id)
        counts = {r["status"]: r["c"] for r in self.db.query(
            "SELECT status, COUNT(*) c FROM file_tasks WHERE run_id=? GROUP BY status", (run_id,))}
        completed = counts.get(COMPLETED, 0)
        failed = counts.get(FAILED, 0)
        skipped = counts.get("skipped", 0)
        processing = counts.get("processing", 0)
        total = run["total_files"]
        remaining = total - completed - failed - skipped

        ctl = self._controls.get(run_id)
        throughput = eta = None
        current_file = run["current_file"]
        current_stage = run["current_stage"]
        elapsed = (run["finished_at"] or time.time()) - (run["started_at"] or run["created_at"])
        if ctl:
            current_file = ctl.current_file or current_file
            current_stage = ctl.current_stage or current_stage
            window = [t for t in ctl.recent_done if t > time.time() - 60]
            throughput = round(len(window), 1)                      # files/minute
            if throughput and remaining > 0:
                eta = round(remaining / (throughput / 60.0))

        return {
            "id": run_id, "repo_id": run["repo_id"], "kind": run["kind"],
            "status": run["status"], "error": run["error"],
            "total_files": total, "completed": completed, "failed": failed,
            "skipped": skipped, "processing": processing, "remaining": max(remaining, 0),
            "percent": round(100.0 * (completed + failed + skipped) / total, 1) if total else 100.0,
            "current_file": current_file, "current_stage": current_stage,
            "elapsed_seconds": round(elapsed), "eta_seconds": eta,
            "throughput_files_per_min": throughput,
            "queue_size": counts.get(PENDING, 0),
            "resources": _resource_usage(),
            "created_at": run["created_at"], "started_at": run["started_at"],
            "finished_at": run["finished_at"],
        }

    def list_runs(self, repo_id: str | None = None, limit: int = 20) -> list[dict]:
        sql, params = "SELECT id FROM pipeline_runs", ()
        if repo_id:
            sql += " WHERE repo_id=?"
            params = (repo_id,)
        sql += " ORDER BY created_at DESC LIMIT ?"
        return [self.run_status(r["id"]) for r in self.db.query(sql, (*params, limit))]

    def file_tasks(self, run_id: str, status: str | None = None, limit: int = 200) -> list[dict]:
        sql, params = "SELECT * FROM file_tasks WHERE run_id=?", [run_id]
        if status:
            sql += " AND status=?"
            params.append(status)
        sql += " ORDER BY status='failed' DESC, path LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self.db.query(sql, tuple(params))]

    # ================= restart recovery & scheduled sync ==================
    def recover_after_restart(self) -> None:
        # A claim row (see start_run) whose process died mid-planning has no
        # file_tasks, so there is nothing to resume — parking it paused would
        # leave it "active" forever and block every future run on that repo.
        self.db.execute(
            "DELETE FROM pipeline_runs WHERE status IN ('running','pending','stopping')"
            " AND id NOT IN (SELECT run_id FROM file_tasks)")
        self.db.execute(
            "UPDATE pipeline_runs SET status='paused' WHERE status IN ('running','pending','stopping')")
        self.db.execute(
            "UPDATE file_tasks SET status='pending' WHERE status='processing'")

    def sync_all(self) -> list[dict]:
        results = []
        for repo in self.db.query("SELECT id FROM repos"):
            try:
                results.append(self.start_run(repo["id"], kind="incremental"))
            except ValueError as exc:
                results.append({"repo_id": repo["id"], "error": str(exc)})
        return results

    def start_scheduler(self) -> None:
        interval = self.settings.sync_interval_minutes
        if interval <= 0:
            return

        def loop() -> None:
            while True:
                time.sleep(interval * 60)
                try:
                    self.sync_all()
                except Exception:
                    log.exception("scheduled sync failed")

        threading.Thread(target=loop, daemon=True, name="codeforge-sync").start()
        log.info("scheduled sync every %s minutes", interval)

    # ================= worker ============================================
    def _spawn_worker(self, run_id: str, repo_id: str) -> None:
        with self._lock:
            if run_id in self._threads and self._threads[run_id].is_alive():
                return
            ctl = _RunControl()
            self._controls[run_id] = ctl
            thread = threading.Thread(target=self._worker, args=(run_id, repo_id, ctl),
                                      daemon=True, name=f"pipeline-{run_id}")
            self._threads[run_id] = thread
            thread.start()

    def _worker(self, run_id: str, repo_id: str, ctl: _RunControl) -> None:
        try:
            repo = self.get_repo(repo_id)
            repo_dir = Path(repo["local_path"])
            linker = GraphLinker(self.graph, repo_id)
            # guarded: a cancel that lands before the worker gets here must
            # not be flipped back to running
            self.db.execute(
                "UPDATE pipeline_runs SET status='running', started_at=COALESCE(started_at,?)"
                " WHERE id=? AND status NOT IN ('completed','failed','cancelled')",
                (time.time(), run_id))
            pool = ThreadPoolExecutor(max_workers=max(1, self.settings.pipeline_concurrency))

            while True:
                if ctl.cancel.is_set():
                    return
                if ctl.stop.is_set():
                    self._set_status(run_id, STOPPED)
                    self.bus.publish("pipeline.stopped", run_id=run_id)
                    return
                if ctl.pause.is_set():
                    time.sleep(0.3)
                    continue
                batch = self.db.query(
                    "SELECT path FROM file_tasks WHERE run_id=? AND status='pending' LIMIT ?",
                    (run_id, self.settings.pipeline_concurrency * 2))
                if not batch:
                    break
                paths = [r["path"] for r in batch]
                placeholders = ",".join("?" * len(paths))
                self.db.execute(
                    f"UPDATE file_tasks SET status='processing' WHERE run_id=? AND path IN ({placeholders})",
                    (run_id, *paths))
                list(pool.map(lambda p: self._process_file(run_id, repo_id, repo_dir, linker, ctl, p),
                              paths))

            ctl.current_stage = "linking"
            self._update_current(run_id, "", "linking")
            # Incremental/reprocess runs only touched a handful of files — scope
            # the cross-file link pass to those instead of re-resolving the whole
            # graph (a one-file sync on a 70k-node repo otherwise spends minutes
            # here). A full run re-links everything (changed_paths=None).
            run_row = self._run_row(run_id)
            changed_paths: set[str] | None = None
            if run_row["kind"] in ("incremental", "reprocess"):
                changed_paths = {
                    r["path"] for r in self.db.query(
                        "SELECT path FROM file_tasks WHERE run_id=?", (run_id,))}
            link_stats = linker.global_pass(changed_paths)
            # a cancel/stop that arrived during the linking stage was not seen
            # by the loop's checks — honor it instead of declaring completion
            if ctl.cancel.is_set():
                return
            if ctl.stop.is_set():
                self._set_status(run_id, STOPPED)
                self.bus.publish("pipeline.stopped", run_id=run_id)
                return
            if gitops.is_git_repo(repo_dir):
                self.db.execute("UPDATE repos SET last_indexed_commit=?, updated_at=? WHERE id=?",
                                (gitops.head_commit(repo_dir), time.time(), repo_id))
            failed = self.db.query_one(
                "SELECT COUNT(*) c FROM file_tasks WHERE run_id=? AND status='failed'", (run_id,))
            self._set_status(run_id, COMPLETED, finished=True)
            METRICS.inc("pipeline_runs_completed")
            self.bus.publish("pipeline.completed", run_id=run_id, repo_id=repo_id,
                             failed=failed["c"], link_stats=link_stats)
            log.info("run %s completed (failed=%s, links=%s)", run_id, failed["c"], link_stats,
                     extra={"repo_id": repo_id, "run_id": run_id})
        except Exception as exc:
            log.exception("pipeline run %s crashed", run_id)
            # guarded like _set_status: a crash on the way out of an already
            # cancelled/completed run must not rewrite its terminal status
            self.db.execute(
                "UPDATE pipeline_runs SET status='failed', error=?, finished_at=? "
                "WHERE id=? AND status NOT IN ('completed','failed','cancelled')",
                (str(exc)[:1000], time.time(), run_id))
            self.bus.publish("pipeline.failed", run_id=run_id, error=str(exc)[:300])
        finally:
            with self._lock:
                self._controls.pop(run_id, None)
                self._threads.pop(run_id, None)

    def _process_file(self, run_id: str, repo_id: str, repo_dir: Path,
                      linker: GraphLinker, ctl: _RunControl, path: str) -> None:
        started = time.time()
        ctl.current_file = path
        try:
            ctl.current_stage = "reading"
            self._update_current(run_id, path, "reading")
            full = repo_dir / path
            content = full.read_text(encoding="utf-8", errors="replace")

            git_meta = {}
            if self.settings.include_git_history and gitops.is_git_repo(repo_dir):
                git_meta = gitops.file_git_meta(repo_dir, path)

            ext = Path(path).suffix.lower()
            if ext in DOC_EXTENSIONS:
                ctl.current_stage = "indexing docs"
                self._index_doc_file(repo_id, path, content, git_meta)
                nodes_for_embedding = []
            else:
                ctl.current_stage = "AST parsing"
                self._update_current(run_id, path, "AST parsing")
                parser = get_parser_for(path)
                parsed = parser.parse(path, content)
                ctl.current_stage = "graph linking"
                nodes_for_embedding = linker.link_file(parsed, git_meta)

            ctl.current_stage = "embedding"
            self._embed_nodes(repo_id, nodes_for_embedding, content)

            self.db.execute(
                "UPDATE file_tasks SET status='completed', stage='done', duration_ms=?, "
                "attempts=attempts+1 WHERE run_id=? AND path=?",
                (int((time.time() - started) * 1000), run_id, path))
            ctl.recent_done.append(time.time())
            METRICS.inc("files_indexed")
        except Exception as exc:
            log.warning("failed to index %s: %s", path, exc, extra={"run_id": run_id})
            self.db.execute(
                "UPDATE file_tasks SET status='failed', error=?, attempts=attempts+1 "
                "WHERE run_id=? AND path=?", (str(exc)[:500], run_id, path))
            METRICS.inc("files_failed")

    def _index_doc_file(self, repo_id: str, path: str, content: str, git_meta: dict) -> None:
        mentions = sorted(set(IDENT_RE.findall(content)))[:2000]
        fid = node_id(repo_id, NodeKind.FILE, path)
        self.graph.upsert_nodes([GraphNode(
            id=fid, repo_id=repo_id, kind=NodeKind.FILE, name=path.rsplit("/", 1)[-1],
            qualified_name=path, path=path, language="markdown",
            docstring=content[:1000], commit_hash=git_meta.get("commit_hash", ""),
            last_modified=git_meta.get("last_modified", ""),
            metadata={"mentions": mentions, "doc": True})])
        vec = self.embedder.embed([f"{path}\n{content[:6000]}"])[0]
        self.vectors.upsert(repo_id, [(fid, f"{path}\n{content[:1500]}", vec)])

    def _embed_nodes(self, repo_id: str, nodes: list[GraphNode], content: str) -> None:
        lines = content.splitlines()
        items, texts = [], []
        for n in nodes:
            if n.kind in (NodeKind.FOLDER, NodeKind.MODULE_EXTERNAL, NodeKind.VARIABLE):
                continue
            snippet = "\n".join(lines[max(n.start_line - 1, 0): n.end_line][:60])
            text = f"{n.kind} {n.qualified_name}\n{n.signature}\n{n.docstring}\n{snippet}"
            texts.append(text)
            items.append((n.id, text))
        if not items:
            return
        vectors = self.embedder.embed(texts)
        self.vectors.upsert(repo_id, [(nid, txt[:1500], vec)
                                      for (nid, txt), vec in zip(items, vectors)])

    def _remove_file_from_index(self, repo_id: str, path: str) -> None:
        nodes = self.graph.find_nodes(repo_id, path=path, limit=10000)
        self.vectors.delete(repo_id, [n.id for n in nodes])
        self.graph.delete_file_entities(repo_id, path)

    def truncate_index(self, repo_id: str, folder: str = "") -> dict:
        """Drop ingested data (graph nodes + embeddings). With `folder`, only
        files under that prefix; without, the whole repo's index — the repo
        registration and run history stay, and last_indexed_commit is cleared
        so the next incremental sync re-indexes from scratch."""
        self.get_repo(repo_id)                       # 404 on unknown repo
        prefix = folder.strip("/") + "/" if folder.strip("/") else ""
        files = [n.path for n in self.graph.find_nodes(repo_id, kind="File", limit=100000)
                 if not prefix or (n.path or "").startswith(prefix)]
        for path in files:
            self._remove_file_from_index(repo_id, path)
        self.db.execute("UPDATE repos SET last_indexed_commit=NULL, updated_at=? WHERE id=?",
                        (time.time(), repo_id))
        self.bus.publish("pipeline.truncated", repo_id=repo_id, folder=prefix,
                         removed_files=len(files))
        return {"repo_id": repo_id, "folder": prefix or None, "removed_files": len(files)}

    # ================= helpers ===========================================
    def _discover_files(self, repo_dir: Path) -> list[str]:
        exts = supported_extensions() | DOC_EXTENSIONS
        ignored = self.settings.ignored_dir_set
        max_bytes = self.settings.max_file_size_kb * 1024
        found: list[str] = []
        for root, dirs, files in os.walk(repo_dir):
            dirs[:] = [d for d in dirs if d not in ignored and not d.startswith(".")]
            for fname in files:
                full = Path(root) / fname
                rel = str(full.relative_to(repo_dir))
                if full.suffix.lower() in exts and full.stat().st_size <= max_bytes:
                    found.append(rel.replace(os.sep, "/"))
        return sorted(found)

    def _indexable(self, full: Path, rel: str) -> bool:
        if not full.exists():
            return False
        parts = set(Path(rel).parts[:-1])
        if parts & self.settings.ignored_dir_set:
            return False
        exts = supported_extensions() | DOC_EXTENSIONS
        return full.suffix.lower() in exts and full.stat().st_size <= self.settings.max_file_size_kb * 1024

    def _run_row(self, run_id: str):
        row = self.db.query_one("SELECT * FROM pipeline_runs WHERE id=?", (run_id,))
        if not row:
            raise KeyError(f"run {run_id} not found")
        return row

    def _set_status(self, run_id: str, status: str, finished: bool = False) -> None:
        """Transition-guarded status write: terminal states are immutable.
        Status writes race across threads (control endpoints vs the worker's
        final write) — an unguarded UPDATE let a late `resume`/`pause` stamp
        a completed run back to running forever, and let the worker's
        COMPLETED clobber a cancel that landed during the linking stage.
        Last-writer-wins is replaced by first-terminal-wins."""
        guard = f" AND status NOT IN ({','.join('?' * len(TERMINAL_STATES))})"
        if finished:
            self.db.execute(
                f"UPDATE pipeline_runs SET status=?, finished_at=? WHERE id=?{guard}",
                (status, time.time(), run_id, *TERMINAL_STATES))
        else:
            self.db.execute(f"UPDATE pipeline_runs SET status=? WHERE id=?{guard}",
                            (status, run_id, *TERMINAL_STATES))

    def _update_current(self, run_id: str, path: str, stage: str) -> None:
        self.db.execute("UPDATE pipeline_runs SET current_file=?, current_stage=? WHERE id=?",
                        (path, stage, run_id))


def _resource_usage() -> dict:
    try:
        import psutil
        proc = psutil.Process()
        return {"memory_mb": round(proc.memory_info().rss / 1e6, 1),
                "cpu_percent": proc.cpu_percent(interval=None)}
    except ImportError:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        divisor = 1e6 if os.uname().sysname == "Darwin" else 1e3   # ru_maxrss: bytes vs KB
        return {"memory_mb": round(usage.ru_maxrss / divisor, 1), "cpu_percent": None}
