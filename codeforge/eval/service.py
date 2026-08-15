"""The evaluation façade: one object the API layer talks to.

The pieces underneath each do one job — `EvalStore` persists, `DatasetGenerator`
writes cases, `EvalRunner` executes and scores, targets adapt whatever is being
measured. This module is what composes them into the four verbs a user actually
performs: make a dataset, run it, watch it, compare two runs.

It also owns the two concerns that only appear once evaluation is exposed over
HTTP rather than called from a script:

* **Runs outlive the request that started them.** A 200-case suite against an
  LLM-backed target takes minutes; holding the connection open for it would tie
  a run's survival to a browser tab. `start_run` returns as soon as the run is
  registered and executes on a worker thread, which is why `stream` exists.
* **Watching must not depend on having started.** Progress is republished on the
  event bus and streamed by run id, so a reload, a second tab, or a colleague
  can attach to a run in flight. Subscriptions are always torn down in a
  `finally` — an abandoned subscriber pins a queue for the process's lifetime.

Standard library only, in keeping with the rest of `codeforge.eval`.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Callable, Iterator

from codeforge.eval.generator import DatasetGenerator
from codeforge.eval.judge import create_judge
from codeforge.eval.runner import EvalRunner
from codeforge.eval.store import EvalStore
from codeforge.eval.targets import create_target
from codeforge.eval.types import (ALL_METRICS, DEFAULT_THRESHOLDS, Dataset,
                                  EvalRun, TestCase)

log = logging.getLogger(__name__)

#: How long a stream waits on a silent run before emitting a keepalive. Long
#: enough not to chatter, short enough that a proxy does not judge the
#: connection dead.
_STREAM_HEARTBEAT_SECONDS = 20.0

#: Terminal run states. Streaming stops when one is seen.
_TERMINAL = ("completed", "failed", "cancelled")


class EvalService:
    """Datasets, runs, streaming and comparison over one knowledge/LLM stack."""

    def __init__(self, store: EvalStore, runner: EvalRunner,
                 generator: DatasetGenerator, container, bus=None):
        self.store = store
        self.runner = runner
        self.generator = generator
        self.container = container
        self.bus = bus
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()

    # ---- datasets ------------------------------------------------------------
    def list_datasets(self) -> list[dict]:
        return self.store.list_datasets()

    def get_dataset(self, dataset_id: str) -> dict:
        ds = self.store.get_dataset(dataset_id)
        if ds is None:
            raise KeyError(f"no dataset {dataset_id!r}")
        return ds.to_dict()

    def create_dataset(self, name: str, description: str = "",
                       cases: list[dict] | None = None) -> dict:
        if not (name or "").strip():
            raise ValueError("dataset name is required")
        dataset = Dataset(name=name.strip(), description=description,
                          cases=[TestCase.from_dict(c) for c in cases or []])
        self.store.save_dataset(dataset)
        return dataset.to_dict()

    def delete_dataset(self, dataset_id: str) -> bool:
        return self.store.delete_dataset(dataset_id)

    def generate_dataset(self, **options) -> dict:
        """Auto-write a dataset from the knowledge base.

        Synchronous on purpose, unlike `start_run`: generation is bounded by the
        case count the caller asked for, and a dataset that half-exists is worse
        than one that took thirty seconds to arrive.
        """
        dataset = self.generator.generate(**options)
        self.store.save_dataset(dataset)
        return dataset.to_dict()

    # ---- runs ----------------------------------------------------------------
    def start_run(self, dataset_id: str, target: str, *,
                  target_config: dict | None = None,
                  metrics: list[str] | None = None,
                  thresholds: dict[str, float] | None = None,
                  max_workers: int | None = None) -> dict:
        """Register a run, start it on a worker thread, return it immediately."""
        dataset = self.store.get_dataset(dataset_id)
        if dataset is None:
            raise KeyError(f"no dataset {dataset_id!r}")
        if not dataset.cases:
            raise ValueError("dataset has no cases to run")

        target_impl = create_target(target, self.container, **(target_config or {}))
        run = EvalRun(dataset_id=dataset.id, dataset_name=dataset.name,
                      dataset_version=dataset.version, target=target,
                      target_config=dict(target_config or {}),
                      status="pending", total=len(dataset.cases),
                      thresholds={**DEFAULT_THRESHOLDS, **(thresholds or {})})
        self.store.save_run(run)

        def execute() -> None:
            try:
                self.runner.run(dataset, target_impl, run=run,
                                metrics=metrics or list(ALL_METRICS),
                                thresholds=run.thresholds, max_workers=max_workers)
            except Exception as exc:                # noqa: BLE001 — thread boundary
                log.exception("eval run %s failed", run.id)
                run.status, run.error = "failed", str(exc)
                run.finished_at = time.time()
                self.store.save_run(run)
                if self.bus:
                    self.bus.publish("eval.run", run_id=run.id, type="failed",
                                     error=str(exc))

        thread = threading.Thread(target=execute, name=f"eval-{run.id}", daemon=True)
        with self._lock:
            self._threads[run.id] = thread
        thread.start()
        return self._summary(run)

    def list_runs(self, dataset_id: str = "", limit: int = 50) -> list[dict]:
        return self.store.list_runs(dataset_id=dataset_id, limit=limit)

    def get_run(self, run_id: str) -> dict:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(f"no run {run_id!r}")
        return run.to_dict()

    def cancel_run(self, run_id: str) -> dict:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(f"no run {run_id!r}")
        self.runner.cancel(run_id)
        return {"id": run_id, "status": "cancelling"}

    def compare(self, run_a: str, run_b: str) -> dict:
        a, b = self.store.get_run(run_a), self.store.get_run(run_b)
        if a is None or b is None:
            raise KeyError("both runs must exist to compare them")
        return self.runner.compare(a, b)

    # ---- streaming -----------------------------------------------------------
    def stream(self, run_id: str) -> Iterator[dict]:
        """Progress frames for one run, ending when the run reaches a terminal state.

        Subscribes to every bus topic and filters on `run_id` rather than binding
        to one topic name, so the runner is free to name its events without this
        module having to agree in advance.

        The first frame is always a snapshot of the run as it stands. Without it
        a client attaching to a run that is already half-finished — a reload, a
        second viewer — would sit blank until the next case happened to land.
        """
        frames: queue.Queue[dict] = queue.Queue(maxsize=1000)

        def handler(event: dict) -> None:
            if event.get("run_id") != run_id:
                return
            try:
                frames.put_nowait(event)
            except queue.Full:                      # slow consumer: drop, don't block
                pass

        unsubscribe = self.bus.subscribe("*", handler) if self.bus else (lambda: None)
        try:
            run = self.store.get_run(run_id)
            if run is None:
                yield {"type": "error", "error": f"no run {run_id!r}"}
                return
            yield {"type": "snapshot", "run_id": run_id, **self._summary(run)}
            if run.status in _TERMINAL:
                # Already finished before anyone attached — a fast run, or a
                # reload after the fact. Still emit `done`, so every stream ends
                # the same way and a client needs one terminal branch, not two.
                yield {"type": "done", "run_id": run_id, **self._summary(run)}
                return

            while True:
                try:
                    yield frames.get(timeout=_STREAM_HEARTBEAT_SECONDS)
                except queue.Empty:
                    current = self.store.get_run(run_id)
                    status = current.status if current else "failed"
                    yield {"type": "heartbeat", "run_id": run_id, "status": status}
                    if status in _TERMINAL:
                        return
                    continue
                # Re-read rather than trusting the frame: the run is the source
                # of truth for doneness, and a dropped frame must not strand the
                # stream open forever.
                current = self.store.get_run(run_id)
                if current and current.status in _TERMINAL:
                    yield {"type": "done", "run_id": run_id,
                           **self._summary(current)}
                    return
        finally:
            unsubscribe()

    # ---- reconfiguration -----------------------------------------------------
    def reconfigure(self, settings, llm) -> dict:
        """Rebuild the judge after a settings or provider change.

        Deliberately does not touch runs already in flight: a run's scores must
        all come from one instrument, and swapping the judge underneath a
        half-finished run would produce a summary averaged across two different
        rulers. The next run picks up the new judge.
        """
        judge = create_judge(settings, llm)
        self.runner.judge = judge
        self.generator.judge = judge
        self.generator.settings = settings
        return judge.describe() if hasattr(judge, "describe") else {"name": judge.name}

    # ---- catalogue -----------------------------------------------------------
    @staticmethod
    def targets() -> list[dict]:
        return [
            {"name": "knowledge_answer", "label": "Knowledge answer",
             "description": "Full grounded Q&A: retrieval plus a cited answer. "
                            "The end-to-end path a user experiences."},
            {"name": "knowledge_retrieval", "label": "Retrieval only",
             "description": "Retrieval with no generation, so poor retrieval is "
                            "not mistaken for poor writing."},
            {"name": "chat_agent", "label": "Chat agent",
             "description": "The tool-using conversational agent, evaluated "
                            "end to end including its tool calls."},
        ]

    @staticmethod
    def metrics() -> list[dict]:
        described = {
            "tool_correctness": ("Tool correctness",
                                 "Did the agent call the tools it should have, "
                                 "with the right arguments, in a sensible order? "
                                 "Measured deterministically — no judge involved."),
            "correctness": ("Correctness",
                            "Does the answer match the reference answer's facts? "
                            "Exact and numeric matches short-circuit the judge."),
            "relevance": ("Relevance",
                          "Does the answer address the question that was asked, "
                          "correct or not?"),
            "hallucination": ("Groundedness",
                              "What share of the answer's factual claims are "
                              "supported by the retrieved passages. Higher is "
                              "better; unsupported claims are listed by name."),
            "context_relevance": ("Context relevance",
                                  "What share of retrieved passages were actually "
                                  "relevant — a measure of retrieval, not writing."),
        }
        return [{"name": name, "label": described[name][0],
                 "description": described[name][1],
                 "default_threshold": DEFAULT_THRESHOLDS.get(name, 0.0)}
                for name in ALL_METRICS if name in described]

    # ---- internals -----------------------------------------------------------
    @staticmethod
    def _summary(run: EvalRun) -> dict:
        """A run without its per-case payload — what lists and progress frames
        carry. A 200-case run's traces are megabytes; shipping them on every
        poll is what makes an evaluation UI feel broken."""
        full = run.to_dict()
        full.pop("results", None)
        return full


def create_eval_service(container) -> EvalService:
    """Build the service from a composed container. Kept here rather than in the
    container so the wiring reads in one place alongside what it wires."""
    store = EvalStore(container.storage.store("evals"))
    judge = create_judge(container.settings, container.llm)
    runner = EvalRunner(store, bus=container.bus, judge=judge)
    generator = DatasetGenerator(container.knowledge, container.llm, judge=judge,
                                 settings=container.settings)
    return EvalService(store, runner, generator, container, bus=container.bus)
