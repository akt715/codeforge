"""Executes a dataset against a target, scores it, and keeps the run.

The runner is the only place in `codeforge.eval` that owns threads, and its
whole job is to make one number — the run — trustworthy. Four properties are
what that costs, and each of them is a decision worth naming:

* **Nothing aborts a run.** A target that raises produces a `CaseResult` with
  `error` set; a metric that raises produces a skipped `MetricScore` with the
  exception on it. A 200-case suite that dies on case 37 is worth nothing,
  because the failure it reports is its own.
* **A skipped metric is not a zero.** Judge outage, empty context, metric
  crash — none of those are quality signals, and averaging them in as 0.0 turns
  an incident into a fabricated regression that someone then goes looking for
  in the product. Skipped scores are excluded from the aggregate and counted
  separately, and a case whose *target* failed contributes no scores at all
  rather than a row of zeroes.
* **Cancel is a request, not a kill.** Following `ingestion.pipeline` and
  `crawl.jobs`: cancelling flips a flag, queued cases become no-ops, in-flight
  cases finish, and the partial results are kept. Discarding them would throw
  away exactly the evidence someone cancelled the run to go look at.
* **A score is only comparable with its provenance.** Judge model, target
  config and dataset version go into `run.meta` at the start, because "is this
  better than last week?" is unanswerable when the two runs might have used
  different judges.

Event topics, all published with `run_id` and `type` on every frame so a
subscriber on `"*"` can filter without knowing the topic strings:

  ``eval.started``        type="started"   — total, dataset, target, metrics
  ``eval.case.finished``  type="case"      — one per completed case
  ``eval.completed``      type="completed" — final counts and summaries
  ``eval.cancelled``      type="cancelled" — partial counts, results retained
  ``eval.failed``         type="failed"    — the runner itself broke

Persistence: the run is written at start, at completion, and while running at
most every `PERSIST_EVERY_CASES` cases or `PERSIST_EVERY_SECONDS` seconds,
whichever comes first. A 200-case run with traces is a large document; writing
it on every case would spend more time serialising than evaluating, and the
live view is served by the event stream anyway. The store is a crash-recovery
snapshot here, not the progress channel.
"""
from __future__ import annotations

import inspect
import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Sequence

from codeforge.eval.types import (ALL_METRICS, DEFAULT_THRESHOLDS, CaseResult,
                                  Dataset, EvalRun, MetricScore, MetricSummary,
                                  TestCase, Trace)

try:                                             # pragma: no cover - see below
    from codeforge.eval.stats import summarize
except ImportError:                              # pragma: no cover
    summarize = None                             # type: ignore[assignment]
    # `stats.py` lands alongside the metric work. Until it does, `_summarize`
    # below computes the same shape so this module is importable and testable on
    # its own; delete the fallback once the import is guaranteed.

log = logging.getLogger("codeforge.eval.runner")

#: Modest on purpose. Targets here are LLM-backed, so the bottleneck is the
#: provider and the failure mode of over-parallelising is a 429 storm that looks
#: like a quality regression. Raise it for retrieval-only targets, which are
#: local and cheap.
DEFAULT_MAX_WORKERS = 4

#: Store-write throttle. See the module docstring.
PERSIST_EVERY_CASES = 10
PERSIST_EVERY_SECONDS = 5.0

#: Cancel requests remembered for runs that have not started dispatching yet.
#: Bounded because ids are never removed by anything else.
_CANCEL_MEMORY = 256


class EvalRunner:
    """Runs datasets against targets. One per process; safe to share."""

    def __init__(self, store, bus=None, judge=None,
                 max_workers: int = DEFAULT_MAX_WORKERS):
        self.store = store
        self.bus = bus
        self.judge = judge
        self.max_workers = max(1, int(max_workers or 1))
        self._controls: dict[str, threading.Event] = {}
        # Ids cancelled before `run()` reached them, so a cancel racing a start
        # is honoured instead of lost. See `cancel()`.
        self._precancelled: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ run
    def run(self, dataset: Dataset, target, *, run: EvalRun | None = None,
            metrics: Sequence[Any] | None = None,
            thresholds: dict[str, float] | None = None,
            max_workers: int | None = None,
            on_progress: Callable[..., None] | None = None) -> EvalRun:
        """Execute every case, score it, aggregate, persist, return the run.

        `run=` adopts a pre-registered `EvalRun` and mutates it in place. The
        API layer needs that: it persists a run and returns its id before
        handing execution to a worker thread, and minting a second id here
        would leave the client polling and cancelling a run that does not
        exist. Explicit `thresholds=` still win over the adopted run's, and a
        ready-made metric object's own threshold wins over both — it is the
        number that decides its passes, so it is the number worth recording.

        `metrics` accepts metric objects, metric names, or None for the full
        set; names and None go through `metrics.build_metrics`, imported lazily
        so a caller supplying its own metric objects never loads the judge stack.

        `on_progress` is called after every case with `(run, result)`, or with
        `(run,)` if that is all it accepts. It is called from the collecting
        thread, one case at a time, so a callback need not be thread-safe — but
        it must be quick, since it is on the path of the next case's result.
        """
        cases = list(dataset.cases)
        effective_thresholds = {**DEFAULT_THRESHOLDS,
                                **(run.thresholds if run else {}),
                                **(thresholds or {})}
        metric_list = self._build_metrics(metrics, effective_thresholds)
        # A metric object built elsewhere carries the threshold that will
        # actually decide its passes, so it wins over the configured number.
        # `build_metrics` is handed the same dict, so on the normal path this
        # changes nothing; on the "caller brought its own metrics" path it stops
        # the run from recording a threshold nothing was scored against.
        effective_thresholds.update({m.name: float(m.threshold) for m in metric_list
                                     if getattr(m, "threshold", None) is not None})
        workers = max(1, int(max_workers or self.max_workers))

        run = self._prepare_run(run, dataset, target, metric_list,
                                effective_thresholds, workers)
        cancel = self._register(run.id)
        self._save(run)
        self._publish("eval.started", run, type="started", target=run.target,
                      metrics=[m.name for m in metric_list], workers=workers)

        try:
            self._execute(run, cases, target, metric_list, workers, cancel,
                          on_progress)
        except Exception as exc:                 # noqa: BLE001 — the runner itself
            log.exception("eval run %s crashed", run.id)
            run.status, run.error = "failed", f"{type(exc).__name__}: {exc}"[:1000]
            run.finished_at = time.time()
            self._finish(run, metric_list)
            self._publish("eval.failed", run, type="failed", error=run.error)
            return run
        finally:
            self._release(run.id)

        run.status = "cancelled" if cancel.is_set() else "completed"
        run.finished_at = time.time()
        self._finish(run, metric_list)
        topic = "eval.cancelled" if run.status == "cancelled" else "eval.completed"
        self._publish(topic, run, type=run.status, pass_rate=run.pass_rate,
                      summaries=[s.to_dict() for s in run.summaries])
        return run

    def _execute(self, run: EvalRun, cases: list[TestCase], target,
                 metrics: list[Any], workers: int, cancel: threading.Event,
                 on_progress: Callable[..., None] | None) -> None:
        """Dispatch, collect, and keep `run` current as results land.

        Every case is submitted up front and each task re-checks `cancel` before
        it touches the target, so a cancel drains the queue at the speed of a
        flag read rather than waiting for the pool to work through it. Results
        are collected on this thread, which is why `run.results` needs no lock.
        """
        by_index = {}
        emit = _progress_adapter(on_progress)
        last_saved_at, last_saved_count = time.time(), 0

        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="eval") as pool:
            for index, case in enumerate(cases):
                future = pool.submit(self._run_case, case, target, metrics, cancel)
                by_index[future] = (index, case)

            for future in as_completed(by_index):
                index, case = by_index[future]
                result = future.result()         # `_run_case` never raises
                if result is None:               # skipped by cancellation
                    continue
                run.results.append(result)
                run.completed += 1
                if result.error or not result.passed:
                    run.failed += 1
                self._publish("eval.case.finished", run, type="case",
                              case_id=result.case_id, index=index,
                              passed=result.passed, error=result.error,
                              duration_ms=result.duration_ms,
                              scores={s.name: s.score for s in result.scores
                                      if not s.skipped})
                if emit is not None:
                    emit(run, result)
                now = time.time()
                if (run.completed - last_saved_count >= PERSIST_EVERY_CASES
                        or now - last_saved_at >= PERSIST_EVERY_SECONDS):
                    self._save(run)
                    last_saved_at, last_saved_count = now, run.completed

    def _run_case(self, case: TestCase, target, metrics: list[Any],
                  cancel: threading.Event) -> CaseResult | None:
        """One case, start to finish. Returns None when cancelled before start.

        A target failure short-circuits scoring rather than running every metric
        against an empty trace: those scores would be real zeroes for a reason
        that has nothing to do with quality, and the run's means would move
        because a network blipped. `CaseResult.passed` is False for an errored
        case regardless of what its (absent) scores say.
        """
        if cancel.is_set():
            return None
        started = time.time()
        clock = time.perf_counter()
        try:
            trace = target.run(case)
        except Exception as exc:                 # noqa: BLE001 — targets shouldn't, but
            log.warning("target raised past its own guard on case %s", case.id,
                        exc_info=True)
            trace = Trace(error=f"{type(exc).__name__}: {exc}"[:500])
        if not isinstance(trace, Trace):
            trace = Trace(output=str(trace))

        result = CaseResult(case_id=case.id, input=case.input, trace=trace,
                            error=trace.error, started_at=started)
        if not result.error:
            result.scores = [self._score(metric, case, trace)
                             for metric in _applicable(metrics, case)]
        result.duration_ms = (time.perf_counter() - clock) * 1000.0
        return result

    @staticmethod
    def _score(metric, case: TestCase, trace: Trace) -> MetricScore:
        """Run one metric. A metric that raises is contained as a skip.

        Metrics are documented as never raising; this exists because one that
        does must cost its own score and nothing else. Marking it skipped rather
        than failed keeps a metric bug out of the product's numbers, and the
        exception is carried on the score so the bug is still visible.
        """
        try:
            score = metric.evaluate(case, trace)
        except Exception as exc:                 # noqa: BLE001 — see docstring
            log.warning("metric %s raised on case %s", getattr(metric, "name", "?"),
                        case.id, exc_info=True)
            return MetricScore(name=getattr(metric, "name", "unknown"), skipped=True,
                               error=f"{type(exc).__name__}: {exc}"[:500],
                               reason="metric raised; excluded from aggregates")
        if not isinstance(score, MetricScore):   # a metric returning junk is a skip
            return MetricScore(name=getattr(metric, "name", "unknown"), skipped=True,
                               error=f"metric returned {type(score).__name__}")
        return score

    # ------------------------------------------------------------- control
    def cancel(self, run_id: str) -> bool:
        """Ask a run to stop. Idempotent, and safe before the run starts.

        A cancel for a run that has been persisted but has not begun dispatching
        is remembered, so the API can cancel a queued run without racing the
        worker thread that is about to pick it up. Returns True when the request
        was recorded, which is always — there is no state in which "please stop"
        is invalid.
        """
        with self._lock:
            event = self._controls.get(run_id)
            self._precancelled[run_id] = time.time()
            while len(self._precancelled) > _CANCEL_MEMORY:
                self._precancelled.popitem(last=False)
        if event is not None:
            event.set()
        return True

    def is_running(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._controls

    def _register(self, run_id: str) -> threading.Event:
        event = threading.Event()
        with self._lock:
            if run_id in self._precancelled:
                event.set()
            self._controls[run_id] = event
        return event

    def _release(self, run_id: str) -> None:
        with self._lock:
            self._controls.pop(run_id, None)

    # ---------------------------------------------------------- assembly
    def _prepare_run(self, run: EvalRun | None, dataset: Dataset, target,
                     metrics: list[Any], thresholds: dict[str, float],
                     workers: int) -> EvalRun:
        run = run or EvalRun()
        run.dataset_id = run.dataset_id or dataset.id
        run.dataset_name = run.dataset_name or dataset.name
        run.dataset_version = run.dataset_version or dataset.version
        run.target = run.target or getattr(target, "name", "target")
        if not run.target_config and hasattr(target, "describe"):
            try:
                run.target_config = dict(target.describe() or {})
            except Exception:                    # noqa: BLE001 — provenance is best effort
                log.debug("target.describe() failed", exc_info=True)
        run.thresholds = thresholds
        run.status = "running"
        run.total = len(dataset.cases)
        run.started_at = run.started_at or time.time()
        # Provenance first, so even a run that dies mid-flight records what it
        # was measuring and with what.
        run.meta.update({
            "target": run.target,
            "target_config": run.target_config,
            "dataset_version": run.dataset_version,
            "metrics": [m.name for m in metrics],
            "max_workers": workers,
            "judge": getattr(self.judge, "name", "") if self.judge else "",
            "judge_available": bool(getattr(self.judge, "available", False)),
        })
        return run

    def _build_metrics(self, metrics: Sequence[Any] | None,
                       thresholds: dict[str, float]) -> list[Any]:
        if metrics is not None and all(hasattr(m, "evaluate") for m in metrics):
            return list(metrics)
        names = list(metrics) if metrics is not None else list(ALL_METRICS)
        from codeforge.eval.metrics import build_metrics   # lazy: see run()
        return list(build_metrics(names, thresholds, self.judge))

    def _finish(self, run: EvalRun, metrics: list[Any]) -> None:
        run.summaries = self._aggregate(run, metrics)
        if self.judge is not None:
            run.meta["judge_calls"] = getattr(self.judge, "calls", 0)
            run.meta["judge_cache_hits"] = getattr(self.judge, "cache_hits", 0)
        self._save(run)

    def _aggregate(self, run: EvalRun, metrics: list[Any]) -> list[MetricSummary]:
        """One `MetricSummary` per metric, skips excluded from every statistic.

        Metrics are enumerated from the configured list rather than from the
        scores present, so a metric that was skipped on every case still appears
        — with `n=0` — instead of silently vanishing from the report, which is
        how a broken judge gets mistaken for a metric nobody configured.
        """
        summaries: list[MetricSummary] = []
        for metric in metrics:
            name = metric.name
            threshold = float(getattr(metric, "threshold", None)
                              if getattr(metric, "threshold", None) is not None
                              else run.thresholds.get(name, 0.0))
            scores: list[float] = []
            passes: list[bool] = []
            skipped = 0
            for result in run.results:
                score = result.score_for(name)
                if score is None:
                    continue
                if score.skipped:
                    skipped += 1
                    continue
                scores.append(float(score.score))
                passes.append(bool(score.passed))
            summary = (summarize(name, scores, passes, threshold) if summarize
                       else _summarize(name, scores, passes, threshold))
            summary.skipped = skipped
            summaries.append(summary)
        return summaries

    # ------------------------------------------------------- comparison
    def compare(self, run_a: EvalRun | str, run_b: EvalRun | str) -> dict:
        """Diff two runs, at the metric level and — the point — at the case level.

        A mean delta says the suite moved; it never says what broke. `regressed`
        and `improved` name the individual cases that flipped and the metric
        that flipped them, so the first click after a red build lands on the
        actual answer that got worse.

        **All deltas are B minus A: positive means B is better.** `only_in_a` /
        `only_in_b` list cases present on one side only, which happens when the
        dataset version moved between runs; they are reported rather than
        dropped, because a case quietly disappearing from the suite is exactly
        how a regression hides.
        """
        a, b = self._resolve(run_a), self._resolve(run_b)
        results_a = {r.case_id: r for r in a.results}
        results_b = {r.case_id: r for r in b.results}
        shared = [cid for cid in results_a if cid in results_b]

        metrics: list[dict] = []
        for name in _metric_names(a, b):
            sa, sb = a.summary_for(name), b.summary_for(name)
            mean_a = sa.mean if sa else 0.0
            mean_b = sb.mean if sb else 0.0
            rate_a = sa.pass_rate if sa else 0.0
            rate_b = sb.pass_rate if sb else 0.0
            metrics.append({"name": name, "mean_a": mean_a, "mean_b": mean_b,
                            "delta": round(mean_b - mean_a, 6),
                            "pass_rate_a": rate_a, "pass_rate_b": rate_b,
                            "pass_rate_delta": round(rate_b - rate_a, 6)})

        regressed: list[dict] = []
        improved: list[dict] = []
        for cid in shared:
            ra, rb = results_a[cid], results_b[cid]
            if ra.passed and not rb.passed:
                regressed.extend(_flip_rows(cid, ra, rb, regression=True))
            elif rb.passed and not ra.passed:
                improved.extend(_flip_rows(cid, ra, rb, regression=False))

        return {
            "run_a": _run_stub(a), "run_b": _run_stub(b),
            "metrics": metrics, "regressed": regressed, "improved": improved,
            "only_in_a": [cid for cid in results_a if cid not in results_b],
            "only_in_b": [cid for cid in results_b if cid not in results_a],
        }

    # ------------------------------------------------------------- gating
    def gate(self, run: EvalRun | str, thresholds: dict[str, float] | None = None,
             *, min_pass_rate: float | None = None) -> dict:
        """CI verdict for a run: pass/fail plus the metrics that breached.

        A metric breaches when its **mean** falls below its threshold, and — if
        `min_pass_rate` is given — when its pass rate falls below that too. Both
        are reported, because "the average is fine but a third of cases fail" is
        a real state and only one of the two numbers shows it.

        Cases whose *target* errored fail the gate on their own. They carry no
        scores, so every metric mean can look healthy while a third of the suite
        never ran; a green build on a run that half-crashed is worse than no
        gate at all.

        A metric with no scored cases is listed under `unmeasured` and does not
        breach: an outage is not evidence of a regression. It is surfaced so the
        reader can decide, rather than being averaged into silence.
        """
        run = self._resolve(run)
        limits = dict(thresholds or {})
        breaches: list[dict] = []
        unmeasured: list[str] = []

        for summary in run.summaries:
            # Default to what the run was actually scored against; gating on a
            # different number than scoring used should take saying so.
            threshold = float(limits.get(summary.name, summary.threshold))
            if summary.n == 0:
                unmeasured.append(summary.name)
                continue
            if summary.mean < threshold:
                breaches.append({"metric": summary.name, "reason": "mean below threshold",
                                 "value": summary.mean, "threshold": threshold})
            if min_pass_rate is not None and summary.pass_rate < min_pass_rate:
                breaches.append({"metric": summary.name, "reason": "pass rate below minimum",
                                 "value": summary.pass_rate, "threshold": min_pass_rate})

        errored = [r.case_id for r in run.results if r.error]
        if errored:
            breaches.append({"metric": "", "reason": "cases failed to execute",
                             "value": float(len(errored)), "threshold": 0.0})
        return {"run_id": run.id, "passed": not breaches, "status": run.status,
                "pass_rate": run.pass_rate, "breaches": breaches,
                "breached_metrics": sorted({b["metric"] for b in breaches if b["metric"]}),
                "unmeasured": unmeasured, "errored_cases": errored}

    # ---------------------------------------------------------- internals
    def _resolve(self, run: EvalRun | str) -> EvalRun:
        if isinstance(run, EvalRun):
            return run
        loaded = self.store.get_run(str(run))
        if loaded is None:
            raise KeyError(f"eval run {run} not found")
        return loaded

    def _save(self, run: EvalRun) -> None:
        try:
            self.store.save_run(run)
        except Exception:                        # noqa: BLE001 — a store blip must not
            log.warning("persisting eval run %s failed", run.id, exc_info=True)

    def _publish(self, topic: str, run: EvalRun, **data: Any) -> None:
        """Every frame carries `run_id`, `type` and the running counts, so a
        subscriber on `"*"` can filter and render without a topic table.

        The payload is merged rather than splatted so a caller passing its own
        `total` overrides the default instead of raising a duplicate-keyword
        TypeError — which, being swallowed below, would silently drop the frame.
        """
        if self.bus is None:
            return
        payload = {"run_id": run.id, "dataset_id": run.dataset_id,
                   "status": run.status, "completed": run.completed,
                   "failed": run.failed, "total": run.total, **data}
        try:
            self.bus.publish(topic, **payload)
        except Exception:                        # noqa: BLE001 — a dead subscriber
            log.debug("publishing %s for run %s failed", topic, run.id, exc_info=True)


def _applicable(metrics: list[Any], case: TestCase) -> list[Any]:
    """`TestCase.metrics` narrows the set; empty means every configured metric."""
    if not case.metrics:
        return metrics
    wanted = set(case.metrics)
    return [m for m in metrics if m.name in wanted]


def _progress_adapter(on_progress: Callable[..., None] | None):
    """Wrap a callback so `(run, result)` and `(run)` both work.

    Arity is inspected once rather than probed with a try/except per call: a
    `TypeError` raised *inside* a two-argument callback would otherwise be
    mistaken for a signature mismatch and silently retried with one.
    """
    if on_progress is None:
        return None
    try:
        params = inspect.signature(on_progress).parameters
        wants_result = len(params) >= 2 or any(
            p.kind is inspect.Parameter.VAR_POSITIONAL for p in params.values())
    except (TypeError, ValueError):              # builtins, C callables
        wants_result = False

    def emit(run: EvalRun, result: CaseResult) -> None:
        try:
            on_progress(run, result) if wants_result else on_progress(run)
        except Exception:                        # noqa: BLE001 — a UI callback
            log.debug("on_progress callback failed", exc_info=True)

    return emit


def _metric_names(a: EvalRun, b: EvalRun) -> list[str]:
    """Union of both runs' metrics, A's order first — a metric added in B is
    still reported, rather than dropped for not existing in the baseline."""
    names = [s.name for s in a.summaries]
    names += [s.name for s in b.summaries if s.name not in names]
    return names


def _flip_rows(case_id: str, ra: CaseResult, rb: CaseResult,
               *, regression: bool) -> list[dict]:
    """The metric-level explanation for one case-level flip.

    One row per metric that changed verdict, so a case failing two metrics
    reports both. A flip with no metric-level cause — a target that errored on
    one side and so produced no scores at all — still gets a row with an empty
    `metric`, because dropping it would leave the case out of the list entirely.
    """
    rows: list[dict] = []
    for name in {s.name for s in ra.scores} | {s.name for s in rb.scores}:
        sa, sb = ra.score_for(name), rb.score_for(name)
        was = bool(sa and sa.passed and not sa.skipped)
        now = bool(sb and sb.passed and not sb.skipped)
        if (was and not now) if regression else (now and not was):
            rows.append({"case_id": case_id, "input": rb.input or ra.input,
                         "metric": name,
                         "score_a": sa.score if sa else 0.0,
                         "score_b": sb.score if sb else 0.0})
    if not rows:
        rows.append({"case_id": case_id, "input": rb.input or ra.input, "metric": "",
                     "score_a": _mean_score(ra), "score_b": _mean_score(rb)})
    return sorted(rows, key=lambda r: r["metric"])


def _mean_score(result: CaseResult) -> float:
    scored = [s.score for s in result.scores if not s.skipped]
    return round(sum(scored) / len(scored), 6) if scored else 0.0


def _run_stub(run: EvalRun) -> dict:
    return {"id": run.id, "dataset_name": run.dataset_name, "target": run.target,
            "pass_rate": run.pass_rate, "status": run.status}


def _summarize(name: str, scores: list[float], passes: list[bool],
               threshold: float) -> MetricSummary:
    """Fallback for `codeforge.eval.stats.summarize` while that module lands.

    Same signature, same shape, including the Wilson interval — a suite of 20
    cases cannot tell 0.80 from 0.65, and a summary that reports a bare pass
    rate invites a decision the sample size does not support.
    """
    import statistics

    n = len(scores)
    if n == 0:
        return MetricSummary(name=name, n=0, threshold=threshold)
    ordered = sorted(scores)
    rate = sum(1 for p in passes if p) / len(passes) if passes else 0.0
    z = 1.96
    denom = 1 + z * z / n
    centre = (rate + z * z / (2 * n)) / denom
    half = z * ((rate * (1 - rate) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return MetricSummary(
        name=name, n=n,
        mean=round(sum(scores) / n, 6),
        median=round(statistics.median(ordered), 6),
        stdev=round(statistics.stdev(ordered), 6) if n > 1 else 0.0,
        p10=ordered[max(0, int(0.10 * (n - 1)))],
        p90=ordered[min(n - 1, int(0.90 * (n - 1) + 0.999))],
        pass_rate=round(rate, 6),
        pass_rate_low=round(max(0.0, centre - half), 6),
        pass_rate_high=round(min(1.0, centre + half), 6),
        threshold=threshold)
