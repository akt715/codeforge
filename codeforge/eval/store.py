"""Persistence for datasets and runs, over any `DocumentStore`.

The one design decision worth reading before using this module: **a run is
stored twice.** The full document — every case, every trace, every retrieved
passage — goes in `eval_runs`, and a small summary of it goes in
`eval_run_index`.

That is not premature optimisation. A 200-case run over a knowledge base holds
200 answers and roughly 1,200 retrieved passages; serialised, it is comfortably
several megabytes. A list endpoint that loads ten of those to render ten rows of
"name, pass rate, when" ships tens of megabytes to draw a table, and the run
list is the first screen anyone opens. So `list_runs` reads only the index and
never touches a trace, while `get_run` returns the whole thing. Callers that
want case detail ask for one run by id — which is also the only screen where
that detail can actually be read.

The same reasoning applies to `list_datasets`: 200 cases with reference answers
is not a list row either, so it returns summaries and `get_dataset` returns the
cases.

Both writes go through the injected store, so whichever backend the platform is
configured with (SQLite by default, Postgres/Mongo once registered) holds evals
without this module knowing which.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from codeforge.eval.types import Dataset, EvalRun

log = logging.getLogger("codeforge.eval.store")

DATASETS = "eval_datasets"
RUNS = "eval_runs"
#: Summary rows for `list_runs`. Written alongside every run; see module docs.
RUN_INDEX = "eval_run_index"


class EvalStore:
    """Datasets and runs on a `DocumentStore`. Holds no state of its own."""

    def __init__(self, document_store):
        self.store = document_store

    # ----------------------------------------------------------- datasets
    def save_dataset(self, dataset: Dataset, *, bump_version: bool = False) -> Dataset:
        """Write a dataset. `bump_version=True` records an edit.

        The version is not bumped automatically, because this method is also how
        an unchanged dataset gets rewritten (a rename, a re-save from the UI)
        and a version that increments on every write stops meaning "the cases
        changed" — which is the only thing a run cites it for. The caller that
        edited the cases is the one that knows.
        """
        if bump_version:
            dataset.version += 1
        dataset.updated_at = time.time()
        self.store.put(DATASETS, dataset.id, dataset.to_dict())
        return dataset

    def get_dataset(self, dataset_id: str) -> Dataset | None:
        doc = self.store.get(DATASETS, dataset_id)
        return Dataset.from_dict(doc) if doc else None

    def list_datasets(self, limit: int = 100) -> list[dict]:
        """Summaries — id, name, case count, version — newest first.

        Deliberately dicts and not `Dataset` objects: a `Dataset` without its
        cases is a lie, and loading the cases is what this method exists to
        avoid. Use `get_dataset` for the real thing.
        """
        docs = self.store.find(DATASETS, limit=limit)
        rows = [_dataset_summary(d) for d in docs]
        return sorted(rows, key=lambda r: r["updated_at"], reverse=True)

    def delete_dataset(self, dataset_id: str) -> bool:
        """Deletes the dataset only. Runs that scored it are left alone — they
        are the evidence of what the system did on a given day, and a dataset
        being retired does not make its history untrue."""
        return bool(self.store.delete(DATASETS, dataset_id))

    # --------------------------------------------------------------- runs
    def save_run(self, run: EvalRun) -> EvalRun:
        """Write the full run and refresh its index row.

        Called repeatedly during a run (the runner throttles it), so both writes
        are idempotent replaces keyed by run id. Index first would leave a
        window where a listed run cannot be opened; full first leaves the
        opposite, which is the harmless direction.
        """
        self.store.put(RUNS, run.id, run.to_dict())
        self.store.put(RUN_INDEX, run.id, _run_summary(run))
        return run

    def get_run(self, run_id: str) -> EvalRun | None:
        """The full run, including every case result and trace."""
        doc = self.store.get(RUNS, run_id)
        return EvalRun.from_dict(doc) if doc else None

    def list_runs(self, dataset_id: str | None = None, limit: int = 50) -> list[dict]:
        """Run summaries, newest first. **Never includes case results or traces.**

        Sorted on `started_at` here rather than trusting the store's own order:
        `find` orders by the document's `updated_at`, which the throttled saves
        keep bumping, so a long-running old run would otherwise sort above a
        newer finished one.
        """
        filters = {"dataset_id": dataset_id} if dataset_id else None
        docs = self.store.find(RUN_INDEX, filters=filters, limit=limit)
        return sorted(docs, key=lambda d: d.get("started_at") or 0.0, reverse=True)

    def delete_run(self, run_id: str) -> bool:
        """Remove both documents. Reports on the full run, since an orphaned
        index row is the failure worth noticing."""
        deleted = bool(self.store.delete(RUNS, run_id))
        self.store.delete(RUN_INDEX, run_id)
        return deleted


def _dataset_summary(doc: dict[str, Any]) -> dict[str, Any]:
    cases = doc.get("cases") or []
    return {"id": doc.get("id", ""), "name": doc.get("name", ""),
            "description": doc.get("description", ""),
            "cases": len(cases),
            "abstention_cases": sum(1 for c in cases if c.get("expect_abstention")),
            "version": doc.get("version", 1),
            "created_at": doc.get("created_at") or 0.0,
            "updated_at": doc.get("updated_at") or 0.0}


def _run_summary(run: EvalRun) -> dict[str, Any]:
    """The list row. Carries the metric summaries — five small numbers apiece —
    because a run list without scores is a list of timestamps, and stops short
    of `results`, which is the part that is large."""
    return {"id": run.id, "dataset_id": run.dataset_id,
            "dataset_name": run.dataset_name, "dataset_version": run.dataset_version,
            "target": run.target, "target_config": run.target_config,
            "status": run.status, "total": run.total, "completed": run.completed,
            "failed": run.failed, "pass_rate": run.pass_rate,
            "summaries": [s.to_dict() for s in run.summaries],
            "thresholds": run.thresholds,
            "started_at": run.started_at, "finished_at": run.finished_at,
            "error": run.error, "meta": run.meta}
