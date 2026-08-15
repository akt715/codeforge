"""Evaluation framework: measure an agent instead of eyeballing it.

Four metrics, one auto-generated dataset, one runner, one UI. The whole package
is standard library only — the scoring maths, the statistics and the judging
protocol are written out here rather than pulled in, so every number the UI
shows can be traced to a line of code in this directory.

The layering, top to bottom:

    service.py     one façade for the API: make, run, watch, compare
    runner.py      executes cases in parallel, scores, aggregates, persists
    targets.py     adapters for the thing under test (answers, retrieval, chat)
    metrics.py     the five metrics; deterministic ones first, judge-backed after
    judge.py       the measuring instrument: fixed model, temperature 0, cached
    generator.py   writes datasets from the knowledge base, and validates them
    store.py       persistence through the project's DocumentStore
    stats.py       mean/median/percentile/Wilson interval
    types.py       the contracts every module above shares

Two principles run through all of it. **Skipped is not failed**: a metric that
could not be measured is excluded from aggregates rather than scored zero, so a
judge outage never masquerades as a quality regression. And **a score without
evidence is not a result**: every metric returns the reason and the artefacts
behind its number, because the first thing anyone does with a failing eval is
ask why.
"""
from codeforge.eval.types import (ALL_METRICS, CORRECTNESS, CONTEXT_RELEVANCE,
                                  DEFAULT_THRESHOLDS, HALLUCINATION, RELEVANCE,
                                  TOOL_CORRECTNESS, CaseResult, Dataset, EvalRun,
                                  MetricScore, MetricSummary, RetrievedChunk,
                                  TestCase, ToolCall, Trace)

__all__ = [
    "ALL_METRICS", "CONTEXT_RELEVANCE", "CORRECTNESS", "DEFAULT_THRESHOLDS",
    "HALLUCINATION", "RELEVANCE", "TOOL_CORRECTNESS", "CaseResult", "Dataset",
    "EvalRun", "MetricScore", "MetricSummary", "RetrievedChunk", "TestCase",
    "ToolCall", "Trace",
]
