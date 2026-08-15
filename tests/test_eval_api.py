"""The evaluation HTTP surface: datasets, runs, streaming, comparison.

These are integration tests over the real container, so they exercise the actual
wiring — storage purpose, service composition, route bodies — rather than a mock
of it. The LLM stays the offline mock, which means judge-backed metrics report
*skipped* here. That is the correct behaviour under test: a run with no usable
judge must still complete and must not score anything zero.
"""

from __future__ import annotations

import json

import pytest

from codeforge.eval.types import Dataset
# Aliased: pytest tries to collect any module-level name starting with "Test",
# which would leave a permanent collection warning on this suite.
from codeforge.eval.types import TestCase as EvalCase


@pytest.fixture
def seeded_kb(container):
    container.knowledge.add(
        "org", "Retry policy",
        "Payments are retried three times with exponential backoff. After the "
        "third failure the charge is parked for manual review.",
        source={"type": "crawl", "url": "https://docs.example.com/retries"})
    container.knowledge.add(
        "org", "Refund policy",
        "Refunds are issued to the original card within five business days.",
        source={"type": "crawl", "url": "https://docs.example.com/refunds"})
    return container.knowledge


@pytest.fixture
def dataset(container):
    ds = Dataset(name="payments", description="hand written", cases=[
        EvalCase(input="How many payment retries are there?",
                 expected_output="Three, with exponential backoff."),
        EvalCase(input="What is the airspeed of an unladen swallow?",
                 expect_abstention=True, tags=["unanswerable"]),
    ])
    container.evals.store.save_dataset(ds)
    return ds


# ---------------- catalogue --------------------------------------------------

def test_targets_and_metrics_are_described(client):
    targets = client.get("/api/evals/targets").json()
    assert {t["name"] for t in targets} >= {"knowledge_answer", "knowledge_retrieval"}
    assert all(t["label"] and t["description"] for t in targets)

    metrics = client.get("/api/evals/metrics").json()
    names = {m["name"] for m in metrics}
    assert names == {"tool_correctness", "correctness", "relevance",
                     "hallucination", "context_relevance"}
    # A threshold the UI can pre-fill; every metric must carry one.
    assert all(0.0 <= m["default_threshold"] <= 1.0 for m in metrics)


# ---------------- datasets ---------------------------------------------------

def test_dataset_crud_roundtrip(client):
    created = client.post("/api/evals/datasets", json={
        "name": "smoke", "description": "d",
        "cases": [{"input": "q1", "expected_output": "a1"},
                  {"input": "q2", "expect_abstention": True}],
    })
    assert created.status_code == 201
    ds = created.json()
    assert len(ds["cases"]) == 2 and ds["cases"][0]["input"] == "q1"
    assert ds["cases"][1]["expect_abstention"] is True

    assert any(d["id"] == ds["id"] for d in client.get("/api/evals/datasets").json())
    assert client.get(f"/api/evals/datasets/{ds['id']}").json()["name"] == "smoke"

    assert client.delete(f"/api/evals/datasets/{ds['id']}").json()["deleted"] is True
    assert client.get(f"/api/evals/datasets/{ds['id']}").status_code == 404


def test_dataset_requires_a_name(client):
    assert client.post("/api/evals/datasets",
                       json={"name": "  ", "cases": []}).status_code == 422


def test_generate_rejects_an_absurd_case_count(client):
    assert client.post("/api/evals/datasets/generate",
                       json={"n_cases": 5000}).status_code == 422


# ---------------- runs -------------------------------------------------------

def test_run_completes_and_reports_per_case_results(client, container, dataset,
                                                    seeded_kb, wait_until):
    started = client.post("/api/evals/runs", json={
        "dataset_id": dataset.id, "target": "knowledge_retrieval", "max_workers": 2})
    assert started.status_code == 202
    run_id = started.json()["id"]
    # The list view must not carry per-case payloads.
    assert "results" not in started.json()

    wait_until(lambda: client.get(f"/api/evals/runs/{run_id}").json()["status"]
               in ("completed", "failed", "cancelled"))

    run = client.get(f"/api/evals/runs/{run_id}").json()
    assert run["status"] == "completed", run.get("error")
    assert len(run["results"]) == len(dataset.cases)
    assert {r["case_id"] for r in run["results"]} == {c.id for c in dataset.cases}
    # Retrieval target produces context but no generated answer.
    assert all("trace" in r for r in run["results"])


def test_judge_backed_metrics_are_skipped_not_zeroed(client, container, dataset,
                                                     seeded_kb, wait_until):
    """The mock LLM cannot judge. Every judge-backed metric must therefore
    report skipped — never 0.0, which would read as a quality failure."""
    run_id = client.post("/api/evals/runs", json={
        "dataset_id": dataset.id, "target": "knowledge_retrieval"}).json()["id"]
    wait_until(lambda: client.get(f"/api/evals/runs/{run_id}").json()["status"]
               in ("completed", "failed", "cancelled"))

    run = client.get(f"/api/evals/runs/{run_id}").json()
    judge_backed = {"correctness", "relevance", "hallucination", "context_relevance"}
    for result in run["results"]:
        for score in result["scores"]:
            if score["name"] in judge_backed and not score["passed"]:
                assert score["skipped"] is True, (
                    f"{score['name']} scored {score['score']} instead of skipping "
                    "when no judge was available")


def test_run_on_missing_dataset_is_404(client):
    assert client.post("/api/evals/runs",
                       json={"dataset_id": "ds_nope"}).status_code == 404


def test_run_on_empty_dataset_is_422(client, container):
    empty = Dataset(name="empty")
    container.evals.store.save_dataset(empty)
    assert client.post("/api/evals/runs",
                       json={"dataset_id": empty.id}).status_code == 422


def test_runs_can_be_filtered_by_dataset(client, dataset, seeded_kb, wait_until):
    run_id = client.post("/api/evals/runs", json={
        "dataset_id": dataset.id, "target": "knowledge_retrieval"}).json()["id"]
    wait_until(lambda: client.get(f"/api/evals/runs/{run_id}").json()["status"]
               in ("completed", "failed", "cancelled"))

    mine = client.get(f"/api/evals/runs?dataset_id={dataset.id}").json()
    assert any(r["id"] == run_id for r in mine)
    assert client.get("/api/evals/runs?dataset_id=ds_other").json() == []


def test_cancel_is_accepted_and_missing_run_is_404(client, dataset, seeded_kb):
    run_id = client.post("/api/evals/runs", json={
        "dataset_id": dataset.id, "target": "knowledge_retrieval"}).json()["id"]
    assert client.post(f"/api/evals/runs/{run_id}/cancel").status_code == 200
    assert client.post("/api/evals/runs/run_nope/cancel").status_code == 404


# ---------------- streaming --------------------------------------------------

def test_event_stream_opens_with_a_snapshot_and_terminates(client, dataset,
                                                           seeded_kb):
    """A client attaching to a run must render immediately, and the stream must
    end on its own — a progress stream that never closes is a leaked reader in
    every browser tab that ever watched a run."""
    run_id = client.post("/api/evals/runs", json={
        "dataset_id": dataset.id, "target": "knowledge_retrieval"}).json()["id"]

    with client.stream("GET", f"/api/evals/runs/{run_id}/events") as response:
        assert response.status_code == 200
        frames = []
        for line in response.iter_lines():
            if not line:
                continue
            frames.append(json.loads(line))
            if frames[-1].get("type") in ("done", "error"):
                break

    assert frames[0]["type"] == "snapshot"
    assert frames[0]["run_id"] == run_id
    assert frames[-1]["type"] in ("done", "error")


def test_event_stream_for_unknown_run_reports_error_without_500(client):
    with client.stream("GET", "/api/evals/runs/run_nope/events") as response:
        assert response.status_code == 200
        first = json.loads(next(iter(response.iter_lines())))
    assert first["type"] == "error"


# ---------------- comparison -------------------------------------------------

def test_compare_two_runs(client, dataset, seeded_kb, wait_until):
    ids = []
    for _ in range(2):
        run_id = client.post("/api/evals/runs", json={
            "dataset_id": dataset.id, "target": "knowledge_retrieval"}).json()["id"]
        wait_until(lambda rid=run_id: client.get(f"/api/evals/runs/{rid}").json()
                   ["status"] in ("completed", "failed", "cancelled"))
        ids.append(run_id)

    body = client.post("/api/evals/runs/compare",
                       json={"run_a": ids[0], "run_b": ids[1]})
    assert body.status_code == 200
    # Two identical runs over the same dataset: nothing should have flipped.
    assert body.json()["regressed"] == []


def test_compare_missing_run_is_404(client):
    assert client.post("/api/evals/runs/compare",
                       json={"run_a": "a", "run_b": "b"}).status_code == 404
