"""Whole-repo sweep (ADR 0009): partition every indexed file into package
units, run the specialist per unit, merge with a verifiable coverage ledger.
Offline: scripted LLM, seeded graph nodes — no real provider or filesystem
walking beyond what each test creates."""

from __future__ import annotations

import pytest

from codeforge.agents.sweep import partition_units
from codeforge.graph.schema import GraphNode, NodeKind, node_id

REPO = "sweeprepo"

FILES = [("app/core/a.py", 300), ("app/core/b.py", 100),
         ("app/api/c.py", 200), ("tests/unit/t.py", 50)]


def _seed(graph, repo_id=REPO, files=FILES):
    graph.upsert_nodes([
        GraphNode(id=node_id(repo_id, NodeKind.FILE, p), repo_id=repo_id,
                  kind=NodeKind.FILE, name=p.rsplit("/", 1)[-1],
                  qualified_name=p, path=p, language="python",
                  commit_hash=f"h-{p}", metadata={"loc": loc})
        for p, loc in files])


class ScriptedLLM:
    name = "scripted"
    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, messages, max_tokens=4096, temperature=0.2):
        self.calls.append({"system": system, "messages": messages})
        return self.replies.pop(0)

    def complete_json(self, system, messages, max_tokens=4096, retries=2):
        import json
        return json.loads(self.complete(system, messages, max_tokens))


APPROVE = ('{"summary": "unit fine", "verdict": "approve", "findings": [],'
           ' "risks": []}')
BLOCK = ('{"summary": "unit broken", "verdict": "block", "findings":'
         ' [{"severity": "high", "issue": "shared bug", "location":'
         ' "app/core/a.py:1", "recommendation": "fix", "confidence": "high"}],'
         ' "risks": ["r1"]}')
# same (location, issue) reported from a second unit — must dedupe
BLOCK_DUP = BLOCK.replace("unit broken", "same bug seen again")


# ---------------- partition -------------------------------------------------

def test_partition_groups_chunks_and_orders(container):
    _seed(container.graph)
    units = partition_units(container.graph, REPO)
    assert [u["id"] for u in units] == ["app/core", "app/api", "tests/unit"]
    assert units[0]["files"] == ["app/core/a.py", "app/core/b.py"]
    assert units[0]["loc"] == 400
    assert units[-1]["test"] is True          # tests sort behind production

    chunked = partition_units(container.graph, REPO, max_files=1)
    ids = [u["id"] for u in chunked]
    assert "app/core (1/2)" in ids and "app/core (2/2)" in ids
    assert all(len(u["files"]) == 1 for u in chunked)


# ---------------- fan-out + merge -------------------------------------------

def test_sweep_merges_worst_verdict_and_dedupes_findings(container):
    _seed(container.graph)
    llm = ScriptedLLM([BLOCK, BLOCK_DUP, APPROVE])   # units in deterministic order
    container.specialists.llm = llm
    container.specialists.cache = None
    report = container.specialists.run_sweep("architect", "assess the repo",
                                             repo_id=REPO, workers=1)
    assert report["verdict"] == "block" and report["result"] == "block"
    assert len(report["findings"]) == 1               # duplicate collapsed
    assert report["coverage"]["units"] == 3
    assert report["coverage"]["files_total"] == 4
    assert "Whole-repo sweep (3 of 3 units" in report["summary"]
    assert "## Coverage" in report["assessment"]
    assert "`app/core` — block" in report["assessment"]


def test_sweep_ledger_counts_examined_files(container, tmp_path):
    _seed(container.graph)
    (tmp_path / "app/core").mkdir(parents=True)
    (tmp_path / "app/core/a.py").write_text("def a():\n    return 1\n")
    container.retriever.set_repo_root(REPO, str(tmp_path))
    llm = ScriptedLLM([
        '{"tool": "read_file", "args": {"path": "app/core/a.py", "start": 1, "end": 5}}',
        BLOCK, APPROVE, APPROVE,
    ])
    container.specialists.llm = llm
    container.specialists.cache = None
    report = container.specialists.run_sweep("architect", "assess",
                                             repo_id=REPO, workers=1)
    assert report["examined_files"] == ["app/core/a.py"]
    assert report["coverage"]["files_examined"] == 1
    assert report["coverage"]["detail"][0]["examined"] == 1
    assert "1 of 4 files" in report["assessment"]


def test_sweep_unit_cache_replays_unchanged_units(container):
    _seed(container.graph)
    llm = ScriptedLLM([APPROVE, APPROVE, APPROVE])
    container.specialists.llm = llm
    first = container.specialists.run_sweep("architect", "assess",
                                            repo_id=REPO, workers=1)
    assert first["coverage"]["units_cached"] == 0
    assert len(llm.calls) == 3

    silent = ScriptedLLM([])                 # any LLM call would IndexError
    container.specialists.llm = silent
    second = container.specialists.run_sweep("architect", "assess",
                                             repo_id=REPO, workers=1)
    assert second["coverage"]["units_cached"] == 3
    assert second["verdict"] == "approve"
    assert silent.calls == []
    assert all(d["cached"] for d in second["coverage"]["detail"])


def test_sweep_failed_unit_is_recorded_not_fatal(container):
    _seed(container.graph)
    llm = ScriptedLLM([BLOCK, APPROVE])      # third unit exhausts the script
    container.specialists.llm = llm
    container.specialists.cache = None
    report = container.specialists.run_sweep("architect", "assess",
                                             repo_id=REPO, workers=1)
    assert report["verdict"] == "block"
    cov = report["coverage"]
    assert cov["units_failed"] == 1
    assert any(d["verdict"] == "failed" for d in cov["detail"])
    assert any("could not be assessed" in r for r in report["risks"])


def test_sweep_requires_indexed_repo(container):
    with pytest.raises(RuntimeError, match="repository"):
        container.specialists.run_sweep("architect", "assess", repo_id="")
    with pytest.raises(RuntimeError, match="no indexed files"):
        container.specialists.run_sweep("architect", "assess",
                                        repo_id="empty-repo")


def test_sweep_respects_max_units(container):
    _seed(container.graph)
    llm = ScriptedLLM([BLOCK])
    container.specialists.llm = llm
    container.specialists.cache = None
    report = container.specialists.run_sweep("architect", "assess",
                                             repo_id=REPO, workers=1,
                                             max_units=1)
    cov = report["coverage"]
    assert cov["units"] == 1 and cov["units_total"] == 3
    assert cov["detail"][0]["unit"] == "app/core"    # biggest prod unit first
    assert "1 of 3 units" in report["summary"]


# ---------------- node surface ----------------------------------------------

def test_agent_nodes_offer_sweep_coverage_fields():
    from codeforge.flows.nodes import describe_node_types
    types = {t["type"]: t for t in describe_node_types()}
    fields = {f["name"]: f for f in types["agent.security"]["fields"]}
    assert fields["coverage"]["options"] == ["focused", "sweep"]
    assert fields["coverage"]["default"] == "focused"
    assert fields["max_units"]["show_when"] == {"coverage": "sweep"}


def test_sweep_node_without_repo_fails_with_guidance():
    from codeforge.flows.nodes import EXECUTORS

    class _Svc:
        resolver = None
    with pytest.raises(RuntimeError, match="sweep coverage needs a repository"):
        EXECUTORS["agent.architect"]({"subject": "x", "coverage": "sweep"},
                                     {}, _Svc(), {})
