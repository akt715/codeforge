"""Retriever.dependents_of_file — direct graph lookup of the code that depends
on a file being edited. This is the accuracy-critical path: the generator knows
the target file, so its callers should be found structurally, not via fuzzy
vector search (which surfaces the target only ~half the time on a large repo)."""

from __future__ import annotations

import pytest

from codeforge.agents.retriever import Retriever
from codeforge.db import Database
from codeforge.graph.base import create_graph_store
from codeforge.graph.schema import EdgeKind, GraphEdge, GraphNode, NodeKind, node_id
from codeforge.vector.base import create_vector_store, create_embedder

REPO = "r1"


def _n(kind, qn, path):
    return GraphNode(id=node_id(REPO, kind, qn), repo_id=REPO, kind=kind,
                     name=qn.rsplit(".", 1)[-1], qualified_name=qn, path=path,
                     start_line=1, end_line=1)


@pytest.fixture
def retr(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(settings.db_path)
    g = create_graph_store(settings, db=db)
    v = create_vector_store(settings, db=db)
    return Retriever(g, v, create_embedder(settings)), g


def test_dependents_of_file_finds_callers_across_files(retr):
    r, g = retr
    # target.py declares helper(); caller_a.py and caller_b.py both call it;
    # unrelated.py does not.
    helper = _n(NodeKind.FUNCTION, "target.helper", "target.py")
    tfile = _n(NodeKind.FILE, "target.py", "target.py")
    ca = _n(NodeKind.FUNCTION, "caller_a.use", "caller_a.py")
    cb = _n(NodeKind.FUNCTION, "caller_b.run", "caller_b.py")
    un = _n(NodeKind.FUNCTION, "unrelated.x", "unrelated.py")
    g.upsert_nodes([helper, tfile, ca, cb, un])
    g.upsert_edges([
        GraphEdge(helper.id, tfile.id, EdgeKind.DECLARED_IN, REPO, path="target.py"),
        GraphEdge(ca.id, helper.id, EdgeKind.CALLS, REPO, path="caller_a.py"),
        GraphEdge(cb.id, helper.id, EdgeKind.CALLS, REPO, path="caller_b.py"),
    ])
    deps = r.dependents_of_file(REPO, "target.py")
    files = {d["path"] for d in deps}
    assert "caller_a.py" in files and "caller_b.py" in files
    assert "unrelated.py" not in files
    assert "target.py" not in files          # never lists the file itself
    assert all(d["priority"] == 2 for d in deps)   # ranked to survive budget


def test_dependents_includes_subclasses(retr):
    r, g = retr
    base = _n(NodeKind.CLASS, "base.Widget", "base.py")
    bfile = _n(NodeKind.FILE, "base.py", "base.py")
    sub = _n(NodeKind.CLASS, "impl.Button", "impl.py")
    g.upsert_nodes([base, bfile, sub])
    g.upsert_edges([
        GraphEdge(base.id, bfile.id, EdgeKind.DECLARED_IN, REPO, path="base.py"),
        GraphEdge(sub.id, base.id, EdgeKind.EXTENDS, REPO, path="impl.py"),
    ])
    deps = r.dependents_of_file(REPO, "base.py")
    assert "impl.py" in {d["path"] for d in deps}


def test_dependents_of_file_with_no_dependents_is_empty(retr):
    r, g = retr
    lone = _n(NodeKind.FUNCTION, "lone.f", "lone.py")
    lfile = _n(NodeKind.FILE, "lone.py", "lone.py")
    g.upsert_nodes([lone, lfile])
    g.upsert_edges([GraphEdge(lone.id, lfile.id, EdgeKind.DECLARED_IN, REPO, path="lone.py")])
    assert r.dependents_of_file(REPO, "lone.py") == []


def test_dependents_respects_limit(retr):
    r, g = retr
    tgt = _n(NodeKind.FUNCTION, "t.f", "t.py")
    tfile = _n(NodeKind.FILE, "t.py", "t.py")
    nodes = [tgt, tfile]
    edges = [GraphEdge(tgt.id, tfile.id, EdgeKind.DECLARED_IN, REPO, path="t.py")]
    for i in range(20):
        caller = _n(NodeKind.FUNCTION, f"c{i}.use", f"c{i}.py")
        nodes.append(caller)
        edges.append(GraphEdge(caller.id, tgt.id, EdgeKind.CALLS, REPO, path=f"c{i}.py"))
    g.upsert_nodes(nodes)
    g.upsert_edges(edges)
    assert len(r.dependents_of_file(REPO, "t.py", limit=5)) == 5
