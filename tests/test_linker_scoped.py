"""GraphLinker.global_pass scoping — incremental syncs must not re-resolve the
whole graph. A one-file change on a big repo otherwise spends minutes in the
cross-file link pass (the CHANGES.md-on-Beam symptom)."""

from __future__ import annotations

import pytest

from codeforge.db import Database
from codeforge.graph.base import create_graph_store
from codeforge.graph.schema import EdgeKind, GraphEdge, GraphNode, NodeKind, node_id
from codeforge.ingestion.linker import GraphLinker

REPO = "repo1"


def _node(kind: str, qualified: str, *, path: str = "", name: str | None = None,
          metadata: dict | None = None) -> GraphNode:
    return GraphNode(id=node_id(REPO, kind, qualified), repo_id=REPO, kind=kind,
                     name=name or qualified.rsplit(".", 1)[-1],
                     qualified_name=qualified, path=path, metadata=metadata or {})


@pytest.fixture
def store(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return create_graph_store(settings, db=Database(settings.db_path))


def _doc_links(store) -> set[tuple[str, str]]:
    """(symbol_id, doc_id) pairs currently linked by DOCUMENTED_BY."""
    out = set()
    for f in store.find_nodes(REPO, kind=NodeKind.FILE, limit=1000):
        for adj in store.neighbors(f.id, "in", [EdgeKind.DOCUMENTED_BY], limit=1000):
            out.add((adj["node"].id, f.id))
    return out


def _seed_two_docs(store):
    """Two markdown files that each mention class Widget; Widget declared in
    code.py. Nothing is linked yet — global_pass creates DOCUMENTED_BY."""
    widget = _node(NodeKind.CLASS, "code.Widget", path="code.py", name="Widget")
    code = _node(NodeKind.FILE, "code.py", path="code.py")
    doc_a = _node(NodeKind.FILE, "a.md", path="a.md", name="a.md",
                  metadata={"mentions": ["Widget"]})
    doc_b = _node(NodeKind.FILE, "b.md", path="b.md", name="b.md",
                  metadata={"mentions": ["Widget"]})
    store.upsert_nodes([widget, code, doc_a, doc_b])
    store.upsert_edges([GraphEdge(code.id, widget.id, EdgeKind.CONTAINS, REPO, path="code.py"),
                        GraphEdge(widget.id, code.id, EdgeKind.DECLARED_IN, REPO, path="code.py")])
    return {"widget": widget, "doc_a": doc_a, "doc_b": doc_b}


def test_full_pass_links_every_doc(store):
    n = _seed_two_docs(store)
    stats = GraphLinker(store, REPO).global_pass()  # changed_paths=None → full
    assert stats["documented"] == 2
    links = _doc_links(store)
    assert (n["widget"].id, n["doc_a"].id) in links
    assert (n["widget"].id, n["doc_b"].id) in links


def test_scoped_pass_links_only_changed_doc(store):
    n = _seed_two_docs(store)
    # only a.md changed this run — b.md must be left untouched
    stats = GraphLinker(store, REPO).global_pass(changed_paths={"a.md"})
    assert stats["documented"] == 1
    links = _doc_links(store)
    assert (n["widget"].id, n["doc_a"].id) in links
    assert (n["widget"].id, n["doc_b"].id) not in links


def test_scoped_pass_ignores_unrelated_docs_entirely(store):
    """A scoped pass whose changed set contains no docs does zero doc work."""
    _seed_two_docs(store)
    stats = GraphLinker(store, REPO).global_pass(changed_paths={"code.py"})
    assert stats["documented"] == 0
    assert _doc_links(store) == set()


def test_scoped_external_resolution_only_touches_changed_files(store):
    """External placeholder referenced from a changed file gets resolved; one
    referenced only from an unchanged file is skipped by the scoped pass."""
    # real target both externals will resolve to
    target = _node(NodeKind.FUNCTION, "lib.helper", path="lib.py", name="helper")
    lib = _node(NodeKind.FILE, "lib.py", path="lib.py")
    # changed file references an external "helper"
    changed = _node(NodeKind.FILE, "changed.py", path="changed.py")
    caller_c = _node(NodeKind.FUNCTION, "changed.use", path="changed.py", name="use")
    ext_c = _node(NodeKind.MODULE_EXTERNAL, "helper", name="helper")
    # unchanged file references its own external, also named to resolve to lib.helper
    other = _node(NodeKind.FILE, "other.py", path="other.py")
    caller_o = _node(NodeKind.FUNCTION, "other.use", path="other.py", name="use")
    ext_o = _node(NodeKind.MODULE_EXTERNAL, "lib.helper", name="helper")
    store.upsert_nodes([target, lib, changed, caller_c, ext_c, other, caller_o, ext_o])
    store.upsert_edges([
        GraphEdge(lib.id, target.id, EdgeKind.CONTAINS, REPO, path="lib.py"),
        GraphEdge(target.id, lib.id, EdgeKind.DECLARED_IN, REPO, path="lib.py"),
        GraphEdge(changed.id, caller_c.id, EdgeKind.CONTAINS, REPO, path="changed.py"),
        GraphEdge(caller_c.id, changed.id, EdgeKind.DECLARED_IN, REPO, path="changed.py"),
        GraphEdge(caller_c.id, ext_c.id, EdgeKind.CALLS, REPO, path="changed.py"),
        GraphEdge(other.id, caller_o.id, EdgeKind.CONTAINS, REPO, path="other.py"),
        GraphEdge(caller_o.id, other.id, EdgeKind.DECLARED_IN, REPO, path="other.py"),
        GraphEdge(caller_o.id, ext_o.id, EdgeKind.CALLS, REPO, path="other.py"),
    ])

    linker = GraphLinker(store, REPO)
    externals = linker._externals_referenced_from({"changed.py"})
    ids = {e.id for e in externals}
    assert ext_c.id in ids          # referenced from the changed file
    assert ext_o.id not in ids      # only referenced from an unchanged file
