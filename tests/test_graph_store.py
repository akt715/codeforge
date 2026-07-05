"""SQLite GraphStore behavior through the abstract contract."""

from __future__ import annotations

import pytest

from codeforge.db import Database
from codeforge.graph.base import create_graph_store
from codeforge.graph.schema import EdgeKind, GraphEdge, GraphNode, NodeKind, node_id

REPO = "repo1"


def _node(kind: str, qualified: str, *, path: str = "", name: str | None = None) -> GraphNode:
    return GraphNode(id=node_id(REPO, kind, qualified), repo_id=REPO, kind=kind,
                     name=name or qualified.rsplit(".", 1)[-1],
                     qualified_name=qualified, path=path)


@pytest.fixture
def store(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return create_graph_store(settings, db=Database(settings.db_path))


@pytest.fixture
def seeded(store):
    """repo CONTAINS file; file declares f/g; f CALLS g CALLS h (other file)."""
    file_a = _node(NodeKind.FILE, "a.py", path="a.py")
    file_b = _node(NodeKind.FILE, "b.py", path="b.py")
    fn_f = _node(NodeKind.FUNCTION, "a.f", path="a.py")
    fn_g = _node(NodeKind.FUNCTION, "a.g", path="a.py")
    fn_h = _node(NodeKind.FUNCTION, "b.h", path="b.py")
    store.upsert_nodes([file_a, file_b, fn_f, fn_g, fn_h])
    store.upsert_edges([
        GraphEdge(file_a.id, fn_f.id, EdgeKind.CONTAINS, REPO, path="a.py"),
        GraphEdge(file_a.id, fn_g.id, EdgeKind.CONTAINS, REPO, path="a.py"),
        GraphEdge(file_b.id, fn_h.id, EdgeKind.CONTAINS, REPO, path="b.py"),
        GraphEdge(fn_f.id, fn_g.id, EdgeKind.CALLS, REPO, path="a.py"),
        GraphEdge(fn_g.id, fn_h.id, EdgeKind.CALLS, REPO, path="a.py"),
    ])
    return {"file_a": file_a, "file_b": file_b, "f": fn_f, "g": fn_g, "h": fn_h}


def test_upsert_and_get_node(store, seeded):
    got = store.get_node(seeded["f"].id)
    assert got is not None
    assert got.qualified_name == "a.f"
    assert got.kind == NodeKind.FUNCTION


def test_upsert_is_idempotent(store, seeded):
    before = store.stats(REPO)["total_nodes"]
    store.upsert_nodes([seeded["f"]])
    assert store.stats(REPO)["total_nodes"] == before


def test_find_nodes_by_kind_and_path(store, seeded):
    functions = store.find_nodes(REPO, kind=NodeKind.FUNCTION)
    assert {n.qualified_name for n in functions} == {"a.f", "a.g", "b.h"}
    in_file_a = store.find_nodes(REPO, kind=NodeKind.FUNCTION, path="a.py")
    assert {n.qualified_name for n in in_file_a} == {"a.f", "a.g"}


def test_neighbors_directional(store, seeded):
    out = store.neighbors(seeded["f"].id, direction="out", edge_kinds=[EdgeKind.CALLS])
    assert [a["node"].qualified_name for a in out] == ["a.g"]

    incoming = store.neighbors(seeded["g"].id, direction="in", edge_kinds=[EdgeKind.CALLS])
    assert [a["node"].qualified_name for a in incoming] == ["a.f"]


def test_traverse_follows_call_chain(store, seeded):
    reached = store.traverse(seeded["f"].id, edge_kinds=[EdgeKind.CALLS], depth=3)
    assert {r["node"].qualified_name for r in reached} >= {"a.g", "b.h"}

    shallow = store.traverse(seeded["f"].id, edge_kinds=[EdgeKind.CALLS], depth=1)
    assert {r["node"].qualified_name for r in shallow} == {"a.g"}


def test_resolve_qualified_suffix(store, seeded):
    hits = store.resolve_qualified(REPO, "a.f")
    assert [n.id for n in hits] == [seeded["f"].id]


def test_subgraph_shape(store, seeded):
    sub = store.subgraph(REPO, max_nodes=10)
    assert sub["nodes"] and sub["edges"]
    centered = store.subgraph(REPO, center=seeded["f"].id, depth=1)
    ids = {n["id"] for n in centered["nodes"]}
    assert seeded["f"].id in ids


def test_delete_file_entities_removes_only_that_file(store, seeded):
    store.delete_file_entities(REPO, "a.py")
    assert store.get_node(seeded["f"].id) is None
    assert store.get_node(seeded["h"].id) is not None
    # edges declared by a.py are gone too
    assert store.neighbors(seeded["h"].id, direction="in", edge_kinds=[EdgeKind.CALLS]) == []


def test_delete_repo_clears_everything(store, seeded):
    store.delete_repo(REPO)
    stats = store.stats(REPO)
    assert stats["total_nodes"] == 0
    assert stats["total_edges"] == 0
