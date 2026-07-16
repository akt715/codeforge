"""Whole-repo architecture map: every indexed file and dependency edge is
aggregated to package level — the piece that lets an architect agent reason
about a repo it cannot read line-by-line. Coverage numbers are part of the
output contract (the digest must prove it walked everything)."""

from __future__ import annotations

import pytest

from codeforge.db import Database
from codeforge.graph.base import create_graph_store
from codeforge.graph.repomap import build_repo_map, render_repo_map
from codeforge.graph.schema import EdgeKind, GraphEdge, GraphNode, NodeKind, node_id

REPO = "r1"


def _file(path: str, loc: int = 100) -> GraphNode:
    return GraphNode(id=node_id(REPO, NodeKind.FILE, path), repo_id=REPO,
                     kind=NodeKind.FILE, name=path.rsplit("/", 1)[-1],
                     qualified_name=path, path=path, language="python",
                     metadata={"loc": loc})


def _fn(qn: str, path: str) -> GraphNode:
    return GraphNode(id=node_id(REPO, NodeKind.FUNCTION, qn), repo_id=REPO,
                     kind=NodeKind.FUNCTION, name=qn.rsplit(".", 1)[-1],
                     qualified_name=qn, path=path)


@pytest.fixture
def store(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return create_graph_store(settings, db=Database(settings.db_path))


@pytest.fixture
def seeded(store):
    """Two packages with a mutual dependency (cycle) plus a leaf package:
    app/core/a.py <-> app/api/b.py (calls backed by imports, as in real
    code — uncorroborated cross-package refs are dropped as name-collision
    phantoms), and lib/util/c.py imported by app/core."""
    fa, fb, fc = (_file("app/core/a.py", 300), _file("app/api/b.py", 200),
                  _file("lib/util/c.py", 50))
    a, b, cfn = (_fn("core.alpha", "app/core/a.py"),
                 _fn("api.beta", "app/api/b.py"),
                 _fn("util.gamma", "lib/util/c.py"))
    store.upsert_nodes([fa, fb, fc, a, b, cfn])
    store.upsert_edges([
        # structural (must not count as dependencies)
        GraphEdge(fa.id, a.id, EdgeKind.CONTAINS, REPO, path="app/core/a.py"),
        GraphEdge(fb.id, b.id, EdgeKind.CONTAINS, REPO, path="app/api/b.py"),
        GraphEdge(fc.id, cfn.id, EdgeKind.CONTAINS, REPO, path="lib/util/c.py"),
        # cross-package dependencies
        GraphEdge(a.id, b.id, EdgeKind.CALLS, REPO, path="app/core/a.py"),
        GraphEdge(b.id, a.id, EdgeKind.CALLS, REPO, path="app/api/b.py"),
        GraphEdge(fa.id, fb.id, EdgeKind.IMPORTS, REPO, path="app/core/a.py"),
        GraphEdge(fb.id, fa.id, EdgeKind.IMPORTS, REPO, path="app/api/b.py"),
        GraphEdge(a.id, cfn.id, EdgeKind.IMPORTS, REPO, path="app/core/a.py"),
    ])
    return store


def test_coverage_counts_every_file_and_edge(seeded):
    m = build_repo_map(seeded, REPO)
    assert m["coverage"]["files"] == 3
    assert m["coverage"]["edges_scanned"] == 8      # 3 structural + 5 dep
    assert m["coverage"]["dependency_edges"] == 5   # structural excluded
    assert m["coverage"]["uncorroborated_dropped"] == 0


def test_packages_aggregate_files_and_loc(seeded):
    m = build_repo_map(seeded, REPO)
    by_name = {p["package"]: p for p in m["packages"]}
    assert by_name["app/core"]["loc"] == 300
    assert by_name["app/api"]["files"] == 1
    assert by_name["lib/util"]["files"] == 1


def test_cross_package_dependency_matrix(seeded):
    m = build_repo_map(seeded, REPO)
    deps = {(d["from"], d["to"]): d["count"] for d in m["dependencies"]}
    assert deps[("app/core", "app/api")] == 2       # call + its import
    assert deps[("app/api", "app/core")] == 2
    assert deps[("app/core", "lib/util")] == 1


def test_name_collision_refs_without_imports_are_dropped(store):
    """CALLS edges are resolved by qualified-name suffix matching, so a bare
    `.uuid` call can land on any same-named symbol in another package. With
    no import anywhere between the two packages such a ref is a phantom: it
    must not create a dependency row, a cycle, or hotspot fan-in — and the
    drop is reported so the digest stays honest about its coverage."""
    fa, fe = _file("app/core/a.py"), _file("enterprise/gh/view.py")
    a, u = (_fn("core.alpha", "app/core/a.py"),
            _fn("view.uuid", "enterprise/gh/view.py"))
    store.upsert_nodes([fa, fe, a, u])
    store.upsert_edges([
        GraphEdge(a.id, u.id, EdgeKind.CALLS, REPO, path="app/core/a.py")])
    m = build_repo_map(store, REPO)
    assert m["dependencies"] == []
    assert m["package_cycles"] == []
    assert m["coverage"]["uncorroborated_dropped"] == 1
    assert all(h["fan_in"] == 0 for h in m["hotspots"])
    assert "name-collision refs dropped" in render_repo_map(m)


def test_mutual_dependency_reported_as_cycle(seeded):
    m = build_repo_map(seeded, REPO)
    assert ["app/api", "app/core"] in m["package_cycles"]
    # the leaf package is not in any cycle
    assert all("lib/util" not in c for c in m["package_cycles"])


def test_render_contains_coverage_and_sections(seeded):
    md = render_repo_map(build_repo_map(seeded, REPO))
    assert "Coverage: ALL 3 indexed files" in md
    assert "## Packages (by size)" in md
    assert "## Cross-package dependencies" in md
    assert "app/api` ↔ `app/core" in md.replace("` ↔ `", "` ↔ `") or "app/api ↔ app/core" in md


def test_repo_map_node_runs_through_executor(seeded, settings):
    from codeforge.flows.nodes import EXECUTORS

    class _Retriever:
        graph = seeded

    class _Svc:
        retriever = _Retriever()
        resolver = None

        def get_repo(self, repo_id):
            return {"id": repo_id}

    out = EXECUTORS["repo_map"]({"repo_id": REPO}, {}, _Svc(), {})
    assert out["files"] == 3 and out["packages"] == 3 and out["cycles"] == 1
    assert "Repository architecture map" in out["map"]


def test_test_code_is_excluded_from_the_prod_matrix(store):
    """tests -> prod reference counts dominated every real repo's matrix and
    say nothing about production architecture; they get their own bucket."""
    fp, ft = _file("app/core/a.py"), _file("tests/unit/test_a.py")
    p, t = _fn("core.alpha", "app/core/a.py"), _fn("t.test_alpha", "tests/unit/test_a.py")
    store.upsert_nodes([fp, ft, p, t])
    store.upsert_edges([GraphEdge(t.id, p.id, EdgeKind.CALLS, REPO,
                                  path="tests/unit/test_a.py")])
    m = build_repo_map(store, REPO)
    assert m["dependencies"] == []                       # prod matrix untouched
    assert m["test_dependencies"][0]["from"] == "tests/unit"
    md = render_repo_map(m)
    assert "Test coupling" in md


def test_hotspots_carry_pagerank_and_api_signatures(seeded):
    # make core.alpha's signature visible on the node
    m = build_repo_map(seeded, REPO)
    assert m["hotspots"], "prod dep graph should yield ranked files"
    top = m["hotspots"][0]
    assert "pagerank" in top and top["pagerank"] > 0
    assert isinstance(top["api"], list)          # signatures/qualified names
    md = render_repo_map(m)
    assert "PageRank" in md


def test_repo_map_tool_grants_follow_role_scope(settings):
    from codeforge.agents.specialists import SpecialistAgent

    agent = SpecialistAgent.__new__(SpecialistAgent)
    agent.retriever = object()
    agent.graph = object()
    agent.knowledge = None
    # roles whose judgments span package boundaries get the map
    for role in ("architect", "performance", "security", "data", "devops"):
        assert "repo_map" in agent._available_tools(role, "some-repo"), role
    # diff-/schema-/config-scoped roles do not
    for role in ("reviewer", "database", "cloud", "release", "docs", "rag"):
        assert "repo_map" not in agent._available_tools(role, "some-repo"), role
    # and nobody gets it without a repository attached
    assert "repo_map" not in agent._available_tools("architect", "")
