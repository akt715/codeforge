"""Neo4j / Memgraph graph store (both speak Bolt + Cypher).

Requires `pip install codeforge[neo4j]`. Implements the same GraphStore
contract as the SQLite backend, so switching is a config change:
CODEFORGE_GRAPH_BACKEND=neo4j.
"""

from __future__ import annotations

import json
from typing import Any

from codeforge.graph.base import GraphStore, register_graph_store
from codeforge.graph.schema import GraphEdge, GraphNode


def _node_from_props(props: dict) -> GraphNode:
    return GraphNode(
        id=props["id"], repo_id=props["repo_id"], kind=props["kind"], name=props["name"],
        qualified_name=props["qualified_name"], path=props.get("path", ""),
        start_line=props.get("start_line", 0), end_line=props.get("end_line", 0),
        language=props.get("language", ""), signature=props.get("signature", ""),
        docstring=props.get("docstring", ""), commit_hash=props.get("commit_hash", ""),
        last_modified=props.get("last_modified", ""),
        metadata=json.loads(props.get("metadata", "{}")),
    )


@register_graph_store("neo4j")
@register_graph_store("memgraph")
class Neo4jGraphStore(GraphStore):
    def __init__(self, settings=None, db=None):
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install the neo4j extra: pip install codeforge[neo4j]") from exc
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
        with self._driver.session() as s:
            s.run("CREATE CONSTRAINT cf_node_id IF NOT EXISTS "
                  "FOR (n:CodeNode) REQUIRE n.id IS UNIQUE")

    def _run(self, cypher: str, **params) -> list[dict]:
        with self._driver.session() as s:
            return [dict(r) for r in s.run(cypher, **params)]

    def upsert_nodes(self, nodes: list[GraphNode]) -> None:
        if not nodes:
            return
        rows = [{**n.__dict__, "metadata": json.dumps(n.metadata)} for n in nodes]
        self._run(
            "UNWIND $rows AS r MERGE (n:CodeNode {id: r.id}) SET n += r", rows=rows)

    def upsert_edges(self, edges: list[GraphEdge]) -> None:
        if not edges:
            return
        rows = [{**e.__dict__, "metadata": json.dumps(e.metadata)} for e in edges]
        self._run(
            """UNWIND $rows AS r
               MATCH (a:CodeNode {id: r.src}), (b:CodeNode {id: r.dst})
               CALL apoc.merge.relationship(a, r.kind, {}, {repo_id: r.repo_id, path: r.path,
                    line: r.line}, b) YIELD rel RETURN count(rel)""", rows=rows)

    def delete_file_entities(self, repo_id: str, path: str) -> None:
        self._run("MATCH (n:CodeNode {repo_id: $repo_id, path: $path}) DETACH DELETE n",
                  repo_id=repo_id, path=path)

    def delete_repo(self, repo_id: str) -> None:
        self._run("MATCH (n:CodeNode {repo_id: $repo_id}) DETACH DELETE n", repo_id=repo_id)

    def get_node(self, node_id: str) -> GraphNode | None:
        rows = self._run("MATCH (n:CodeNode {id: $id}) RETURN n", id=node_id)
        return _node_from_props(dict(rows[0]["n"])) if rows else None

    def find_nodes(self, repo_id, name=None, kind=None, path=None, limit=50):
        where, params = ["n.repo_id = $repo_id"], {"repo_id": repo_id, "limit": limit}
        if name:
            where.append("(n.name CONTAINS $name OR n.qualified_name CONTAINS $name)")
            params["name"] = name
        if kind:
            where.append("n.kind = $kind"); params["kind"] = kind
        if path:
            where.append("n.path = $path"); params["path"] = path
        rows = self._run(
            f"MATCH (n:CodeNode) WHERE {' AND '.join(where)} RETURN n LIMIT $limit", **params)
        return [_node_from_props(dict(r["n"])) for r in rows]

    def neighbors(self, node_id, direction="both", edge_kinds=None, limit=100):
        kinds = "|".join(edge_kinds) if edge_kinds else ""
        rel = f"[e{':' + kinds if kinds else ''}]"
        arrows = {"out": f"-{rel}->", "in": f"<-{rel}-", "both": f"-{rel}-"}[direction]
        rows = self._run(
            f"MATCH (a:CodeNode {{id: $id}}){arrows}(b:CodeNode) "
            "RETURN b, type(e) AS kind, startNode(e).id AS src LIMIT $limit",
            id=node_id, limit=limit)
        return [{"node": _node_from_props(dict(r["b"])), "edge_kind": r["kind"],
                 "direction": "out" if r["src"] == node_id else "in"} for r in rows]

    def traverse(self, node_id, edge_kinds=None, depth=3, direction="out", limit=500):
        kinds = "|".join(edge_kinds) if edge_kinds else ""
        rel = f"[:{kinds}*1..{depth}]" if kinds else f"[*1..{depth}]"
        arrow = f"-{rel}->" if direction == "out" else f"<-{rel}-"
        rows = self._run(
            f"MATCH p = (a:CodeNode {{id: $id}}){arrow}(b:CodeNode) "
            "RETURN DISTINCT b, min(length(p)) AS depth ORDER BY depth LIMIT $limit",
            id=node_id, limit=limit)
        return [{"node": _node_from_props(dict(r["b"])), "depth": r["depth"]} for r in rows]

    def resolve_qualified(self, repo_id, suffix, kinds=None):
        where = "n.repo_id = $repo_id AND (n.qualified_name = $s OR n.qualified_name ENDS WITH $dotted)"
        params: dict[str, Any] = {"repo_id": repo_id, "s": suffix, "dotted": f".{suffix}"}
        if kinds:
            where += " AND n.kind IN $kinds"; params["kinds"] = kinds
        rows = self._run(f"MATCH (n:CodeNode) WHERE {where} RETURN n LIMIT 10", **params)
        return [_node_from_props(dict(r["n"])) for r in rows]

    def subgraph(self, repo_id, center=None, depth=2, max_nodes=300):
        if center:
            rows = self._run(
                f"MATCH p = (a:CodeNode {{id: $id}})-[*1..{depth}]-(b:CodeNode) "
                "UNWIND relationships(p) AS e "
                "RETURN DISTINCT startNode(e) AS s, endNode(e) AS t, type(e) AS k LIMIT $limit",
                id=center, limit=max_nodes)
        else:
            rows = self._run(
                "MATCH (s:CodeNode {repo_id: $repo_id})-[e]->(t:CodeNode) "
                "WHERE s.kind <> 'Variable' AND t.kind <> 'Variable' "
                "RETURN s, t, type(e) AS k LIMIT $limit",
                repo_id=repo_id, limit=max_nodes)
        nodes: dict[str, dict] = {}
        edges = []
        for r in rows:
            for key in ("s", "t"):
                p = dict(r[key])
                nodes[p["id"]] = {"id": p["id"], "kind": p["kind"], "name": p["name"],
                                  "path": p.get("path", ""), "qualified_name": p["qualified_name"]}
            edges.append({"src": dict(r["s"])["id"], "dst": dict(r["t"])["id"], "kind": r["k"]})
        return {"nodes": list(nodes.values()), "edges": edges}

    def stats(self, repo_id):
        nodes = {r["kind"]: r["c"] for r in self._run(
            "MATCH (n:CodeNode {repo_id: $r}) RETURN n.kind AS kind, count(*) AS c", r=repo_id)}
        edges = {r["kind"]: r["c"] for r in self._run(
            "MATCH (:CodeNode {repo_id: $r})-[e]->() RETURN type(e) AS kind, count(*) AS c", r=repo_id)}
        return {"nodes": nodes, "edges": edges,
                "total_nodes": sum(nodes.values()), "total_edges": sum(edges.values())}
