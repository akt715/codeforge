"""SQLite graph store: nodes + edges tables, recursive CTEs for traversal.

Viable for repos up to ~1–2M nodes (see docs/GRAPH_STORAGE.md for limits and
when to switch to Neo4j — a one-line config change).
"""

from __future__ import annotations

import json
from typing import Any

from codeforge.db import Database
from codeforge.graph.base import GraphStore, register_graph_store
from codeforge.graph.schema import GraphEdge, GraphNode

GRAPH_SCHEMA = """
CREATE TABLE IF NOT EXISTS graph_nodes (
    id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    path TEXT DEFAULT '',
    start_line INTEGER DEFAULT 0,
    end_line INTEGER DEFAULT 0,
    language TEXT DEFAULT '',
    signature TEXT DEFAULT '',
    docstring TEXT DEFAULT '',
    commit_hash TEXT DEFAULT '',
    last_modified TEXT DEFAULT '',
    metadata TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_gn_repo_kind ON graph_nodes(repo_id, kind);
CREATE INDEX IF NOT EXISTS idx_gn_repo_path ON graph_nodes(repo_id, path);
CREATE INDEX IF NOT EXISTS idx_gn_name ON graph_nodes(repo_id, name);
CREATE INDEX IF NOT EXISTS idx_gn_qname ON graph_nodes(qualified_name);

CREATE TABLE IF NOT EXISTS graph_edges (
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    kind TEXT NOT NULL,
    repo_id TEXT NOT NULL,
    path TEXT DEFAULT '',
    line INTEGER DEFAULT 0,
    metadata TEXT DEFAULT '{}',
    PRIMARY KEY (src, dst, kind)
);
CREATE INDEX IF NOT EXISTS idx_ge_src ON graph_edges(src, kind);
CREATE INDEX IF NOT EXISTS idx_ge_dst ON graph_edges(dst, kind);
CREATE INDEX IF NOT EXISTS idx_ge_repo_path ON graph_edges(repo_id, path);
"""


def _glob_escape(text: str) -> str:
    """Make `text` match itself literally inside a GLOB pattern."""
    return "".join(f"[{ch}]" if ch in "*?[" else ch for ch in text)


@register_graph_store("sqlite")
class SqliteGraphStore(GraphStore):
    def __init__(self, settings=None, db: Database | None = None):
        self.db = db or Database(settings.db_path if settings else ":memory:")
        conn = self.db.conn()
        conn.executescript(GRAPH_SCHEMA)
        conn.commit()

    # --- writes ---------------------------------------------------------
    def upsert_nodes(self, nodes: list[GraphNode]) -> None:
        if not nodes:
            return
        self.db.executemany(
            """INSERT INTO graph_nodes
               (id, repo_id, kind, name, qualified_name, path, start_line, end_line,
                language, signature, docstring, commit_hash, last_modified, metadata)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                 name=excluded.name, qualified_name=excluded.qualified_name, path=excluded.path,
                 start_line=excluded.start_line, end_line=excluded.end_line,
                 language=excluded.language, signature=excluded.signature,
                 docstring=excluded.docstring, commit_hash=excluded.commit_hash,
                 last_modified=excluded.last_modified, metadata=excluded.metadata""",
            [n.to_row() for n in nodes],
        )

    def upsert_edges(self, edges: list[GraphEdge]) -> None:
        if not edges:
            return
        self.db.executemany(
            """INSERT INTO graph_edges (src, dst, kind, repo_id, path, line, metadata)
               VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(src, dst, kind) DO UPDATE SET
                 path=excluded.path, line=excluded.line, metadata=excluded.metadata""",
            [e.to_row() for e in edges],
        )

    def delete_file_entities(self, repo_id: str, path: str) -> None:
        self.db.execute("DELETE FROM graph_edges WHERE repo_id=? AND path=?", (repo_id, path))
        self.db.execute(
            "DELETE FROM graph_edges WHERE repo_id=? AND (src IN "
            "(SELECT id FROM graph_nodes WHERE repo_id=? AND path=?) OR dst IN "
            "(SELECT id FROM graph_nodes WHERE repo_id=? AND path=?))",
            (repo_id, repo_id, path, repo_id, path),
        )
        self.db.execute("DELETE FROM graph_nodes WHERE repo_id=? AND path=?", (repo_id, path))

    def delete_repo(self, repo_id: str) -> None:
        self.db.execute("DELETE FROM graph_edges WHERE repo_id=?", (repo_id,))
        self.db.execute("DELETE FROM graph_nodes WHERE repo_id=?", (repo_id,))

    # --- reads -----------------------------------------------------------
    def get_node(self, node_id: str) -> GraphNode | None:
        row = self.db.query_one("SELECT * FROM graph_nodes WHERE id=?", (node_id,))
        return GraphNode.from_row(row) if row else None

    def find_nodes(self, repo_id: str, name: str | None = None, kind: str | None = None,
                   path: str | None = None, limit: int = 50) -> list[GraphNode]:
        sql = "SELECT * FROM graph_nodes WHERE repo_id=?"
        params: list[Any] = [repo_id]
        if name:
            sql += " AND (name LIKE ? OR qualified_name LIKE ?)"
            params += [f"%{name}%", f"%{name}%"]
        if kind:
            sql += " AND kind=?"
            params.append(kind)
        if path:
            sql += " AND path=?"
            params.append(path)
        sql += " ORDER BY length(qualified_name) LIMIT ?"
        params.append(limit)
        return [GraphNode.from_row(r) for r in self.db.query(sql, tuple(params))]

    def neighbors(self, node_id: str, direction: str = "both",
                  edge_kinds: list[str] | None = None, limit: int = 100) -> list[dict[str, Any]]:
        kinds_clause, kind_params = self._kinds_clause(edge_kinds)
        out: list[dict[str, Any]] = []
        if direction in ("out", "both"):
            rows = self.db.query(
                f"""SELECT n.*, e.kind AS edge_kind FROM graph_edges e
                    JOIN graph_nodes n ON n.id = e.dst
                    WHERE e.src=? {kinds_clause} LIMIT ?""",
                (node_id, *kind_params, limit))
            out += [{"node": GraphNode.from_row(r), "edge_kind": r["edge_kind"], "direction": "out"}
                    for r in rows]
        if direction in ("in", "both"):
            rows = self.db.query(
                f"""SELECT n.*, e.kind AS edge_kind FROM graph_edges e
                    JOIN graph_nodes n ON n.id = e.src
                    WHERE e.dst=? {kinds_clause} LIMIT ?""",
                (node_id, *kind_params, limit))
            out += [{"node": GraphNode.from_row(r), "edge_kind": r["edge_kind"], "direction": "in"}
                    for r in rows]
        return out[:limit]

    def traverse(self, node_id: str, edge_kinds: list[str] | None = None,
                 depth: int = 3, direction: str = "out", limit: int = 500) -> list[dict[str, Any]]:
        kinds_clause, kind_params = self._kinds_clause(edge_kinds)
        src_col, dst_col = ("src", "dst") if direction == "out" else ("dst", "src")
        rows = self.db.query(
            f"""WITH RECURSIVE walk(id, depth) AS (
                    SELECT ?, 0
                    UNION
                    SELECT e.{dst_col}, w.depth + 1
                    FROM graph_edges e JOIN walk w ON e.{src_col} = w.id
                    WHERE w.depth < ? {kinds_clause}
                )
                SELECT n.*, MIN(w.depth) AS depth FROM walk w
                JOIN graph_nodes n ON n.id = w.id
                WHERE w.id != ?
                GROUP BY n.id ORDER BY depth LIMIT ?""",
            (node_id, depth, *kind_params, node_id, limit))
        return [{"node": GraphNode.from_row(r), "depth": r["depth"]} for r in rows]

    def resolve_qualified(self, repo_id: str, suffix: str, kinds: list[str] | None = None) -> list[GraphNode]:
        # GLOB, not LIKE: LIKE is case-insensitive for ASCII, so every
        # `Path(...)` call resolved to any function named `path` anywhere in
        # the repo. Case-sensitive also matches the Neo4j store's ENDS WITH.
        sql = "SELECT * FROM graph_nodes WHERE repo_id=? AND (qualified_name=? OR qualified_name GLOB ?)"
        params: list[Any] = [repo_id, suffix, "*." + _glob_escape(suffix)]
        if kinds:
            sql += f" AND kind IN ({','.join('?' * len(kinds))})"
            params += kinds
        sql += " ORDER BY length(qualified_name) LIMIT 10"
        return [GraphNode.from_row(r) for r in self.db.query(sql, tuple(params))]

    def subgraph(self, repo_id: str, center: str | None = None, depth: int = 2,
                 max_nodes: int = 300) -> dict[str, Any]:
        if center:
            found = self.traverse(center, depth=depth, direction="out", limit=max_nodes)
            found += self.traverse(center, depth=depth, direction="in", limit=max_nodes)
            ids = {center} | {f["node"].id for f in found}
        else:
            rows = self.db.query(
                "SELECT id FROM graph_nodes WHERE repo_id=? AND kind NOT IN ('Variable') "
                "ORDER BY kind LIMIT ?", (repo_id, max_nodes))
            ids = {r["id"] for r in rows}
        if not ids:
            return {"nodes": [], "edges": []}
        placeholders = ",".join("?" * len(ids))
        node_rows = self.db.query(
            f"SELECT * FROM graph_nodes WHERE id IN ({placeholders})", tuple(ids))
        edge_rows = self.db.query(
            f"SELECT src, dst, kind FROM graph_edges WHERE src IN ({placeholders}) "
            f"AND dst IN ({placeholders})", tuple(ids) + tuple(ids))
        return {
            "nodes": [
                {"id": r["id"], "kind": r["kind"], "name": r["name"], "path": r["path"],
                 "qualified_name": r["qualified_name"]} for r in node_rows],
            "edges": [{"src": r["src"], "dst": r["dst"], "kind": r["kind"]} for r in edge_rows],
        }

    def stats(self, repo_id: str) -> dict[str, Any]:
        nodes = {r["kind"]: r["c"] for r in self.db.query(
            "SELECT kind, COUNT(*) c FROM graph_nodes WHERE repo_id=? GROUP BY kind", (repo_id,))}
        edges = {r["kind"]: r["c"] for r in self.db.query(
            "SELECT kind, COUNT(*) c FROM graph_edges WHERE repo_id=? GROUP BY kind", (repo_id,))}
        return {"nodes": nodes, "edges": edges,
                "total_nodes": sum(nodes.values()), "total_edges": sum(edges.values())}

    def iter_edge_paths(self, repo_id: str):
        # One JOIN scans every edge with both endpoints' file paths — a few
        # hundred thousand rows on the largest indexed repos, well within a
        # single in-process pass.
        rows = self.db.query(
            """SELECT e.kind AS kind, ns.path AS src_path, nd.path AS dst_path
               FROM graph_edges e
               JOIN graph_nodes ns ON ns.id = e.src
               JOIN graph_nodes nd ON nd.id = e.dst
               WHERE e.repo_id=?""", (repo_id,))
        for r in rows:
            yield r["kind"], r["src_path"] or "", r["dst_path"] or ""

    @staticmethod
    def _kinds_clause(edge_kinds: list[str] | None) -> tuple[str, tuple]:
        if not edge_kinds:
            return "", ()
        return f" AND e.kind IN ({','.join('?' * len(edge_kinds))})", tuple(edge_kinds)
