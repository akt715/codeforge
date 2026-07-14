"""GraphStore contract. Implementations: SQLite (default), Neo4j/Memgraph.

Register new backends with @register_graph_store("name"); select via
Settings.graph_backend. Nothing outside this package may depend on a
concrete implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from codeforge.graph.schema import GraphEdge, GraphNode


class GraphStore(ABC):
    @abstractmethod
    def upsert_nodes(self, nodes: list[GraphNode]) -> None: ...

    @abstractmethod
    def upsert_edges(self, edges: list[GraphEdge]) -> None: ...

    @abstractmethod
    def delete_file_entities(self, repo_id: str, path: str) -> None:
        """Remove all nodes/edges that were extracted from one source file (incremental re-index)."""

    @abstractmethod
    def delete_repo(self, repo_id: str) -> None: ...

    @abstractmethod
    def get_node(self, node_id: str) -> GraphNode | None: ...

    @abstractmethod
    def find_nodes(self, repo_id: str, name: str | None = None, kind: str | None = None,
                   path: str | None = None, limit: int = 50) -> list[GraphNode]: ...

    @abstractmethod
    def neighbors(self, node_id: str, direction: str = "both",
                  edge_kinds: list[str] | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Adjacent nodes with the connecting edge: [{node, edge_kind, direction}]."""

    @abstractmethod
    def traverse(self, node_id: str, edge_kinds: list[str] | None = None,
                 depth: int = 3, direction: str = "out", limit: int = 500) -> list[dict[str, Any]]:
        """Transitive closure up to `depth` hops (e.g. full call chain of a function)."""

    @abstractmethod
    def resolve_qualified(self, repo_id: str, suffix: str, kinds: list[str] | None = None) -> list[GraphNode]:
        """Find nodes whose qualified name ends with `suffix` (cross-file linking)."""

    @abstractmethod
    def subgraph(self, repo_id: str, center: str | None = None, depth: int = 2,
                 max_nodes: int = 300) -> dict[str, Any]:
        """{nodes: [...], edges: [...]} for visualization."""

    @abstractmethod
    def stats(self, repo_id: str) -> dict[str, Any]: ...

    def iter_edge_paths(self, repo_id: str):
        """Yield (edge_kind, src_path, dst_path) for EVERY edge of the repo —
        the whole-graph scan behind the repo architecture map. Paths are the
        endpoints' file paths ('' for externals). Concrete default so existing
        third-party stores keep working; sqlite implements it."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support whole-graph edge scans")


_REGISTRY: dict[str, Callable[..., GraphStore]] = {}


def register_graph_store(name: str):
    def deco(factory: Callable[..., GraphStore]):
        _REGISTRY[name] = factory
        return factory
    return deco


def create_graph_store(settings, db=None) -> GraphStore:
    name = settings.graph_backend
    if name not in _REGISTRY:
        # import triggers registration
        if name == "sqlite":
            import codeforge.graph.sqlite_store  # noqa: F401
        elif name in ("neo4j", "memgraph"):
            import codeforge.graph.neo4j_store  # noqa: F401
    if name not in _REGISTRY:
        raise ValueError(f"Unknown graph backend '{name}'. Registered: {list(_REGISTRY)}")
    return _REGISTRY[name](settings=settings, db=db)
