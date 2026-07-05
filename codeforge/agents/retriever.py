"""Hybrid retrieval: vector search + graph-neighborhood expansion + keyword.

The retriever is the agent's only gateway to repository knowledge, so
swapping retrieval strategy never touches the planner/generator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from codeforge.graph.base import GraphStore
from codeforge.graph.schema import EdgeKind, GraphNode, NodeKind
from codeforge.vector.base import EmbeddingModel, VectorStore


@dataclass
class RetrievedContext:
    query: str
    nodes: list[GraphNode] = field(default_factory=list)
    snippets: list[dict] = field(default_factory=list)   # {path, start_line, end_line, text, why}

    def as_prompt(self, max_chars: int = 24000) -> str:
        parts: list[str] = []
        for s in self.snippets:
            block = (f"--- {s['path']}:{s['start_line']}-{s['end_line']} ({s['why']}) ---\n"
                     f"{s['text']}\n")
            parts.append(block)
            if sum(len(p) for p in parts) > max_chars:
                break
        return "\n".join(parts)[:max_chars]

    def file_list(self) -> list[str]:
        seen: list[str] = []
        for s in self.snippets:
            if s["path"] not in seen:
                seen.append(s["path"])
        return seen


class Retriever:
    def __init__(self, graph: GraphStore, vectors: VectorStore, embedder: EmbeddingModel,
                 repo_root_for: dict[str, str] | None = None):
        self.graph = graph
        self.vectors = vectors
        self.embedder = embedder
        self._roots = repo_root_for or {}

    def set_repo_root(self, repo_id: str, root: str) -> None:
        self._roots[repo_id] = root

    def retrieve(self, repo_id: str, query: str, k: int = 8, expand: bool = True) -> RetrievedContext:
        ctx = RetrievedContext(query=query)
        seen: set[str] = set()

        # 1. vector search
        qvec = self.embedder.embed([query])[0]
        for hit in self.vectors.query(repo_id, qvec, k=k):
            node = self.graph.get_node(hit.node_id)
            if node and node.id not in seen:
                seen.add(node.id)
                ctx.nodes.append(node)
                self._add_snippet(ctx, repo_id, node, f"vector match {hit.score:.2f}")

        # 2. keyword search on identifier-ish tokens in the query
        for token in _identifiers(query)[:5]:
            for node in self.graph.find_nodes(repo_id, name=token, limit=3):
                if node.id not in seen and node.kind != NodeKind.FOLDER:
                    seen.add(node.id)
                    ctx.nodes.append(node)
                    self._add_snippet(ctx, repo_id, node, f"name match '{token}'")

        # 3. graph expansion: pull in callers/callees/superclasses of the top hits
        if expand:
            for node in list(ctx.nodes)[:5]:
                for adj in self.graph.neighbors(
                        node.id, direction="both",
                        edge_kinds=[EdgeKind.CALLS, EdgeKind.EXTENDS, EdgeKind.IMPLEMENTS,
                                    EdgeKind.OVERRIDES, EdgeKind.IMPORTS], limit=4):
                    nb = adj["node"]
                    if nb.id not in seen and nb.kind not in (NodeKind.MODULE_EXTERNAL,
                                                             NodeKind.FOLDER):
                        seen.add(nb.id)
                        ctx.nodes.append(nb)
                        self._add_snippet(ctx, repo_id, nb,
                                          f"{adj['edge_kind'].lower()} of {node.name}")
        return ctx

    def _add_snippet(self, ctx: RetrievedContext, repo_id: str, node: GraphNode, why: str) -> None:
        root = self._roots.get(repo_id)
        text = node.docstring or node.signature or node.qualified_name
        start, end = node.start_line or 1, node.end_line or (node.start_line or 1)
        if root and node.path:
            try:
                lines = (Path(root) / node.path).read_text(
                    encoding="utf-8", errors="replace").splitlines()
                end = min(end if end > start else start + 40, start + 80, len(lines))
                text = "\n".join(lines[start - 1:end])
            except OSError:
                pass
        ctx.snippets.append({"path": node.path or node.qualified_name, "start_line": start,
                             "end_line": end, "text": text[:4000], "why": why,
                             "node_id": node.id, "kind": node.kind, "name": node.name})


def _identifiers(query: str) -> list[str]:
    import re
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query)
    stop = {"the", "and", "for", "fix", "bug", "add", "with", "that", "this", "from",
            "into", "what", "how", "does", "ticket", "issue", "please", "should", "code"}
    return [t for t in tokens if t.lower() not in stop]
