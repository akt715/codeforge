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
    snippets: list[dict] = field(default_factory=list)   # {path, start_line, end_line, text, why, priority}

    def as_prompt(self, max_chars: int = 24000) -> str:
        # Insertion order, deliberately: retrieval relevance first, graph
        # expansion after. Callers that must lead the budget (the generator's
        # dependents_of_file) are PREPENDED by their caller instead of sorted
        # here — a global priority sort let the top hit's call-graph neighbors
        # crowd every other topic out of a tight window, which gutted
        # code_search context diversity for broad queries.
        parts: list[str] = []
        total = 0
        for s in self.snippets:
            block = (f"--- {s['path']}:{s['start_line']}-{s['end_line']} ({s['why']}) ---\n"
                     f"{s['text']}\n")
            if total + len(block) > max_chars and parts:
                break
            parts.append(block)
            total += len(block)
        return "\n".join(parts)[:max_chars]

    def file_list(self) -> list[str]:
        seen: list[str] = []
        for s in self.snippets:
            if s["path"] not in seen:
                seen.append(s["path"])
        return seen


class Retriever:
    """Retrieval over the code graph + vector index.

    `reranker` and `settings` are optional and default to the previous
    behaviour (dense-only, no reranking), so every existing construction site
    keeps working untouched.
    """

    def __init__(self, graph: GraphStore, vectors: VectorStore, embedder: EmbeddingModel,
                 repo_root_for: dict[str, str] | None = None,
                 reranker=None, settings=None):
        self.graph = graph
        self.vectors = vectors
        self.embedder = embedder
        self._roots = repo_root_for or {}
        self.reranker = reranker
        self.settings = settings

    def _opt(self, name: str, default):
        return getattr(self.settings, name, default) if self.settings else default

    @property
    def hybrid_enabled(self) -> bool:
        return bool(self._opt("retrieval_hybrid", True)) and \
            getattr(self.vectors, "supports_hybrid", False)

    def set_repo_root(self, repo_id: str, root: str) -> None:
        self._roots[repo_id] = root

    def dependents_of_file(self, repo_id: str, path: str, limit: int = 12) -> list[dict]:
        """Direct graph lookup of the code that DEPENDS ON a file: for every
        symbol declared in `path`, its in-repo callers (CALLS) plus subclasses/
        implementers/overriders. Returns snippet dicts (priority=2) ready to
        merge into a RetrievedContext.

        This is deterministic — it does not rely on vector search happening to
        surface the file. When you already know the file being edited (the
        generator always does), this is the reliable way to see who breaks if
        its interface changes; fuzzy retrieval finds the target file only ~half
        the time on a large repo, so its callers were mostly invisible before.
        """
        # symbols this file declares (the file node + everything DECLARED_IN it)
        owned: list[GraphNode] = []
        for fnode in self.graph.find_nodes(repo_id, path=path, limit=2000):
            if fnode.kind != NodeKind.FOLDER:
                owned.append(fnode)
        own_ids = {n.id for n in owned}

        # who points AT those symbols from OTHER files (the ones that can break)
        DEP_EDGES = [EdgeKind.CALLS, EdgeKind.EXTENDS, EdgeKind.IMPLEMENTS,
                     EdgeKind.OVERRIDES]
        dependents: dict[str, dict] = {}
        for sym in owned:
            for adj in self.graph.neighbors(sym.id, "in", DEP_EDGES, limit=50):
                dep = adj["node"]
                if (dep.id in own_ids or dep.id in dependents
                        or dep.kind in (NodeKind.MODULE_EXTERNAL, NodeKind.FOLDER)
                        or not dep.path or dep.path == path):
                    continue
                ctx = RetrievedContext(query="")
                self._add_snippet(ctx, repo_id, dep,
                                  f"{adj['edge_kind'].lower()}s {sym.name} (would break on change)",
                                  priority=2)
                if ctx.snippets:
                    dependents[dep.id] = ctx.snippets[0]
                if len(dependents) >= limit:
                    return list(dependents.values())
        return list(dependents.values())

    def retrieve(self, repo_id: str, query: str, k: int = 8, expand: bool = True) -> RetrievedContext:
        ctx = RetrievedContext(query=query)
        seen: set[str] = set()

        # 1. vector search — hybrid (dense + BM25, RRF-fused) when the backend
        # supports it. For code this matters even more than for prose: half of
        # what a developer types is a literal identifier, and dense retrieval
        # is precisely the wrong tool for an exact symbol lookup.
        qvec = self.embedder.embed_query([query])[0]
        for hit in self._vector_hits(repo_id, qvec, query, k):
            node = self.graph.get_node(hit.node_id)
            if node and node.id not in seen:
                seen.add(node.id)
                ctx.nodes.append(node)
                why = (f"{hit.matched} match {hit.score:.3f}"
                       if self.hybrid_enabled else f"vector match {hit.score:.2f}")
                self._add_snippet(ctx, repo_id, node, why)

        # 2. keyword search on identifier-ish tokens in the query
        for token in _identifiers(query)[:5]:
            for node in self.graph.find_nodes(repo_id, name=token, limit=3):
                if node.id not in seen and node.kind != NodeKind.FOLDER:
                    seen.add(node.id)
                    ctx.nodes.append(node)
                    self._add_snippet(ctx, repo_id, node, f"name match '{token}'")

        # 3. graph expansion: pull in callers/callees/superclasses of the top
        # hits. This is the graph's core value for change safety — the neighbors
        # of the code being touched (its callers especially) are what a text-only
        # search misses. Expansion snippets are marked priority=1 so they survive
        # the generator's tight token budget (see as_prompt).
        if expand:
            for node in list(ctx.nodes)[:5]:
                for adj in self.graph.neighbors(
                        node.id, direction="both",
                        edge_kinds=[EdgeKind.CALLS, EdgeKind.EXTENDS, EdgeKind.IMPLEMENTS,
                                    EdgeKind.OVERRIDES, EdgeKind.IMPORTS], limit=6):
                    nb = adj["node"]
                    if nb.id not in seen and nb.kind not in (NodeKind.MODULE_EXTERNAL,
                                                             NodeKind.FOLDER):
                        seen.add(nb.id)
                        ctx.nodes.append(nb)
                        # Callers of the edited code are the highest-value
                        # neighbor (they break silently), so rank them above
                        # callees/imports.
                        is_caller = (adj["direction"] == "in"
                                     and adj["edge_kind"] == EdgeKind.CALLS)
                        self._add_snippet(ctx, repo_id, nb,
                                          f"{adj['edge_kind'].lower()} of {node.name}",
                                          priority=2 if is_caller else 1)
        return ctx

    def _vector_hits(self, repo_id: str, qvec: list[float], query: str, k: int):
        """Top-k index hits: hybrid + optional rerank, else plain dense KNN.

        When a reranker is configured we deliberately over-fetch
        (`retrieval_candidates`) and let it choose the final k. Reranking a list
        that is already only k long cannot improve anything — the whole point is
        to judge candidates the cheap stage ranked *below* the cutoff.
        """
        if not self.hybrid_enabled:
            return self.vectors.query(repo_id, qvec, k=k)

        reranker = self.reranker
        if reranker is None or getattr(reranker, "name", "noop") == "noop":
            return self.vectors.hybrid_query(repo_id, qvec, query, k=k)

        depth = max(int(self._opt("retrieval_candidates", 50)), k)
        hits = self.vectors.hybrid_query(repo_id, qvec, query, k=depth)
        if len(hits) <= k:
            return hits
        from codeforge.vector.rerank import RerankCandidate
        by_id = {h.node_id: h for h in hits}
        cands = [RerankCandidate(id=h.node_id, text=h.text, retrieval_score=h.score)
                 for h in hits]
        out = []
        for res in reranker.rerank(query, cands, k=k):
            hit = by_id.get(res.id)
            if hit is None:
                continue
            hit.score = res.score
            out.append(hit)
        return out or hits[:k]

    def _add_snippet(self, ctx: RetrievedContext, repo_id: str, node: GraphNode, why: str,
                     priority: int = 0) -> None:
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
                             "node_id": node.id, "kind": node.kind, "name": node.name,
                             "priority": priority})


def _identifiers(query: str) -> list[str]:
    import re
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query)
    stop = {"the", "and", "for", "fix", "bug", "add", "with", "that", "this", "from",
            "into", "what", "how", "does", "ticket", "issue", "please", "should", "code"}
    return [t for t in tokens if t.lower() not in stop]
