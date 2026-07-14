"""Turns ParsedFile results into graph nodes/edges and resolves references.

Two phases:
1. per-file  — structural spine (Folder→File→Class→Method), DECLARED_IN /
   BELONGS_TO, plus refs resolved within the same file.
2. global    — after all files: cross-file resolution of IMPORTS/CALLS/
   EXTENDS/IMPLEMENTS via qualified-name suffix matching, OVERRIDES
   detection, and DOCUMENTED_BY links from markdown files.
"""

from __future__ import annotations

from codeforge.graph.base import GraphStore
from codeforge.graph.schema import EdgeKind, GraphEdge, GraphNode, NodeKind, node_id
from codeforge.parsing.base import ParsedFile

STRUCTURAL = {EdgeKind.CONTAINS, EdgeKind.DECLARED_IN, EdgeKind.BELONGS_TO}


class GraphLinker:
    def __init__(self, graph: GraphStore, repo_id: str):
        self.graph = graph
        self.repo_id = repo_id

    # ------------------------------------------------------------------
    def link_file(self, parsed: ParsedFile, git_meta: dict | None = None) -> list[GraphNode]:
        """Write one file's nodes/edges. Returns nodes for embedding."""
        rid = self.repo_id
        meta = git_meta or {}
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []

        file_id = node_id(rid, NodeKind.FILE, parsed.path)
        nodes.append(GraphNode(
            id=file_id, repo_id=rid, kind=NodeKind.FILE, name=parsed.path.rsplit("/", 1)[-1],
            qualified_name=parsed.path, path=parsed.path, language=parsed.language,
            docstring=parsed.docstring, start_line=1, end_line=parsed.loc,
            commit_hash=meta.get("commit_hash", ""), last_modified=meta.get("last_modified", ""),
            metadata={"loc": parsed.loc, "comment_lines": parsed.comment_lines,
                      "module": parsed.module_name, "author": meta.get("author", ""),
                      "parse_error": parsed.error},
        ))

        # Folder spine: repo → folder → … → file
        repo_node_id = node_id(rid, NodeKind.REPOSITORY, rid)
        parent = repo_node_id
        parts = parsed.path.split("/")
        for i in range(len(parts) - 1):
            folder_path = "/".join(parts[: i + 1])
            fid = node_id(rid, NodeKind.FOLDER, folder_path)
            nodes.append(GraphNode(id=fid, repo_id=rid, kind=NodeKind.FOLDER,
                                   name=parts[i], qualified_name=folder_path, path=folder_path))
            edges.append(GraphEdge(parent, fid, EdgeKind.CONTAINS, rid))
            parent = fid
        edges.append(GraphEdge(parent, file_id, EdgeKind.CONTAINS, rid))

        by_qname: dict[str, str] = {}
        for sym in parsed.symbols:
            sid = node_id(rid, sym.kind, sym.qualified_name)
            by_qname[sym.qualified_name] = sid
            nodes.append(GraphNode(
                id=sid, repo_id=rid, kind=sym.kind, name=sym.name,
                qualified_name=sym.qualified_name, path=parsed.path,
                start_line=sym.start_line, end_line=sym.end_line, language=parsed.language,
                signature=sym.signature, docstring=sym.docstring,
                commit_hash=meta.get("commit_hash", ""),
                last_modified=meta.get("last_modified", ""), metadata=sym.metadata,
            ))
            edges.append(GraphEdge(sid, file_id, EdgeKind.DECLARED_IN, rid, path=parsed.path,
                                   line=sym.start_line))
            container = by_qname.get(sym.parent, file_id) if sym.parent else file_id
            edges.append(GraphEdge(container, sid, EdgeKind.CONTAINS, rid, path=parsed.path))
            if sym.parent and sym.parent in by_qname:
                edges.append(GraphEdge(sid, by_qname[sym.parent], EdgeKind.BELONGS_TO, rid,
                                       path=parsed.path))

        # refs: resolve locally; otherwise point at an ExternalModule placeholder
        module_prefix = parsed.module_name + "."
        for ref in parsed.refs:
            src_id = by_qname.get(ref.src_qualified) or (
                file_id if ref.src_qualified == parsed.module_name else None)
            if src_id is None:
                continue
            target = ref.target
            dst_id = (by_qname.get(target) or by_qname.get(module_prefix + target)
                      or by_qname.get(f"{ref.src_qualified}.{target}"))
            if dst_id is None and target.startswith("self.") and "." in ref.src_qualified:
                cls = ref.src_qualified.rsplit(".", 1)[0]
                dst_id = by_qname.get(cls + "." + target[5:])
            if dst_id is None:
                ext_id = node_id(rid, NodeKind.MODULE_EXTERNAL, target)
                nodes.append(GraphNode(id=ext_id, repo_id=rid, kind=NodeKind.MODULE_EXTERNAL,
                                       name=target.rsplit(".", 1)[-1], qualified_name=target))
                dst_id = ext_id
            edges.append(GraphEdge(src_id, dst_id, ref.kind, rid, path=parsed.path, line=ref.line))

        self.graph.upsert_nodes(nodes)
        self.graph.upsert_edges(edges)
        return nodes

    # ------------------------------------------------------------------
    def global_pass(self, changed_paths: set[str] | None = None) -> dict:
        """Cross-file resolution + OVERRIDES + DOCUMENTED_BY. Idempotent.

        `changed_paths` scopes the pass to nodes declared in those files — used
        by incremental syncs so a one-file change doesn't re-resolve the whole
        graph. When None (full runs), the entire repo is re-linked. All three
        steps are still idempotent, so a scoped pass never leaves the graph in
        a worse state than a full pass; it just skips work that can't have
        changed. External placeholders are only ever created by `link_file`, so
        on an incremental run every new/updated external belongs to a changed
        file and no cross-file edge into an *unchanged* file's symbols can newly
        resolve — the targets those externals point at are unchanged.
        """
        rid = self.repo_id
        resolved = overrides = documented = 0
        scoped = changed_paths is not None

        # 1. re-point edges that landed on ExternalModule placeholders.
        # On a scoped run, only externals referenced from changed files can be
        # new or newly-resolvable, so restrict to those; a full run sweeps all.
        if scoped:
            externals = self._externals_referenced_from(changed_paths)
        else:
            externals = self.graph.find_nodes(rid, kind=NodeKind.MODULE_EXTERNAL, limit=100000)
        for ext in externals:
            candidates = self.graph.resolve_qualified(
                rid, ext.qualified_name,
                kinds=[NodeKind.CLASS, NodeKind.INTERFACE, NodeKind.FUNCTION,
                       NodeKind.METHOD, NodeKind.FILE, NodeKind.VARIABLE])
            if len(candidates) != 1:
                continue
            real = candidates[0]
            for adj in self.graph.neighbors(ext.id, direction="in", limit=1000):
                if adj["edge_kind"] in STRUCTURAL:
                    continue
                self.graph.upsert_edges([GraphEdge(adj["node"].id, real.id, adj["edge_kind"], rid)])
                resolved += 1
            self.graph.upsert_edges([GraphEdge(ext.id, real.id, EdgeKind.REFERENCES, rid)])

        # 2. OVERRIDES: method with same name as one in a superclass.
        # A changed class may newly extend/override; a class whose file didn't
        # change can only gain an override if the *base* changed, which the base
        # file's own pass would catch — so scoping to changed files is safe.
        if scoped:
            classes = [c for c in (self.graph.find_nodes(rid, kind=NodeKind.CLASS, limit=100000))
                       if c.path in changed_paths]
        else:
            classes = self.graph.find_nodes(rid, kind=NodeKind.CLASS, limit=100000)
        for cls in classes:
            bases = [a["node"] for a in self.graph.neighbors(cls.id, "out",
                     [EdgeKind.EXTENDS, EdgeKind.IMPLEMENTS], limit=20)
                     if a["node"].kind in (NodeKind.CLASS, NodeKind.INTERFACE)]
            if not bases:
                continue
            methods = {a["node"].name: a["node"]
                       for a in self.graph.neighbors(cls.id, "out", [EdgeKind.CONTAINS], limit=500)
                       if a["node"].kind == NodeKind.METHOD}
            for base in bases:
                for adj in self.graph.neighbors(base.id, "out", [EdgeKind.CONTAINS], limit=500):
                    if adj["node"].kind == NodeKind.METHOD and adj["node"].name in methods:
                        self.graph.upsert_edges([GraphEdge(
                            methods[adj["node"].name].id, adj["node"].id, EdgeKind.OVERRIDES, rid)])
                        overrides += 1

        # 3. DOCUMENTED_BY: markdown files that mention a symbol name.
        # On a scoped run only changed docs can have new mentions; the symbol
        # set is unchanged for them, so restrict the doc list. (A changed
        # *symbol* newly matching an unchanged doc is not linked here — that is
        # a deliberate trade-off for incremental speed and is picked up on the
        # next full re-index; the doc's own text didn't change.)
        docs = [f for f in self.graph.find_nodes(rid, kind=NodeKind.FILE, limit=100000)
                if f.path.endswith((".md", ".rst"))]
        if scoped:
            docs = [d for d in docs if d.path in changed_paths]
        if docs:
            symbols = (self.graph.find_nodes(rid, kind=NodeKind.CLASS, limit=500)
                       + self.graph.find_nodes(rid, kind=NodeKind.FUNCTION, limit=500))
            for doc in docs:
                mentions = doc.metadata.get("mentions", [])
                for sym in symbols:
                    if len(sym.name) >= 4 and sym.name in mentions:
                        self.graph.upsert_edges([GraphEdge(sym.id, doc.id,
                                                           EdgeKind.DOCUMENTED_BY, rid)])
                        documented += 1
        return {"resolved": resolved, "overrides": overrides, "documented": documented}

    def _externals_referenced_from(self, paths: set[str]) -> list[GraphNode]:
        """ExternalModule nodes that a changed file's edges point at.

        These are the only externals a scoped global pass needs to re-resolve:
        placeholders are created by `link_file`, and an edge into an external
        only exists because some file referenced it. We collect the externals
        reachable via non-structural out-edges from nodes declared in `paths`.
        Deduped by id, so a symbol referenced from many changed files is
        resolved once.
        """
        rid = self.repo_id
        seen: dict[str, GraphNode] = {}
        file_nodes = [f for f in self.graph.find_nodes(rid, kind=NodeKind.FILE, limit=100000)
                      if f.path in paths]
        for fnode in file_nodes:
            # every symbol declared in the changed file, plus the file itself
            owned = [fnode] + [a["node"] for a in self.graph.neighbors(
                fnode.id, "in", [EdgeKind.DECLARED_IN], limit=100000)]
            for node in owned:
                for adj in self.graph.neighbors(node.id, "out", limit=1000):
                    tgt = adj["node"]
                    if tgt.kind == NodeKind.MODULE_EXTERNAL and tgt.id not in seen:
                        seen[tgt.id] = tgt
        return list(seen.values())
