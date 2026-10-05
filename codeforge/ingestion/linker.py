"""Turns ParsedFile results into graph nodes/edges and resolves references.

Two phases:
1. per-file  — structural spine (Folder→File→Class→Method), DECLARED_IN /
   BELONGS_TO, plus refs resolved within the same file.
2. global    — after all files: cross-file resolution of IMPORTS/CALLS/
   EXTENDS/IMPLEMENTS via qualified-name suffix matching, OVERRIDES
   detection, and DOCUMENTED_BY links from markdown files.
"""

from __future__ import annotations

import posixpath

from codeforge.graph.base import GraphStore
from codeforge.graph.schema import EdgeKind, GraphEdge, GraphNode, NodeKind, node_id
from codeforge.parsing.base import ParsedFile

STRUCTURAL = {EdgeKind.CONTAINS, EdgeKind.DECLARED_IN, EdgeKind.BELONGS_TO}

# Languages whose symbols can reference each other. Resolution never crosses a
# family: a TypeScript call to `end(...)` must not land on a Python variable
# that happens to be called `end`, which plain suffix matching happily did.
_FAMILY = {"python": "py", "javascript": "js", "typescript": "js", "java": "jvm"}

#: How a JS/TS module specifier maps onto a file, in resolution order.
_JS_SUFFIXES = ("", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
                "/index.ts", "/index.tsx", "/index.js", "/index.jsx")

#: `resolve_qualified` caps its candidates at this many; a result that hits the
#: cap is ambiguous no matter how many survive filtering.
_CANDIDATE_CAP = 10


def _family(language: str) -> str:
    return _FAMILY.get(language or "", language or "")


class _Resolver:
    """Resolves one external placeholder *for one referencing node*.

    The placeholder is keyed only by the text of the reference, so the same
    `../api` (JS) or `.models` (Python) means a different file depending on who
    wrote it — resolution has to be per edge, not per placeholder. The rules,
    each of which closes a class of phantom dependency the old unique-suffix
    match produced:

    * never across language families;
    * a bare `import time` names a *module* — it resolves to a repo file whose
      module is `time`, or not at all (it used to resolve to any class
      attribute called `time`, making one unrelated file look imported by
      every module in the repo);
    * a bare call/extends target resolves only to a class, interface or
      function (a method or variable cannot be referenced unqualified);
    * `import pkg.mod` and relative imports (`from .x import y`, `../api`)
      resolve to the file they name;
    * a bare Java type name resolves to the referrer's own package first —
      same-package classes need no import, which is how most Java code (and
      nearly every unit test) refers to its neighbours.
    """

    def __init__(self, graph: GraphStore, repo_id: str):
        self.graph = graph
        self.repo_id = repo_id
        files = graph.find_nodes(repo_id, kind=NodeKind.FILE, limit=200000)
        self.by_path = {f.path: f for f in files}
        self.by_module: dict[str, GraphNode] = {}
        for f in files:
            module = (f.metadata or {}).get("module")
            if module:
                self.by_module.setdefault(module, f)
                if module.endswith(".__init__"):
                    self.by_module.setdefault(module[: -len(".__init__")], f)
        self._cache: dict[tuple, GraphNode | None] = {}

    def resolve(self, target: str, src: GraphNode, edge_kind: str) -> GraphNode | None:
        family = _family(src.language)
        if target.startswith(("./", "../")):
            return self._js_path(target, src.path)
        if family == "js" and edge_kind == EdgeKind.IMPORTS:
            return None                      # a package ('react'), not repo code
        if target.startswith("."):
            target = self._absolute_python(target, src)
            if not target:
                return None
        if edge_kind == EdgeKind.IMPORTS and target in self.by_module:
            return self.by_module[target]    # `import pkg.mod` → pkg/mod.py
        if family == "jvm" and edge_kind != EdgeKind.IMPORTS and target[:1].isupper():
            found = self._same_package(target, src)     # `Order`, `Order.total`
            if found is not None:
                return found
        if "." not in target:
            if edge_kind == EdgeKind.IMPORTS:
                return None                  # bare module name not in the repo
            kinds = (NodeKind.CLASS, NodeKind.INTERFACE, NodeKind.FUNCTION)
            return self._unique(target, kinds, family, top_level=True)
        kinds = (NodeKind.CLASS, NodeKind.INTERFACE, NodeKind.FUNCTION,
                 NodeKind.METHOD, NodeKind.FILE, NodeKind.VARIABLE)
        found = self._unique(target, kinds, family)
        if found is None and edge_kind != EdgeKind.IMPORTS:
            found = self._receiver_method(target, family)
        return found

    def _receiver_method(self, target: str, family: str) -> GraphNode | None:
        """`cart.total()` → `Cart.total` when a variable is named after its
        class — by far the most common way an instance method is called, and
        unresolvable by name matching alone (there is no type information).
        Only a *unique* method whose class name equals the receiver, ignoring
        case and underscores (`order_item` ↔ `OrderItem`), qualifies."""
        parts = target.split(".")
        if len(parts) != 2 or not parts[0] or parts[0] in ("self", "cls", "this"):
            return None
        receiver, method = parts[0].replace("_", "").lower(), parts[1]
        key = ("recv", receiver, method, family)
        if key not in self._cache:
            candidates = self.graph.resolve_qualified(self.repo_id, method,
                                                      kinds=[NodeKind.METHOD])
            matches = [c for c in candidates
                       if len(c.qualified_name.split(".")) >= 2
                       and c.qualified_name.split(".")[-2].replace("_", "").lower() == receiver
                       and (not family or not c.language or _family(c.language) == family)]
            capped = len(candidates) >= _CANDIDATE_CAP
            self._cache[key] = matches[0] if len(matches) == 1 and not capped else None
        return self._cache[key]

    def _unique(self, name: str, kinds: tuple, family: str,
                top_level: bool = False) -> GraphNode | None:
        key = (name, kinds, family, top_level)
        if key not in self._cache:
            candidates = self.graph.resolve_qualified(self.repo_id, name, kinds=list(kinds))
            capped = len(candidates) >= _CANDIDATE_CAP
            if family:
                candidates = [c for c in candidates
                              if not c.language or _family(c.language) == family]
            if top_level:
                # A bare reference can only name something importable: a
                # function nested inside another function is not, and was the
                # sole "match" for every unqualified call of the same name.
                candidates = [c for c in candidates if self._is_top_level(c)]
            self._cache[key] = candidates[0] if len(candidates) == 1 and not capped else None
        return self._cache[key]

    def _is_top_level(self, node: GraphNode) -> bool:
        module = self._module_of(node)
        if not module:
            return True                      # unknown layout: do not exclude
        parent = node.qualified_name.rsplit(".", 1)[0]
        if _family(node.language) == "jvm":
            # A Java file's module IS its primary type (`com.acme.Invoice`), so
            # a top-level type sits directly in the package, not in the module.
            return node.qualified_name == module or parent == module.rpartition(".")[0]
        return parent == module

    def _module_of(self, node: GraphNode) -> str:
        owner = self.by_path.get(node.path)
        return (owner.metadata or {}).get("module", "") if owner else ""

    def _same_package(self, name: str, src: GraphNode) -> GraphNode | None:
        """`Order` / `Order.total` written in package `com.acme.shop` →
        `com.acme.shop.Order[.total]`, matched exactly, so a same-named class
        in another package cannot win."""
        package = self._module_of(src).rpartition(".")[0]
        wanted = f"{package}.{name}" if package else name
        key = ("pkg", wanted)
        if key not in self._cache:
            candidates = self.graph.resolve_qualified(
                self.repo_id, wanted, kinds=[NodeKind.CLASS, NodeKind.INTERFACE,
                                             NodeKind.METHOD, NodeKind.VARIABLE])
            exact = [c for c in candidates if c.qualified_name == wanted
                     and _family(c.language) == "jvm"]
            self._cache[key] = exact[0] if len(exact) == 1 else None
        return self._cache[key]

    def _js_path(self, spec: str, src_path: str) -> GraphNode | None:
        joined = posixpath.normpath(posixpath.join(posixpath.dirname(src_path), spec))
        if joined.startswith(".."):
            return None
        for suffix in _JS_SUFFIXES:
            found = self.by_path.get(joined + suffix)
            if found is not None:
                return found
        return None

    def _absolute_python(self, target: str, src: GraphNode) -> str:
        """`.models.Payment` written in `payments/processor.py` →
        `payments.models.Payment`. Level 1 is the referencing module's own
        package; each further dot climbs one package."""
        level = len(target) - len(target.lstrip("."))
        rest = target.lstrip(".")
        owner = self.by_path.get(src.path)
        module = (owner.metadata or {}).get("module", "") if owner else ""
        parts = module.split(".") if module else []
        if not parts or level > len(parts):
            return ""
        base = parts[: len(parts) - level]
        return ".".join(base + ([rest] if rest else []))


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
            # Imports belong to the file. Checked first because a Java file's
            # primary type shares its module's name (`com.acme.Invoice`); every
            # other ref from that name (extends, calls) is the class's own.
            if ref.kind == EdgeKind.IMPORTS and ref.src_qualified == parsed.module_name:
                src_id = file_id
            else:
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
        resolver = _Resolver(self.graph, rid)
        for ext in externals:
            targets: set[str] = set()
            for adj in self.graph.neighbors(ext.id, direction="in", limit=1000):
                if adj["edge_kind"] in STRUCTURAL:
                    continue
                real = resolver.resolve(ext.qualified_name, adj["node"], adj["edge_kind"])
                if real is None or real.id == adj["node"].id:
                    continue
                self.graph.upsert_edges([GraphEdge(adj["node"].id, real.id, adj["edge_kind"], rid)])
                targets.add(real.id)
                resolved += 1
            # The placeholder → target link only when every referrer agreed:
            # a relative specifier can name different files for different
            # referrers, and then there is no single thing it "is".
            if len(targets) == 1:
                self.graph.upsert_edges([GraphEdge(ext.id, targets.pop(), EdgeKind.REFERENCES,
                                                   rid)])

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
