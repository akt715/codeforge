"""Whole-repo architecture digest computed from the code graph.

Retrieval shows an agent a handful of files; this walks EVERY indexed file and
EVERY edge and aggregates them to module granularity, so an architect-style
agent reasons from the actual shape of the codebase (package sizes, who
depends on whom, hotspots, cycles) and spends its bounded tool calls drilling
into what the map exposes — instead of judging a monorepo from whatever a
similarity search happened to surface.

Structural coverage is total (all files/symbols/edges in the index); function
bodies are NOT read here — that stays the job of targeted read_file calls.
The digest states its own coverage numbers so consumers can verify the claim.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from codeforge.graph.base import GraphStore
from codeforge.graph.schema import EdgeKind, NodeKind

# Edges that express a real code dependency (structure/containment excluded).
DEP_KINDS = {EdgeKind.CALLS, EdgeKind.IMPORTS, EdgeKind.EXTENDS,
             EdgeKind.IMPLEMENTS, EdgeKind.OVERRIDES, EdgeKind.REFERENCES,
             EdgeKind.READS, EdgeKind.WRITES}


# Maven/Gradle source roots (`src/main/java/`, `app/src/test/java/`, …): what
# follows is the package path. A plain depth cut would file every class in a
# Java repo under one "src/main" package.
_JVM_SOURCE_ROOT = re.compile(r"(?:^|/)src/[\w.-]+/(?:java|kotlin|scala|groovy)/")


def _package(path: str, depth: int) -> str:
    root = _JVM_SOURCE_ROOT.search(path)
    if root:
        # The Java package itself is the unit: same-package code needs no
        # import, cross-package code does — exactly the boundary the
        # import-corroboration rule in trust/impact.py relies on.
        dirs = path[root.end():].split("/")[:-1]
        return ".".join(dirs) or "(default package)"
    parts = path.split("/")
    if len(parts) <= 1:
        return "(root)"
    return "/".join(parts[: min(depth, len(parts) - 1)])


_TEST_SEGMENTS = {"test", "tests", "__tests__", "testing", "spec", "specs"}


# JUnit/TestNG naming (Surefire's and Failsafe's defaults): FooTest, FooTests,
# FooTestCase, TestFoo, FooIT. Case matters — `Testimonial.java` and
# `SPLIT.java` are not tests.
_JVM_TEST_FILE = re.compile(
    r"(?:\w+(?:Tests?|TestCase)|\w*[a-z0-9]IT|Test[A-Z]\w*)\.(?:java|kt)")


def _is_test(path: str) -> bool:
    parts = path.lower().split("/")
    return (any(p in _TEST_SEGMENTS for p in parts)
            or parts[-1].startswith("test_") or parts[-1].endswith("_test.py")
            or ".test." in parts[-1] or ".spec." in parts[-1]
            or bool(_JVM_TEST_FILE.fullmatch(path.rsplit("/", 1)[-1])))


def _pagerank(edges: Counter, damping: float = 0.85, iters: int = 30) -> dict[str, float]:
    """Plain power-iteration PageRank over a weighted digraph given as
    {(src, dst): weight}. Nodes are file paths; a few thousand nodes converge
    in well under a second — no dependency needed. Importance here beats raw
    fan-in because a file referenced by other IMPORTANT files ranks above one
    referenced the same number of times from leaves (Aider's repo-map result)."""
    out_w: dict[str, float] = defaultdict(float)
    incoming: dict[str, list[tuple[str, float]]] = defaultdict(list)
    nodes: set[str] = set()
    for (s, d), w in edges.items():
        out_w[s] += w
        incoming[d].append((s, w))
        nodes.add(s); nodes.add(d)
    if not nodes:
        return {}
    rank = {n: 1.0 / len(nodes) for n in nodes}
    base = (1.0 - damping) / len(nodes)
    for _ in range(iters):
        # mass of dangling nodes (no out-edges) is spread uniformly
        dangling = sum(r for n, r in rank.items() if out_w[n] == 0)
        spread = damping * dangling / len(nodes)
        rank = {n: base + spread + damping * sum(
                    rank[s] * w / out_w[s] for s, w in incoming.get(n, []))
                for n in nodes}
    return rank


def build_repo_map(graph: GraphStore, repo_id: str, depth: int = 2) -> dict:
    files = graph.find_nodes(repo_id, kind=NodeKind.FILE, limit=200000)

    pkg_files: dict[str, int] = Counter()
    pkg_loc: dict[str, int] = Counter()
    pkg_langs: dict[str, Counter] = defaultdict(Counter)
    file_loc: dict[str, int] = {}
    for f in files:
        pkg = _package(f.path, depth)
        pkg_files[pkg] += 1
        loc = int((f.metadata or {}).get("loc") or 0)
        pkg_loc[pkg] += loc
        file_loc[f.path] = loc
        if f.language:
            pkg_langs[pkg][f.language] += 1

    # Every edge in the repo, in two passes. Test code is aggregated
    # separately: `tests -> prod` reference counts dominate a mixed matrix
    # (they were the top rows on every real repo tried) and say nothing about
    # the production architecture an architect must judge.
    #
    # Cross-package corroboration: CALLS/EXTENDS/... edges are resolved by
    # qualified-name SUFFIX matching (GraphLinker.global_pass), so a bare
    # `.uuid` call can land on any same-named symbol anywhere in the repo —
    # on large repos this INVENTED cross-package dependencies (and cycles)
    # that grep could prove had zero real import behind them. IMPORTS edges
    # come from actual import statements, so a cross-package reference only
    # counts when at least one import exists between the two packages;
    # uncorroborated ones are dropped and reported in `coverage`.
    matrix: Counter = Counter()          # prod (src_pkg, dst_pkg) -> deps
    test_matrix: Counter = Counter()     # edges whose source is test code
    file_graph: Counter = Counter()      # prod file -> prod file, for PageRank
    file_fan_in: Counter = Counter()
    edges_seen = 0
    dep_edges = 0
    phantom_dropped = 0
    buffered: list[tuple[str, str, str, str, str]] = []
    import_pairs: set[tuple[str, str]] = set()
    for kind, src_path, dst_path in graph.iter_edge_paths(repo_id):
        edges_seen += 1
        if kind not in DEP_KINDS or not src_path or not dst_path:
            continue        # structural edges and external endpoints
        dep_edges += 1
        if src_path == dst_path:
            continue
        sp, dp = _package(src_path, depth), _package(dst_path, depth)
        if kind == EdgeKind.IMPORTS and sp != dp:
            import_pairs.add((sp, dp))
        buffered.append((kind, src_path, dst_path, sp, dp))

    for kind, src_path, dst_path, sp, dp in buffered:
        if _is_test(src_path) or _is_test(dst_path):
            if sp != dp:
                test_matrix[(sp, dp)] += 1
            continue
        if sp != dp and kind != EdgeKind.IMPORTS \
                and (sp, dp) not in import_pairs:
            phantom_dropped += 1        # name collision, not a dependency
            continue
        file_fan_in[dst_path] += 1
        file_graph[(src_path, dst_path)] += 1
        if sp != dp:
            matrix[(sp, dp)] += 1

    cycles = _package_cycles(matrix)
    rank = _pagerank(file_graph)
    top_files = sorted(rank, key=lambda p: -rank[p])[:15]

    # API surface of the most important files: top declared symbols with real
    # signatures, so the agent sees interfaces without spending read_file calls
    api: dict[str, list[str]] = {}
    for p in top_files[:6]:
        syms = [n for n in graph.find_nodes(repo_id, path=p, limit=60)
                if n.kind in (NodeKind.CLASS, NodeKind.INTERFACE,
                              NodeKind.FUNCTION, NodeKind.METHOD)]
        syms.sort(key=lambda n: (n.kind not in (NodeKind.CLASS, NodeKind.INTERFACE),
                                 n.start_line or 0))
        api[p] = [(s.signature or s.qualified_name)[:120] for s in syms[:4]]

    return {
        "repo_id": repo_id,
        "depth": depth,
        "coverage": {"files": len(files), "edges_scanned": edges_seen,
                     "dependency_edges": dep_edges,
                     "uncorroborated_dropped": phantom_dropped},
        "packages": [
            {"package": p, "files": pkg_files[p], "loc": pkg_loc[p],
             "languages": dict(pkg_langs[p].most_common(3)),
             "test": _is_test(p + "/")}
            for p in sorted(pkg_files, key=lambda p: -pkg_loc[p])],
        "dependencies": [
            {"from": s, "to": d, "count": n}
            for (s, d), n in matrix.most_common()],
        "test_dependencies": [
            {"from": s, "to": d, "count": n}
            for (s, d), n in test_matrix.most_common(8)],
        "hotspots": [
            {"path": p, "pagerank": round(rank[p], 5),
             "fan_in": file_fan_in.get(p, 0), "loc": file_loc.get(p, 0),
             "api": api.get(p, [])}
            for p in top_files],
        "largest_files": [
            {"path": p, "loc": n}
            for p, n in sorted(file_loc.items(), key=lambda kv: -kv[1])[:10]],
        "package_cycles": cycles,
    }


def _package_cycles(matrix: Counter) -> list[list[str]]:
    """Strongly-connected components (size > 1) of the package digraph —
    mutual dependency clusters an architect flags first. Iterative Tarjan;
    package counts are tens, not thousands."""
    adj: dict[str, list[str]] = defaultdict(list)
    for (s, d) in matrix:
        adj[s].append(d)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    sccs: list[list[str]] = []
    counter = [0]

    def strongconnect(root: str) -> None:
        work = [(root, iter(adj[root]))]
        index[root] = low[root] = counter[0]; counter[0] += 1
        stack.append(root); on_stack.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]; counter[0] += 1
                    stack.append(w); on_stack.add(w)
                    work.append((w, iter(adj[w])))
                    advanced = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop(); on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    sccs.append(sorted(comp))

    for node in list(adj):
        if node not in index:
            strongconnect(node)
    return sccs


def render_repo_map(m: dict, max_chars: int = 7000) -> str:
    """Compact markdown for prompts. Sections are emitted in importance order
    and the tail sections are dropped first if the budget bites."""
    cov = m["coverage"]
    dropped = cov.get("uncorroborated_dropped", 0)
    sections: list[str] = [
        f"# Repository architecture map (depth {m['depth']})\n"
        f"Coverage: ALL {cov['files']} indexed files · {cov['edges_scanned']} edges scanned "
        f"({cov['dependency_edges']} dependency edges aggregated"
        + (f"; {dropped} name-collision refs dropped — no import between the "
           f"packages backs them" if dropped else "")
        + ")."]

    rows = [f"| {p['package']} | {p['files']} | {p['loc']:,} | "
            f"{', '.join(p['languages']) or '—'} |"
            for p in m["packages"][:20]]
    sections.append("## Packages (by size)\n| package | files | lines | languages |\n"
                    "|---|---|---|---|\n" + "\n".join(rows))

    if m["dependencies"]:
        deps = [f"- `{d['from']}` → `{d['to']}` ({d['count']} refs)"
                for d in m["dependencies"][:25]]
        sections.append("## Cross-package dependencies (production code, strongest first)\n"
                        + "\n".join(deps))

    if m["package_cycles"]:
        cyc = [f"- {' ↔ '.join(c)}" for c in m["package_cycles"]]
        sections.append("## Package cycles (mutual dependencies)\n" + "\n".join(cyc))
    else:
        sections.append("## Package cycles\nNone at this granularity.")

    if m["hotspots"]:
        hot = []
        for h in m["hotspots"][:10]:
            hot.append(f"- `{h['path']}` — importance {h['pagerank']}, "
                       f"fan-in {h['fan_in']}, {h['loc']} lines")
            hot.extend(f"    - `{sig}`" for sig in h.get("api", [])[:4])
        sections.append("## Hotspot files (PageRank over the production "
                        "dependency graph) with key APIs\n" + "\n".join(hot))

    if m.get("test_dependencies"):
        td = [f"- `{d['from']}` → `{d['to']}` ({d['count']} refs)"
              for d in m["test_dependencies"][:5]]
        sections.append("## Test coupling (excluded from the matrix above)\n"
                        + "\n".join(td))

    if m["largest_files"]:
        big = [f"- `{f['path']}` — {f['loc']} lines" for f in m["largest_files"][:6]]
        sections.append("## Largest files\n" + "\n".join(big))

    out: list[str] = []
    total = 0
    for s in sections:
        if total + len(s) > max_chars and out:
            break
        out.append(s)
        total += len(s)
    return "\n\n".join(out)
