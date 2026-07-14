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

from collections import Counter, defaultdict

from codeforge.graph.base import GraphStore
from codeforge.graph.schema import EdgeKind, NodeKind

# Edges that express a real code dependency (structure/containment excluded).
DEP_KINDS = {EdgeKind.CALLS, EdgeKind.IMPORTS, EdgeKind.EXTENDS,
             EdgeKind.IMPLEMENTS, EdgeKind.OVERRIDES, EdgeKind.REFERENCES,
             EdgeKind.READS, EdgeKind.WRITES}


def _package(path: str, depth: int) -> str:
    parts = path.split("/")
    if len(parts) <= 1:
        return "(root)"
    return "/".join(parts[: min(depth, len(parts) - 1)])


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

    # one pass over every edge in the repo
    matrix: Counter = Counter()          # (src_pkg, dst_pkg) -> deps
    file_fan_in: Counter = Counter()     # cross-file references into a file
    edges_seen = 0
    dep_edges = 0
    for kind, src_path, dst_path in graph.iter_edge_paths(repo_id):
        edges_seen += 1
        if kind not in DEP_KINDS or not src_path or not dst_path:
            continue        # structural edges and external endpoints
        dep_edges += 1
        if src_path != dst_path:
            file_fan_in[dst_path] += 1
            sp, dp = _package(src_path, depth), _package(dst_path, depth)
            if sp != dp:
                matrix[(sp, dp)] += 1

    cycles = _package_cycles(matrix)

    return {
        "repo_id": repo_id,
        "depth": depth,
        "coverage": {"files": len(files), "edges_scanned": edges_seen,
                     "dependency_edges": dep_edges},
        "packages": [
            {"package": p, "files": pkg_files[p], "loc": pkg_loc[p],
             "languages": dict(pkg_langs[p].most_common(3))}
            for p in sorted(pkg_files, key=lambda p: -pkg_loc[p])],
        "dependencies": [
            {"from": s, "to": d, "count": n}
            for (s, d), n in matrix.most_common()],
        "hotspots": [
            {"path": p, "fan_in": n, "loc": file_loc.get(p, 0)}
            for p, n in file_fan_in.most_common(15)],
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
    sections: list[str] = [
        f"# Repository architecture map (depth {m['depth']})\n"
        f"Coverage: ALL {cov['files']} indexed files · {cov['edges_scanned']} edges scanned "
        f"({cov['dependency_edges']} dependency edges aggregated)."]

    rows = [f"| {p['package']} | {p['files']} | {p['loc']:,} | "
            f"{', '.join(p['languages']) or '—'} |"
            for p in m["packages"][:20]]
    sections.append("## Packages (by size)\n| package | files | lines | languages |\n"
                    "|---|---|---|---|\n" + "\n".join(rows))

    if m["dependencies"]:
        deps = [f"- `{d['from']}` → `{d['to']}` ({d['count']} refs)"
                for d in m["dependencies"][:25]]
        sections.append("## Cross-package dependencies (strongest first)\n" + "\n".join(deps))

    if m["package_cycles"]:
        cyc = [f"- {' ↔ '.join(c)}" for c in m["package_cycles"]]
        sections.append("## Package cycles (mutual dependencies)\n" + "\n".join(cyc))
    else:
        sections.append("## Package cycles\nNone at this granularity.")

    if m["hotspots"]:
        hot = [f"- `{h['path']}` — fan-in {h['fan_in']}, {h['loc']} lines"
               for h in m["hotspots"][:10]]
        sections.append("## Hotspot files (most depended-on)\n" + "\n".join(hot))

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
