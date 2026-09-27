"""Blast radius: what a change can break, read off the persistent code graph.

At an approval gate a human is asked "should this change go ahead?" and is
usually shown only the change itself. What they actually need to know is its
*reach*: which files depend on the ones being touched, how far that ripples,
whether any test would notice, how central the touched code is, how often it
has been changing lately, and who knows it. CodeForge already holds a code
graph of the whole repository, so all of that is a graph walk away — no model
call, no re-reading the repo, milliseconds once the file graph is warm.

The file graph is built once per repository and cached until the repository is
re-indexed. It uses the same dependency edges and the same *corroboration* rule
as the architecture map (`graph/repomap.py`): a cross-package CALLS/READS/...
edge only counts when at least one real IMPORT exists between the two packages,
because name-matched references invent dependencies that do not exist.

Everything here degrades rather than fails: no git → no churn/owners; a file
the graph has never seen (a new file) → no dependents, which is the truth.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from codeforge.graph.base import GraphStore
from codeforge.graph.repomap import DEP_KINDS, _is_test, _package, _pagerank
from codeforge.graph.schema import EdgeKind, NodeKind
from codeforge.trust.diffs import FileChange, parse_diff

log = logging.getLogger("codeforge.trust.impact")

#: How long a cached file graph may be served before it is rebuilt even
#: without an index event (a safety net; re-index events invalidate at once).
GRAPH_TTL_S = 900
#: Churn window.
CHURN_DAYS = 180
#: Symbol kinds whose callers are worth listing.
_SYMBOL_KINDS = {NodeKind.CLASS, NodeKind.INTERFACE, NodeKind.FUNCTION, NodeKind.METHOD}
_CALLER_KINDS = [EdgeKind.CALLS, EdgeKind.REFERENCES, EdgeKind.EXTENDS,
                 EdgeKind.IMPLEMENTS, EdgeKind.OVERRIDES, EdgeKind.IMPORTS]


@dataclass
class FileGraph:
    """File-level dependency graph of one repository. `deps[a]` holds the files
    `a` depends on; `rdeps[b]` the files that depend on `b`."""

    repo_id: str
    files: dict[str, dict] = field(default_factory=dict)
    deps: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    rdeps: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    rank_pct: dict[str, float] = field(default_factory=dict)
    churn: dict[str, int] = field(default_factory=dict)
    authors: dict[str, Counter] = field(default_factory=dict)
    edges_scanned: int = 0
    uncorroborated_dropped: int = 0
    git: bool = False
    built_at: float = 0.0

    @property
    def prod_files(self) -> int:
        return sum(1 for p in self.files if not _is_test(p))


def build_file_graph(graph: GraphStore, repo_id: str, repo_root: str = "",
                     depth: int = 2) -> FileGraph:
    fg = FileGraph(repo_id=repo_id, built_at=time.time())
    for f in graph.find_nodes(repo_id, kind=NodeKind.FILE, limit=200000):
        fg.files[f.path] = {"loc": int((f.metadata or {}).get("loc") or 0),
                            "language": f.language}

    buffered: list[tuple[str, str, str, str, str]] = []
    import_pairs: set[tuple[str, str]] = set()
    for kind, src, dst in graph.iter_edge_paths(repo_id):
        fg.edges_scanned += 1
        if kind not in DEP_KINDS or not src or not dst or src == dst:
            continue
        if src not in fg.files or dst not in fg.files:
            continue                           # externals / docs / folders
        sp, dp = _package(src, depth), _package(dst, depth)
        if kind == EdgeKind.IMPORTS and sp != dp:
            import_pairs.add((sp, dp))
        buffered.append((kind, src, dst, sp, dp))

    weights: Counter = Counter()
    for kind, src, dst, sp, dp in buffered:
        if sp != dp and kind != EdgeKind.IMPORTS and (sp, dp) not in import_pairs \
                and not (_is_test(src) or _is_test(dst)):
            fg.uncorroborated_dropped += 1
            continue
        fg.deps[src].add(dst)
        fg.rdeps[dst].add(src)
        if not (_is_test(src) or _is_test(dst)):
            weights[(src, dst)] += 1

    rank = _pagerank(weights)
    ordered = sorted(rank, key=lambda p: rank[p])
    n = len(ordered)
    for i, path in enumerate(ordered):
        fg.rank_pct[path] = round(100.0 * (i + 1) / n, 1) if n else 0.0

    if repo_root:
        _load_churn(fg, Path(repo_root))
    return fg


def _load_churn(fg: FileGraph, root: Path) -> None:
    """Commits and authors per file over the churn window, from one `git log`."""
    from codeforge.ingestion.gitops import is_git_repo, run_git
    if not is_git_repo(root):
        return
    try:
        out = run_git(root, "log", f"--since={CHURN_DAYS}.days", "--no-merges",
                      "--max-count=5000", "--format=\x1e%aN", "--name-only",
                      "--no-renames",   # rename detection was 99% of the cost
                      check=False, timeout=30)
    except Exception:                                   # noqa: BLE001
        log.debug("churn unavailable for %s", root, exc_info=True)
        return
    fg.git = True
    churn: Counter = Counter()
    authors: dict[str, Counter] = defaultdict(Counter)
    for record in out.split("\x1e"):
        lines = [ln for ln in record.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        author, paths = lines[0].strip(), lines[1:]
        for p in paths:
            p = p.strip()
            churn[p] += 1
            authors[p][author] += 1
    fg.churn = dict(churn)
    fg.authors = dict(authors)


def _reverse_bfs(fg: FileGraph, starts: list[str],
                 cap: int) -> tuple[dict[str, int], dict[str, str]]:
    """Files that (transitively) depend on `starts`, with hop counts."""
    depth: dict[str, int] = {p: 0 for p in starts}
    via: dict[str, str] = {}
    queue = deque(starts)
    while queue:
        cur = queue.popleft()
        if depth[cur] >= cap:
            continue
        for dependent in fg.rdeps.get(cur, ()):
            if dependent not in depth:
                depth[dependent] = depth[cur] + 1
                via[dependent] = cur
                queue.append(dependent)
    return depth, via


def _scale(value: float, saturate: float) -> float:
    """0..1, logarithmic, reaching 1 at `saturate`."""
    if value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(saturate))


class ImpactAnalyzer:
    """Computes blast radius for a set of paths or a diff. Thread-safe; caches
    one file graph per repository."""

    def __init__(self, graph: GraphStore, get_repo, bus=None, max_depth: int = 4):
        self.graph = graph
        self.get_repo = get_repo
        self.max_depth = max_depth
        self._cache: dict[str, FileGraph] = {}
        self._lock = threading.Lock()
        if bus is not None:
            for topic in ("pipeline.completed", "pipeline.truncated"):
                bus.subscribe(topic, lambda e: self.invalidate(e.get("repo_id", "")))

    def invalidate(self, repo_id: str = "") -> None:
        with self._lock:
            if repo_id:
                self._cache.pop(repo_id, None)
            else:
                self._cache.clear()

    def file_graph(self, repo_id: str) -> FileGraph:
        with self._lock:
            cached = self._cache.get(repo_id)
            if cached and time.time() - cached.built_at < GRAPH_TTL_S:
                return cached
        try:
            root = self.get_repo(repo_id).get("local_path", "")
        except Exception:                               # noqa: BLE001
            root = ""
        fg = build_file_graph(self.graph, repo_id, root)
        with self._lock:
            self._cache[repo_id] = fg
        return fg

    # ------------------------------------------------------------------
    def for_diff(self, repo_id: str, diff_text: str, max_depth: int | None = None) -> dict:
        changes = parse_diff(diff_text)
        return self.analyze(repo_id, changes=changes, max_depth=max_depth)

    def for_paths(self, repo_id: str, paths: list[str], max_depth: int | None = None) -> dict:
        cleaned = [p.strip() for p in paths if p and p.strip()]
        changes = [FileChange(path=p[2:] if p.startswith("./") else p) for p in cleaned]
        return self.analyze(repo_id, changes=changes, max_depth=max_depth)

    def analyze(self, repo_id: str, changes: list[FileChange],
                max_depth: int | None = None) -> dict:
        started = time.perf_counter()
        depth_cap = max(1, min(int(max_depth or self.max_depth), 8))
        fg = self.file_graph(repo_id)
        changed_paths = [c.path for c in changes]
        changed_set = set(changed_paths)

        # One reverse BFS from all changed files at once gives the rings
        # (depth = hops to the nearest changed file, `via` = the file that
        # hop came through); one per changed file gives its own reach, so a
        # file reachable from two changes is counted for both.
        depth, via = _reverse_bfs(fg, changed_paths, depth_cap)
        dependents = [p for p in depth if p not in changed_set]
        prod_dependents = [p for p in dependents if not _is_test(p)]
        tests = [p for p in dependents if _is_test(p)]

        per_file: list[dict] = []
        for change in changes:
            path = change.path
            in_graph = path in fg.files
            own, _ = _reverse_bfs(fg, [path], depth_cap)
            reach = [p for p in own if p != path and p not in changed_set
                     and not _is_test(p)]
            direct = [p for p in fg.rdeps.get(path, ()) if p not in changed_set
                      and not _is_test(p)]
            covering = sorted(p for p in own if _is_test(p) and p != path)
            authors = fg.authors.get(path, Counter())
            per_file.append({
                "path": path, "status": change.status if change.added or change.deleted
                else ("new" if not in_graph else "modified"),
                "in_graph": in_graph, "is_test": _is_test(path),
                "loc": fg.files.get(path, {}).get("loc", 0),
                "added": change.added, "deleted": change.deleted,
                "direct_dependents": len(direct),
                "transitive_dependents": len(reach),
                "tests": covering[:25], "test_count": len(covering),
                "centrality_pct": fg.rank_pct.get(path, 0.0),
                "churn_commits": fg.churn.get(path, 0),
                "authors": [{"name": a, "commits": n} for a, n in authors.most_common(3)],
                "symbols": self._changed_symbols(repo_id, change, changed_set),
            })

        risk = self._risk(per_file, prod_dependents, fg)
        owners: Counter = Counter()
        for f in per_file:
            for a in f["authors"]:
                owners[a["name"]] += a["commits"]

        ring = sorted(dependents, key=lambda p: (depth[p], _is_test(p), p))
        return {
            "repo_id": repo_id,
            "computed_at": time.time(),
            "max_depth": depth_cap,
            "changed": per_file,
            "dependents": [{"path": p, "depth": depth[p], "via": via.get(p, ""),
                            "is_test": _is_test(p),
                            "centrality_pct": fg.rank_pct.get(p, 0.0)}
                           for p in ring[:200]],
            "tests": [{"path": p, "depth": depth[p]} for p in sorted(tests,
                                                                     key=lambda p: depth[p])],
            "untested": [f["path"] for f in per_file
                         if f["in_graph"] and not f["is_test"] and f["test_count"] == 0],
            "suggested_reviewers": [{"name": n, "commits": c} for n, c in owners.most_common(4)],
            "risk": risk,
            "totals": {"changed": len(per_file), "direct": len({
                p for f in per_file for p in fg.rdeps.get(f["path"], ())
                if p not in changed_set and not _is_test(p)}),
                "transitive": len(prod_dependents), "tests": len(tests),
                "files_in_repo": fg.prod_files},
            "coverage": {"files_indexed": len(fg.files), "edges_scanned": fg.edges_scanned,
                         "uncorroborated_dropped": fg.uncorroborated_dropped,
                         "git_history": fg.git,
                         "graph_age_s": round(time.time() - fg.built_at, 1)},
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    # ------------------------------------------------------------------
    def _changed_symbols(self, repo_id: str, change: FileChange,
                         changed_set: set[str]) -> list[dict]:
        """Functions/classes whose lines the change touches, with the files
        that call them. Only possible when line numbers are known (a diff),
        and only for code the graph has indexed (not a brand-new file)."""
        if not change.old_lines or change.status == "added":
            return []
        ranges = change.old_ranges()
        out: list[dict] = []
        try:
            nodes = self.graph.find_nodes(repo_id, path=change.path, limit=2000)
        except Exception:                               # noqa: BLE001
            return []
        touched = [n for n in nodes if n.kind in _SYMBOL_KINDS and n.start_line
                   and any(a <= (n.end_line or n.start_line) and b >= n.start_line
                           for a, b in ranges)]
        # innermost first: a method edit should name the method, not only its class
        touched.sort(key=lambda n: ((n.end_line or n.start_line) - n.start_line))
        seen: set[str] = set()
        for node in touched[:12]:
            callers: set[str] = set()
            try:
                for adj in self.graph.neighbors(node.id, direction="in",
                                                edge_kinds=_CALLER_KINDS, limit=300):
                    caller = adj["node"]
                    if caller.path and caller.path != change.path:
                        callers.add(caller.path)
            except Exception:                           # noqa: BLE001
                pass
            if node.qualified_name in seen:
                continue
            seen.add(node.qualified_name)
            out.append({"name": node.name, "qualified_name": node.qualified_name,
                        "kind": node.kind, "line": node.start_line,
                        "caller_files": sorted(callers)[:12],
                        "caller_count": len(callers),
                        "external_callers": len([c for c in callers
                                                 if c not in changed_set])})
        return out

    @staticmethod
    def _risk(per_file: list[dict], prod_dependents: list[str], fg: FileGraph) -> dict:
        prod = [f for f in per_file if not f["is_test"]]
        if not prod:
            return {"score": 5, "level": "low", "factors": {},
                    "reasons": ["Only test files change — nothing in production depends "
                                "on them."]}
        reach = len(prod_dependents)
        central = max((f["centrality_pct"] for f in prod), default=0.0) / 100.0
        # Every indexed production file no test reaches is reported; the score
        # weighs only the ones that matter (something depends on them, or they
        # are more than a trivial module).
        untested = [f for f in prod if f["in_graph"] and f["test_count"] == 0]
        exposed = [f for f in prod if f["in_graph"] and (f["transitive_dependents"] > 0
                                                         or f["loc"] > 40)]
        gap = (len([f for f in exposed if f["test_count"] == 0]) / len(exposed)
               if exposed else 0.0)
        churn = max((f["churn_commits"] for f in prod), default=0)
        lines = sum(f["added"] + f["deleted"] for f in per_file)
        api_callers = max((s["external_callers"] for f in prod for s in f["symbols"]),
                          default=0)

        factors = {
            "reach": round(_scale(reach, 60), 3),
            "centrality": round(central if reach or central > 0.5 else central * 0.5, 3),
            "test_gap": round(gap, 3),
            "churn": round(_scale(churn, 30), 3),
            "size": round(_scale(lines, 400), 3),
            "api": round(_scale(api_callers, 12), 3),
        }
        weights = {"reach": 0.30, "centrality": 0.20, "test_gap": 0.20,
                   "churn": 0.10, "size": 0.10, "api": 0.10}
        score = round(100 * sum(factors[k] * w for k, w in weights.items()))
        level = "high" if score >= 60 else "medium" if score >= 30 else "low"

        reasons: list[str] = []
        top_central = max(prod, key=lambda f: f["centrality_pct"])
        if top_central["centrality_pct"] >= 80 and top_central["in_graph"]:
            reasons.append(
                f"`{top_central['path']}` is more central than "
                f"{top_central['centrality_pct']:.0f}% of files in the repository "
                f"({top_central['direct_dependents']} depend on it directly).")
        if reach:
            reasons.append(f"The change reaches {reach} production file"
                           f"{'s' if reach != 1 else ''} within the dependency graph.")
        for f in untested[:3]:
            reasons.append(f"No test reaches `{f['path']}` — the suite would not notice "
                           f"a regression there.")
        hot = [f for f in prod if f["churn_commits"] >= 8]
        for f in hot[:2]:
            reasons.append(f"`{f['path']}` changed in {f['churn_commits']} commits over the "
                           f"last {CHURN_DAYS} days — a hotspot.")
        api = [(f, s) for f in prod for s in f["symbols"] if s["external_callers"] >= 3]
        for f, s in api[:2]:
            reasons.append(f"`{s['name']}()` is used from {s['external_callers']} other "
                           f"files — a behaviour change ripples to all of them.")
        new_files = [f for f in per_file if not f["in_graph"]]
        if new_files and len(new_files) == len(per_file):
            reasons.append("Only new files — nothing existing depends on them yet.")
        if not reasons:
            reasons.append("Contained change: few dependents and nothing central touched.")
        return {"score": score, "level": level, "factors": factors, "reasons": reasons}


def render_impact(impact: dict, max_files: int = 8) -> str:
    """Compact markdown for prompts (the reviewer) and reports."""
    risk = impact.get("risk", {})
    t = impact.get("totals", {})
    lines = [f"BLAST RADIUS: risk {risk.get('score', 0)}/100 ({risk.get('level', '?')}) — "
             f"{t.get('direct', 0)} files depend directly on the changed files, "
             f"{t.get('transitive', 0)} transitively; {t.get('tests', 0)} test files reach "
             f"them."]
    for reason in risk.get("reasons", [])[:5]:
        lines.append(f"- {reason}")
    for f in impact.get("changed", [])[:max_files]:
        for s in f.get("symbols", [])[:3]:
            if s["caller_files"]:
                callers = ", ".join(s["caller_files"][:6])
                lines.append(f"- `{s['name']}` ({f['path']}) is called from: {callers}")
    return "\n".join(lines)
