"""Whole-repo sweep: coverage-ledger map-reduce over a specialist agent
(ADR 0009 §4).

A focused specialist run examines whatever its bounded tool loop surfaces —
a handful of files on any real repo, with no record of what it never saw.
A sweep partitions EVERY indexed file into package units, runs one bounded
specialist pass per unit (parallel — providers are stateless), and merges
the unit reports into one specialist-shaped report whose `coverage` block
states exactly what was examined. Coverage becomes a verifiable output,
not an extrapolation.

Efficiency comes from the unit cache: a unit's report is keyed by its
files' versions (commit hash / mtime), so a re-run over an unchanged repo
replays cached unit reports and only re-sweeps what changed. Units whose
files carry no version information are never cached — a stale verdict is
worse than a re-run.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict

from codeforge.graph.repomap import _is_test, _package, build_repo_map
from codeforge.graph.schema import NodeKind

log = logging.getLogger("codeforge.sweep")

UNIT_MAX_FILES = 30          # bigger packages are chunked to keep passes focused
SWEEP_WORKERS = 4            # matches the bridge's concurrency gate
CACHE_TTL_S = 30 * 86400

_VERDICT_RANK = {"block": 0, "concerns": 1, "approve": 2, "out_of_domain": 3}


def partition_units(graph, repo_id: str, depth: int = 2,
                    max_files: int = UNIT_MAX_FILES) -> list[dict]:
    """Deterministic work units: one per package (chunked when oversized),
    production before tests, biggest first — if a unit cap bites, the most
    important code is swept before test scaffolding."""
    files = graph.find_nodes(repo_id, kind=NodeKind.FILE, limit=200000)
    by_pkg: dict[str, list] = defaultdict(list)
    for f in files:
        by_pkg[_package(f.path, depth)].append(f)
    units: list[dict] = []
    for pkg, fs in by_pkg.items():
        fs.sort(key=lambda n: n.path)
        chunks = [fs[i:i + max_files] for i in range(0, len(fs), max_files)]
        for i, chunk in enumerate(chunks):
            units.append({
                "id": pkg if len(chunks) == 1 else f"{pkg} ({i + 1}/{len(chunks)})",
                "package": pkg,
                "files": [n.path for n in chunk],
                "loc": sum(int((n.metadata or {}).get("loc") or 0) for n in chunk),
                "test": _is_test(pkg + "/"),
                # version basis for the unit cache; "" = file has no version info
                "versions": [(n.path, n.commit_hash or n.last_modified or "")
                             for n in chunk],
            })
    units.sort(key=lambda u: (u["test"], -u["loc"], u["id"]))
    return units


def _unit_key(role: str, model: str, subject: str, instructions: str,
              unit: dict) -> str | None:
    """Cache key for one unit's report; None when no file carries version
    info (nothing to invalidate on — do not cache)."""
    if not any(v for _, v in unit["versions"]):
        return None
    basis = json.dumps([role, model, subject, instructions, unit["versions"]],
                       sort_keys=True)
    return "sweep:" + hashlib.sha256(basis.encode()).hexdigest()


def _unit_context(unit: dict, repo_map: dict | None, extra: str) -> str:
    lines = [f"SWEEP UNIT: {unit['id']} — {len(unit['files'])} files, "
             f"{unit['loc']:,} lines",
             "FILES IN THIS UNIT:"]
    lines += [f"- {p}" for p in unit["files"]]
    if repo_map:
        rows = [d for d in repo_map.get("dependencies", [])
                if unit["package"] in (d["from"], d["to"])][:12]
        if rows:
            lines.append("PACKAGE DEPENDENCIES (whole-repo map):")
            lines += [f"- {d['from']} → {d['to']} ({d['count']} refs)"
                      for d in rows]
    out = "\n".join(lines)
    if extra.strip():
        out += "\n\nADDITIONAL CONTEXT:\n" + extra[:4000]
    return out


_UNIT_INSTRUCTIONS = (
    "This is ONE unit of a whole-repository sweep. Assess ONLY the files "
    "listed under FILES IN THIS UNIT — read the most important of them with "
    "read_file before judging, and report findings only for this unit's "
    "files. Other units are assessed separately; do not speculate about "
    "code you cannot see.")


def run_sweep(specialist, role: str, subject: str, context: str = "",
              instructions: str = "", llm_overrides: dict | None = None,
              repo_id: str = "", max_steps: int = 0, max_units: int = 0,
              workers: int = SWEEP_WORKERS) -> dict:
    """Partition → fan-out specialist.run per unit → merge. Returns the same
    report shape as SpecialistAgent.run plus a `coverage` block."""
    from codeforge.agents.specialists import ROLES
    if role not in ROLES:
        raise ValueError(f"unknown specialist role {role!r}; known: {sorted(ROLES)}")
    if not repo_id or specialist.graph is None:
        raise RuntimeError("sweep coverage needs an indexed repository")
    if specialist.profiles is not None \
            and not specialist.profiles.get(role).get("enabled", True):
        raise RuntimeError(f"agent '{role}' is disabled (Settings → Agents)")

    all_units = partition_units(specialist.graph, repo_id)
    if not all_units:
        raise RuntimeError(f"repository {repo_id!r} has no indexed files to sweep")
    units = all_units[:max_units] if max_units else all_units

    try:
        repo_map = build_repo_map(specialist.graph, repo_id)
    except Exception as exc:  # noqa: BLE001 — the map enriches, never gates
        log.warning("sweep repo map unavailable: %s", exc)
        repo_map = None
    llm = specialist.provider_for(role, llm_overrides)
    model = getattr(llm, "model", "") or getattr(llm, "name", "")
    unit_instructions = (_UNIT_INSTRUCTIONS + "\n" + instructions).strip()

    def one(unit: dict) -> tuple[dict, dict | None, bool, str]:
        key = _unit_key(role, model, subject, instructions, unit)
        if key and specialist.cache is not None:
            hit = specialist.cache.get(key)
            if isinstance(hit, dict) and hit.get("verdict"):
                return unit, hit, True, ""
        try:
            rep = specialist.run(
                role, subject, context=_unit_context(unit, repo_map, context),
                instructions=unit_instructions, llm_overrides=llm_overrides,
                repo_id=repo_id, max_steps=max_steps)
        except Exception as exc:  # noqa: BLE001 — one unit must not kill the sweep
            log.warning("sweep unit %s failed: %s", unit["id"], exc)
            return unit, None, False, str(exc)
        if key and specialist.cache is not None:
            specialist.cache.set(key, {k: rep.get(k) for k in
                                       ("summary", "verdict", "findings", "risks",
                                        "examined_files", "tools_used",
                                        "model_used")},
                                 ttl_seconds=CACHE_TTL_S)
        return unit, rep, False, ""

    if workers <= 1 or len(units) == 1:
        results = [one(u) for u in units]
    else:
        import contextvars
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(units))) as pool:
            futs = [pool.submit(contextvars.copy_context().run, one, u)
                    for u in units]
            results = [f.result() for f in futs]

    return _merge(role, units, all_units, results, specialist)


def _merge(role: str, units, all_units, results, specialist) -> dict:
    from codeforge.agents.specialists import ROLES, _report_markdown

    ok = [(u, r, cached) for u, r, cached, err in results if r is not None]
    failed = [(u, err) for u, r, cached, err in results if r is None]
    if not ok:
        raise RuntimeError(
            f"sweep failed: no unit completed ({failed[0][1] if failed else 'no units'})")

    findings: list[dict] = []
    seen: set[tuple] = set()
    risks: list[str] = []
    examined: set[str] = set()
    tools_used: list[str] = []
    detail: list[dict] = []
    verdicts: list[str] = []
    for unit, rep, cached in ok:
        unit_examined = set(rep.get("examined_files") or []) & set(unit["files"])
        examined |= set(rep.get("examined_files") or [])
        for f in rep.get("findings") or []:
            k = (f.get("location", ""), str(f.get("issue", "")).strip().lower()[:200])
            if k in seen:
                continue
            seen.add(k)
            findings.append(f)
        for r in rep.get("risks") or []:
            if r and r not in risks:
                risks.append(r)
        tools_used += [t for t in (rep.get("tools_used") or [])]
        verdicts.append(rep.get("verdict", "concerns"))
        detail.append({"unit": unit["id"], "verdict": rep.get("verdict", ""),
                       "findings": len(rep.get("findings") or []),
                       "examined": len(unit_examined), "files": len(unit["files"]),
                       "cached": cached})
    for unit, err in failed:
        risks.append(f"unit {unit['id']} could not be assessed: {err[:200]}")
        detail.append({"unit": unit["id"], "verdict": "failed", "findings": 0,
                       "examined": 0, "files": len(unit["files"]), "cached": False})

    # verdict = worst real verdict; out_of_domain only if every unit said so
    real = [v for v in verdicts if v != "out_of_domain"]
    verdict = (min(real, key=lambda v: _VERDICT_RANK.get(v, 1)) if real
               else "out_of_domain")

    files_total = sum(len(u["files"]) for u in units)
    files_all = {p for u in units for p in u["files"]}
    counts = {v: verdicts.count(v) for v in dict.fromkeys(verdicts)}
    summary = (f"Whole-repo sweep ({len(units)} of {len(all_units)} units, "
               f"{files_total} files in scope): "
               + ", ".join(f"{n} {v}" for v, n in counts.items())
               + (f"; {len(failed)} unit(s) failed" if failed else "") + ". "
               + " ".join(rep.get("summary", "") for _, rep, _ in ok
                          if rep.get("verdict") in ("block", "concerns"))[:600])

    severity_rank = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: severity_rank.get(f.get("severity", "medium"), 1))
    report = {
        "summary": summary.strip(), "verdict": verdict,
        "findings": findings, "risks": risks[:12],
        "role": role, "title": ROLES[role][0], "result": verdict,
        "model_used": next((rep.get("model_used", "") for _, rep, _ in ok), ""),
        "tools_used": tools_used,
        "examined_files": sorted(examined & files_all),
        "coverage": {
            "mode": "sweep",
            "files_total": files_total,
            "files_examined": len(examined & files_all),
            "units": len(units), "units_total": len(all_units),
            "units_cached": sum(1 for _, _, cached in ok if cached),
            "units_failed": len(failed),
            "detail": detail,
        },
    }
    report["assessment"] = _report_markdown(report)
    return report
