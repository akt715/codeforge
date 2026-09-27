"""Review jury: the same diff judged by several models, ideally from different
vendors, with their findings merged and their disagreements put in front of the
human instead of averaged away.

One reviewer model has one set of blind spots, and a coding agent reviewed by
the model that wrote the code has the *same* set twice. A jury makes the
reviewer's confidence checkable: a finding three unrelated models raise
independently is very probably real; a high-severity finding only one of them
raises is exactly what a human should look at before approving. The value is in
the disagreement, so the merge keeps every finding and labels it by how many
jurors raised it — nothing is dropped for being a minority view.

Jurors are `provider:model[=label]` entries (`jury_jurors` setting), so a jury
can mix hosted APIs, account-login CLIs and local open-weights models. A juror
that cannot be built (missing key) or fails mid-call is reported as such and
excluded from the vote, never counted as an approval.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from codeforge.trust.diffs import sha256_text

log = logging.getLogger("codeforge.trust.jury")

#: A jury left `running` longer than this is treated as abandoned (a crash
#: mid-run) and may be superseded by a new one.
STALE_RUNNING_S = 30 * 60
#: Upper bound on jurors per jury — every juror is one full-diff model call.
MAX_JURORS = 7
_SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}

# Provider → the vendor whose model family it serves. Diversity is counted in
# families, not providers: `claude_local` and `anthropic` are one set of
# training data and one set of blind spots.
_PROVIDER_VENDOR = {
    "anthropic": "Anthropic", "claude_local": "Anthropic", "bridge": "Anthropic",
    "openai": "OpenAI", "codex": "OpenAI", "codex_local": "OpenAI",
    "copilot": "GitHub Copilot", "gemini": "Google", "mock": "Offline mock",
}
# Open-weights models served through Ollama: the family is in the model name.
_OPEN_WEIGHTS = (
    ("qwen", "Alibaba (Qwen)"), ("llama", "Meta (Llama)"), ("codellama", "Meta (Llama)"),
    ("gemma", "Google (Gemma)"), ("deepseek", "DeepSeek"), ("mistral", "Mistral"),
    ("mixtral", "Mistral"), ("codestral", "Mistral"), ("devstral", "Mistral"),
    ("gpt-oss", "OpenAI (open weights)"), ("phi", "Microsoft (Phi)"),
    ("granite", "IBM (Granite)"), ("command-r", "Cohere"), ("kimi", "Moonshot (Kimi)"),
    ("glm", "Zhipu (GLM)"), ("starcoder", "BigCode"), ("olmo", "AI2 (OLMo)"),
)


def vendor_of(provider: str, model: str = "") -> str:
    if provider in ("ollama", "ollama_cloud"):
        name = (model or "").lower()
        for prefix, vendor in _OPEN_WEIGHTS:
            if name.startswith(prefix):
                return vendor
        return "Open weights"
    return _PROVIDER_VENDOR.get(provider, provider or "unknown")


@dataclass(frozen=True)
class JurorSpec:
    provider: str
    model: str = ""
    label: str = ""

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def display(self) -> str:
        return self.label or (f"{self.provider}:{self.model}" if self.model else self.provider)

    def as_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model, "label": self.display,
                "vendor": vendor_of(self.provider, self.model)}


def parse_jurors(text: str, known_providers: set[str] | None = None
                 ) -> tuple[list[JurorSpec], list[str]]:
    """Parse `provider:model[=label]` entries separated by commas or newlines.

    Only the *first* colon separates provider from model — Ollama model names
    carry their own (`ollama:qwen3-coder:30b`). Returns (jurors, errors); an
    entry naming an unknown provider is an error, not a silent skip.
    """
    jurors: list[JurorSpec] = []
    errors: list[str] = []
    seen: set[str] = set()
    for raw in re.split(r"[,\n]", text or ""):
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        spec, _, label = entry.partition("=")
        provider, _, model = spec.strip().partition(":")
        provider, model, label = provider.strip().lower(), model.strip(), label.strip()
        if not provider:
            errors.append(f"{entry!r}: missing provider")
            continue
        if known_providers is not None and provider not in known_providers:
            errors.append(f"{entry!r}: unknown provider {provider!r} "
                          f"(known: {', '.join(sorted(known_providers))})")
            continue
        juror = JurorSpec(provider, model, label[:40])
        # Two entries for the same model are one juror voting twice.
        if juror.key in seen:
            errors.append(f"{entry!r}: duplicate juror {juror.key}")
            continue
        seen.add(juror.key)
        jurors.append(juror)
    if len(jurors) > MAX_JURORS:
        errors.append(f"at most {MAX_JURORS} jurors — ignoring "
                      f"{', '.join(j.display for j in jurors[MAX_JURORS:])}")
        jurors = jurors[:MAX_JURORS]
    return jurors, errors


def known_llm_providers() -> set[str]:
    from codeforge.llm.base import available_llm_providers
    return set(available_llm_providers())


# ---------------------------------------------------------------------------
# merging
# ---------------------------------------------------------------------------
_STOP = frozenset("""the and for that this with from are was were not but can could
should would will its into when then than there their them they have has had been
being which what where while does doing done also only just more most such some any
all each other code line file function method value values call calls called use
used uses using may might must need needs make makes made new old one two""".split())


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]{3,}", (text or "").lower()) if w not in _STOP}


def _similar(a: str, b: str) -> float:
    ta, tb = _terms(a), _terms(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _norm_path(path: str) -> str:
    p = (path or "").strip().strip("`").replace("\\", "/")
    for prefix in ("a/", "b/", "./"):
        if p.startswith(prefix):
            p = p[len(prefix):]
    return p.split(":")[0] if re.search(r":\d+$", p) else p


def _same_file(a: str, b: str) -> bool:
    if not a or not b:
        return a == b
    # A model sometimes names only the basename; accept a suffix match on a
    # path boundary (`processor.py` ↔ `payments/processor.py`).
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def _match_score(finding: dict, cluster: dict) -> float:
    """How well `finding` fits `cluster` (0 = not the same issue)."""
    if not _same_file(finding["file"], cluster["file"]):
        return 0.0
    sim = max((_similar(finding["issue"], m["issue"]) for m in cluster["members"]),
              default=0.0)
    line, lines = finding.get("line"), [m["line"] for m in cluster["members"]
                                        if m.get("line") is not None]
    if line is not None and lines:
        gap = min(abs(line - x) for x in lines)
        if gap <= 3:
            return 1.0 + sim
        if gap <= 8 and (sim >= 0.2 or finding["category"] == cluster["category"]):
            return 0.6 + sim
        return sim if sim >= 0.5 else 0.0      # far apart: only if clearly the same text
    # One side has no line number: text has to carry the match.
    return sim if sim >= 0.35 else 0.0


def merge_findings(results: list[dict]) -> list[dict]:
    """Cluster findings across jurors. Each cluster keeps every member, so a
    finding one juror raised is never folded into silence."""
    reviewing = [r for r in results
                 if r.get("status") == "ok" and r.get("verdict") != "inconclusive"]
    n = len(reviewing)
    clusters: list[dict] = []
    ordered = sorted(
        ((r["label"], f) for r in reviewing for f in r.get("findings", [])),
        key=lambda x: -_SEVERITY_RANK.get(x[1].get("severity", "low"), 1))
    for juror, raw in ordered:
        finding = {"juror": juror, "severity": raw.get("severity", "low"),
                   "file": _norm_path(raw.get("file", "")), "line": raw.get("line"),
                   "category": raw.get("category", "bug"),
                   "issue": raw.get("issue", ""), "suggestion": raw.get("suggestion", "")}
        best, best_score = None, 0.0
        for cluster in clusters:
            score = _match_score(finding, cluster)
            if score > best_score:
                best, best_score = cluster, score
        if best is None:
            clusters.append({"file": finding["file"], "category": finding["category"],
                             "members": [finding]})
        else:
            best["members"].append(finding)
            # prefer the longer path once a basename-only report meets a full one
            if len(finding["file"]) > len(best["file"]):
                best["file"] = finding["file"]

    out: list[dict] = []
    for c in clusters:
        members = c["members"]
        jurors = sorted({m["juror"] for m in members})
        lead = max(members, key=lambda m: (_SEVERITY_RANK.get(m["severity"], 1),
                                           len(m["issue"])))
        lines = sorted(m["line"] for m in members if m.get("line") is not None)
        support = len(jurors)
        level = ("consensus" if n > 1 and support == n else
                 "majority" if n > 1 and support > n / 2 else
                 "minority" if support > 1 else "solo")
        severity = lead["severity"]
        out.append({
            "file": c["file"], "line": lines[len(lines) // 2] if lines else None,
            "severity": severity,
            "category": Counter(m["category"] for m in members).most_common(1)[0][0],
            "issue": lead["issue"],
            "suggestion": lead["suggestion"] or next(
                (m["suggestion"] for m in members if m["suggestion"]), ""),
            "jurors": jurors, "support": support,
            "agreement": round(support / n, 3) if n else 0.0,
            "level": level,
            # One model sees a serious problem the rest do not: exactly the
            # finding a human must look at rather than wave through.
            "disputed": severity in ("high", "medium") and level in ("solo", "minority")
                        and n > 1,
            "members": [{k: m[k] for k in ("juror", "severity", "line", "issue")}
                        for m in members],
        })
    out.sort(key=lambda f: (-f["support"], -_SEVERITY_RANK.get(f["severity"], 1),
                            f["file"], f["line"] or 0))
    return out


def summarize(results: list[dict]) -> dict:
    """The jury's verdict: tally, consensus, agreement, merged findings."""
    ok = [r for r in results if r.get("status") == "ok"]
    voting = [r for r in ok if r.get("verdict") in ("approve", "request_changes")]
    tally = Counter(r["verdict"] for r in voting)
    approve, request = tally.get("approve", 0), tally.get("request_changes", 0)
    n = len(voting)
    if n == 0:
        consensus = "no_quorum"
    elif request == 0:
        consensus = "approve"
    elif approve == 0:
        consensus = "request_changes"
    elif request > n / 2:
        consensus = "request_changes"
    elif approve > n / 2:
        consensus = "approve"
    else:
        consensus = "split"
    unanimous = n > 0 and (approve == n or request == n)
    agreement = round(max(approve, request) / n, 3) if n else 0.0
    scores = [float(r["score"]) for r in voting if isinstance(r.get("score"), (int, float))]
    findings = merge_findings(results)
    vendors = sorted({r["vendor"] for r in ok})

    if n == 0:
        headline = "No juror returned a verdict — review the diff yourself."
    else:
        verb = "approve" if consensus in ("approve", "split") and approve >= request \
            else "request changes"
        count = approve if verb == "approve" else request
        headline = f"{count} of {n} juror{'s' if n != 1 else ''} {verb}"
        shared = [f for f in findings if f["support"] > 1]
        disputed = [f for f in findings if f["disputed"]]
        if shared:
            top = shared[0]
            where = f"{top['file']}:{top['line']}" if top["line"] else top["file"]
            headline += (f"; {top['support']} independently flag `{where}` "
                         f"({top['severity']})")
        elif disputed:
            top = disputed[0]
            headline += (f"; only {top['jurors'][0]} flags a {top['severity']} issue "
                         f"in `{top['file']}` — check it yourself")
        elif findings:
            headline += "; no finding is shared by more than one juror"
        else:
            headline += "; no findings"
        headline += "."

    return {
        "consensus": consensus, "unanimous": unanimous, "agreement": agreement,
        "tally": {"approve": approve, "request_changes": request,
                  "abstain": len(ok) - n, "failed": len(results) - len(ok)},
        "jurors_total": len(results), "jurors_voting": n,
        "vendors": vendors, "vendor_count": len(vendors),
        "mean_score": round(statistics.fmean(scores), 2) if scores else None,
        "score_spread": round(max(scores) - min(scores), 2) if len(scores) > 1 else 0.0,
        "findings": findings,
        "consensus_findings": sum(1 for f in findings if f["level"] == "consensus"),
        "disputed_findings": sum(1 for f in findings if f["disputed"]),
        "headline": headline,
    }


# ---------------------------------------------------------------------------
# service
# ---------------------------------------------------------------------------
def default_provider_factory(settings, spec: JurorSpec):
    """Build the provider a juror names, from the platform's settings (keys,
    URLs) with only provider/model swapped. Raises ValueError when the provider
    is not configured (e.g. no API key) — reported as an unavailable juror."""
    from codeforge.llm.base import create_llm
    return create_llm(settings.model_copy(update={"llm_provider": spec.provider,
                                                  "llm_model": spec.model}))


class JuryService:
    """Convenes juries over coding-workflow diffs and keeps their verdicts."""

    def __init__(self, db, workflows, reviewer, bus, get_settings, get_llm,
                 usage=None, provider_factory=default_provider_factory,
                 max_workers: int = 4):
        self.db = db
        self.workflows = workflows
        self.reviewer = reviewer
        self.bus = bus
        self.get_settings = get_settings
        self.get_llm = get_llm
        self.usage = usage
        self.provider_factory = provider_factory
        self.max_workers = max_workers
        self._lock = threading.Lock()
        # A jury running when the process died will never finish; say so rather
        # than leave the UI spinning on it forever. (Partial verdicts are kept.)
        for row in db.query("SELECT id, result_json FROM workflow_juries "
                            "WHERE status='running'"):
            try:
                partial = json.loads(row["result_json"] or "{}")
            except ValueError:
                partial = {}
            partial["error"] = "interrupted by a server restart"
            db.execute("UPDATE workflow_juries SET status='failed', finished_at=?, "
                       "result_json=? WHERE id=?",
                       (time.time(), json.dumps(partial), row["id"]))
        if bus is not None:
            bus.subscribe("workflow.awaiting_approval", self._on_gate)

    # -- configuration ----------------------------------------------------
    def platform_juror(self) -> JurorSpec:
        s = self.get_settings()
        return JurorSpec(s.llm_provider, s.llm_model, "platform model")

    def configured(self, spec_text: str | None = None) -> dict:
        """The jurors a jury would use, with any parse errors."""
        text = self.get_settings().jury_jurors if spec_text is None else spec_text
        jurors, errors = parse_jurors(text, known_llm_providers())
        if not jurors:
            jurors = [self.platform_juror()]
        return {"jurors": [j.as_dict() for j in jurors], "errors": errors,
                "vendor_count": len({vendor_of(j.provider, j.model) for j in jurors}),
                "auto": bool(self.get_settings().jury_auto),
                "spec": text or ""}

    def check(self, spec_text: str | None = None) -> dict:
        """Can each configured juror be built? (No model call — construction
        only, which is where a missing key or unknown provider fails.)"""
        info = self.configured(spec_text)
        for j in info["jurors"]:
            try:
                self.provider_for(JurorSpec(j["provider"], j["model"], j["label"]))
                j["available"], j["error"] = True, ""
            except Exception as exc:                    # noqa: BLE001
                j["available"], j["error"] = False, str(exc)[:300]
        return info

    def provider_for(self, spec: JurorSpec):
        settings = self.get_settings()
        if spec.provider == settings.llm_provider and spec.model in ("", settings.llm_model):
            return self.get_llm()                       # the platform's own (metered)
        provider = self.provider_factory(settings, spec)
        if self.usage is not None:
            from codeforge.usage import TrackedLLM
            provider = TrackedLLM(provider, self.usage)
        return provider

    # -- running ----------------------------------------------------------
    def _on_gate(self, event: dict) -> None:
        if event.get("gate") != "diff":
            return
        try:
            if self.get_settings().jury_auto:
                self.convene(event["workflow_id"], requested_by="auto (jury_auto)")
        except Exception:                               # noqa: BLE001 — advisory only
            log.warning("auto jury failed to start for %s", event.get("workflow_id"),
                        exc_info=True)

    def convene(self, wf_id: str, spec_text: str | None = None, requested_by: str = "",
                background: bool = True) -> dict:
        """Start a jury over the workflow's current diff. Returns the jury row
        (status `running` when `background`). A jury already running on the
        same diff is returned instead of starting a second one."""
        wf = self.workflows.get(wf_id)
        diff = wf.get("diff_text") or ""
        if not diff.strip():
            raise ValueError("this workflow has no diff yet — a jury reviews the "
                             "change produced at the diff gate")
        info = self.configured(spec_text)
        if info["errors"] and spec_text is not None:
            raise ValueError("; ".join(info["errors"]))
        jurors = [JurorSpec(j["provider"], j["model"], j["label"]) for j in info["jurors"]]
        digest = sha256_text(diff)
        with self._lock:
            running = self.db.query_one(
                "SELECT id FROM workflow_juries WHERE workflow_id=? AND status='running' "
                "AND diff_sha256=? AND created_at>? ORDER BY created_at DESC LIMIT 1",
                (wf_id, digest, time.time() - STALE_RUNNING_S))
            if running:
                return self.get(running["id"])
            jury_id = uuid.uuid4().hex[:12]
            initial = {"jurors": [{**j.as_dict(), "status": "pending"} for j in jurors]}
            self.db.execute(
                "INSERT INTO workflow_juries (id, workflow_id, status, spec, diff_sha256, "
                "result_json, requested_by, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (jury_id, wf_id, "running", info["spec"], digest, json.dumps(initial),
                 requested_by or "", time.time()))
        self.bus.publish("trust.jury.started", workflow_id=wf_id, jury_id=jury_id,
                         jurors=[j.display for j in jurors])
        if background:
            threading.Thread(target=self._run_safe, args=(jury_id, wf, jurors),
                             daemon=True, name=f"jury-{jury_id}").start()
        else:
            self._run_safe(jury_id, wf, jurors)
        return self.get(jury_id)

    def _run_safe(self, jury_id: str, wf: dict, jurors: list[JurorSpec]) -> None:
        try:
            self._run(jury_id, wf, jurors)
        except Exception as exc:                        # noqa: BLE001
            log.exception("jury %s failed", jury_id)
            self.db.execute("UPDATE workflow_juries SET status='failed', finished_at=?, "
                            "result_json=? WHERE id=?",
                            (time.time(), json.dumps({"error": str(exc)[:500]}), jury_id))
            self.bus.publish("trust.jury.completed", workflow_id=wf["id"], jury_id=jury_id,
                             status="failed")

    def _impact_text(self, wf: dict) -> str:
        try:
            impact = self.workflows.impact(wf["id"]).get("diff")
        except Exception:                               # noqa: BLE001
            return ""
        if not impact:
            return ""
        from codeforge.trust.impact import render_impact
        return render_impact(impact)

    def _run(self, jury_id: str, wf: dict, jurors: list[JurorSpec]) -> None:
        diff = wf.get("diff_text") or ""
        impact_text = self._impact_text(wf)
        results: list[dict | None] = [None] * len(jurors)
        lock = threading.Lock()

        def one(index: int, spec: JurorSpec) -> None:
            entry = {**spec.as_dict(), "status": "ok"}
            started = time.perf_counter()
            try:
                provider = self.provider_for(spec)
            except Exception as exc:                    # noqa: BLE001
                entry.update(status="unavailable", error=str(exc)[:300])
            else:
                try:
                    review = self.reviewer.review(wf.get("plan") or {}, diff,
                                                  wf.get("validation") or {},
                                                  impact=impact_text, llm=provider)
                    entry.update(verdict=review.get("verdict", "inconclusive"),
                                 score=review.get("score"),
                                 summary=str(review.get("summary") or "")[:1500],
                                 findings=review.get("findings", []))
                except Exception as exc:                # noqa: BLE001
                    entry.update(status="error", error=str(exc)[:300])
            entry["latency_ms"] = round((time.perf_counter() - started) * 1000)
            with lock:
                results[index] = entry
                partial = [r if r is not None else {**jurors[i].as_dict(), "status": "pending"}
                           for i, r in enumerate(results)]
                self.db.execute("UPDATE workflow_juries SET result_json=? WHERE id=?",
                                (json.dumps({"jurors": partial}), jury_id))
            self.bus.publish("trust.jury.juror", workflow_id=wf["id"], jury_id=jury_id,
                             juror=spec.display, status=entry["status"],
                             verdict=entry.get("verdict", ""))

        workers = max(1, min(self.max_workers, len(jurors)))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="juror") as pool:
            for future in [pool.submit(one, i, j) for i, j in enumerate(jurors)]:
                future.result()

        final = [r for r in results if r is not None]
        result = {"jurors": final, **summarize(final)}
        self.db.execute("UPDATE workflow_juries SET status='completed', finished_at=?, "
                        "result_json=? WHERE id=?",
                        (time.time(), json.dumps(result), jury_id))
        self.bus.publish("trust.jury.completed", workflow_id=wf["id"], jury_id=jury_id,
                         status="completed", consensus=result["consensus"])

    # -- reading ----------------------------------------------------------
    def _row(self, row) -> dict:
        out = dict(row)
        out["result"] = json.loads(out.pop("result_json") or "{}")
        return out

    def get(self, jury_id: str) -> dict:
        row = self.db.query_one("SELECT * FROM workflow_juries WHERE id=?", (jury_id,))
        if not row:
            raise KeyError(f"jury {jury_id} not found")
        return self._row(row)

    def latest(self, wf_id: str) -> dict | None:
        row = self.db.query_one("SELECT * FROM workflow_juries WHERE workflow_id=? "
                                "ORDER BY created_at DESC LIMIT 1", (wf_id,))
        if not row:
            return None
        jury = self._row(row)
        # A jury judged one specific diff. If the workflow's diff has moved on
        # (regenerated), its verdict is about code that no longer exists.
        try:
            current = sha256_text(self.workflows.get(wf_id).get("diff_text") or "")
            jury["stale"] = bool(jury["diff_sha256"]) and jury["diff_sha256"] != current
        except KeyError:
            jury["stale"] = False
        return jury

    def history(self, wf_id: str) -> list[dict]:
        return [self._row(r) for r in self.db.query(
            "SELECT * FROM workflow_juries WHERE workflow_id=? ORDER BY created_at DESC",
            (wf_id,))]

    def recent(self, limit: int = 200) -> list[dict]:
        """Completed juries, newest first (Trust Center statistics)."""
        return [self._row(r) for r in self.db.query(
            "SELECT * FROM workflow_juries WHERE status='completed' "
            "ORDER BY created_at DESC LIMIT ?", (limit,))]
