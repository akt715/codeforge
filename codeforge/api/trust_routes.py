"""Trust-layer routes: review juries, evidence packs, reviewer canaries, and
the Trust Center's overview.

Registered by `create_app` like the claims and live routes, so `app.py` keeps
its role as the index of everything else. The blast-radius routes that predate
this module (`/api/repos/{id}/impact`, `/api/workflows/{id}/impact`) stay where
they are.
"""

from __future__ import annotations

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field


class JuryRequest(BaseModel):
    # Optional one-off juror list (`provider:model[=label]`, comma separated);
    # empty = the configured `jury_jurors`.
    jurors: str | None = Field(None, max_length=2000)


class CanaryRequest(BaseModel):
    repo_id: str
    canaries: int = Field(8, ge=1, le=30)
    controls: int = Field(4, ge=0, le=15)
    jurors: str | None = Field(None, max_length=2000)
    seed: int | None = None
    operators: list[str] | None = Field(None, max_length=20)


class GatePolicyUpdate(BaseModel):
    enabled: bool | None = None
    risk_threshold: int | None = Field(None, ge=0, le=100)
    require_jury: bool | None = None
    min_role: str | None = Field(None, pattern="^(viewer|operator|admin)$")
    two_person: bool | None = None
    block_automation: bool | None = None


class TrustSettingsUpdate(BaseModel):
    jury_jurors: str | None = Field(None, max_length=2000)
    jury_auto: bool | None = None


# Rendered packs are static documents: nothing in them may execute.
_HTML_CSP = {"Content-Security-Policy":
             "default-src 'none'; style-src 'unsafe-inline'; img-src data:",
             "X-Content-Type-Options": "nosniff"}


def _actor(request: Request) -> str:
    return getattr(request.state, "actor", "") or "user"


def register_trust_routes(app: FastAPI, c, dep) -> None:
    # ---------------- jury ---------------------------------------------
    @app.get("/api/trust/jury/config", dependencies=dep)
    def jury_config() -> dict:
        """The configured jurors, whether each can be built (keys present,
        provider known), and how many distinct model vendors they span."""
        return c.jury.check()

    @app.post("/api/trust/jury/check", dependencies=dep)
    def jury_check(body: JuryRequest) -> dict:
        """Check a juror list without saving it: parse errors, and whether each
        juror's provider can be built with the credentials configured here."""
        return c.jury.check(body.jurors or "")

    @app.put("/api/settings/trust", dependencies=dep)
    def update_trust_settings(body: TrustSettingsUpdate) -> dict:
        """Set the jury (`jury_jurors`, `jury_auto`). Admin-only: a jury
        multiplies review cost by its size."""
        try:
            return c.reconfigure_trust(**body.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/workflows/{wf_id}/jury", dependencies=dep, status_code=202)
    def convene_jury(wf_id: str, request: Request, body: JuryRequest | None = None) -> dict:
        """Convene a review jury over the workflow's current diff. Runs in the
        background; watch `trust.jury.*` events or poll the GET."""
        try:
            return c.jury.convene(wf_id, spec_text=(body.jurors if body else None),
                                  requested_by=_actor(request))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/workflows/{wf_id}/jury", dependencies=dep)
    def get_jury(wf_id: str) -> dict:
        """The latest jury for this workflow (`null` if none has sat), with a
        `stale` flag when the diff has changed since it was judged."""
        try:
            c.workflows.get(wf_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"jury": c.jury.latest(wf_id), "config": c.jury.configured()}

    # ---------------- evidence -----------------------------------------
    @app.get("/api/evidence/public-key")
    def evidence_public_key() -> dict:
        """The key evidence packs are signed with. Un-gated on purpose: a
        verifier needs it precisely when they do not have an account here."""
        return c.evidence.signer.describe()

    @app.get("/api/workflows/{wf_id}/evidence", dependencies=dep)
    def workflow_evidence(wf_id: str, format: str = "json", download: bool = False,
                          include_diff: bool = True):
        """The workflow's evidence pack, signed and on the ledger. Issued on
        demand if the workflow changed since its last pack (otherwise the
        existing pack is returned unchanged). `format=html` renders it, with
        this server's verification, for a person to read or print."""
        try:
            pack = c.evidence.issue(wf_id, reason="on request", include_diff=include_diff)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        name = f"evidence-{wf_id}-{pack['payload']['issued']['ledger']['seq']}"
        if format == "html":
            page = c.evidence.render_html(pack, c.evidence.verify(pack))
            headers = {"Content-Disposition": f'attachment; filename="{name}.html"'} \
                if download else {}
            return HTMLResponse(page, headers={**headers, **_HTML_CSP})
        headers = {"Content-Disposition": f'attachment; filename="{name}.json"'} \
            if download else {}
        return JSONResponse(pack, headers=headers)

    @app.get("/api/workflows/{wf_id}/evidence/history", dependencies=dep)
    def workflow_evidence_history(wf_id: str) -> list[dict]:
        return c.evidence.history(wf_id)

    @app.post("/api/evidence/verify", dependencies=dep)
    def verify_evidence(pack: dict = Body(...)) -> dict:
        """Check a pack: content hash, signature, that this server issued it
        (key + ledger entry), ledger integrity, and whether the workflow has
        changed since. Accepts the pack exactly as downloaded."""
        return c.evidence.verify(pack)

    @app.post("/api/evidence/render", dependencies=dep)
    def render_evidence(pack: dict = Body(...)) -> HTMLResponse:
        """Render any pack (e.g. one uploaded for verification) as HTML, with
        this server's verification of it at the top."""
        if not isinstance(pack.get("payload"), dict):
            raise HTTPException(422, "not an evidence pack")
        verification = c.evidence.verify(pack)
        try:
            page = c.evidence.render_html(pack, verification)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(422, "this pack is malformed and cannot be rendered — "
                                     f"verification: {'valid' if verification['valid'] else 'invalid'}"
                                ) from exc
        return HTMLResponse(page, headers=_HTML_CSP)

    @app.get("/api/evidence/ledger", dependencies=dep)
    def evidence_ledger(limit: int = 100) -> dict:
        """Recent ledger entries plus a full-chain integrity check."""
        return {"entries": c.evidence.ledger(limit=max(1, min(limit, 1000))),
                "chain": c.evidence.verify_ledger(),
                "key": c.evidence.signer.describe()}

    # ---------------- canary -------------------------------------------
    @app.get("/api/trust/canary/operators", dependencies=dep)
    def canary_operators() -> dict:
        """The bug classes the canary can plant."""
        from codeforge.trust.mutations import OPERATOR_INFO
        return OPERATOR_INFO

    @app.post("/api/trust/canary/preview", dependencies=dep)
    def canary_preview(body: CanaryRequest) -> list[dict]:
        """The trials a run would use — planted bugs and clean controls, with
        their diffs — without calling any model. Read-only."""
        try:
            return c.canary.preview(body.repo_id, body.canaries, body.controls,
                                    body.seed, body.operators)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/trust/canary", dependencies=dep, status_code=202)
    def start_canary(body: CanaryRequest, request: Request) -> dict:
        """Plant bugs in the repository's own code and measure how well each
        juror catches them. Costs (canaries + controls) × jurors review calls."""
        try:
            return c.canary.start(body.repo_id, body.canaries, body.controls,
                                  spec_text=body.jurors, seed=body.seed,
                                  operators=body.operators, requested_by=_actor(request))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/trust/canary", dependencies=dep)
    def list_canaries(repo_id: str | None = None, limit: int = 20) -> list[dict]:
        return c.canary.list(repo_id, limit=max(1, min(limit, 100)))

    @app.get("/api/trust/canary/leaderboard", dependencies=dep)
    def canary_leaderboard(repo_id: str | None = None) -> list[dict]:
        """Each juror's score pooled over every completed run."""
        return c.canary.leaderboard(repo_id)

    @app.get("/api/trust/canary/{run_id}", dependencies=dep)
    def get_canary(run_id: str) -> dict:
        try:
            return c.canary.get(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/trust/canary/{run_id}/cancel", dependencies=dep)
    def cancel_canary(run_id: str) -> dict:
        try:
            return c.canary.cancel(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    # ---------------- risk-adaptive gates --------------------------------
    @app.get("/api/trust/gate-policy", dependencies=dep)
    def gate_policy() -> dict:
        """The high-risk gate policy (readable by anyone who can see a gate —
        an approver needs to know what a gate will ask of them)."""
        return c.gates.policy()

    @app.put("/api/policies/gates", dependencies=dep)
    def update_gate_policy(body: GatePolicyUpdate) -> dict:
        """Admin: turn risk-adaptive gates on/off and tune them."""
        try:
            return c.gates.set_policy(**body.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/workflows/{wf_id}/gate-check", dependencies=dep)
    def gate_check(wf_id: str, request: Request, gate: str = "") -> dict:
        """What approving this workflow's current (or the named) gate would
        require of *you*, and which requirements are already met."""
        try:
            wf = c.workflows.get(wf_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        from codeforge.orchestrator.workflow import WF
        gate = gate or WF.GATE_OF.get(wf["state"], "")
        return c.gates.evaluate(wf_id, gate, actor=_actor(request),
                                role=getattr(request.state, "role", "") or "")

    # ---------------- overview -----------------------------------------
    @app.get("/api/trust/overview", dependencies=dep)
    def trust_overview(repo_id: str | None = None, limit: int = 200) -> dict:
        """Trust Center headline numbers over recent coding workflows: how
        risky the changes were, who approved them, how juries voted, and what
        the ledger holds."""
        return build_overview(c, repo_id, max(1, min(limit, 1000)))


def build_overview(c, repo_id: str | None, limit: int) -> dict:
    import json as _json
    from collections import Counter

    rows = c.workflows.list_summaries(repo_id, limit=limit)
    ids = {r["id"] for r in rows}
    risk: dict[str, dict] = {}

    def take(kind: str, content: str, full: bool) -> None:
        _, stage, wf_id = kind.split(":", 2)
        if wf_id not in ids or (wf_id in risk and (risk[wf_id]["stage"] == "diff"
                                                   or stage == "plan")):
            return
        try:
            r = _json.loads(content)
        except ValueError:
            return
        r = (r.get("risk") or {}) if full else r
        risk[wf_id] = {"stage": stage, "score": r.get("score"), "level": r.get("level")}

    # Compact `risk:` rows first (written beside every impact result); the full
    # `impact:` rows are parsed only for workflows that predate them.
    for m in c.db.query("SELECT kind, content FROM agent_memory WHERE kind LIKE 'risk:%' "
                        "ORDER BY id DESC LIMIT ?", (limit * 4,)):
        take(m["kind"], m["content"], full=False)
    missing = [i for i in ids if i not in risk]
    for chunk in (missing[i:i + 200] for i in range(0, len(missing), 200)):
        kinds = [f"impact:{st}:{w}" for w in chunk for st in ("plan", "diff")]
        marks = ",".join("?" * len(kinds))
        for m in c.db.query(f"SELECT kind, content FROM agent_memory WHERE kind IN ({marks}) "
                            "ORDER BY id DESC", tuple(kinds)):
            take(m["kind"], m["content"], full=True)

    decisions = Counter()
    humans = Counter()
    for d in c.db.query("SELECT workflow_id, gate, decision, actor, role FROM "
                        "workflow_decisions ORDER BY id DESC LIMIT ?", (limit * 6,)):
        if d["workflow_id"] not in ids:
            continue
        who = "automation" if d["role"] == "automation" else "human"
        decisions[f"{d['decision']}:{who}"] += 1
        if who == "human" and d["decision"] == "approved":
            humans[d["actor"]] += 1

    juries = [j for j in c.jury.recent(limit) if j["workflow_id"] in ids]
    latest_jury: dict[str, dict] = {}
    for j in juries:
        latest_jury.setdefault(j["workflow_id"], j)
    consensus = Counter((j.get("result") or {}).get("consensus", "?")
                        for j in latest_jury.values())
    levels = Counter(v["level"] for v in risk.values() if v.get("level"))
    scores = [v["score"] for v in risk.values() if isinstance(v.get("score"), (int, float))]
    policy = c.gates.policy()
    evidence = c.db.query_one("SELECT COUNT(*) AS n, COUNT(DISTINCT workflow_id) AS w "
                              "FROM evidence_ledger")

    recent = []
    for r in rows[:60]:
        j = latest_jury.get(r["id"])
        recent.append({**r, "risk": risk.get(r["id"]),
                       "jury": ({"consensus": j["result"].get("consensus"),
                                 "agreement": j["result"].get("agreement"),
                                 "disputed": j["result"].get("disputed_findings", 0)}
                                if j else None)})
    return {
        "workflows": len(rows),
        "with_diff": sum(1 for v in risk.values() if v["stage"] == "diff"),
        "risk": {"low": levels.get("low", 0), "medium": levels.get("medium", 0),
                 "high": levels.get("high", 0),
                 "mean": round(sum(scores) / len(scores), 1) if scores else None,
                 # what the gate policy would govern (the threshold is the
                 # operator's definition of "high risk", not the analyzer's)
                 "over_threshold": sum(1 for x in scores if x >= policy["risk_threshold"])},
        "gates": {"approved_by_humans": decisions.get("approved:human", 0),
                  "approved_by_automation": decisions.get("approved:automation", 0),
                  "rejected": decisions.get("rejected:human", 0)
                  + decisions.get("rejected:automation", 0),
                  "cancelled": decisions.get("cancelled:human", 0),
                  "approvers": [{"actor": a, "approvals": n} for a, n in humans.most_common(8)]},
        "juries": {"convened": len(latest_jury), "consensus": dict(consensus),
                   "unanimous": sum(1 for j in latest_jury.values()
                                    if (j.get("result") or {}).get("unanimous")),
                   "disputed_findings": sum((j.get("result") or {}).get("disputed_findings", 0)
                                            for j in latest_jury.values())},
        "evidence": {"packs": evidence["n"] if evidence else 0,
                     "workflows": evidence["w"] if evidence else 0,
                     "key_id": c.evidence.signer.key_id},
        "policy": policy,
        "jury_config": c.jury.configured(),
        "recent": recent,
    }
