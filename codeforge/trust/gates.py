"""Risk-adaptive gates: approval requirements that scale with blast radius.

A one-line docstring fix and a change to the most central module in the
repository go through the same "Approve" button in every agent tool. They
should not. With the gate policy on, a change whose blast-radius risk reaches
the threshold needs more before its diff (and PR) gate can pass:

* **a jury** has judged this exact diff — convened automatically when such a
  change reaches its diff gate. A jury that asks for changes can still be
  overridden, but only with a written justification, which the evidence pack
  records;
* **a senior approver** — the approving key's role must reach `min_role`;
* **two people** — whoever approved the plan may not also approve the code;
* **no automation** — a flow's `auto_approve` stops at the gate and waits for
  a person instead of waving the change through.

Low-risk changes are untouched, so the policy costs nothing where nothing is
at stake. Everything is enforced server-side in `WorkflowEngine._approve`; the
UI only shows the checklist.
"""

from __future__ import annotations

import logging

from codeforge.security import ROLE_ORDER, role_at_least

log = logging.getLogger("codeforge.trust.gates")

DEFAULT_POLICY = {
    "enabled": False,
    "risk_threshold": 60,
    "require_jury": True,
    "min_role": "admin",
    "two_person": True,
    "block_automation": True,
}
#: Gates the policy governs: the ones where code is approved.
GOVERNED = ("diff", "pr")
#: A jury that asked for changes is overridden only with a reason this long.
MIN_JUSTIFICATION = 15


class GatePolicyError(ValueError):
    """An approval the gate policy does not allow (HTTP 409)."""

    def __init__(self, violations: list[str]):
        self.violations = violations
        super().__init__("gate policy: " + "; ".join(violations))


def validate_policy(changes: dict) -> dict:
    out: dict = {}
    for key, value in changes.items():
        if key not in DEFAULT_POLICY or value is None:
            continue
        if key == "risk_threshold":
            value = int(value)
            if not 0 <= value <= 100:
                raise ValueError("risk_threshold must be between 0 and 100")
        elif key == "min_role":
            if value not in ROLE_ORDER:
                raise ValueError(f"min_role must be one of {sorted(ROLE_ORDER)}")
        else:
            value = bool(value)
        out[key] = value
    return out


class GateGuard:
    def __init__(self, store, workflows, jury, bus=None):
        self.store = store                     # the policies document store
        self.workflows = workflows
        self.jury = jury
        if bus is not None:
            bus.subscribe("workflow.awaiting_approval", self._on_gate)

    # -- policy -------------------------------------------------------------
    def policy(self) -> dict:
        doc = self.store.get("policies", "gates") or {}
        return {**DEFAULT_POLICY, **{k: v for k, v in doc.items() if k in DEFAULT_POLICY}}

    def set_policy(self, **changes) -> dict:
        policy = {**self.policy(), **validate_policy(changes)}
        self.store.put("policies", "gates", policy)
        return policy

    # -- evaluation ---------------------------------------------------------
    def _risk(self, wf_id: str) -> dict | None:
        try:
            impact = self.workflows.impact(wf_id)
        except KeyError:
            return None
        result = impact.get("diff") or impact.get("plan")
        return result.get("risk") if result else None

    def evaluate(self, wf_id: str, gate: str, actor: str = "", role: str = "",
                 note: str = "") -> dict:
        """The checklist a gate must satisfy for this approver. `applies` is
        false when the policy is off, the gate is not governed, or the change
        is below the risk threshold — then there is nothing to satisfy."""
        policy = self.policy()
        risk = self._risk(wf_id)
        score = (risk or {}).get("score")
        applies = (policy["enabled"] and gate in GOVERNED and score is not None
                   and score >= policy["risk_threshold"])
        out = {"gate": gate, "policy": policy, "risk": risk, "applies": applies,
               "requirements": [], "violations": []}
        if not applies:
            return out
        reqs = out["requirements"]
        automated = role == "automation"

        if policy["block_automation"]:
            reqs.append({"id": "human", "label": "Approved by a person, not automation",
                         "ok": not automated,
                         "detail": "flows cannot auto-approve a high-risk change"
                         if automated else "a person is approving"})
        if not automated:
            ok = role_at_least(role or "viewer", policy["min_role"])
            reqs.append({"id": "role", "label": f"Approver has the {policy['min_role']} role",
                         "ok": ok, "detail": f"approving as {actor or 'unknown'} "
                                             f"({role or 'no role'})"})
        if policy["two_person"]:
            plan_by = [d["actor"] for d in self.workflows.decisions(wf_id)
                       if d["gate"] == "plan" and d["decision"] == "approved"
                       and d["role"] != "automation"]
            same = bool(actor) and actor in plan_by
            reqs.append({"id": "two_person",
                         "label": "Code approved by someone other than the plan's approver",
                         "ok": not same,
                         "detail": f"{actor} approved the plan" if same else
                         (f"plan approved by {', '.join(plan_by)}" if plan_by
                          else "no person approved the plan")})
        if policy["require_jury"] and gate == "diff":
            jury = self.jury.latest(wf_id) if self.jury is not None else None
            sat = bool(jury) and jury["status"] == "completed" and not jury.get("stale")
            reqs.append({"id": "jury", "label": "A jury has judged this diff", "ok": sat,
                         "detail": ("running…" if jury and jury["status"] == "running" else
                                    "the diff changed since the jury sat"
                                    if jury and jury.get("stale") else
                                    (jury.get("result") or {}).get("headline", "")
                                    if sat else "convene a jury first")})
            if sat and (jury.get("result") or {}).get("consensus") == "request_changes":
                justified = len((note or "").strip()) >= MIN_JUSTIFICATION
                reqs.append({"id": "override",
                             "label": "Overriding the jury needs a written justification",
                             "ok": justified,
                             "detail": "justification recorded" if justified else
                             f"the jury asked for changes — add a note of at least "
                             f"{MIN_JUSTIFICATION} characters explaining why this is "
                             f"safe to approve"})
        out["violations"] = [r["label"] + (f" — {r['detail']}" if r["detail"] else "")
                             for r in reqs if not r["ok"]]
        return out

    def check(self, wf_id: str, gate: str, actor: str, role: str, note: str) -> None:
        """Raise GatePolicyError when this approval is not allowed."""
        result = self.evaluate(wf_id, gate, actor, role, note)
        if result["violations"]:
            raise GatePolicyError(result["violations"])

    # -- automatic jury for high-risk diffs ---------------------------------
    def _on_gate(self, event: dict) -> None:
        if event.get("gate") != "diff" or self.jury is None:
            return
        try:
            policy = self.policy()
            if not (policy["enabled"] and policy["require_jury"]):
                return
            risk = self._risk(event["workflow_id"]) or {}
            if risk.get("score", 0) < policy["risk_threshold"]:
                return
            latest = self.jury.latest(event["workflow_id"])
            if latest and not latest.get("stale") and latest["status"] in ("running",
                                                                           "completed"):
                return                                  # jury_auto may have beaten us
            self.jury.convene(event["workflow_id"],
                              requested_by=f"gate policy (risk {risk.get('score')})")
        except Exception:                               # noqa: BLE001 — advisory
            log.warning("could not convene the policy jury for %s",
                        event.get("workflow_id"), exc_info=True)
