"""Evidence packs: a signed, tamper-evident record of one AI-authored change.

"The agent wrote it, a human approved it" is a claim; an evidence pack is the
proof. It records what was asked, what the agent planned and produced (the
diff and its hash), which model did each step, how the change was validated
and reviewed — including the jury and the blast radius the approver was shown —
and who passed each human gate, with their role. Then it signs all of that.

Three properties make it evidence rather than a report:

* **Verifiable without trusting the server.** The pack is signed with Ed25519;
  the public key is published at `GET /api/evidence/public-key` and embedded in
  the pack. `python -m codeforge.trust.evidence verify pack.json` (standard
  library only) checks it offline.
* **Tamper-evident history.** Every pack issued is appended to a hash-chained
  ledger (`evidence_ledger`): each entry's hash covers the previous entry's, so
  deleting or editing a past record breaks every link after it.
* **Issued at the moment of truth.** A pack is issued automatically when a
  workflow ends (completed, rejected, cancelled, failed), so a later edit of the
  database produces a *new* pack that disagrees with the one on the ledger —
  it cannot rewrite the one already issued.

Canonical form: JSON with keys sorted, no insignificant whitespace, UTF-8, and
every number that is integral written as an integer (other floats rounded to 6
decimals). That is reproducible from any language's JSON library, which is the
point of signing a document someone else has to verify.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import logging
import math
import secrets
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from codeforge.trust import ed25519
from codeforge.trust.diffs import parse_diff, sha256_text

log = logging.getLogger("codeforge.trust.evidence")

SCHEMA = "codeforge.evidence/v1"
CANONICALIZATION = ("json; keys sorted; separators ',' ':'; UTF-8; integral numbers as "
                    "integers, other floats rounded to 6 decimals")
GENESIS = "0" * 64
TERMINAL_STATES = ("COMPLETED", "REJECTED", "CANCELLED", "FAILED")
#: Diffs above this size are hashed but not embedded (the hash still binds them).
MAX_EMBEDDED_DIFF = 400_000


# ---------------------------------------------------------------------------
# canonical form + hashing
# ---------------------------------------------------------------------------
def _normalize(value):
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        value = round(value, 6)
        return int(value) if value == int(value) else value
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if isinstance(value, set):
        return sorted(_normalize(v) for v in value)
    return str(value)


def canonical(value) -> bytes:
    return json.dumps(_normalize(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry_hash(prev_hash: str, payload_sha256: str) -> str:
    return sha256_hex(f"{prev_hash}:{payload_sha256}".encode())


def _iso(ts) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="seconds")


def _d(value) -> dict:
    """`value` if it is a dict, else {} — for reading JSON anyone could have
    posted, where every level may be the wrong type."""
    return value if isinstance(value, dict) else {}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode())


# ---------------------------------------------------------------------------
# signing key
# ---------------------------------------------------------------------------
class EvidenceSigner:
    """The server's Ed25519 identity for evidence packs.

    The 32-byte seed lives at `<data_dir>/evidence.ed25519` (hex, mode 0600),
    created on first use — the same lifecycle as the approval-link secret. Back
    it up with the database: a pack signed by a key nobody has any more still
    verifies against its embedded public key, but "is this *our* key?" then has
    to be answered from the published fingerprint.
    """

    def __init__(self, data_dir: Path | None = None, seed_hex: str = ""):
        if seed_hex:
            seed = bytes.fromhex(seed_hex)
        elif data_dir is None:
            seed = secrets.token_bytes(32)              # ephemeral (tests)
        else:
            path = Path(data_dir) / "evidence.ed25519"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(secrets.token_hex(32))
                path.chmod(0o600)
            seed = bytes.fromhex(path.read_text().strip())
        if len(seed) != 32:
            raise ValueError("evidence signing key must be 32 bytes")
        self._seed = seed
        self.public_key = ed25519.public_key(seed)
        self.key_id = sha256_hex(self.public_key)[:16]

    def sign(self, message: bytes) -> bytes:
        return ed25519.sign(self._seed, message)

    def describe(self) -> dict:
        return {"alg": "Ed25519", "key_id": self.key_id,
                "public_key": _b64(self.public_key),
                "public_key_hex": self.public_key.hex(),
                "fingerprint": sha256_hex(self.public_key)}


def verify_offline(pack: dict, trusted_public_key: bytes | None = None) -> list[dict]:
    """The checks anyone can run with nothing but the pack (and optionally the
    key they expect it to be signed with). No server, no database."""
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str, critical: bool = True) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail, "critical": critical})

    payload, sig = _d(pack).get("payload"), _d(pack).get("signature")
    if not isinstance(payload, dict) or not isinstance(sig, dict):
        check("structure", False, "not an evidence pack: needs `payload` and `signature`")
        return checks
    check("structure", payload.get("schema") == SCHEMA,
          f"schema {payload.get('schema')!r}" + ("" if payload.get("schema") == SCHEMA
                                                 else f", expected {SCHEMA!r}"))
    digest = sha256_hex(canonical(payload))
    check("content intact", digest == sig.get("payload_sha256"),
          "the payload hashes to the value that was signed" if digest == sig.get("payload_sha256")
          else "the payload was modified after signing (hash mismatch)")
    try:
        pub = _unb64(sig.get("public_key", ""))
        value = _unb64(sig.get("value", ""))
        valid = sig.get("alg") == "Ed25519" and ed25519.verify(pub, canonical(payload), value)
    except Exception:                                   # noqa: BLE001 — malformed = invalid
        pub, valid = b"", False
    check("signature valid", valid,
          f"Ed25519 signature by key {sig.get('key_id', '?')}" if valid
          else "the signature does not match the payload and embedded public key")
    if trusted_public_key is not None:
        trusted = pub == trusted_public_key
        check("signed by the expected key", trusted,
              "the embedded key is the one you trust" if trusted
              else "signed by a different key than the one you trust")
    change = _d(payload.get("change"))
    if isinstance(change.get("diff"), str):
        same = sha256_text(change["diff"]) == change.get("diff_sha256")
        check("diff matches its hash", same,
              "the embedded diff is the one that was hashed" if same
              else "the embedded diff does not match `diff_sha256`")
    return checks


# ---------------------------------------------------------------------------
# service
# ---------------------------------------------------------------------------
class EvidenceService:
    def __init__(self, db, workflows, get_repo, signer: EvidenceSigner, bus=None,
                 jury=None, get_brand=lambda: "CodeForge", version: str = ""):
        self.db = db
        self.workflows = workflows
        self.get_repo = get_repo
        self.signer = signer
        self.jury = jury
        self.get_brand = get_brand
        self.version = version
        self._lock = threading.Lock()
        if bus is not None:
            bus.subscribe("workflow.transition", self._on_transition)

    # -- building -----------------------------------------------------------
    def _on_transition(self, event: dict) -> None:
        if event.get("to_state") not in TERMINAL_STATES:
            return
        try:
            self.issue(event["workflow_id"], reason=f"workflow {event['to_state'].lower()}")
        except Exception:                               # noqa: BLE001 — never break the workflow
            log.warning("could not issue evidence for %s", event.get("workflow_id"),
                        exc_info=True)

    def build_body(self, wf_id: str, include_diff: bool = True) -> dict:
        """Everything the pack attests to. Deterministic for a given workflow
        state, so an unchanged workflow never gets a second ledger entry."""
        wf = self.workflows.get(wf_id)
        try:
            repo = self.get_repo(wf["repo_id"])
        except KeyError:
            repo = {"id": wf["repo_id"]}
        diff = wf.get("diff_text") or ""
        files = [{"path": c.path, "status": c.status, "added": c.added, "deleted": c.deleted}
                 for c in parse_diff(diff)]
        plan = wf.get("plan") or {}
        review = wf.get("review") or None
        validation = wf.get("validation") or None
        decisions = self.workflows.decisions(wf_id)
        pr = (wf.get("pr") or {})
        ticket = self.db.query_one(
            "SELECT content FROM agent_memory WHERE kind=? ORDER BY id DESC LIMIT 1",
            (f"ticket:{wf_id}",))
        impact = self.workflows.impact(wf_id) if wf.get("plan") else {}

        def impact_view(result: dict | None) -> dict | None:
            if not result:
                return None
            return {"risk": {k: result["risk"].get(k) for k in ("score", "level", "reasons")},
                    "totals": result.get("totals", {}),
                    "untested": result.get("untested", []),
                    "suggested_reviewers": [r["name"] for r in
                                            result.get("suggested_reviewers", [])],
                    "changed": [{"path": f["path"], "direct_dependents": f["direct_dependents"],
                                 "transitive_dependents": f["transitive_dependents"],
                                 "test_count": f["test_count"]}
                                for f in result.get("changed", [])]}

        jury = self.jury.latest(wf_id) if self.jury is not None else None
        jury_view = None
        if jury and jury.get("status") == "completed":
            res = jury.get("result") or {}
            jury_view = {
                "id": jury["id"], "diff_sha256": jury["diff_sha256"],
                "judged_this_diff": jury["diff_sha256"] == sha256_text(diff),
                "consensus": res.get("consensus"), "unanimous": res.get("unanimous"),
                "agreement": res.get("agreement"), "vendors": res.get("vendors", []),
                "headline": res.get("headline", ""),
                "jurors": [{k: j.get(k) for k in ("label", "provider", "model", "vendor",
                                                   "status", "verdict", "score")}
                           for j in res.get("jurors", [])],
                "findings": [{k: f.get(k) for k in ("file", "line", "severity", "issue",
                                                     "support", "jurors", "level", "disputed")}
                             for f in res.get("findings", [])],
                "requested_by": jury.get("requested_by", ""),
            }

        human = [d for d in decisions if d["decision"] == "approved"
                 and d["role"] != "automation"]
        automated = [d for d in decisions if d["decision"] == "approved"
                     and d["role"] == "automation"]
        return {
            "schema": SCHEMA,
            "workflow": {"id": wf["id"], "state": wf["state"], "branch": wf.get("branch"),
                         "created_at": _iso(wf.get("created_at")),
                         "attempts": wf.get("attempts") or 0,
                         "error": (wf.get("error") or "")[:1000] or None},
            "repository": {"id": repo.get("id"), "name": repo.get("name"),
                           "url": repo.get("url") or None,
                           "default_branch": repo.get("default_branch")},
            "request": {"goal": wf["goal"],
                        "ticket_sha256": sha256_text(ticket["content"]) if ticket else None,
                        "context_sources": [{"kind": s.get("kind"), "ref": s.get("ref")
                                             or s.get("id") or s.get("url")}
                                            for s in wf.get("context_sources") or []]},
            "plan": {"summary": plan.get("summary"),
                     "files_to_change": [{"path": f.get("path"), "action": f.get("action"),
                                          "reason": f.get("reason")}
                                         for f in plan.get("files_to_change", [])],
                     "risks": plan.get("risks", []),
                     "test_strategy": plan.get("test_strategy"),
                     "estimated_complexity": plan.get("estimated_complexity"),
                     "confidence": plan.get("confidence")} if plan else None,
            "change": {"diff_sha256": sha256_text(diff), "files": files,
                       "lines_added": sum(f["added"] for f in files),
                       "lines_deleted": sum(f["deleted"] for f in files),
                       "diff": diff if include_diff and len(diff) <= MAX_EMBEDDED_DIFF
                       else None,
                       "diff_embedded": include_diff and len(diff) <= MAX_EMBEDDED_DIFF}
            if diff else None,
            "validation": {"passed": validation.get("passed"),
                           "steps": [{"step": s.get("step"), "ok": s.get("ok"),
                                      "skipped": s.get("skipped", False)}
                                     for s in validation.get("steps", [])]}
            if validation else None,
            "review": {"verdict": review.get("verdict"), "score": review.get("score"),
                       "summary": review.get("summary"),
                       "findings": [{k: f.get(k) for k in ("severity", "category", "file",
                                                            "line", "issue")}
                                    for f in review.get("findings", [])]} if review else None,
            "jury": jury_view,
            "blast_radius": {"plan": impact_view(impact.get("plan")),
                             "diff": impact_view(impact.get("diff"))},
            "models": [{k: m.get(k) for k in ("step", "provider", "model")}
                       for m in self.workflows.models(wf_id)],
            "oversight": {
                "decisions": [{"gate": d["gate"], "decision": d["decision"],
                               "actor": d["actor"], "role": d["role"],
                               "note": d["note"] or None, "at": _iso(d["ts"])}
                              for d in decisions],
                "human_approvals": len(human), "automated_approvals": len(automated),
                "gates_passed_by_humans": sorted({d["gate"] for d in human}),
                "gates_passed_by_automation": sorted({d["gate"] for d in automated}),
            },
            "timeline": [{"at": _iso(t["ts"]), "from": t["from_state"], "to": t["to_state"],
                          "detail": t["detail"]} for t in wf.get("timeline", [])],
            "pull_request": ({"title": (pr.get("content") or {}).get("title"),
                              "url": (pr.get("created") or {}).get("url") or None,
                              "number": (pr.get("created") or {}).get("number")}
                             if pr else None),
        }

    # -- issuing ------------------------------------------------------------
    def issue(self, wf_id: str, reason: str = "on request", include_diff: bool = True) -> dict:
        """Sign and ledger the workflow's current evidence. If nothing changed
        since the last pack for this workflow, that pack is returned as-is."""
        body = self.build_body(wf_id, include_diff=include_diff)
        body_sha = sha256_hex(canonical(body))
        with self._lock:
            last = self.db.query_one(
                "SELECT pack_json, body_sha256 FROM evidence_ledger WHERE workflow_id=? "
                "ORDER BY seq DESC LIMIT 1", (wf_id,))
            if last and last["body_sha256"] == body_sha:
                return json.loads(last["pack_json"])
            head = self.db.query_one(
                "SELECT seq, entry_hash FROM evidence_ledger ORDER BY seq DESC LIMIT 1")
            seq = (head["seq"] + 1) if head else 1
            prev = head["entry_hash"] if head else GENESIS
            now = time.time()
            payload = {**body, "issued": {
                "at": _iso(now), "reason": reason[:200],
                "by": {"product": self.get_brand() or "CodeForge", "version": self.version},
                "ledger": {"seq": seq, "prev": prev}}}
            message = canonical(payload)
            payload_sha = sha256_hex(message)
            pack = {"payload": payload, "signature": {
                **{k: v for k, v in self.signer.describe().items()
                   if k in ("alg", "key_id", "public_key")},
                "payload_sha256": payload_sha,
                "value": _b64(self.signer.sign(message)),
                "canonicalization": CANONICALIZATION}}
            self.db.execute(
                "INSERT INTO evidence_ledger (seq, workflow_id, body_sha256, payload_sha256, "
                "prev_hash, entry_hash, key_id, reason, pack_json, issued_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (seq, wf_id, body_sha, payload_sha, prev, entry_hash(prev, payload_sha),
                 self.signer.key_id, reason[:200], json.dumps(pack), now))
        return pack

    def latest(self, wf_id: str) -> dict | None:
        row = self.db.query_one("SELECT pack_json FROM evidence_ledger WHERE workflow_id=? "
                                "ORDER BY seq DESC LIMIT 1", (wf_id,))
        return json.loads(row["pack_json"]) if row else None

    def history(self, wf_id: str) -> list[dict]:
        return [dict(r) for r in self.db.query(
            "SELECT seq, payload_sha256, entry_hash, reason, issued_at FROM evidence_ledger "
            "WHERE workflow_id=? ORDER BY seq", (wf_id,))]

    def ledger(self, limit: int = 100) -> list[dict]:
        return [dict(r) for r in self.db.query(
            "SELECT l.seq, l.workflow_id, l.payload_sha256, l.entry_hash, l.reason, "
            "l.issued_at, l.key_id, w.goal, w.state FROM evidence_ledger l "
            "LEFT JOIN workflows w ON w.id = l.workflow_id ORDER BY l.seq DESC LIMIT ?",
            (limit,))]

    # -- verifying ----------------------------------------------------------
    def verify_ledger(self) -> dict:
        """Walk the whole chain. Any edited, deleted or reordered entry shows
        up as the first seq where the recomputed link disagrees."""
        prev, count, broken = GENESIS, 0, None
        expected_seq = None
        for row in self.db.query("SELECT seq, prev_hash, entry_hash, payload_sha256, "
                                 "pack_json FROM evidence_ledger ORDER BY seq"):
            count += 1
            problem = ""
            if expected_seq is not None and row["seq"] != expected_seq:
                problem = f"entries {expected_seq}–{row['seq'] - 1} are missing"
            elif row["prev_hash"] != prev:
                problem = "does not link to the previous entry"
            elif row["entry_hash"] != entry_hash(row["prev_hash"], row["payload_sha256"]):
                problem = "its hash does not match its contents"
            else:
                try:
                    pack = json.loads(row["pack_json"])
                    if sha256_hex(canonical(pack["payload"])) != row["payload_sha256"]:
                        problem = "the stored pack was modified"
                except (ValueError, KeyError):
                    problem = "the stored pack is unreadable"
            if problem:
                broken = {"seq": row["seq"], "problem": problem}
                break
            prev, expected_seq = row["entry_hash"], row["seq"] + 1
        return {"intact": broken is None, "entries": count, "head": prev if not broken else None,
                "broken_at": broken}

    def verify(self, pack: dict) -> dict:
        """Everything `verify_offline` checks, plus what only this server can:
        is the key ours, is the pack on the ledger, is the ledger intact, and
        has the workflow moved on since."""
        checks = verify_offline(pack, trusted_public_key=self.signer.public_key)
        for c in checks:
            if c["name"] == "signed by the expected key":
                c["name"] = "signed by this server"
                c["detail"] = (f"key {self.signer.key_id} is this server's evidence key"
                               if c["ok"] else "signed by a key this server does not hold")
        payload = _d(pack).get("payload")
        info: dict = {}
        if isinstance(payload, dict):
            ledger = _d(_d(payload.get("issued")).get("ledger"))
            try:                               # any JSON can be posted here
                seq = int(ledger.get("seq", -1))
            except (TypeError, ValueError):
                seq = -1
            row = self.db.query_one("SELECT payload_sha256, entry_hash FROM evidence_ledger "
                                    "WHERE seq=?", (seq,))
            digest = sha256_hex(canonical(payload))
            on_ledger = bool(row) and row["payload_sha256"] == digest
            checks.append({"name": "recorded on the ledger", "ok": on_ledger,
                           "critical": True,
                           "detail": f"ledger entry #{ledger.get('seq')}" if on_ledger else
                           "no ledger entry matches this pack — it was not issued here, or "
                           "the ledger was altered"})
            chain = self.verify_ledger()
            checks.append({"name": "ledger chain intact", "ok": chain["intact"],
                           "critical": True,
                           "detail": f"{chain['entries']} entries, every link verified"
                           if chain["intact"] else
                           f"broken at entry #{chain['broken_at']['seq']}: "
                           f"{chain['broken_at']['problem']}"})
            wf_id = (payload.get("workflow") or {}).get("id") \
                if isinstance(payload.get("workflow"), dict) else None
            if isinstance(wf_id, str) and wf_id:
                try:
                    current = self.build_body(
                        wf_id, include_diff=bool(_d(payload.get("change")).get(
                            "diff_embedded", True)))
                    body = {k: v for k, v in payload.items() if k != "issued"}
                    same = canonical(current) == canonical(body)
                    checks.append({"name": "matches the workflow today", "ok": same,
                                   "critical": False,
                                   "detail": "nothing has changed since this pack was issued"
                                   if same else "the workflow has changed since — a newer "
                                   "pack supersedes this one"})
                except KeyError:
                    checks.append({"name": "matches the workflow today", "ok": False,
                                   "critical": False,
                                   "detail": "the workflow no longer exists on this server"})
            info = {"workflow_id": wf_id, "issued_at": _d(payload.get("issued")).get("at"),
                    "seq": ledger.get("seq")}
        valid = all(c["ok"] for c in checks if c["critical"])
        return {"valid": valid, "checks": checks, **info,
                "key_id": _d(_d(pack).get("signature")).get("key_id")}

    # -- rendering ----------------------------------------------------------
    def render_html(self, pack: dict, verification: dict | None = None) -> str:
        return render_html(pack, verification)


# ---------------------------------------------------------------------------
# PR trust report
# ---------------------------------------------------------------------------
def trust_report_markdown(pack: dict) -> str:
    """A compact trust report for a pull-request description, built from a
    signed pack: what the change can reach, what the jury said, who approved
    it, which models did the work — and the hashes that tie the PR to the
    evidence, so a reviewer on the forge can check it."""
    p = pack.get("payload", {})
    sig = pack.get("signature", {})
    rows: list[tuple[str, str]] = []
    br = (p.get("blast_radius") or {}).get("diff") or (p.get("blast_radius") or {}).get("plan")
    if br:
        t = br.get("totals", {})
        rows.append(("Blast radius",
                     f"**{br['risk'].get('score')}/100 ({br['risk'].get('level')})** — "
                     f"{t.get('direct', 0)} direct dependents, {t.get('transitive', 0)} files "
                     f"reached, {t.get('tests', 0)} test files reach it"
                     + (f"; untested: {', '.join(f'`{u}`' for u in br.get('untested', [])[:3])}"
                        if br.get("untested") else "")))
    review = p.get("review") or {}
    if review:
        rows.append(("Agent review", f"{review.get('verdict')} ({review.get('score')}/10), "
                                     f"{len(review.get('findings', []))} finding(s)"))
    jury = p.get("jury") or {}
    if jury:
        rows.append(("Review jury", f"{str(jury.get('consensus', '')).replace('_', ' ')} — "
                                    f"{jury.get('headline', '')} "
                                    f"({len(jury.get('jurors', []))} jurors, "
                                    f"{len(jury.get('vendors', []))} vendor(s))"))
    val = p.get("validation") or {}
    if val:
        def outcome(step: dict) -> str:
            return "skipped" if step.get("skipped") else "ok" if step.get("ok") else "FAILED"
        steps = ", ".join(f"{s['step']} {outcome(s)}" for s in val.get("steps", []))
        rows.append(("Validation", f"{'passed' if val.get('passed') else 'FAILED'}"
                                   + (f" ({steps})" if steps else "")))
    decisions = (p.get("oversight") or {}).get("decisions", [])
    if decisions:
        rows.append(("Human oversight", "; ".join(
            f"{d['gate']} {d['decision']} by {d['actor']}"
            + (f" ({d['role']})" if d.get("role") else "") for d in decisions)))
    models = p.get("models") or []
    if models:
        seen: dict[str, str] = {}
        for m in models:
            seen.setdefault(m["step"], f"{m['provider']}/{m['model']}" if m.get("model")
                            else m["provider"])
        rows.append(("Models", " · ".join(f"{k}: `{v}`" for k, v in seen.items())))
    ledger = (p.get("issued") or {}).get("ledger") or {}
    rows.append(("Evidence", f"pack #{ledger.get('seq')} · payload sha256 "
                             f"`{str(sig.get('payload_sha256', ''))[:16]}…` · "
                             f"{sig.get('alg')} key `{sig.get('key_id')}` · diff sha256 "
                             f"`{str((p.get('change') or {}).get('diff_sha256', ''))[:16]}…`"))
    table = "\n".join(f"| {k} | {v.replace('|', '/')} |" for k, v in rows)
    return ("## Trust report\n\n| | |\n|---|---|\n" + table + "\n\n"
            "<sub>Verify the full signed evidence pack offline with "
            "`python -m codeforge.trust.evidence verify pack.json`, or on the issuing "
            "server at `POST /api/evidence/verify`.</sub>")


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
def _e(value) -> str:
    return html.escape("" if value is None else str(value))


_CSS = """
:root { --fg:#1a1d23; --muted:#5b6270; --line:#e3e6eb; --bg:#fff; --soft:#f5f7fa;
  --green:#15803d; --red:#b42318; --amber:#b45309; --accent:#4f46e5; }
@media (prefers-color-scheme: dark) { :root { --fg:#e8eaee; --muted:#9aa3b2;
  --line:#2c313a; --bg:#14171c; --soft:#1b1f26; --green:#4ade80; --red:#f87171;
  --amber:#fbbf24; --accent:#a5b4fc; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
  font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 24px; margin: 4px 0 6px; letter-spacing: -0.01em; }
h2 { font-size: 15px; margin: 28px 0 10px; text-transform: uppercase;
  letter-spacing: .06em; color: var(--muted); }
.kicker { color: var(--muted); font-size: 12px; text-transform: uppercase;
  letter-spacing: .08em; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 10px; }
.card { border:1px solid var(--line); border-radius: 10px; padding: 12px 14px;
  background: var(--soft); }
.card .v { font-size: 20px; font-weight: 700; }
.card .l { color: var(--muted); font-size: 12px; }
.ok { color: var(--green); } .bad { color: var(--red); } .warn { color: var(--amber); }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line);
  vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 12px; }
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
pre { background: var(--soft); border: 1px solid var(--line); border-radius: 8px;
  padding: 10px; overflow-x: auto; white-space: pre; }
.add { color: var(--green); } .del { color: var(--red); } .hunk { color: var(--accent); }
.pill { display:inline-block; padding: 1px 8px; border-radius: 999px; font-size: 12px;
  border: 1px solid var(--line); background: var(--bg); }
.checks li { margin: 3px 0; list-style: none; }
.checks { padding-left: 0; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; word-break: break-all;
  font-size: 12px; }
details summary { cursor: pointer; color: var(--muted); }
footer { margin-top: 36px; color: var(--muted); font-size: 12px; }
@media print { details { display: block; } details > summary { display: none; } }
"""


def _diff_html(diff: str) -> str:
    out = []
    for line in diff.splitlines():
        cls = ("hunk" if line.startswith("@@") else
               "add" if line.startswith("+") and not line.startswith("+++") else
               "del" if line.startswith("-") and not line.startswith("---") else "")
        out.append(f'<span class="{cls}">{_e(line)}</span>' if cls else _e(line))
    return "\n".join(out)


def render_html(pack: dict, verification: dict | None = None) -> str:
    """A human-readable, printable rendering of a pack. Self-contained: no
    scripts, no external requests — safe to save, mail or attach to a PR."""
    p = pack.get("payload", {})
    sig = pack.get("signature", {})
    wf, req = p.get("workflow") or {}, p.get("request") or {}
    br = (p.get("blast_radius") or {}).get("diff") or (p.get("blast_radius") or {}).get("plan")
    review, jury = p.get("review") or {}, p.get("jury") or {}
    val, ov = p.get("validation") or {}, p.get("oversight") or {}
    change = p.get("change") or {}
    issued = p.get("issued") or {}
    brand = _e(((issued.get("by") or {}).get("product")) or "CodeForge")

    def card(value, label, cls=""):
        return (f'<div class="card"><div class="v {cls}">{_e(value)}</div>'
                f'<div class="l">{_e(label)}</div></div>')

    risk_cls = {"low": "ok", "medium": "warn", "high": "bad"}.get((br or {}).get(
        "risk", {}).get("level", ""), "")
    cards = [
        card(wf.get("state", "?").lower(), "workflow outcome",
             "ok" if wf.get("state") == "COMPLETED" else "warn"),
        card(f"{br['risk']['score']}/100 {br['risk']['level']}" if br else "—",
             "blast radius", risk_cls),
        card(review.get("verdict", "—"), f"review (score {review.get('score', '—')})",
             "ok" if review.get("verdict") == "approve" else "bad" if review else ""),
        card(jury.get("consensus", "not convened").replace("_", " ") if jury else
             "not convened", f"jury ({len(jury.get('jurors', []))} jurors, "
             f"{len(jury.get('vendors', []))} vendors)" if jury else "jury",
             "ok" if jury.get("consensus") == "approve" else "warn" if jury else ""),
        card("passed" if val.get("passed") else "failed" if val else "—", "validation",
             "ok" if val.get("passed") else "bad" if val else ""),
        card(f"{ov.get('human_approvals', 0)} human · {ov.get('automated_approvals', 0)} auto",
             "gate approvals"),
    ]

    # The CSP is in the document itself, not only a response header: the UI
    # opens packs through a blob: URL, which inherits the app's origin, and a
    # pack can be any JSON someone uploads. With no script source allowed, a
    # field that slipped past escaping still cannot run.
    parts = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evidence pack · {_e(req.get('goal', ''))[:80]}</title><style>{_CSS}</style></head>
<body><main>
<div class="kicker">{brand} evidence pack · {_e(p.get('schema'))}</div>
<h1>{_e(req.get('goal'))}</h1>
<div class="kicker">workflow {_e(wf.get('id'))} · {_e((p.get('repository') or {}).get('name'))}
 · issued {_e(issued.get('at'))} ({_e(issued.get('reason'))})</div>"""]

    if verification is not None:
        mark = ("<span class='ok'>✓ verified</span>" if verification.get("valid")
                else "<span class='bad'>✗ verification failed</span>")
        items = "".join(
            f"<li>{'✓' if c['ok'] else ('✗' if c['critical'] else '•')} <b>{_e(c['name'])}</b>"
            f" — <span style='color:var(--muted)'>{_e(c['detail'])}</span></li>"
            for c in verification.get("checks", []))
        parts.append(f"<h2>Integrity</h2><p style='font-size:16px'>{mark}</p>"
                     f"<ul class='checks'>{items}</ul>")

    parts.append(f"<h2>Summary</h2><div class='grid'>{''.join(cards)}</div>")

    if jury:
        parts.append(f"<p><b>Jury:</b> {_e(jury.get('headline'))}"
                     + ("" if jury.get("judged_this_diff", True) else
                        " <span class='warn'>(judged an earlier version of the diff)</span>")
                     + "</p>")
    if br:
        reasons = "".join(f"<li>{_e(r)}</li>" for r in br["risk"].get("reasons", []))
        parts.append(f"<h2>Blast radius</h2><p>{_e(br['totals'].get('direct', 0))} files "
                     f"depend directly on the change, {_e(br['totals'].get('transitive', 0))} "
                     f"transitively; {_e(br['totals'].get('tests', 0))} test files reach it."
                     f"</p><ul>{reasons}</ul>")

    rows = "".join(
        f"<tr><td>{_e(d['gate'])}</td><td class='{'ok' if d['decision'] == 'approved' else 'bad'}'>"
        f"{_e(d['decision'])}</td><td>{_e(d['actor'])}</td><td>{_e(d['role'] or '—')}</td>"
        f"<td>{_e(d['at'])}</td><td>{_e(d.get('note') or '')}</td></tr>"
        for d in ov.get("decisions", []))
    parts.append("<h2>Human oversight</h2>" + (
        f"<table><tr><th>Gate</th><th>Decision</th><th>By</th><th>Role</th><th>When</th>"
        f"<th>Note</th></tr>{rows}</table>" if rows else "<p>No gate decisions recorded.</p>"))

    models = "".join(f"<tr><td>{_e(m['step'])}</td><td>{_e(m['provider'])}</td>"
                     f"<td>{_e(m['model'])}</td></tr>" for m in p.get("models", []))
    jurors = "".join(f"<tr><td>jury</td><td>{_e(j['provider'])}</td><td>{_e(j['model'])}"
                     f" <span class='pill'>{_e(j['vendor'])}</span> → {_e(j.get('verdict') or j['status'])}"
                     f"</td></tr>" for j in jury.get("jurors", []))
    if models or jurors:
        parts.append("<h2>Models (provenance)</h2><table><tr><th>Step</th><th>Provider</th>"
                     f"<th>Model</th></tr>{models}{jurors}</table>")

    plan = p.get("plan") or {}
    if plan:
        files = "".join(f"<li><code>{_e(f['path'])}</code> — {_e(f.get('action'))}: "
                        f"{_e(f.get('reason'))}</li>" for f in plan.get("files_to_change", []))
        parts.append(f"<h2>Plan</h2><p>{_e(plan.get('summary'))}</p><ul>{files}</ul>")

    findings = review.get("findings", [])
    jf = jury.get("findings", [])
    if findings or jf:
        rows = "".join(f"<tr><td>{_e(f.get('severity'))}</td><td><code>{_e(f.get('file'))}"
                       f"{':' + _e(f['line']) if f.get('line') else ''}</code></td>"
                       f"<td>{_e(f.get('issue'))}</td><td>review</td></tr>" for f in findings)
        rows += "".join(f"<tr><td>{_e(f.get('severity'))}</td><td><code>{_e(f.get('file'))}"
                        f"{':' + _e(f['line']) if f.get('line') else ''}</code></td>"
                        f"<td>{_e(f.get('issue'))}</td><td>jury · {_e(f.get('support'))}/"
                        f"{len(jury.get('jurors', []))} {_e(f.get('level'))}"
                        f"{' · disputed' if f.get('disputed') else ''}</td></tr>" for f in jf)
        parts.append("<h2>Findings</h2><table><tr><th>Severity</th><th>Where</th>"
                     f"<th>Issue</th><th>Source</th></tr>{rows}</table>")

    if change:
        files = "".join(f"<tr><td><code>{_e(f['path'])}</code></td><td>{_e(f['status'])}</td>"
                        f"<td class='add'>+{_e(f['added'])}</td><td class='del'>−{_e(f['deleted'])}</td>"
                        f"</tr>" for f in change.get("files", []))
        parts.append(f"<h2>Change</h2><table><tr><th>File</th><th>Status</th><th>+</th>"
                     f"<th>−</th></tr>{files}</table>"
                     f"<p class='mono'>diff sha256 {_e(change.get('diff_sha256'))}</p>")
        if change.get("diff"):
            parts.append(f"<details><summary>Full diff</summary><pre>"
                         f"{_diff_html(change['diff'])}</pre></details>")

    tl = "".join(f"<tr><td>{_e(t['at'])}</td><td>{_e(t['to'])}</td><td>{_e(t['detail'])}</td></tr>"
                 for t in p.get("timeline", []))
    if tl:
        parts.append(f"<h2>Timeline</h2><details><summary>{len(p.get('timeline', []))} "
                     f"transitions</summary><table>{tl}</table></details>")

    ledger = issued.get("ledger") or {}
    parts.append(f"""<h2>Signature</h2><table>
<tr><th>Algorithm</th><td>{_e(sig.get('alg'))}</td></tr>
<tr><th>Key id</th><td class="mono">{_e(sig.get('key_id'))}</td></tr>
<tr><th>Public key</th><td class="mono">{_e(sig.get('public_key'))}</td></tr>
<tr><th>Payload sha256</th><td class="mono">{_e(sig.get('payload_sha256'))}</td></tr>
<tr><th>Signature</th><td class="mono">{_e(sig.get('value'))}</td></tr>
<tr><th>Ledger</th><td class="mono">entry #{_e(ledger.get('seq'))} · previous
 {_e(ledger.get('prev'))}</td></tr>
</table>
<footer>Verify offline: save the JSON pack and run
<code>python -m codeforge.trust.evidence verify pack.json</code>, or POST it to
<code>/api/evidence/verify</code> on the issuing server. The signature covers the
canonical JSON of <code>payload</code> ({_e(sig.get('canonicalization'))}).</footer>
</main></body></html>""")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# offline CLI: python -m codeforge.trust.evidence verify pack.json [--key <b64>]
# ---------------------------------------------------------------------------
def _main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] != "verify":
        print("usage: python -m codeforge.trust.evidence verify PACK.json "
              "[--key BASE64_PUBLIC_KEY]", file=sys.stderr)
        return 2
    pack = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    key = None
    if "--key" in argv:
        key = _unb64(argv[argv.index("--key") + 1])
    checks = verify_offline(pack, trusted_public_key=key)
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['name']}: {c['detail']}")
    sig = pack.get("signature") or {}
    if key is None and sig.get("public_key"):
        fp = sha256_hex(_unb64(sig["public_key"]))
        print(f"note  signer fingerprint {fp} — compare with the issuing server's "
              "GET /api/evidence/public-key (or pass --key) to confirm who signed it")
    ok = all(c["ok"] for c in checks if c["critical"])
    print("VALID" if ok else "INVALID")
    return 0 if ok else 1


if __name__ == "__main__":                              # pragma: no cover
    raise SystemExit(_main(sys.argv[1:]))
