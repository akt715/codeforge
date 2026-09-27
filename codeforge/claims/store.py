"""SQLite persistence for claims. Schema lives in `codeforge/db.py`.

Two properties of this store are relied on elsewhere and must not be relaxed.

**Extractions are append-only.** A reviewer correction writes version N+1; no
code path UPDATEs an extraction row. That is what makes the history reviewable
and a rollback possible — an extraction you can overwrite is an extraction
nobody can audit. `save_extraction` computes the next version inside the write
and there is no `update_extraction` to call by mistake.

**Approvals are records, not flags.** `has_approval` reads the table rather
than any cached state on the claim, so the commit gate cannot be satisfied by a
stale in-memory value or by a status column somebody set optimistically.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid

from codeforge.claims.schemas import (Classification, ClaimExtraction, ClaimStatus,
                                      ExtractedDocument, ValidationIssue)
from codeforge.db import Database

log = logging.getLogger("codeforge.claims.store")

#: Columns a caller may change on a claim row. An allow-list rather than
#: interpolating whatever keys arrive: `update_claim` builds SQL from the key
#: names, and an unchecked key there is a SQL injection.
UPDATABLE_CLAIM_FIELDS = frozenset({
    "status", "review_level", "queue", "policy_number", "claim_number",
    "claimant_name", "incident_date", "incident_type", "estimated_damage",
    "overall_confidence", "assigned_to", "external_id",
})


def _row(row: sqlite3.Row | None) -> dict | None:
    return dict(row) if row is not None else None


def _rows(rows) -> list[dict]:
    return [dict(r) for r in rows]


def _json(value) -> str:
    return json.dumps(value, default=str)


def _unjson(text: str | None, fallback):
    if not text:
        return fallback
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return fallback


class ClaimStore:
    def __init__(self, db: Database):
        self.db = db

    # ---------------- claims --------------------------------------------
    def create_claim(self, *, channel: str, external_id: str = "", body: str = "",
                     status: str = ClaimStatus.RECEIVED.value,
                     claim_id: str = "") -> dict:
        claim_id = claim_id or uuid.uuid4().hex[:12]
        now = time.time()
        self.db.execute(
            "INSERT INTO claims (id, external_id, channel, status, review_level, queue,"
            " policy_number, claim_number, claimant_name, incident_date, incident_type,"
            " estimated_damage, overall_confidence, assigned_to, created_at, updated_at,"
            " submitted_body) VALUES (?,?,?,?,'','','','','','','',0,0,'',?,?,?)",
            (claim_id, external_id, channel, status, now, now, body))
        return self.get_claim(claim_id)  # type: ignore[return-value]

    def get_claim(self, claim_id: str) -> dict | None:
        return _row(self.db.query_one("SELECT * FROM claims WHERE id = ?", (claim_id,)))

    def update_claim(self, claim_id: str, **changes) -> dict | None:
        changes = {k: v for k, v in changes.items()
                   if k in UPDATABLE_CLAIM_FIELDS and v is not None}
        if not changes:
            return self.get_claim(claim_id)
        assignments = ", ".join(f"{k} = ?" for k in changes)
        self.db.execute(f"UPDATE claims SET {assignments}, updated_at = ? WHERE id = ?",
                        (*changes.values(), time.time(), claim_id))
        return self.get_claim(claim_id)

    def list_claims(self, *, status: str = "", review_level: str = "", queue: str = "",
                    q: str = "", limit: int = 50, offset: int = 0) -> list[dict]:
        clauses, params = [], []
        for column, value in (("status", status), ("review_level", review_level),
                              ("queue", queue)):
            if value:
                clauses.append(f"{column} = ?")
                params.append(value)
        if q:
            # Free-text across the identifying columns only. The document text
            # is deliberately not searched here: that is a retrieval problem,
            # and a LIKE over every OCR blob would be both slow and misleading.
            clauses.append("(policy_number LIKE ? OR claim_number LIKE ? OR "
                           "claimant_name LIKE ? OR external_id LIKE ?)")
            params.extend([f"%{q}%"] * 4)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([max(1, min(limit, 500)), max(0, offset)])
        return _rows(self.db.query(
            f"SELECT * FROM claims {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            tuple(params)))

    def delete_claim(self, claim_id: str) -> bool:
        """Hard delete, children first (SQLite has foreign_keys=ON but no
        ON DELETE CASCADE declared on these tables — an accidental cascade on a
        claims book is worse than an explicit sweep)."""
        for table in ("claim_comments", "claim_audit", "claim_exceptions",
                      "claim_approvals", "claim_classifications", "claim_issues",
                      "claim_extractions", "claim_documents"):
            self.db.execute(f"DELETE FROM {table} WHERE claim_id = ?", (claim_id,))
        cursor = self.db.execute("DELETE FROM claims WHERE id = ?", (claim_id,))
        return cursor.rowcount > 0

    # ---------------- documents -----------------------------------------
    def save_document(self, claim_id: str, doc: ExtractedDocument) -> str:
        row_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO claim_documents (id, claim_id, filename, media_type, doc_type,"
            " page_count, confidence, engine, text, warnings, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (row_id, claim_id, doc.filename, doc.media_type, doc.doc_type.value,
             doc.page_count, doc.confidence, doc.engine, doc.full_text,
             _json(doc.warnings), time.time()))
        return row_id

    def save_documents(self, claim_id: str, docs: list[ExtractedDocument]) -> list[str]:
        return [self.save_document(claim_id, doc) for doc in docs]

    def list_documents(self, claim_id: str) -> list[dict]:
        rows = _rows(self.db.query(
            "SELECT * FROM claim_documents WHERE claim_id = ? ORDER BY created_at", (claim_id,)))
        for row in rows:
            row["warnings"] = _unjson(row.get("warnings"), [])
        return rows

    # ---------------- extractions (append-only) --------------------------
    def save_extraction(self, claim_id: str, extraction: ClaimExtraction) -> dict:
        """Write a NEW extraction version. Never an UPDATE — see module docstring."""
        version = self.next_extraction_version(claim_id)
        row_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO claim_extractions (id, claim_id, version, payload,"
            " overall_confidence, prompt_version, model, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (row_id, claim_id, version, extraction.model_dump_json(),
             extraction.overall_confidence, extraction.prompt_version,
             extraction.model, time.time()))
        return {"id": row_id, "claim_id": claim_id, "version": version}

    def next_extraction_version(self, claim_id: str) -> int:
        row = self.db.query_one(
            "SELECT MAX(version) AS v FROM claim_extractions WHERE claim_id = ?", (claim_id,))
        return int((row["v"] if row and row["v"] is not None else 0)) + 1

    def latest_extraction(self, claim_id: str) -> dict | None:
        return _row(self.db.query_one(
            "SELECT * FROM claim_extractions WHERE claim_id = ? "
            "ORDER BY version DESC LIMIT 1", (claim_id,)))

    def get_extraction(self, extraction_id: str) -> dict | None:
        return _row(self.db.query_one(
            "SELECT * FROM claim_extractions WHERE id = ?", (extraction_id,)))

    def list_extractions(self, claim_id: str) -> list[dict]:
        return _rows(self.db.query(
            "SELECT * FROM claim_extractions WHERE claim_id = ? ORDER BY version",
            (claim_id,)))

    def load_extraction(self, claim_id: str) -> ClaimExtraction | None:
        """The latest version, rehydrated into the model.

        A payload that no longer parses (schema changed under an old row) is
        logged and treated as absent rather than raised: an unreadable historic
        extraction must not make the claim itself unopenable.
        """
        row = self.latest_extraction(claim_id)
        if not row:
            return None
        try:
            return ClaimExtraction.model_validate_json(row["payload"])
        except Exception as exc:                       # noqa: BLE001 — see docstring
            log.warning("extraction %s for claim %s is unreadable: %s",
                        row["id"], claim_id, exc)
            return None

    # ---------------- issues --------------------------------------------
    def save_issues(self, claim_id: str, extraction_id: str,
                    issues: list[ValidationIssue]) -> int:
        """Replace this claim's open issues with the ones just produced.

        Issues describe the *current* state of a claim, so a re-validation
        after a correction must not leave the problems it fixed on the record.
        Resolved rows are kept (`resolved = 1`) rather than deleted, which is
        what lets the UI show "you fixed this" instead of the issue silently
        vanishing.
        """
        self.db.execute("UPDATE claim_issues SET resolved = 1 WHERE claim_id = ? "
                        "AND resolved = 0", (claim_id,))
        now = time.time()
        self.db.executemany(
            "INSERT INTO claim_issues (id, claim_id, extraction_id, code, severity, field,"
            " message, detail, source, resolved, created_at) VALUES (?,?,?,?,?,?,?,?,?,0,?)",
            [(uuid.uuid4().hex[:12], claim_id, extraction_id, i.code, i.severity.value,
              i.field, i.message, _json(i.detail), i.source, now) for i in issues])
        return len(issues)

    def list_issues(self, claim_id: str, *, include_resolved: bool = False) -> list[dict]:
        sql = "SELECT * FROM claim_issues WHERE claim_id = ?"
        if not include_resolved:
            sql += " AND resolved = 0"
        rows = _rows(self.db.query(sql + " ORDER BY created_at DESC", (claim_id,)))
        for row in rows:
            row["detail"] = _unjson(row.get("detail"), {})
        return rows

    # ---------------- classification ------------------------------------
    def save_classification(self, claim_id: str, classification: Classification) -> str:
        row_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO claim_classifications (id, claim_id, payload, created_at)"
            " VALUES (?,?,?,?)",
            (row_id, claim_id, classification.model_dump_json(), time.time()))
        return row_id

    def latest_classification(self, claim_id: str) -> dict | None:
        row = _row(self.db.query_one(
            "SELECT * FROM claim_classifications WHERE claim_id = ? "
            "ORDER BY created_at DESC LIMIT 1", (claim_id,)))
        if row:
            row["payload"] = _unjson(row.get("payload"), {})
        return row

    # ---------------- approvals -----------------------------------------
    def request_approval(self, claim_id: str, gate: str) -> dict:
        """Open a pending gate. Idempotent per (claim, gate): re-running the
        pipeline must not stack up duplicate approval requests for a human to
        wade through."""
        existing = self.db.query_one(
            "SELECT * FROM claim_approvals WHERE claim_id = ? AND gate = ? "
            "AND status = 'pending'", (claim_id, gate))
        if existing:
            return dict(existing)
        row_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO claim_approvals (id, claim_id, gate, status, actor, note,"
            " requested_at, decided_at) VALUES (?,?,?,'pending','','',?,NULL)",
            (row_id, claim_id, gate, time.time()))
        return dict(self.db.query_one("SELECT * FROM claim_approvals WHERE id = ?", (row_id,)))

    def decide_approval(self, claim_id: str, gate: str, *, status: str, actor: str,
                        note: str = "") -> dict:
        """Record a human decision. Always inserts when no pending row exists,
        so an out-of-band approval (an adjuster acting before the pipeline got
        there) is still a first-class record rather than being dropped."""
        if status not in ("approved", "rejected"):
            raise ValueError(f"approval status must be approved|rejected, got {status!r}")
        pending = self.db.query_one(
            "SELECT * FROM claim_approvals WHERE claim_id = ? AND gate = ? "
            "AND status = 'pending' ORDER BY requested_at LIMIT 1", (claim_id, gate))
        now = time.time()
        if pending is None:
            row_id = uuid.uuid4().hex[:12]
            self.db.execute(
                "INSERT INTO claim_approvals (id, claim_id, gate, status, actor, note,"
                " requested_at, decided_at) VALUES (?,?,?,?,?,?,?,?)",
                (row_id, claim_id, gate, status, actor, note, now, now))
        else:
            row_id = pending["id"]
            self.db.execute(
                "UPDATE claim_approvals SET status = ?, actor = ?, note = ?, decided_at = ?"
                " WHERE id = ?", (status, actor, note, now, row_id))
        return dict(self.db.query_one("SELECT * FROM claim_approvals WHERE id = ?", (row_id,)))

    def has_approval(self, claim_id: str, gate: str) -> bool:
        """The commit gate's single source of truth. Reads the table every
        time — never a cached flag."""
        return self.db.query_one(
            "SELECT 1 FROM claim_approvals WHERE claim_id = ? AND gate = ? "
            "AND status = 'approved' LIMIT 1", (claim_id, gate)) is not None

    def approval_for(self, claim_id: str, gate: str) -> dict | None:
        return _row(self.db.query_one(
            "SELECT * FROM claim_approvals WHERE claim_id = ? AND gate = ? "
            "AND status = 'approved' ORDER BY decided_at DESC LIMIT 1", (claim_id, gate)))

    def list_approvals(self, claim_id: str) -> list[dict]:
        return _rows(self.db.query(
            "SELECT * FROM claim_approvals WHERE claim_id = ? ORDER BY requested_at",
            (claim_id,)))

    # ---------------- exceptions ----------------------------------------
    def open_exception(self, claim_id: str, *, code: str, stage: str, message: str = "",
                       detail: dict | None = None, attempts: int = 0) -> dict:
        row_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO claim_exceptions (id, claim_id, code, stage, message, detail,"
            " attempts, status, created_at, resolved_at) VALUES (?,?,?,?,?,?,?,'open',?,NULL)",
            (row_id, claim_id, code, stage, message[:2000], _json(detail or {}),
             attempts, time.time()))
        return self.get_exception(row_id)  # type: ignore[return-value]

    def get_exception(self, exception_id: str) -> dict | None:
        row = _row(self.db.query_one("SELECT * FROM claim_exceptions WHERE id = ?",
                                     (exception_id,)))
        if row:
            row["detail"] = _unjson(row.get("detail"), {})
        return row

    def resolve_exception(self, exception_id: str) -> dict | None:
        self.db.execute(
            "UPDATE claim_exceptions SET status = 'resolved', resolved_at = ? WHERE id = ?",
            (time.time(), exception_id))
        return self.get_exception(exception_id)

    def list_exceptions(self, *, status: str = "", claim_id: str = "",
                        limit: int = 100) -> list[dict]:
        clauses, params = [], []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if claim_id:
            clauses.append("claim_id = ?")
            params.append(claim_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 500)))
        rows = _rows(self.db.query(
            f"SELECT * FROM claim_exceptions {where} ORDER BY created_at DESC LIMIT ?",
            tuple(params)))
        for row in rows:
            row["detail"] = _unjson(row.get("detail"), {})
        return rows

    # ---------------- audit ---------------------------------------------
    def record_audit(self, claim_id: str, *, stage: str, action: str = "",
                     actor: str = "system", model: str = "", prompt_version: str = "",
                     confidence: float = 0.0, detail: dict | None = None,
                     duration_ms: int = 0) -> str:
        row_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO claim_audit (id, claim_id, stage, action, actor, model,"
            " prompt_version, confidence, detail, duration_ms, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (row_id, claim_id, stage, action, actor, model, prompt_version,
             float(confidence), _json(detail or {}), int(duration_ms), time.time()))
        return row_id

    def list_audit(self, claim_id: str, limit: int = 200) -> list[dict]:
        """Newest first — an operator opening a claim wants the last thing that
        happened, not the first."""
        rows = _rows(self.db.query(
            "SELECT * FROM claim_audit WHERE claim_id = ? ORDER BY created_at DESC LIMIT ?",
            (claim_id, max(1, min(limit, 1000)))))
        for row in rows:
            row["detail"] = _unjson(row.get("detail"), {})
        return rows

    def search_audit(self, *, claim_id: str = "", stage: str = "", actor: str = "",
                     since: float = 0.0, limit: int = 200) -> list[dict]:
        clauses, params = [], []
        for column, value in (("claim_id", claim_id), ("stage", stage), ("actor", actor)):
            if value:
                clauses.append(f"{column} = ?")
                params.append(value)
        if since:
            clauses.append("created_at >= ?")
            params.append(since)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 1000)))
        rows = _rows(self.db.query(
            f"SELECT * FROM claim_audit {where} ORDER BY created_at DESC LIMIT ?",
            tuple(params)))
        for row in rows:
            row["detail"] = _unjson(row.get("detail"), {})
        return rows

    # ---------------- comments ------------------------------------------
    def add_comment(self, claim_id: str, actor: str, body: str) -> dict:
        row_id = uuid.uuid4().hex[:12]
        self.db.execute(
            "INSERT INTO claim_comments (id, claim_id, actor, body, created_at)"
            " VALUES (?,?,?,?,?)", (row_id, claim_id, actor, body[:8000], time.time()))
        return dict(self.db.query_one("SELECT * FROM claim_comments WHERE id = ?", (row_id,)))

    def list_comments(self, claim_id: str) -> list[dict]:
        return _rows(self.db.query(
            "SELECT * FROM claim_comments WHERE claim_id = ? ORDER BY created_at",
            (claim_id,)))

    # ---------------- dashboard -----------------------------------------
    def stats(self) -> dict:
        by_status = {r["status"]: r["n"] for r in self.db.query(
            "SELECT status, COUNT(*) AS n FROM claims GROUP BY status")}
        by_review = {r["review_level"]: r["n"] for r in self.db.query(
            "SELECT review_level, COUNT(*) AS n FROM claims "
            "WHERE review_level != '' GROUP BY review_level")}
        by_queue = {r["queue"]: r["n"] for r in self.db.query(
            "SELECT queue, COUNT(*) AS n FROM claims WHERE queue != '' GROUP BY queue")}
        top_issues = {r["code"]: r["n"] for r in self.db.query(
            "SELECT code, COUNT(*) AS n FROM claim_issues WHERE resolved = 0 "
            "GROUP BY code ORDER BY n DESC LIMIT 10")}
        total = self.db.query_one("SELECT COUNT(*) AS n FROM claims")
        open_exceptions = self.db.query_one(
            "SELECT COUNT(*) AS n FROM claim_exceptions WHERE status = 'open'")
        # Claims waiting on a human, read from the status column: the pipeline
        # parks a claim by status and never writes an approvals row itself.
        pending = self.db.query_one(
            "SELECT COUNT(*) AS n FROM claims WHERE status = 'pending_approval'")
        confidence = self.db.query_one(
            "SELECT AVG(overall_confidence) AS c FROM claims WHERE overall_confidence > 0")
        return {
            "total": int(total["n"]) if total else 0,
            "by_status": by_status, "by_review_level": by_review, "by_queue": by_queue,
            "open_exceptions": int(open_exceptions["n"]) if open_exceptions else 0,
            "pending_approvals": int(pending["n"]) if pending else 0,
            "top_issue_codes": top_issues,
            "avg_confidence": round(float(confidence["c"]), 4)
            if confidence and confidence["c"] is not None else 0.0,
        }
