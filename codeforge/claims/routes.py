"""HTTP surface for the claims module.

Registered from `create_app` as one group rather than declared inline like the
older route families — the module is large enough that inlining it would push
`api/app.py` past the point of being readable, and grouping it keeps the
route-ordering rule below in one visible place.

**Ordering is load-bearing.** `/api/claims/exceptions`, `/api/claims/stats` and
`/api/claims/schema` are registered before `/api/claims/{claim_id}`. FastAPI
matches in registration order, so the reverse would make `GET
/api/claims/stats` a lookup for a claim whose id is the literal string
"stats" — a 404 that looks like a data problem and is actually a routing bug.

Every route carries the app's auth dependency, so the existing RBAC applies
unchanged: GET needs `viewer`, mutations need `operator`, and the audit
middleware already records the mutations.
"""

from __future__ import annotations

import base64
import binascii

from fastapi import File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from codeforge.claims.intake import MAX_DOCUMENT_BYTES, IntakeError
from codeforge.claims.pipeline import COMMIT_DENIED, AUTOMATED_STAGES, ApprovalRequired
from codeforge.claims.schemas import Channel, GateKind


class ClaimDocumentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = ""
    media_type: str = ""
    content_b64: str = ""


class ClaimCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: Channel = Channel.REST_API
    subject: str = ""
    body: str = ""
    sender: str = ""
    external_id: str = ""
    documents: list[ClaimDocumentIn] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class ReprocessBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_stage: str = ""


class FieldsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Dotted path → new value, e.g. `{"policy.policy_number": "POL-000123"}`.
    fields: dict[str, object] = Field(default_factory=dict)
    note: str = ""


class GateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate: GateKind = GateKind.RECORD_CREATION
    note: str = ""
    reason: str = ""


class CommentBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body: str


def _actor(request: Request) -> str:
    return getattr(request.state, "actor", "unknown")


def register_claims_routes(app, c, dep) -> None:
    claims = c.claims

    # ---- collection ---------------------------------------------------
    @app.post("/api/claims", dependencies=dep, status_code=201, tags=["claims"])
    def create_claim(body: ClaimCreate,
                     sync: bool = Query(False, description="process inline instead of "
                                                           "in the background")) -> dict:
        """Submit a claim. Processing runs in the background unless `?sync=true`."""
        payload = body.model_dump()
        payload["documents"] = [_decode_document(d) for d in body.documents]
        try:
            return claims.create(payload, sync=sync)
        except IntakeError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/claims/upload", dependencies=dep, status_code=201, tags=["claims"])
    async def upload_claim(files: list[UploadFile] = File(...),
                           subject: str = Form(""), body: str = Form(""),
                           sender: str = Form(""), sync: bool = Form(False)) -> dict:
        """Submit a claim as a multipart file upload.

        Read with a per-file cap rather than measured afterwards: a limit
        enforced after the read is not a limit, the memory is already spent.
        """
        staged: list[tuple[str, bytes]] = []
        for upload in files:
            content = await upload.read(MAX_DOCUMENT_BYTES + 1)
            if len(content) > MAX_DOCUMENT_BYTES:
                raise HTTPException(
                    413, f"{upload.filename} exceeds the "
                         f"{MAX_DOCUMENT_BYTES // 1048576} MB per-file limit")
            staged.append((upload.filename or "attachment", content))
        try:
            return claims.create_from_upload(staged, subject=subject, body=body,
                                             sender=sender, sync=sync)
        except IntakeError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/claims", dependencies=dep, tags=["claims"])
    def list_claims(status: str = "", review_level: str = "", queue: str = "",
                    q: str = "", limit: int = Query(50, ge=1, le=500),
                    offset: int = Query(0, ge=0)) -> list[dict]:
        return claims.list(status=status, review_level=review_level, queue=queue,
                           q=q, limit=limit, offset=offset)

    # ---- literal paths BEFORE /{claim_id} — see the module docstring ----
    @app.get("/api/claims/exceptions", dependencies=dep, tags=["claims"])
    def list_exceptions(status: str = Query("", pattern="^(|open|resolved)$"),
                        limit: int = Query(100, ge=1, le=500)) -> list[dict]:
        return claims.exceptions(status=status, limit=limit)

    @app.post("/api/claims/exceptions/{exception_id}/retry", dependencies=dep,
              tags=["claims"])
    def retry_exception(exception_id: str) -> dict:
        try:
            return claims.retry_exception(exception_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/claims/stats", dependencies=dep, tags=["claims"])
    def claim_stats() -> dict:
        return claims.stats()

    @app.get("/api/claims/schema", dependencies=dep, tags=["claims"])
    def claim_schema() -> dict:
        """JSON Schema for the extraction model — what a correction form binds to."""
        return claims.schema()

    # ---- single claim --------------------------------------------------
    @app.get("/api/claims/{claim_id}", dependencies=dep, tags=["claims"])
    def get_claim(claim_id: str) -> dict:
        try:
            return claims.detail(claim_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/claims/{claim_id}/audit", dependencies=dep, tags=["claims"])
    def claim_audit(claim_id: str, limit: int = Query(200, ge=1, le=1000)) -> list[dict]:
        try:
            return claims.audit(claim_id, limit=limit)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/claims/{claim_id}/reprocess", dependencies=dep, tags=["claims"])
    def reprocess_claim(claim_id: str, body: ReprocessBody) -> dict:
        if body.from_stage and body.from_stage not in AUTOMATED_STAGES:
            raise HTTPException(422, f"unknown stage {body.from_stage!r}; "
                                     f"known: {list(AUTOMATED_STAGES)}")
        try:
            return claims.reprocess(claim_id, from_stage=body.from_stage)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.patch("/api/claims/{claim_id}/fields", dependencies=dep, tags=["claims"])
    def correct_fields(claim_id: str, body: FieldsPatch, request: Request) -> dict:
        """Reviewer correction. Writes a NEW extraction version and re-validates;
        the previous version is left untouched."""
        try:
            return claims.correct_fields(claim_id, body.fields, actor=_actor(request),
                                         note=body.note)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/claims/{claim_id}/approve", dependencies=dep, tags=["claims"])
    def approve_claim(claim_id: str, body: GateDecision, request: Request) -> dict:
        try:
            return claims.approve(claim_id, gate=body.gate.value, actor=_actor(request),
                                  note=body.note)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/claims/{claim_id}/reject", dependencies=dep, tags=["claims"])
    def reject_claim(claim_id: str, body: GateDecision, request: Request) -> dict:
        try:
            return claims.reject(claim_id, gate=body.gate.value, actor=_actor(request),
                                 reason=body.reason or body.note)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/claims/{claim_id}/commit", dependencies=dep, tags=["claims"])
    def commit_claim(claim_id: str, request: Request) -> dict:
        """Write the claim to the systems of record.

        409 without a recorded approval. This is the HTTP face of the module's
        central invariant, which is why it is a route of its own rather than a
        side effect of `/approve`: the thing that grants permission must not be
        the same call that acts on it.
        """
        try:
            return claims.commit(claim_id, actor=_actor(request))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ApprovalRequired as exc:
            raise HTTPException(409, COMMIT_DENIED) from exc

    @app.post("/api/claims/{claim_id}/comment", dependencies=dep, status_code=201,
              tags=["claims"])
    def add_comment(claim_id: str, body: CommentBody, request: Request) -> dict:
        try:
            return claims.comment(claim_id, _actor(request), body.body)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


def _decode_document(document: ClaimDocumentIn) -> dict:
    try:
        content = base64.b64decode(document.content_b64 or "", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(422, f"attachment {document.filename!r} is not valid base64") from exc
    if len(content) > MAX_DOCUMENT_BYTES:
        raise HTTPException(413, f"attachment {document.filename!r} exceeds the "
                                 f"{MAX_DOCUMENT_BYTES // 1048576} MB per-file limit")
    return {"filename": document.filename, "media_type": document.media_type,
            "content": content}
