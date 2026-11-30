"""Admin-only routes for uploading/managing live DOH-TRCLU reference documents and viewing runtime telemetry & clinical pulse."""

from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth import build_user_sheet_access_policy, get_current_user, get_effective_role, require_admin
from app.database import get_db
from app.models import UploadedReferenceDoc, User
from app.python_query_tool import build_daily_clinical_pulse
from app.reference_docs_service import (
    MAX_UPLOAD_BYTES,
    extract_text_from_upload,
    reference_docs_service,
    sanitize_upload_filename,
)
from app.runtime_telemetry import runtime_telemetry
from app.sheets_service import sheet_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["reference-docs-and-telemetry"])


class ReferenceDocOut(BaseModel):
    id: str
    title: str
    filename: str
    content_type: str
    access_scope: str
    is_active: bool
    chunk_count: int
    char_count: int
    preview: str
    uploaded_by: str
    created_at: str | None = None


class ReferenceDocListResponse(BaseModel):
    docs: list[ReferenceDocOut]


class ReferenceDocPatchRequest(BaseModel):
    title: str | None = Field(default=None, min_length=2, max_length=200)
    access_scope: Literal["user", "staff", "admin"] | None = None
    is_active: bool | None = None


class ReferenceDocDeleteResponse(BaseModel):
    ok: bool
    deleted_id: str


class ClinicalPulseAlertOut(BaseModel):
    id: str
    severity: Literal["info", "warning", "error"]
    title: str
    detail: str
    suggested_prompt: str = ""
    workbook_scope: str = ""


class AdminTelemetryResponse(BaseModel):
    telemetry: dict[str, Any]
    pulse_alerts: list[ClinicalPulseAlertOut]


class ChatPulseResponse(BaseModel):
    alerts: list[ClinicalPulseAlertOut]


@router.get("/api/admin/docs", response_model=ReferenceDocListResponse)
def list_reference_docs(
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> ReferenceDocListResponse:
    """Lists all Admin-uploaded live DOH-TRCLU reference documents."""
    docs = reference_docs_service.sync_from_db(db)
    return ReferenceDocListResponse(
        docs=[ReferenceDocOut(**d.to_metadata_dict()) for d in docs]
    )


@router.post(
    "/api/admin/docs",
    response_model=ReferenceDocOut,
    status_code=status.HTTP_201_CREATED,
)
async def upload_reference_doc(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    access_scope: Literal["user", "staff", "admin"] = Form(default="user"),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> ReferenceDocOut:
    """Uploads and indexes a PDF, DOCX, TXT, or MD reference document with RBAC visibility."""
    safe_name = sanitize_upload_filename(file.filename or "document.txt")
    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds the 5 MB limit.",
        )

    try:
        extracted = extract_text_from_upload(safe_name, raw_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    clean_title = (title or "").strip()[:200]
    if len(clean_title) < 2:
        clean_title = safe_name.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip()[:200] or safe_name

    row = UploadedReferenceDoc(
        title=clean_title,
        filename=safe_name,
        content_type=(file.content_type or "application/octet-stream")[:128],
        access_scope=access_scope,
        is_active=True,
        extracted_text=extracted,
        chunk_count=max(1, (len(extracted) + 1599) // 1600),
        uploaded_by=current_user.email,
    )
    try:
        db.add(row)
        db.commit()
        db.refresh(row)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed persisting uploaded reference doc: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while saving reference document.",
        ) from exc

    docs = reference_docs_service.sync_from_db(db)
    created = next((d for d in docs if d.id == row.id), None)
    if created is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document saved but failed to index.",
        )
    return ReferenceDocOut(**created.to_metadata_dict())


@router.patch("/api/admin/docs/{doc_id}", response_model=ReferenceDocOut)
def update_reference_doc(
    doc_id: str,
    payload: ReferenceDocPatchRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> ReferenceDocOut:
    """Updates title, RBAC access_scope, or active toggle on an uploaded reference document."""
    row = db.query(UploadedReferenceDoc).filter(UploadedReferenceDoc.id == doc_id).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reference document not found.",
        )
    if payload.title is not None:
        clean = payload.title.strip()
        if len(clean) < 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Title must be at least 2 characters.",
            )
        row.title = clean
    if payload.access_scope is not None:
        row.access_scope = payload.access_scope
    if payload.is_active is not None:
        row.is_active = payload.is_active
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while updating reference document.",
        ) from exc

    docs = reference_docs_service.sync_from_db(db)
    updated = next((d for d in docs if d.id == row.id), None)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return ReferenceDocOut(**updated.to_metadata_dict())


@router.delete("/api/admin/docs/{doc_id}", response_model=ReferenceDocDeleteResponse)
def delete_reference_doc(
    doc_id: str,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> ReferenceDocDeleteResponse:
    """Deletes an uploaded reference document and removes it from live RAG retrieval."""
    row = db.query(UploadedReferenceDoc).filter(UploadedReferenceDoc.id == doc_id).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Reference document not found.",
        )
    try:
        db.delete(row)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while deleting reference document.",
        ) from exc

    reference_docs_service.sync_from_db(db)
    return ReferenceDocDeleteResponse(ok=True, deleted_id=doc_id)


@router.get("/api/admin/telemetry", response_model=AdminTelemetryResponse)
def get_admin_telemetry_and_pulse(
    _admin: User = Depends(require_admin),
) -> AdminTelemetryResponse:
    """Returns live speed/cache/grounding KPIs and 0-token Daily Clinical Pulse alerts."""
    alerts = build_daily_clinical_pulse(svc=sheet_service, role="admin")
    return AdminTelemetryResponse(
        telemetry=runtime_telemetry.get_summary(),
        pulse_alerts=[ClinicalPulseAlertOut(**a) for a in alerts],
    )


@router.get("/api/chat/pulse", response_model=ChatPulseResponse)
def get_role_clinical_pulse(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatPulseResponse:
    """Returns strictly RBAC-filtered Daily Clinical Pulse alerts for the authenticated user."""
    effective_role = get_effective_role(current_user)
    policy = build_user_sheet_access_policy(db, current_user)
    alerts = build_daily_clinical_pulse(
        svc=sheet_service, role=effective_role, access_policy=policy
    )
    return ChatPulseResponse(alerts=[ClinicalPulseAlertOut(**a) for a in alerts])
