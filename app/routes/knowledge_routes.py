"""Admin-only API routes for Verified Knowledge CRUD, conflict checking, and simulation."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth import require_admin
from app.database import get_db
from app.knowledge_service import (
    MAX_PINNED_RULES_IN_PROMPT,
    KnowledgeConflictProbe,
    VerifiedKnowledgeItem,
    build_smart_rule_draft,
    knowledge_service,
)
from app.models import User, VerifiedKnowledge
from app.sheets_service import sanitize_mention_key, sheet_service

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/admin/knowledge",
    tags=["admin-knowledge"],
    dependencies=[Depends(require_admin)],
)

_NON_NULLABLE_PATCH_FIELDS = frozenset(
    {
        "title",
        "entry_type",
        "question_pattern",
        "wrong_answer",
        "verified_answer",
        "workbook_scope",
        "access_scope",
        "is_pinned",
        "is_active",
    }
)


def _parse_expires_at(raw: str | None) -> datetime | None:
    """Parses optional YYYY-MM-DD or ISO-8601 expiry timestamp into UTC."""
    if raw is None:
        return None
    trimmed = raw.strip()
    if not trimmed:
        return None
    try:
        if len(trimmed) == 10 and trimmed[4] == "-" and trimmed[7] == "-":
            return datetime.strptime(trimmed, "%Y-%m-%d").replace(
                hour=23, minute=59, second=59, tzinfo=timezone.utc
            )
        parsed = datetime.fromisoformat(trimmed.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid expires_at format. Use YYYY-MM-DD or ISO-8601.",
        ) from exc


def _normalize_workbook_scope(raw: str) -> str:
    trimmed = (raw or "").strip().lstrip("@")
    return sanitize_mention_key(trimmed) if trimmed else ""


_ROLE_RANK = {"user": 0, "staff": 1, "admin": 2}


def _clamp_access_to_workbook(access_scope: str, clean_wb: str) -> str:
    """Never lets a workbook-scoped rule be visible to a wider audience than its sheet."""
    if not clean_wb:
        return access_scope
    wb_low = clean_wb.lower()
    for wb in sheet_service.get_cached_workbooks():
        if str(wb.get("mentionKey", "")).strip().lower() == wb_low:
            wb_access = str(wb.get("accessScope", "admin")).strip().lower()
            if wb_access not in _ROLE_RANK:
                wb_access = "admin"
            if _ROLE_RANK.get(access_scope, 0) < _ROLE_RANK[wb_access]:
                return wb_access
            return access_scope
    return access_scope


class KnowledgeEntryCreate(BaseModel):
    """Payload for Admin creation of a verified answer or interpretation rule."""

    title: str = Field(..., min_length=2, max_length=200)
    entry_type: Literal["fact", "rule"] = Field(default="fact")
    question_pattern: str = Field(default="", max_length=2000)
    wrong_answer: str = Field(default="", max_length=6000)
    verified_answer: str = Field(..., min_length=2, max_length=6000)
    workbook_scope: str = Field(default="", max_length=128)
    access_scope: Literal["user", "staff", "admin"] = Field(default="user")
    is_pinned: bool = Field(default=False)
    is_active: bool = Field(default=True)
    expires_at: str | None = Field(default=None, max_length=64)


class KnowledgeEntryUpdate(BaseModel):
    """Partial update payload for an existing Admin-verified knowledge entry."""

    title: str | None = Field(default=None, min_length=2, max_length=200)
    entry_type: Literal["fact", "rule"] | None = Field(default=None)
    question_pattern: str | None = Field(default=None, max_length=2000)
    wrong_answer: str | None = Field(default=None, max_length=6000)
    verified_answer: str | None = Field(default=None, min_length=2, max_length=6000)
    workbook_scope: str | None = Field(default=None, max_length=128)
    access_scope: Literal["user", "staff", "admin"] | None = Field(default=None)
    is_pinned: bool | None = Field(default=None)
    is_active: bool | None = Field(default=None)
    expires_at: str | None = Field(default=None, max_length=64)


class KnowledgeConflictCheckRequest(BaseModel):
    """Request payload for checking semantic overlap against existing rules."""

    title: str = Field(default="", max_length=200)
    question_pattern: str = Field(default="", max_length=2000)
    verified_answer: str = Field(default="", max_length=6000)
    workbook_scope: str = Field(default="", max_length=128)
    exclude_id: str | None = Field(default=None, max_length=64)


class KnowledgeTestRequest(BaseModel):
    """Dry-run simulator payload testing which rules fire (0 Gemini tokens)."""

    query: str = Field(..., min_length=1, max_length=2000)
    role: Literal["user", "staff", "admin"] = Field(default="user")
    workbook_keys: list[Annotated[str, Field(max_length=128)]] = Field(
        default_factory=list, max_length=20
    )


class KnowledgeSimilarEntryOut(BaseModel):
    """Serialized overlapping rule candidate returned by conflict detection."""

    id: str
    title: str
    entry_type: str
    question_pattern: str
    verified_answer: str
    workbook_scope: str
    access_scope: str
    is_pinned: bool
    expires_at: str | None = None
    similarity: float


class KnowledgeEntryOut(BaseModel):
    """Serialized Admin-verified knowledge entry."""

    id: str
    title: str
    entry_type: str
    question_pattern: str
    wrong_answer: str
    verified_answer: str
    workbook_scope: str
    access_scope: str
    is_pinned: bool
    is_active: bool
    is_expired: bool
    expires_at: str | None = None
    usage_count: int
    last_used_at: str | None = None
    created_by: str
    updated_by: str
    created_at: str | None = None
    updated_at: str | None = None


class KnowledgeListResponse(BaseModel):
    """Envelope listing Admin-verified knowledge entries and summary KPIs."""

    entries: list[KnowledgeEntryOut]
    summary: dict[str, int]


class KnowledgeMutationResponse(BaseModel):
    """Envelope returned after creating or updating a verified entry."""

    entry: KnowledgeEntryOut
    similar_entries: list[KnowledgeSimilarEntryOut] = Field(default_factory=list)


class KnowledgeDeleteResponse(BaseModel):
    """Envelope confirming deletion of a verified knowledge entry."""

    ok: bool
    deleted_id: str


class KnowledgeConflictResponse(BaseModel):
    """Envelope returning semantically overlapping rules."""

    similar_entries: list[KnowledgeSimilarEntryOut]


class KnowledgeTestMatchOut(BaseModel):
    """Single dynamic rule match with hybrid relevance score."""

    score: float
    entry: KnowledgeEntryOut


class KnowledgeTestDiagnosticOut(BaseModel):
    """Plain-English explanation for why a candidate rule did not fire."""

    score: float
    reason_code: str
    reason: str
    entry: KnowledgeEntryOut


class KnowledgeTestResponse(BaseModel):
    """Dry-run simulation result showing pinned, matched, and near-miss/blocked rules."""

    pinned: list[KnowledgeEntryOut]
    matched: list[KnowledgeTestMatchOut]
    near_misses: list[KnowledgeTestDiagnosticOut] = Field(default_factory=list)


class SmartRuleDraftRequest(BaseModel):
    """Plain-English correction note to auto-draft into a structured VerifiedKnowledge entry."""

    note: str = Field(..., min_length=2, max_length=2000)
    question: str = Field(default="", max_length=2000)
    wrong_answer: str = Field(default="", max_length=4000)
    workbook_scope: str = Field(default="", max_length=128)


class SmartRuleDraftResponse(BaseModel):
    """Structured draft produced from an Admin's plain-English note."""

    title: str
    entry_type: Literal["fact", "rule"]
    question_pattern: str
    verified_answer: str
    workbook_scope: str
    access_scope: Literal["user", "staff", "admin"]
    is_pinned: bool
    rationale: str


class KnowledgeBulkImportRequest(BaseModel):
    """Payload for importing a JSON backup of Admin-verified rules."""

    entries: list[KnowledgeEntryCreate] = Field(..., min_length=1, max_length=50)


class KnowledgeBulkImportResponse(BaseModel):
    """Result envelope after importing Admin-verified rules."""

    imported_count: int
    skipped_count: int
    entries: list[KnowledgeEntryOut]


def _ensure_hydrated(db: Session) -> list[VerifiedKnowledgeItem]:
    if not knowledge_service.is_hydrated():
        return knowledge_service.sync_from_db(db)
    return list(knowledge_service.get_cached_entries())


def _apply_knowledge_updates(
    row: VerifiedKnowledge,
    payload: KnowledgeEntryUpdate,
    actor_email: str,
) -> None:
    """Validates and applies explicit partial updates onto a VerifiedKnowledge ORM row."""
    provided = payload.model_fields_set
    for field_name in _NON_NULLABLE_PATCH_FIELDS:
        if field_name in provided and getattr(payload, field_name) is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Field '{field_name}' cannot be null.",
            )

    if "title" in provided and payload.title is not None:
        cleaned = payload.title.strip()
        if len(cleaned) < 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Title must be at least 2 characters.",
            )
        row.title = cleaned
    if "verified_answer" in provided and payload.verified_answer is not None:
        cleaned_ans = payload.verified_answer.strip()
        if len(cleaned_ans) < 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Verified answer must be at least 2 characters.",
            )
        row.verified_answer = cleaned_ans
    if "entry_type" in provided and payload.entry_type is not None:
        row.entry_type = payload.entry_type
    if "question_pattern" in provided and payload.question_pattern is not None:
        row.question_pattern = payload.question_pattern.strip()
    if "wrong_answer" in provided and payload.wrong_answer is not None:
        row.wrong_answer = payload.wrong_answer.strip()
    if "workbook_scope" in provided and payload.workbook_scope is not None:
        row.workbook_scope = _normalize_workbook_scope(payload.workbook_scope)
    if "access_scope" in provided and payload.access_scope is not None:
        row.access_scope = payload.access_scope
    if "is_pinned" in provided and payload.is_pinned is not None:
        row.is_pinned = payload.is_pinned
    if "is_active" in provided and payload.is_active is not None:
        row.is_active = payload.is_active
    if "expires_at" in provided:
        row.expires_at = _parse_expires_at(payload.expires_at)

    row.updated_by = actor_email
    row.updated_at = datetime.now(timezone.utc)


@router.get("", response_model=KnowledgeListResponse)
def list_verified_knowledge(
    q: str = Query(default="", max_length=200),
    entry_type: str = Query(default="", max_length=16),
    access_scope: str = Query(default="", max_length=32),
    workbook_scope: str = Query(default="", max_length=128),
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> KnowledgeListResponse:
    """Lists all Admin-verified corrections and institutional rules with KPI stats."""
    try:
        all_items = knowledge_service.sync_from_db(db)
    except SQLAlchemyError as exc:
        logger.error("Database error listing VerifiedKnowledge: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while loading verified knowledge.",
        ) from exc

    summary = {
        "total": len(all_items),
        "active": sum(1 for i in all_items if i.is_active and not i.is_expired()),
        "pinned": sum(
            1
            for i in all_items
            if i.is_pinned and i.is_active and not i.is_expired()
        ),
        "max_pinned": MAX_PINNED_RULES_IN_PROMPT,
        "expired": sum(1 for i in all_items if i.is_expired()),
        "unused": sum(
            1
            for i in all_items
            if i.is_active and not i.is_expired() and i.usage_count == 0
        ),
        "total_hits": sum(i.usage_count for i in all_items),
    }

    q_low = q.strip().lower()
    type_low = entry_type.strip().lower()
    scope_low = access_scope.strip().lower()
    wb_low = _normalize_workbook_scope(workbook_scope).lower()

    filtered: list[VerifiedKnowledgeItem] = []
    for item in all_items:
        if type_low and item.entry_type.lower() != type_low:
            continue
        if scope_low and item.access_scope.lower() != scope_low:
            continue
        if wb_low and item.workbook_scope.lower().lstrip("@") != wb_low:
            continue
        if q_low:
            haystack = (
                f"{item.title} {item.question_pattern} "
                f"{item.verified_answer} {item.workbook_scope}"
            ).lower()
            if q_low not in haystack:
                continue
        filtered.append(item)

    return KnowledgeListResponse(
        entries=[KnowledgeEntryOut(**item.to_dict()) for item in filtered],
        summary=summary,
    )


@router.post(
    "",
    response_model=KnowledgeMutationResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_verified_knowledge(
    payload: KnowledgeEntryCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> KnowledgeMutationResponse:
    """Creates a new Admin-verified correction or rule (immediately active)."""
    _ensure_hydrated(db)
    clean_title = payload.title.strip()
    clean_answer = payload.verified_answer.strip()
    if len(clean_title) < 2 or len(clean_answer) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Title and verified answer must not be blank.",
        )

    clean_wb = _normalize_workbook_scope(payload.workbook_scope)
    parsed_expiry = _parse_expires_at(payload.expires_at)
    similar = knowledge_service.find_similar_entries(
        KnowledgeConflictProbe(
            title=clean_title,
            question_pattern=payload.question_pattern.strip(),
            verified_answer=clean_answer,
            workbook_scope=clean_wb,
        )
    )

    row = VerifiedKnowledge(
        title=clean_title,
        entry_type=payload.entry_type,
        question_pattern=payload.question_pattern.strip(),
        wrong_answer=payload.wrong_answer.strip(),
        verified_answer=clean_answer,
        workbook_scope=clean_wb,
        access_scope=_clamp_access_to_workbook(payload.access_scope, clean_wb),
        is_pinned=payload.is_pinned,
        is_active=payload.is_active,
        expires_at=parsed_expiry,
        created_by=current_user.email,
        updated_by=current_user.email,
    )
    try:
        db.add(row)
        db.commit()
        db.refresh(row)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed creating VerifiedKnowledge entry: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while saving verified knowledge.",
        ) from exc

    knowledge_service.sync_from_db(db)
    item = VerifiedKnowledgeItem.from_orm(row)
    return KnowledgeMutationResponse(
        entry=KnowledgeEntryOut(**item.to_dict()),
        similar_entries=[KnowledgeSimilarEntryOut(**s) for s in similar],
    )


@router.patch("/{entry_id}", response_model=KnowledgeMutationResponse)
def update_verified_knowledge(
    entry_id: str,
    payload: KnowledgeEntryUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> KnowledgeMutationResponse:
    """Updates fields, toggles active/pinned state, or changes scope on a rule."""
    row = (
        db.query(VerifiedKnowledge)
        .filter(VerifiedKnowledge.id == entry_id)
        .first()
    )
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Verified knowledge entry not found.",
        )

    _apply_knowledge_updates(row, payload, current_user.email)
    try:
        db.commit()
        db.refresh(row)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed updating VerifiedKnowledge %s: %s", entry_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while updating verified knowledge.",
        ) from exc

    knowledge_service.sync_from_db(db)
    item = VerifiedKnowledgeItem.from_orm(row)
    similar = knowledge_service.find_similar_entries(
        KnowledgeConflictProbe(
            title=item.title,
            question_pattern=item.question_pattern,
            verified_answer=item.verified_answer,
            workbook_scope=item.workbook_scope,
            exclude_id=item.id,
        )
    )
    return KnowledgeMutationResponse(
        entry=KnowledgeEntryOut(**item.to_dict()),
        similar_entries=[KnowledgeSimilarEntryOut(**s) for s in similar],
    )


@router.delete("/{entry_id}", response_model=KnowledgeDeleteResponse)
def delete_verified_knowledge(
    entry_id: str,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> KnowledgeDeleteResponse:
    """Deletes an Admin-verified knowledge entry."""
    row = (
        db.query(VerifiedKnowledge)
        .filter(VerifiedKnowledge.id == entry_id)
        .first()
    )
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Verified knowledge entry not found.",
        )
    try:
        db.delete(row)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Failed deleting VerifiedKnowledge %s: %s", entry_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while deleting verified knowledge.",
        ) from exc

    knowledge_service.sync_from_db(db)
    return KnowledgeDeleteResponse(ok=True, deleted_id=entry_id)


@router.post("/check-conflicts", response_model=KnowledgeConflictResponse)
def check_knowledge_conflicts(
    payload: KnowledgeConflictCheckRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> KnowledgeConflictResponse:
    """Returns semantically overlapping existing rules for update-vs-create review."""
    _ensure_hydrated(db)
    similar = knowledge_service.find_similar_entries(
        KnowledgeConflictProbe(
            title=payload.title.strip(),
            question_pattern=payload.question_pattern.strip(),
            verified_answer=payload.verified_answer.strip(),
            workbook_scope=_normalize_workbook_scope(payload.workbook_scope),
            exclude_id=payload.exclude_id,
        )
    )
    return KnowledgeConflictResponse(
        similar_entries=[KnowledgeSimilarEntryOut(**s) for s in similar]
    )


@router.post("/test", response_model=KnowledgeTestResponse)
def test_knowledge_match(
    payload: KnowledgeTestRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> KnowledgeTestResponse:
    """Dry-runs a prompt against verified memory for any role (0 Gemini tokens)."""
    _ensure_hydrated(db)
    requested_keys = {
        k.strip().lower().lstrip("@")
        for k in payload.workbook_keys
        if k.strip()
    }
    cached_wbs = sheet_service.get_cached_workbooks()
    if cached_wbs:
        permitted_keys = {
            str(wb.get("mentionKey", "")).strip().lower()
            for wb in sheet_service.get_workbooks_for_role(role=payload.role)
            if wb.get("mentionKey")
        }
        wb_keys = requested_keys & permitted_keys
    else:
        wb_keys = requested_keys

    pinned = knowledge_service.get_pinned_for_role(
        role=payload.role,
        active_workbook_keys=wb_keys,
    )
    matched = knowledge_service.retrieve_dynamic_matches(
        query=payload.query,
        role=payload.role,
        active_workbook_keys=wb_keys,
    )
    near_misses = knowledge_service.explain_query_diagnostics(
        query=payload.query,
        role=payload.role,
        active_workbook_keys=wb_keys,
        matched_ids={item.id for _, item in matched},
        pinned_ids={item.id for item in pinned},
    )
    return KnowledgeTestResponse(
        pinned=[KnowledgeEntryOut(**item.to_dict()) for item in pinned],
        matched=[
            KnowledgeTestMatchOut(
                score=score, entry=KnowledgeEntryOut(**item.to_dict())
            )
            for score, item in matched
        ],
        near_misses=[
            KnowledgeTestDiagnosticOut(
                score=diag["score"],
                reason_code=diag["reason_code"],
                reason=diag["reason"],
                entry=KnowledgeEntryOut(**diag["entry"]),
            )
            for diag in near_misses
        ],
    )


@router.post("/draft", response_model=SmartRuleDraftResponse)
def draft_smart_rule(
    payload: SmartRuleDraftRequest,
    _admin: User = Depends(require_admin),
) -> SmartRuleDraftResponse:
    """Converts a plain-English Admin note into a ready-to-review rule draft (0 API tokens)."""
    if len(payload.note.strip()) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please describe the rule in at least a few words.",
        )
    draft = build_smart_rule_draft(
        payload.note,
        question=payload.question,
        wrong_answer=payload.wrong_answer,
        workbook_scope=payload.workbook_scope,
        available_workbooks=sheet_service.get_cached_workbooks(),
    )
    return SmartRuleDraftResponse(**draft)


@router.post(
    "/import",
    response_model=KnowledgeBulkImportResponse,
    status_code=status.HTTP_201_CREATED,
)
def import_verified_knowledge(
    payload: KnowledgeBulkImportRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> KnowledgeBulkImportResponse:
    """Bulk-imports up to 50 verified rules from a JSON backup, skipping exact duplicates."""
    existing = knowledge_service.sync_from_db(db)
    existing_keys = {
        (item.title.strip().lower(), item.workbook_scope.strip().lower())
        for item in existing
    }
    created_rows: list[VerifiedKnowledge] = []
    skipped = 0

    for item in payload.entries:
        clean_title = item.title.strip()
        clean_answer = item.verified_answer.strip()
        if len(clean_title) < 2 or len(clean_answer) < 2:
            skipped += 1
            continue
        clean_wb = _normalize_workbook_scope(item.workbook_scope)
        dedup_key = (clean_title.lower(), clean_wb.lower())
        if dedup_key in existing_keys:
            skipped += 1
            continue
        existing_keys.add(dedup_key)
        row = VerifiedKnowledge(
            title=clean_title,
            entry_type=item.entry_type,
            question_pattern=item.question_pattern.strip(),
            wrong_answer=item.wrong_answer.strip(),
            verified_answer=clean_answer,
            workbook_scope=clean_wb,
            access_scope=_clamp_access_to_workbook(item.access_scope, clean_wb),
            is_pinned=item.is_pinned,
            is_active=item.is_active,
            expires_at=_parse_expires_at(item.expires_at),
            created_by=current_user.email,
            updated_by=current_user.email,
        )
        db.add(row)
        created_rows.append(row)

    if created_rows:
        try:
            db.commit()
            for r in created_rows:
                db.refresh(r)
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error("Failed importing VerifiedKnowledge entries: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Database error while importing verified rules.",
            ) from exc
        knowledge_service.sync_from_db(db)

    return KnowledgeBulkImportResponse(
        imported_count=len(created_rows),
        skipped_count=skipped,
        entries=[
            KnowledgeEntryOut(**VerifiedKnowledgeItem.from_orm(r).to_dict())
            for r in created_rows
        ],
    )
