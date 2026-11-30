"""API routes for user thumb feedback (`👍` / `👎`) and Admin ML Feedback & Triage Queue."""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import case, func
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.auth import build_user_sheet_access_policy, get_current_user, get_effective_role, require_admin
from app.database import get_db
from app.ml_feedback_service import (
    FeedbackEntrySnapshot,
    TurnRetrievalTrace,
    ml_feedback_service,
)
from app.ml_types import sanitize_cell_label
from app.models import Message, MessageFeedback, User
from app.sheets_service import sheet_service

router = APIRouter(tags=["feedback"])

FeedbackReasonLiteral = Literal[
    "",
    "wrong_count",
    "wrong_sheet",
    "wrong_definition",
    "incomplete",
    "too_verbose",
]
_INLINE_MENTION_RE = re.compile(r"(?<![\w.])@([a-zA-Z0-9_-]+)")
_RATE_LOCK = threading.Lock()
_FEEDBACK_RATE_BUCKETS: dict[str, list[float]] = {}


def reset_feedback_rate_limits() -> None:
    """Clears per-user feedback mutation rate-limit buckets (used in tests)."""
    with _RATE_LOCK:
        _FEEDBACK_RATE_BUCKETS.clear()


def _enforce_feedback_rate_limit(
    user_id: str,
    *,
    max_ops: int = 30,
    window_sec: float = 60.0,
) -> None:
    now = time.monotonic()
    cutoff = now - window_sec
    with _RATE_LOCK:
        # Opportunistically evict expired keys so guest/inactive buckets never grow unbounded
        if len(_FEEDBACK_RATE_BUCKETS) > 256:
            stale = [
                uid for uid, ts_list in _FEEDBACK_RATE_BUCKETS.items()
                if not any(ts > cutoff for ts in ts_list)
            ]
            for uid in stale:
                _FEEDBACK_RATE_BUCKETS.pop(uid, None)
        history = [ts for ts in _FEEDBACK_RATE_BUCKETS.get(user_id, []) if ts > cutoff]
        if len(history) >= max_ops:
            _FEEDBACK_RATE_BUCKETS[user_id] = history
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many feedback requests. Please wait a moment.",
            )
        history.append(now)
        _FEEDBACK_RATE_BUCKETS[user_id] = history


class SubmitFeedbackRequest(BaseModel):
    """Payload for submitting explicit thumb feedback on an assistant message."""

    message_id: str = Field(..., min_length=1, max_length=64)
    rating: Literal["up", "down"]
    reason_tag: FeedbackReasonLiteral = ""
    comment: str | None = Field(default=None, max_length=1000)


class PublicFeedbackItem(BaseModel):
    """Minimal user-facing feedback state without internal RAG chunk IDs."""

    id: str
    message_id: str
    rating: str
    reason_tag: str
    review_status: str


class SubmitFeedbackResponse(BaseModel):
    """Envelope returned on `POST /api/chat/feedback`."""

    ok: bool
    feedback: PublicFeedbackItem


class DeleteFeedbackResponse(BaseModel):
    """Envelope returned on `DELETE /api/chat/feedback/{message_id}`."""

    ok: bool


class AdminReviewFeedbackRequest(BaseModel):
    """Payload for resolving or dismissing a flagged feedback item in the Admin queue."""

    review_status: Literal["open", "resolved", "dismissed"]


class LearnedTriggerWeightOut(BaseModel):
    raw_key: str = ""
    feature: str
    weight: float


class BanditSectionWeightOut(BaseModel):
    section_id: str
    multiplier: float


class RecurringIssueOut(BaseModel):
    key: str
    workbook_scope: str
    reason_tag: str
    count: int
    sample_question: str
    feedback_ids: list[str]


class TriggerCalibrationOut(BaseModel):
    evaluated_count: int = 0
    brier_score: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None


class AdminFeedbackSummaryOut(BaseModel):
    total: int
    total_likes: int
    explicit_dislikes: int
    implicit_triggers: int
    open_triage_count: int
    satisfaction_rate: float
    sgd_training_samples: int
    top_learned_triggers: list[LearnedTriggerWeightOut]
    corpus_bandit_weights: list[BanditSectionWeightOut]
    trigger_calibration: TriggerCalibrationOut | None = None
    recurring_issues: list[RecurringIssueOut] = Field(default_factory=list)


class BulkReviewFeedbackRequest(BaseModel):
    feedback_ids: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(
        ..., min_length=1, max_length=50
    )
    review_status: Literal["open", "resolved", "dismissed"]


class BulkReviewFeedbackResponse(BaseModel):
    ok: bool
    updated_count: int


class CustomTriggerPhraseRequest(BaseModel):
    phrase: str = Field(..., min_length=2, max_length=120)
    action: Literal["add", "suppress"] = "add"


class CustomTriggerPhraseResponse(BaseModel):
    ok: bool
    feature_keys: list[str]


class RemoveTriggerFeatureRequest(BaseModel):
    feature_key: str = Field(..., min_length=1, max_length=120)


class RemoveTriggerFeatureResponse(BaseModel):
    ok: bool
    removed: bool


class TestTriggerPhraseRequest(BaseModel):
    followup_message: str = Field(..., min_length=1, max_length=400)
    previous_question: str = Field(default="How many active patients?", max_length=400)


class TestTriggerPhraseResponse(BaseModel):
    triggered: bool
    probability: float
    confidence: int
    trigger_phrase: str
    bias: float
    matched_features: list[LearnedTriggerWeightOut]


class ResetModelResponse(BaseModel):
    ok: bool


class AdminFeedbackItemOut(BaseModel):
    id: str
    message_id: str
    conversation_id: str
    user_role: str
    rating: str
    signal_source: str
    reason_tag: str
    comment: str
    trigger_confidence: int
    question_text: str
    answer_text: str
    workbook_scope: str
    matched_corpus_ids: list[str]
    matched_knowledge_ids: list[str]
    review_status: str
    created_at: str | None
    updated_at: str | None


class AdminFeedbackQueueResponse(BaseModel):
    summary: AdminFeedbackSummaryOut
    items: list[AdminFeedbackItemOut]


class AdminFeedbackPatchResponse(BaseModel):
    ok: bool
    item: AdminFeedbackItemOut


def _find_preceding_question_and_scope(
    db: Session,
    target_msg: Message,
    effective_role: str,
) -> tuple[str, str]:
    """Queries the preceding user question and validates any @Workbook mention against permitted sheets."""
    prev_user_msg = (
        db.query(Message)
        .filter(
            Message.conversation_id == target_msg.conversation_id,
            Message.sender == "user",
            Message.created_at <= target_msg.created_at,
            Message.id != target_msg.id,
        )
        .order_by(Message.created_at.desc(), Message.id.desc())
        .first()
    )
    if prev_user_msg is None:
        return "", ""
    q_raw = str(prev_user_msg.text or "")
    q_clean = re.sub(r"^\[Double-check\]\s*", "", q_raw, flags=re.IGNORECASE)
    m_wb = _INLINE_MENTION_RE.search(q_clean)
    resolved_wb = ""
    if m_wb:
        candidate = m_wb.group(1).strip().lower()
        target_user = db.query(User).filter(User.id == target_msg.conversation.user_id).first() if target_msg.conversation and target_msg.conversation.user_id else None
        policy = build_user_sheet_access_policy(db, target_user) if target_user is not None else None
        permitted_map = {
            str(wb.get("mentionKey", "")).strip().lower(): str(wb.get("mentionKey", "")).strip()
            for wb in sheet_service.get_workbooks_for_role(role=effective_role, access_policy=policy)
            if wb.get("mentionKey")
        }
        resolved_wb = permitted_map.get(candidate, "")
    return sanitize_cell_label(q_clean, 2000), resolved_wb


def _upsert_explicit_feedback_row(
    db: Session,
    msg: Message,
    user_id: str,
    effective_role: str,
    payload: SubmitFeedbackRequest,
    q_text: str,
    wb_scope: str,
    trace: TurnRetrievalTrace,
) -> MessageFeedback:
    """Upserts an explicit `MessageFeedback` row with `IntegrityError` retry safety."""
    reason = payload.reason_tag if payload.rating == "down" else ""
    has_explicit_comment = payload.comment is not None
    clean_comment = (
        sanitize_cell_label(payload.comment or "", 500)
        if payload.rating == "down" and has_explicit_comment
        else ""
    )
    review_state = (
        "resolved"
        if (payload.rating == "up" and effective_role == "admin")
        else "open"
    )

    for _attempt in range(2):
        existing = (
            db.query(MessageFeedback)
            .filter(
                MessageFeedback.message_id == msg.id,
                MessageFeedback.user_id == user_id,
                MessageFeedback.signal_source == "explicit",
            )
            .first()
        )
        if existing is None:
            row = MessageFeedback(
                message_id=msg.id,
                conversation_id=msg.conversation_id,
                user_id=user_id,
                user_role=effective_role,
                rating=payload.rating,
                signal_source="explicit",
                reason_tag=reason,
                comment=clean_comment,
                trigger_confidence=100,
                question_text=q_text,
                answer_text=sanitize_cell_label(str(msg.text or ""), 4000),
                workbook_scope=wb_scope,
                matched_corpus_ids_json=json.dumps(list(trace.matched_corpus_ids)),
                matched_knowledge_ids_json=json.dumps(list(trace.matched_knowledge_ids)),
                review_status=review_state,
            )
            db.add(row)
        else:
            row = existing
            row.rating = payload.rating
            row.user_role = effective_role
            row.reason_tag = reason
            if payload.rating == "up":
                row.comment = ""
            elif has_explicit_comment:
                row.comment = clean_comment
            row.review_status = review_state
        try:
            db.commit()
            db.refresh(row)
            return row
        except IntegrityError:
            db.rollback()
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Concurrent feedback update conflict; please retry.",
    )


@router.post("/api/chat/feedback", response_model=SubmitFeedbackResponse)
def submit_message_feedback(
    payload: SubmitFeedbackRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SubmitFeedbackResponse:
    """Upserts explicit `up`/`down` feedback strictly on an assistant message owned by an approved user."""
    _enforce_feedback_rate_limit(current_user.id)
    email_low = str(getattr(current_user, "email", "") or "").strip().lower()
    is_guest = email_low.startswith("guest_") and (
        email_low.endswith("@guest.hamaka.local") or email_low.endswith("@guest.medaxis.local")
    )
    if getattr(current_user, "approval_status", "approved") != "approved" or is_guest:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only approved registered accounts can submit message feedback.",
        )
    msg = (
        db.query(Message)
        .options(selectinload(Message.conversation))
        .filter(Message.id == payload.message_id)
        .first()
    )
    effective_role = get_effective_role(current_user)
    if (
        msg is None
        or msg.conversation is None
        or msg.conversation.user_id != current_user.id
        or msg.role_at_turn != effective_role
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to rate this message.",
        )
    if msg.sender != "assistant":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Feedback can only be submitted on assistant replies.",
        )

    q_text, inferred_wb = _find_preceding_question_and_scope(db, msg, effective_role)
    ram_trace = ml_feedback_service.get_turn_trace(msg.id)
    trace = (
        ram_trace
        if (
            ram_trace.workbook_scope
            or ram_trace.matched_corpus_ids
            or ram_trace.matched_knowledge_ids
        )
        else TurnRetrievalTrace.from_json(msg.trace_metadata_json)
    )
    wb_scope = trace.workbook_scope or inferred_wb
    saved = _upsert_explicit_feedback_row(
        db=db,
        msg=msg,
        user_id=current_user.id,
        effective_role=effective_role,
        payload=payload,
        q_text=q_text,
        wb_scope=wb_scope,
        trace=trace,
    )
    ml_feedback_service.sync_from_db(db)
    return SubmitFeedbackResponse(
        ok=True,
        feedback=PublicFeedbackItem(
            id=saved.id,
            message_id=saved.message_id,
            rating=saved.rating,
            reason_tag=saved.reason_tag,
            review_status=saved.review_status,
        ),
    )


@router.delete(
    "/api/chat/feedback/{message_id}", response_model=DeleteFeedbackResponse
)
def delete_message_feedback(
    message_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DeleteFeedbackResponse:
    """Removes the caller's explicit thumb rating on `message_id`."""
    _enforce_feedback_rate_limit(current_user.id)
    row = (
        db.query(MessageFeedback)
        .filter(
            MessageFeedback.message_id == message_id,
            MessageFeedback.user_id == current_user.id,
            MessageFeedback.signal_source == "explicit",
        )
        .first()
    )
    if row is not None:
        db.delete(row)
        db.commit()
        ml_feedback_service.sync_from_db(db)
    return DeleteFeedbackResponse(ok=True)


@router.get("/api/admin/feedback", response_model=AdminFeedbackQueueResponse)
def list_admin_feedback_queue(
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> AdminFeedbackQueueResponse:
    """Lists exact SQL ML feedback KPIs, learned SGD triggers, Bandit weights, and triage items."""
    snapshots = ml_feedback_service.sync_from_db(db)
    agg = db.query(
        func.count(MessageFeedback.id),
        func.sum(case((MessageFeedback.rating == "up", 1), else_=0)),
        func.sum(
            case(
                (
                    (MessageFeedback.rating == "down")
                    & (MessageFeedback.signal_source == "explicit")
                    & (MessageFeedback.review_status != "dismissed"),
                    1,
                ),
                else_=0,
            )
        ),
        func.sum(
            case(
                (
                    (MessageFeedback.signal_source == "implicit_trigger")
                    & (MessageFeedback.review_status != "dismissed"),
                    1,
                ),
                else_=0,
            )
        ),
        func.sum(
            case(
                (
                    (MessageFeedback.rating == "down")
                    & (MessageFeedback.review_status == "open"),
                    1,
                ),
                else_=0,
            )
        ),
    ).one()

    total = int(agg[0] or 0)
    likes = int(agg[1] or 0)
    explicit_dislikes = int(agg[2] or 0)
    implicit_triggers = int(agg[3] or 0)
    open_triage = int(agg[4] or 0)
    denom = likes + explicit_dislikes + implicit_triggers
    sat_rate = round((likes / denom) * 100.0, 1) if denom > 0 else 100.0
    learned_summary = ml_feedback_service.get_learned_model_summary()

    return AdminFeedbackQueueResponse(
        summary=AdminFeedbackSummaryOut(
            total=total,
            total_likes=likes,
            explicit_dislikes=explicit_dislikes,
            implicit_triggers=implicit_triggers,
            open_triage_count=open_triage,
            satisfaction_rate=sat_rate,
            **learned_summary,
        ),
        items=[AdminFeedbackItemOut(**item.to_dict()) for item in snapshots[:150]],
    )


@router.patch(
    "/api/admin/feedback/{feedback_id}", response_model=AdminFeedbackPatchResponse
)
def update_admin_feedback_review_status(
    feedback_id: str,
    payload: AdminReviewFeedbackRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> AdminFeedbackPatchResponse:
    """Updates Admin review status (`open`, `resolved`, `dismissed`) and gates Online SGD Trigger training."""
    row = (
        db.query(MessageFeedback)
        .filter(MessageFeedback.id == feedback_id)
        .first()
    )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Feedback item not found.",
        )

    should_train_sgd = (
        row.signal_source == "implicit_trigger"
        and bool(row.comment)
        and payload.review_status in {"resolved", "dismissed"}
        and row.sgd_trained_state != payload.review_status
    )
    row.review_status = payload.review_status
    db.commit()
    db.refresh(row)

    if should_train_sgd:
        raw_text = re.sub(r"^Trigger\s*\([^)]*\):\s*", "", row.comment)
        sgd_label = 1.0 if payload.review_status == "resolved" else 0.0
        ml_feedback_service.train_trigger_sgd_step(
            raw_text,
            label=sgd_label,
            previous_question=row.question_text,
            db=db,
        )
        # Mark sgd_trained_state ONLY after SGD weight persistence succeeds so transient DB errors remain retryable
        row.sgd_trained_state = payload.review_status
        db.commit()
        db.refresh(row)

    ml_feedback_service.sync_from_db(db)
    return AdminFeedbackPatchResponse(
        ok=True,
        item=AdminFeedbackItemOut(**FeedbackEntrySnapshot.from_orm(row).to_dict()),
    )


@router.post(
    "/api/admin/feedback/bulk-review", response_model=BulkReviewFeedbackResponse
)
def bulk_update_admin_feedback_review_status(
    payload: BulkReviewFeedbackRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> BulkReviewFeedbackResponse:
    """Resolves, dismisses, or reopens multiple feedback items in one Admin action."""
    unique_ids = list(dict.fromkeys(fid.strip() for fid in payload.feedback_ids if fid.strip()))
    if not unique_ids:
        return BulkReviewFeedbackResponse(ok=True, updated_count=0)

    rows = (
        db.query(MessageFeedback)
        .filter(MessageFeedback.id.in_(unique_ids))
        .all()
    )
    sgd_candidates: list[MessageFeedback] = []
    for row in rows:
        should_train = (
            row.signal_source == "implicit_trigger"
            and bool(row.comment)
            and payload.review_status in {"resolved", "dismissed"}
            and row.sgd_trained_state != payload.review_status
        )
        row.review_status = payload.review_status
        if should_train:
            sgd_candidates.append(row)

    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while updating feedback review status.",
        ) from exc

    for row in sgd_candidates:
        raw_text = re.sub(r"^Trigger\s*\([^)]*\):\s*", "", row.comment)
        sgd_label = 1.0 if payload.review_status == "resolved" else 0.0
        try:
            ml_feedback_service.train_trigger_sgd_step(
                raw_text,
                label=sgd_label,
                previous_question=row.question_text,
                db=db,
            )
            # Mark trained only after SGD persistence succeeds so failures stay retryable
            row.sgd_trained_state = payload.review_status
            db.commit()
        except SQLAlchemyError:
            db.rollback()
            break

    ml_feedback_service.sync_from_db(db)
    return BulkReviewFeedbackResponse(ok=True, updated_count=len(rows))


@router.post(
    "/api/admin/feedback/triggers", response_model=CustomTriggerPhraseResponse
)
def add_or_suppress_custom_trigger(
    payload: CustomTriggerPhraseRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> CustomTriggerPhraseResponse:
    """Adds or suppresses an Admin-defined complaint trigger phrase (English/Tagalog/Ilocano)."""
    ml_feedback_service.sync_from_db(db)
    keys = ml_feedback_service.manage_custom_trigger_phrase(
        payload.phrase, action=payload.action, db=db
    )
    if not keys:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please enter a meaningful phrase (at least one keyword).",
        )
    return CustomTriggerPhraseResponse(ok=True, feature_keys=keys)


@router.post(
    "/api/admin/feedback/triggers/remove", response_model=RemoveTriggerFeatureResponse
)
def remove_custom_trigger_feature(
    payload: RemoveTriggerFeatureRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> RemoveTriggerFeatureResponse:
    """Removes a single learned trigger weight back to its default prior."""
    ml_feedback_service.sync_from_db(db)
    removed = ml_feedback_service.remove_learned_trigger_feature(
        payload.feature_key, db=db
    )
    return RemoveTriggerFeatureResponse(ok=True, removed=removed)


@router.post(
    "/api/admin/feedback/test-trigger", response_model=TestTriggerPhraseResponse
)
def test_admin_trigger_phrase(
    payload: TestTriggerPhraseRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> TestTriggerPhraseResponse:
    """Dry-runs a follow-up phrase against the dissatisfaction detector (0 API tokens)."""
    if not ml_feedback_service.is_hydrated():
        ml_feedback_service.sync_from_db(db)
    res = ml_feedback_service.test_trigger_phrase(
        payload.followup_message,
        previous_question=payload.previous_question,
    )
    return TestTriggerPhraseResponse(**res)


@router.post(
    "/api/admin/feedback/reset-model", response_model=ResetModelResponse
)
def reset_admin_ml_model(
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> ResetModelResponse:
    """Resets learned Online SGD trigger weights back to calibrated defaults."""
    ml_feedback_service.reset_learned_sgd_model(db=db)
    return ResetModelResponse(ok=True)
