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
from app.knowledge_service import (
    KnowledgeConflictProbe,
    build_smart_rule_draft,
    knowledge_service,
)
from app.ml_feedback_service import (
    FeedbackEntrySnapshot,
    TurnRetrievalTrace,
    ml_feedback_service,
)
from app.ml_types import sanitize_cell_label
from app.models import Message, MessageFeedback, User, VerifiedKnowledge
from app.sheets_service import sanitize_mention_key, sheet_service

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


class FeedbackPromotionCandidateOut(BaseModel):
    """Open negative feedback entry paired with a ready-to-save smart Verified Rule draft."""

    feedback_id: str
    reason_tag: str
    question_text: str
    answer_text: str
    comment: str
    workbook_scope: str
    draft_title: str
    draft_entry_type: Literal["fact", "rule"]
    draft_question_pattern: str
    draft_verified_answer: str
    draft_access_scope: Literal["user", "staff", "admin"]
    already_covered: bool = False


class FeedbackPromotionCandidatesResponse(BaseModel):
    """List of open feedback items ready for one-click promotion into Verified Knowledge."""

    candidates: list[FeedbackPromotionCandidateOut]


class PromoteFeedbackToRuleRequest(BaseModel):
    """Admin payload to promote a flagged feedback item directly into a Verified Rule."""

    title: str = Field(..., min_length=2, max_length=200)
    verified_answer: str = Field(..., min_length=2, max_length=6000)
    entry_type: Literal["fact", "rule"] = Field(default="fact")
    question_pattern: str = Field(default="", max_length=2000)
    workbook_scope: str = Field(default="", max_length=128)
    access_scope: Literal["user", "staff", "admin"] = Field(default="user")
    is_pinned: bool = Field(default=False)


class PromotedRuleSummaryOut(BaseModel):
    id: str
    title: str
    entry_type: str
    access_scope: str
    is_pinned: bool
    workbook_scope: str


class PromoteFeedbackToRuleResponse(BaseModel):
    ok: bool
    feedback_id: str
    feedback_review_status: str
    rule: PromotedRuleSummaryOut


_PROMO_ROLE_RANK = {"user": 0, "staff": 1, "admin": 2}


def _clamp_promoted_access_scope(access_scope: str, clean_wb: str) -> str:
    """Never lets a workbook-scoped promoted rule be visible to a wider role than its sheet."""
    if not clean_wb:
        return access_scope
    wb_low = clean_wb.lower()
    for wb in sheet_service.get_cached_workbooks():
        if str(wb.get("mentionKey", "")).strip().lower() == wb_low:
            wb_access = str(wb.get("accessScope", "admin")).strip().lower()
            if wb_access not in _PROMO_ROLE_RANK:
                wb_access = "admin"
            if _PROMO_ROLE_RANK.get(access_scope, 0) < _PROMO_ROLE_RANK[wb_access]:
                return wb_access
            return access_scope
    return access_scope


@router.get(
    "/api/admin/feedback/promotion-candidates",
    response_model=FeedbackPromotionCandidatesResponse,
)
def list_feedback_promotion_candidates(
    limit: int = 25,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> FeedbackPromotionCandidatesResponse:
    """Surfaces open negative feedback items with smart Verified Rule drafts for active learning."""
    capped = max(1, min(int(limit), 50))
    if not knowledge_service.is_hydrated():
        knowledge_service.sync_from_db(db)
    open_rows = (
        db.query(MessageFeedback)
        .filter(
            MessageFeedback.rating == "down",
            MessageFeedback.review_status == "open",
        )
        .order_by(MessageFeedback.created_at.desc())
        .limit(capped)
        .all()
    )
    available_wbs = sheet_service.get_cached_workbooks()
    out: list[FeedbackPromotionCandidateOut] = []
    for row in open_rows:
        note = (row.comment or "").strip() or (row.question_text or "").strip()
        draft = build_smart_rule_draft(
            note,
            question=row.question_text or "",
            wrong_answer=row.answer_text or "",
            workbook_scope=row.workbook_scope or "",
            available_workbooks=available_wbs,
        )
        raw_entry_type = str(draft.get("entry_type") or "fact").lower()
        entry_type: Literal["fact", "rule"] = "rule" if raw_entry_type == "rule" else "fact"
        raw_scope = str(draft.get("access_scope") or "user").lower()
        draft_scope: Literal["user", "staff", "admin"] = (
            raw_scope if raw_scope in {"user", "staff", "admin"} else "user"
        )
        clean_wb = sanitize_mention_key((draft.get("workbook_scope") or row.workbook_scope or "").lstrip("@"))
        clamped_scope = _clamp_promoted_access_scope(draft_scope, clean_wb)
        conflicts = knowledge_service.find_similar_entries(
            KnowledgeConflictProbe(
                title=str(draft.get("title") or ""),
                question_pattern=str(draft.get("question_pattern") or row.question_text or ""),
                verified_answer=str(draft.get("verified_answer") or note),
                workbook_scope=clean_wb,
            )
        )
        out.append(
            FeedbackPromotionCandidateOut(
                feedback_id=row.id,
                reason_tag=row.reason_tag or "",
                question_text=sanitize_cell_label(row.question_text or "", 400),
                answer_text=sanitize_cell_label(row.answer_text or "", 400),
                comment=sanitize_cell_label(row.comment or "", 400),
                workbook_scope=clean_wb,
                draft_title=sanitize_cell_label(str(draft.get("title") or "Verified Correction"), 160),
                draft_entry_type=entry_type,
                draft_question_pattern=str(draft.get("question_pattern") or row.question_text or "")[:1000],
                draft_verified_answer=str(draft.get("verified_answer") or note)[:2000],
                draft_access_scope=(
                    clamped_scope if clamped_scope in {"user", "staff", "admin"} else "admin"
                ),
                already_covered=bool(conflicts),
            )
        )
    return FeedbackPromotionCandidatesResponse(candidates=out)


@router.post(
    "/api/admin/feedback/{feedback_id}/promote",
    response_model=PromoteFeedbackToRuleResponse,
    status_code=status.HTTP_201_CREATED,
)
def promote_feedback_to_verified_rule(
    feedback_id: str,
    payload: PromoteFeedbackToRuleRequest,
    db: Session = Depends(get_db),
    current_admin: User = Depends(require_admin),
) -> PromoteFeedbackToRuleResponse:
    """Promotes a flagged feedback item directly into a Verified Knowledge rule and resolves it."""
    fb = db.query(MessageFeedback).filter(MessageFeedback.id == feedback_id).first()
    if fb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Feedback entry not found.",
        )

    raw_wb = (payload.workbook_scope or fb.workbook_scope or "").strip().lstrip("@")
    clean_wb = sanitize_mention_key(raw_wb) if raw_wb else ""
    safe_scope = _clamp_promoted_access_scope(payload.access_scope, clean_wb)
    q_pattern = (payload.question_pattern or fb.question_text or "").strip()[:2000]

    new_rule = VerifiedKnowledge(
        title=payload.title.strip()[:200],
        entry_type=payload.entry_type,
        question_pattern=q_pattern,
        wrong_answer=(fb.answer_text or "")[:6000],
        verified_answer=payload.verified_answer.strip()[:6000],
        workbook_scope=clean_wb,
        access_scope=safe_scope,
        is_pinned=bool(payload.is_pinned),
        is_active=True,
        created_by=current_admin.email,
        updated_by=current_admin.email,
    )
    fb.review_status = "resolved"

    try:
        db.add(new_rule)
        db.commit()
        db.refresh(new_rule)
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while promoting feedback to verified rule.",
        ) from exc

    knowledge_service.sync_from_db(db)
    ml_feedback_service.sync_from_db(db)
    return PromoteFeedbackToRuleResponse(
        ok=True,
        feedback_id=fb.id,
        feedback_review_status=fb.review_status,
        rule=PromotedRuleSummaryOut(
            id=new_rule.id,
            title=new_rule.title,
            entry_type=new_rule.entry_type,
            access_scope=new_rule.access_scope,
            is_pinned=bool(new_rule.is_pinned),
            workbook_scope=new_rule.workbook_scope or "",
        ),
    )
