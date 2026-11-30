"""Chat routes for conversation threads and Gemini 3.8 Flash SSE streaming."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import re
import threading
import time
from typing import Any
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.auth import build_user_sheet_access_policy, get_current_user, get_effective_role
from app.database import get_db
from app.gemini_service import ChatStreamRequestContext, generate_chat_sse_stream
from app.knowledge_service import knowledge_service
from app.reference_docs_service import reference_docs_service
from app.ml_feedback_service import (
    TurnRetrievalTrace,
    classify_implicit_dissatisfaction,
    ml_feedback_service,
)
from app.ml_types import sanitize_cell_label
from app.models import Conversation, Message, MessageFeedback, User
from app.routes.admin_routes import (
    SheetLinksResponse,
    refresh_sheet_links_from_google,
    sync_memory_cache_from_db,
)
from app.security_guard import record_security_audit_event
from app.sheets_service import UserSheetAccessPolicy, sheet_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])

_ROLE_PRIVILEGE_RANK: dict[str, int] = {"user": 1, "staff": 2, "admin": 3}
_STREAM_RATE_LOCK = threading.Lock()
_STREAM_RATE_BUCKETS: dict[str, list[float]] = {}
_BG_SYNC_LOCK = threading.Lock()
_BG_SYNC_IN_FLIGHT: set[str] = set()


def _schedule_background_sheet_refresh(
    db_bind: Any,
    target_keys: set[str],
) -> None:
    """Triggers a per-sheet deduplicated non-blocking Google Sheets refresh using a fresh Session."""
    if not isinstance(db_bind, Engine) or not target_keys:
        return
    normalized_keys = {k.strip().lower() for k in target_keys if k.strip()}
    if not normalized_keys:
        return
    with _BG_SYNC_LOCK:
        pending_norm = normalized_keys - _BG_SYNC_IN_FLIGHT
        if not pending_norm:
            return
        _BG_SYNC_IN_FLIGHT.update(pending_norm)

    keys_to_refresh = {k for k in target_keys if k.strip().lower() in pending_norm}

    def _worker() -> None:
        try:
            with Session(bind=db_bind) as bg_db:
                refresh_sheet_links_from_google(bg_db, target_keys=keys_to_refresh)
        except Exception as exc:
            logger.warning(
                "Background mentioned-sheet refresh failed: %s", type(exc).__name__
            )
        finally:
            with _BG_SYNC_LOCK:
                _BG_SYNC_IN_FLIGHT.difference_update(pending_norm)

    threading.Thread(
        target=_worker,
        name="hamaka-mentioned-sheet-refresh",
        daemon=True,
    ).start()


def reset_chat_stream_rate_limits() -> None:
    """Clears per-user chat stream rate-limit buckets (used in tests)."""
    with _STREAM_RATE_LOCK:
        _STREAM_RATE_BUCKETS.clear()


def _enforce_stream_rate_limit(
    user_id: str,
    *,
    max_streams: int = 30,
    window_sec: float = 60.0,
) -> None:
    now = time.monotonic()
    cutoff = now - window_sec
    with _STREAM_RATE_LOCK:
        history = [ts for ts in _STREAM_RATE_BUCKETS.get(user_id, []) if ts > cutoff]
        if len(history) >= max_streams:
            _STREAM_RATE_BUCKETS[user_id] = history
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many chat requests in a short window. Please wait a moment.",
            )
        history.append(now)
        _STREAM_RATE_BUCKETS[user_id] = history


def _utc_iso(dt: datetime) -> str:
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return aware.astimezone(timezone.utc).isoformat()


class ChatStreamRequest(BaseModel):
    """Payload for streaming a chat prompt against connected Google Sheets."""

    thread_id: str = Field(default="", max_length=64)
    message: str = Field(..., min_length=1, max_length=12000)
    context_tabs: list[str] = Field(default_factory=list, max_length=25)
    model: str = Field(default="gemini-3.5-flash-lite")
    thinking_level: str = Field(default="low")
    answer_style: str = Field(default="concise", max_length=16)
    verify_mode: bool = Field(default=False)
    previous_answer: str = Field(default="", max_length=12000)
    force_sync: bool = Field(default=False)


class ChatMessageOut(BaseModel):
    """Serialized chat turn message with persisted feedback state."""

    id: str
    sender: str
    text: str
    timestamp: str
    roleAtTurn: str
    userFeedback: str | None = None
    userReasonTag: str = ""
    implicitFlagged: bool = False


class ChatThreadOut(BaseModel):
    """Serialized conversation thread with messages."""

    id: str
    title: str
    updatedAt: str
    status: str
    statusLabel: str
    messages: list[ChatMessageOut]


class ThreadListResponse(BaseModel):
    """Envelope containing user conversation threads."""

    threads: list[ChatThreadOut]


class DeleteThreadResponse(BaseModel):
    """Envelope confirming deletion of a conversation thread."""

    ok: bool


@router.get("/sheets", response_model=SheetLinksResponse)
def list_permitted_sheets(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SheetLinksResponse:
    """Lists RBAC- and per-user-permission-filtered Google Sheet metadata permitted for the authenticated user."""
    if sheet_service.get_cached_workbook_count() == 0:
        sync_memory_cache_from_db(db)
    effective_role = get_effective_role(current_user)
    policy = build_user_sheet_access_policy(db, current_user)
    workbooks = sheet_service.get_workbooks_for_role(
        role=effective_role, access_policy=policy
    )
    if not policy.is_admin:
        workbooks = [
            {
                **wb,
                "sharedUrl": "",
                "spreadsheetId": "",
                "rows": [],
            }
            for wb in workbooks
        ]
    return SheetLinksResponse(workbooks=workbooks)


def _load_thread_feedback_maps(
    db: Session,
    user_id: str,
    conv_ids: list[str],
) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """Batch-loads explicit thumb ratings, reason tags, and implicit flags by conversation IDs."""
    if not conv_ids:
        return {}, {}, set()
    fb_rows = (
        db.query(MessageFeedback)
        .filter(
            MessageFeedback.conversation_id.in_(conv_ids),
            MessageFeedback.user_id == user_id,
        )
        .all()
    )
    explicit_map: dict[str, str] = {}
    reason_map: dict[str, str] = {}
    implicit_set: set[str] = set()
    for fb in fb_rows:
        if fb.signal_source == "explicit":
            explicit_map[fb.message_id] = fb.rating
            reason_map[fb.message_id] = fb.reason_tag or ""
        elif fb.signal_source == "implicit_trigger" and fb.review_status != "dismissed":
            implicit_set.add(fb.message_id)
    return explicit_map, reason_map, implicit_set


def _is_message_visible_for_policy(
    msg: Message,
    caller_rank: int,
    policy: UserSheetAccessPolicy,
    current_perm_fp: str,
) -> bool:
    if policy.is_admin:
        return True
    if _ROLE_PRIVILEGE_RANK.get(msg.role_at_turn, 3) > caller_rank:
        return False
    msg_fp = (getattr(msg, "perm_fingerprint", "") or "").strip()
    if msg_fp == "admin":
        return False
    if policy.is_knowledge_only:
        return msg_fp in {"", "knowledge_only"}
    if msg_fp and msg_fp not in {current_perm_fp, "knowledge_only"}:
        return False
    return True


@router.get("/threads", response_model=ThreadListResponse)
def list_threads(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ThreadListResponse:
    """Lists saved conversations strictly owned by and permission-permitted for the authenticated user."""
    effective_role = get_effective_role(current_user)
    policy = build_user_sheet_access_policy(db, current_user)
    perm_fp = policy.fingerprint()
    caller_rank = _ROLE_PRIVILEGE_RANK.get(effective_role, 1)
    conversations = (
        db.query(Conversation)
        .options(selectinload(Conversation.messages))
        .filter(Conversation.user_id == current_user.id)
        .order_by(Conversation.updated_at.desc())
        .limit(50)
        .all()
    )
    conv_ids = [conv.id for conv in conversations]
    explicit_map, reason_map, implicit_set = _load_thread_feedback_maps(
        db, current_user.id, conv_ids
    )
    threads = [
        ChatThreadOut(
            id=conv.id,
            title=conv.title,
            updatedAt=_utc_iso(conv.updated_at),
            status="success",
            statusLabel="Complete",
            messages=[
                ChatMessageOut(
                    id=msg.id,
                    sender=msg.sender,
                    text=msg.text,
                    timestamp=_utc_iso(msg.created_at),
                    roleAtTurn=msg.role_at_turn,
                    userFeedback=explicit_map.get(msg.id),
                    userReasonTag=reason_map.get(msg.id, ""),
                    implicitFlagged=(msg.id in implicit_set),
                )
                for msg in conv.messages
                if _is_message_visible_for_policy(msg, caller_rank, policy, perm_fp)
            ],
        )
        for conv in conversations
    ]
    return ThreadListResponse(threads=threads)


@router.delete("/threads/{thread_id}", response_model=DeleteThreadResponse)
def delete_thread(
    thread_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DeleteThreadResponse:
    """Deletes a conversation thread owned by the authenticated user."""
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == thread_id,
            Conversation.user_id == current_user.id,
        )
        .first()
    )
    if conv:
        db.delete(conv)
        db.commit()
    return DeleteThreadResponse(ok=True)


def _next_monotonic_utc(prev_dt: datetime | None) -> datetime:
    """Ensures strictly monotonic timestamps even when 0-token fast-path replies finish inside the same OS clock tick."""
    now = datetime.now(timezone.utc)
    if prev_dt is None:
        return now
    aware_prev = prev_dt if prev_dt.tzinfo is not None else prev_dt.replace(tzinfo=timezone.utc)
    floor_dt = aware_prev + timedelta(milliseconds=1)
    return now if now >= floor_dt else floor_dt


def _persist_assistant_turn(
    db_bind: Any,
    conv_id: str,
    assistant_msg_id: str,
    effective_role: str,
    full_text: str,
    new_interaction_id: str | None,
    trace: TurnRetrievalTrace,
    user_created_at: datetime | None = None,
    perm_fingerprint: str = "",
) -> str | None:
    """Persists the completed assistant reply and retrieval trace safely."""
    if not full_text.strip():
        return None
    try:
        with Session(bind=db_bind, expire_on_commit=False) as write_db:
            target_conv = (
                write_db.query(Conversation)
                .filter(Conversation.id == conv_id)
                .first()
            )
            if not target_conv:
                return None
            assistant_ts = _next_monotonic_utc(user_created_at)
            target_conv.previous_interaction_id = new_interaction_id
            target_conv.updated_at = assistant_ts
            assistant_msg = Message(
                id=assistant_msg_id,
                conversation_id=conv_id,
                sender="assistant",
                text=full_text,
                role_at_turn=effective_role,
                perm_fingerprint=perm_fingerprint,
                trace_metadata_json=trace.to_json(),
                created_at=assistant_ts,
            )
            write_db.add(assistant_msg)
            write_db.commit()
        ml_feedback_service.record_turn_trace(assistant_msg_id, trace)
        return assistant_msg_id
    except SQLAlchemyError as exc:
        logger.error("Failed to persist assistant turn %s: %s", conv_id, type(exc).__name__)
        return None


def _resolve_or_create_conversation(
    db: Session,
    current_user: User,
    thread_id: str,
    message: str,
) -> Conversation:
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == thread_id)
        .first()
    )
    if conv is not None:
        if conv.user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to access this conversation.",
            )
        return conv

    title = f"{message[:44]}…" if len(message) > 44 else message
    new_conv = Conversation(
        id=thread_id,
        user_id=current_user.id,
        title=title,
    )
    db.add(new_conv)
    db.commit()
    db.refresh(new_conv)
    return new_conv


def _fetch_recent_conversation_messages(
    db: Session,
    conv_id: str,
    effective_role: str,
    *,
    perm_fingerprint: str = "",
    limit: int = 12,
) -> tuple[list[Message], bool]:
    """Loads only the latest `limit` messages plus an O(1) cross-role/permission-change existence check."""
    recent_desc = (
        db.query(Message)
        .filter(Message.conversation_id == conv_id)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
        .all()
    )
    prior_msgs = list(reversed(recent_desc))

    def _msg_perm_mismatch(msg: Message) -> bool:
        if msg.role_at_turn != effective_role:
            return True
        msg_fp = (getattr(msg, "perm_fingerprint", "") or "").strip()
        return bool(perm_fingerprint and msg_fp and msg_fp != perm_fingerprint)

    role_or_perm_changed = any(_msg_perm_mismatch(msg) for msg in prior_msgs)
    if not role_or_perm_changed and len(prior_msgs) == limit:
        role_or_perm_changed = (
            db.query(Message.id)
            .filter(
                Message.conversation_id == conv_id,
                (Message.role_at_turn != effective_role)
                | (
                    (Message.perm_fingerprint != "")
                    & (Message.perm_fingerprint != perm_fingerprint)
                ),
            )
            .first()
            is not None
        )
    return prior_msgs, role_or_perm_changed


def _resolve_connected_target_keys(
    message: str,
    context_tabs: list[str],
    role: str,
    *,
    access_policy: UserSheetAccessPolicy | None = None,
) -> set[str]:
    """Resolves @mentions and context_tabs strictly to canonical workbook `mentionKey`s."""
    inline_mentions = re.findall(r"(?<![\w.])@([a-zA-Z0-9_-]+)", message or "")
    raw_targets = {
        key.strip().lower()
        for key in [*context_tabs, *inline_mentions]
        if key.strip()
    }
    if not raw_targets:
        return set()
    resolved: set[str] = set()
    for m_key, w_title in sheet_service.get_workbook_metadata_for_role(
        role=role, access_policy=access_policy
    ):
        if m_key and (
            m_key.lower() in raw_targets
            or (w_title and w_title.lower() in raw_targets)
        ):
            resolved.add(m_key)
    return resolved


def _upsert_implicit_feedback_row(
    db: Session,
    conv_id: str,
    last_assistant: Message,
    user_id: str,
    effective_role: str,
    comment_note: str,
    confidence: int,
    prev_question: str,
    trace: TurnRetrievalTrace,
) -> None:
    """Upserts an `implicit_trigger` feedback record without reopening Admin-triaged rows."""
    for _attempt in range(2):
        existing = (
            db.query(MessageFeedback)
            .filter(
                MessageFeedback.message_id == last_assistant.id,
                MessageFeedback.user_id == user_id,
                MessageFeedback.signal_source == "implicit_trigger",
            )
            .first()
        )
        if existing is None:
            db.add(
                MessageFeedback(
                    message_id=last_assistant.id,
                    conversation_id=conv_id,
                    user_id=user_id,
                    user_role=effective_role,
                    rating="down",
                    signal_source="implicit_trigger",
                    reason_tag="implicit_dissatisfaction",
                    comment=comment_note,
                    trigger_confidence=confidence,
                    question_text=sanitize_cell_label(prev_question, 2000),
                    answer_text=sanitize_cell_label(str(last_assistant.text or ""), 4000),
                    workbook_scope=trace.workbook_scope,
                    matched_corpus_ids_json=json.dumps(list(trace.matched_corpus_ids)),
                    matched_knowledge_ids_json=json.dumps(list(trace.matched_knowledge_ids)),
                    review_status="open",
                )
            )
        else:
            existing.comment = comment_note
            existing.trigger_confidence = confidence
            if existing.review_status not in {"resolved", "dismissed"}:
                existing.review_status = "open"
        try:
            db.commit()
            return
        except IntegrityError:
            db.rollback()


def _detect_and_record_implicit_feedback(
    db: Session,
    conv_id: str,
    prior_msgs: list[Message],
    current_user: User,
    effective_role: str,
    followup_message: str,
) -> tuple[bool, str]:
    """Detects implicit dissatisfaction on the immediately preceding assistant turn and logs it."""
    if not prior_msgs or prior_msgs[-1].sender != "assistant":
        return False, ""
    last_assistant = prior_msgs[-1]
    if last_assistant.role_at_turn != effective_role:
        return False, ""

    prev_question = ""
    for idx in range(len(prior_msgs) - 2, -1, -1):
        if prior_msgs[idx].sender == "user":
            prev_question = str(prior_msgs[idx].text or "")
            break

    trig = classify_implicit_dissatisfaction(
        followup_message=followup_message,
        previous_question=prev_question,
        previous_answer=last_assistant.text,
    )
    if not trig.triggered:
        return False, ""

    if getattr(current_user, "approval_status", "approved") == "approved":
        ram_trace = ml_feedback_service.get_turn_trace(last_assistant.id)
        trace = (
            ram_trace
            if (
                ram_trace.workbook_scope
                or ram_trace.matched_corpus_ids
                or ram_trace.matched_knowledge_ids
            )
            else TurnRetrievalTrace.from_json(last_assistant.trace_metadata_json)
        )
        safe_followup = sanitize_cell_label(followup_message, 240)
        comment_note = f"Trigger ({trig.trigger_phrase}): {safe_followup}"
        _upsert_implicit_feedback_row(
            db=db,
            conv_id=conv_id,
            last_assistant=last_assistant,
            user_id=current_user.id,
            effective_role=effective_role,
            comment_note=comment_note,
            confidence=trig.confidence,
            prev_question=prev_question,
            trace=trace,
        )
        ml_feedback_service.sync_from_db(db)
    return True, trig.self_audit_hint


def _prepare_chat_caches_and_sheets(
    db: Session,
    message: str,
    context_tabs: list[str],
    effective_role: str,
    is_admin_force_sync: bool,
    *,
    access_policy: UserSheetAccessPolicy | None = None,
) -> set[str]:
    if sheet_service.get_cached_workbook_count() == 0:
        sync_memory_cache_from_db(db)
    if not knowledge_service.is_hydrated():
        knowledge_service.sync_from_db(db)
    if not ml_feedback_service.is_hydrated():
        ml_feedback_service.sync_from_db(db)
    if not reference_docs_service.is_hydrated():
        reference_docs_service.sync_from_db(db)

    mentioned_sheets = _resolve_connected_target_keys(
        message, context_tabs, effective_role, access_policy=access_policy
    )
    if is_admin_force_sync:
        refresh_sheet_links_from_google(db, target_keys=mentioned_sheets or None)
    elif mentioned_sheets and sheet_service.cache_age_seconds() > 30.0:
        _schedule_background_sheet_refresh(db.get_bind(), mentioned_sheets)
    return mentioned_sheets


def _extract_prior_workbook_scopes(
    prior_msgs: list[Message],
    effective_role: str,
    *,
    perm_fingerprint: str = "",
) -> tuple[str, ...]:
    """Recovers the immediately preceding permission-safe turn's active workbook scope from persisted trace metadata."""
    role_msgs = [
        msg
        for msg in prior_msgs
        if msg.role_at_turn == effective_role
        and (
            not perm_fingerprint
            or not (getattr(msg, "perm_fingerprint", "") or "").strip()
            or msg.perm_fingerprint == perm_fingerprint
        )
    ]
    if not role_msgs:
        return ()
    last_msg = role_msgs[-1]
    trace = TurnRetrievalTrace.from_json(last_msg.trace_metadata_json)
    if trace.workbook_scope:
        return (trace.workbook_scope,)
    # If the latest assistant reply had no workbook scope, check if the preceding user turn had an explicit chip scope
    if last_msg.sender == "assistant" and len(role_msgs) >= 2:
        prev_user = role_msgs[-2]
        if prev_user.sender == "user":
            user_trace = TurnRetrievalTrace.from_json(prev_user.trace_metadata_json)
            if user_trace.workbook_scope and not (
                trace.matched_corpus_ids or trace.matched_knowledge_ids
            ):
                return (user_trace.workbook_scope,)
    return ()


@router.post("/stream")
def stream_chat(
    payload: ChatStreamRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Streams a Gemini 3.8 Flash response over SSE with hidden thinking and per-user RBAC filtering."""
    _enforce_stream_rate_limit(current_user.id)
    effective_role = get_effective_role(current_user)
    access_policy = build_user_sheet_access_policy(db, current_user)
    perm_fp = access_policy.fingerprint()
    is_admin_verify = access_policy.is_admin and payload.verify_mode
    is_admin_force_sync = access_policy.is_admin and (
        payload.force_sync or payload.verify_mode
    )
    mentioned_sheets = _prepare_chat_caches_and_sheets(
        db,
        payload.message,
        payload.context_tabs,
        effective_role,
        is_admin_force_sync,
        access_policy=access_policy,
    )

    thread_id = payload.thread_id.strip() or f"thread-{uuid.uuid4()}"
    conv = _resolve_or_create_conversation(
        db=db,
        current_user=current_user,
        thread_id=thread_id,
        message=payload.message,
    )
    conv_id = conv.id
    prior_msgs, role_or_perm_changed = _fetch_recent_conversation_messages(
        db=db,
        conv_id=conv_id,
        effective_role=effective_role,
        perm_fingerprint=perm_fp,
        limit=12,
    )
    saved_prev_int_id = conv.previous_interaction_id
    safe_history = tuple(
        (msg.sender, msg.text)
        for msg in prior_msgs
        if msg.role_at_turn == effective_role
        and (
            not (getattr(msg, "perm_fingerprint", "") or "").strip()
            or msg.perm_fingerprint == perm_fp
        )
    )[-12:]
    prior_workbook_scopes = _extract_prior_workbook_scopes(
        prior_msgs, effective_role, perm_fingerprint=perm_fp
    )

    implicit_flagged, implicit_hint = (
        (False, "")
        if is_admin_verify
        else _detect_and_record_implicit_feedback(
            db, conv_id, prior_msgs, current_user, effective_role, payload.message
        )
    )
    prev_interaction_id = (
        None
        if (role_or_perm_changed or is_admin_verify or implicit_flagged)
        else saved_prev_int_id
    )

    explicit_wb = sorted(mentioned_sheets)[0] if mentioned_sheets else ""
    stored_user_text = (
        f"[Double-check] {payload.message}" if is_admin_verify else payload.message
    )
    user_trace_json = (
        TurnRetrievalTrace(workbook_scope=explicit_wb).to_json()
        if explicit_wb
        else "{}"
    )
    user_created_at = _next_monotonic_utc(
        prior_msgs[-1].created_at if prior_msgs else None
    )
    db.add(
        Message(
            conversation_id=conv_id,
            sender="user",
            text=stored_user_text,
            role_at_turn=effective_role,
            perm_fingerprint=perm_fp,
            trace_metadata_json=user_trace_json,
            created_at=user_created_at,
        )
    )
    db.commit()
    # Snapshot primitive identity fields before closing the request Session (never touch detached ORM inside stream callbacks)
    audit_user_id = str(current_user.id)
    audit_user_email = str(current_user.email)
    db_bind = db.get_bind()
    db.close()

    assistant_msg_id = str(uuid.uuid4())
    trace_holder: list[TurnRetrievalTrace] = [
        TurnRetrievalTrace(workbook_scope=explicit_wb)
    ]

    def _capture_trace(
        c_ids: tuple[str, ...],
        k_ids: tuple[str, ...],
        wb_keys: tuple[str, ...],
    ) -> None:
        resolved_wb = explicit_wb or (wb_keys[0] if len(wb_keys) == 1 else "")
        trace_holder[0] = TurnRetrievalTrace(
            workbook_scope=resolved_wb,
            matched_corpus_ids=c_ids,
            matched_knowledge_ids=k_ids,
        )

    effective_thinking = (
        "high"
        if is_admin_verify
        else (
            "medium"
            if (implicit_flagged and payload.thinking_level == "low")
            else payload.thinking_level
        )
    )
    stream_ctx = ChatStreamRequestContext(
        prompt=payload.message,
        role=effective_role,
        conversation_id=conv_id,
        model_name="gemini-3.5-flash" if is_admin_verify else payload.model,
        thinking_level=effective_thinking,
        previous_interaction_id=prev_interaction_id,
        context_tabs=tuple(payload.context_tabs),
        prior_workbook_scopes=prior_workbook_scopes,
        recent_history=safe_history,
        verify_mode=is_admin_verify,
        previous_answer=payload.previous_answer if is_admin_verify else "",
        implicit_feedback_flagged=implicit_flagged,
        implicit_self_audit_hint=implicit_hint,
        access_policy=access_policy,
        answer_style=(
            "detailed"
            if (payload.answer_style or "").strip().lower() == "detailed"
            else "concise"
        ),
        on_knowledge_used=lambda ids: knowledge_service.record_usage(db_bind, ids),
        on_retrieval_trace=_capture_trace,
        on_security_event=lambda ev_type, sev, tgt, detail: record_security_audit_event(
            db_bind,
            event_type=ev_type,
            severity=sev,
            user_id=audit_user_id,
            user_email=audit_user_email,
            target_resource=tgt,
            detail=detail,
        ),
        on_complete=lambda text, int_id: _persist_assistant_turn(
            db_bind,
            conv_id,
            assistant_msg_id,
            effective_role,
            text,
            int_id,
            trace_holder[0],
            user_created_at=user_created_at,
            perm_fingerprint=perm_fp,
        ),
    )

    return StreamingResponse(
        generate_chat_sse_stream(stream_ctx),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
