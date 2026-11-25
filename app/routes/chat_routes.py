"""Chat routes for conversation threads and Gemini 3.8 Flash SSE streaming."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, selectinload

from app.auth import get_current_user, get_effective_role
from app.database import get_db
from app.gemini_service import ChatStreamRequestContext, generate_chat_sse_stream
from app.knowledge_service import knowledge_service
from app.models import Conversation, Message, User
from app.routes.admin_routes import (
    SheetLinksResponse,
    refresh_sheet_links_from_google,
    sync_memory_cache_from_db,
)
from app.sheets_service import sheet_service

router = APIRouter(prefix="/api/chat", tags=["chat"])


class ChatStreamRequest(BaseModel):
    """Payload for streaming a chat prompt against connected Google Sheets."""

    thread_id: str = Field(default="", max_length=64)
    message: str = Field(..., min_length=1, max_length=12000)
    context_tabs: list[str] = Field(default_factory=list)
    model: str = Field(default="gemini-3.5-flash-lite")
    thinking_level: str = Field(default="low")
    verify_mode: bool = Field(default=False)
    previous_answer: str = Field(default="", max_length=12000)
    force_sync: bool = Field(default=False)


class ChatMessageOut(BaseModel):
    """Serialized chat turn message."""

    id: str
    sender: str
    text: str
    timestamp: str
    roleAtTurn: str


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
    """Lists RBAC-filtered Google Sheet metadata permitted for the authenticated user."""
    if not sheet_service.get_cached_workbooks():
        sync_memory_cache_from_db(db)
    effective_role = get_effective_role(current_user)
    workbooks = sheet_service.get_workbooks_for_role(role=effective_role)
    if effective_role != "admin":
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


@router.get("/threads", response_model=ThreadListResponse)
def list_threads(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ThreadListResponse:
    """Lists saved conversations strictly owned by the authenticated user."""
    conversations = (
        db.query(Conversation)
        .options(selectinload(Conversation.messages))
        .filter(Conversation.user_id == current_user.id)
        .order_by(Conversation.updated_at.desc())
        .limit(50)
        .all()
    )
    threads = [
        ChatThreadOut(
            id=conv.id,
            title=conv.title,
            updatedAt=conv.updated_at.isoformat(),
            status="success",
            statusLabel="Complete",
            messages=[
                ChatMessageOut(
                    id=msg.id,
                    sender=msg.sender,
                    text=msg.text,
                    timestamp=msg.created_at.isoformat(),
                    roleAtTurn=msg.role_at_turn,
                )
                for msg in conv.messages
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


def _persist_assistant_turn(
    db_bind: Any,
    conv_id: str,
    effective_role: str,
    full_text: str,
    new_interaction_id: str | None,
) -> None:
    if not full_text.strip():
        return
    with Session(bind=db_bind) as write_db:
        target_conv = (
            write_db.query(Conversation)
            .filter(Conversation.id == conv_id)
            .first()
        )
        if target_conv:
            if new_interaction_id:
                target_conv.previous_interaction_id = new_interaction_id
            target_conv.updated_at = datetime.now(timezone.utc)
            assistant_msg = Message(
                conversation_id=conv_id,
                sender="assistant",
                text=full_text,
                role_at_turn=effective_role,
            )
            write_db.add(assistant_msg)
            write_db.commit()


def _resolve_or_create_conversation(
    db: Session,
    current_user: User,
    thread_id: str,
    message: str,
) -> Conversation:
    conv = (
        db.query(Conversation)
        .options(selectinload(Conversation.messages))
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


def _resolve_connected_target_keys(
    message: str,
    context_tabs: list[str],
    role: str,
) -> set[str]:
    """Resolves @mentions and context_tabs strictly against known connected workbooks."""
    inline_mentions = re.findall(r"(?<![\w.])@([a-zA-Z0-9_-]+)", message or "")
    raw_targets = {
        key.strip().lower()
        for key in [*context_tabs, *inline_mentions]
        if key.strip()
    }
    if not raw_targets:
        return set()
    known_keys: set[str] = set()
    for wb in sheet_service.get_workbooks_for_role(role=role):
        for field_name in ("mentionKey", "workbookTitle"):
            val = str(wb.get(field_name, "")).strip().lower()
            if val:
                known_keys.add(val)
    return raw_targets & known_keys


@router.post("/stream")
def stream_chat(
    payload: ChatStreamRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Streams a Gemini 3.8 Flash response over SSE with hidden thinking and RBAC filtering."""
    if not sheet_service.get_cached_workbooks():
        sync_memory_cache_from_db(db)
    if not knowledge_service.is_hydrated():
        knowledge_service.sync_from_db(db)

    effective_role = get_effective_role(current_user)
    is_admin_verify = effective_role == "admin" and payload.verify_mode
    is_admin_force_sync = effective_role == "admin" and (
        payload.force_sync or payload.verify_mode
    )

    mentioned_sheets = _resolve_connected_target_keys(
        payload.message, payload.context_tabs, effective_role
    )
    if is_admin_force_sync:
        refresh_sheet_links_from_google(
            db, target_keys=mentioned_sheets or None
        )
    elif mentioned_sheets and sheet_service.cache_age_seconds() > 30.0:
        refresh_sheet_links_from_google(db, target_keys=mentioned_sheets)

    thread_id = payload.thread_id.strip() or f"thread-{uuid.uuid4()}"
    conv = _resolve_or_create_conversation(
        db=db,
        current_user=current_user,
        thread_id=thread_id,
        message=payload.message,
    )

    role_changed = any(
        msg.role_at_turn != effective_role for msg in (conv.messages or [])
    )
    prev_interaction_id = (
        None
        if (role_changed or is_admin_verify)
        else conv.previous_interaction_id
    )
    safe_history = tuple(
        (msg.sender, msg.text)
        for msg in (conv.messages or [])
        if msg.role_at_turn == effective_role
    )[-6:]

    stored_user_text = (
        f"[Double-check] {payload.message}"
        if is_admin_verify
        else payload.message
    )
    user_msg = Message(
        conversation_id=conv.id,
        sender="user",
        text=stored_user_text,
        role_at_turn=effective_role,
    )
    db.add(user_msg)
    db.commit()

    conv_id = conv.id
    db_bind = db.get_bind()
    stream_ctx = ChatStreamRequestContext(
        prompt=payload.message,
        role=effective_role,
        conversation_id=conv_id,
        model_name="gemini-3.8-flash" if is_admin_verify else payload.model,
        thinking_level="high" if is_admin_verify else payload.thinking_level,
        previous_interaction_id=prev_interaction_id,
        context_tabs=payload.context_tabs,
        recent_history=safe_history,
        verify_mode=is_admin_verify,
        previous_answer=payload.previous_answer if is_admin_verify else "",
        on_knowledge_used=lambda ids: knowledge_service.record_usage(
            db_bind, ids
        ),
        on_complete=lambda text, int_id: _persist_assistant_turn(
            db_bind, conv_id, effective_role, text, int_id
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
