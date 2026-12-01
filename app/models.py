"""SQLAlchemy ORM models for Users, Google Sheet Links, Conversations, and Messages."""

from __future__ import annotations

from datetime import datetime, timezone
import uuid

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class User(Base):
    """Application user account with RBAC role ('user', 'staff', or 'admin') and approval audit fields."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    department: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    role: Mapped[str] = mapped_column(
        String(32), default="user", index=True, nullable=False
    )
    approval_status: Mapped[str] = mapped_column(
        String(32), default="approved", index=True, nullable=False
    )
    permissions_version: Mapped[int] = mapped_column(
        Integer, default=1, nullable=False
    )
    approved_by: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    approved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    approval_notified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    sheet_permissions: Mapped[list[UserSheetPermission]] = relationship(
        "UserSheetPermission",
        back_populates="user",
        cascade="all, delete-orphan",
    )


class SheetLink(Base):
    """Registered Google Sheet link and cached worksheet data."""

    __tablename__ = "sheet_links"
    __table_args__ = (
        UniqueConstraint(
            "spreadsheet_id",
            "mention_key",
            name="uq_sheet_spreadsheet_mention",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid_str)
    workbook_title: Mapped[str] = mapped_column(String(255), nullable=False)
    mention_key: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    shared_url: Mapped[str] = mapped_column(Text, nullable=False)
    spreadsheet_id: Mapped[str] = mapped_column(
        String(128), index=True, nullable=False
    )
    tabs_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    tabs_summary: Mapped[str] = mapped_column(
        String(512), default="Primary Tab", nullable=False
    )
    access_scope: Mapped[str] = mapped_column(
        String(32), default="admin", nullable=False
    )
    row_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    headers_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    rows_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    connection_state: Mapped[str] = mapped_column(
        String(64), default="Connected", nullable=False
    )
    last_synced_at: Mapped[str] = mapped_column(
        String(64), default="", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    user_permissions: Mapped[list[UserSheetPermission]] = relationship(
        "UserSheetPermission",
        back_populates="sheet_link",
        cascade="all, delete-orphan",
    )


class UserSheetPermission(Base):
    """Per-user, per-sheet granular visibility flags (Names vs. Other Info)."""

    __tablename__ = "user_sheet_permissions"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "sheet_link_id",
            name="uq_user_sheet_permission",
        ),
        Index(
            "ix_user_sheet_permissions_user_sheet",
            "user_id",
            "sheet_link_id",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    sheet_link_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("sheet_links.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    can_view_names: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    can_view_other_info: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    updated_by: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )

    user: Mapped[User] = relationship("User", back_populates="sheet_permissions")
    sheet_link: Mapped[SheetLink] = relationship(
        "SheetLink", back_populates="user_permissions"
    )


class Conversation(Base):
    """Multi-turn chat thread storing Gemini interaction continuity."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid_str)
    user_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    previous_interaction_id: Mapped[str | None] = mapped_column(
        String(255), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )

    messages: Mapped[list[Message]] = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at, Message.id",
    )


class Message(Base):
    """Individual user or assistant turn within a Conversation."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid_str)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    sender: Mapped[str] = mapped_column(String(32), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    role_at_turn: Mapped[str] = mapped_column(
        String(32), default="admin", nullable=False
    )
    perm_fingerprint: Mapped[str] = mapped_column(
        String(64), default="", nullable=False
    )
    trace_metadata_json: Mapped[str] = mapped_column(
        Text, default="{}", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    conversation: Mapped[Conversation] = relationship(
        "Conversation", back_populates="messages"
    )


class VerifiedKnowledge(Base):
    """Admin-verified corrections, facts, and interpretation rules persisted across all threads."""

    __tablename__ = "verified_knowledge"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid_str)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    entry_type: Mapped[str] = mapped_column(
        String(16), default="fact", index=True, nullable=False
    )
    question_pattern: Mapped[str] = mapped_column(Text, default="", nullable=False)
    wrong_answer: Mapped[str] = mapped_column(Text, default="", nullable=False)
    verified_answer: Mapped[str] = mapped_column(Text, nullable=False)
    workbook_scope: Mapped[str] = mapped_column(
        String(128), default="", index=True, nullable=False
    )
    access_scope: Mapped[str] = mapped_column(
        String(32), default="user", index=True, nullable=False
    )
    is_pinned: Mapped[bool] = mapped_column(
        Boolean, default=False, index=True, nullable=False
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, index=True, nullable=False
    )
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    usage_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_by: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    updated_by: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )


class MessageFeedback(Base):
    """Explicit thumb ratings and implicit ML trigger-word dissatisfaction signals per assistant turn."""

    __tablename__ = "message_feedback"
    __table_args__ = (
        UniqueConstraint(
            "message_id",
            "user_id",
            "signal_source",
            name="uq_feedback_msg_user_source",
        ),
        Index(
            "ix_message_feedback_status_source",
            "review_status",
            "signal_source",
            "rating",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid_str)
    message_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("messages.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_role: Mapped[str] = mapped_column(
        String(32), default="user", index=True, nullable=False
    )
    rating: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    signal_source: Mapped[str] = mapped_column(
        String(24), default="explicit", index=True, nullable=False
    )
    reason_tag: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    comment: Mapped[str] = mapped_column(Text, default="", nullable=False)
    trigger_confidence: Mapped[int] = mapped_column(
        Integer, default=100, nullable=False
    )
    question_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    answer_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    workbook_scope: Mapped[str] = mapped_column(
        String(128), default="", index=True, nullable=False
    )
    matched_corpus_ids_json: Mapped[str] = mapped_column(
        Text, default="[]", nullable=False
    )
    matched_knowledge_ids_json: Mapped[str] = mapped_column(
        Text, default="[]", nullable=False
    )
    review_status: Mapped[str] = mapped_column(
        String(24), default="open", index=True, nullable=False
    )
    sgd_trained_state: Mapped[str] = mapped_column(
        String(16), default="", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )


class FeedbackTriggerModelState(Base):
    """Singleton persisted Online L2-Regularized Logistic SGD + AdaGrad state for trigger-word detection."""

    __tablename__ = "feedback_trigger_model"

    id: Mapped[str] = mapped_column(
        String(32), primary_key=True, default="singleton"
    )
    weights_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    adagrad_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    bias: Mapped[float] = mapped_column(Float, default=-1.15, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )


class DenseEmbeddingCache(Base):
    """Persistent SQLite/PostgreSQL cache for Gemini dense embedding vectors across deploys."""

    __tablename__ = "dense_embedding_cache"

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_name: Mapped[str] = mapped_column(
        String(64), default="gemini-embedding-001", index=True, nullable=False
    )
    corpus_signature: Mapped[str] = mapped_column(
        String(64), default="", index=True, nullable=False
    )
    vector_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )



class UploadedReferenceDoc(Base):
    """Admin-uploaded DOH-TRCLU reference document (PDF/DOCX/TXT/MD) with RBAC visibility scope."""

    __tablename__ = "uploaded_reference_docs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid_str)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    filename: Mapped[str] = mapped_column(String(200), nullable=False)
    content_type: Mapped[str] = mapped_column(
        String(128), default="application/octet-stream", nullable=False
    )
    access_scope: Mapped[str] = mapped_column(
        String(32), default="user", index=True, nullable=False
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, index=True, nullable=False
    )
    extracted_text: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    uploaded_by: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )


class SecurityAuditLog(Base):
    """Immutable audit trail of denied sheet probes, prompt-injection blocks, redactions, and permission edits."""

    __tablename__ = "security_audit_logs"
    __table_args__ = (
        Index(
            "ix_security_audit_created_event",
            "created_at",
            "event_type",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid_str)
    user_id: Mapped[str | None] = mapped_column(
        String(36), nullable=True, index=True
    )
    user_email: Mapped[str] = mapped_column(String(255), default="", index=True, nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), default="warning", index=True, nullable=False)
    target_resource: Mapped[str] = mapped_column(String(200), default="", nullable=False)
    detail: Mapped[str] = mapped_column(Text, default="", nullable=False)
    actor_email: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, index=True, nullable=False
    )
