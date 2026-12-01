"""SQLAlchemy database engine and session lifecycle management."""

from __future__ import annotations

from collections.abc import Generator
import logging
from typing import Any

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

logger = logging.getLogger(__name__)

_IS_SQLITE = settings.database_url.startswith("sqlite")

connect_args: dict[str, Any] = (
    {"check_same_thread": False, "timeout": 30} if _IS_SQLITE else {}
)

engine_kwargs: dict[str, Any] = {
    "connect_args": connect_args,
    "pool_pre_ping": True,
}
if not _IS_SQLITE:
    engine_kwargs.update(
        {
            "pool_size": 10,
            "max_overflow": 20,
            "pool_timeout": 30,
            "pool_recycle": 1800,
        }
    )

engine = create_engine(settings.database_url, **engine_kwargs)


@event.listens_for(engine, "connect")
def _configure_sqlite_connection(dbapi_connection: Any, _connection_record: Any) -> None:
    """Enables foreign keys, WAL mode, and busy timeout on SQLite connections."""
    if not _IS_SQLITE:
        return
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=30000")
        if ":memory:" not in settings.database_url:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
    finally:
        cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy models."""


def ensure_schema_migrations(target_engine: Engine) -> None:
    """Safely adds newly introduced columns and indexes to existing SQLite/PostgreSQL tables."""
    inspector = inspect(target_engine)
    if not inspector.has_table("users"):
        return
    existing_cols = {col["name"] for col in inspector.get_columns("users")}
    with target_engine.begin() as conn:
        if "approval_status" not in existing_cols:
            logger.info("Migrating users table: adding approval_status column.")
            conn.execute(
                text(
                    "ALTER TABLE users ADD COLUMN approval_status VARCHAR(32) NOT NULL DEFAULT 'approved'"
                )
            )
        user_additions = (
            ("full_name", "ALTER TABLE users ADD COLUMN full_name VARCHAR(120) NOT NULL DEFAULT ''"),
            ("department", "ALTER TABLE users ADD COLUMN department VARCHAR(120) NOT NULL DEFAULT ''"),
            ("permissions_version", "ALTER TABLE users ADD COLUMN permissions_version INTEGER NOT NULL DEFAULT 1"),
            ("approved_by", "ALTER TABLE users ADD COLUMN approved_by VARCHAR(255) NOT NULL DEFAULT ''"),
            ("approved_at", "ALTER TABLE users ADD COLUMN approved_at TIMESTAMP NULL"),
            ("approval_notified_at", "ALTER TABLE users ADD COLUMN approval_notified_at TIMESTAMP NULL"),
        )
        for col_name, ddl in user_additions:
            if col_name not in existing_cols:
                logger.info("Migrating users table: adding %s column.", col_name)
                try:
                    with conn.begin_nested():
                        conn.execute(text(ddl))
                except (OperationalError, ProgrammingError):
                    logger.debug("%s column already migrated by concurrent worker.", col_name)
        conn.execute(
            text(
                "UPDATE users SET approval_status = 'approved' "
                "WHERE approval_status IS NULL OR approval_status NOT IN ('approved', 'pending', 'suspended')"
            )
        )
        conn.execute(
            text(
                "UPDATE users SET role = 'user' "
                "WHERE role IS NULL OR role NOT IN ('user', 'staff', 'admin')"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_users_approval_status_role "
                "ON users (approval_status, role)"
            )
        )
        if inspector.has_table("messages"):
            msg_cols = {col["name"] for col in inspector.get_columns("messages")}
            if "trace_metadata_json" not in msg_cols:
                conn.execute(
                    text(
                        "ALTER TABLE messages ADD COLUMN trace_metadata_json TEXT NOT NULL DEFAULT '{}'"
                    )
                )
            if "perm_fingerprint" not in msg_cols:
                try:
                    with conn.begin_nested():
                        conn.execute(
                            text(
                                "ALTER TABLE messages ADD COLUMN perm_fingerprint VARCHAR(64) NOT NULL DEFAULT ''"
                            )
                        )
                except (OperationalError, ProgrammingError):
                    logger.debug("perm_fingerprint column already migrated by concurrent worker.")
        if inspector.has_table("user_sheet_permissions"):
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_user_sheet_permissions_user_sheet "
                    "ON user_sheet_permissions (user_id, sheet_link_id)"
                )
            )
        if inspector.has_table("security_audit_logs"):
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_security_audit_created_event "
                    "ON security_audit_logs (created_at, event_type)"
                )
            )
        if inspector.has_table("verified_knowledge"):
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_verified_knowledge_active_scope "
                    "ON verified_knowledge (is_active, access_scope, workbook_scope)"
                )
            )
        if inspector.has_table("message_feedback"):
            fb_cols = {
                col["name"] for col in inspector.get_columns("message_feedback")
            }
            if "sgd_trained_state" not in fb_cols:
                conn.execute(
                    text(
                        "ALTER TABLE message_feedback ADD COLUMN sgd_trained_state VARCHAR(16) NOT NULL DEFAULT ''"
                    )
                )
            fb_indexes = {
                idx["name"] for idx in inspector.get_indexes("message_feedback")
            }
            if "ix_message_feedback_status_source" not in fb_indexes:
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_message_feedback_status_source "
                        "ON message_feedback (review_status, signal_source, rating)"
                    )
                )
        if inspector.has_table("feedback_trigger_model"):
            ftm_cols = {
                col["name"]
                for col in inspector.get_columns("feedback_trigger_model")
            }
            if "adagrad_json" not in ftm_cols:
                try:
                    with conn.begin_nested():
                        conn.execute(
                            text(
                                "ALTER TABLE feedback_trigger_model ADD COLUMN adagrad_json TEXT NOT NULL DEFAULT '{}'"
                            )
                        )
                except (OperationalError, ProgrammingError):
                    logger.debug("adagrad_json column already migrated by concurrent worker.")


def get_db() -> Generator[Session, None, None]:
    """Yields a database session and rolls back on unhandled exceptions."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
