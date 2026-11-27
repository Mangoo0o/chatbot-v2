"""Admin API routes: persistent Google Sheet Link Registry, live sync, and user RBAC management."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth import require_admin
from app.config import settings
from app.database import get_db
from app.models import Conversation, SheetLink, User
from app.sheets_service import (
    extract_google_spreadsheet_id,
    is_placeholder_workbook_title,
    sanitize_mention_key,
    sheet_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)


class AddSheetLinkRequest(BaseModel):
    """Request payload for connecting and syncing a shared Google Sheet link."""

    workbook_title: str = Field(default="", max_length=255)
    mention_key: str = Field(default="")
    shared_url: str = Field(..., min_length=10, max_length=2048)
    spreadsheet_id: str = Field(default="")
    tabs: list[str] = Field(default_factory=list)
    access_scope: Literal["admin", "staff", "user"] = Field(default="admin")


class UpdateUserRoleRequest(BaseModel):
    """Request payload for updating a user's RBAC role and approval status."""

    role: Literal["admin", "staff", "user"] | None = None
    approval_status: Literal["approved", "pending"] | None = None


class SheetLinkOut(BaseModel):
    """Serialized Google Sheet link metadata and rows."""

    id: str
    mentionKey: str
    workbookTitle: str
    tabsSummary: str
    tabNames: list[str]
    rowCount: int
    headers: list[str]
    rows: list[dict[str, str]]
    sharedUrl: str
    spreadsheetId: str
    connectionState: str
    accessScope: str
    lastSyncedAt: str


class SheetLinksResponse(BaseModel):
    """Envelope containing all connected Google Sheet links."""

    workbooks: list[SheetLinkOut]


class DeleteLinkResponse(BaseModel):
    """Envelope returned after deleting a Google Sheet link."""

    ok: bool
    deleted_id: str
    workbooks: list[SheetLinkOut]


class UserAccountOut(BaseModel):
    """Serialized user account summary for Admin RBAC management."""

    id: str
    email: str
    role: str
    user_level: int = 1
    approval_status: str = "approved"
    created_at: str


class DeleteUserResponse(BaseModel):
    """Envelope returned after rejecting or removing a user account."""

    ok: bool
    deleted_id: str


class UserListResponse(BaseModel):
    """Envelope containing all registered user accounts."""

    users: list[UserAccountOut]


def _safe_json_list(raw_json: str, fallback: list[Any]) -> list[Any]:
    try:
        parsed = json.loads(raw_json or "[]")
        return parsed if isinstance(parsed, list) else fallback
    except json.JSONDecodeError:
        return fallback


def _serialize_sheet_link(link: SheetLink) -> dict[str, Any]:
    headers = [str(h) for h in _safe_json_list(link.headers_json, [])]
    raw_rows = _safe_json_list(link.rows_json, [])
    rows = [r for r in raw_rows if isinstance(r, dict)]
    tab_names = [
        str(t) for t in _safe_json_list(link.tabs_json, [link.tabs_summary])
    ]
    return {
        "id": link.id,
        "mentionKey": link.mention_key,
        "workbookTitle": link.workbook_title,
        "tabsSummary": link.tabs_summary,
        "tabNames": tab_names,
        "rowCount": link.row_count,
        "headers": headers,
        "rows": rows,
        "sharedUrl": link.shared_url,
        "spreadsheetId": link.spreadsheet_id,
        "connectionState": link.connection_state,
        "accessScope": link.access_scope,
        "lastSyncedAt": link.last_synced_at,
    }


def sync_memory_cache_from_db(db: Session) -> list[dict[str, Any]]:
    """Loads fresh persisted SheetLink rows (bypassing stale ORM identity-map state) into the in-memory RBAC cache."""
    links = (
        db.query(SheetLink)
        .populate_existing()
        .order_by(SheetLink.created_at.asc())
        .all()
    )
    serialized = [_serialize_sheet_link(link) for link in links]
    sheet_service.set_cached_workbooks(serialized)
    return serialized


def _upsert_sheet_link_record(
    db: Session,
    spreadsheet_id: str,
    mention_key: str,
    workbook_title: str,
    shared_url: str,
    access_scope: str,
    fetched: dict[str, Any],
) -> SheetLink:
    existing = (
        db.query(SheetLink)
        .filter(
            (SheetLink.spreadsheet_id == spreadsheet_id)
            & (SheetLink.mention_key == mention_key)
        )
        .first()
    )
    if existing is None:
        same_sheet_rows = (
            db.query(SheetLink)
            .filter(SheetLink.spreadsheet_id == spreadsheet_id)
            .all()
        )
        for candidate in same_sheet_rows:
            if is_placeholder_workbook_title(
                candidate.workbook_title, spreadsheet_id
            ) or len(same_sheet_rows) == 1:
                existing = candidate
                break

    if existing:
        existing.workbook_title = workbook_title
        existing.mention_key = mention_key
        existing.shared_url = shared_url
        existing.tabs_summary = fetched["tabsSummary"]
        existing.tabs_json = json.dumps(fetched["tabNames"])
        existing.row_count = fetched["rowCount"]
        existing.headers_json = json.dumps(fetched["headers"])
        existing.rows_json = json.dumps(fetched["rows"])
        existing.connection_state = "Connected"
        existing.access_scope = access_scope
        existing.last_synced_at = fetched["lastSyncedAt"]
        db.commit()
        db.refresh(existing)
        return existing

    new_link = SheetLink(
        workbook_title=workbook_title,
        mention_key=mention_key,
        shared_url=shared_url,
        spreadsheet_id=spreadsheet_id,
        tabs_summary=fetched["tabsSummary"],
        tabs_json=json.dumps(fetched["tabNames"]),
        row_count=fetched["rowCount"],
        headers_json=json.dumps(fetched["headers"]),
        rows_json=json.dumps(fetched["rows"]),
        connection_state="Connected",
        access_scope=access_scope,
        last_synced_at=fetched["lastSyncedAt"],
    )
    db.add(new_link)
    db.commit()
    db.refresh(new_link)
    return new_link


@router.get("/sheets/links", response_model=SheetLinksResponse)
def list_sheet_links(db: Session = Depends(get_db)) -> SheetLinksResponse:
    """Returns all saved Google Sheet links from the database."""
    workbooks = sync_memory_cache_from_db(db)
    return SheetLinksResponse(workbooks=workbooks)


@router.post("/sheets/links", response_model=SheetLinksResponse)
def add_or_update_sheet_link(
    payload: AddSheetLinkRequest,
    db: Session = Depends(get_db),
) -> SheetLinksResponse:
    """Fetches a shared Google Sheet server-side (all tabs or requested tabs) and saves it to the DB."""
    spreadsheet_id = payload.spreadsheet_id.strip() or (
        extract_google_spreadsheet_id(payload.shared_url) or ""
    )
    if not spreadsheet_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid Google Sheet link. Expected https://docs.google.com/spreadsheets/d/<ID>/edit",
        )

    requested_title = payload.workbook_title.strip()

    try:
        fetched = sheet_service.fetch_workbook_from_google(
            spreadsheet_id=spreadsheet_id,
            workbook_title=requested_title,
            shared_url=payload.shared_url.strip(),
            requested_tabs=payload.tabs,
            access_scope=payload.access_scope,
        )
    except Exception as exc:
        logger.warning(
            "Failed to fetch Google Sheet %s: %s",
            spreadsheet_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Failed to fetch Google Sheet. Verify the link is shared as "
                "'Anyone with the link can view' or with the configured Service Account."
            ),
        ) from exc

    workbook_title = (
        str(fetched.get("workbookTitle") or "").strip()
        or requested_title
        or f"Sheet_{spreadsheet_id[:6]}"
    )
    raw_mention = payload.mention_key.strip()
    if not raw_mention or is_placeholder_workbook_title(
        raw_mention, spreadsheet_id
    ):
        mention_key = sanitize_mention_key(workbook_title)
    else:
        mention_key = sanitize_mention_key(raw_mention)

    _upsert_sheet_link_record(
        db=db,
        spreadsheet_id=spreadsheet_id,
        mention_key=mention_key,
        workbook_title=workbook_title,
        shared_url=payload.shared_url.strip(),
        access_scope=payload.access_scope,
        fetched=fetched,
    )
    workbooks = sync_memory_cache_from_db(db)
    return SheetLinksResponse(workbooks=workbooks)


def refresh_sheet_links_from_google(
    db: Session,
    target_keys: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetches live Google Sheet rows in parallel, updates PostgreSQL/SQLite, and refreshes memory cache."""
    links = db.query(SheetLink).order_by(SheetLink.created_at.asc()).all()
    if not links:
        return sync_memory_cache_from_db(db)

    if target_keys:
        normalized_targets = {k.strip().lower() for k in target_keys if k.strip()}
        links_to_sync = [
            link
            for link in links
            if link.mention_key.lower() in normalized_targets
            or link.workbook_title.lower() in normalized_targets
        ]
    else:
        links_to_sync = links

    if not links_to_sync:
        return sync_memory_cache_from_db(db)

    def _fetch_one(
        link_id: str,
        spreadsheet_id: str,
        title_hint: str,
        shared_url: str,
        access_scope: str,
    ) -> tuple[str, dict[str, Any] | None, str | None]:
        try:
            fetched = sheet_service.fetch_workbook_from_google(
                spreadsheet_id=spreadsheet_id,
                workbook_title=title_hint,
                shared_url=shared_url,
                requested_tabs=[],
                access_scope=access_scope,
            )
            return link_id, fetched, None
        except Exception as exc:
            return link_id, None, type(exc).__name__

    fetch_tasks = [
        (
            link.id,
            link.spreadsheet_id,
            ""
            if is_placeholder_workbook_title(
                link.workbook_title, link.spreadsheet_id
            )
            else link.workbook_title,
            link.shared_url,
            link.access_scope,
        )
        for link in links_to_sync
    ]

    results_by_id: dict[str, tuple[dict[str, Any] | None, str | None]] = {}
    if len(fetch_tasks) == 1:
        lid, fetched_data, err_name = _fetch_one(*fetch_tasks[0])
        results_by_id[lid] = (fetched_data, err_name)
    else:
        max_workers = min(4, len(fetch_tasks))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_fetch_one, *args) for args in fetch_tasks]
            for fut in futures:
                lid, fetched_data, err_name = fut.result()
                results_by_id[lid] = (fetched_data, err_name)

    with sheet_service._refresh_lock:
        fresh_links = (
            db.query(SheetLink)
            .populate_existing()
            .filter(SheetLink.id.in_(list(results_by_id.keys())))
            .all()
        )
        any_succeeded = False
        any_changed = False
        for link in fresh_links:
            fetched, err_name = results_by_id.get(link.id, (None, "UnknownError"))
            if fetched is not None:
                any_succeeded = True
                resolved_title = (
                    str(fetched.get("workbookTitle") or "").strip()
                    or link.workbook_title
                )
                new_tabs_json = json.dumps(fetched["tabNames"])
                new_headers_json = json.dumps(fetched["headers"])
                new_rows_json = json.dumps(fetched["rows"])
                content_changed = (
                    link.workbook_title != resolved_title
                    or link.tabs_json != new_tabs_json
                    or link.headers_json != new_headers_json
                    or link.rows_json != new_rows_json
                    or link.connection_state != "Connected"
                )
                if content_changed:
                    any_changed = True
                    link.workbook_title = resolved_title
                    if is_placeholder_workbook_title(
                        link.mention_key, link.spreadsheet_id
                    ):
                        link.mention_key = sanitize_mention_key(resolved_title)
                    link.tabs_summary = fetched["tabsSummary"]
                    link.tabs_json = new_tabs_json
                    link.row_count = fetched["rowCount"]
                    link.headers_json = new_headers_json
                    link.rows_json = new_rows_json
                    link.connection_state = "Connected"
                link.last_synced_at = fetched["lastSyncedAt"]
            else:
                logger.warning(
                    "Live sync failed for sheet %s (%s): %s",
                    link.workbook_title,
                    link.spreadsheet_id,
                    err_name,
                )
                link.connection_state = "Attention"

        db.commit()
        if any_changed or not sheet_service.get_cached_workbook_count():
            return sync_memory_cache_from_db(db)
        if any_succeeded:
            sheet_service.touch_sync_epoch()
        return sheet_service.get_cached_workbooks()


@router.post("/sheets/sync", response_model=SheetLinksResponse)
def sync_all_sheet_links(db: Session = Depends(get_db)) -> SheetLinksResponse:
    """Re-fetches all registered Google Sheet links in parallel and updates the DB and cache."""
    workbooks = refresh_sheet_links_from_google(db)
    return SheetLinksResponse(workbooks=workbooks)


@router.delete("/sheets/links/{link_id}", response_model=DeleteLinkResponse)
def delete_sheet_link(
    link_id: str,
    db: Session = Depends(get_db),
) -> DeleteLinkResponse:
    """Deletes a connected Google Sheet link by database ID, mention key, or spreadsheet ID."""
    target = (
        db.query(SheetLink)
        .filter(
            (SheetLink.id == link_id)
            | (SheetLink.mention_key == link_id)
            | (SheetLink.spreadsheet_id == link_id)
        )
        .first()
    )
    if not target:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sheet link not found.",
        )

    db.delete(target)
    db.commit()
    workbooks = sync_memory_cache_from_db(db)
    return DeleteLinkResponse(ok=True, deleted_id=link_id, workbooks=workbooks)


def _role_to_level(role: str) -> int:
    normalized = (role or "user").strip().lower()
    if normalized == "admin":
        return 3
    if normalized == "staff":
        return 2
    return 1


def _serialize_user_account(u: User) -> UserAccountOut:
    status_val = getattr(u, "approval_status", "approved") or "approved"
    return UserAccountOut(
        id=u.id,
        email=u.email,
        role=u.role,
        user_level=_role_to_level(u.role),
        approval_status=status_val,
        created_at=u.created_at.isoformat(),
    )


@router.get("/users", response_model=UserListResponse)
def list_users(
    include_guests: bool = False,
    db: Session = Depends(get_db),
) -> UserListResponse:
    """Lists registered user accounts, their approval status, and their RBAC user levels."""
    query = db.query(User)
    if not include_guests:
        query = query.filter(
            ~User.email.like("guest_%@guest.hamaka.local"),
            ~User.email.like("guest_%@guest.medaxis.local"),
        )
    users = query.order_by(User.created_at.desc()).all()
    serialized = [_serialize_user_account(u) for u in users]
    serialized.sort(
        key=lambda item: (0 if item.approval_status == "pending" else 1)
    )
    return UserListResponse(users=serialized)


def _is_guest_email(email: str) -> bool:
    normalized = (email or "").strip().lower()
    return normalized.startswith("guest_") and (
        normalized.endswith("@guest.hamaka.local")
        or normalized.endswith("@guest.medaxis.local")
    )


def _count_approved_admins(db: Session) -> int:
    return (
        db.query(User)
        .filter(
            User.role == "admin",
            User.approval_status == "approved",
        )
        .count()
    )


@router.patch("/users/{user_id}/role", response_model=UserAccountOut)
def update_user_role(
    user_id: str,
    payload: UpdateUserRoleRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> UserAccountOut:
    """Approves a user account and/or updates their RBAC level ('user', 'staff', or 'admin')."""
    if payload.role is None and payload.approval_status is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must specify role and/or approval_status to update.",
        )
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    if _is_guest_email(user.email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Ephemeral guest sessions cannot be modified or promoted.",
        )
    if user.id == current_user.id:
        if (payload.role is not None and payload.role != "admin") or (
            payload.approval_status == "pending"
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot demote or unapprove your own active admin account.",
            )
    is_target_approved_admin = (
        user.role == "admin"
        and getattr(user, "approval_status", "approved") == "approved"
    )
    will_lose_admin = (payload.role is not None and payload.role != "admin") or (
        payload.approval_status == "pending"
    )
    if is_target_approved_admin and will_lose_admin:
        if (
            settings.admin_email
            and user.email.lower() == settings.admin_email.lower()
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot demote or unapprove the primary system admin account.",
            )
        if _count_approved_admins(db) <= 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot demote the last remaining approved admin account.",
            )

    if payload.role is not None:
        user.role = payload.role
    if payload.approval_status is not None:
        user.approval_status = payload.approval_status
    elif (
        payload.role is not None
        and getattr(user, "approval_status", "approved") == "pending"
    ):
        user.approval_status = "approved"

    try:
        db.commit()
        db.refresh(user)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database error updating user %s: %s", user_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while updating user account.",
        ) from exc
    return _serialize_user_account(user)


@router.delete("/users/{user_id}", response_model=DeleteUserResponse)
def delete_user_account(
    user_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> DeleteUserResponse:
    """Rejects or deletes a user account and cascades owned conversations safely."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    if user.id == current_user.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete your own active admin account.",
        )
    if (
        settings.admin_email
        and user.email.lower() == settings.admin_email.lower()
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete the primary system admin account.",
        )
    if (
        user.role == "admin"
        and getattr(user, "approval_status", "approved") == "approved"
        and _count_approved_admins(db) <= 1
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete the last remaining approved admin account.",
        )

    try:
        owned_conversations = (
            db.query(Conversation)
            .filter(Conversation.user_id == user.id)
            .all()
        )
        for conv in owned_conversations:
            db.delete(conv)
        db.delete(user)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database error deleting user %s: %s", user_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while deleting user account.",
        ) from exc
    return DeleteUserResponse(ok=True, deleted_id=user_id)
