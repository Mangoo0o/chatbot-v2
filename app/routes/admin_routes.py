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

from app.auth import is_guest_email, require_admin
from app.config import settings
from app.database import get_db
from app.models import Conversation, SecurityAuditLog, SheetLink, User, UserSheetPermission
from app.security_guard import record_security_audit_event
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
    """Request payload for updating a user's RBAC role and approval/suspension status."""

    role: Literal["admin", "staff", "user"] | None = None
    approval_status: Literal["approved", "pending", "suspended"] | None = None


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
    canViewNames: bool = True
    canViewOtherInfo: bool = True


class SheetLinksResponse(BaseModel):
    """Envelope containing all connected Google Sheet links."""

    workbooks: list[SheetLinkOut]


class DeleteLinkResponse(BaseModel):
    """Envelope returned after deleting a Google Sheet link."""

    ok: bool
    deleted_id: str
    workbooks: list[SheetLinkOut]


class UserAccountOut(BaseModel):
    """Serialized user account summary for Admin RBAC and per-sheet permission management."""

    id: str
    email: str
    full_name: str = ""
    department: str = ""
    role: str
    user_level: int = 1
    approval_status: str = "approved"
    approved_by: str = ""
    approved_at: str | None = None
    permissions_version: int = 1
    permitted_sheet_count: int = 0
    permitted_names_count: int = 0
    permitted_other_info_count: int = 0
    total_sheet_count: int = 0
    created_at: str


class SheetPermissionInput(BaseModel):
    """Per-sheet checkbox state submitted by an Admin."""

    sheet_link_id: str = Field(..., min_length=1, max_length=64)
    can_view_names: bool = False
    can_view_other_info: bool = False


class UpdateUserSheetPermissionsRequest(BaseModel):
    """Atomic update of per-sheet checkboxes, with optional approval and user level update."""

    permissions: list[SheetPermissionInput] = Field(default_factory=list, max_length=200)
    approve_user: bool | None = None
    role: Literal["admin", "staff", "user"] | None = None


class UserSheetPermissionItem(BaseModel):
    """Serialized per-sheet permission checkbox row for a single user."""

    sheet_link_id: str
    workbook_title: str
    mention_key: str
    tabs_summary: str
    row_count: int
    can_view_names: bool = False
    can_view_other_info: bool = False
    updated_by: str = ""
    updated_at: str | None = None


class UserSheetPermissionsResponse(BaseModel):
    """Full per-sheet permission matrix for one user account."""

    user: UserAccountOut
    is_admin_full_access: bool = False
    sheets: list[UserSheetPermissionItem]


class DeleteUserResponse(BaseModel):
    """Envelope returned after rejecting or removing a user account."""

    ok: bool
    deleted_id: str


class UserListResponse(BaseModel):
    """Envelope containing all registered user accounts."""

    users: list[UserAccountOut]


class SecurityAuditEventOut(BaseModel):
    """Serialized security & RBAC audit log event."""

    id: str
    user_id: str | None = None
    user_email: str = ""
    event_type: str
    severity: str = "warning"
    target_resource: str = ""
    detail: str = ""
    actor_email: str = ""
    created_at: str


class SecurityAuditSummaryOut(BaseModel):
    """Aggregate security audit alert counters for the Admin Security Audit Log view."""

    total: int = 0
    high_count: int = 0
    warning_count: int = 0
    denied_count: int = 0


class SecurityAuditLogResponse(BaseModel):
    """Envelope containing recent security audit events and alert summary counts."""

    events: list[SecurityAuditEventOut]
    summary: SecurityAuditSummaryOut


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


def _serialize_user_account(
    u: User,
    *,
    perm_stats: dict[str, tuple[int, int, int]] | None = None,
    total_sheets: int = 0,
) -> UserAccountOut:
    status_val = getattr(u, "approval_status", "approved") or "approved"
    is_approved_admin = (u.role == "admin" and status_val == "approved")
    if is_approved_admin:
        permitted_sheets = total_sheets
        permitted_names = total_sheets
        permitted_other = total_sheets
    elif status_val != "approved":
        permitted_sheets = 0
        permitted_names = 0
        permitted_other = 0
    else:
        permitted_sheets, permitted_names, permitted_other = (
            perm_stats.get(u.id, (0, 0, 0)) if perm_stats is not None else (0, 0, 0)
        )
    approved_at_dt = getattr(u, "approved_at", None)
    return UserAccountOut(
        id=u.id,
        email=u.email,
        full_name=(getattr(u, "full_name", "") or "").strip(),
        department=(getattr(u, "department", "") or "").strip(),
        role=u.role,
        user_level=_role_to_level(u.role),
        approval_status=status_val,
        approved_by=(getattr(u, "approved_by", "") or "").strip(),
        approved_at=approved_at_dt.isoformat() if approved_at_dt is not None else None,
        permissions_version=int(getattr(u, "permissions_version", 1) or 1),
        permitted_sheet_count=permitted_sheets,
        permitted_names_count=permitted_names,
        permitted_other_info_count=permitted_other,
        total_sheet_count=total_sheets,
        created_at=u.created_at.isoformat(),
    )


def _compute_permission_stats(
    db: Session,
    user_ids: list[str],
) -> tuple[dict[str, tuple[int, int, int]], int]:
    """Batch-loads per-user sheet permission counts and total connected sheet count in O(1) queries."""
    sheet_ids = {row[0] for row in db.query(SheetLink.id).all()}
    total_sheets = len(sheet_ids)
    stats: dict[str, list[int]] = {uid: [0, 0, 0] for uid in user_ids}
    if user_ids and sheet_ids:
        perm_rows = (
            db.query(UserSheetPermission)
            .filter(UserSheetPermission.user_id.in_(user_ids))
            .all()
        )
        for perm in perm_rows:
            if perm.sheet_link_id not in sheet_ids:
                continue
            bucket = stats.get(perm.user_id)
            if bucket is None:
                continue
            if perm.can_view_names or perm.can_view_other_info:
                bucket[0] += 1
            if perm.can_view_names:
                bucket[1] += 1
            if perm.can_view_other_info:
                bucket[2] += 1
    return {uid: (b[0], b[1], b[2]) for uid, b in stats.items()}, total_sheets


@router.get("/users", response_model=UserListResponse)
def list_users(
    include_guests: bool = False,
    db: Session = Depends(get_db),
) -> UserListResponse:
    """Lists registered user accounts, approval status, user levels, and per-sheet permission summaries."""
    query = db.query(User)
    if not include_guests:
        query = query.filter(
            ~User.email.like("guest_%@guest.hamaka.local"),
            ~User.email.like("guest_%@guest.medaxis.local"),
        )
    users = query.order_by(User.created_at.desc()).all()
    perm_stats, total_sheets = _compute_permission_stats(db, [u.id for u in users])
    serialized = [
        _serialize_user_account(u, perm_stats=perm_stats, total_sheets=total_sheets)
        for u in users
    ]
    status_order = {"pending": 0, "approved": 1, "suspended": 2}
    serialized.sort(
        key=lambda item: status_order.get(item.approval_status, 1)
    )
    return UserListResponse(users=serialized)


def _is_guest_email(email: str) -> bool:
    return is_guest_email(email)


def _count_approved_admins(db: Session) -> int:
    return (
        db.query(User)
        .filter(
            User.role == "admin",
            User.approval_status == "approved",
        )
        .count()
    )


def _validate_admin_role_change_guards(
    db: Session,
    target_user: User,
    current_user: User,
    *,
    next_role: str | None,
    next_approval: str | None,
) -> None:
    """Enforces self-demotion, primary-admin, guest, and last-admin safety guards."""
    if _is_guest_email(target_user.email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Ephemeral guest sessions cannot be modified or promoted.",
        )
    if target_user.id == current_user.id:
        if (next_role is not None and next_role != "admin") or (
            next_approval in {"pending", "suspended"}
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot demote, unapprove, or suspend your own active admin account.",
            )
    is_target_approved_admin = (
        target_user.role == "admin"
        and getattr(target_user, "approval_status", "approved") == "approved"
    )
    will_lose_admin = (next_role is not None and next_role != "admin") or (
        next_approval in {"pending", "suspended"}
    )
    if is_target_approved_admin and will_lose_admin:
        if (
            settings.admin_email
            and target_user.email.lower() == settings.admin_email.lower()
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot demote, unapprove, or suspend the primary system admin account.",
            )
        if _count_approved_admins(db) <= 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot demote or suspend the last remaining approved admin account.",
            )


@router.patch("/users/{user_id}/role", response_model=UserAccountOut)
def update_user_role(
    user_id: str,
    payload: UpdateUserRoleRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> UserAccountOut:
    """Approves, suspends, reactivates, and/or updates a user's RBAC level ('user', 'staff', or 'admin')."""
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
    _validate_admin_role_change_guards(
        db,
        user,
        current_user,
        next_role=payload.role,
        next_approval=payload.approval_status,
    )

    prev_status = getattr(user, "approval_status", "approved") or "approved"
    prev_role = user.role
    was_approved = prev_status == "approved"
    if payload.role is not None:
        user.role = payload.role
    if payload.approval_status is not None:
        user.approval_status = payload.approval_status
    elif payload.role is not None and prev_status == "pending":
        user.approval_status = "approved"

    if user.approval_status == "approved" and not was_approved:
        user.approved_by = current_user.email
        user.approved_at = datetime.now(timezone.utc)
        if prev_status == "pending":
            user.approval_notified_at = None
    user.permissions_version = int(getattr(user, "permissions_version", 1) or 1) + 1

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

    if user.approval_status == "suspended" and prev_status != "suspended":
        ev_type, ev_sev = "account_suspended", "high"
        ev_detail = f"Suspended account (previous status={prev_status}, role={prev_role})."
    elif prev_status == "suspended" and user.approval_status == "approved":
        ev_type, ev_sev = "account_reactivated", "info"
        ev_detail = f"Reactivated suspended account with role={user.role}."
    elif user.approval_status == "approved" and not was_approved:
        ev_type, ev_sev = "account_approved", "info"
        ev_detail = f"Approved account with role={user.role}."
    else:
        ev_type, ev_sev = "permission_changed", "info"
        ev_detail = (
            f"Updated account: role {prev_role} -> {user.role}, "
            f"status {prev_status} -> {user.approval_status}."
        )
    record_security_audit_event(
        db,
        event_type=ev_type,
        severity=ev_sev,
        user_id=user.id,
        user_email=user.email,
        target_resource=f"account:{user.role}",
        detail=ev_detail,
        actor_email=current_user.email,
    )

    perm_stats, total_sheets = _compute_permission_stats(db, [user.id])
    return _serialize_user_account(
        user, perm_stats=perm_stats, total_sheets=total_sheets
    )


def _build_user_permissions_response(
    db: Session,
    user: User,
) -> UserSheetPermissionsResponse:
    links = db.query(SheetLink).order_by(SheetLink.created_at.asc()).all()
    existing_perms = {
        p.sheet_link_id: p
        for p in db.query(UserSheetPermission)
        .filter(UserSheetPermission.user_id == user.id)
        .all()
    }
    is_admin_full = (
        user.role == "admin"
        and getattr(user, "approval_status", "approved") == "approved"
    )
    items: list[UserSheetPermissionItem] = []
    for link in links:
        perm = existing_perms.get(link.id)
        items.append(
            UserSheetPermissionItem(
                sheet_link_id=link.id,
                workbook_title=link.workbook_title,
                mention_key=link.mention_key,
                tabs_summary=link.tabs_summary,
                row_count=link.row_count,
                can_view_names=True if is_admin_full else bool(perm and perm.can_view_names),
                can_view_other_info=True if is_admin_full else bool(perm and perm.can_view_other_info),
                updated_by=(perm.updated_by if perm else ""),
                updated_at=(
                    perm.updated_at.isoformat()
                    if (perm is not None and perm.updated_at is not None)
                    else None
                ),
            )
        )
    perm_stats, total_sheets = _compute_permission_stats(db, [user.id])
    return UserSheetPermissionsResponse(
        user=_serialize_user_account(
            user, perm_stats=perm_stats, total_sheets=total_sheets
        ),
        is_admin_full_access=is_admin_full,
        sheets=items,
    )


@router.get(
    "/users/{user_id}/permissions",
    response_model=UserSheetPermissionsResponse,
)
def get_user_sheet_permissions(
    user_id: str,
    db: Session = Depends(get_db),
) -> UserSheetPermissionsResponse:
    """Returns the per-sheet Names & Other Info checkbox matrix for a specific user."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    if _is_guest_email(user.email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Ephemeral guest sessions cannot have sheet permissions configured.",
        )
    return _build_user_permissions_response(db, user)


@router.put(
    "/users/{user_id}/permissions",
    response_model=UserSheetPermissionsResponse,
)
def update_user_sheet_permissions(
    user_id: str,
    payload: UpdateUserSheetPermissionsRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> UserSheetPermissionsResponse:
    """Atomically updates a user's per-sheet Names / Other Info checkboxes, optional approval, and optional role."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    next_approval = (
        "approved"
        if payload.approve_user is True
        else ("pending" if payload.approve_user is False else None)
    )
    _validate_admin_role_change_guards(
        db,
        user,
        current_user,
        next_role=payload.role,
        next_approval=next_approval,
    )

    valid_sheet_ids = {row[0] for row in db.query(SheetLink.id).all()}
    existing_map = {
        p.sheet_link_id: p
        for p in db.query(UserSheetPermission)
        .filter(UserSheetPermission.user_id == user.id)
        .all()
    }
    now = datetime.now(timezone.utc)

    for entry in payload.permissions:
        sid = entry.sheet_link_id.strip()
        if sid not in valid_sheet_ids:
            continue
        existing = existing_map.get(sid)
        if existing is not None:
            existing.can_view_names = bool(entry.can_view_names)
            existing.can_view_other_info = bool(entry.can_view_other_info)
            existing.updated_by = current_user.email
            existing.updated_at = now
        elif entry.can_view_names or entry.can_view_other_info:
            db.add(
                UserSheetPermission(
                    user_id=user.id,
                    sheet_link_id=sid,
                    can_view_names=bool(entry.can_view_names),
                    can_view_other_info=bool(entry.can_view_other_info),
                    updated_by=current_user.email,
                    updated_at=now,
                )
            )

    prev_status = getattr(user, "approval_status", "approved") or "approved"
    was_approved = prev_status == "approved"
    if payload.role is not None:
        user.role = payload.role
    if next_approval is not None:
        user.approval_status = next_approval
    if user.approval_status == "approved" and not was_approved:
        user.approved_by = current_user.email
        user.approved_at = now
        if prev_status == "pending":
            user.approval_notified_at = None
    user.permissions_version = int(getattr(user, "permissions_version", 1) or 1) + 1

    try:
        db.commit()
        db.refresh(user)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Database error updating sheet permissions for user %s: %s", user_id, exc
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while saving user sheet permissions.",
        ) from exc

    names_granted = sum(1 for e in payload.permissions if e.can_view_names and e.sheet_link_id.strip() in valid_sheet_ids)
    other_granted = sum(1 for e in payload.permissions if e.can_view_other_info and e.sheet_link_id.strip() in valid_sheet_ids)
    if prev_status == "suspended" and user.approval_status == "approved":
        ev_type = "account_reactivated"
    elif user.approval_status == "approved" and not was_approved:
        ev_type = "account_approved"
    else:
        ev_type = "permission_changed"
    record_security_audit_event(
        db,
        event_type=ev_type,
        severity="info",
        user_id=user.id,
        user_email=user.email,
        target_resource=f"sheets:{names_granted}n/{other_granted}o",
        detail=(
            f"Saved per-sheet permissions (role={user.role}, status={user.approval_status}, "
            f"names={names_granted}, other_info={other_granted})."
        ),
        actor_email=current_user.email,
    )

    return _build_user_permissions_response(db, user)


@router.get("/security/audit", response_model=SecurityAuditLogResponse)
def list_security_audit_logs(
    event_type: str = "",
    severity: str = "",
    limit: int = 100,
    db: Session = Depends(get_db),
) -> SecurityAuditLogResponse:
    """Returns newest-first security & RBAC audit log events plus aggregate alert counts for Admins."""
    capped_limit = max(1, min(int(limit or 100), 200))
    clean_type = (event_type or "").strip()[:64]
    clean_sev = (severity or "").strip().lower()

    query = db.query(SecurityAuditLog)
    if clean_type:
        query = query.filter(SecurityAuditLog.event_type == clean_type)
    if clean_sev in {"info", "warning", "high"}:
        query = query.filter(SecurityAuditLog.severity == clean_sev)

    rows = (
        query.order_by(SecurityAuditLog.created_at.desc())
        .limit(capped_limit)
        .all()
    )

    total_count = db.query(SecurityAuditLog).count()
    high_count = (
        db.query(SecurityAuditLog)
        .filter(SecurityAuditLog.severity == "high")
        .count()
    )
    warning_count = (
        db.query(SecurityAuditLog)
        .filter(SecurityAuditLog.severity == "warning")
        .count()
    )
    denied_count = (
        db.query(SecurityAuditLog)
        .filter(
            SecurityAuditLog.event_type.in_(
                [
                    "access_denied_sheet",
                    "prompt_injection_blocked",
                    "bulk_export_blocked",
                    "restricted_name_probe",
                    "output_redaction_triggered",
                    "suspended_login_blocked",
                ]
            )
        )
        .count()
    )

    events = [
        SecurityAuditEventOut(
            id=row.id,
            user_id=row.user_id,
            user_email=row.user_email or "",
            event_type=row.event_type,
            severity=row.severity or "warning",
            target_resource=row.target_resource or "",
            detail=row.detail or "",
            actor_email=row.actor_email or "",
            created_at=row.created_at.isoformat(),
        )
        for row in rows
    ]
    return SecurityAuditLogResponse(
        events=events,
        summary=SecurityAuditSummaryOut(
            total=total_count,
            high_count=high_count,
            warning_count=warning_count,
            denied_count=denied_count,
        ),
    )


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

    deleted_email = user.email
    deleted_role = user.role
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
    record_security_audit_event(
        db,
        event_type="account_deleted",
        severity="high",
        user_id=user_id,
        user_email=deleted_email,
        target_resource=f"account:{deleted_role}",
        detail=f"Deleted user account ({deleted_email}, role={deleted_role}).",
        actor_email=current_user.email,
    )
    return DeleteUserResponse(ok=True, deleted_id=user_id)
