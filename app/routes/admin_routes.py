"""Admin API routes: persistent Google Sheet Link Registry, live sync, and user RBAC management."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth import require_admin
from app.database import get_db
from app.models import SheetLink, User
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
    access_scope: Literal["admin", "user"] = Field(default="admin")


class UpdateUserRoleRequest(BaseModel):
    """Request payload for updating a user's RBAC role."""

    role: Literal["admin", "user"]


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
    created_at: str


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
    """Loads all persisted SheetLink rows from the DB into the in-memory RBAC cache."""
    links = db.query(SheetLink).order_by(SheetLink.created_at.asc()).all()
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


@router.post("/sheets/sync", response_model=SheetLinksResponse)
def sync_all_sheet_links(db: Session = Depends(get_db)) -> SheetLinksResponse:
    """Re-fetches all registered Google Sheet links from Google Sheets and updates the DB and cache."""
    links = db.query(SheetLink).order_by(SheetLink.created_at.asc()).all()
    for link in links:
        requested_tabs = [
            str(t)
            for t in _safe_json_list(link.tabs_json, [])
            if t and t != "Primary Tab"
        ]
        title_hint = (
            ""
            if is_placeholder_workbook_title(
                link.workbook_title, link.spreadsheet_id
            )
            else link.workbook_title
        )
        try:
            fetched = sheet_service.fetch_workbook_from_google(
                spreadsheet_id=link.spreadsheet_id,
                workbook_title=title_hint,
                shared_url=link.shared_url,
                requested_tabs=requested_tabs,
                access_scope=link.access_scope,
            )
            resolved_title = (
                str(fetched.get("workbookTitle") or "").strip()
                or link.workbook_title
            )
            link.workbook_title = resolved_title
            if is_placeholder_workbook_title(
                link.mention_key, link.spreadsheet_id
            ):
                link.mention_key = sanitize_mention_key(resolved_title)
            link.tabs_summary = fetched["tabsSummary"]
            link.tabs_json = json.dumps(fetched["tabNames"])
            link.row_count = fetched["rowCount"]
            link.headers_json = json.dumps(fetched["headers"])
            link.rows_json = json.dumps(fetched["rows"])
            link.connection_state = "Connected"
            link.last_synced_at = fetched["lastSyncedAt"]
        except Exception as exc:
            logger.warning(
                "Sync failed for sheet %s (%s): %s",
                link.workbook_title,
                link.spreadsheet_id,
                type(exc).__name__,
            )
            link.connection_state = "Attention"

    db.commit()
    workbooks = sync_memory_cache_from_db(db)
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


@router.get("/users", response_model=UserListResponse)
def list_users(db: Session = Depends(get_db)) -> UserListResponse:
    """Lists all user accounts and their roles."""
    users = db.query(User).order_by(User.created_at.asc()).all()
    return UserListResponse(
        users=[
            UserAccountOut(
                id=u.id,
                email=u.email,
                role=u.role,
                created_at=u.created_at.isoformat(),
            )
            for u in users
        ]
    )


@router.patch("/users/{user_id}/role", response_model=UserAccountOut)
def update_user_role(
    user_id: str,
    payload: UpdateUserRoleRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
) -> UserAccountOut:
    """Promotes or demotes a user account between 'user' and 'admin'."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    if user.id == current_user.id and payload.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot demote your own active admin account.",
        )
    user.role = payload.role
    db.commit()
    db.refresh(user)
    return UserAccountOut(
        id=user.id,
        email=user.email,
        role=user.role,
        created_at=user.created_at.isoformat(),
    )
