"""Authentication API routes: signup, login, logout, and current session profile."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
import secrets
import threading
import time
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth import (
    create_access_token,
    get_current_user,
    get_effective_role,
    hash_password,
    is_guest_email,
    verify_password,
)
from app.config import settings
from app.database import get_db
from app.models import Conversation, SheetLink, User, UserSheetPermission
from app.security_guard import record_security_audit_event

router = APIRouter(prefix="/api/auth", tags=["auth"])

EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
_DUMMY_PASSWORD_HASH = hash_password("hamaka-constant-time-shield-2026")
_RATE_LIMIT_LOCK = threading.Lock()
_RATE_LIMIT_BUCKETS: dict[str, list[float]] = defaultdict(list)


def reset_auth_rate_limits() -> None:
    """Clears in-memory auth rate limit counters (used by test fixtures)."""
    with _RATE_LIMIT_LOCK:
        _RATE_LIMIT_BUCKETS.clear()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _enforce_rate_limit(
    request: Request,
    action: str,
    max_attempts: int = 10,
    window_seconds: float = 60.0,
) -> None:
    now = time.monotonic()
    key = f"{action}:{_client_ip(request)}"
    cutoff = now - window_seconds
    with _RATE_LIMIT_LOCK:
        recent = [ts for ts in _RATE_LIMIT_BUCKETS[key] if ts > cutoff]
        if len(recent) >= max_attempts:
            _RATE_LIMIT_BUCKETS[key] = recent
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many authentication attempts. Please wait a minute and try again.",
            )
        recent.append(now)
        _RATE_LIMIT_BUCKETS[key] = recent


class AuthCredentialsRequest(BaseModel):
    """Credentials payload for user login."""

    email: str = Field(..., min_length=3, max_length=255, pattern=EMAIL_PATTERN)
    password: str = Field(..., min_length=8, max_length=72)


class AuthSignupRequest(AuthCredentialsRequest):
    """Registration payload with optional Full Name and Department/Section for Admin approval."""

    full_name: str = Field(default="", max_length=120)
    department: str = Field(default="", max_length=120)


class UserProfileResponse(BaseModel):
    """Serialized user profile returned after authentication."""

    id: str
    email: str
    full_name: str = ""
    department: str = ""
    role: str
    approval_status: str = "approved"
    approved_by: str = ""
    approved_at: str | None = None
    approval_notified_at: str | None = None
    permitted_sheet_count: int = 0


class AuthTokenResponse(BaseModel):
    """Authentication token and user profile payload."""

    access_token: str
    token_type: str = "bearer"
    user: UserProfileResponse


class LogoutResponse(BaseModel):
    """Confirmation payload after clearing the session cookie."""

    ok: bool


def _set_auth_cookie(request: Request, response: Response, token: str) -> None:
    is_https = (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
    )
    response.set_cookie(
        key="hamaka_token",
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=settings.jwt_expire_minutes * 60,
    )


def _count_permitted_sheets_for_user(
    db: Session | None,
    user: User,
    effective_role: str,
    approval_status: str,
) -> int:
    if db is None or is_guest_email(getattr(user, "email", "")) or approval_status != "approved":
        return 0
    if effective_role == "admin":
        return int(db.query(SheetLink).count())
    return int(
        db.query(UserSheetPermission)
        .filter(
            UserSheetPermission.user_id == user.id,
            (UserSheetPermission.can_view_names.is_(True))
            | (UserSheetPermission.can_view_other_info.is_(True)),
        )
        .count()
    )


def _serialize_profile(
    user: User,
    effective_role: str | None = None,
    *,
    db: Session | None = None,
) -> UserProfileResponse:
    role_val = effective_role if effective_role is not None else get_effective_role(user)
    approval_val = (getattr(user, "approval_status", "approved") or "approved").strip().lower()
    approved_at_dt = getattr(user, "approved_at", None)
    notified_at_dt = getattr(user, "approval_notified_at", None)
    return UserProfileResponse(
        id=user.id,
        email=user.email,
        full_name=(getattr(user, "full_name", "") or "").strip(),
        department=(getattr(user, "department", "") or "").strip(),
        role=role_val,
        approval_status=approval_val,
        approved_by=(getattr(user, "approved_by", "") or "").strip(),
        approved_at=approved_at_dt.isoformat() if approved_at_dt is not None else None,
        approval_notified_at=(
            notified_at_dt.isoformat() if notified_at_dt is not None else None
        ),
        permitted_sheet_count=_count_permitted_sheets_for_user(
            db, user, role_val, approval_val
        ),
    )


@router.post("/signup", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def signup(
    payload: AuthSignupRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Registers a new user account (`role='user'`, `approval_status='pending'`, 0 Google Sheets until approved)."""
    _enforce_rate_limit(request, "signup", max_attempts=10)
    normalized_email = payload.email.strip().lower()
    existing = db.query(User).filter(User.email == normalized_email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    clean_full_name = " ".join((payload.full_name or "").split())[:120]
    clean_department = " ".join((payload.department or "").split())[:120]
    user = User(
        email=normalized_email,
        password_hash=hash_password(payload.password),
        full_name=clean_full_name,
        department=clean_department,
        role="user",
        approval_status="pending",
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc
    db.refresh(user)

    token = create_access_token(user.id, user.email, user.role)
    _set_auth_cookie(request, response, token)
    return AuthTokenResponse(
        access_token=token,
        user=_serialize_profile(user, effective_role="user", db=db),
    )


@router.post("/login", response_model=AuthTokenResponse)
def login(
    payload: AuthCredentialsRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Authenticates a user or admin account and issues a JWT."""
    _enforce_rate_limit(request, "login", max_attempts=10)
    normalized_email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == normalized_email).first()
    if user is None:
        verify_password(payload.password, _DUMMY_PASSWORD_HASH)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if (
        getattr(user, "approval_status", "approved") or "approved"
    ).strip().lower() == "suspended":
        record_security_audit_event(
            db,
            event_type="suspended_login_blocked",
            severity="warning",
            user_id=user.id,
            user_email=user.email,
            target_resource="auth:login",
            detail="Blocked login attempt for a suspended account.",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been suspended by an Administrator. Contact an Admin to restore access.",
        )

    effective_role = get_effective_role(user)
    token = create_access_token(user.id, user.email, effective_role)
    _set_auth_cookie(request, response, token)
    return AuthTokenResponse(
        access_token=token,
        user=_serialize_profile(user, effective_role=effective_role, db=db),
    )


@router.post("/session", response_model=AuthTokenResponse)
def resolve_session(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Returns the cookie-authenticated user, or provisions an isolated guest (never 401)."""
    try:
        user = get_current_user(request, db)
    except HTTPException as exc:
        if exc.status_code == status.HTTP_403_FORBIDDEN:
            response.delete_cookie("hamaka_token")
            response.delete_cookie("medaxis_token")
        return login_as_guest(request, response, db)
    effective_role = get_effective_role(user)
    token = create_access_token(user.id, user.email, effective_role)
    _set_auth_cookie(request, response, token)
    return AuthTokenResponse(
        access_token=token,
        user=_serialize_profile(user, effective_role=effective_role, db=db),
    )


def _prune_stale_guests(db: Session) -> None:
    """Removes abandoned guest accounts older than 7 days with no conversations."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    active_user_ids = db.query(Conversation.user_id).filter(
        Conversation.user_id.isnot(None)
    )
    stale_guests = (
        db.query(User)
        .filter(
            User.email.like("guest_%@guest.hamaka.local"),
            User.created_at < cutoff,
            ~User.id.in_(active_user_ids),
        )
        .all()
    )
    for guest in stale_guests:
        db.delete(guest)


@router.post("/guest", response_model=AuthTokenResponse)
def login_as_guest(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Provisions a unique, isolated guest clinician account (`role='user'`)."""
    _enforce_rate_limit(request, "guest", max_attempts=15)
    _prune_stale_guests(db)
    guest_uid = uuid.uuid4().hex[:12]
    guest_email = f"guest_{guest_uid}@guest.hamaka.local"
    user = User(
        email=guest_email,
        password_hash=hash_password(secrets.token_urlsafe(24)),
        role="user",
    )
    db.add(user)
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not provision guest session.",
        ) from exc

    token = create_access_token(user.id, user.email, "user")
    _set_auth_cookie(request, response, token)
    return AuthTokenResponse(
        access_token=token,
        user=UserProfileResponse(id=user.id, email=user.email, role="user"),
    )


@router.post("/logout", response_model=LogoutResponse)
def logout(response: Response) -> LogoutResponse:
    """Clears the HTTP-only authentication cookie."""
    response.delete_cookie("hamaka_token")
    response.delete_cookie("medaxis_token")
    return LogoutResponse(ok=True)


@router.get("/me", response_model=UserProfileResponse)
def get_me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserProfileResponse:
    """Returns the currently authenticated user profile with live approval status and sheet count."""
    return _serialize_profile(current_user, db=db)


@router.post("/ack-approval", response_model=UserProfileResponse)
def acknowledge_approval_notice(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserProfileResponse:
    """Marks the one-time account approval notification as seen across devices."""
    if (
        getattr(current_user, "approval_status", "approved") == "approved"
        and getattr(current_user, "approved_at", None) is not None
        and getattr(current_user, "approval_notified_at", None) is None
    ):
        current_user.approval_notified_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(current_user)
    return _serialize_profile(current_user, db=db)
