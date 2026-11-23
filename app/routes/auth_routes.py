"""Authentication API routes: signup, login, logout, and current session profile."""

from __future__ import annotations

import secrets
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.config import settings
from app.database import get_db
from app.models import User

router = APIRouter(prefix="/api/auth", tags=["auth"])

EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class AuthCredentialsRequest(BaseModel):
    """Credentials payload for user signup and login."""

    email: str = Field(..., min_length=3, max_length=255, pattern=EMAIL_PATTERN)
    password: str = Field(..., min_length=8, max_length=72)


class UserProfileResponse(BaseModel):
    """Serialized user profile returned after authentication."""

    id: str
    email: str
    role: str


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


@router.post("/signup", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def signup(
    payload: AuthCredentialsRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Registers a new standard user account (`role='user'`)."""
    normalized_email = payload.email.strip().lower()
    existing = db.query(User).filter(User.email == normalized_email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        email=normalized_email,
        password_hash=hash_password(payload.password),
        role="user",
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
        user=UserProfileResponse(id=user.id, email=user.email, role=user.role),
    )


@router.post("/login", response_model=AuthTokenResponse)
def login(
    payload: AuthCredentialsRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Authenticates a user or admin account and issues a JWT."""
    normalized_email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == normalized_email).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token = create_access_token(user.id, user.email, user.role)
    _set_auth_cookie(request, response, token)
    return AuthTokenResponse(
        access_token=token,
        user=UserProfileResponse(id=user.id, email=user.email, role=user.role),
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
    except HTTPException:
        return login_as_guest(request, response, db)
    token = create_access_token(user.id, user.email, user.role)
    _set_auth_cookie(request, response, token)
    return AuthTokenResponse(
        access_token=token,
        user=UserProfileResponse(id=user.id, email=user.email, role=user.role),
    )


@router.post("/guest", response_model=AuthTokenResponse)
def login_as_guest(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Provisions a unique, isolated guest clinician account (`role='user'`)."""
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
def get_me(current_user: User = Depends(get_current_user)) -> UserProfileResponse:
    """Returns the currently authenticated user profile."""
    return UserProfileResponse(
        id=current_user.id,
        email=current_user.email,
        role=current_user.role,
    )
