"""Authentication utilities: bcrypt password hashing, JWT tokens, and Admin seeding."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import bcrypt
from fastapi import Depends, HTTPException, Request, status
import jwt
from sqlalchemy.orm import Session

from app.config import ALLOWED_JWT_ALGORITHMS, settings
from app.database import get_db
from app.models import User


def hash_password(plain_password: str) -> str:
    """Hashes a plaintext password with bcrypt (truncating at 72 UTF-8 bytes)."""
    secret_bytes = plain_password.encode("utf-8")[:72]
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(secret_bytes, salt)
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verifies a plaintext password against a bcrypt hash."""
    try:
        secret_bytes = plain_password.encode("utf-8")[:72]
        return bcrypt.checkpw(secret_bytes, password_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(user_id: str, email: str, role: str) -> str:
    """Creates a signed JWT access token with sub, email, role, iat, and exp claims."""
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=settings.jwt_expire_minutes)
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "iat": now,
        "exp": expire,
    }
    alg = (
        settings.jwt_algorithm
        if settings.jwt_algorithm in ALLOWED_JWT_ALGORITHMS
        else "HS256"
    )
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=alg)


def decode_access_token(token: str) -> dict[str, str]:
    """Decodes and validates a JWT access token, requiring sub and exp claims."""
    alg = (
        settings.jwt_algorithm
        if settings.jwt_algorithm in ALLOWED_JWT_ALGORITHMS
        else "HS256"
    )
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[alg],
            options={"require": ["sub", "exp"]},
        )
        return {
            "sub": str(payload.get("sub", "")),
            "email": str(payload.get("email", "")),
            "role": str(payload.get("role", "user")),
        }
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
        ) from exc


def _extract_bearer_token(request: Request) -> str | None:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header.removeprefix("Bearer ").strip()
    cookie_token = request.cookies.get("hamaka_token") or request.cookies.get(
        "medaxis_token"
    )
    if cookie_token:
        return cookie_token
    return None


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    """Requires a valid JWT and returns the corresponding User ORM instance."""
    token = _extract_bearer_token(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    claims = decode_access_token(token)
    user = db.query(User).filter(User.id == claims["sub"]).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user no longer exists.",
        )
    return user


def get_effective_role(user: User) -> str:
    """Returns the user's effective RBAC role, downgrading unapproved accounts to 'user'."""
    approval = (
        getattr(user, "approval_status", "approved") or "approved"
    ).strip().lower()
    if approval != "approved":
        return "user"
    raw_role = (user.role or "user").strip().lower()
    return raw_role if raw_role in {"admin", "staff", "user"} else "user"


def require_admin(
    current_user: User = Depends(get_current_user),
) -> User:
    """Requires an authenticated, approved User with effective role == 'admin'."""
    if get_effective_role(current_user) != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required.",
        )
    return current_user


def seed_initial_admin(db: Session) -> User | None:
    """Seeds or syncs the initial Admin user on startup from environment variables."""
    if not settings.admin_email or not settings.admin_password:
        return None
    existing = (
        db.query(User)
        .filter(User.email == settings.admin_email.lower())
        .first()
    )
    if existing:
        updated = False
        if existing.role != "admin":
            existing.role = "admin"
            updated = True
        if getattr(existing, "approval_status", "approved") != "approved":
            existing.approval_status = "approved"
            updated = True
        if not verify_password(settings.admin_password, existing.password_hash):
            existing.password_hash = hash_password(settings.admin_password)
            updated = True
        if updated:
            db.commit()
            db.refresh(existing)
        return existing

    admin_user = User(
        email=settings.admin_email.lower(),
        password_hash=hash_password(settings.admin_password),
        role="admin",
        approval_status="approved",
    )
    db.add(admin_user)
    db.commit()
    db.refresh(admin_user)
    return admin_user
