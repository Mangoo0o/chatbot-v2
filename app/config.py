"""Environment configuration for MedAxis Clinical AI."""

from __future__ import annotations

from dataclasses import dataclass
import os
import secrets

from dotenv import load_dotenv

load_dotenv()

ALLOWED_JWT_ALGORITHMS = frozenset({"HS256", "HS384", "HS512"})
_EPHEMERAL_JWT_SECRET = secrets.token_urlsafe(32)
_EPHEMERAL_ADMIN_PASSWORD = secrets.token_urlsafe(24)


def _normalize_database_url(raw_url: str) -> str:
    """Normalizes legacy postgres:// URI scheme to postgresql:// for SQLAlchemy."""
    if raw_url.startswith("postgres://"):
        return raw_url.replace("postgres://", "postgresql://", 1)
    return raw_url


@dataclass(frozen=True)
class Settings:
    """Immutable application configuration loaded from environment variables."""

    gemini_api_key: str
    gemini_model: str
    gemini_thinking_level: str
    google_sheet_id: str
    google_service_account_json: str
    sheet_cache_ttl_seconds: int
    database_url: str
    jwt_secret_key: str
    jwt_algorithm: str
    jwt_expire_minutes: int
    admin_email: str
    admin_password: str


def load_settings() -> Settings:
    """Loads configuration from environment variables with safe ephemeral defaults."""
    raw_alg = os.getenv("JWT_ALGORITHM", "HS256").strip()
    jwt_alg = raw_alg if raw_alg in ALLOWED_JWT_ALGORITHMS else "HS256"
    raw_secret = os.getenv("JWT_SECRET_KEY", "").strip()
    jwt_secret = raw_secret if len(raw_secret) >= 32 else _EPHEMERAL_JWT_SECRET
    raw_admin_pw = os.getenv("ADMIN_PASSWORD", "").strip()
    admin_pw = raw_admin_pw if raw_admin_pw else _EPHEMERAL_ADMIN_PASSWORD

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
        gemini_thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "medium").strip(),
        google_sheet_id=os.getenv("GOOGLE_SHEET_ID", "").strip(),
        google_service_account_json=os.getenv(
            "GOOGLE_SERVICE_ACCOUNT_JSON", ""
        ).strip(),
        sheet_cache_ttl_seconds=int(
            os.getenv("SHEET_CACHE_TTL_SECONDS", "300").strip()
        ),
        database_url=_normalize_database_url(
            os.getenv("DATABASE_URL", "sqlite:///./medaxis.db").strip()
        ),
        jwt_secret_key=jwt_secret,
        jwt_algorithm=jwt_alg,
        jwt_expire_minutes=int(os.getenv("JWT_EXPIRE_MINUTES", "1440").strip()),
        admin_email=os.getenv("ADMIN_EMAIL", "admin@medaxis.local").strip(),
        admin_password=admin_pw,
    )


settings = load_settings()
