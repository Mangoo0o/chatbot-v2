"""Environment configuration for HAMAKA."""

from __future__ import annotations

from dataclasses import dataclass
import os
import secrets

from dotenv import load_dotenv

load_dotenv()

ALLOWED_JWT_ALGORITHMS = frozenset({"HS256", "HS384", "HS512"})
ALLOWED_LLM_PROVIDERS = frozenset({"gemini", "ollama"})
_EPHEMERAL_JWT_SECRET = secrets.token_urlsafe(32)
_EPHEMERAL_ADMIN_PASSWORD = secrets.token_urlsafe(24)


def _normalize_database_url(raw_url: str) -> str:
    """Normalizes legacy postgres:// URI scheme to postgresql:// for SQLAlchemy."""
    if raw_url.startswith("postgres://"):
        return raw_url.replace("postgres://", "postgresql://", 1)
    return raw_url


def _normalize_local_llm_base_url(raw_url: str) -> str:
    """Normalizes and validates the local/tunnel Ollama base URL (http:// or https:// only)."""
    cleaned = (raw_url or "").strip().rstrip("/")
    if not cleaned:
        return "http://localhost:11434"
    lowered = cleaned.lower()
    if not (lowered.startswith("http://") or lowered.startswith("https://")):
        return "http://localhost:11434"
    # Reject scheme-only strings like "https://" with no host
    scheme_end = cleaned.find("://") + 3
    if not cleaned[scheme_end:].strip("/"):
        return "http://localhost:11434"
    return cleaned


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _parse_int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _parse_float_env(
    name: str, default: float, *, minimum: float, maximum: float
) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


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
    llm_provider: str = "gemini"
    local_llm_base_url: str = "http://localhost:11434"
    local_llm_model: str = "gemma3:4b"
    local_llm_num_ctx: int = 8192
    local_llm_keep_alive: str = "5m"
    local_llm_timeout_seconds: float = 120.0
    local_llm_api_key: str = ""
    cf_access_client_id: str = ""
    cf_access_client_secret: str = ""
    local_llm_fallback_to_gemini: bool = False
    local_llm_embed_model: str = "nomic-embed-text"
    local_llm_enable_tools: bool = True

    @property
    def is_ollama_provider(self) -> bool:
        """Returns True when the active LLM backend is local/tunnel Ollama."""
        return (self.llm_provider or "gemini").strip().lower() == "ollama"


def load_settings() -> Settings:
    """Loads configuration from environment variables with safe ephemeral defaults."""
    raw_alg = os.getenv("JWT_ALGORITHM", "HS256").strip()
    jwt_alg = raw_alg if raw_alg in ALLOWED_JWT_ALGORITHMS else "HS256"
    raw_secret = os.getenv("JWT_SECRET_KEY", "").strip()
    jwt_secret = raw_secret if len(raw_secret) >= 32 else _EPHEMERAL_JWT_SECRET
    raw_admin_pw = os.getenv("ADMIN_PASSWORD", "").strip()
    admin_pw = raw_admin_pw if raw_admin_pw else _EPHEMERAL_ADMIN_PASSWORD
    raw_provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    llm_provider = (
        raw_provider if raw_provider in ALLOWED_LLM_PROVIDERS else "gemini"
    )
    raw_keep_alive = os.getenv("LOCAL_LLM_KEEP_ALIVE")
    keep_alive = (
        raw_keep_alive.strip()
        if raw_keep_alive is not None and raw_keep_alive.strip() != ""
        else "5m"
    )

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "low").strip(),
        google_sheet_id=os.getenv("GOOGLE_SHEET_ID", "").strip(),
        google_service_account_json=os.getenv(
            "GOOGLE_SERVICE_ACCOUNT_JSON", ""
        ).strip(),
        sheet_cache_ttl_seconds=int(
            os.getenv("SHEET_CACHE_TTL_SECONDS", "60").strip()
        ),
        database_url=_normalize_database_url(
            os.getenv("DATABASE_URL", "sqlite:///./medaxis.db").strip()
        ),
        jwt_secret_key=jwt_secret,
        jwt_algorithm=jwt_alg,
        jwt_expire_minutes=int(os.getenv("JWT_EXPIRE_MINUTES", "1440").strip()),
        admin_email=os.getenv("ADMIN_EMAIL", "admin@hamaka.local").strip(),
        admin_password=admin_pw,
        llm_provider=llm_provider,
        local_llm_base_url=_normalize_local_llm_base_url(
            os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434")
        ),
        local_llm_model=(
            os.getenv("LOCAL_LLM_MODEL", "gemma3:4b").strip() or "gemma3:4b"
        ),
        local_llm_num_ctx=_parse_int_env(
            "LOCAL_LLM_NUM_CTX", 8192, minimum=1024, maximum=131072
        ),
        local_llm_keep_alive=keep_alive,
        local_llm_timeout_seconds=_parse_float_env(
            "LOCAL_LLM_TIMEOUT_SECONDS", 120.0, minimum=10.0, maximum=600.0
        ),
        local_llm_api_key=os.getenv("LOCAL_LLM_API_KEY", "").strip(),
        cf_access_client_id=os.getenv("CF_ACCESS_CLIENT_ID", "").strip(),
        cf_access_client_secret=os.getenv("CF_ACCESS_CLIENT_SECRET", "").strip(),
        local_llm_fallback_to_gemini=_parse_bool_env(
            "LOCAL_LLM_FALLBACK_TO_GEMINI", default=False
        ),
        local_llm_embed_model=(
            os.getenv("LOCAL_LLM_EMBED_MODEL", "nomic-embed-text").strip()
            if os.getenv("LOCAL_LLM_EMBED_MODEL") is not None
            else "nomic-embed-text"
        ),
        local_llm_enable_tools=_parse_bool_env(
            "LOCAL_LLM_ENABLE_TOOLS", default=True
        ),
    )


settings = load_settings()
