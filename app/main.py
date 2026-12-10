"""FastAPI application entrypoint for HAMAKA."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import threading
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.auth import seed_initial_admin
from app.builtin_verified_rules import seed_builtin_verified_rules
from app.config import settings
from app.database import Base, SessionLocal, engine, ensure_schema_migrations
from app.hamaka_knowledge import warm_reference_corpus
from app.knowledge_service import knowledge_service
from app.ml_feedback_service import ml_feedback_service
import os
from app.reference_docs_service import reference_docs_service
from app.routes.admin_routes import (
    refresh_sheet_links_from_google,
    router as admin_router,
    sync_memory_cache_from_db,
)
from app.routes.reference_docs_routes import router as reference_docs_router
from app.routes.auth_routes import router as auth_router
from app.routes.chat_routes import router as chat_router
from app.routes.feedback_routes import router as feedback_router
from app.routes.knowledge_routes import router as knowledge_router
from app.semantic_rag import (
    hydrate_dense_embedding_cache,
    register_embedding_db_bind,
)
from app.sheets_service import sheet_service

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = REPO_ROOT / "static"
TEMPLATES_DIR = REPO_ROOT / "templates"


logger = logging.getLogger(__name__)


def _refresh_sheet_cache_from_db() -> list[dict[str, Any]]:
    """Callback registered with SheetService to reload cached workbooks from the DB on TTL expiry."""
    with SessionLocal() as db:
        return sync_memory_cache_from_db(db)


def _warm_runtime_indexes() -> None:
    """Pre-warms reference corpus BM25F index and per-role workbook search bundles off the critical startup path."""
    try:
        warm_reference_corpus()
        sheet_service.warm_role_bundles()
    except Exception as exc:
        logger.debug("Background runtime index warmup skipped: %s", type(exc).__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initializes database schema, seeds initial Admin user, and hydrates Google Sheet cache."""
    Base.metadata.create_all(bind=engine)
    ensure_schema_migrations(engine)
    register_embedding_db_bind(engine)
    sheet_service.register_refresh_callback(_refresh_sheet_cache_from_db)
    with SessionLocal() as db:
        seed_initial_admin(db)
        seed_builtin_verified_rules(db)
        sync_memory_cache_from_db(db)
        knowledge_service.sync_from_db(db)
        ml_feedback_service.sync_from_db(db)
        reference_docs_service.sync_from_db(db)
        hydrate_dense_embedding_cache(db)
    threading.Thread(
        target=_warm_runtime_indexes,
        name="hamaka-startup-warmup",
        daemon=True,
    ).start()
    stop_auto_sync = threading.Event()
    auto_sync_interval = max(
        0, int(os.getenv("GOOGLE_SHEET_AUTO_SYNC_SECONDS", "600"))
    )
    is_memory_db = ":memory:" in str(engine.url)
    if auto_sync_interval > 0 and not is_memory_db and not os.getenv("PYTEST_CURRENT_TEST"):
        def _auto_sync_loop() -> None:
            while not stop_auto_sync.wait(auto_sync_interval):
                try:
                    if sheet_service.get_cached_workbook_count() > 0:
                        with SessionLocal() as bg_db:
                            refresh_sheet_links_from_google(bg_db)
                except Exception as exc:
                    logger.debug("Proactive background sheet sync skipped: %s", type(exc).__name__)

        threading.Thread(
            target=_auto_sync_loop,
            name="hamaka-proactive-sheet-sync",
            daemon=True,
        ).start()
    try:
        yield
    finally:
        stop_auto_sync.set()
        register_embedding_db_bind(None)


app = FastAPI(
    title="HAMAKA",
    description="Google Sheets RBAC & Gemini 3.8 Flash Clinical Workspace API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(knowledge_router)
app.include_router(feedback_router)
app.include_router(reference_docs_router)
app.include_router(chat_router)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint for Railway and local readiness monitoring."""
    return {
        "status": "ok",
        "service": "hamaka-clinical-ai",
        "llm_provider": settings.llm_provider,
        "llm_model": (
            settings.local_llm_model
            if settings.is_ollama_provider
            else settings.gemini_model
        ),
        "connected_sheets": sheet_service.get_cached_workbook_count(),
    }


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR)), name="assets")


@app.get("/", include_in_schema=False)
def serve_spa_index() -> FileResponse:
    """Serves the compiled React + Astryx SPA from templates/index.html with no-cache headers."""
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.is_file():
        index_path = REPO_ROOT / "index.html"
    return FileResponse(
        str(index_path),
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )
