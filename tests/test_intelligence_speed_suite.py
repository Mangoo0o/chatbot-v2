"""Comprehensive test suite for HAMAKA Speed, Caching, Bilingual Routing, Python Tool Calling, Follow-ups, Clinical Pulse, and Reference Doc Uploader."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import io
import json
from typing import Any, Iterator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app import gemini_service
from app.auth import seed_initial_admin
from app.config import settings
from app.database import Base, ensure_schema_migrations, get_db
from app.fast_responder import (
    CachedAnswerEntry,
    ExactResponseCache,
    ResponseCacheKey,
    normalize_query_for_cache,
    try_direct_fast_answer,
)
from app.knowledge_service import knowledge_service
from app.main import app
from app.ml_feedback_service import ml_feedback_service
from app.python_query_tool import (
    build_daily_clinical_pulse,
    generate_contextual_followups,
    run_filtered_sheet_query,
)
from app.query_router import SheetQueryIntent, normalize_bilingual_query
from app.reference_docs_service import reference_docs_service
from app.runtime_telemetry import runtime_telemetry
from app.sheets_service import sheet_service

TEST_ENGINE = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(
    autocommit=False, autoflush=False, bind=TEST_ENGINE
)


def _override_get_db() -> Iterator[Session]:
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


def _sample_residential_workbook() -> dict[str, Any]:
    return {
        "id": "wb-res",
        "mentionKey": "Form_4_Residential",
        "workbookTitle": "Form 4 - Residential",
        "tabsSummary": "Raw",
        "tabNames": ["Raw"],
        "rowCount": 4,
        "headers": ["Date", "Name", "Sex", "Province", "Phase", "Dorm Stay"],
        "rows": [
            {
                "_Tab": "Raw",
                "Date": "2025-05-10",
                "Name": "Dela Cruz, Juan",
                "Sex": "Male",
                "Province": "La Union",
                "Phase": "Senior Phase",
                "Dorm Stay": "120",
            },
            {
                "_Tab": "Raw",
                "Date": "2025-05-15",
                "Name": "Santos, Maria",
                "Sex": "Female",
                "Province": "La Union",
                "Phase": "IPA",
                "Dorm Stay": "30",
            },
            {
                "_Tab": "Raw",
                "Date": "2026-01-12",
                "Name": "Reyes, Pedro",
                "Sex": "Male",
                "Province": "Pangasinan",
                "Phase": "Junior Phase",
                "Dorm Stay": "60",
            },
            {
                "_Tab": "Raw",
                "Date": "2026-01-20",
                "Name": "Garcia, Ana",
                "Sex": "Female",
                "Province": "La Union",
                "Phase": "Senior Phase",
                "Dorm Stay": "90",
            },
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1234567890abcdef/edit",
        "spreadsheetId": "1234567890abcdef",
        "connectionState": "Connected",
        "accessScope": "admin",
        "lastSyncedAt": "2026-02-01T00:00:00Z",
    }


@contextmanager
def _make_client() -> Iterator[TestClient]:
    from app.routes.auth_routes import reset_auth_rate_limits
    from app.routes.chat_routes import reset_chat_stream_rate_limits
    from app.routes.feedback_routes import reset_feedback_rate_limits

    reset_auth_rate_limits()
    reset_chat_stream_rate_limits()
    reset_feedback_rate_limits()
    Base.metadata.drop_all(bind=TEST_ENGINE)
    Base.metadata.create_all(bind=TEST_ENGINE)
    ensure_schema_migrations(TEST_ENGINE)
    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            sheet_service.set_cached_workbooks([])
            knowledge_service.set_cached_entries(())
            ml_feedback_service.reset_in_memory_state()
            reference_docs_service.reset_in_memory_state()
            runtime_telemetry.reset()
            with TestingSessionLocal() as db:
                seed_initial_admin(db)
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)
        sheet_service.set_cached_workbooks([])
        knowledge_service.set_cached_entries(())
        ml_feedback_service.reset_in_memory_state()
        reference_docs_service.reset_in_memory_state()
        runtime_telemetry.reset()


def _login_admin(client: TestClient) -> dict[str, str]:
    res = client.post(
        "/api/auth/login",
        json={"email": settings.admin_email, "password": settings.admin_password},
    )
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _signup_user(
    client: TestClient,
    email: str,
    admin_headers: dict[str, str],
    role: str = "user",
) -> dict[str, str]:
    signup = client.post(
        "/api/auth/signup",
        json={"email": email, "password": "securepassword123"},
    )
    assert signup.status_code == 201
    uid = signup.json()["user"]["id"]
    token = signup.json()["access_token"]
    patch = client.patch(
        f"/api/admin/users/{uid}/role",
        json={"role": role, "approval_status": "approved"},
        headers=admin_headers,
    )
    assert patch.status_code == 200
    return {"Authorization": f"Bearer {token}"}


def test_dashboard_history_compression_strips_large_dashboard_json() -> None:
    """History sanitizer strips both ```chart and ```dashboard JSON blocks into compact title stubs."""
    raw = (
        '```dashboard\n{"title": "Form 4 Monthly Executive Dashboard", "charts": [{"title": "Sex"}]}\n```\n'
        "Here is your executive dashboard summary."
    )
    compact = gemini_service._strip_chart_json_for_history(raw)
    assert "```dashboard" not in compact
    assert "[Dashboard: Form 4 Monthly Executive Dashboard]" in compact
    assert "executive dashboard summary" in compact


def test_bilingual_routing_and_expanded_zero_token_fast_path() -> None:
    """Tagalog/Taglish/Ilocano queries, date-filtered counts, and single charts answer in 0 tokens."""
    assert "how many" in normalize_bilingual_query("Ilan ang lalaki sa @Form_4_Residential?")
    assert "male" in normalize_bilingual_query("Mano ti lallaki iti @Form_4_Residential?")
    assert "chart" in normalize_bilingual_query("Gawan mo ng grap ang kasarian")

    intent = SheetQueryIntent.from_query("Kumpara ang bilang ng pasyente sa @Form_4_Residential")
    assert intent.wants_rankings is True

    sheet_service.set_cached_workbooks([_sample_residential_workbook()])
    try:
        # 1. Date-filtered count in English (2025 -> 2 patients)
        hit_2025 = try_direct_fast_answer(
            svc=sheet_service,
            prompt="How many patients in @Form_4_Residential in 2025?",
            role="admin",
        )
        assert hit_2025 is not None
        assert hit_2025.source == "python_exact_count"
        assert "2" in hit_2025.text
        assert "2025" in hit_2025.text

        # 2. Bilingual Tagalog count ("Ilan ang lalaki sa @Form_4_Residential?") -> 2 male patients
        hit_tl = try_direct_fast_answer(
            svc=sheet_service,
            prompt="Ilan ang lalaki sa @Form_4_Residential?",
            role="admin",
        )
        assert hit_tl is not None
        assert hit_tl.source == "python_exact_count"
        assert "2" in hit_tl.text
        assert "male" in hit_tl.text.lower()

        # 3. Single chart fast path (0 tokens)
        hit_chart = try_direct_fast_answer(
            svc=sheet_service,
            prompt="Pie chart of sex in @Form_4_Residential",
            role="admin",
        )
        assert hit_chart is not None
        assert hit_chart.source == "python_single_chart"
        assert "```chart" in hit_chart.text
    finally:
        sheet_service.set_cached_workbooks([])


def test_semantic_response_cache_punctuation_and_rbac_isolation() -> None:
    """Cache normalizes punctuation, matches near-identical paraphrases, and never leaks across roles."""
    assert normalize_query_for_cache("How many patients?!") == normalize_query_for_cache(
        "how many patients"
    )
    cache = ExactResponseCache(maxsize=32, ttl_seconds=600.0)
    key_admin = ResponseCacheKey(
        role="admin",
        sheet_cache_version=1,
        knowledge_cache_version=1,
        model_name="gemini-3.5-flash",
        thinking_level="low",
        normalized_query=normalize_query_for_cache("What is the monthly fee for formal rehabilitation?"),
        active_workbook_keys=(),
        wants_expanded=False,
        api_key_fingerprint="abc",
    )
    cache.put(
        key_admin,
        CachedAnswerEntry(
            text="Formal Rehabilitation costs ₱17,500.00 per month.",
            matched_knowledge_ids=(),
            matched_corpus_ids=(),
            active_workbook_keys=(),
            stored_at=1e12,
        ),
    )

    # Near-identical paraphrase for SAME role hits cache
    key_paraphrase = replace(
        key_admin,
        normalized_query=normalize_query_for_cache(
            "What is the monthly fee for formal rehabilitation program?"
        ),
    )
    hit = cache.get_semantic(key_paraphrase, min_similarity=0.80)
    assert hit is not None
    assert "17,500" in hit.text

    # Different role MUST miss (strict RBAC isolation)
    key_user = replace(key_admin, role="user")
    assert cache.get_semantic(key_user) is None


def test_python_query_tool_multi_filter_comparison_and_rbac() -> None:
    """Safe Python analytics tool executes exact multi-filter math, averages, period comparisons, and RBAC isolation."""
    sheet_service.set_cached_workbooks([_sample_residential_workbook()])
    try:
        # Admin gets exact multi-filter + average Dorm Stay
        res = run_filtered_sheet_query(
            svc=sheet_service,
            role="admin",
            workbook_key="Form_4_Residential",
            filters={"Sex": "Female", "Province": "La Union"},
            numeric_column="Dorm Stay",
        )
        assert res["row_count"] == 2
        assert res["numeric_stats"]["average"] == 60.0

        # Period-over-period comparison: 2025 vs 2026
        cmp_res = run_filtered_sheet_query(
            svc=sheet_service,
            role="admin",
            workbook_key="Form_4_Residential",
            compare_period_a="2025",
            compare_period_b="2026",
        )
        assert cmp_res["comparison"]["period_a"]["row_count"] == 2
        assert cmp_res["comparison"]["period_b"]["row_count"] == 2
        assert cmp_res["comparison"]["row_count_diff"] == 0

        # Level-1 user is strictly blocked from Admin-only sheet
        blocked = run_filtered_sheet_query(
            svc=sheet_service,
            role="user",
            workbook_key="Form_4_Residential",
        )
        assert "error" in blocked
    finally:
        sheet_service.set_cached_workbooks([])


def test_followups_pulse_telemetry_and_reference_doc_upload_rbac() -> None:
    """Tests uploaded reference doc indexing + RBAC isolation, telemetry API, follow-ups, and clinical pulse."""
    with _make_client() as client:
        admin_headers = _login_admin(client)
        user_headers = _signup_user(client, "staff_user@example.com", admin_headers, role="user")
        sheet_service.set_cached_workbooks([_sample_residential_workbook()])

        # 1. Contextual 0-token follow-ups
        chips = generate_contextual_followups(
            prompt="How many patients?",
            role="admin",
            active_workbook_keys=("form_4_residential",),
            svc=sheet_service,
        )
        assert 2 <= len(chips) <= 3
        assert any("@Form_4_Residential" in c for c in chips)

        # 2. Clinical pulse computes live occupancy for Admin (0 for User on Admin-only sheet)
        admin_pulse = build_daily_clinical_pulse(svc=sheet_service, role="admin")
        assert any("Occupancy" in a["title"] for a in admin_pulse)
        user_pulse = build_daily_clinical_pulse(svc=sheet_service, role="user")
        assert not any("Occupancy" in a["title"] for a in user_pulse)

        # 3. Admin telemetry endpoint returns live metrics + pulse; User gets 403
        tel_res = client.get("/api/admin/telemetry", headers=admin_headers)
        assert tel_res.status_code == 200
        assert "zero_token_rate" in tel_res.json()["telemetry"]
        assert client.get("/api/admin/telemetry", headers=user_headers).status_code == 403

        # 4. Upload Admin-only TXT memo & Public TXT memo
        admin_doc = client.post(
            "/api/admin/docs",
            data={"title": "Internal Audit Memo 2026", "access_scope": "admin"},
            files={
                "file": (
                    "audit_memo.txt",
                    io.BytesIO(b"Confidential TRC Audit Protocol: secret code XRAY-909 for budget reconciliation."),
                    "text/plain",
                )
            },
            headers=admin_headers,
        )
        assert admin_doc.status_code == 201
        doc_id = admin_doc.json()["id"]

        # RBAC check: Admin retrieves it, Level-1 user gets NOTHING
        admin_excerpt, _ = reference_docs_service.retrieve_for_role("audit protocol secret XRAY-909", "admin")
        user_excerpt, _ = reference_docs_service.retrieve_for_role("audit protocol secret XRAY-909", "user")
        assert "XRAY-909" in admin_excerpt
        assert user_excerpt == ""

        # Non-admin blocked from uploading, listing, patching, deleting reference docs
        assert client.get("/api/admin/docs", headers=user_headers).status_code == 403
        assert (
            client.post(
                "/api/admin/docs",
                data={"title": "Blocked", "access_scope": "user"},
                files={"file": ("x.txt", io.BytesIO(b"blocked upload content test"), "text/plain")},
                headers=user_headers,
            ).status_code
            == 403
        )
        assert client.delete(f"/api/admin/docs/{doc_id}", headers=user_headers).status_code == 403

        # Admin can pause & delete doc
        patch_res = client.patch(
            f"/api/admin/docs/{doc_id}",
            json={"is_active": False},
            headers=admin_headers,
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["is_active"] is False
        paused_excerpt, _ = reference_docs_service.retrieve_for_role("audit protocol secret XRAY-909", "admin")
        assert paused_excerpt == ""

        del_res = client.delete(f"/api/admin/docs/{doc_id}", headers=admin_headers)
        assert del_res.status_code == 200
        assert del_res.json()["ok"] is True
