"""Tests for Option B Smart Admin Rules UX & ML Feedback Control APIs."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Iterator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth import seed_initial_admin
from app.config import settings
from app.database import Base, ensure_schema_migrations, get_db
from app.knowledge_service import knowledge_service
from app.main import app
from app.ml_feedback_service import ml_feedback_service
from app.models import Conversation, Message, MessageFeedback, User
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
            with TestingSessionLocal() as db:
                seed_initial_admin(db)
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)
        sheet_service.set_cached_workbooks([])
        knowledge_service.set_cached_entries(())
        ml_feedback_service.reset_in_memory_state()


def _login_admin(client: TestClient) -> dict[str, str]:
    res = client.post(
        "/api/auth/login",
        json={
            "email": settings.admin_email,
            "password": settings.admin_password,
        },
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


def test_smart_rule_draft_infers_rule_scope_and_rbac() -> None:
    """Plain-English admin note with @Workbook drafts a scoped rule inheriting RBAC."""
    with _make_client() as client:
        admin_headers = _login_admin(client)
        sheet_service.set_cached_workbooks(
            [
                {
                    "mentionKey": "Form_4_Residential",
                    "workbookTitle": "Form 4 v2 – Residential",
                    "accessScope": "admin",
                    "tabs": [],
                }
            ]
        )

        res = client.post(
            "/api/admin/knowledge/draft",
            json={
                "note": "In @Form_4_Residential always exclude 1899-12-30 placeholder rows when counting active patients.",
            },
            headers=admin_headers,
        )
        assert res.status_code == 200
        body = res.json()
        assert body["entry_type"] == "rule"
        assert body["workbook_scope"] == "Form_4_Residential"
        assert body["access_scope"] == "admin"
        assert body["title"]
        assert "1899-12-30" in body["verified_answer"]
        assert body["rationale"]

        # Simple factual note without sheet or rule cues defaults to fact / global / user
        fact_res = client.post(
            "/api/admin/knowledge/draft",
            json={"note": "Formal Rehabilitation costs 17,500 PHP per month."},
            headers=admin_headers,
        )
        assert fact_res.status_code == 200
        fact_body = fact_res.json()
        assert fact_body["entry_type"] == "fact"
        assert fact_body["workbook_scope"] == ""
        assert fact_body["access_scope"] == "user"


def test_test_simulator_explains_near_misses_and_list_summary_kpis() -> None:
    """Simulator reports paused, expired, RBAC-blocked, and wrong-sheet diagnostics."""
    with _make_client() as client:
        admin_headers = _login_admin(client)
        yesterday = (datetime.now(timezone.utc) - timedelta(days=2)).strftime(
            "%Y-%m-%d"
        )

        # 1. Paused rule
        r1 = client.post(
            "/api/admin/knowledge",
            json={
                "title": "Paused Formal Rehab Fee Rule",
                "entry_type": "fact",
                "question_pattern": "formal rehab fee monthly cost",
                "verified_answer": "Formal rehab costs 17,500 PHP/month.",
                "access_scope": "user",
                "is_active": False,
            },
            headers=admin_headers,
        )
        assert r1.status_code == 201

        # 2. Expired rule
        r2 = client.post(
            "/api/admin/knowledge",
            json={
                "title": "Expired Rehab Fee Advisory",
                "entry_type": "fact",
                "question_pattern": "formal rehab fee advisory",
                "verified_answer": "Old fee advisory.",
                "access_scope": "user",
                "expires_at": yesterday,
            },
            headers=admin_headers,
        )
        assert r2.status_code == 201

        # 3. Admin-only rule (blocked for user role)
        r3 = client.post(
            "/api/admin/knowledge",
            json={
                "title": "Admin Internal Rehab Fee Breakdown",
                "entry_type": "rule",
                "question_pattern": "formal rehab fee internal breakdown",
                "verified_answer": "Internal admin breakdown details.",
                "access_scope": "admin",
            },
            headers=admin_headers,
        )
        assert r3.status_code == 201

        # 4. Workbook-scoped rule (wrong sheet when global)
        r4 = client.post(
            "/api/admin/knowledge",
            json={
                "title": "Residential Sheet Fee Formula",
                "entry_type": "rule",
                "question_pattern": "formal rehab fee sheet",
                "verified_answer": "Use column D for rehab fee.",
                "workbook_scope": "Form_4_Residential",
                "access_scope": "user",
            },
            headers=admin_headers,
        )
        assert r4.status_code == 201

        # Verify enhanced KPI summary fields
        list_res = client.get("/api/admin/knowledge", headers=admin_headers)
        assert list_res.status_code == 200
        summary = list_res.json()["summary"]
        assert summary["max_pinned"] == 10
        assert summary["expired"] == 1
        assert summary["unused"] == 2  # r3 and r4 are active & not expired with 0 hits

        # Simulate as Level 1 user without workbook attached
        sim_res = client.post(
            "/api/admin/knowledge/test",
            json={
                "query": "What is the formal rehab fee?",
                "role": "user",
                "workbook_keys": [],
            },
            headers=admin_headers,
        )
        assert sim_res.status_code == 200
        sim_data = sim_res.json()
        reason_codes = {item["reason_code"] for item in sim_data["near_misses"]}
        assert "paused" in reason_codes
        assert "expired" in reason_codes
        assert "rbac_blocked" in reason_codes
        assert "workbook_scope" in reason_codes


def test_knowledge_bulk_import_skips_duplicates() -> None:
    """Bulk import creates new entries and skips duplicates on (title, workbook_scope)."""
    with _make_client() as client:
        admin_headers = _login_admin(client)
        payload = {
            "entries": [
                {
                    "title": "Patients vs Clients",
                    "entry_type": "rule",
                    "verified_answer": "Residential and MedDetox are Patients; others are Clients.",
                    "access_scope": "user",
                },
                {
                    "title": "Patients vs Clients",
                    "entry_type": "rule",
                    "verified_answer": "Duplicate in same payload should skip.",
                    "access_scope": "user",
                },
                {
                    "title": "DDE Schedule",
                    "entry_type": "fact",
                    "verified_answer": "DDE assessments run Monday through Friday.",
                    "access_scope": "user",
                },
            ]
        }
        first = client.post(
            "/api/admin/knowledge/import",
            json=payload,
            headers=admin_headers,
        )
        assert first.status_code == 201
        assert first.json()["imported_count"] == 2
        assert first.json()["skipped_count"] == 1

        # Re-importing the exact same backup skips everything
        second = client.post(
            "/api/admin/knowledge/import",
            json=payload,
            headers=admin_headers,
        )
        assert second.status_code == 201
        assert second.json()["imported_count"] == 0
        assert second.json()["skipped_count"] == 3


def test_feedback_recurring_issues_bulk_review_and_custom_triggers() -> None:
    """Tests recurring issue clustering, bulk review, custom Ilocano triggers, tester, and reset."""
    with _make_client() as client:
        admin_headers = _login_admin(client)

        # Seed 2 open negative feedback rows in the same cluster
        with TestingSessionLocal() as db:
            admin = db.query(User).filter(User.email == settings.admin_email).first()
            assert admin is not None
            convo = Conversation(user_id=admin.id, title="Test Convo")
            db.add(convo)
            db.flush()
            m1 = Message(
                conversation_id=convo.id,
                sender="assistant",
                text="There are 99 patients.",
                role_at_turn="admin",
            )
            m2 = Message(
                conversation_id=convo.id,
                sender="assistant",
                text="There are 105 patients.",
                role_at_turn="admin",
            )
            db.add_all([m1, m2])
            db.flush()

            fb1 = MessageFeedback(
                message_id=m1.id,
                conversation_id=convo.id,
                user_id=admin.id,
                user_role="admin",
                rating="down",
                signal_source="explicit",
                reason_tag="wrong_count",
                comment="Included 1899-12-30 rows",
                question_text="How many active patients in @Form_4_Residential?",
                answer_text="There are 99 patients.",
                workbook_scope="Form_4_Residential",
                review_status="open",
            )
            fb2 = MessageFeedback(
                message_id=m2.id,
                conversation_id=convo.id,
                user_id=admin.id,
                user_role="admin",
                rating="down",
                signal_source="implicit_trigger",
                reason_tag="wrong_count",
                comment="Trigger (mali yan): mali yan bilangin mo ulit",
                question_text="Count active patients in @Form_4_Residential",
                answer_text="There are 105 patients.",
                workbook_scope="Form_4_Residential",
                review_status="open",
            )
            db.add_all([fb1, fb2])
            db.commit()
            fb1_id, fb2_id = fb1.id, fb2.id

        # 1. Verify recurring_issues cluster appears in GET /api/admin/feedback
        queue_res = client.get("/api/admin/feedback", headers=admin_headers)
        assert queue_res.status_code == 200
        summary = queue_res.json()["summary"]
        clusters = summary["recurring_issues"]
        assert len(clusters) == 1
        assert clusters[0]["workbook_scope"] == "Form_4_Residential"
        assert clusters[0]["reason_tag"] == "wrong_count"
        assert clusters[0]["count"] == 2
        assert set(clusters[0]["feedback_ids"]) == {fb1_id, fb2_id}

        # 2. Bulk-resolve both items at once
        bulk_res = client.post(
            "/api/admin/feedback/bulk-review",
            json={"feedback_ids": [fb1_id, fb2_id], "review_status": "resolved"},
            headers=admin_headers,
        )
        assert bulk_res.status_code == 200
        assert bulk_res.json()["updated_count"] == 2

        after_bulk = client.get("/api/admin/feedback", headers=admin_headers).json()
        assert after_bulk["summary"]["open_triage_count"] == 0
        assert after_bulk["summary"]["recurring_issues"] == []

        # 3. Reopen one item via bulk-review
        reopen_res = client.post(
            "/api/admin/feedback/bulk-review",
            json={"feedback_ids": [fb1_id], "review_status": "open"},
            headers=admin_headers,
        )
        assert reopen_res.status_code == 200
        assert (
            client.get("/api/admin/feedback", headers=admin_headers).json()["summary"][
                "open_triage_count"
            ]
            == 1
        )

        # 4. Custom Ilocano complaint phrase: before adding -> not triggered
        before_test = client.post(
            "/api/admin/feedback/test-trigger",
            json={"followup_message": "biddut daytoy insungbat"},
            headers=admin_headers,
        )
        assert before_test.status_code == 200
        assert before_test.json()["triggered"] is False

        # Add custom Ilocano complaint phrase -> now triggers!
        add_res = client.post(
            "/api/admin/feedback/triggers",
            json={"phrase": "biddut daytoy", "action": "add"},
            headers=admin_headers,
        )
        assert add_res.status_code == 200
        added_keys = add_res.json()["feature_keys"]
        assert len(added_keys) >= 1

        after_add_test = client.post(
            "/api/admin/feedback/test-trigger",
            json={"followup_message": "biddut daytoy insungbat"},
            headers=admin_headers,
        )
        assert after_add_test.status_code == 200
        assert after_add_test.json()["triggered"] is True
        assert after_add_test.json()["confidence"] >= 60

        # Remove every added feature key -> no longer triggers
        for fkey in added_keys:
            rem_res = client.post(
                "/api/admin/feedback/triggers/remove",
                json={"feature_key": fkey},
                headers=admin_headers,
            )
            assert rem_res.status_code == 200
            assert rem_res.json()["removed"] is True

        after_rem_test = client.post(
            "/api/admin/feedback/test-trigger",
            json={"followup_message": "biddut daytoy insungbat"},
            headers=admin_headers,
        )
        assert after_rem_test.status_code == 200
        assert after_rem_test.json()["triggered"] is False

        # 5. Reset learned model clears custom phrases & sample count
        client.post(
            "/api/admin/feedback/triggers",
            json={"phrase": "saan a husto", "action": "add"},
            headers=admin_headers,
        )
        reset_res = client.post(
            "/api/admin/feedback/reset-model",
            headers=admin_headers,
        )
        assert reset_res.status_code == 200
        summary_after_reset = client.get(
            "/api/admin/feedback", headers=admin_headers
        ).json()["summary"]
        assert summary_after_reset["sgd_training_samples"] == 0
        assert summary_after_reset["top_learned_triggers"] == []


def test_non_admin_blocked_from_all_new_option_b_endpoints() -> None:
    """Strict RBAC: non-admin users receive 403 on every new Rules & ML endpoint."""
    with _make_client() as client:
        admin_headers = _login_admin(client)
        user_headers = _signup_user(
            client, "clinician@example.com", admin_headers, role="user"
        )

        endpoints = [
            ("/api/admin/knowledge/draft", {"note": "Test rule note"}),
            (
                "/api/admin/knowledge/import",
                {
                    "entries": [
                        {
                            "title": "Blocked Rule",
                            "entry_type": "fact",
                            "verified_answer": "Should never save.",
                        }
                    ]
                },
            ),
            (
                "/api/admin/feedback/bulk-review",
                {"feedback_ids": ["fake-id"], "review_status": "resolved"},
            ),
            (
                "/api/admin/feedback/triggers",
                {"phrase": "biddut daytoy", "action": "add"},
            ),
            (
                "/api/admin/feedback/triggers/remove",
                {"feature_key": "bi:madi_daytoy"},
            ),
            (
                "/api/admin/feedback/test-trigger",
                {"followup_message": "mali yan"},
            ),
            ("/api/admin/feedback/reset-model", None),
        ]
        for url, body in endpoints:
            res = (
                client.post(url, json=body, headers=user_headers)
                if body is not None
                else client.post(url, headers=user_headers)
            )
            assert res.status_code == 403, f"Expected 403 on {url}, got {res.status_code}"


def test_import_clamps_access_scope_to_restricted_workbook() -> None:
    """Imported rules scoped to an Admin-only sheet can never be widened to all roles."""
    with _make_client() as client:
        admin_headers = _login_admin(client)
        sheet_service.set_cached_workbooks(
            [
                {
                    "mentionKey": "Pharmacy_Dashboard",
                    "workbookTitle": "Pharmacy Dashboard",
                    "accessScope": "admin",
                    "tabs": [],
                }
            ]
        )
        res = client.post(
            "/api/admin/knowledge/import",
            json={
                "entries": [
                    {
                        "title": "Pharmacy Stock Rule",
                        "entry_type": "rule",
                        "verified_answer": "Count only dispensed items.",
                        "workbook_scope": "Pharmacy_Dashboard",
                        "access_scope": "user",
                    }
                ]
            },
            headers=admin_headers,
        )
        assert res.status_code == 201
        assert res.json()["entries"][0]["access_scope"] == "admin"


def test_smart_draft_rejects_blank_note_and_fails_closed_on_unknown_sheet() -> None:
    """Blank notes are rejected; unknown sheet scopes default to Admin-only visibility."""
    with _make_client() as client:
        admin_headers = _login_admin(client)
        blank = client.post(
            "/api/admin/knowledge/draft",
            json={"note": "   "},
            headers=admin_headers,
        )
        assert blank.status_code == 400

        unknown = client.post(
            "/api/admin/knowledge/draft",
            json={"note": "Always exclude test rows", "workbook_scope": "Ghost<Sheet>"},
            headers=admin_headers,
        )
        assert unknown.status_code == 200
        body = unknown.json()
        assert body["workbook_scope"] == "GhostSheet"
        assert body["access_scope"] == "admin"
