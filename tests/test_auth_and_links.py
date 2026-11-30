"""Integration tests for JWT Auth, Admin Google Sheet Link Registry, and DB persistence."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from typing import Iterator

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth import get_effective_role, seed_initial_admin
from app.config import settings
from app.database import Base, ensure_schema_migrations, get_db
from app.main import app
from app.models import Conversation, Message, User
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

    reset_auth_rate_limits()
    Base.metadata.drop_all(bind=TEST_ENGINE)
    Base.metadata.create_all(bind=TEST_ENGINE)
    ensure_schema_migrations(TEST_ENGINE)
    sheet_service.set_cached_workbooks([])
    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            with TestingSessionLocal() as db:
                seed_initial_admin(db)
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)


def _login_admin(client: TestClient) -> dict[str, str]:
    res = client.post(
        "/api/auth/login",
        json={
            "email": settings.admin_email,
            "password": settings.admin_password,
        },
    )
    assert res.status_code == 200
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_get_db_generator_rollback_on_exception() -> None:
    """Covers app/database.py get_db yield and rollback on exception."""
    gen = get_db()
    session = next(gen)
    assert session is not None
    with pytest.raises(RuntimeError):
        gen.throw(RuntimeError("simulated route error"))


def test_signup_login_and_admin_role_management() -> None:
    with _make_client() as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        unauth_admin = client.get("/api/admin/users")
        assert unauth_admin.status_code == 401

        unauth_chat = client.get("/api/chat/threads")
        assert unauth_chat.status_code == 401

        signup_res = client.post(
            "/api/auth/signup",
            json={"email": "clinician@medaxis.org", "password": "securepassword123"},
        )
        assert signup_res.status_code == 201
        signup_data = signup_res.json()
        assert signup_data["user"]["role"] == "user"
        user_token = signup_data["access_token"]
        user_Id = signup_data["user"]["id"]
        user_headers = {"Authorization": f"Bearer {user_token}"}

        dup_res = client.post(
            "/api/auth/signup",
            json={"email": "clinician@medaxis.org", "password": "securepassword123"},
        )
        assert dup_res.status_code == 409

        me_res = client.get("/api/auth/me", headers=user_headers)
        assert me_res.status_code == 200
        assert me_res.json()["email"] == "clinician@medaxis.org"

        forbidden_res = client.get("/api/admin/users", headers=user_headers)
        assert forbidden_res.status_code == 403

        # Test isolated guest access
        guest_res1 = client.post("/api/auth/guest")
        assert guest_res1.status_code == 200
        guest_data1 = guest_res1.json()
        assert guest_data1["user"]["role"] == "user"
        assert "@guest.hamaka.local" in guest_data1["user"]["email"]

        guest_res2 = client.post("/api/auth/guest")
        assert guest_res2.status_code == 200
        guest_data2 = guest_res2.json()
        assert guest_data2["user"]["role"] == "user"
        assert guest_data2["user"]["id"] != guest_data1["user"]["id"]

        # /session never 401s: anonymous -> new guest, authenticated -> same user
        anon_session = client.post("/api/auth/session")
        assert anon_session.status_code == 200
        assert anon_session.json()["user"]["role"] == "user"
        known_session = client.post("/api/auth/session", headers=user_headers)
        assert known_session.status_code == 200
        assert known_session.json()["user"]["id"] == user_Id

        admin_headers = _login_admin(client)
        users_res = client.get("/api/admin/users", headers=admin_headers)
        assert users_res.status_code == 200
        users_list = users_res.json()["users"]
        assert len(users_list) >= 2
        # Ephemeral guest accounts are excluded by default
        assert all("@guest." not in u["email"] for u in users_list)
        # Newly signed-up user starts as pending approval at Level 1
        clinician_entry = next(
            u for u in users_list if u["id"] == user_Id
        )
        assert clinician_entry["approval_status"] == "pending"
        assert clinician_entry["user_level"] == 1

        # Accept user and assign Level 2 (staff)
        staff_res = client.patch(
            f"/api/admin/users/{user_Id}/role",
            json={"role": "staff", "approval_status": "approved"},
            headers=admin_headers,
        )
        assert staff_res.status_code == 200
        assert staff_res.json()["role"] == "staff"
        assert staff_res.json()["user_level"] == 2
        assert staff_res.json()["approval_status"] == "approved"

        # Promote to Level 3 (admin)
        promote_res = client.patch(
            f"/api/admin/users/{user_Id}/role",
            json={"role": "admin"},
            headers=admin_headers,
        )
        assert promote_res.status_code == 200
        assert promote_res.json()["role"] == "admin"
        assert promote_res.json()["user_level"] == 3

        # Unapproving an admin immediately revokes admin privileges (get_effective_role -> 'user')
        unapprove_res = client.patch(
            f"/api/admin/users/{user_Id}/role",
            json={"approval_status": "pending"},
            headers=admin_headers,
        )
        assert unapprove_res.status_code == 200
        assert unapprove_res.json()["approval_status"] == "pending"
        unapproved_admin_access = client.get(
            "/api/admin/users", headers=user_headers
        )
        assert unapproved_admin_access.status_code == 403
        me_unapproved = client.get("/api/auth/me", headers=user_headers)
        assert me_unapproved.status_code == 200
        assert me_unapproved.json()["role"] == "user"
        assert me_unapproved.json()["approval_status"] == "pending"

        # Guest sessions cannot be modified or promoted
        guest_id = guest_data1["user"]["id"]
        guest_promote = client.patch(
            f"/api/admin/users/{guest_id}/role",
            json={"role": "admin"},
            headers=admin_headers,
        )
        assert guest_promote.status_code == 400

        # Primary system admin cannot be deleted or demoted even by another approved admin
        reapprove_res = client.patch(
            f"/api/admin/users/{user_Id}/role",
            json={"role": "admin", "approval_status": "approved"},
            headers=admin_headers,
        )
        assert reapprove_res.status_code == 200
        primary_admin_id = next(
            u["id"]
            for u in users_list
            if u["email"].lower() == settings.admin_email.lower()
        )
        demote_primary = client.patch(
            f"/api/admin/users/{primary_admin_id}/role",
            json={"role": "user"},
            headers=user_headers,
        )
        assert demote_primary.status_code == 400
        delete_primary = client.delete(
            f"/api/admin/users/{primary_admin_id}",
            headers=user_headers,
        )
        assert delete_primary.status_code == 400

        # Seed a conversation + message owned by clinician to verify FK-safe cascade delete
        with TestingSessionLocal() as db:
            conv = Conversation(
                id="conv-fk-test-1",
                user_id=user_Id,
                title="FK Cascade Test",
            )
            db.add(conv)
            db.flush()
            db.add(
                Message(
                    conversation_id=conv.id,
                    sender="user",
                    text="Hello HAMAKA",
                    role_at_turn="user",
                )
            )
            db.commit()

        # Delete user account (cascades owned conversations & messages cleanly)
        delete_res = client.delete(
            f"/api/admin/users/{user_Id}",
            headers=admin_headers,
        )
        assert delete_res.status_code == 200
        assert delete_res.json()["deleted_id"] == user_Id
        with TestingSessionLocal() as db:
            assert (
                db.query(Conversation)
                .filter(Conversation.user_id == user_Id)
                .count()
                == 0
            )

        logout_res = client.post("/api/auth/logout")
        assert logout_res.status_code == 200


def test_sheet_link_registry_sync_and_chat_sse_stream(monkeypatch) -> None:
    from app import gemini_service, sheets_service

    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key=""),
    )

    def fake_fetch_workbook(
        spreadsheet_id: str,
        workbook_title: str,
        shared_url: str,
        requested_tabs: list[str] | None = None,
        access_scope: str = "admin",
    ) -> dict:
        return {
            "mentionKey": "try",
            "workbookTitle": workbook_title,
            "tabsSummary": "Primary Tab",
            "tabNames": requested_tabs or ["Primary Tab"],
            "tabCount": 1,
            "rowCount": 3,
            "headers": ["No.", "Client", "Status"],
            "rows": [
                {"No.": "1", "Client": "Record A", "Status": "Active"},
                {"No.": "2", "Client": "Record B", "Status": "Complete"},
                {"No.": "3", "Client": "Record C", "Status": "Active"},
            ],
            "sharedUrl": shared_url,
            "spreadsheetId": spreadsheet_id,
            "connectionState": "Connected",
            "accessScope": access_scope,
            "lastSyncedAt": "21:10",
        }

    monkeypatch.setattr(
        sheets_service.sheet_service,
        "fetch_workbook_from_google",
        fake_fetch_workbook,
    )

    with _make_client() as client:
        admin_headers = _login_admin(client)

        initial = client.get("/api/admin/sheets/links", headers=admin_headers)
        assert initial.status_code == 200
        assert initial.json()["workbooks"] == []

        bad_url = client.post(
            "/api/admin/sheets/links",
            json={
                "workbook_title": "bad",
                "shared_url": "https://example.com/not-a-google-sheet",
            },
            headers=admin_headers,
        )
        assert bad_url.status_code == 400

        added = client.post(
            "/api/admin/sheets/links",
            json={
                "workbook_title": "try",
                "mention_key": "try",
                "shared_url": "https://docs.google.com/spreadsheets/d/1testClinicalSheetId_0000000000000000000001/edit?usp=sharing",
                "spreadsheet_id": "1testClinicalSheetId_0000000000000000000001",
                "tabs": [],
            },
            headers=admin_headers,
        )
        assert added.status_code == 200
        workbooks = added.json()["workbooks"]
        assert len(workbooks) == 1
        assert workbooks[0]["workbookTitle"] == "try"
        assert workbooks[0]["rowCount"] == 3
        saved_id = workbooks[0]["id"]

        updated = client.post(
            "/api/admin/sheets/links",
            json={
                "workbook_title": "try",
                "mention_key": "try",
                "shared_url": "https://docs.google.com/spreadsheets/d/1testClinicalSheetId_0000000000000000000001/edit?usp=sharing",
                "spreadsheet_id": "1testClinicalSheetId_0000000000000000000001",
                "tabs": ["Primary Tab"],
            },
            headers=admin_headers,
        )
        assert updated.status_code == 200
        assert len(updated.json()["workbooks"]) == 1

        synced = client.post("/api/admin/sheets/sync", headers=admin_headers)
        assert synced.status_code == 200
        assert len(synced.json()["workbooks"]) == 1

        admin_sheets = client.get("/api/chat/sheets", headers=admin_headers)
        assert admin_sheets.status_code == 200
        assert len(admin_sheets.json()["workbooks"]) == 1

        chat_res = client.post(
            "/api/chat/stream",
            json={
                "thread_id": "thread-test-1",
                "message": "Show Record A status from @try",
                "context_tabs": ["try"],
                "model": "gemini-3.8-flash",
            },
            headers=admin_headers,
        )
        assert chat_res.status_code == 200
        sse_lines = [
            json.loads(line.removeprefix("data: ").strip())
            for line in chat_res.text.splitlines()
            if line.startswith("data: ")
        ]
        assert sse_lines[0]["status"] == "thinking"
        text_chunks = [e["content"] for e in sse_lines if e.get("type") == "text"]
        assert "Record A" in "".join(text_chunks)
        assert sse_lines[-1]["type"] == "done"

        threads_res = client.get("/api/chat/threads", headers=admin_headers)
        assert threads_res.status_code == 200
        threads = threads_res.json()["threads"]
        assert len(threads) == 1
        assert threads[0]["id"] == "thread-test-1"
        assert len(threads[0]["messages"]) == 2

        user_signup = client.post(
            "/api/auth/signup",
            json={"email": "other@medaxis.org", "password": "securepassword123"},
        )
        other_headers = {"Authorization": f"Bearer {user_signup.json()['access_token']}"}
        user_sheets = client.get("/api/chat/sheets", headers=other_headers)
        assert user_sheets.status_code == 200
        assert user_sheets.json()["workbooks"] == []

        mixed_mock_rows = {
            "mentionKey": "MixedSheet",
            "workbookTitle": "MixedSheet",
            "tabsSummary": "Internal Medicine, Admin_Notes",
            "tabNames": ["Internal Medicine", "Admin_Notes"],
            "tabCount": 2,
            "rowCount": 2,
            "headers": ["_Tab", "Client", "SSN", "Access Role"],
            "rows": [
                {
                    "_Tab": "Internal Medicine",
                    "Client": "Public A",
                    "SSN": "999-00-1111",
                    "Access Role": "user",
                },
                {
                    "_Tab": "Admin_Notes",
                    "Client": "Hidden Admin",
                    "SSN": "999-00-2222",
                    "Access Role": "admin",
                },
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1mixedSheetId1234567890/edit",
            "spreadsheetId": "1mixedSheetId1234567890",
            "connectionState": "Connected",
            "accessScope": "user",
            "lastSyncedAt": "21:15",
        }
        monkeypatch.setattr(
            sheets_service.sheet_service,
            "fetch_workbook_from_google",
            lambda **_kw: mixed_mock_rows,
        )
        add_mixed = client.post(
            "/api/admin/sheets/links",
            json={
                "workbook_title": "MixedSheet",
                "mention_key": "MixedSheet",
                "shared_url": "https://docs.google.com/spreadsheets/d/1mixedSheetId1234567890/edit",
                "spreadsheet_id": "1mixedSheetId1234567890",
                "tabs": [],
                "access_scope": "user",
            },
            headers=admin_headers,
        )
        assert add_mixed.status_code == 200

        # Pending user receives 0 Google Sheets (Knowledge-Only Mode) until approved with sheet access
        pending_res = client.get("/api/chat/sheets", headers=other_headers)
        assert pending_res.status_code == 200
        assert pending_res.json()["workbooks"] == []

        # Admin approves other@medaxis.org and grants Full Access on MixedSheet
        other_user_id = user_signup.json()["user"]["id"]
        mixed_sheet_id = next(
            wb["id"]
            for wb in add_mixed.json()["workbooks"]
            if wb["mentionKey"] == "MixedSheet"
        )
        grant_res = client.put(
            f"/api/admin/users/{other_user_id}/permissions",
            json={
                "approve_user": True,
                "role": "user",
                "permissions": [
                    {
                        "sheet_link_id": mixed_sheet_id,
                        "can_view_names": True,
                        "can_view_other_info": True,
                    }
                ],
            },
            headers=admin_headers,
        )
        assert grant_res.status_code == 200
        assert grant_res.json()["user"]["approval_status"] == "approved"

        redacted_res = client.get("/api/chat/sheets", headers=other_headers)
        assert redacted_res.status_code == 200
        redacted_wbs = redacted_res.json()["workbooks"]
        assert len(redacted_wbs) == 1
        assert redacted_wbs[0]["sharedUrl"] == ""
        assert redacted_wbs[0]["spreadsheetId"] == ""
        assert redacted_wbs[0]["rows"] == []
        assert redacted_wbs[0]["tabNames"] == ["Internal Medicine"]
        assert "Admin_Notes" not in redacted_wbs[0]["tabsSummary"]
        assert "SSN" not in redacted_wbs[0]["headers"]

        idor_attempt = client.post(
            "/api/chat/stream",
            json={
                "thread_id": "thread-test-1",
                "message": "Attempt to hijack admin thread",
            },
            headers=other_headers,
        )
        assert idor_attempt.status_code == 403

        del_thread = client.delete(
            "/api/chat/threads/thread-test-1",
            headers=admin_headers,
        )
        assert del_thread.status_code == 200

        del_sheet = client.delete(
            f"/api/admin/sheets/links/{saved_id}",
            headers=admin_headers,
        )
        assert del_sheet.status_code == 200
        assert len(del_sheet.json()["workbooks"]) == 1

        del_mixed = client.delete(
            "/api/admin/sheets/links/MixedSheet",
            headers=admin_headers,
        )
        assert del_mixed.status_code == 200
        assert del_mixed.json()["workbooks"] == []


def test_auth_security_hardening_guards(monkeypatch) -> None:
    """Verifies constant-time login check, admin self-demotion guard, and brute-force rate limit."""
    from app.routes import auth_routes

    with _make_client() as client:
        if hasattr(auth_routes, "reset_auth_rate_limits"):
            auth_routes.reset_auth_rate_limits()

        # 1. Admin cannot demote their own active account
        admin_headers = _login_admin(client)
        me_res = client.get("/api/auth/me", headers=admin_headers)
        assert me_res.status_code == 200
        admin_id = me_res.json()["id"]

        self_demote = client.patch(
            f"/api/admin/users/{admin_id}/role",
            json={"role": "user"},
            headers=admin_headers,
        )
        assert self_demote.status_code == 400
        assert "own" in self_demote.json()["detail"].lower()

        # 2. Non-existent email login still invokes verify_password (timing side-channel defense)
        verify_calls: list[str] = []
        orig_verify = auth_routes.verify_password

        def tracked_verify(plain: str, hashed: str) -> bool:
            verify_calls.append(plain)
            return orig_verify(plain, hashed)

        monkeypatch.setattr(auth_routes, "verify_password", tracked_verify)
        missing_res = client.post(
            "/api/auth/login",
            json={"email": "nobody@medaxis.org", "password": "wrongpassword123"},
        )
        assert missing_res.status_code == 401
        assert len(verify_calls) == 1

        # 3. Brute-force login rate limiting returns 429 Too Many Requests
        statuses = []
        for _ in range(12):
            res = client.post(
                "/api/auth/login",
                json={"email": "nobody@medaxis.org", "password": "wrongpassword123"},
                headers={"X-Forwarded-For": "203.0.113.77"},
            )
            statuses.append(res.status_code)
        assert 429 in statuses
        if hasattr(auth_routes, "reset_auth_rate_limits"):
            auth_routes.reset_auth_rate_limits()
