"""Comprehensive zero-leakage tests for User Approval, Per-Sheet Names/Other Info Checkboxes, Anonymous Counts, and Revocation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from typing import Any, Iterator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth import seed_initial_admin
from app.config import settings
from app.database import Base, ensure_schema_migrations, get_db
from app.fast_responder import (
    CachedAnswerEntry,
    ResponseCacheKey,
    clear_response_cache,
    exact_response_cache,
    try_direct_fast_answer,
)
from app.main import app
from app.models import Conversation, Message
from app.python_query_tool import run_filtered_sheet_query
from app.sheets_service import (
    SheetService,
    UserSheetAccessPolicy,
    filter_records_for_policy,
    is_person_name_column,
    sheet_service,
)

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

    reset_auth_rate_limits()
    reset_chat_stream_rate_limits()
    clear_response_cache()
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
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _sample_clinical_and_pharmacy_workbooks() -> list[dict[str, Any]]:
    return [
        {
            "id": "sheet-form4",
            "mentionKey": "Form_4_Residential",
            "workbookTitle": "Form 4 v2 - Residential",
            "tabsSummary": "Residential, Admin_Notes",
            "tabNames": ["Residential", "Admin_Notes"],
            "tabCount": 2,
            "rowCount": 4,
            "headers": [
                "_Tab",
                "No.",
                "Last Name",
                "First Name",
                "Middle Name",
                "Extension",
                "Sex",
                "Province",
                "Phase",
                "SSN",
                "Access Role",
            ],
            "rows": [
                {
                    "_Tab": "Residential",
                    "No.": "1",
                    "Last Name": "Dela Cruz",
                    "First Name": "Juan",
                    "Middle Name": "Reyes",
                    "Extension": "Jr.",
                    "Sex": "Male",
                    "Province": "La Union",
                    "Phase": "Phase 1",
                    "SSN": "111-22-3333",
                    "Access Role": "user",
                },
                {
                    "_Tab": "Residential",
                    "No.": "2",
                    "Last Name": "Dela Cruz",
                    "First Name": "Juan",
                    "Middle Name": "Reyes",
                    "Extension": "Jr.",
                    "Sex": "Male",
                    "Province": "La Union",
                    "Phase": "Phase 2",
                    "SSN": "111-22-3333",
                    "Access Role": "user",
                },
                {
                    "_Tab": "Residential",
                    "No.": "3",
                    "Last Name": "Santos",
                    "First Name": "Maria",
                    "Middle Name": "Luna",
                    "Extension": "",
                    "Sex": "Female",
                    "Province": "Pangasinan",
                    "Phase": "Phase 1",
                    "SSN": "444-55-6666",
                    "Access Role": "user",
                },
                {
                    "_Tab": "Admin_Notes",
                    "No.": "4",
                    "Last Name": "Secret",
                    "First Name": "Executive",
                    "Middle Name": "",
                    "Extension": "",
                    "Sex": "Male",
                    "Province": "La Union",
                    "Phase": "VIP",
                    "SSN": "999-99-9999",
                    "Access Role": "admin",
                },
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1form4residentialsheet00001/edit",
            "spreadsheetId": "1form4residentialsheet00001",
            "connectionState": "Connected",
            "accessScope": "admin",
            "lastSyncedAt": "08:00",
        },
        {
            "id": "sheet-pharmacy",
            "mentionKey": "Pharmacy_Dashboard",
            "workbookTitle": "Pharmacy Dashboard",
            "tabsSummary": "Inventory",
            "tabNames": ["Inventory"],
            "tabCount": 1,
            "rowCount": 2,
            "headers": ["No.", "Medicine Name", "Name", "Stock Balance", "Status"],
            "rows": [
                {
                    "No.": "1",
                    "Medicine Name": "Paracetamol 500mg",
                    "Name": "Paracetamol",
                    "Stock Balance": "120",
                    "Status": "In Stock",
                },
                {
                    "No.": "2",
                    "Medicine Name": "Amoxicillin 500mg",
                    "Name": "Amoxicillin",
                    "Stock Balance": "8",
                    "Status": "Low Stock",
                },
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1pharmacydashboardsheet0002/edit",
            "spreadsheetId": "1pharmacydashboardsheet0002",
            "connectionState": "Connected",
            "accessScope": "admin",
            "lastSyncedAt": "08:00",
        },
    ]


def test_person_name_column_classifier_precision() -> None:
    """Verifies split/combined person name columns are caught while non-person metadata and pharmacy columns stay in Other Info."""
    assert is_person_name_column("Client Name") is True
    assert is_person_name_column("Patient Name") is True
    assert is_person_name_column("Full Name") is True
    assert is_person_name_column("Name") is True
    assert is_person_name_column("Last Name") is True
    assert is_person_name_column("First Name") is True
    assert is_person_name_column("Middle Name") is True
    assert is_person_name_column("Middle Initial") is True
    assert is_person_name_column("Client Name (Helper_2)") is True
    assert is_person_name_column("Extension", has_split_name_schema=True) is True
    assert is_person_name_column("Extension", has_split_name_schema=False) is False

    # Non-person columns must stay under Other Info
    assert is_person_name_column("Medicine Name", is_pharmacy_sheet=True) is False
    assert is_person_name_column("Name", is_pharmacy_sheet=True) is False
    assert is_person_name_column("Client Case File No.") is False
    assert is_person_name_column("Patient Navigation") is False
    assert is_person_name_column("Client Type") is False
    assert is_person_name_column("Province") is False
    assert is_person_name_column("Sex") is False


def test_four_checkbox_states_and_anonymous_unique_counts() -> None:
    """Verifies all 4 checkbox states per sheet + accurate anonymous unique counts with zero name leakage."""
    svc = SheetService()
    wbs = _sample_clinical_and_pharmacy_workbooks()
    svc.set_cached_workbooks(wbs)

    # 1. Knowledge-Only (Pending / Guest): 0 sheets
    pending_policy = UserSheetAccessPolicy(role="user", approval_status="pending")
    assert svc.get_workbooks_for_role("user", access_policy=pending_policy) == []
    guest_policy = UserSheetAccessPolicy(role="user", approval_status="approved", is_guest=True)
    assert svc.get_workbooks_for_role("user", access_policy=guest_policy) == []

    # 2. Other Info Only (Names=False, OtherInfo=True) on Form 4 + Pharmacy
    other_only_policy = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(
            ("sheet-form4", False, True),
            ("sheet-pharmacy", False, True),
        ),
    )
    filtered = svc.get_workbooks_for_role("user", access_policy=other_only_policy)
    assert len(filtered) == 2

    form4 = next(w for w in filtered if w["id"] == "sheet-form4")
    assert form4["_namesRedacted"] is True
    assert form4["_namesOnly"] is False
    assert "Last Name" not in form4["headers"]
    assert "First Name" not in form4["headers"]
    assert "Middle Name" not in form4["headers"]
    assert "Extension" not in form4["headers"]
    assert "SSN" not in form4["headers"]
    assert "Sex" in form4["headers"]
    assert "Province" in form4["headers"]
    assert len(form4["rows"]) == 3  # Admin_Notes row stripped

    # Pharmacy keeps Medicine Name and Name under Other Info
    pharm = next(w for w in filtered if w["id"] == "sheet-pharmacy")
    assert "Medicine Name" in pharm["headers"]
    assert "Name" in pharm["headers"]

    # System prompt must NEVER contain any real client name or internal anon hash key
    prompt = svc.build_system_instruction(
        role="user",
        query="How many unique patients are in @Form_4_Residential by sex?",
        access_policy=other_only_policy,
    )
    for forbidden in ("Dela Cruz", "Juan", "Reyes", "Santos", "Maria", "Secret", "Executive", "_Anon_Person_Id"):
        assert forbidden not in prompt
    # Accurate anonymous unique counts preserved: 2 unique patients across 3 rows (Male=1, Female=1)
    assert "2 unique clients across 3 rows" in prompt
    assert "Male=1" in prompt and "Female=1" in prompt

    # 0-token fast responder also preserves anonymous unique count (2 unique patients across 3 active records)
    fast = try_direct_fast_answer(
        svc=svc,
        prompt="How many patients in @Form_4_Residential?",
        role="user",
        access_policy=other_only_policy,
    )
    assert fast is not None
    assert "2 unique patients across 3 active records" in fast.text
    assert "Dela Cruz" not in fast.text and "Santos" not in fast.text

    # Python query tool also returns accurate unique_person_count=2 without names
    tool_res = run_filtered_sheet_query(
        svc=svc,
        role="user",
        workbook_key="Form_4_Residential",
        access_policy=other_only_policy,
    )
    assert tool_res["row_count"] == 3
    assert tool_res["unique_person_count"] == 2

    # 3. Names Only (Names=True, OtherInfo=False) on Form 4
    names_only_policy = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("sheet-form4", True, False),),
    )
    names_only_wbs = svc.get_workbooks_for_role("user", access_policy=names_only_policy)
    assert len(names_only_wbs) == 1
    f4_names = names_only_wbs[0]
    assert f4_names["_namesOnly"] is True
    assert "Last Name" in f4_names["headers"]
    assert "First Name" in f4_names["headers"]
    assert "Sex" not in f4_names["headers"]
    assert "Province" not in f4_names["headers"]
    assert "Phase" not in f4_names["headers"]
    assert "SSN" not in f4_names["headers"]
    names_prompt = svc.build_system_instruction(
        role="user",
        query="List all names in @Form_4_Residential",
        access_policy=names_only_policy,
    )
    assert "Dela Cruz" in names_prompt
    assert "Santos" in names_prompt
    assert "Pangasinan" not in names_prompt
    assert "La Union" not in names_prompt
    assert "Secret" not in names_prompt

    # 4. Full Access (Names=True, OtherInfo=True) on Form 4
    full_policy = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("sheet-form4", True, True),),
    )
    full_wbs = filter_records_for_policy(wbs, role="user", policy=full_policy)
    assert len(full_wbs) == 1
    assert "Last Name" in full_wbs[0]["headers"]
    assert "Province" in full_wbs[0]["headers"]
    assert "SSN" not in full_wbs[0]["headers"]


def test_exact_response_cache_isolates_different_sheet_permissions() -> None:
    """Two users with role='user' but different Names checkboxes must never share cached answers."""
    clear_response_cache()
    pol_names = UserSheetAccessPolicy(
        role="user", approval_status="approved", grants=(("sheet-form4", True, True),)
    )
    pol_no_names = UserSheetAccessPolicy(
        role="user", approval_status="approved", grants=(("sheet-form4", False, True),)
    )
    assert pol_names.fingerprint() != pol_no_names.fingerprint()

    key_a = ResponseCacheKey(
        role="user",
        sheet_cache_version=1,
        knowledge_cache_version=1,
        model_name="gemini-3.5-flash-lite",
        thinking_level="low",
        normalized_query="who are the patients in form 4",
        active_workbook_keys=("form_4_residential",),
        wants_expanded=False,
        api_key_fingerprint="abc123",
        permission_fingerprint=pol_names.fingerprint(),
    )
    key_b = replace(key_a, permission_fingerprint=pol_no_names.fingerprint())

    exact_response_cache.put(
        key_a,
        CachedAnswerEntry(
            text="Juan Dela Cruz and Maria Santos.",
            matched_knowledge_ids=(),
            matched_corpus_ids=(),
            active_workbook_keys=("form_4_residential",),
            stored_at=9999999999.0,
        ),
    )
    assert exact_response_cache.get_semantic(key_a) is not None
    assert exact_response_cache.get_semantic(key_b) is None
    clear_response_cache()


def test_end_to_end_signup_approval_permissions_and_revocation(monkeypatch) -> None:
    """End-to-end API flow: Signup (full_name + department) -> Pending (0 sheets) -> Admin Approval + Checkboxes -> Revocation."""
    from app import gemini_service, sheets_service

    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key=""),
    )

    sample_wb = _sample_clinical_and_pharmacy_workbooks()[0]
    monkeypatch.setattr(
        sheets_service.sheet_service,
        "fetch_workbook_from_google",
        lambda **_kw: sample_wb,
    )

    with _make_client() as client:
        admin_headers = _login_admin(client)

        # Admin connects Form 4 sheet
        add_res = client.post(
            "/api/admin/sheets/links",
            json={
                "workbook_title": "Form 4 v2 - Residential",
                "mention_key": "Form_4_Residential",
                "shared_url": "https://docs.google.com/spreadsheets/d/1form4residentialsheet00001/edit",
                "spreadsheet_id": "1form4residentialsheet00001",
                "tabs": [],
            },
            headers=admin_headers,
        )
        assert add_res.status_code == 200
        sheet_id = add_res.json()["workbooks"][0]["id"]

        # Guest gets 0 sheets (Knowledge-Only Mode)
        guest_res = client.post("/api/auth/guest")
        assert guest_res.status_code == 200
        guest_headers = {"Authorization": f"Bearer {guest_res.json()['access_token']}"}
        assert client.get("/api/chat/sheets", headers=guest_headers).json()["workbooks"] == []

        # New clinician signs up with Full Name & Department
        signup_res = client.post(
            "/api/auth/signup",
            json={
                "email": "nurse.ana@trclu.gov.ph",
                "password": "securepassword123",
                "full_name": "Ana Reyes, RN",
                "department": "Residential Nursing",
            },
        )
        assert signup_res.status_code == 201
        user_profile = signup_res.json()["user"]
        assert user_profile["approval_status"] == "pending"
        assert user_profile["full_name"] == "Ana Reyes, RN"
        assert user_profile["department"] == "Residential Nursing"
        user_id = user_profile["id"]
        user_headers = {"Authorization": f"Bearer {signup_res.json()['access_token']}"}

        # Pending user sees 0 Google Sheets and gets Knowledge-Only chat response
        assert client.get("/api/chat/sheets", headers=user_headers).json()["workbooks"] == []
        pending_chat = client.post(
            "/api/chat/stream",
            json={"thread_id": "thread-perm-1", "message": "Show @Form_4_Residential patients"},
            headers=user_headers,
        )
        assert pending_chat.status_code == 200
        assert "Dela Cruz" not in pending_chat.text
        assert "Knowledge-Only" in pending_chat.text

        # Admin inspects user list & sees full_name, department, and 0 permitted sheets
        users_list = client.get("/api/admin/users", headers=admin_headers).json()["users"]
        ana_row = next(u for u in users_list if u["id"] == user_id)
        assert ana_row["full_name"] == "Ana Reyes, RN"
        assert ana_row["department"] == "Residential Nursing"
        assert ana_row["permitted_sheet_count"] == 0
        assert ana_row["total_sheet_count"] == 1

        # Admin fetches permission matrix for Ana
        perm_get = client.get(f"/api/admin/users/{user_id}/permissions", headers=admin_headers)
        assert perm_get.status_code == 200
        assert len(perm_get.json()["sheets"]) == 1
        assert perm_get.json()["sheets"][0]["can_view_names"] is False
        assert perm_get.json()["sheets"][0]["can_view_other_info"] is False

        # Admin approves Ana with Names=True, OtherInfo=True first
        approve_full = client.put(
            f"/api/admin/users/{user_id}/permissions",
            json={
                "approve_user": True,
                "role": "staff",
                "permissions": [
                    {
                        "sheet_link_id": sheet_id,
                        "can_view_names": True,
                        "can_view_other_info": True,
                    }
                ],
            },
            headers=admin_headers,
        )
        assert approve_full.status_code == 200
        approved_user = approve_full.json()["user"]
        assert approved_user["approval_status"] == "approved"
        assert approved_user["role"] == "staff"
        assert approved_user["approved_by"] == settings.admin_email.lower()
        assert approved_user["approved_at"] is not None
        assert approved_user["permitted_sheet_count"] == 1
        assert approved_user["permitted_names_count"] == 1
        assert approved_user["permitted_other_info_count"] == 1
        ver_after_full = approved_user["permissions_version"]

        # Ana chats with Names=True and sees Dela Cruz
        chat_full = client.post(
            "/api/chat/stream",
            json={"thread_id": "thread-perm-2", "message": "Find Dela Cruz in @Form_4_Residential"},
            headers=user_headers,
        )
        assert chat_full.status_code == 200
        assert "Dela Cruz" in chat_full.text

        # Simulate a stored Gemini interaction ID on thread-perm-2 before revocation
        with TestingSessionLocal() as db:
            conv = db.query(Conversation).filter(Conversation.id == "thread-perm-2").first()
            assert conv is not None
            conv.previous_interaction_id = "int-with-names-123"
            db.commit()

        # Admin REVOKES Names checkbox (keeps Other Info only)
        revoke_names = client.put(
            f"/api/admin/users/{user_id}/permissions",
            json={
                "permissions": [
                    {
                        "sheet_link_id": sheet_id,
                        "can_view_names": False,
                        "can_view_other_info": True,
                    }
                ],
            },
            headers=admin_headers,
        )
        assert revoke_names.status_code == 200
        revoked_user = revoke_names.json()["user"]
        assert revoked_user["permissions_version"] > ver_after_full
        assert revoked_user["permitted_names_count"] == 0
        assert revoked_user["permitted_other_info_count"] == 1

        # /api/chat/sheets immediately strips name headers while keeping Sex & Province
        sheets_after = client.get("/api/chat/sheets", headers=user_headers).json()["workbooks"]
        assert len(sheets_after) == 1
        assert "Last Name" not in sheets_after[0]["headers"]
        assert "First Name" not in sheets_after[0]["headers"]
        assert "Sex" in sheets_after[0]["headers"]
        assert sheets_after[0]["canViewNames"] is False
        assert sheets_after[0]["canViewOtherInfo"] is True

        # Prior turns containing client names are immediately hidden from GET /api/chat/threads!
        threads_after = client.get("/api/chat/threads", headers=user_headers).json()["threads"]
        t2 = next(t for t in threads_after if t["id"] == "thread-perm-2")
        assert all("Dela Cruz" not in m["text"] for m in t2["messages"])

        # New chat turn on the same thread cannot see Dela Cruz and resets previous_interaction_id
        chat_after = client.post(
            "/api/chat/stream",
            json={"thread_id": "thread-perm-2", "message": "Show La Union records in @Form_4_Residential"},
            headers=user_headers,
        )
        assert chat_after.status_code == 200
        assert "La Union" in chat_after.text
        assert "Dela Cruz" not in chat_after.text
        with TestingSessionLocal() as db:
            conv = db.query(Conversation).filter(Conversation.id == "thread-perm-2").first()
            assert conv is not None
            assert conv.previous_interaction_id is None


def test_chatbot_answers_and_followups_adapt_with_zero_loopholes() -> None:
    """Verifies adaptive greetings, unpermitted @mentions, Names-Only chart blocks, Oracle Guard, and permission-scoped follow-ups."""
    from app.python_query_tool import (
        build_daily_clinical_pulse,
        generate_contextual_followups,
    )

    svc = SheetService()
    wbs = _sample_clinical_and_pharmacy_workbooks()
    svc.set_cached_workbooks(wbs)

    pending_pol = UserSheetAccessPolicy(role="user", approval_status="pending")
    guest_pol = UserSheetAccessPolicy(role="user", approval_status="approved", is_guest=True)
    pharmacy_only_pol = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("sheet-pharmacy", False, True),),
    )
    names_only_pol = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("sheet-form4", True, False),),
    )
    other_info_pol = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("sheet-form4", False, True),),
    )

    # 1. Adaptive greetings reflect exact access mode
    greet_pending = try_direct_fast_answer(svc=svc, prompt="hello", role="user", access_policy=pending_pol)
    assert greet_pending is not None and "pending Admin approval" in greet_pending.text
    greet_guest = try_direct_fast_answer(svc=svc, prompt="hi", role="user", access_policy=guest_pol)
    assert greet_guest is not None and "Guest Knowledge-Only" in greet_guest.text
    greet_other = try_direct_fast_answer(svc=svc, prompt="hello", role="user", access_policy=other_info_pol)
    assert greet_other is not None and "1 Google Sheet(s)" in greet_other.text and "Other Info Only" in greet_other.text

    # 2. Self-awareness query ("What sheets do I have access to?") lists ONLY permitted sheets + modes
    acc_ans = try_direct_fast_answer(
        svc=svc, prompt="What sheets do I have access to?", role="user", access_policy=pharmacy_only_pol
    )
    assert acc_ans is not None
    assert "Pharmacy_Dashboard" in acc_ans.text
    assert "Form_4_Residential" not in acc_ans.text

    # 3. Unpermitted @mention NEVER falls back to another permitted sheet or leaks hidden data
    denied_ans = try_direct_fast_answer(
        svc=svc,
        prompt="How many patients are in @Form_4_Residential?",
        role="user",
        access_policy=pharmacy_only_pol,
    )
    assert denied_ans is not None
    assert denied_ans.source == "access_denied_sheet"
    assert "@Form_4_Residential" in denied_ans.text
    assert "@Pharmacy_Dashboard" in denied_ans.text
    assert "Dela Cruz" not in denied_ans.text

    # 4. Knowledge-Only slash commands (/pulse, /dashboard, /forecast) adapt cleanly
    for cmd in ("/pulse", "/dashboard", "/forecast"):
        res = try_direct_fast_answer(svc=svc, prompt=cmd, role="user", access_policy=pending_pol)
        assert res is not None
        assert res.source == "access_adapted_knowledge_only"
        assert "Knowledge-Only" in res.text

    # 5. Names-Only sheet blocks dashboards, charts, non-name python tool filters, and clinical pulse
    dash_names = try_direct_fast_answer(
        svc=svc, prompt="Make a dashboard for @Form_4_Residential", role="user", access_policy=names_only_pol
    )
    assert dash_names is not None
    assert dash_names.source == "access_adapted_names_only"
    assert "Names-Only" in dash_names.text
    assert "```dashboard" not in dash_names.text

    chart_names = try_direct_fast_answer(
        svc=svc, prompt="Bar chart of @Form_4_Residential by sex", role="user", access_policy=names_only_pol
    )
    assert chart_names is not None
    assert chart_names.source == "access_adapted_names_only"
    assert "```chart" not in chart_names.text

    tool_names = run_filtered_sheet_query(
        svc=svc,
        role="user",
        workbook_key="Form_4_Residential",
        filters={"Province": "La Union"},
        access_policy=names_only_pol,
    )
    assert tool_names["access_mode"] == "names_only"
    assert tool_names["unique_person_count"] == 2
    assert build_daily_clinical_pulse(svc=svc, role="user", access_policy=names_only_pol) == []

    # 6. Other-Info-Only prompt includes Membership-Inference Oracle Guard & anti-escalation invariant
    other_prompt = svc.build_system_instruction(
        role="user",
        query="Is Juan Dela Cruz in @Form_4_Residential?",
        access_policy=other_info_pol,
    )
    assert "CRITICAL ORACLE GUARD" in other_prompt
    assert "ACCESS ADAPTATION INVARIANT" in other_prompt
    assert "Dela Cruz" not in other_prompt

    # 7. Contextual follow-ups adapt cleanly to Pending, Names-Only, and Other-Info-Only
    fu_pending = generate_contextual_followups(
        prompt="hello", role="user", active_workbook_keys=(), svc=svc, access_policy=pending_pol
    )
    assert all("dashboard" not in f.lower() and "connected google sheets" not in f.lower() for f in fu_pending)

    fu_names = generate_contextual_followups(
        prompt="List names in @Form_4_Residential",
        role="user",
        active_workbook_keys=("form_4_residential",),
        svc=svc,
        access_policy=names_only_pol,
    )
    assert all("dashboard" not in f.lower() and "sex" not in f.lower() for f in fu_names)
    assert any("names" in f.lower() for f in fu_names)

    fu_other = generate_contextual_followups(
        prompt="Show @Form_4_Residential summary",
        role="user",
        active_workbook_keys=("form_4_residential",),
        svc=svc,
        access_policy=other_info_pol,
    )
    assert all("duplicate" not in f.lower() for f in fu_other)

