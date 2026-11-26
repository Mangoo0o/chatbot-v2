"""Tests for multi-turn conversation memory, follow-up coreference, workbook carry-over, and RBAC isolation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app import gemini_service
from app.config import settings
from app.database import SessionLocal
from app.main import app
from app.models import Conversation
from app.routes import chat_routes
from app.sheet_analytics import extract_query_time_filter
from app.sheets_service import SheetService, sheet_service


def _sample_multi_workbooks() -> list[dict[str, Any]]:
    return [
        {
            "mentionKey": "Form_4_Residential",
            "workbookTitle": "Form 4 - Residential",
            "tabsSummary": "Sheet1",
            "tabNames": ["Sheet1"],
            "rowCount": 3,
            "headers": [
                "Date Rendered",
                "Name",
                "SEX",
                "Phase",
                "Dorm Stay (DO NOT ENCODE HERE)",
                "Expected Graduation Day",
                "(A) Medical",
            ],
            "rows": [
                {
                    "Date Rendered": "05/01/2025",
                    "Name": "Subala, Lucky Joseph Hernandez",
                    "SEX": "Male",
                    "Phase": "Senior Phase",
                    "Dorm Stay (DO NOT ENCODE HERE)": "9M 1D",
                    "Expected Graduation Day": "02/23/2027",
                    "(A) Medical": "1",
                },
                {
                    "Date Rendered": "06/02/2025",
                    "Name": "Macmac, Cynthia",
                    "SEX": "Female",
                    "Phase": "IPA",
                    "Dorm Stay (DO NOT ENCODE HERE)": "2M 5D",
                    "Expected Graduation Day": "04/01/2026",
                    "(A) Medical": "1",
                },
                {
                    "Date Rendered": "06/05/2024",
                    "Name": "Reyes, Juan",
                    "SEX": "Male",
                    "Phase": "IPA",
                    "Dorm Stay (DO NOT ENCODE HERE)": "1M 2D",
                    "Expected Graduation Day": "05/05/2025",
                    "(A) Medical": "1",
                },
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1convContForm400000001/edit",
            "spreadsheetId": "1convContForm400000001",
            "connectionState": "Connected",
            "accessScope": "user",
            "lastSyncedAt": "08:50",
        },
        {
            "mentionKey": "Form_2_Yakap",
            "workbookTitle": "Form 2 - Yakap",
            "tabsSummary": "Raw Sheet",
            "tabNames": ["Raw Sheet"],
            "rowCount": 2,
            "headers": ["Date", "NAME", "SEX", "STATUS"],
            "rows": [
                {
                    "Date": "08/10/2025",
                    "NAME": "Santos, Elena",
                    "SEX": "Female",
                    "STATUS": "FOR ENLISTMENT",
                },
                {
                    "Date": "08/12/2025",
                    "NAME": "Cruz, Mario",
                    "SEX": "Male",
                    "STATUS": "FOR ENLISTMENT",
                },
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1convContForm200000002/edit",
            "spreadsheetId": "1convContForm200000002",
            "connectionState": "Connected",
            "accessScope": "user",
            "lastSyncedAt": "08:50",
        },
        {
            "mentionKey": "Admin_Payroll",
            "workbookTitle": "Admin Payroll",
            "tabsSummary": "Payroll",
            "tabNames": ["Payroll"],
            "rowCount": 1,
            "headers": ["Employee", "Salary"],
            "rows": [
                {"Employee": "Secret Director", "Salary": "999999"},
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1convContPayroll000003/edit",
            "spreadsheetId": "1convContPayroll000003",
            "connectionState": "Connected",
            "accessScope": "admin",
            "lastSyncedAt": "08:50",
        },
    ]


def test_time_filter_inherits_year_across_multi_turn_switches() -> None:
    """Verifies 2-turn and 3-turn month/quarter/year/exact-date switches inherit only the nearest valid year."""
    june_followup = extract_query_time_filter(
        query="What about in June?",
        fallback_queries=("How many patients were seen in May 2025?",),
    )
    assert june_followup.year == "2025"
    assert june_followup.month == 6

    q3_followup = extract_query_time_filter(
        query="And in Q3?",
        fallback_queries=("How many patients were seen in May 2025?",),
    )
    assert q3_followup.year == "2025"
    assert q3_followup.quarter == 3

    # 3-turn: May 2024 -> How about in 2025? -> What about in June? => June 2025
    three_turn_june = extract_query_time_filter(
        query="What about in June?",
        fallback_queries=(
            "How many patients in May 2024?",
            "How about in 2025?",
        ),
    )
    assert three_turn_june.year == "2025"
    assert three_turn_june.month == 6

    # 3-turn: May 2024 -> How about in 2025? -> Break that down by sex => Year 2025 (NOT May!)
    three_turn_sex = extract_query_time_filter(
        query="Break that down by sex",
        fallback_queries=(
            "How many patients in May 2024?",
            "How about in 2025?",
        ),
    )
    assert three_turn_sex.year == "2025"
    assert three_turn_sex.month is None

    # 3-turn: 05/01/2025 -> What about in June? -> Break that down by sex => June 2025 (NOT exact 05/01!)
    three_turn_exact = extract_query_time_filter(
        query="Break that down by sex",
        fallback_queries=(
            "Who was seen on 05/01/2025?",
            "What about in June?",
        ),
    )
    assert three_turn_exact.year == "2025"
    assert three_turn_exact.month == 6
    assert three_turn_exact.exact_date is None


def test_plain_title_trace_multi_sheet_carryover_exits_and_rbac_isolation() -> None:
    """Verifies workbook carry-over, explicit switch isolation, non-sheet exits, prefix cache stability, and RBAC."""
    service = SheetService()
    service.set_cached_workbooks(_sample_multi_workbooks())

    # 1. Plain workbook title in Turn 1 (no @mention) carries over on pronoun follow-up
    followup_prompt = service.build_system_instruction(
        role="admin",
        query="Who are they and what about in June?",
        recent_history=(
            ("user", "How many patients are in Form 4 - Residential in May 2025?"),
            ("assistant", "There is 1 patient in Form 4 - Residential in May 2025."),
        ),
    )
    assert "Form 4 - Residential (@Form_4_Residential)" in followup_prompt
    assert "Form 2 - Yakap (@Form_2_Yakap)" not in followup_prompt
    assert "Filtered (Year=2025, Month=06" in followup_prompt
    assert "Macmac, Cynthia" in followup_prompt

    # 2. Turn 1 (chip context_tabs) vs Turn 2 (prior_workbook_scopes) keep static prefix byte-for-byte identical
    turn1_chip = service.build_system_instruction(
        role="admin",
        context_tabs=["Form_4_Residential"],
        query="How many patients in May 2025?",
    )
    turn2_trace = service.build_system_instruction(
        role="admin",
        query="Who are they?",
        recent_history=(
            ("user", "How many patients in May 2025?"),
            ("assistant", "There is 1 patient in May 2025."),
        ),
        prior_workbook_scopes=("Form_4_Residential",),
    )
    assert "Form 4 - Residential (@Form_4_Residential)" in turn2_trace
    assert "Form 2 - Yakap (@Form_2_Yakap)" not in turn2_trace
    last_row_marker = "R3: 06/05/2024 | Reyes, Juan"
    p1 = turn1_chip[: turn1_chip.index("\n", turn1_chip.index(last_row_marker))]
    p2 = turn2_trace[: turn2_trace.index("\n", turn2_trace.index(last_row_marker))]
    assert p1 == p2

    # 3. Multi-workbook Turn 1 preserves BOTH sheets on Turn 2 even when trace holds 1 primary key
    multi_followup = service.build_system_instruction(
        role="admin",
        query="Break that down by sex",
        recent_history=(
            ("user", "Compare @Form_4_Residential and @Form_2_Yakap"),
            ("assistant", "Form 4 has 3 rows and Form 2 has 2 rows."),
        ),
        prior_workbook_scopes=("Form_2_Yakap",),
    )
    assert "Form 4 - Residential (@Form_4_Residential)" in multi_followup
    assert "Form 2 - Yakap (@Form_2_Yakap)" in multi_followup

    # 4. Explicit workbook switch does NOT inherit Turn 1's May 2025 filter
    wb_switch = service.build_system_instruction(
        role="admin",
        query="List all Female clients in @Form_2_Yakap",
        recent_history=(
            ("user", "How many patients in May 2025 on @Form_4_Residential?"),
            ("assistant", "There is 1 patient in May 2025."),
        ),
        prior_workbook_scopes=("Form_4_Residential",),
    )
    assert "Form 2 - Yakap (@Form_2_Yakap)" in wb_switch
    assert "Form 4 - Residential (@Form_4_Residential)" not in wb_switch
    assert "Filtered (Year=2025, Month=05" not in wb_switch

    # 5. General medical query, 'this center' pure-policy query, and post-policy Turn 3 do NOT resurrect Turn 1's sheet
    med_q = service.build_system_instruction(
        role="admin",
        query="What are the symptoms of dengue fever?",
        recent_history=(
            ("user", "How many patients in @Form_4_Residential?"),
            ("assistant", "There are 3 patients."),
        ),
        prior_workbook_scopes=("Form_4_Residential",),
    )
    assert "does not require reading spreadsheet rows" in med_q

    this_center_policy = service.build_system_instruction(
        role="admin",
        query="What is the official difference between Clients and Patients in this center?",
        recent_history=(
            ("user", "How many patients in @Form_4_Residential?"),
            ("assistant", "There are 3 patients."),
        ),
        prior_workbook_scopes=("Form_4_Residential",),
    )
    assert "does not require reading spreadsheet rows" in this_center_policy

    post_policy_t3 = service.build_system_instruction(
        role="admin",
        query="Explain it further",
        recent_history=(
            ("user", "How many patients in @Form_4_Residential?"),
            ("assistant", "There are 3 patients."),
            ("user", "In TRC, what is the official difference between Clients and Patients?"),
            ("assistant", "Patients are MedDetox/Residential; all others are Clients."),
        ),
        prior_workbook_scopes=(),
    )
    assert "does not require reading spreadsheet rows" in post_policy_t3

    # 6. Modal 'may' and email address do not trigger false follow-up or bogus @mention
    assert service.is_followup_query("How may I request a DDE certificate from TRCLU?", has_history=True) is False
    assert service.is_followup_query("Which of the active ones are from La Union?", has_history=True) is True
    assert (
        service.resolve_inherited_workbook_targets(
            safe_workbooks=service.get_workbooks_for_role("user"),
            prior_user_turns=["Email oh@trclu.doh.gov.ph about @Admin_Payroll"],
            prior_workbook_scopes=(),
        )
        == []
    )

    # 7. RBAC zero-leakage: Admin prior_workbook_scopes never exposes Admin_Payroll to role='user'
    user_probe = service.build_system_instruction(
        role="user",
        query="Who are they?",
        recent_history=(("user", "Show summary"),),
        prior_workbook_scopes=("Admin_Payroll",),
    )
    assert "Admin_Payroll" not in user_probe
    assert "Secret Director" not in user_probe
    assert "999999" not in user_probe


def test_assistant_entity_carryover_without_date_hijack_and_policy_rag_followup() -> None:
    """Verifies assistant-named entities carry over to Turn 2 without hijacking row date boosts, and policy RAG resolves 'it'."""
    service = SheetService()
    many_rows = [
        {
            "Date Rendered": "06/01/2025" if i == 280 else "05/01/2025",
            "Name": (
                "Subala, Lucky Joseph Hernandez"
                if i == 275
                else f"Resident_{i:03d}"
            ),
            "SEX": "Male",
            "Phase": "Senior Phase" if i == 275 else "IPA",
            "Dorm Stay (DO NOT ENCODE HERE)": "9M 1D" if i == 275 else "1M 0D",
            "Expected Graduation Day": "02/23/2027" if i == 275 else "05/01/2026",
        }
        for i in range(1, 301)
    ]
    service.set_cached_workbooks(
        [
            {
                "mentionKey": "Form_4_Residential",
                "workbookTitle": "Form 4 - Residential",
                "tabsSummary": "Sheet1",
                "tabNames": ["Sheet1"],
                "rowCount": len(many_rows),
                "headers": [
                    "Date Rendered",
                    "Name",
                    "SEX",
                    "Phase",
                    "Dorm Stay (DO NOT ENCODE HERE)",
                    "Expected Graduation Day",
                ],
                "rows": many_rows,
                "sharedUrl": "https://docs.google.com/spreadsheets/d/1convContLargeForm4001/edit",
                "spreadsheetId": "1convContLargeForm4001",
                "connectionState": "Connected",
                "accessScope": "admin",
                "lastSyncedAt": "08:50",
            }
        ]
    )

    entity_followup = service.build_system_instruction(
        role="admin",
        query="What phase is he in?",
        recent_history=(
            ("user", "Who has the longest stay in 2025 on @Form_4_Residential?"),
            (
                "assistant",
                "Subala, Lucky Joseph Hernandez has the longest stay at 9 months and 1 day (expected graduation 02/23/2027).",
            ),
        ),
    )
    assert "Subala, Lucky Joseph Hernandez" in entity_followup
    assert "Senior Phase" in entity_followup
    assert "Filtered (Year=2025" in entity_followup
    assert "Filtered (Year=2027" not in entity_followup

    # June follow-up after assistant mentioned 02/23/2027 must still boost the June 2025 row (Resident_280)
    june_row_followup = service.build_system_instruction(
        role="admin",
        query="What about in June?",
        recent_history=(
            ("user", "Who has the longest stay in 2025 on @Form_4_Residential?"),
            (
                "assistant",
                "Subala, Lucky Joseph Hernandez has the longest stay (expected graduation 02/23/2027).",
            ),
        ),
    )
    assert "Resident_280" in june_row_followup
    assert "Filtered (Year=2025, Month=06" in june_row_followup

    # Policy / reference manual follow-up resolves 'it' to Formal Rehabilitation in RAG
    service.set_cached_workbooks([])
    policy_followup = service.build_system_instruction_with_metadata(
        role="user",
        query="What are the requirements to enroll in it?",
        recent_history=(
            ("user", "How much is Formal Rehabilitation?"),
            ("assistant", "Formal Rehabilitation costs ₱17,500.00 per month."),
        ),
    )
    assert len(policy_followup.matched_corpus_ids) > 0
    assert (
        "Residential Treatment" in policy_followup.prompt
        or "Formal Rehabilitation" in policy_followup.prompt
    )
    assert "CONVERSATION CONTINUITY:" in policy_followup.prompt


def test_interactions_api_coalesces_consecutive_turns_and_retains_12_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies alternating turn coalescing on aborted/empty history and 12-message retention across both Gemini paths."""
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-gemini-key-continuity"),
    )
    captured: dict[str, Any] = {}

    class FakeInteractions:
        def create(self, **kwargs: Any) -> Iterator[Any]:
            captured.update(kwargs)
            yield SimpleNamespace(
                event_type="interaction.created",
                interaction=SimpleNamespace(id="int_new_99"),
            )
            yield SimpleNamespace(
                event_type="content.delta",
                delta=SimpleNamespace(type="text", text="He is in Senior Phase."),
            )

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.interactions = FakeInteractions()

    gemini_service._CLIENT_CACHE.clear()
    gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)
    sheet_service.set_cached_workbooks([])

    # 1. 14 historical messages -> keeps latest 12 + current = 13 strictly alternating steps
    history_14 = tuple(
        item
        for idx in range(1, 8)
        for item in (
            ("user", f"Turn {idx} question"),
            ("assistant", f"Turn {idx} answer"),
        )
    )
    ctx = gemini_service.ChatStreamRequestContext(
        prompt="What phase is he in?",
        role="user",
        conversation_id="conv-steps",
        model_name="gemini-3.8-flash",
        previous_interaction_id=None,
        recent_history=history_14,
    )
    list(gemini_service.generate_chat_sse_stream(ctx))

    assert "previous_interaction_id" not in captured
    assert isinstance(captured["input"], list)
    assert len(captured["input"]) == 13
    assert captured["input"][0]["type"] == "user_input"
    assert captured["input"][0]["content"][0]["text"] == "Turn 2 question"
    assert captured["input"][1]["type"] == "model_output"
    assert captured["input"][1]["content"][0]["text"] == "Turn 2 answer"
    assert captured["input"][-1]["type"] == "user_input"
    assert captured["input"][-1]["content"][0]["text"] == "What phase is he in?"

    gen_contents = gemini_service._build_generate_contents(ctx)
    assert len(gen_contents) == 13
    assert gen_contents[0]["parts"][0]["text"] == "Turn 2 question"

    # 2. Consecutive user turns / empty assistant turns coalesce cleanly (no adjacent same-role turns)
    broken_ctx = gemini_service.ChatStreamRequestContext(
        prompt="Current follow-up",
        role="user",
        conversation_id="conv-coalesce",
        recent_history=(
            ("assistant", "Orphan leading reply"),
            ("user", "Failed turn 1"),
            ("assistant", "   "),
            ("user", "Failed turn 2"),
        ),
    )
    coalesced_gen = gemini_service._build_generate_contents(broken_ctx)
    assert len(coalesced_gen) == 1
    assert coalesced_gen[0]["role"] == "user"
    assert "Failed turn 1" in coalesced_gen[0]["parts"][0]["text"]
    assert "Current follow-up" in coalesced_gen[0]["parts"][0]["text"]

    coalesced_int = gemini_service._build_interaction_input(
        broken_ctx, use_previous_id=False
    )
    assert isinstance(coalesced_int, str)
    assert "Current follow-up" in coalesced_int


def test_stream_endpoint_persists_chip_scope_clears_stale_int_id_and_isolates_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end route test for chip scope carry-over, clearing stale interaction IDs, and role-change isolation."""
    chat_routes.reset_chat_stream_rate_limits()
    sheet_service.set_cached_workbooks(_sample_multi_workbooks())

    captured_ctxs: list[gemini_service.ChatStreamRequestContext] = []

    def fake_stream(ctx: gemini_service.ChatStreamRequestContext) -> Iterator[str]:
        captured_ctxs.append(ctx)
        if ctx.on_retrieval_trace:
            wb_key = (
                ctx.context_tabs[0]
                if ctx.context_tabs
                else (ctx.prior_workbook_scopes[0] if ctx.prior_workbook_scopes else "")
            )
            ctx.on_retrieval_trace((), (), (wb_key,) if wb_key else ())
        # Turn 1 yields an interaction ID; Turn 2 simulates flash-lite (interaction_id=None)
        emitted_int_id = "int_turn_1" if len(captured_ctxs) == 1 else None
        if ctx.on_complete:
            ctx.on_complete(f"Reply {len(captured_ctxs)}", emitted_int_id)
        yield gemini_service.format_sse_event({"type": "text", "content": f"Reply {len(captured_ctxs)}"})
        yield gemini_service.format_sse_event({"type": "done", "conversation_id": ctx.conversation_id})

    monkeypatch.setattr(chat_routes, "generate_chat_sse_stream", fake_stream)
    monkeypatch.setattr(chat_routes, "refresh_sheet_links_from_google", lambda *_a, **_kw: [])

    client = TestClient(app)
    login_resp = client.post(
        "/api/auth/login",
        json={"email": settings.admin_email, "password": settings.admin_password},
    )
    assert login_resp.status_code == 200

    thread_id = "thread-continuity-e2e-1"
    try:
        # Turn 1: UI chip context_tabs=['Form_4_Residential'], returns int_turn_1
        r1 = client.post(
            "/api/chat/stream",
            json={
                "thread_id": thread_id,
                "message": "How many patients in May 2025?",
                "context_tabs": ["Form_4_Residential"],
                "model": "gemini-3.8-flash",
            },
        )
        assert r1.status_code == 200

        # Turn 2: UI cleared context_tabs=[], flash-lite returns interaction_id=None (clears stale ID)
        r2 = client.post(
            "/api/chat/stream",
            json={
                "thread_id": thread_id,
                "message": "Who are they?",
                "context_tabs": [],
                "model": "gemini-3.5-flash-lite",
            },
        )
        assert r2.status_code == 200
        assert captured_ctxs[1].prior_workbook_scopes == ("Form_4_Residential",)
        assert captured_ctxs[1].previous_interaction_id == "int_turn_1"

        # Turn 3: back on 3.8-flash -> stale int_turn_1 was cleared so Turn 2 is NOT lost!
        r3 = client.post(
            "/api/chat/stream",
            json={
                "thread_id": thread_id,
                "message": "What about in June?",
                "context_tabs": [],
                "model": "gemini-3.8-flash",
            },
        )
        assert r3.status_code == 200
        assert captured_ctxs[2].previous_interaction_id is None
        assert len(captured_ctxs[2].recent_history) == 4

        # Role-change isolation: 'user' role must NOT inherit 'admin' history or scope
        with SessionLocal() as db:
            conv = db.query(Conversation).filter(Conversation.id == thread_id).first()
            assert conv is not None
            msgs = list(conv.messages)
            assert chat_routes._extract_prior_workbook_scopes(msgs, "admin") == ("Form_4_Residential",)
            assert chat_routes._extract_prior_workbook_scopes(msgs, "user") == ()
    finally:
        with SessionLocal() as db:
            conv = db.query(Conversation).filter(Conversation.id == thread_id).first()
            if conv is not None:
                db.delete(conv)
                db.commit()
