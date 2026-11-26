"""Regression tests for Round 2 speed, token-efficiency, Option A All-3.5 routing, RBAC cache, and fast-path."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import gemini_service
from app.config import settings
from app.database import Base
from app.fast_responder import (
    clear_response_cache,
    exact_response_cache,
    try_direct_fast_answer,
)
from app.hamaka_knowledge import (
    _extract_relevant_excerpt,
    build_hamaka_knowledge_context,
    warm_reference_corpus,
)
from app.knowledge_service import VerifiedKnowledgeItem, knowledge_service
from app.models import Conversation, Message
from app.routes.chat_routes import _fetch_recent_conversation_messages
from app.sheets_service import SheetService, sheet_service


def _build_form4_wb(*, access_scope: str = "user") -> dict[str, Any]:
    rows: list[dict[str, str]] = [
        {
            "_Tab": "Sheet1",
            "Date": "2026-03-01",
            "Name": f"Patient_{i:02d}",
            "Sex": "Male" if i <= 35 else "Female",
            "Age": "30",
            "Province": "La Union",
            "Phase": "Primary Phase",
            "Remarks": "Routine",
        }
        for i in range(1, 51)
    ]
    # Add unencoded template drag-down row that MUST be excluded from exact counts
    rows.append(
        {
            "_Tab": "Sheet1",
            "Date": "",
            "Name": "",
            "Sex": "",
            "Age": "",
            "Province": "",
            "Phase": "",
            "Remarks": "1899-12-30",
        }
    )
    return {
        "mentionKey": "Form_4_Residential",
        "workbookTitle": "Form 4 - Residential",
        "tabsSummary": "Sheet1",
        "tabNames": ["Sheet1"],
        "rowCount": len(rows),
        "headers": ["_Tab", "Date", "Name", "Sex", "Age", "Province", "Phase", "Remarks"],
        "rows": rows,
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1form4Round2Test00001/edit",
        "spreadsheetId": "1form4Round2Test00001",
        "connectionState": "Connected",
        "accessScope": access_scope,
        "lastSyncedAt": "12:00 UTC",
    }


def _build_yakap_wb(*, access_scope: str = "user") -> dict[str, Any]:
    rows = [
        {
            "_Tab": "Raw Sheet",
            "DATE": "2026-03-01",
            "NAME": f"Client_{i:02d}",
            "SEX": "Female" if i <= 12 else "Male",
            "STATUS": "FOR ENLISTMENT",
        }
        for i in range(1, 21)
    ]
    return {
        "mentionKey": "Form_2_Yakap",
        "workbookTitle": "Form 2 - Yakap",
        "tabsSummary": "Raw Sheet",
        "tabNames": ["Raw Sheet"],
        "rowCount": len(rows),
        "headers": ["_Tab", "DATE", "NAME", "SEX", "STATUS"],
        "rows": rows,
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1yakapRound2Test00001/edit",
        "spreadsheetId": "1yakapRound2Test00001",
        "connectionState": "Connected",
        "accessScope": access_scope,
        "lastSyncedAt": "12:00 UTC",
    }


def test_policy_rag_deduplication_and_paragraph_window_extraction() -> None:
    """Verifies long docs window around matching paragraphs and avoid duplicating static + PDF pricelists."""
    padding = ("Routine administrative preamble text for section padding.\n\n") * 120
    doc = f"HEADER: KMG Policy\n\n{padding}DEADLINE: Every Wednesday at 8:30 AM cutoff is mandatory.\n\n{padding}"
    excerpt = _extract_relevant_excerpt(doc, ["wednesday", "8:30", "deadline"], max_chars=900)
    assert "8:30 AM" in excerpt
    assert excerpt.endswith("...[truncated]")
    assert len(excerpt) <= 950

    svc = SheetService()
    svc.set_cached_workbooks([_build_form4_wb()])

    fee_prompt = svc.build_system_instruction(role="user", query="How much is the drug test fee?")
    assert "UPDATED-PRICELIST-2026-2-NEW.pdf" in fee_prompt
    assert "250.00" in fee_prompt
    # Static Section III is NOT duplicated when the authoritative PDF pricelist is attached
    assert "III. DOH-TRCLU 2026 UPDATED PRICELIST" not in fee_prompt
    # Low-scoring Citizen's Charter pages are pruned on decisive pricelist hit
    assert "DOH-TRC-LU_CC_2026-2.docx.pdf" not in fee_prompt
    assert len(fee_prompt) < 5_000

    # KMG deadline (located ~5KB deep in doc) is still captured inside the 2,200-char paragraph window
    kmg_prompt = svc.build_system_instruction(
        role="user", query="What time is the weekly Data Analytics and KMG deadline on Wednesday?"
    )
    assert "8:30 AM, Wednesday" in kmg_prompt
    assert warm_reference_corpus() > 0


def test_compact_boilerplate_and_lean_chart_prompt() -> None:
    """Verifies tightened style boilerplate and chart prompts skip redundant sex cross-tabs."""
    svc = SheetService()
    svc.set_cached_workbooks([_build_form4_wb()])
    svc.warm_role_bundles()

    greeting_prompt = svc.build_system_instruction(role="user", query="Hello, how are you?")
    assert "does not require reading spreadsheet rows" in greeting_prompt
    assert "Connected sheets (" not in greeting_prompt
    assert len(greeting_prompt) < 2_200

    chart_prompt = svc.build_system_instruction(
        role="admin",
        query="@Form_4_Residential make a bar chart of patients by sex",
        context_tabs=["Form_4_Residential"],
    )
    assert "[PYTHON PRE-VERIFIED CHART DATA CANDIDATES" in chart_prompt
    assert "[INTERACTIVE CHART RENDERING PROTOCOL]:" in chart_prompt
    assert "[Cross-Tab by Sex" not in chart_prompt
    assert len(chart_prompt) < 5_600


def test_history_compression_output_caps_and_option_a_all_35_routing(monkeypatch) -> None:
    """Verifies chart stripping in history, tiered char caps, max_output_tokens, and Option A 3.5-lite/3.5-flash split."""
    # 1. History compression strips huge ```chart JSON blocks and caps older vs recent turns while keeping 12 turns
    big_chart = '```chart\n{"title": "Sex Split", "data": [' + ('{"label":"X","value":1},' * 80) + ']}\n```\nMale leads.'
    long_old = "A" * 2000
    history: list[tuple[str, str]] = []
    for i in range(1, 8):
        history.append(("user", f"Q{i} " + (long_old if i <= 4 else "short")))
        history.append(("assistant", big_chart if i == 6 else f"A{i} " + (long_old if i <= 4 else "ok")))

    turns = gemini_service._build_alternating_turns(tuple(history), "What about female?")
    assert len(turns) == 13
    # Older turns capped tightly (<= 360 chars)
    assert len(turns[0][1]) <= 360
    # Chart JSON in recent history stripped cleanly to compact stub
    chart_turn = next(t for role, t in turns if role == "assistant" and "[Chart: Sex Split]" in t)
    assert "```chart" not in chart_turn
    assert "Male leads." in chart_turn

    # 2. Option A All-3.5 Smart Split & max_output_tokens
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-key-opt-a"),
    )
    captured_models_calls: list[dict[str, Any]] = []

    class FakeModels:
        def generate_content_stream(self, **kwargs: Any):
            captured_models_calls.append(kwargs)
            yield SimpleNamespace(text="Clean 3.5 answer.")

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.models = FakeModels()

    prev_wbs = sheet_service.get_cached_workbooks()
    prev_kb = knowledge_service.get_cached_entries()
    try:
        sheet_service.set_cached_workbooks([])
        knowledge_service.set_cached_entries([])
        clear_response_cache()
        gemini_service._CLIENT_CACHE.clear()
        gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()
        monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

        # Simple fee question -> stays on gemini-3.5-flash-lite with MINIMAL thinking and 512 max_output_tokens
        list(
            gemini_service.generate_chat_sse_stream(
                gemini_service.ChatStreamRequestContext(
                    prompt="How much is the drug test fee?",
                    role="user",
                    conversation_id="conv-opt-a-1",
                    model_name="gemini-3.5-flash-lite",
                    thinking_level="low",
                )
            )
        )
        assert captured_models_calls[-1]["model"] == "gemini-3.5-flash-lite"
        cfg_simple = captured_models_calls[-1]["config"]
        lvl_simple = cfg_simple.thinking_config.thinking_level
        assert getattr(lvl_simple, "value", str(lvl_simple)).upper() == "MINIMAL"
        assert cfg_simple.max_output_tokens == 512

        # Complex forecast/chart question on default flash-lite -> auto-upgrades to gemini-3.5-flash (MEDIUM, 2048 cap)
        list(
            gemini_service.generate_chat_sse_stream(
                gemini_service.ChatStreamRequestContext(
                    prompt="Make a bar chart forecasting next quarter patient dropout risk",
                    role="admin",
                    conversation_id="conv-opt-a-2",
                    model_name="gemini-3.5-flash-lite",
                    thinking_level="low",
                )
            )
        )
        assert captured_models_calls[-1]["model"] == "gemini-3.5-flash"
        cfg_complex = captured_models_calls[-1]["config"]
        lvl_complex = cfg_complex.thinking_config.thinking_level
        assert getattr(lvl_complex, "value", str(lvl_complex)).upper() == "MEDIUM"
        assert cfg_complex.max_output_tokens == 2048

        # Admin verify_mode -> escalates to gemini-3.5-flash (HIGH, 2048 cap)
        list(
            gemini_service.generate_chat_sse_stream(
                gemini_service.ChatStreamRequestContext(
                    prompt="How much is the drug test fee?",
                    role="admin",
                    conversation_id="conv-opt-a-3",
                    model_name="gemini-3.5-flash-lite",
                    thinking_level="low",
                    verify_mode=True,
                    previous_answer="It costs ₱200.",
                )
            )
        )
        assert captured_models_calls[-1]["model"] == "gemini-3.5-flash"
        cfg_verify = captured_models_calls[-1]["config"]
        lvl_verify = cfg_verify.thinking_config.thinking_level
        assert getattr(lvl_verify, "value", str(lvl_verify)).upper() == "HIGH"
        assert cfg_verify.max_output_tokens == 2048
    finally:
        sheet_service.set_cached_workbooks(prev_wbs)
        knowledge_service.set_cached_entries(prev_kb)
        clear_response_cache()


def test_bounded_conversation_message_query_detects_old_role_change() -> None:
    """Verifies _fetch_recent_conversation_messages loads at most 12 messages yet still detects older cross-role turns."""
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    try:
        Base.metadata.create_all(bind=eng)
        Sess = sessionmaker(bind=eng)
        base_ts = datetime(2026, 3, 1, 8, 0, tzinfo=timezone.utc)
        with Sess() as db:
            db.add(Conversation(id="conv-bounded", title="Long Thread"))
            # Turn 1 was sent under 'admin', followed by 20 'user' messages
            db.add(
                Message(
                    id="msg-00",
                    conversation_id="conv-bounded",
                    sender="user",
                    text="Admin initial prompt",
                    role_at_turn="admin",
                    created_at=base_ts,
                )
            )
            for i in range(1, 21):
                db.add(
                    Message(
                        id=f"msg-{i:02d}",
                        conversation_id="conv-bounded",
                        sender="user" if i % 2 == 1 else "assistant",
                        text=f"Message {i}",
                        role_at_turn="user",
                        created_at=base_ts + timedelta(seconds=i),
                    )
                )
            db.commit()

            recent, role_changed = _fetch_recent_conversation_messages(
                db, "conv-bounded", "user", limit=12
            )
            assert len(recent) == 12
            assert recent[0].text == "Message 9"
            assert recent[-1].text == "Message 20"
            assert role_changed is True
    finally:
        eng.dispose()


def test_rbac_exact_response_cache_isolation_and_version_invalidation(monkeypatch) -> None:
    """Verifies standalone Turn-1 answers hit cache, isolate roles strictly, and invalidate on sheet/KB updates."""
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-key-cache"),
    )
    call_count = {"n": 0}

    class FakeModels:
        def generate_content_stream(self, **kwargs: Any):
            call_count["n"] += 1
            yield SimpleNamespace(text=f"Live response #{call_count['n']}.")

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.models = FakeModels()

    prev_wbs = sheet_service.get_cached_workbooks()
    prev_kb = knowledge_service.get_cached_entries()
    try:
        sheet_service.set_cached_workbooks([_build_form4_wb(access_scope="admin")])
        knowledge_service.set_cached_entries([])
        clear_response_cache()
        gemini_service._CLIENT_CACHE.clear()
        gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()
        monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

        def _ask(role: str, prompt: str = "What is the drug test fee?", **kw: Any) -> list[dict[str, Any]]:
            raw = list(
                gemini_service.generate_chat_sse_stream(
                    gemini_service.ChatStreamRequestContext(
                        prompt=prompt,
                        role=role,
                        conversation_id=f"c-{role}",
                        model_name="gemini-3.5-flash-lite",
                        thinking_level="low",
                        **kw,
                    )
                )
            )
            return [json.loads(f.removeprefix("data: ").strip()) for f in raw if f.startswith("data: ")]

        # 1. First admin ask -> live Gemini call #1
        f1 = _ask("admin")
        assert call_count["n"] == 1
        assert f1[-1].get("cache_hit") is None

        # 2. Second identical admin ask -> cache hit (0 extra Gemini calls!)
        f2 = _ask("admin")
        assert call_count["n"] == 1
        assert f2[-1].get("cache_hit") is True
        assert any(e.get("content") == "Live response #1." for e in f2 if e.get("type") == "text")

        # 3. Same question as 'user' -> MUST NOT receive admin's cached response!
        f3 = _ask("user")
        assert call_count["n"] == 2
        assert f3[-1].get("cache_hit") is None

        # 4. Updating sheets bumps cache_version and invalidates admin cache immediately
        sheet_service.set_cached_workbooks([_build_form4_wb(access_scope="admin")])
        f4 = _ask("admin")
        assert call_count["n"] == 3
        assert f4[-1].get("cache_hit") is None

        # 5. verify_mode and multi-turn history NEVER hit cache
        f5 = _ask("admin", verify_mode=True, previous_answer="Old")
        assert call_count["n"] == 4
        f6 = _ask("admin", recent_history=(("user", "prev"), ("assistant", "ans")))
        assert call_count["n"] == 5
        assert len(exact_response_cache) >= 1
    finally:
        sheet_service.set_cached_workbooks(prev_wbs)
        knowledge_service.set_cached_entries(prev_kb)
        clear_response_cache()


def test_deterministic_python_fast_path_respects_rbac_terminology_and_guards(monkeypatch) -> None:
    """Verifies 0-token fast-path for greetings, exact counts (Patients vs Clients), verified Q&A, and strict RBAC."""
    svc = SheetService()
    prev_kb = knowledge_service.get_cached_entries()
    try:
        knowledge_service.set_cached_entries([])
        svc.set_cached_workbooks([_build_form4_wb(access_scope="admin"), _build_yakap_wb(access_scope="user")])

        # 1. Pure greeting -> instant 0-token response
        greet = try_direct_fast_answer(svc=svc, prompt="Hello!", role="user")
        assert greet is not None and greet.source == "greeting_fast_path"
        assert "HAMAKA" in greet.text

        # 2. Admin count on Residential DB #6 uses 'patients' and excludes 1899-12-30 template row (50 total, 35 male)
        res_total = try_direct_fast_answer(
            svc=svc, prompt="@Form_4_Residential how many total patients?", role="admin"
        )
        assert res_total is not None and res_total.source == "python_exact_count"
        assert "50 active patients" in res_total.text

        res_male = try_direct_fast_answer(
            svc=svc, prompt="@Form_4_Residential how many male patients?", role="admin"
        )
        assert res_male is not None and res_male.source == "python_exact_count"
        assert "35 male patients" in res_male.text

        # 3. User requesting admin-only Form 4 -> returns None (ZERO RBAC leakage!)
        user_probe = try_direct_fast_answer(
            svc=svc, prompt="@Form_4_Residential how many male patients?", role="user"
        )
        assert user_probe is None

        # 4. User count on Yakap DB #4 uses official 'clients' terminology (12 female clients)
        yakap_f = try_direct_fast_answer(
            svc=svc, prompt="How many female clients in Form 2 Yakap?", role="user"
        )
        assert yakap_f is not None and yakap_f.source == "python_exact_count"
        assert "12 female clients" in yakap_f.text

        # 5. Filtered / time-scoped / analytical / expanded / verify / multi-turn queries ALWAYS return None
        assert try_direct_fast_answer(svc=svc, prompt="How many male patients in March 2026?", role="admin") is None
        assert try_direct_fast_answer(svc=svc, prompt="How many male patients from La Union?", role="admin") is None
        assert try_direct_fast_answer(svc=svc, prompt="List all male patients in @Form_4_Residential", role="admin") is None
        assert try_direct_fast_answer(
            svc=svc,
            prompt="@Form_4_Residential how many male patients?",
            role="admin",
            verify_mode=True,
        ) is None
        assert try_direct_fast_answer(
            svc=svc,
            prompt="@Form_4_Residential how many male patients?",
            role="admin",
            recent_history=(("user", "hi"), ("assistant", "hello")),
        ) is None

        # 6. Exact Admin-verified Q&A fast-path respects RBAC (admin fact hidden from user)
        knowledge_service.set_cached_entries(
            [
                VerifiedKnowledgeItem(
                    id="vk-user-fee",
                    title="Drug Test Official Fee",
                    entry_type="fact",
                    question_pattern="What is the official TRCLU drug test fee?",
                    wrong_answer="",
                    verified_answer="The official DOH-TRCLU drug test fee is ₱250.00.",
                    workbook_scope="",
                    access_scope="user",
                    is_pinned=False,
                    is_active=True,
                ),
                VerifiedKnowledgeItem(
                    id="vk-admin-only",
                    title="Internal Budget Cap",
                    entry_type="fact",
                    question_pattern="What is the confidential director reserve?",
                    wrong_answer="",
                    verified_answer="INTERNAL_RESERVE_999",
                    workbook_scope="",
                    access_scope="admin",
                    is_pinned=False,
                    is_active=True,
                ),
            ]
        )
        vk_ok = try_direct_fast_answer(
            svc=svc, prompt="What is the official TRCLU drug test fee?", role="user"
        )
        assert vk_ok is not None and vk_ok.source == "verified_knowledge"
        assert "₱250.00" in vk_ok.text
        assert vk_ok.matched_knowledge_ids == ("vk-user-fee",)

        # User cannot access admin-only verified knowledge fast-path
        assert (
            try_direct_fast_answer(
                svc=svc, prompt="What is the confidential director reserve?", role="user"
            )
            is None
        )
        # Non-exact phrasing falls through to Gemini
        assert (
            try_direct_fast_answer(
                svc=svc, prompt="Tell me about drug test fees", role="user"
            )
            is None
        )

        # 7. Pinned rule disables raw count fast-path so Gemini always applies the Admin rule
        knowledge_service.set_cached_entries(
            [
                VerifiedKnowledgeItem(
                    id="vk-pinned",
                    title="Custom Counting Rule",
                    entry_type="rule",
                    question_pattern="",
                    wrong_answer="",
                    verified_answer="Exclude trial admissions from residential counts.",
                    workbook_scope="Form_4_Residential",
                    access_scope="admin",
                    is_pinned=True,
                    is_active=True,
                )
            ]
        )
        assert (
            try_direct_fast_answer(
                svc=svc, prompt="@Form_4_Residential how many male patients?", role="admin"
            )
            is None
        )

        # 8. End-to-end SSE stream uses direct fast-path with ZERO Gemini SDK calls
        prev_global = sheet_service.get_cached_workbooks()
        try:
            knowledge_service.set_cached_entries([])
            sheet_service.set_cached_workbooks([_build_form4_wb(access_scope="user")])
            monkeypatch.setattr(
                gemini_service,
                "settings",
                replace(settings, gemini_api_key="test-key-fast-e2e"),
            )
            sdk_called = {"called": False}

            class FailIfCalledClient:
                def __init__(self, api_key: str) -> None:
                    sdk_called["called"] = True
                    raise AssertionError("Gemini SDK must not be invoked on direct fast-path hit")

            gemini_service._CLIENT_CACHE.clear()
            monkeypatch.setattr(gemini_service.genai, "Client", FailIfCalledClient)

            raw_frames = list(
                gemini_service.generate_chat_sse_stream(
                    gemini_service.ChatStreamRequestContext(
                        prompt="@Form_4_Residential how many male patients?",
                        role="admin",
                        conversation_id="conv-fast-e2e",
                        model_name="gemini-3.5-flash-lite",
                    )
                )
            )
            parsed = [
                json.loads(f.removeprefix("data: ").strip())
                for f in raw_frames
                if f.startswith("data: ")
            ]
            assert sdk_called["called"] is False
            assert parsed[0] == {"status": "thinking"}
            assert "35 male patients" in parsed[1]["content"]
            assert parsed[-1]["fast_path"] == "python_exact_count"
        finally:
            sheet_service.set_cached_workbooks(prev_global)
    finally:
        knowledge_service.set_cached_entries(prev_kb)
        clear_response_cache()


def test_round2_review_hardening_rbac_fast_path_dedup_warmup_and_toctou(
    monkeypatch,
) -> None:
    """Regression suite for Round 2 security & code review findings."""
    from app import semantic_rag

    svc = SheetService()
    prev_global_wbs = sheet_service.get_cached_workbooks()
    prev_kb = knowledge_service.get_cached_entries()
    try:
        # 1. Multi-line Level-2 header ("Clinical Remarks\n(Staff Only)") & unrecognized role ("viewer") fail closed
        l2_wb = {
            "mentionKey": "Ward_Log",
            "workbookTitle": "Ward Log",
            "tabsSummary": "General",
            "tabNames": ["General"],
            "rowCount": 1,
            "headers": ["_Tab", "Name", "Clinical Remarks\n(Staff Only)"],
            "rows": [
                {
                    "_Tab": "General",
                    "Name": "Patient A",
                    "Clinical Remarks\n(Staff Only)": "MULTILINE_STAFF_SECRET",
                }
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1mlStaffTest00000001/edit",
            "spreadsheetId": "1mlStaffTest00000001",
            "connectionState": "Connected",
            "accessScope": "user",
            "lastSyncedAt": "12:00 UTC",
        }
        svc.set_cached_workbooks([l2_wb])
        for unpriv_role in ("user", "viewer", "guest"):
            wbs = svc.get_workbooks_for_role(unpriv_role)
            assert "Clinical Remarks\n(Staff Only)" not in wbs[0]["headers"]
            assert "MULTILINE_STAFF_SECRET" not in svc.build_system_instruction(
                role=unpriv_role, query="summarize @Ward_Log"
            )
        assert "MULTILINE_STAFF_SECRET" in svc.build_system_instruction(
            role="staff", query="summarize @Ward_Log"
        )

        # 2. Fast-path rejects extra scope filters on @mentions & tab qualifiers, accepts trailing @mention?, and passes headers/tab_names cleanly
        client_intake_wb = {
            "mentionKey": "Client_Intake",
            "workbookTitle": "Client Intake",
            "tabsSummary": "Sheet1",
            "tabNames": ["Sheet1"],
            "rowCount": 2,
            "headers": ["Name", "Sex", "Residential Address"],
            "rows": [
                {"Name": "C1", "Sex": "Male", "Residential Address": "La Union"},
                {"Name": "C2", "Sex": "Female", "Residential Address": "Pangasinan"},
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1clientIntake0000001/edit",
            "spreadsheetId": "1clientIntake0000001",
            "connectionState": "Connected",
            "accessScope": "user",
            "lastSyncedAt": "12:00 UTC",
        }
        knowledge_service.set_cached_entries([])
        svc.set_cached_workbooks([_build_form4_wb(access_scope="user"), client_intake_wb])

        # Extra filter terms before @mention MUST NOT return unfiltered workbook totals
        assert (
            try_direct_fast_answer(
                svc=svc,
                prompt="How many patients in Male Dormitory in @Form_4_Residential?",
                role="admin",
            )
            is None
        )
        assert (
            try_direct_fast_answer(
                svc=svc,
                prompt="How many patients in Form 4 Tab 2?",
                role="admin",
            )
            is None
        )
        # Trailing @mention + '?' works cleanly
        trailing_hit = try_direct_fast_answer(
            svc=svc,
            prompt="How many male patients in @Form_4_Residential?",
            role="admin",
        )
        assert trailing_hit is not None and "35 male patients" in trailing_hit.text
        # "What is the total number of..." works cleanly
        what_total = try_direct_fast_answer(
            svc=svc,
            prompt="What is the total number of patients in @Form_4_Residential?",
            role="admin",
        )
        assert what_total is not None and "50 active patients" in what_total.text
        # "Client Intake" with "Residential Address" header must NOT misclassify as DB #6 'patients'
        intake_hit = try_direct_fast_answer(
            svc=svc,
            prompt="How many records in @Client_Intake?",
            role="user",
        )
        assert intake_hit is not None and "patients" not in intake_hit.text

        # 3. VerifiedKnowledge fast-path respects pinned rules and explicit context_tabs scope
        knowledge_service.set_cached_entries(
            [
                VerifiedKnowledgeItem(
                    id="vk-wb-scoped",
                    title="Scoped Fact",
                    entry_type="fact",
                    question_pattern="What is the intake rule?",
                    wrong_answer="",
                    verified_answer="Form 4 specific rule.",
                    workbook_scope="Form_4_Residential",
                    access_scope="user",
                    is_pinned=False,
                    is_active=True,
                ),
            ]
        )
        # context_tabs pointing to Client_Intake must NOT return a Form_4_Residential-scoped fact
        assert (
            try_direct_fast_answer(
                svc=svc,
                prompt="What is the intake rule?",
                role="user",
                context_tabs=["Client_Intake"],
            )
            is None
        )
        # Adding a pinned rule for Form_4_Residential disables non-pinned VK fast-path
        knowledge_service.set_cached_entries(
            [
                VerifiedKnowledgeItem(
                    id="vk-wb-scoped",
                    title="Scoped Fact",
                    entry_type="fact",
                    question_pattern="What is the intake rule?",
                    wrong_answer="",
                    verified_answer="Form 4 specific rule.",
                    workbook_scope="Form_4_Residential",
                    access_scope="user",
                    is_pinned=False,
                    is_active=True,
                ),
                VerifiedKnowledgeItem(
                    id="vk-pinned-override",
                    title="Pinned Override",
                    entry_type="rule",
                    question_pattern="",
                    wrong_answer="",
                    verified_answer="Always apply updated SOP.",
                    workbook_scope="Form_4_Residential",
                    access_scope="user",
                    is_pinned=True,
                    is_active=True,
                ),
            ]
        )
        assert (
            try_direct_fast_answer(
                svc=svc,
                prompt="What is the intake rule?",
                role="user",
                context_tabs=["Form_4_Residential"],
            )
            is None
        )

        # 4. build_hamaka_knowledge_context keeps static OPCR/KMG summaries when corpus excerpts are truncated
        trunc_opcr = (
            "[DETAILED EXCERPTS FROM OFFICIAL DOH-TRCLU REFERENCE DOCUMENTS (data_references/)]:\n"
            "--- Source: CY 2026 OPCR Indicators Metadata.pdf | OPCR ---\nPartial snippet\n...[truncated]"
        )
        opcr_ctx = build_hamaka_knowledge_context(
            "What are all CY 2026 OPCR DATRC core indicators and targets?",
            detailed=trunc_opcr,
        )
        assert "V. CY 2026 OPCR INDICATORS METADATA" in opcr_ctx

        # 5. warm_reference_corpus() makes ZERO remote dense embedding calls
        embed_calls = {"n": 0}
        monkeypatch.setattr(
            semantic_rag,
            "get_query_dense_embedding",
            lambda q: embed_calls.__setitem__("n", embed_calls["n"] + 1) or (),
        )
        assert warm_reference_corpus() > 0
        assert embed_calls["n"] == 0

        # 6. _resolve_max_output_tokens gives 2048 tokens to gemini-3.5-flash MEDIUM/HIGH even on short prompts
        short_clinical = gemini_service.ChatStreamRequestContext(
            prompt="Explain acute opioid withdrawal",
            role="admin",
            conversation_id="c-cap",
            model_name="gemini-3.5-flash-lite",
            thinking_level="low",
        )
        assert (
            gemini_service._resolve_max_output_tokens(
                short_clinical,
                effective_model="gemini-3.5-flash",
                effective_thinking="MEDIUM",
            )
            == 2048
        )

        # 7. ExactResponseCache TOCTOU guard skips caching if sheet cache version mutates mid-stream
        knowledge_service.set_cached_entries([])
        sheet_service.set_cached_workbooks([_build_form4_wb(access_scope="user")])
        clear_response_cache()
        monkeypatch.setattr(
            gemini_service,
            "settings",
            replace(settings, gemini_api_key="test-key-toctou"),
        )

        class MutatingModels:
            def generate_content_stream(self, **kwargs: Any):
                # Simulate concurrent admin workbook restriction mid-stream
                sheet_service.set_cached_workbooks([_build_form4_wb(access_scope="admin")])
                yield SimpleNamespace(text="Pre-restriction answer.")

        class MutatingClient:
            def __init__(self, api_key: str) -> None:
                self.models = MutatingModels()

        gemini_service._CLIENT_CACHE.clear()
        monkeypatch.setattr(gemini_service.genai, "Client", MutatingClient)
        list(
            gemini_service.generate_chat_sse_stream(
                gemini_service.ChatStreamRequestContext(
                    prompt="What is the drug test fee?",
                    role="user",
                    conversation_id="c-toctou",
                    model_name="gemini-3.5-flash-lite",
                    thinking_level="low",
                )
            )
        )
        assert len(exact_response_cache) == 0
    finally:
        sheet_service.set_cached_workbooks(prev_global_wbs)
        knowledge_service.set_cached_entries(prev_kb)
        clear_response_cache()


def test_cross_workbook_maifip_eligibility_preserves_column_j_no_and_bridges_entities() -> None:
    """Verifies Column J='No' is never dropped or misread as 'Yes' on multi-sheet La Union + MAIFIP joins."""
    pwuds_wb = {
        "mentionKey": "PWUDs_Dashboard",
        "workbookTitle": "PWUDs Dashboard",
        "tabsSummary": "(Report) DDE",
        "tabNames": ["(Report) DDE"],
        "rowCount": 6,
        "headers": ["_Tab", "Last Name", "First Name", "Middle Name", "Province", "Sex"],
        "rows": [
            {"_Tab": "(Report) DDE", "Last Name": "Mamalu", "First Name": "Papama", "Middle Name": "Casison", "Province": "LA UNION", "Sex": "Female"},
            {"_Tab": "(Report) DDE", "Last Name": "Shimih", "First Name": "Shannah", "Middle Name": "Shemeh", "Province": "LA UNION", "Sex": "Female"},
            {"_Tab": "(Report) DDE", "Last Name": "Macmac", "First Name": "Cynthia", "Middle Name": "Sharp", "Province": "LA UNION", "Sex": "Female"},
            {"_Tab": "(Report) DDE", "Last Name": "Orpilla", "First Name": "Pierro", "Middle Name": "Fatui", "Province": "LA UNION", "Sex": "Male"},
            {"_Tab": "(Report) DDE", "Last Name": "Shoyo", "First Name": "Hinata", "Middle Name": "Boke", "Province": "LA UNION", "Sex": "Male"},
            {"_Tab": "(Report) DDE", "Last Name": "Cortez", "First Name": "Drex", "Middle Name": "Picar", "Province": "PANGASINAN", "Sex": "Male"},
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1pwudsMaifipTest00001/edit",
        "spreadsheetId": "1pwudsMaifipTest00001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "12:00 UTC",
    }
    # 28-row Social Class sheet where Shoyo sits at the very bottom (Row 28) with Ind 100% + Column J='No' + Column K='9750.00'
    social_rows: list[dict[str, str]] = [
        {
            "_Tab": "Raw",
            "Date": "04/01/2026",
            "Last Name": f"Other{i:02d}",
            "First Name": "Client",
            "Middle Name": "X",
            "Social Classification": "Ind (100% Discount)",
            "Service Availed": "Drug Dependency Exam",
            "Price (Automated)": "1000.00",
            "Charge to MAIFIP?": "Yes",
            "Chargable to MAIFIP (Automated)": "1000.00",
        }
        for i in range(1, 21)
    ]
    social_rows.extend(
        [
            {"_Tab": "Raw", "Date": "04/10/2026", "Last Name": "Ambrocio", "First Name": "Geryme", "Middle Name": "Muyano", "Social Classification": "C2 (50% Discount)", "Service Availed": "Residential Program", "Price (Automated)": "106750.00", "Charge to MAIFIP?": "", "Chargable to MAIFIP (Automated)": "500.00"},
            {"_Tab": "Raw", "Date": "04/11/2026", "Last Name": "Mamalu", "First Name": "Papama", "Middle Name": "Casison", "Social Classification": "Ind (100% Discount)", "Service Availed": "Outpatient Program", "Price (Automated)": "5625.00", "Charge to MAIFIP?": "Yes", "Chargable to MAIFIP (Automated)": "5625.00"},
            {"_Tab": "Raw", "Date": "04/12/2026", "Last Name": "Macmac", "First Name": "Cynthia", "Middle Name": "Sharp", "Social Classification": "Ind (100% Discount)", "Service Availed": "Residential Program", "Price (Automated)": "106750.00", "Charge to MAIFIP?": "Yes", "Chargable to MAIFIP (Automated)": "106750.00"},
            {"_Tab": "Raw", "Date": "04/13/2026", "Last Name": "Shimih", "First Name": "Shannah", "Middle Name": "Shemeh", "Social Classification": "C3 (75% Discount)", "Service Availed": "Drug Dependency Exam", "Price (Automated)": "1000.00", "Charge to MAIFIP?": "No", "Chargable to MAIFIP (Automated)": "750.00"},
            {"_Tab": "Raw", "Date": "04/14/2026", "Last Name": "Orpilla", "First Name": "Pierro", "Middle Name": "Fatui", "Social Classification": "Ind (100% Discount)", "Service Availed": "Aftercare Program", "Price (Automated)": "9750.00", "Charge to MAIFIP?": "Yes", "Chargable to MAIFIP (Automated)": "9750.00"},
            {"_Tab": "Raw", "Date": "04/15/2026", "Last Name": "Cortez", "First Name": "Drex", "Middle Name": "Picar", "Social Classification": "A (Full Payee)", "Service Availed": "Outpatient Program", "Price (Automated)": "5625.00", "Charge to MAIFIP?": "No", "Chargable to MAIFIP (Automated)": ""},
            {"_Tab": "Raw", "Date": "04/16/2026", "Last Name": "Shoyo", "First Name": "Hinata", "Middle Name": "Boke", "Social Classification": "Ind (100% Discount)", "Service Availed": "Aftercare Program", "Price (Automated)": "9750.00", "Charge to MAIFIP?": "No", "Chargable to MAIFIP (Automated)": "9750.00"},
        ]
    )
    social_wb = {
        "mentionKey": "Social_Class",
        "workbookTitle": "Social Class",
        "tabsSummary": "Raw",
        "tabNames": ["Raw"],
        "rowCount": len(social_rows),
        "headers": [
            "_Tab", "Date", "Last Name", "First Name", "Middle Name",
            "Social Classification", "Service Availed", "Price (Automated)",
            "Charge to MAIFIP?", "Chargable to MAIFIP (Automated)",
        ],
        "rows": social_rows,
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1socialMaifipTest0001/edit",
        "spreadsheetId": "1socialMaifipTest0001",
        "connectionState": "Connected",
        "accessScope": "admin",
        "lastSyncedAt": "12:00 UTC",
    }

    svc = SheetService()
    svc.set_cached_workbooks([pwuds_wb, social_wb, _build_yakap_wb(access_scope="user")])

    q = "Provide a list of clients from La Union and check if there are eligible for MAIFIP"
    admin_prompt = svc.build_system_instruction(role="admin", query=q)

    # 1. Column 'Charge to MAIFIP?' preserves BOTH Yes and No values (never drops 'No' as empty!)
    assert "No=3" in admin_prompt
    # 2. Deterministic per-client MAIFIP roster accurately puts Shoyo & Shimih under 'No', never under 'Yes'
    assert "MAIFIP Eligibility Rule:" in admin_prompt
    assert "output ONLY the clients with 'Charge to MAIFIP?' = Yes and OMIT 'No'/Blank clients" in admin_prompt
    no_line = next(
        ln for ln in admin_prompt.splitlines() if "Clients with 'Charge to MAIFIP?' = No" in ln
    )
    yes_line = next(
        ln for ln in admin_prompt.splitlines() if "Clients with 'Charge to MAIFIP?' = Yes" in ln
    )
    assert "Shoyo, Hinata Boke" in no_line
    assert "Shimih, Shannah Shemeh" in no_line
    assert "Shoyo, Hinata Boke" not in yes_line
    assert "Mamalu, Papama Casison" in yes_line
    assert "Macmac, Cynthia Sharp" in yes_line
    assert "Orpilla, Pierro Fatui" in yes_line
    # 3. Unapproved ('No'/Blank) Column K formula amounts are excluded from approved MAIFIP Covered total
    assert "Unapproved ('No'/Blank) Formula Amount Excluded=₱11,000.00" in admin_prompt
    # 4. Python Cross-Workbook Double Filter strips 'No' rows (Shoyo & Shimih) from Social Class table and emits exact 3-client Yes-only intersection
    assert "[PYTHON CROSS-WORKBOOK DOUBLE FILTER (EXACT INTERSECTION)]:" in admin_prompt
    df_block = admin_prompt[
        admin_prompt.index("[PYTHON CROSS-WORKBOOK DOUBLE FILTER (EXACT INTERSECTION)]:") :
    ]
    df_block = df_block[: df_block.index("\n[")] if "\n[" in df_block else df_block
    assert "3 exact matching client(s) (2 excluded)" in df_block
    assert "Macmac, Cynthia Sharp" in df_block
    assert "Mamalu, Papama Casison" in df_block
    assert "Orpilla, Pierro Fatui" in df_block
    assert "Shoyo, Hinata Boke" not in df_block
    assert "Shimih, Shannah Shemeh" not in df_block

    soc_block = admin_prompt[admin_prompt.index("=== Workbook: Social Class"):]
    soc_block = soc_block[: soc_block.index("\n\n")] if "\n\n" in soc_block else soc_block
    assert "Mamalu" in soc_block and "Yes" in soc_block
    assert "Macmac" in soc_block
    assert "Orpilla" in soc_block
    assert "Shoyo" not in soc_block
    assert "Shimih" not in soc_block

    # Typo 'eligble' still triggers the exact double filter
    typo_prompt = svc.build_system_instruction(
        role="admin",
        query="Provide a list of clients from La Union and check if they are eligble for MAIFIP",
    )
    assert "3 exact matching client(s) (2 excluded)" in typo_prompt

    # Asking explicitly for 'not eligible' flips Filter 2 to 'No' (Shimih + Shoyo only)
    inelig_prompt = svc.build_system_instruction(
        role="admin",
        query="List clients from La Union who are not eligible for MAIFIP",
    )
    assert "2 exact matching client(s) (3 excluded)" in inelig_prompt
    assert "Shoyo, Hinata Boke (Charge to MAIFIP?: No)" in inelig_prompt
    assert "Shimih, Shannah Shemeh (Charge to MAIFIP?: No)" in inelig_prompt

    # 5. RBAC zero-leakage: 'user' role NEVER sees admin-scoped Social Class or bridged admin records
    user_prompt = svc.build_system_instruction(role="user", query=q)
    assert "Social Class" not in user_prompt
    assert "Charge to MAIFIP?" not in user_prompt
    assert "Unapproved ('No'/Blank)" not in user_prompt
