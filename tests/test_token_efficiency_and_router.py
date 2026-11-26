"""Regression tests for token efficiency, intent-scoped scanning, workbook indexing, RAG gating, non-blocking sync, and adaptive thinking."""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace
from typing import Any

from app import gemini_service
from app.config import settings
from app.hamaka_knowledge import (
    HAMAKA_CORE_BRIEF,
    HAMAKA_PROJECT_KNOWLEDGE,
    CorpusSection,
    build_hamaka_knowledge_context,
    select_relevant_knowledge_slices,
)
from app.knowledge_service import KnowledgeService, VerifiedKnowledgeItem
from app.query_router import (
    SheetQueryIntent,
    is_simple_fast_thinking_query,
)
from app.semantic_rag import (
    clear_semantic_caches,
    rank_corpus_sections_semantically,
)
from app.sheets_service import SheetService


def _build_realistic_form4_workbook(row_count: int = 90) -> dict[str, Any]:
    headers = [
        "Date Rendered",
        "Time of Duty",
        "Name",
        "SEX",
        "Date Admitted",
        "Dorm Stay",
        "Location",
        "Phase",
        "Province",
        "(A) Medical",
        "(C) Dental",
        "(D) Psychological",
        "(E) Social",
        "(G) Spiritual and Religious",
        "(H) Sports and Recreation",
        "(I) Residential & House Care",
        "(N) Educational Opportunities",
        "Remarks",
        "Internal Notes",
        "Access Role",
    ]
    rows: list[dict[str, str]] = []
    for i in range(1, row_count + 1):
        patient_num = (i % 20) + 1
        # Make Patient_01 disappear after January with no psychosocial services so dropout risk triggers
        month = 1 if patient_num == 1 else (((i - 1) % 6) + 1)
        day = ((i - 1) % 25) + 1
        is_male = i % 3 != 0
        rows.append(
            {
                "Date Rendered": f"2025-{month:02d}-{day:02d}",
                "Time of Duty": "7:00 AM - 7:00 PM" if i % 2 == 0 else "7:00 PM - 7:00 AM",
                "Name": f"Patient_{patient_num:02d}",
                "SEX": "Male" if is_male else "Female",
                "Date Admitted": "2024-05-01" if i % 5 == 0 else "2025-01-10",
                "Dorm Stay": f"{(i % 12) + 1}M 2D",
                "Location": "Male Dormitory" if is_male else "Female Dormitory",
                "Phase": "Senior Phase" if i % 4 != 0 else "IPA",
                "Province": "La Union" if i % 2 == 0 else "Pangasinan",
                "(A) Medical": "1",
                "(C) Dental": "1" if i % 10 == 0 else "",
                "(D) Psychological": "" if patient_num == 1 else ("1" if i % 2 == 0 else ""),
                "(E) Social": "1" if i % 3 == 0 else "",
                "(G) Spiritual and Religious": "1" if i % 2 == 0 else "",
                "(H) Sports and Recreation": "1",
                "(I) Residential & House Care": "1",
                "(N) Educational Opportunities": "1" if i % 6 == 0 else "",
                "Remarks": (
                    "RARE_TRANSFER_NOTE_77"
                    if i == 77
                    else "Routine care with normal side progress"
                ),
                "Internal Notes": f"ADMIN_SECRET_NOTE_{i}",
                "Access Role": "admin" if i > row_count - 5 else "user",
            }
        )
    return {
        "mentionKey": "Form_4_Residential",
        "workbookTitle": "Form 4 - Residential",
        "tabsSummary": "Sheet1",
        "tabNames": ["Sheet1"],
        "rowCount": len(rows),
        "headers": headers,
        "rows": rows,
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1effForm4Test000000001/edit",
        "spreadsheetId": "1effForm4Test000000001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "12:00 UTC",
    }


def test_modular_knowledge_slicing_cuts_tokens_on_greetings_and_policy_queries() -> None:
    """Verifies HAMAKA_PROJECT_KNOWLEDGE is sliced by topic while preserving empty-query full compatibility."""
    assert build_hamaka_knowledge_context("") == HAMAKA_PROJECT_KNOWLEDGE

    greeting_slice = select_relevant_knowledge_slices("Hello, how are you?")
    assert greeting_slice == HAMAKA_CORE_BRIEF
    assert "Ilocano" in greeting_slice
    assert "Patients" in greeting_slice and "Clients" in greeting_slice
    assert len(greeting_slice) < 600

    fee_slice = select_relevant_knowledge_slices("How much is the drug test fee?")
    assert "Drug Test: ₱250.00" in fee_slice
    assert "CROSS-WORKSHEET RELATIONAL ARCHITECTURE" not in fee_slice
    assert "CY 2026 OPCR INDICATORS METADATA" not in fee_slice
    assert len(fee_slice) < len(HAMAKA_PROJECT_KNOWLEDGE) // 4

    svc = SheetService()
    svc.set_cached_workbooks([_build_realistic_form4_workbook()])

    greeting_prompt = svc.build_system_instruction(role="user", query="Hello, how are you?")
    assert "does not require reading spreadsheet rows" in greeting_prompt
    assert len(greeting_prompt) < 3_500

    # General medical query with words ('normal', 'side') present in sheet Remarks must NOT trigger sheet loading
    medical_prompt = svc.build_system_instruction(
        role="user", query="What are the normal side effects of melatonin?"
    )
    assert "does not require reading spreadsheet rows" in medical_prompt
    assert "[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS" not in medical_prompt
    assert len(medical_prompt) < 3_800


def test_intent_scoped_analytics_skips_unasked_ml_rows_and_manuals_while_preserving_rbac() -> None:
    """Verifies simple count queries stay ultra-compact, ML runs on demand, lookups prune columns, and RBAC holds."""
    svc = SheetService()
    svc.set_cached_workbooks([_build_realistic_form4_workbook(90)])

    # 1. Simple count with @mention: compact static prefix, 0 raw rows, no unasked ML engines
    count_prompt = svc.build_system_instruction(
        role="admin", query="@Form_4_Residential how many male patients?"
    )
    assert "[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS" in count_prompt
    assert "Official Directory Match: Database #6" in count_prompt
    assert "Total Rows by Sex:" in count_prompt
    assert "Unique Clients by Sex:" in count_prompt
    assert "Shown Rows: 0 (aggregate query" in count_prompt
    assert "[ML Time-Series Forecast" not in count_prompt
    assert "[ML Disengagement & Dropout Early-Warning Risk" not in count_prompt
    assert "[ML Anomaly, Outlier & KMG Data-Quality Audit" not in count_prompt
    assert "[ML Multivariate Statistical Drivers" not in count_prompt
    assert "[Per-Client Consolidated Dossiers" not in count_prompt
    assert "[ABOUT HAMAKA & DOH-TRCLU OFFICIAL REFERENCE KNOWLEDGE BASE]" not in count_prompt
    assert len(count_prompt) < 5_000

    # 2. Unscoped count without @mention: does NOT attach 37KB reference manual
    unscoped_prompt = svc.build_system_instruction(
        role="admin", query="How many total records are in Form 4?"
    )
    assert "[ABOUT HAMAKA & DOH-TRCLU OFFICIAL REFERENCE KNOWLEDGE BASE]" not in unscoped_prompt
    assert "Shown Rows: 0 (aggregate query" in unscoped_prompt
    assert len(unscoped_prompt) < 5_000

    # 3. Byte-for-byte identical static prefix across different turns on the same workbook (Gemini implicit cache!)
    lookup_prompt = svc.build_system_instruction(
        role="admin", query="Who has RARE_TRANSFER_NOTE_77 in @Form_4_Residential?"
    )
    dyn_marker = "[LIVE GOOGLE SHEETS CONTEXT]:"
    assert count_prompt[: count_prompt.index(dyn_marker)] == lookup_prompt[: lookup_prompt.index(dyn_marker)]
    assert "RARE_TRANSFER_NOTE_77" in lookup_prompt
    assert "Shown Rows: 1" in lookup_prompt
    # Column pruning keeps <= 12 columns in the lookup row table
    cols_line = next(
        ln for ln in lookup_prompt.splitlines() if ln.startswith("Columns: ")
    )
    assert len(cols_line.removeprefix("Columns: ").split(" | ")) <= 12

    # 4. On-demand ML modules activate ONLY when asked
    forecast_prompt = svc.build_system_instruction(
        role="admin",
        query="Forecast bed openings and check dropout risk in @Form_4_Residential",
    )
    assert "[ML Time-Series Forecast" in forecast_prompt
    assert "[ML Cohort Graduation & Bed-Opening Projection" in forecast_prompt
    assert "[ML Disengagement & Dropout Early-Warning Risk" in forecast_prompt
    # Unasked Cramér's V & Anomaly Audit remain omitted
    assert "[ML Multivariate Statistical Drivers" not in forecast_prompt
    assert "[ML Anomaly, Outlier & KMG Data-Quality Audit" not in forecast_prompt

    # 5. Strict RBAC in prebuilt WorkbookSearchIndex: admin secret never indexed or leaked for user
    user_probe = svc.build_system_instruction(
        role="user", query="ADMIN_SECRET_NOTE_88"
    )
    assert "ADMIN_SECRET_NOTE_88" not in user_probe
    assert "does not require reading spreadsheet rows" in user_probe
    user_find_probe = svc.build_system_instruction(
        role="user", query="Find ADMIN_SECRET_NOTE_88"
    )
    assert "ADMIN_SECRET_NOTE_88" not in user_find_probe


def test_dense_embedding_gating_skips_network_calls_on_decisive_local_hits(
    monkeypatch,
) -> None:
    """Verifies decisive BM25F/lexical hits skip unnecessary gemini-embedding-001 HTTP round-trips."""
    import app.semantic_rag as srag

    clear_semantic_caches()
    embed_calls = {"count": 0}

    class CountingEmbedClient:
        class models:
            @staticmethod
            def embed_content(model: str, contents: Any) -> Any:
                embed_calls["count"] += 1
                if isinstance(contents, list):
                    return SimpleNamespace(
                        embeddings=[SimpleNamespace(values=[0.8, 0.2]) for _ in contents]
                    )
                return SimpleNamespace(
                    embeddings=[SimpleNamespace(values=[0.8, 0.2])]
                )

    monkeypatch.setattr(srag, "_get_genai_client", lambda: CountingEmbedClient())
    corpus = (
        CorpusSection(
            id="fee_1",
            source="UPDATED-PRICELIST-2026-2-NEW.pdf",
            title="2026 Updated Pricelist Drug Test Fee",
            keywords="pricelist drug test fee 250",
            content="Drug Test fee is 250.00 pesos under the 2026 Updated Pricelist.",
        ),
        CorpusSection(
            id="wh_1",
            source="Manual.pdf",
            title="Warehouse Inventory Control",
            keywords="warehouse supplies",
            content="Receiving stocks at the warehouse.",
        ),
    )

    # Strong lexical/BM25F match -> 0 dense embedding HTTP calls
    decisive = rank_corpus_sections_semantically(
        query="2026 Updated Pricelist Drug Test Fee",
        corpus=corpus,
        lexical_scores=[48, 0],
    )
    assert decisive and decisive[0][2].id == "fee_1"
    assert embed_calls["count"] == 0

    # Ambiguous low-lexical paraphrase -> activates dense embedding fallback cleanly
    ambiguous = rank_corpus_sections_semantically(
        query="specimen screening payment",
        corpus=corpus,
        lexical_scores=[0, 0],
        min_combined_score=2.0,
    )
    assert embed_calls["count"] >= 1
    assert isinstance(ambiguous, list)

    # KnowledgeService also skips dense embedding calls on strong exact matches
    embed_calls["count"] = 0
    ks = KnowledgeService()
    ks.set_cached_entries(
        [
            VerifiedKnowledgeItem(
                id="k-exact",
                title="Drug Test Official Fee",
                entry_type="fact",
                question_pattern="how much is drug test fee",
                wrong_answer="",
                verified_answer="Drug test is ₱250.00.",
                workbook_scope="",
                access_scope="user",
                is_pinned=False,
                is_active=True,
            )
        ]
    )
    matches = ks.retrieve_dynamic_matches("how much is drug test fee", role="user")
    assert len(matches) == 1
    assert embed_calls["count"] == 0
    clear_semantic_caches()


def test_adaptive_thinking_and_fence_aware_chart_streaming(monkeypatch) -> None:
    """Verifies simple counts use low thinking, complex/verify keep medium/high, and charts stream takeaways progressively."""
    assert is_simple_fast_thinking_query("Hello!") is True
    assert is_simple_fast_thinking_query("@Form_4_Residential how many male patients?") is True
    assert is_simple_fast_thinking_query("Summarize active OPD records") is False
    assert is_simple_fast_thinking_query("Reconcile all sheets across databases") is False
    assert is_simple_fast_thinking_query("Hello!", verify_mode=True) is False
    assert is_simple_fast_thinking_query("Hello!", implicit_flagged=True) is False

    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-key-adaptive"),
    )
    captured_kwargs: list[dict[str, Any]] = []

    class FakeInteractions:
        def create(self, **kwargs: Any):
            captured_kwargs.append(kwargs)
            yield SimpleNamespace(
                event_type="content.delta",
                delta=SimpleNamespace(type="text", text="```chart\n"),
            )
            yield SimpleNamespace(
                event_type="content.delta",
                delta=SimpleNamespace(type="text", text='{"title":"Sex","data":[]}\n```'),
            )
            yield SimpleNamespace(
                event_type="content.delta",
                delta=SimpleNamespace(type="text", text="\n- First bullet."),
            )
            yield SimpleNamespace(
                event_type="content.delta",
                delta=SimpleNamespace(type="text", text="\n- Second bullet."),
            )

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.interactions = FakeInteractions()

    gemini_service._CLIENT_CACHE.clear()
    gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

    # 1. Simple count caps gemini-3.8-flash thinking to 'low'
    list(
        gemini_service.generate_chat_sse_stream(
            prompt="How many male patients?",
            role="admin",
            conversation_id="conv-simple",
            model_name="gemini-3.8-flash",
        )
    )
    assert captured_kwargs[-1]["generation_config"]["thinking_level"] == "low"

    # 2. Chart stream emits chart fence immediately once closed, then streams takeaway bullets incrementally
    frames = [
        json.loads(f.removeprefix("data: ").strip())
        for f in gemini_service.generate_chat_sse_stream(
            prompt="make a bar chart comparing male and female services",
            role="admin",
            conversation_id="conv-chart",
            model_name="gemini-3.8-flash",
        )
        if f.startswith("data: ")
    ]
    text_chunks = [e["content"] for e in frames if e.get("type") == "text"]
    assert len(text_chunks) == 3
    assert text_chunks[0].startswith("```chart") and text_chunks[0].endswith("```")
    assert text_chunks[1] == "\n- First bullet."
    assert text_chunks[2] == "\n- Second bullet."


def test_sheet_query_intent_flags() -> None:
    """Verifies SheetQueryIntent enables only requested modules."""
    simple = SheetQueryIntent.from_query("@Form_4_Residential how many male patients?")
    assert simple.wants_forecast is False
    assert simple.wants_risk is False
    assert simple.wants_anomalies is False
    assert simple.wants_correlations is False
    assert simple.wants_raw_rows is False

    audit = SheetQueryIntent.from_query("find anomalies, outliers, and correlation drivers")
    assert audit.wants_anomalies is True
    assert audit.wants_correlations is True
    assert audit.wants_forecast is False


def test_mentioned_sheet_uses_non_blocking_background_refresh(monkeypatch) -> None:
    """Verifies stale @Sheet mentions trigger non-blocking background refresh unless admin force_sync is set."""
    from app.routes import chat_routes

    sync_calls: list[Any] = []
    bg_calls: list[set[str]] = []

    monkeypatch.setattr(
        chat_routes,
        "refresh_sheet_links_from_google",
        lambda db, target_keys=None: sync_calls.append(target_keys) or [],
    )
    monkeypatch.setattr(
        chat_routes,
        "_schedule_background_sheet_refresh",
        lambda db_bind, target_keys: bg_calls.append(set(target_keys)),
    )
    monkeypatch.setattr(chat_routes.sheet_service, "get_cached_workbook_count", lambda: 1)
    monkeypatch.setattr(chat_routes.sheet_service, "cache_age_seconds", lambda: 120.0)
    monkeypatch.setattr(
        chat_routes.sheet_service,
        "get_workbook_metadata_for_role",
        lambda role: [("Form_4_Residential", "Form 4 - Residential")],
    )
    monkeypatch.setattr(chat_routes.knowledge_service, "is_hydrated", lambda: True)
    monkeypatch.setattr(chat_routes.ml_feedback_service, "is_hydrated", lambda: True)

    fake_db = SimpleNamespace(get_bind=lambda: object())

    # 1. Normal @Sheet turn -> ZERO synchronous blocking sync; triggers background refresh instead
    mentioned = chat_routes._prepare_chat_caches_and_sheets(
        db=fake_db,
        message="How many male patients in @Form_4_Residential?",
        context_tabs=[],
        effective_role="admin",
        is_admin_force_sync=False,
    )
    assert mentioned == {"Form_4_Residential"}
    assert sync_calls == []
    assert bg_calls == [{"Form_4_Residential"}]

    # 2. Admin force_sync / verify_mode -> runs synchronous refresh immediately
    chat_routes._prepare_chat_caches_and_sheets(
        db=fake_db,
        message="Double check @Form_4_Residential",
        context_tabs=[],
        effective_role="admin",
        is_admin_force_sync=True,
    )
    assert sync_calls == [{"Form_4_Residential"}]


def test_review_hardening_patient_filter_status_columns_multi_wb_level2_rbac_and_split_fence(
    monkeypatch,
) -> None:
    """Covers review regressions: Name/STATUS/plural column filters, 2-wb col-18 lookup, Level-2 RBAC, explicit thinking, split fence, and populate_existing."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.database import Base
    from app.models import SheetLink
    from app.routes.admin_routes import sync_memory_cache_from_db

    svc = SheetService()
    form4 = _build_realistic_form4_workbook(90)
    yakap_rows = [
        {"DATE": "2026-03-01", "NAME": f"Client_{i}", "STATUS": "FOR ENLISTMENT" if i % 2 == 0 else "NEWLY ENLISTED TO TRC", "Remarks": "Routine"}
        for i in range(1, 25)
    ]
    yakap = {
        "mentionKey": "Form_2_Yakap",
        "workbookTitle": "Form 2 - Yakap",
        "tabsSummary": "Raw Sheet",
        "tabNames": ["Raw Sheet"],
        "rowCount": len(yakap_rows),
        "headers": ["DATE", "NAME", "STATUS", "Remarks"],
        "rows": yakap_rows,
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1yakapReviewTest00001/edit",
        "spreadsheetId": "1yakapReviewTest00001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "12:00 UTC",
    }
    svc.set_cached_workbooks([form4, yakap])

    # 1. Name value filter works even on aggregate "How many records for Patient_05"
    p_name = svc.build_system_instruction(
        role="admin", query="How many records for Patient_05 in @Form_4_Residential?"
    )
    assert "Patient_05" in p_name
    assert "Filter `Name == 'Patient_05'`" in p_name

    # 2. STATUS and plural 'provinces' match columns cleanly
    p_status = svc.build_system_instruction(
        role="admin", query="How many clients by STATUS in @Form_2_Yakap?"
    )
    assert "FOR ENLISTMENT" in p_status
    p_prov = svc.build_system_instruction(
        role="admin", query="How many patients across provinces in @Form_4_Residential?"
    )
    assert "Column 'Province'" in p_prov

    # 3. 2-workbook lookup preserves column 18 ('Remarks') containing RARE_TRANSFER_NOTE_77
    p_multi = svc.build_system_instruction(
        role="admin", query="Compare all sheets for RARE_TRANSFER_NOTE_77"
    )
    assert "RARE_TRANSFER_NOTE_77" in p_multi

    # 4. Level-2 Staff_Notes tab & column stripped for 'user', visible for 'staff'
    l2_wb = {
        "mentionKey": "Clinical_Ward",
        "workbookTitle": "Clinical Ward",
        "tabsSummary": "General, Staff_Notes",
        "tabNames": ["General", "Staff_Notes"],
        "rowCount": 2,
        "headers": ["_Tab", "Name", "Status", "Staff_Notes"],
        "rows": [
            {"_Tab": "General", "Name": "User Patient", "Status": "Active", "Staff_Notes": "L2_COL_SECRET"},
            {"_Tab": "Staff_Notes", "Name": "L2_TAB_SECRET", "Status": "Active", "Staff_Notes": "L2_ONLY"},
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1l2WardTest0000000001/edit",
        "spreadsheetId": "1l2WardTest0000000001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "12:00 UTC",
    }
    svc.set_cached_workbooks([l2_wb])
    u_wbs = svc.get_workbooks_for_role("user")
    assert u_wbs[0]["tabNames"] == ["General"]
    assert "Staff_Notes" not in u_wbs[0]["headers"]
    u_p = svc.build_system_instruction(role="user", query="summarize @Clinical_Ward")
    assert "L2_COL_SECRET" not in u_p and "L2_TAB_SECRET" not in u_p
    s_p = svc.build_system_instruction(role="staff", query="summarize @Clinical_Ward")
    assert "L2_COL_SECRET" in s_p and "L2_TAB_SECRET" in s_p

    # 5. Explicit thinking_level='high' honored on short clinical queries + split ``` opening fence buffered atomically
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-key-split"),
    )
    captured: list[dict[str, Any]] = []

    class SplitFenceInteractions:
        def create(self, **kwargs: Any):
            captured.append(kwargs)
            yield SimpleNamespace(event_type="content.delta", delta=SimpleNamespace(type="text", text="``"))
            yield SimpleNamespace(event_type="content.delta", delta=SimpleNamespace(type="text", text='`chart\n{"title":"X"}\n```'))
            yield SimpleNamespace(event_type="content.delta", delta=SimpleNamespace(type="text", text="\nDone."))

    class SplitClient:
        def __init__(self, api_key: str) -> None:
            self.interactions = SplitFenceInteractions()

    gemini_service._CLIENT_CACHE.clear()
    gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", SplitClient)

    frames = [
        json.loads(f.removeprefix("data: ").strip())
        for f in gemini_service.generate_chat_sse_stream(
            gemini_service.ChatStreamRequestContext(
                prompt="Explain opioid withdrawal",
                role="admin",
                conversation_id="conv-split",
                model_name="gemini-3.8-flash",
                thinking_level="high",
            )
        )
        if f.startswith("data: ")
    ]
    assert captured[-1]["generation_config"]["thinking_level"] == "high"
    texts = [e["content"] for e in frames if e.get("type") == "text"]
    assert texts == ['```chart\n{"title":"X"}\n```', "\nDone."]

    # 6. sync_memory_cache_from_db uses populate_existing() so concurrent access_scope restriction never reverts
    from app.sheets_service import sheet_service as global_sheet_service

    prev_global_wbs = global_sheet_service.get_cached_workbooks()
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    try:
        Base.metadata.create_all(bind=eng)
        Sess = sessionmaker(bind=eng)
        with Sess() as s1:
            s1.add(
                SheetLink(
                    workbook_title="ScopeTest",
                    mention_key="ScopeTest",
                    shared_url="https://docs.google.com/spreadsheets/d/1scopeRaceTest0000001/edit",
                    spreadsheet_id="1scopeRaceTest0000001",
                    access_scope="user",
                )
            )
            s1.commit()
        with Sess() as stale_sess:
            _ = stale_sess.query(SheetLink).all()  # warm identity map with access_scope='user'
            with Sess() as admin_sess:
                row = admin_sess.query(SheetLink).first()
                row.access_scope = "admin"
                admin_sess.commit()
            refreshed = sync_memory_cache_from_db(stale_sess)
            assert refreshed[0]["accessScope"] == "admin"
    finally:
        global_sheet_service.set_cached_workbooks(prev_global_wbs)
        eng.dispose()


