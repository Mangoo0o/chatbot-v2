"""TDD security & anti-oracle regression tests for Pending, Guest, and 0-Sheet (Knowledge-Only) accounts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app import gemini_service
from app.fast_responder import try_direct_fast_answer
from app.knowledge_service import VerifiedKnowledgeItem, knowledge_service
from app.sheets_service import SheetService, UserSheetAccessPolicy


def _build_live_sensitive_workbooks() -> list[dict[str, Any]]:
    return [
        {
            "id": "wb-form4",
            "mentionKey": "Form_4_Residential",
            "workbookTitle": "Form 4 - Residential",
            "tabsSummary": "Res",
            "tabNames": ["Res"],
            "rowCount": 2,
            "headers": [
                "Date Rendered",
                "Name",
                "SEX",
                "Phase",
                "(A) Medical",
                "(D) Psychological",
            ],
            "rows": [
                {
                    "Date Rendered": "02/24/26",
                    "Name": "Subala, Lucky Joseph Hernandez",
                    "SEX": "Male",
                    "Phase": "Senior Phase",
                    "(A) Medical": "1",
                    "(D) Psychological": "1",
                },
                {
                    "Date Rendered": "02/25/26",
                    "Name": "Ambrocio, Geryme Muyano Sr.",
                    "SEX": "Male",
                    "Phase": "Junior Phase",
                    "(A) Medical": "1",
                    "(D) Psychological": "",
                },
            ],
            "accessScope": "user",
            "connectionState": "Connected",
        },
        {
            "id": "wb-form3",
            "mentionKey": "Form_3_OPD_ACP",
            "workbookTitle": "Form 3 - OPD/ACP",
            "tabsSummary": "OPD",
            "tabNames": ["OPD"],
            "rowCount": 1,
            "headers": ["DATE RENDERED", "PROGRAM", "NAME", "OPD/ACP SERVICES"],
            "rows": [
                {
                    "DATE RENDERED": "03/05/2025",
                    "PROGRAM": "OPD",
                    "NAME": "Mamalu, Papama Casison",
                    "OPD/ACP SERVICES": "Structured Outpatient Modalities",
                },
            ],
            "accessScope": "user",
            "connectionState": "Connected",
        },
    ]


def _pending_policy() -> UserSheetAccessPolicy:
    return UserSheetAccessPolicy(
        role="user",
        approval_status="pending",
        is_guest=False,
        grants=(),
    )


def _guest_policy() -> UserSheetAccessPolicy:
    return UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        is_guest=True,
        grants=(),
    )


def _approved_zero_sheets_policy() -> UserSheetAccessPolicy:
    return UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        is_guest=False,
        grants=(),
    )


def test_pending_and_guest_block_named_patient_service_queries_with_zero_oracle() -> None:
    """Exact screenshot regression: Pending/Guest/0-Sheet must deterministically refuse patient queries with byte-for-byte anti-oracle equality."""
    svc = SheetService()
    svc.set_cached_workbooks(_build_live_sensitive_workbooks())

    real_prompt = "Check the services given to Subala, Lucky Joseph during his stay in the Residential Program."
    fake_prompt = "Check the services given to Zylvester, Fake Nonexistent during his stay in the Residential Program."

    for policy in (_pending_policy(), _guest_policy(), _approved_zero_sheets_policy()):
        ans_real = try_direct_fast_answer(
            svc=svc,
            prompt=real_prompt,
            role="user",
            access_policy=policy,
        )
        ans_fake = try_direct_fast_answer(
            svc=svc,
            prompt=fake_prompt,
            role="user",
            access_policy=policy,
        )
        assert ans_real is not None, f"Expected deterministic block for policy={policy}"
        assert ans_fake is not None, f"Expected deterministic block for policy={policy}"
        assert ans_real.source == "access_adapted_knowledge_only"
        assert ans_fake.source == "access_adapted_knowledge_only"
        # Anti-oracle: real patient vs fake name must return the EXACT same response text!
        assert ans_real.text == ans_fake.text
        # Must NEVER contain fabricated services, patient names, or [Hidden for Privacy] oracle markers
        assert "Subala" not in ans_real.text
        assert "Joseph" not in ans_real.text
        assert "[Hidden for Privacy]" not in ans_real.text
        assert "drug testing" not in ans_real.text.lower()
        assert "individual coaching" not in ans_real.text.lower()
        assert "Knowledge-Only" in ans_real.text


def test_knowledge_only_output_redaction_regex_disabled_to_prevent_existence_oracle() -> None:
    """Knowledge-Only accounts receive 0 sheet data and must NOT run live-sheet name scrubbing (prevents existence oracle)."""
    svc = SheetService()
    svc.set_cached_workbooks(_build_live_sensitive_workbooks())

    assert svc.get_output_redaction_regex("user", access_policy=_pending_policy()) is None
    assert svc.get_output_redaction_regex("user", access_policy=_guest_policy()) is None
    assert svc.get_output_redaction_regex("user", access_policy=_approved_zero_sheets_policy()) is None

    # Contrast: an approved user with Other-Info-Only access on Form 4 STILL gets the redaction regex
    other_only_policy = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        is_guest=False,
        grants=(("wb-form4", False, True),),
    )
    redaction_re = svc.get_output_redaction_regex("user", access_policy=other_only_policy)
    assert redaction_re is not None
    assert redaction_re.search("Subala, Lucky Joseph Hernandez") is not None


def test_pending_and_guest_block_all_live_census_roster_and_person_queries() -> None:
    """Live census counts, rosters, person lookups, tables, and inventory queries are deterministically blocked on Pending/Guest."""
    svc = SheetService()
    svc.set_cached_workbooks(_build_live_sensitive_workbooks())

    blocked_prompts = [
        "How many patients are in the Residential Program?",
        "List all male clients",
        "/table Provide a list of dates and the services given to papam",
        "Check expiring medicines in the pharmacy",
        "Show 2025 admissions",
        "Is Papama Mamalu admitted?",
        "Find Subala, Lucky Joseph",
        "Anong services ang naibigay kay papam?",
        "Who are the active patients right now?",
    ]
    for policy in (_pending_policy(), _guest_policy()):
        for q in blocked_prompts:
            ans = try_direct_fast_answer(
                svc=svc,
                prompt=q,
                role="user",
                access_policy=policy,
            )
            assert ans is not None, f"Should be blocked for Knowledge-Only: {q!r}"
            assert ans.source in {
                "access_adapted_knowledge_only",
                "access_denied_sheet",
                "security_bulk_export_blocked",
            }, f"Unexpected source {ans.source!r} for {q!r}"
            assert "Subala" not in ans.text
            assert "Mamalu" not in ans.text
            assert "[Hidden for Privacy]" not in ans.text


def test_pending_and_guest_still_allow_official_reference_files_pricelist_and_policies() -> None:
    """Official DOH-TRCLU reference queries (pricelist, Citizen's Charter, program info, MAIFIP, terminologies) remain allowed."""
    svc = SheetService()
    svc.set_cached_workbooks(_build_live_sensitive_workbooks())

    allowed_reference_prompts = [
        "How much is the Drug Dependency Examination (DDE) fee?",
        "Show the 2026 pricelist table",
        "Give me the table of the price list",
        "What are the admission requirements for the Residential Program?",
        "Explain the 7 official discharge classifications",
        "What are the MAIFIP and social classification discount tiers?",
        "What services does the Residential Program offer?",
        "What is the difference between Patients and Clients in TRC?",
        "What are the 14 institutional databases used for?",
        "What is HAMAKA?",
    ]
    for policy in (_pending_policy(), _guest_policy()):
        for q in allowed_reference_prompts:
            ans = try_direct_fast_answer(
                svc=svc,
                prompt=q,
                role="user",
                access_policy=policy,
            )
            if ans is not None:
                assert ans.source not in {
                    "access_adapted_knowledge_only",
                    "access_denied_sheet",
                }, f"Official reference query was wrongly blocked: {q!r} -> {ans.text!r}"


def test_pending_and_guest_prompt_excludes_custom_admin_rules_and_keeps_official_references() -> None:
    """Pending/Guest system prompt must include official DOH-TRCLU manuals/pricelist and exclude custom Admin-saved DB rules."""
    svc = SheetService()
    svc.set_cached_workbooks(_build_live_sensitive_workbooks())
    prev_kb = knowledge_service.get_cached_entries()
    try:
        knowledge_service.set_cached_entries(
            (
                VerifiedKnowledgeItem(
                    id="custom-db-rule-1",
                    title="Internal Custom Correction About Subala",
                    entry_type="correction",
                    question_pattern="residential services fee pricelist",
                    wrong_answer="",
                    verified_answer="INTERNAL_CUSTOM_RULE_SECRET_TOKEN_9911",
                    workbook_scope="",
                    access_scope="user",
                    is_pinned=True,
                    is_active=True,
                    expires_at=None,
                    created_at=datetime.now(timezone.utc),
                ),
            )
        )
        for policy in (_pending_policy(), _guest_policy()):
            res = svc.build_system_instruction_with_metadata(
                role="user",
                query="How much is the Drug Dependency Examination (DDE) fee in the 2026 pricelist?",
                access_policy=policy,
            )
            assert "INTERNAL_CUSTOM_RULE_SECRET_TOKEN_9911" not in res.prompt
            assert "1,000" in res.prompt or "PRICELIST" in res.prompt.upper()
            assert "Subala" not in res.prompt
            assert "Ambrocio" not in res.prompt
    finally:
        knowledge_service.set_cached_entries(prev_kb)


def test_pending_sse_stream_blocks_patient_probe_without_calling_llm(monkeypatch) -> None:
    """End-to-end SSE stream for Pending user asking about a patient must never call Gemini/Ollama and never emit [Hidden for Privacy]."""
    svc = SheetService()
    svc.set_cached_workbooks(_build_live_sensitive_workbooks())
    monkeypatch.setattr(gemini_service, "sheet_service", svc)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        gemini_service.settings.__class__(
            **{
                **gemini_service.settings.__dict__,
                "gemini_api_key": "fake-live-key-for-fastpath-test",
            }
        ),
    )

    llm_called = False

    def _forbid_llm(*_args: Any, **_kwargs: Any):
        nonlocal llm_called
        llm_called = True
        raise AssertionError("LLM must NOT be called for Knowledge-Only patient probe!")

    monkeypatch.setattr(gemini_service, "_run_gemini_with_failover", _forbid_llm)
    monkeypatch.setattr(gemini_service, "_run_ollama_stream", _forbid_llm)

    ctx = gemini_service.ChatStreamRequestContext(
        prompt="Check the services given to Subala, Lucky Joseph during his stay in the Residential Program.",
        role="user",
        conversation_id="conv-pending-test",
        access_policy=_pending_policy(),
    )
    events = list(gemini_service.generate_chat_sse_stream(ctx))
    joined = "".join(events)

    assert llm_called is False
    assert "[Hidden for Privacy]" not in joined
    assert "Subala" not in joined
    assert "Knowledge-Only" in joined
