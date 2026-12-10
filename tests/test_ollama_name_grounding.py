"""TDD tests preventing local Ollama LLM name hallucinations via Python roster fast-path, grounding, and verification."""

from __future__ import annotations

from dataclasses import replace
import json
from typing import Any

from app import gemini_service
from app import ollama_provider
from app.config import settings
from app.fast_responder import try_direct_fast_answer
from app.ollama_grounding import (
    prepare_ollama_system_instruction,
    verify_ollama_grounded_names,
)
from app.security_guard import MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN
from app.sheets_service import SheetService, UserSheetAccessPolicy, sheet_service


def _build_large_residential_workbook(row_count: int = 24) -> dict[str, Any]:
    """Builds a >15-row Residential workbook where static prompt preview alone omits most names."""
    first_names = [
        "Alvin", "Bianca", "Carlo", "Dina", "Elena", "Faith",
        "Gabriel", "Hannah", "Ivan", "Joy", "Kevin", "Liza",
        "Marco", "Nina", "Oscar", "Paula", "Quentin", "Rosa",
        "Samuel", "Tessa", "Victor", "Wendy", "Xander", "Yolanda",
    ]
    last_names = [
        "Abad", "Bautista", "Castro", "Dizon", "Espiritu", "Flores",
        "Gomez", "Hernandez", "Ibarra", "Jimenez", "Kasilag", "Lopez",
        "Mendoza", "Navarro", "Ocampo", "Pascual", "Quintero", "Ramos",
        "Salazar", "Torres", "Umali", "Valdez", "Wagan", "Yabut",
    ]
    rows: list[dict[str, str]] = []
    for idx in range(row_count):
        fn = first_names[idx % len(first_names)]
        ln = last_names[idx % len(last_names)]
        sex = "Female" if idx % 2 == 1 else "Male"
        muni = "San Fernando" if idx >= 16 else "Bauang"
        rows.append(
            {
                "_Tab": "Residential",
                "Date Admitted": f"2026-03-{(idx % 28) + 1:02d}",
                "Patient Name": f"{fn} {ln}",
                "Sex": sex,
                "Municipality": muni,
                "Status": "Active",
            }
        )
    return {
        "id": "wb-form4-large",
        "mentionKey": "Form4_Res",
        "workbookTitle": "Form 4 v2 - Residential",
        "tabsSummary": "Residential",
        "tabNames": ["Residential"],
        "rowCount": len(rows),
        "headers": ["_Tab", "Date Admitted", "Patient Name", "Sex", "Municipality", "Status"],
        "rows": rows,
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1form4large001/edit",
        "spreadsheetId": "1form4large001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "12:00 UTC",
    }


def test_deterministic_roster_fast_path_lists_real_names_with_zero_llm_calls() -> None:
    """Admin roster & sex-filtered roster queries return exact Python names beyond the 5-8 preview rows."""
    svc = SheetService()
    wb = _build_large_residential_workbook(24)
    svc.set_cached_workbooks([wb])

    all_hit = try_direct_fast_answer(
        svc=svc,
        prompt="List all patients in @Form4_Res",
        role="admin",
    )
    assert all_hit is not None
    assert all_hit.source == "python_roster_lookup"
    assert "Alvin Abad" in all_hit.text
    assert "Yolanda Yabut" in all_hit.text  # Row 24 (beyond the 5-8 static preview!)
    assert "24" in all_hit.text

    female_hit = try_direct_fast_answer(
        svc=svc,
        prompt="Who are the female patients in @Form4_Res?",
        role="admin",
    )
    assert female_hit is not None
    assert female_hit.source == "python_roster_lookup"
    assert "Bianca Bautista" in female_hit.text
    assert "Wendy Valdez" in female_hit.text
    assert "Yolanda Yabut" in female_hit.text
    assert "Alvin Abad" not in female_hit.text
    assert "12" in female_hit.text

    tl_hit = try_direct_fast_answer(
        svc=svc,
        prompt="Sino ang mga pasyente sa @Form4_Res?",
        role="admin",
    )
    assert tl_hit is not None
    assert tl_hit.source == "python_roster_lookup"
    assert "Alvin Abad" in tl_hit.text
    assert "Yolanda Yabut" in tl_hit.text


def test_deterministic_roster_fast_path_enforces_non_admin_cap_and_redaction() -> None:
    """Non-admin roster caps at MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN and never leaks on Other-Info-Only."""
    svc = SheetService()
    wb = _build_large_residential_workbook(24)
    svc.set_cached_workbooks([wb])

    # 1. Non-admin with Names access -> capped strictly at MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN (15)
    named_policy = UserSheetAccessPolicy(
        role="staff",
        approval_status="approved",
        grants=(("wb-form4-large", True, True),),
    )
    staff_hit = try_direct_fast_answer(
        svc=svc,
        prompt="List patients in @Form4_Res",
        role="staff",
        access_policy=named_policy,
    )
    assert staff_hit is not None
    assert staff_hit.source == "python_roster_lookup"
    assert "Alvin Abad" in staff_hit.text
    # Row 24 must NOT appear because non-admin cap is 15
    assert "Yolanda Yabut" not in staff_hit.text
    assert str(MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN) in staff_hit.text
    assert "24" in staff_hit.text

    # 2. Non-admin with Other-Info-Only (_namesRedacted=True) -> zero names leaked!
    redacted_policy = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("wb-form4-large", False, True),),
    )
    agg_hit = try_direct_fast_answer(
        svc=svc,
        prompt="List patients in @Form4_Res",
        role="user",
        access_policy=redacted_policy,
    )
    assert agg_hit is not None
    assert "Alvin Abad" not in agg_hit.text
    assert "Bianca Bautista" not in agg_hit.text


def test_deterministic_person_lookup_fast_path_handles_found_and_not_found() -> None:
    """Direct person lookups return exact real row or deterministic 'not found' so local LLM never invents a bio."""
    svc = SheetService()
    wb = _build_large_residential_workbook(24)
    svc.set_cached_workbooks([wb])

    # Found beyond row 15
    found = try_direct_fast_answer(
        svc=svc,
        prompt="Find Wendy Valdez in @Form4_Res",
        role="admin",
    )
    assert found is not None
    assert found.source == "python_person_lookup"
    assert "Wendy Valdez" in found.text
    assert "San Fernando" in found.text

    # Not found -> must clearly report 0 matches without letting Ollama invent Juan Dela Cruz
    missing = try_direct_fast_answer(
        svc=svc,
        prompt="Find Juan Dela Cruz in @Form4_Res",
        role="admin",
    )
    assert missing is not None
    assert missing.source == "python_person_lookup"
    assert "No matching record" in missing.text or "No record" in missing.text
    assert "San Fernando" not in missing.text


def test_prepare_ollama_system_instruction_injects_filtered_rows_and_fits_ctx_budget() -> None:
    """Ollama prompt gets exact Python-filtered matching rows (rows 17-24) and stays within num_ctx budget."""
    svc = SheetService()
    wb = _build_large_residential_workbook(24)
    svc.set_cached_workbooks([wb])

    bloated_base = (
        "You are HAMAKA.\n\n"
        "[ABOUT HAMAKA & DOH-TRCLU OFFICIAL REFERENCE KNOWLEDGE BASE]:\n"
        + ("Filler institutional background sentence. " * 900)
        + "\n\n[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS]:\nTotal Active Rows: 24"
    )
    prepared = prepare_ollama_system_instruction(
        system_instruction=bloated_base,
        prompt="Show patients from San Fernando in @Form4_Res and summarize their status",
        role="admin",
        access_policy=None,
        active_workbook_keys=("form4_res",),
        svc=svc,
        num_ctx=4096,
        max_output_tokens=1024,
        recent_history=(),
    )
    assert "[EXACT PYTHON-VERIFIED MATCHING ROWS FOR LOCAL MODEL]" in prepared
    assert "Samuel Salazar" in prepared
    assert "Yolanda Yabut" in prepared
    assert "[STRICT VERBATIM-NAME GROUNDING — LOCAL MODEL]" in prepared
    # Must fit comfortably under 4096-token budget so Ollama never silently truncates rules
    assert len(prepared) <= 9500


def test_prepare_ollama_system_instruction_never_leaks_redacted_names() -> None:
    """When _namesRedacted is active, Ollama grounding block must inject ZERO patient/client names."""
    svc = SheetService()
    wb = _build_large_residential_workbook(24)
    svc.set_cached_workbooks([wb])

    redacted_policy = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("wb-form4-large", False, True),),
    )
    prepared = prepare_ollama_system_instruction(
        system_instruction="You are HAMAKA.\n[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS]:\nTotal Active Rows: 24",
        prompt="Summarize San Fernando patients in @Form4_Res",
        role="user",
        access_policy=redacted_policy,
        active_workbook_keys=("form4_res",),
        svc=svc,
        num_ctx=8192,
        max_output_tokens=1024,
        recent_history=(),
    )
    assert "Alvin Abad" not in prepared
    assert "Samuel Salazar" not in prepared
    assert "Yolanda Yabut" not in prepared
    assert "[STRICT VERBATIM-NAME GROUNDING — LOCAL MODEL]" in prepared


def test_verify_ollama_grounded_names_catches_fabricated_and_allows_real_names() -> None:
    """Catches fabricated list/table/field names while never falsely flagging real sheet or official names."""
    allowed_names = frozenset({"Alvin Abad", "Bianca Bautista", "Wendy Wagan"})
    allowed_text = (
        "Chief of Hospital III: Dr. Marvin F. Munar. "
        "Patients: Alvin Abad, Bianca Bautista, Wendy Wagan."
    )

    # 1. Hallucinated names in a bulleted roster -> flagged
    bad = verify_ollama_grounded_names(
        answer_text=(
            "Here are the active patients:\n"
            "1. **Juan Dela Cruz** (Male, Active)\n"
            "2. **Maria Santos** (Female, Active)\n"
            "3. **Alvin Abad** (Male, Active)\n"
        ),
        allowed_names=allowed_names,
        allowed_text=allowed_text,
        is_redacted_scope=False,
    )
    assert bad.passed is False
    assert "Juan Dela Cruz" in bad.unverified_names
    assert "Maria Santos" in bad.unverified_names
    assert "Alvin Abad" not in bad.unverified_names
    assert "Name Grounding Check" in bad.warning_footnote

    # 2. Only real verbatim names + real official name -> passed with no footnote
    good = verify_ollama_grounded_names(
        answer_text=(
            "Approved by Dr. Marvin F. Munar.\n"
            "- **Alvin Abad** — Male, Active\n"
            "- **Wendy Wagan** — Female, Active\n"
        ),
        allowed_names=allowed_names,
        allowed_text=allowed_text,
        is_redacted_scope=False,
    )
    assert good.passed is True
    assert good.unverified_names == ()
    assert good.warning_footnote == ""

    # 3. Non-person summary bullets (programs / locations / metrics) -> zero false positives
    summary = verify_ollama_grounded_names(
        answer_text=(
            "Summary:\n"
            "- **Medical Detoxification**: 4 active cases\n"
            "- **Residential Program**: 20 active cases\n"
            "- **San Fernando**: 8 patients\n"
        ),
        allowed_names=allowed_names,
        allowed_text=allowed_text,
        is_redacted_scope=False,
    )
    assert summary.passed is True
    assert summary.warning_footnote == ""

    # 4. Fabricated name in a markdown table column -> flagged
    table_bad = verify_ollama_grounded_names(
        answer_text=(
            "| Patient Name | Status |\n"
            "|---|---|\n"
            "| Alvin Abad | Active |\n"
            "| Roberto Cruz | Active |\n"
        ),
        allowed_names=allowed_names,
        allowed_text=allowed_text,
        is_redacted_scope=False,
    )
    assert table_bad.passed is False
    assert "Roberto Cruz" in table_bad.unverified_names
    assert "Alvin Abad" not in table_bad.unverified_names

    # 5. Redacted scope (Other-Info-Only) where local LLM fabricates names -> flagged
    redacted_bad = verify_ollama_grounded_names(
        answer_text="- **Juan Dela Cruz** (Active)\n",
        allowed_names=frozenset(),
        allowed_text="Total Active Rows: 24 (Aggregate-Only)",
        is_redacted_scope=True,
    )
    assert redacted_bad.passed is False
    assert "Juan Dela Cruz" in redacted_bad.unverified_names


def test_ollama_sse_stream_appends_name_grounding_warning_when_model_fabricates_names(
    monkeypatch,
) -> None:
    """End-to-end SSE test: if Ollama still fabricates names on a complex query, SSE appends grounding warning."""

    class HallucinatingResponse:
        status_code = 200

        def __enter__(self) -> HallucinatingResponse:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_lines(self):
            yield json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": (
                            "San Fernando active patients analysis:\n"
                            "1. **Juan Dela Cruz** — Active\n"
                            "2. **Pedro Reyes** — Active\n"
                        ),
                    },
                    "done": False,
                }
            )
            yield json.dumps({"message": {"role": "assistant", "content": ""}, "done": True})

    class HallucinatingClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> HallucinatingClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def stream(self, *_args: Any, **_kwargs: Any):
            return HallucinatingResponse()

    monkeypatch.setattr(ollama_provider.httpx, "Client", HallucinatingClient)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="",
            local_llm_base_url="http://localhost:11434",
            local_llm_model="gemma3:4b",
            local_llm_num_ctx=8192,
        ),
    )
    sheet_service.set_cached_workbooks([_build_large_residential_workbook(24)])

    frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Analyze the San Fernando patients in @Form4_Res and explain their clinical profile",
            role="admin",
            conversation_id="conv-ollama-hallucination-guard",
        )
    )
    events = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames
        if f.startswith("data: ")
    ]
    visible = "".join(e["content"] for e in events if e.get("type") == "text")
    assert "Name Grounding Check" in visible
    assert "Juan Dela Cruz" in visible
    assert events[-1]["type"] == "done"
    assert events[-1]["grounding_passed"] is False
