"""TDD regression tests for per-person service retrieval, wide-sheet formatting, and name grounding."""

from __future__ import annotations

from typing import Any

from app.ollama_grounding import (
    prepare_ollama_system_instruction,
    verify_ollama_grounded_names,
)
from app.ollama_tools import execute_ollama_tool
from app.sheets_service import SheetService, UserSheetAccessPolicy


def _build_realistic_form4_with_subala(extra_patients: int = 40) -> dict[str, Any]:
    """Builds a realistic Form 4 - Residential workbook (>35 unique patients, OPCR services A-P)."""
    headers = [
        "Date Rendered",
        "Time of Duty",
        "Name",
        "SEX",
        "Date Admitted",
        "Dorm Stay (DO NOT ENCODE HERE)",
        "Expected Graduation Day",
        "Location",
        "Phase",
        "(A) Medical",
        "(B) Nursing",
        "(C) Dental",
        "(D) Psychological",
        "(E) Social",
        "(G) Spiritual and Religious",
        "(H) Sports and Recreation",
        "(I) Residential & House Care",
        "(N) Educational Opportunities",
        "(P) Others",
        "All Services Availed",
        "Remarks",
        "Internal Notes",
    ]
    rows: list[dict[str, str]] = [
        {
            "Date Rendered": "02/24/26",
            "Time of Duty": "7:00 AM - 7:00 PM",
            "Name": "Subala, Lucky Joseph Hernandez",
            "SEX": "Male",
            "Date Admitted": "05/06/25",
            "Dorm Stay (DO NOT ENCODE HERE)": "9M 18D",
            "Expected Graduation Day": "05/06/26",
            "Location": "Male Dormitory",
            "Phase": "Senior Phase",
            "(A) Medical": "1",
            "(B) Nursing": "1",
            "(C) Dental": "0",
            "(D) Psychological": "1",
            "(E) Social": "",
            "(G) Spiritual and Religious": "1",
            "(H) Sports and Recreation": "1",
            "(I) Residential & House Care": "1",
            "(N) Educational Opportunities": "",
            "(P) Others": "",
            "All Services Availed": "6",
            "Remarks": "Cooperative during morning session",
            "Internal Notes": "SECRET_ADMIN_NOTE_1",
        },
        {
            "Date Rendered": "02/24/26",
            "Time of Duty": "7:00 PM - 7:00 AM",
            "Name": "Subala, Lucky Joseph Hernandez",
            "SEX": "Male",
            "Date Admitted": "05/06/25",
            "Dorm Stay (DO NOT ENCODE HERE)": "9M 18D",
            "Expected Graduation Day": "05/06/26",
            "Location": "Male Dormitory",
            "Phase": "Senior Phase",
            "(A) Medical": "",
            "(B) Nursing": "1",
            "(C) Dental": "",
            "(D) Psychological": "",
            "(E) Social": "",
            "(G) Spiritual and Religious": "",
            "(H) Sports and Recreation": "",
            "(I) Residential & House Care": "1",
            "(N) Educational Opportunities": "",
            "(P) Others": "",
            "All Services Availed": "2",
            "Remarks": "Night shift monitoring",
            "Internal Notes": "SECRET_ADMIN_NOTE_2",
        },
        {
            "Date Rendered": "02/25/26",
            "Time of Duty": "7:00 AM - 7:00 PM",
            "Name": "Subala, Lucky Joseph Hernandez",
            "SEX": "Male",
            "Date Admitted": "05/06/25",
            "Dorm Stay (DO NOT ENCODE HERE)": "9M 18D",
            "Expected Graduation Day": "05/06/26",
            "Location": "Male Dormitory",
            "Phase": "Senior Phase",
            "(A) Medical": "1",
            "(B) Nursing": "",
            "(C) Dental": "1",
            "(D) Psychological": "",
            "(E) Social": "1",
            "(G) Spiritual and Religious": "",
            "(H) Sports and Recreation": "1",
            "(I) Residential & House Care": "1",
            "(N) Educational Opportunities": "1",
            "(P) Others": "",
            "All Services Availed": "6",
            "Remarks": "Dental checkup and social counseling",
            "Internal Notes": "SECRET_ADMIN_NOTE_3",
        },
    ]
    for i in range(1, extra_patients + 1):
        rows.append(
            {
                "Date Rendered": f"02/{(i % 28) + 1:02d}/26",
                "Time of Duty": "7:00 AM - 7:00 PM",
                "Name": f"Patient{i:02d}, Sample",
                "SEX": "Male" if i % 2 == 0 else "Female",
                "Date Admitted": "01/05/26",
                "Dorm Stay (DO NOT ENCODE HERE)": "1M 20D",
                "Expected Graduation Day": "01/05/27",
                "Location": "Male Dormitory" if i % 2 == 0 else "Female Dormitory",
                "Phase": "IPA",
                "(A) Medical": "1",
                "(B) Nursing": "1",
                "(C) Dental": "",
                "(D) Psychological": "",
                "(E) Social": "1",
                "(G) Spiritual and Religious": "",
                "(H) Sports and Recreation": "1",
                "(I) Residential & House Care": "1",
                "(N) Educational Opportunities": "",
                "(P) Others": "1" if i == 1 else "",
                "All Services Availed": "5",
                "Remarks": "Routine care",
                "Internal Notes": f"SECRET_OTHER_{i}",
            }
        )
    return {
        "id": "wb-form4-subala",
        "mentionKey": "Form_4_Residential",
        "workbookTitle": "Form 4 - Residential",
        "tabsSummary": "Sheet1",
        "tabNames": ["Sheet1"],
        "rowCount": len(rows),
        "headers": headers,
        "rows": rows,
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1form4subala0001/edit",
        "spreadsheetId": "1form4subala0001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "09:20",
    }


def test_ollama_grounding_preserves_all_person_rows_and_actual_services() -> None:
    """Asking for a patient's residential services must include ALL of their rows and OPCR services (not just Dorm Stay)."""
    svc = SheetService()
    svc.set_cached_workbooks([_build_realistic_form4_with_subala(40)])

    prompt = "Check the services given to Subala, Lucky Joseph during his stay in the Residential Program."
    res = svc.build_system_instruction_with_metadata(role="admin", query=prompt)
    prepared = prepare_ollama_system_instruction(
        system_instruction=res.prompt,
        prompt=prompt,
        role="admin",
        access_policy=None,
        active_workbook_keys=res.active_workbook_keys,
        svc=svc,
        num_ctx=8192,
        max_output_tokens=2048,
        tools_enabled=True,
    )

    match_idx = prepared.find("[EXACT PYTHON-VERIFIED MATCHING ROWS FOR LOCAL MODEL]")
    assert match_idx != -1
    matching_section = prepared[match_idx:]

    # Must match ALL 3 rows for Subala (not drop 2 rows because 'during' matched a Remark!)
    assert "3 of 3" in matching_section
    assert "02/24/26" in matching_section
    assert "02/25/26" in matching_section

    # Must include actual OPCR services rendered, NOT chop off at column index 5 (Dorm Stay)!
    assert "(A) Medical" in matching_section
    assert "(B) Nursing" in matching_section
    assert "(C) Dental" in matching_section
    assert "(D) Psychological" in matching_section
    assert "(E) Social" in matching_section
    assert "(G) Spiritual" in matching_section
    assert "(N) Educational" in matching_section
    assert "Services=" in matching_section or "Services Received" in matching_section


def test_ollama_tool_query_sheet_analytics_includes_services_in_rows_and_summary() -> None:
    """query_sheet_analytics(include_matching_rows=True) must return actual OPCR services and service_summary."""
    svc = SheetService()
    svc.set_cached_workbooks([_build_realistic_form4_with_subala(40)])

    # Supports both "Subala" and reversed "Lucky Joseph Subala"
    tool_out = execute_ollama_tool(
        tool_name="query_sheet_analytics",
        arguments={
            "workbook_key": "Form_4_Residential",
            "filters": {"Name": "Lucky Joseph Subala"},
            "include_matching_rows": True,
        },
        svc=svc,
        role="admin",
        access_policy=None,
    )
    assert tool_out["row_count"] == 3
    assert len(tool_out["matching_rows"]) == 3

    joined_rows = "\n".join(tool_out["matching_rows"])
    assert "(A) Medical" in joined_rows
    assert "(C) Dental" in joined_rows
    assert "(D) Psychological" in joined_rows
    assert "(N) Educational" in joined_rows

    # Must include deterministic Python service counts across all matching rows
    assert "service_summary" in tool_out
    svc_counts = tool_out["service_summary"]["services_received"]
    assert svc_counts["(I) Residential & House Care"] == 3
    assert svc_counts["(A) Medical"] == 2
    assert svc_counts["(B) Nursing"] == 2
    assert svc_counts["(C) Dental"] == 1
    assert svc_counts["(D) Psychological"] == 1
    assert svc_counts["(E) Social"] == 1
    assert svc_counts["(N) Educational Opportunities"] == 1
    # Zero-entry active service column must be reported separately, not counted as received
    assert "(P) Others" not in svc_counts
    assert "(P) Others" in tool_out["service_summary"]["services_with_zero_entries"]


def test_main_system_instruction_includes_matched_person_service_summary_even_over_35_clients() -> None:
    """Gemini main prompt must include a consolidated per-person service summary even when workbook has >35 clients."""
    svc = SheetService()
    svc.set_cached_workbooks([_build_realistic_form4_with_subala(40)])

    prompt = "Check the services given to Subala, Lucky Joseph during his stay in the Residential Program."
    res = svc.build_system_instruction_with_metadata(role="admin", query=prompt)

    assert "[Matched Person Consolidated Service & Record Summary" in res.prompt
    assert "Subala, Lucky Joseph Hernandez" in res.prompt
    assert "Services Rendered" in res.prompt
    assert "(A) Medical: 2" in res.prompt
    assert "(B) Nursing: 2" in res.prompt
    assert "(C) Dental: 1" in res.prompt
    assert "(D) Psychological: 1" in res.prompt
    assert "(N) Educational Opportunities: 1" in res.prompt
    assert "Services with 0 entries during stay: (P) Others" in res.prompt


def test_rbac_zero_leakage_for_person_services_on_redacted_and_names_only_policies() -> None:
    """Other-Info-Only (_namesRedacted) never leaks names/services; Names-Only never leaks services; non-admin never sees Internal Notes."""
    svc = SheetService()
    svc.set_cached_workbooks([_build_realistic_form4_with_subala(40)])
    prompt = "Check the services given to Subala, Lucky Joseph during his stay in the Residential Program."

    # 1. Other-Info-Only (names redacted) -> zero names
    redacted_policy = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("wb-form4-subala", False, True),),
    )
    redacted_res = svc.build_system_instruction_with_metadata(
        role="user", query=prompt, access_policy=redacted_policy
    )
    redacted_ollama = prepare_ollama_system_instruction(
        system_instruction=redacted_res.prompt,
        prompt=prompt,
        role="user",
        access_policy=redacted_policy,
        active_workbook_keys=redacted_res.active_workbook_keys,
        svc=svc,
    )
    assert "Subala" not in redacted_res.prompt
    assert "Subala" not in redacted_ollama
    assert "SECRET_ADMIN_NOTE" not in redacted_ollama

    # 2. Names-Only -> never leaks services or Dorm Stay
    names_only_policy = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("wb-form4-subala", True, False),),
    )
    names_only_res = svc.build_system_instruction_with_metadata(
        role="user", query=prompt, access_policy=names_only_policy
    )
    names_only_ollama = prepare_ollama_system_instruction(
        system_instruction=names_only_res.prompt,
        prompt=prompt,
        role="user",
        access_policy=names_only_policy,
        active_workbook_keys=names_only_res.active_workbook_keys,
        svc=svc,
    )
    assert "(A) Medical" not in names_only_res.prompt
    assert "(A) Medical" not in names_only_ollama
    assert "9M 18D" not in names_only_ollama
    assert "SECRET_ADMIN_NOTE" not in names_only_ollama

    # 3. Non-admin with full Names+Info grant -> sees permitted services, NEVER sees Admin-only Internal Notes
    staff_policy = UserSheetAccessPolicy(
        role="staff",
        approval_status="approved",
        grants=(("wb-form4-subala", True, True),),
    )
    staff_tool = execute_ollama_tool(
        tool_name="query_sheet_analytics",
        arguments={
            "workbook_key": "Form_4_Residential",
            "filters": {"Name": "Subala"},
            "include_matching_rows": True,
        },
        svc=svc,
        role="staff",
        access_policy=staff_policy,
    )
    assert staff_tool["row_count"] == 3
    assert "SECRET_ADMIN_NOTE" not in str(staff_tool)
    assert "(A) Medical" in "\n".join(staff_tool["matching_rows"])


def test_verify_ollama_grounded_names_does_not_flag_dorm_stay_duration_or_field_labels() -> None:
    """Schema/clinical field headers like 'Dorm Stay Duration' or 'Expected Graduation Day' must never trigger hallucination warnings."""
    allowed_names = frozenset({"Subala, Lucky Joseph Hernandez"})
    answer = (
        "Summary for **Subala, Lucky Joseph Hernandez**:\n"
        "- **Dorm Stay Duration**: 9M 18D\n"
        "- **Expected Graduation Day**: 05/06/26\n"
        "- **Time Of Duty**: 7:00 AM - 7:00 PM\n"
        "- **Spiritual And Religious**: 1 entry\n"
        "- **Sports And Recreation**: 2 entries\n"
    )
    result = verify_ollama_grounded_names(
        answer_text=answer,
        allowed_names=allowed_names,
        allowed_text="Name=Subala, Lucky Joseph Hernandez | Dorm Stay=9M 18D",
        is_redacted_scope=False,
    )
    assert result.passed is True
    assert result.unverified_names == ()
    assert result.warning_footnote == ""


def test_text_service_column_sheet_and_prefixed_opcr_headers() -> None:
    """Handles both text-based service sheets (e.g. Form 3 OPD/AP) and prefixed OPCR headers cleanly."""
    svc = SheetService()
    wb = {
        "id": "wb-opd-svc",
        "mentionKey": "Form_3_OPD",
        "workbookTitle": "Form 3 - OPD/AP",
        "tabsSummary": "OPD",
        "tabNames": ["OPD"],
        "rowCount": 2,
        "headers": [
            "Date Rendered",
            "Name",
            "SEX",
            "Program",
            "Service Provided",
            "Remarks",
        ],
        "rows": [
            {
                "Date Rendered": "03/01/26",
                "Name": "Dela Cruz, Marco",
                "SEX": "Male",
                "Program": "OPD",
                "Service Provided": "Individual Counseling",
                "Remarks": "Attended on time",
            },
            {
                "Date Rendered": "03/08/26",
                "Name": "Dela Cruz, Marco",
                "SEX": "Male",
                "Program": "OPD",
                "Service Provided": "Drug Testing & Medical Check",
                "Remarks": "Negative result",
            },
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    svc.set_cached_workbooks([wb])
    tool_out = execute_ollama_tool(
        tool_name="query_sheet_analytics",
        arguments={
            "workbook_key": "Form_3_OPD",
            "filters": {"Name": "Marco Dela Cruz"},
            "include_matching_rows": True,
        },
        svc=svc,
        role="admin",
        access_policy=None,
    )
    assert tool_out["row_count"] == 2
    joined = "\n".join(tool_out["matching_rows"])
    assert "Individual Counseling" in joined
    assert "Drug Testing & Medical Check" in joined
    assert tool_out["service_summary"]["text_services_breakdown"]["Individual Counseling"] == 1
    assert tool_out["service_summary"]["text_services_breakdown"]["Drug Testing & Medical Check"] == 1
