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


def test_merged_services_banner_and_letter_echo_column_deduplicated_cleanly() -> None:
    """Strips 'Services ' merged banner before (A) Medical and ignores right-side '(A) Medical' letter-echo ('A')."""
    from app.person_service_summary import (
        build_structured_service_summary_dict,
        format_grounded_row_with_services,
    )
    from app.sheet_analytics import WorkbookSchema
    from app.sheets_service import _disambiguate_headers

    # 1. Header disambiguation must tag right-side '(A) Medical' as Helper_2 even when primary is 'Services (A) Medical'
    disambig = _disambiguate_headers(
        ["Date Rendered", "Services (A) Medical", "(D) Psychological", "(A) Medical", "(D) Psychological"]
    )
    assert "(Helper_2)" in disambig[3]
    assert "(Helper_2)" in disambig[4]

    # 2. Even on already-cached workbooks without (Helper_2), formatter & summary must NOT emit 'Services (A) Medical' or '(A) Medical: A'
    headers = [
        "Date Rendered",
        "Time of Duty",
        "Name",
        "Services (A) Medical",
        "(D) Psychological",
        "(I) Residential & House Care",
        "(A) Medical",  # un-tagged right-side formula echo col containing "A"
    ]
    row = {
        "Date Rendered": "05/01/25",
        "Time of Duty": "7:00 AM - 7:00 PM",
        "Name": "Papam, Juan",
        "Services (A) Medical": "1",
        "(D) Psychological": "2",
        "(I) Residential & House Care": "6",
        "(A) Medical": "A",
    }
    schema = WorkbookSchema.from_headers(headers)
    formatted = format_grounded_row_with_services(row, schema, names_only=False)
    assert "(A) Medical" in formatted
    assert "Services (A) Medical" not in formatted
    assert "(A) Medical: A" not in formatted
    assert "(D) Psychological (2)" in formatted
    assert "(I) Residential & House Care (6)" in formatted

    summary = build_structured_service_summary_dict([row], schema)
    assert summary["services_received"].get("(A) Medical") == 1
    assert "Services (A) Medical" not in summary["services_received"]
    assert summary["total_service_entries"] == 3


def test_cross_workbook_person_table_never_leaks_unrelated_rows_from_non_matching_sheets() -> None:
    """/table query for a named person across 4+ sheets must include all matching sheets and ZERO unrelated rows from non-matching sheets."""
    svc = SheetService()
    wb1 = {
        "id": "wb-er",
        "mentionKey": "Form_1_ER",
        "workbookTitle": "Form 1 - ER",
        "tabsSummary": "ER",
        "tabNames": ["ER"],
        "rowCount": 2,
        "headers": ["Date Rendered", "Name", "Service Provided"],
        "rows": [
            {"Date Rendered": "04/22/2025", "Name": "Papam, Juan", "Service Provided": "MedDetox"},
            {"Date Rendered": "04/25/2025", "Name": "Unrelated, Maria", "Service Provided": "MedDetox"},
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    wb2 = {
        "id": "wb-res",
        "mentionKey": "Form_4_Residential",
        "workbookTitle": "Form 4 - Residential",
        "tabsSummary": "Res",
        "tabNames": ["Res"],
        "rowCount": 4,
        "headers": [
            "Date Rendered",
            "Time of Duty",
            "Name",
            "Services (A) Medical",
            "(D) Psychological",
            "(A) Medical",
        ],
        "rows": [
            # Intentionally grouped by Day shift then Night shift (unsorted by date)
            {"Date Rendered": "05/01/25", "Time of Duty": "7:00 AM - 7:00 PM", "Name": "Papam, Juan", "Services (A) Medical": "1", "(D) Psychological": "2", "(A) Medical": "A"},
            {"Date Rendered": "05/02/25", "Time of Duty": "7:00 AM - 7:00 PM", "Name": "Papam, Juan", "Services (A) Medical": "1", "(D) Psychological": "2", "(A) Medical": "A"},
            {"Date Rendered": "05/01/25", "Time of Duty": "7:00 PM - 7:00 AM", "Name": "Papam, Juan", "Services (A) Medical": "1", "(D) Psychological": "", "(A) Medical": "A"},
            {"Date Rendered": "05/02/25", "Time of Duty": "7:00 PM - 7:00 AM", "Name": "Papam, Juan", "Services (A) Medical": "1", "(D) Psychological": "", "(A) Medical": "A"},
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    wb3 = {
        "id": "wb-konsulta",
        "mentionKey": "Form_2_KONSULTA",
        "workbookTitle": "Form 2 - KONSULTA",
        "tabsSummary": "KONSULTA",
        "tabNames": ["KONSULTA"],
        "rowCount": 12,
        "headers": ["Date Rendered", "Name", "Service Provided"],
        "rows": [
            {
                "Date Rendered": f"02/{24 + (i % 4):02d}/2026",
                "Name": f"OtherClient{i}, Sample",
                "Service Provided": "FPE",
            }
            for i in range(12)
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    wb4 = {
        "id": "wb-opd",
        "mentionKey": "Form_3_OPD",
        "workbookTitle": "Form 3 - OPD/AP",
        "tabsSummary": "OPD",
        "tabNames": ["OPD"],
        "rowCount": 2,
        "headers": ["Date Rendered", "Name", "Service Provided"],
        "rows": [
            {"Date Rendered": "06/01/2025", "Name": "Papam, Juan", "Service Provided": "Individual Counseling"},
            {"Date Rendered": "06/02/2025", "Name": "Another, Person", "Service Provided": "Group Therapy"},
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    svc.set_cached_workbooks([wb1, wb2, wb3, wb4])

    prompt = "/table Provide a list of dates and the services given to papam"
    res = svc.build_system_instruction_with_metadata(role="admin", query=prompt)
    ollama_sys = prepare_ollama_system_instruction(
        system_instruction=res.prompt,
        prompt="Show a formatted markdown table for Provide a list of dates and the services given to papam",
        role="admin",
        access_policy=None,
        active_workbook_keys=res.active_workbook_keys,
        svc=svc,
        num_ctx=16384,
        max_output_tokens=2048,
        tools_enabled=True,
    )

    match_idx = ollama_sys.find("[EXACT PYTHON-VERIFIED MATCHING ROWS FOR LOCAL MODEL]")
    assert match_idx != -1
    matching = ollama_sys[match_idx:]

    # Must find Papam across WB1, WB2, AND WB4 (4th workbook!)
    assert "04/22/2025" in matching
    assert "MedDetox" in matching
    assert "05/01/25" in matching
    assert "06/01/2025" in matching
    assert "Individual Counseling" in matching

    # Must NEVER leak OtherClient / FPE from WB3 where Papam does NOT exist!
    assert "OtherClient0" not in matching
    assert "02/24/2026" not in matching
    assert "OtherClient0" not in res.prompt

    # Must clean merged banner and drop letter-echo ': A'
    assert "Services (A) Medical" not in matching
    assert "(A) Medical: A" not in matching

    # Form 4 rows should be ordered chronologically (05/01/25 Day + Night before 05/02/25)
    pos_0501_night = matching.find("Date Rendered=05/01/25 | Time of Duty=7:00 PM")
    pos_0502_day = matching.find("Date Rendered=05/02/25 | Time of Duty=7:00 AM")
    assert pos_0501_night != -1 and pos_0502_day != -1
    assert pos_0501_night < pos_0502_day


def _build_papama_multi_sheet_fixture() -> list[dict[str, Any]]:
    """Builds a realistic 5-sheet TRC fixture mirroring Papama Casison Mamalu ('papam') across Social Class & Form 3 only."""
    wb_yakap = {
        "id": "wb-yakap",
        "mentionKey": "Form_2_Yakap",
        "workbookTitle": "Form 2 - Yakap",
        "tabsSummary": "Raw Sheet",
        "tabNames": ["Raw Sheet"],
        "rowCount": 4,
        "headers": ["DATE", "NAME", "SEX", "If PWUD (OPD,RES,ACP)", "For Consultation/Check-up", "STATUS"],
        "rows": [
            {"DATE": "04/22/2025", "NAME": "Ambrocio, Geryme Muyano Sr.", "SEX": "Male", "If PWUD (OPD,RES,ACP)": "MedDetox", "For Consultation/Check-up": "MedDetox", "STATUS": "MANAGED"},
            {"DATE": "04/25/2025", "NAME": "Macmac, Cynthia Sharp", "SEX": "Female", "If PWUD (OPD,RES,ACP)": "MedDetox", "For Consultation/Check-up": "MedDetox", "STATUS": "MANAGED"},
            {"DATE": "04/29/2025", "NAME": "Ambrocio, Geryme Muyano Sr.", "SEX": "Male", "If PWUD (OPD,RES,ACP)": "Res", "For Consultation/Check-up": "Mental Health", "STATUS": "MANAGED"},
            {"DATE": "02/24/2026", "NAME": "Subala, Lucky Joseph Hernandez", "SEX": "Male", "If PWUD (OPD,RES,ACP)": "Res", "For Consultation/Check-up": "FPE", "STATUS": "MANAGED"},
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    wb_res = {
        "id": "wb-res",
        "mentionKey": "Form_4_Residential",
        "workbookTitle": "Form 4 - Residential",
        "tabsSummary": "Res",
        "tabNames": ["Res"],
        "rowCount": 7,
        "headers": [
            "Date Rendered", "Time of Duty", "Name", "SEX",
            "Services (A) Medical", "(D) Psychological", "(E) Social",
            "(G) Spiritual and Religious", "(H) Sports and Recreation",
            "(I) Residential & House Care", "All Services Availed",
        ],
        "rows": [
            {
                "Date Rendered": f"05/0{d}/25",
                "Time of Duty": "7:00 AM - 7:00 PM",
                "Name": "Ambrocio, Geryme Muyano Sr." if d % 2 == 1 else "Macmac, Cynthia Sharp",
                "SEX": "Male" if d % 2 == 1 else "Female",
                "Services (A) Medical": "1",
                "(D) Psychological": "2",
                "(E) Social": "2",
                "(G) Spiritual and Religious": "1",
                "(H) Sports and Recreation": "1",
                "(I) Residential & House Care": "6",
                "All Services Availed": "13",
            }
            for d in range(1, 8)
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    wb_subcart = {
        "id": "wb-subcart",
        "mentionKey": "SubCART_Monitoring_Tool",
        "workbookTitle": "SubCART Monitoring Tool",
        "tabsSummary": "CSM",
        "tabNames": ["CSM"],
        "rowCount": 2,
        "headers": ["Date", "Last Name", "First Name", "Service Availed", "SQD0"],
        "rows": [
            {"Date": "04/20/2025", "Last Name": "Ambrocio", "First Name": "Geryme", "Service Availed": "Residential", "SQD0": "5"},
            {"Date": "04/21/2025", "Last Name": "Macmac", "First Name": "Cynthia", "Service Availed": "Residential", "SQD0": "5"},
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    wb_social = {
        "id": "wb-social",
        "mentionKey": "Social_Class",
        "workbookTitle": "Social Class",
        "tabsSummary": "Raw",
        "tabNames": ["Raw"],
        "rowCount": 5,
        "headers": ["Date", "Last Name", "First Name", "Middle Name", "Sex", "Program", "Service", "Class"],
        "rows": [
            {"Date": "03/01/2025", "Last Name": "Mamalu", "First Name": "Papama", "Middle Name": "Casison", "Sex": "Male", "Program": "DDE", "Service": "Drug Dependency Exam", "Class": "Indigent"},
            {"Date": "03/03/2025", "Last Name": "Mamalu", "First Name": "Papama", "Middle Name": "Casison", "Sex": "Male", "Program": "OPD", "Service": "Outpatient Program", "Class": "Indigent"},
            {"Date": "03/03/2025", "Last Name": "Mamalu", "First Name": "Papama", "Middle Name": "Casison", "Sex": "Male", "Program": "ACP", "Service": "Aftercare and Reintegration Program", "Class": "Indigent"},
            {"Date": "04/10/2025", "Last Name": "Ambrocio", "First Name": "Geryme", "Middle Name": "Muyano", "Sex": "Male", "Program": "Res", "Service": "Residential Program", "Class": "C3"},
            {"Date": "04/12/2025", "Last Name": "Macmac", "First Name": "Cynthia", "Middle Name": "Sharp", "Sex": "Female", "Program": "Res", "Service": "Residential Program", "Class": "C2"},
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    papama_form3_rows = [
        ("03/03/2025", "OPD", "", "Screening, Assessment & DDE"),
        ("03/05/2025", "OPD", "", "Structured Outpatient Modalities"),
        ("03/12/2025", "OPD", "", "Structured Outpatient Modalities"),
        ("03/19/2025", "OPD", "", "Structured Outpatient Modalities"),
        ("03/19/2025", "OPD", "", "Drug Test"),
        ("03/26/2025", "OPD", "", "Structured Outpatient Modalities"),
        ("04/09/2025", "OPD", "", "Structured Outpatient Modalities"),
        ("04/16/2025", "OPD", "", "Structured Outpatient Modalities"),
        ("04/23/2025", "OPD", "", "Structured Outpatient Modalities"),
        ("04/30/2025", "OPD", "", "Structured Outpatient Modalities"),
        ("09/14/2025", "ACP", "Phase 1", "Medical & Mental Health"),
        ("09/18/2025", "ACP", "Phase 1", "Structured ACP Modalities"),
        ("09/18/2025", "ACP", "Phase 1", "Structured ACP Modalities"),
        ("09/18/2025", "ACP", "Phase 1", "Individual Coaching"),
        ("05/14/2026", "ACP", "Phase 2", "Structured ACP Modalities"),
        ("05/14/2026", "ACP", "Phase 2", "Structured ACP Modalities"),
    ]
    wb_form3 = {
        "id": "wb-form3",
        "mentionKey": "Form_3_OPD_ACP",
        "workbookTitle": "Form 3 - OPD/ACP",
        "tabsSummary": "Form 3",
        "tabNames": ["Form 3"],
        "rowCount": len(papama_form3_rows) + 2,
        "headers": ["DATE RENDERED", "PROGRAM", "NAME", "SEX", "FOR ACP PHASES", "OPD/ACP SERVICES", "Attended"],
        "rows": [
            {
                "DATE RENDERED": dt,
                "PROGRAM": prog,
                "NAME": "Mamalu, Papama Casison",
                "SEX": "Male",
                "FOR ACP PHASES": phase,
                "OPD/ACP SERVICES": svc_name,
                "Attended": "Attended",
            }
            for dt, prog, phase, svc_name in papama_form3_rows
        ]
        + [
            {
                "DATE RENDERED": "06/01/2025",
                "PROGRAM": "OPD",
                "NAME": "Unrelated, Client",
                "SEX": "Female",
                "FOR ACP PHASES": "",
                "OPD/ACP SERVICES": "Individual Counseling",
                "Attended": "Attended",
            },
            {
                "DATE RENDERED": "06/02/2025",
                "PROGRAM": "ACP",
                "NAME": "Another, Client",
                "SEX": "Male",
                "FOR ACP PHASES": "Phase 1",
                "OPD/ACP SERVICES": "Group Session",
                "Attended": "Attended",
            },
        ],
        "accessScope": "admin",
        "connectionState": "Connected",
    }
    return [wb_yakap, wb_res, wb_subcart, wb_social, wb_form3]


def test_prefix_nickname_papam_resolves_papama_across_social_class_and_form3_without_leaking_other_clients() -> None:
    """Querying '/table ... given to papam' must resolve 'Mamalu, Papama Casison' in Social Class & Form 3 with ALL 19 rows and ZERO rows from Form 2/Form 4/SubCART."""
    svc = SheetService()
    svc.set_cached_workbooks(_build_papama_multi_sheet_fixture())

    prompt = "/table Provide a list of dates and the services given to papam"
    res = svc.build_system_instruction_with_metadata(role="admin", query=prompt)

    # Active workbooks must scope strictly to Social Class and Form 3 - OPD/ACP
    assert set(res.active_workbook_keys) == {"social_class", "form_3_opd_acp"}

    # Gemini prompt must include ALL 3 Social Class rows + ALL 16 Form 3 rows (no 5-row truncation!)
    assert "Mamalu, Papama Casison" in res.prompt
    assert "03/01/2025" in res.prompt
    assert "Drug Dependency Exam" in res.prompt
    assert "Outpatient Program" in res.prompt
    assert "Aftercare and Reintegration Program" in res.prompt
    assert "Screening, Assessment & DDE" in res.prompt
    assert "04/30/2025" in res.prompt
    assert "09/14/2025" in res.prompt
    assert "Individual Coaching" in res.prompt
    assert "05/14/2026" in res.prompt
    assert res.prompt.count("05/14/2026") >= 2
    assert "Structured Outpatient Modalities: 8" in res.prompt
    assert "Structured ACP Modalities: 4" in res.prompt
    assert "Attended: Attended" not in res.prompt

    # Must NEVER leak other clients' rows or dates from Form 2 - Yakap, Form 4 - Residential, or Social Class/Form 3 bystanders
    assert "Ambrocio" not in res.prompt
    assert "Macmac" not in res.prompt
    assert "Subala" not in res.prompt
    assert "Unrelated, Client" not in res.prompt
    assert "05/01/25" not in res.prompt
    assert "04/22/2025" not in res.prompt
    assert "02/24/2026" not in res.prompt

    # Must inform the model that Form 2 - Yakap, Form 4 - Residential, and SubCART have 0 matching rows
    assert "Form 2 - Yakap" in res.prompt
    assert "Form 4 - Residential" in res.prompt
    assert "SubCART Monitoring Tool" in res.prompt

    # Ollama grounding path must ALSO match ALL 19 rows across Social Class & Form 3 and ZERO other clients
    ollama_sys = prepare_ollama_system_instruction(
        system_instruction=res.prompt,
        prompt="Show a formatted markdown table for Provide a list of dates and the services given to papam",
        role="admin",
        access_policy=None,
        active_workbook_keys=res.active_workbook_keys,
        svc=svc,
        num_ctx=16384,
        max_output_tokens=2048,
        tools_enabled=True,
    )
    match_idx = ollama_sys.find("[EXACT PYTHON-VERIFIED MATCHING ROWS FOR LOCAL MODEL]")
    assert match_idx != -1
    matching = ollama_sys[match_idx:]
    assert "Showing 3 of 3" in matching
    assert "Showing 16 of 16" in matching
    assert "Drug Dependency Exam" in matching
    assert "05/14/2026" in matching
    assert "Program=OPD" in matching or "PROGRAM=OPD" in matching
    assert "Ambrocio" not in matching
    assert "Macmac" not in matching
    assert "05/01/25" not in matching
    assert "02/24/2026" not in matching


def test_unmatched_person_name_fails_closed_with_zero_unrelated_rows_in_gemini_and_ollama() -> None:
    """Asking for a person who has 0 entries in a sheet (or in ALL sheets) must return 0 rows, never falling back to unrelated clients."""
    svc = SheetService()
    svc.set_cached_workbooks(_build_papama_multi_sheet_fixture())

    # Case 1: Person doesn't exist in ANY sheet
    prompt_missing = "/table Provide a list of dates and the services given to Zylvester"
    res_missing = svc.build_system_instruction_with_metadata(role="admin", query=prompt_missing)
    assert "Ambrocio" not in res_missing.prompt
    assert "Macmac" not in res_missing.prompt
    assert "Mamalu" not in res_missing.prompt
    assert "05/01/25" not in res_missing.prompt

    ollama_missing = prepare_ollama_system_instruction(
        system_instruction=res_missing.prompt,
        prompt="Show a formatted markdown table for Provide a list of dates and the services given to Zylvester",
        role="admin",
        access_policy=None,
        active_workbook_keys=res_missing.active_workbook_keys,
        svc=svc,
        num_ctx=16384,
        max_output_tokens=2048,
        tools_enabled=True,
    )
    match_idx = ollama_missing.find("[EXACT PYTHON-VERIFIED MATCHING ROWS FOR LOCAL MODEL]")
    if match_idx != -1:
        matching = ollama_missing[match_idx:]
        assert "Ambrocio" not in matching
        assert "Macmac" not in matching
        assert "05/01/25" not in matching

    # Case 2: User explicitly @mentions Form_4_Residential where Papama has 0 rows
    prompt_wrong_sheet = "/table @Form_4_Residential Provide a list of dates and the services given to papam"
    res_wrong = svc.build_system_instruction_with_metadata(role="admin", query=prompt_wrong_sheet)
    assert "Ambrocio" not in res_wrong.prompt
    assert "Macmac" not in res_wrong.prompt
    assert "05/01/25" not in res_wrong.prompt
    # Cross-sheet zero-result recovery should point to Form 3 / Social Class!
    assert "Social_Class" in res_wrong.prompt or "Form_3_OPD_ACP" in res_wrong.prompt
