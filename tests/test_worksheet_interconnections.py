"""Tests for cross-worksheet relational keys, horizontal multi-block unpivoting, split-name joins, and KB thinking rules."""

from __future__ import annotations

import json
from pathlib import Path

from app.hamaka_knowledge import (
    HAMAKA_PROJECT_KNOWLEDGE,
    is_about_hamaka_query,
    retrieve_reference_context_with_ids,
)
from app.sheet_analytics import (
    build_static_workbook_analytics_prefix,
    match_institutional_database,
)
from app.sheets_service import (
    SheetService,
    _extract_headers_and_records,
    filter_records_for_role,
)
from app.trc_worksheet_graph import (
    decode_ccf_number,
    extract_canonical_person_name,
)


def test_ccf_prefix_decoder_and_split_name_synthesis() -> None:
    """Verifies official TRCLU CCF prefix grammar (01-05 + M/F + unprefixed DDE) and 4-column name synthesis."""
    dde = decode_ccf_number("2025-01-007")
    assert dde is not None and dde.prefix_code == "00" and dde.program == "DDE (Assessment)"

    opd = decode_ccf_number("01-2025-02-014")
    assert opd is not None and opd.prefix_code == "01" and opd.program == "OPD (Outpatient)"

    acp = decode_ccf_number("02-2025-09-003")
    assert acp is not None and acp.prefix_code == "02" and acp.program == "ACP (Aftercare)"

    res_m = decode_ccf_number("03-2025-03-019m")
    assert res_m is not None and res_m.program == "Residential (Male Dorm)" and res_m.dorm_sex_suffix == "M"

    res_f = decode_ccf_number("03-2025-04-002F")
    assert res_f is not None and res_f.program == "Residential (Female Dorm)" and res_f.dorm_sex_suffix == "F"

    detox = decode_ccf_number("04-2025-01-005")
    assert detox is not None and detox.program == "MedDetox"

    abi = decode_ccf_number("05-2025-06-001")
    assert abi is not None and abi.program == "ABI/ABIP"

    assert decode_ccf_number("N/A") is None
    assert decode_ccf_number("INVALID-CODE") is None

    split_headers = ["No.", "Registry No.", "Final Name", "First Name", "Middle Name", "Extension"]
    split_row = {
        "Final Name": "Bautista",
        "First Name": "Marco",
        "Middle Name": "Reyes",
        "Extension": "Jr.",
    }
    assert extract_canonical_person_name(split_row, split_headers) == "Bautista, Marco Reyes Jr."

    split_none_row = {
        "Final Name": "Villanueva",
        "First Name": "Elena",
        "Middle Name": "None",
        "Extension": "N/A",
    }
    assert extract_canonical_person_name(split_none_row, split_headers) == "Villanueva, Elena"


def test_horizontal_block_unpivoting_and_duplicate_helper_disambiguation() -> None:
    """Verifies side-by-side CCF multi-block unpivoting and Form 4 duplicate formula column disambiguation."""
    ccf_sub_grid = [
        ["OPD", "", "", "", "", "ACP", "", "", "", "", "INPATIENT", "", "", ""],
        [
            "No.", "Client Casefile No.", "Date of Discharge", "Date Fowarded to HIMS", "",
            "No.", "Client Casefile No.", "Date of Discharge", "Date Fowarded to HIMS", "",
            "No.", "Client Casefile No.", "Date of Discharge", "Date Fowarded to HIMS",
        ],
        [
            "1", "01-2025-02-001", "2025-08-05", "2025-08-08", "",
            "1", "02-2025-09-001", "2026-03-05", "2026-03-07", "",
            "1", "03-2025-03-001M", "2026-03-01", "2026-03-04",
        ],
        [
            "2", "", "", "", "",
            "2", "", "", "", "",
            "2", "03-2025-03-002F", "2026-03-10", "2026-03-12",
        ],
    ]
    headers, records = _extract_headers_and_records(ccf_sub_grid, tab_label="CCF Submission to HIMS")
    assert "_Tab" in headers and "_Program_Block" in headers
    assert len(records) == 4
    blocks = [r["_Program_Block"] for r in records]
    assert blocks == ["OPD", "ACP", "INPATIENT", "INPATIENT"]

    form4_grid = [
        ["DOH-TRCLU DAILY RESIDENTIAL REPORT", "", "", "", "", ""],
        ["Date Rendered", "Name", "SEX", "Date Admitted", "(A) Medical", "(A) Medical"],
        ["2025-04-10", "Bautista, Marco Reyes Jr.", "Male", "2025-03-01", "2", "A"],
    ]
    f4_headers, f4_records = _extract_headers_and_records(form4_grid)
    assert "(A) Medical" in f4_headers
    assert "(A) Medical (Helper_2)" in f4_headers
    assert f4_records[0]["(A) Medical"] == "2"
    assert f4_records[0]["(A) Medical (Helper_2)"] == "A"


def test_cross_workbook_relational_graph_and_db_analytics() -> None:
    """Verifies Registry No. pathways, split-to-combined name funnel joins, CCF chain audit, Yakap, Form 3, and Social Class."""
    wb_pwuds = {
        "spreadsheetId": "id_pwuds_1234567890",
        "workbookTitle": "PWUDs Dashboard",
        "mentionKey": "PWUDs_Dashboard",
        "accessScope": "staff",
        "tabNames": ["(Report) DDE", "(Report) Res", "Report(ACP)"],
        "headers": [
            "_Tab", "Registry No.", "Client Casefile No.", "Final Name", "First Name",
            "Middle Name", "Extension", "Sex", "Date of Admission", "Status", "Primary TRD",
        ],
        "rows": [
            {
                "_Tab": "(Report) DDE",
                "Registry No.": "2025-101",
                "Client Casefile No.": "2025-01-001",
                "Final Name": "Bautista",
                "First Name": "Marco",
                "Middle Name": "Reyes",
                "Extension": "Jr.",
                "Sex": "Male",
                "Date of Admission": "2025-01-10",
                "Status": "Graduate",
                "Primary TRD": "",
            },
            {
                "_Tab": "(Report) Res",
                "Registry No.": "2025-101",
                "Client Casefile No.": "03-2025-02-001M",
                "Final Name": "Bautista",
                "First Name": "Marco",
                "Middle Name": "Reyes",
                "Extension": "Jr.",
                "Sex": "Male",
                "Date of Admission": "2025-02-01",
                "Status": "Graduate",
                "Primary TRD": "",
            },
            {
                "_Tab": "Report(ACP)",
                "Registry No.": "2025-101",
                "Client Casefile No.": "02-2026-02-001",
                "Final Name": "Bautista",
                "First Name": "Marco",
                "Middle Name": "Reyes",
                "Extension": "Jr.",
                "Sex": "Male",
                "Date of Admission": "2026-02-05",
                "Status": "Ongoing",
                "Primary TRD": "From Res",
            },
            {
                "_Tab": "(Report) Res",
                "Registry No.": "2025-102",
                "Client Casefile No.": "03-2025-03-009F",
                "Final Name": "Villanueva",
                "First Name": "Elena",
                "Middle Name": "None",
                "Extension": "",
                "Sex": "Female",
                "Date of Admission": "2025-03-01",
                "Status": "Graduate",
                "Primary TRD": "",
            },
        ],
    }

    wb_form2 = {
        "spreadsheetId": "id_form2_1234567890",
        "workbookTitle": "Form 2 - Yakap",
        "mentionKey": "Form_2_Yakap",
        "accessScope": "user",
        "tabNames": ["Raw Sheet"],
        "headers": [
            "DATE", "NAME", "SEX", "CLIENT TYPE", "If PWUD (OPD,RES,ACP)",
            "For Consultation/Check-up", "DISPOSITION", "ENLISTMENT", "AFFILIATION", "STATUS",
        ],
        "rows": [
            {
                "DATE": "2025-05-12",
                "NAME": "Bautista, Marco Reyes Jr.",
                "SEX": "Male",
                "CLIENT TYPE": "PWUD",
                "If PWUD (OPD,RES,ACP)": "Res",
                "For Consultation/Check-up": "FPE",
                "DISPOSITION": "MANAGED",
                "ENLISTMENT": "INDEPENDENT",
                "AFFILIATION": "TRC-LU",
                "STATUS": "FOR ENLISMENT",
            },
            {
                "DATE": "2025-05-14",
                "NAME": "Mendoza, Clara",
                "SEX": "Female",
                "CLIENT TYPE": "Non-PWUD",
                "If PWUD (OPD,RES,ACP)": "None",
                "For Consultation/Check-up": "Dental",
                "DISPOSITION": "MANAGED",
                "ENLISTMENT": "DEPENDENT",
                "AFFILIATION": "TRC-LU",
                "STATUS": "NEWLY ENLISTED TO TRC",
            },
        ],
    }

    wb_form3 = {
        "spreadsheetId": "id_form3_1234567890",
        "workbookTitle": "Form 3 - OPD_ACP",
        "mentionKey": "Form_3_OPD_ACP",
        "accessScope": "user",
        "tabNames": ["Form 3"],
        "headers": [
            "DATE RENDERED", "PROGRAM", "NAME", "SEX", "NATURE OF ENTRY",
            "FOR ACP PHASES", "ACP SERVICES", "Attended",
        ],
        "rows": [
            {
                "DATE RENDERED": "2026-02-12",
                "PROGRAM": "ACP",
                "NAME": "Bautista, Marco Reyes Jr.",
                "SEX": "Male",
                "NATURE OF ENTRY": "Patient Navigation",
                "FOR ACP PHASES": "Phase 1",
                "ACP SERVICES": "Individual Coaching",
                "Attended": "Attended",
            },
        ],
    }

    wb_social = {
        "spreadsheetId": "id_soc_123456789012",
        "workbookTitle": "Social Class",
        "mentionKey": "Social_Class",
        "accessScope": "staff",
        "tabNames": ["Raw"],
        "headers": [
            "Date", "Last Name", "First Name", "Middle Name", "Extension",
            "Sex", "Class", "Price (Automated)", "Charge to MAIFIP?", "Chargable to MAIFIP (Automated)",
        ],
        "rows": [
            {
                "Date": "2025-02-02",
                "Last Name": "Bautista",
                "First Name": "Marco",
                "Middle Name": "Reyes",
                "Extension": "Jr.",
                "Sex": "Male",
                "Class": "Ind  (100% Discount)",
                "Price (Automated)": "1900",
                "Charge to MAIFIP?": "Yes",
                "Chargable to MAIFIP (Automated)": "1900",
            },
            {
                "Date": "2025-03-02",
                "Last Name": "Villanueva",
                "First Name": "Elena",
                "Middle Name": "",
                "Extension": "",
                "Sex": "Female",
                "Class": "C3  (75% Discount)",
                "Price (Automated)": "1000",
                "Charge to MAIFIP?": "Yes",
                "Chargable to MAIFIP (Automated)": "750",
            },
        ],
    }

    wb_ccf = {
        "spreadsheetId": "id_ccf_123456789012",
        "workbookTitle": "CCF Monitoring",
        "mentionKey": "CCF_Monitoring",
        "accessScope": "staff",
        "tabNames": ["CCF Submission to HIMS", "Res_RFM", "Cabinet Locator"],
        "headers": [
            "_Tab", "_Program_Block", "Client Casefile No.", "CCF", "CCF NUMBER",
            "REGISTRY NUMBER", "Client", "LAST NAME", "FIRST NAME", "MIDDLE NAME",
            "Date of Discharge", "Date Fowarded to HIMS", "HIMS Date Recieved",
            "HIMS Date Certified Complete", "HIMS Reviewer", "ISO", "CABINET LOCATION",
        ],
        "rows": [
            {
                "_Tab": "CCF Submission to HIMS",
                "_Program_Block": "INPATIENT",
                "Client Casefile No.": "03-2025-02-001M",
                "Date of Discharge": "2026-02-01",
                "Date Fowarded to HIMS": "2026-02-04",
            },
            {
                "_Tab": "Res_RFM",
                "Client": "Bautista, Marco Reyes Jr.",
                "CCF": "03-2025-02-001M",
                "Date of Discharge": "2026-02-01",
                "HIMS Date Recieved": "2026-02-04",
                "HIMS Date Certified Complete": "2026-02-09",
                "HIMS Reviewer": "CJBP",
            },
            {
                "_Tab": "Cabinet Locator",
                "_Program_Block": "Residential",
                "REGISTRY NUMBER": "2025-101",
                "CCF NUMBER": "03-2025-02-001M",
                "LAST NAME": "Bautista",
                "FIRST NAME": "Marco",
                "MIDDLE NAME": "Reyes",
                "ISO": "X",
                "CABINET LOCATION": "Res-1-1",
            },
        ],
    }

    assert match_institutional_database("Form 2 - Yakap", "Form_2_Yakap", wb_form2["headers"]).db_number == 4
    assert match_institutional_database("Form 3 - OPD_ACP", "Form_3_OPD_ACP", wb_form3["headers"]).db_number == 5
    assert match_institutional_database("Social Class", "Social_Class", wb_social["headers"]).db_number == 10
    assert match_institutional_database("CCF Monitoring", "CCF_Monitoring", wb_ccf["headers"], wb_ccf["tabNames"]).db_number == 12

    all_wbs = [wb_pwuds, wb_form2, wb_form3, wb_social, wb_ccf]
    staff_text = "\n".join(build_static_workbook_analytics_prefix(all_wbs, role="staff"))

    # 1. Split-name PWUDs Dashboard joins seamlessly with combined-name Form 3!
    assert "Reconciliation Check vs PWUDs Dashboard (#1): 100% of active Form 3/4 roster matched" in staff_text
    assert "Multi-Stage Continuum Transitions" in staff_text
    assert "2025-101" in staff_text
    assert "Aftercare (ACP) Step-Down Origins ('Primary TRD'): From Res=1" in staff_text

    # 2. CCF internal 3-stage chain + missing graduate audit (03-2025-03-009F graduated in #1, missing in #12)
    assert "CCF Monitoring Internal Chain (#12): Forwarded to HIMS=1 CCF(s) -> RFM Reviewed/Certified=1 CCF(s) -> Cabinet Filed=1 CCF(s)" in staff_text
    assert "03-2025-03-009F" in staff_text

    # 3. PCSU Form 2 cross-referrals + clerical 'FOR ENLISMENT' backlog + Social Class MAIFIP coverage
    assert "PCSU Cross-Referral Bridge (Form 2 'If PWUD'): PWUD Cross-Referrals=1 (Res=1) | Non-PWUD Direct Clients=1" in staff_text
    assert "MSWS Social Classification Coverage (#1/#5/#6 <-> #10): 2/2 enrolled PWUD(s)" in staff_text

    # Single-workbook detailed analytics checks for Form 2, Form 3, Social Class, and CCF Monitoring
    f2_lines = "\n".join(build_static_workbook_analytics_prefix([wb_form2], role="user"))
    assert "YAKAP Enlistment Action Backlog (For Enlistment/Enrollment/Transfer): 1/2 (50.0%)" in f2_lines
    assert "PCSU Consultation / Package Mix: FPE=1, Dental=1" in f2_lines

    f3_lines = "\n".join(build_static_workbook_analytics_prefix([wb_form3], role="user"))
    assert "Program Session Mix (1 logs): ACP=1 (100.0%)" in f3_lines
    assert "Session Attendance Rate: 100.0% (1/1 Attended" in f3_lines
    assert "Nature of Entry (Form 5 Navigation Link): Patient Navigation=1" in f3_lines
    assert "Aftercare (ACP) Phase Progression: Phase 1=1" in f3_lines

    soc_lines = "\n".join(build_static_workbook_analytics_prefix([wb_social], role="staff"))
    assert "Indigent Share=1/2 (50.0%)" in soc_lines
    assert "Total Charges=₱2,900.00" in soc_lines
    assert "MAIFIP Covered=₱2,650.00" in soc_lines

    ccf_lines = "\n".join(build_static_workbook_analytics_prefix([wb_ccf], role="staff"))
    assert "CM Discharge-to-HIMS Forwarding Lag: avg=3.0d" in ccf_lines
    assert "HIMS RFM Review-to-Certification Turnaround: avg=5.0d" in ccf_lines
    assert "HIMS Reviewer Workload: CJBP=1" in ccf_lines

    # 4. Strict Python-first RBAC isolation: Level-1 'user' must NEVER see staff-scoped PWUDs/Social/CCF records!
    user_filtered = filter_records_for_role(all_wbs, role="user")
    user_text = "\n".join(build_static_workbook_analytics_prefix(user_filtered, role="user"))
    assert "2025-101" not in user_text
    assert "03-2025-03-009F" not in user_text
    assert "Villanueva, Elena" not in user_text
    assert "Res-1-1" not in user_text


def test_interconnection_knowledge_base_rag_and_zero_dummy_data_leakage() -> None:
    """Ensures HAMAKA retrieves relational architecture rules and contains zero hardcoded dummy person names."""
    query = "How do the TRC worksheets connect via Registry No., CCF prefixes 01 to 05, Primary TRD, and Cabinet Locator?"
    assert is_about_hamaka_query(query)
    ref_text, matched_ids = retrieve_reference_context_with_ids(query, max_sections=3)
    assert "trc_worksheet_interconnections_and_relational_schema" in matched_ids
    assert "03-YYYY-MM-NNNM" in ref_text
    assert "Cabinet Locator" in ref_text

    svc = SheetService(ttl_seconds=60)
    svc.set_cached_workbooks([])
    res = svc.build_system_instruction_with_metadata(role="user", query=query)
    assert "CROSS-WORKSHEET RELATIONAL ARCHITECTURE" in res.prompt
    assert "01-YYYY-MM-NNN" in res.prompt

    # Verify zero dummy client names from dummy spreadsheets were hardcoded into static knowledge or corpus
    corpus_raw = Path("app/reference_corpus.json").read_text(encoding="utf-8")
    parsed_corpus = json.loads(corpus_raw)
    assert isinstance(parsed_corpus, list) and len(parsed_corpus) >= 20
    combined_static_kb = (HAMAKA_PROJECT_KNOWLEDGE + "\n" + corpus_raw).lower()
    for dummy_marker in ("sample dummy", "juan dummy", "2025-001"):
        assert dummy_marker not in combined_static_kb


def test_review_regressions_mixed_schema_ccf_lags_rbac_and_multi_stage_reenrollment() -> None:
    """Covers mixed split+combined CCF tabs, cross-tab CCF lag join, restricted _Program_Block/Helper_2 RBAC, and multi-stage On-going status."""
    from app.ml_forecasting import holt_linear_forecast

    # 1. Single-table sheet with two unrelated 'No' columns must NOT falsely unpivot as horizontal blocks
    normal_grid = [
        ["No.", "Client Name", "Question 1", "No", "Remarks", "Status"],
        ["1", "Ramos, Paolo", "Yes", "0", "Clean", "Active"],
    ]
    n_headers, n_records = _extract_headers_and_records(normal_grid)
    assert "_Program_Block" not in n_headers
    assert len(n_records) == 1 and n_records[0]["Client Name"] == "Ramos, Paolo"

    # 2. Horizontal block with duplicate access_role + restricted _Program_Block banner must fail-closed under RBAC
    sec_grid = [
        ["OPD", "", "", "", "Internal_Admin", "", "", ""],
        [
            "No.", "CCF", "access_role", "access_role",
            "No.", "CCF", "access_role", "access_role",
        ],
        [
            "1", "01-2025-05-001", "", "admin",
            "1", "01-2025-05-002", "user", "user",
        ],
        [
            "2", "01-2025-05-003", "user", "",
            "2", "", "", "",
        ],
    ]
    s_headers, s_records = _extract_headers_and_records(sec_grid, tab_label="CCF Submission to HIMS")
    wb_sec = {
        "spreadsheetId": "id_sec_123456789012",
        "workbookTitle": "CCF Monitoring",
        "mentionKey": "CCF_Monitoring",
        "accessScope": "user",
        "tabNames": ["CCF Submission to HIMS"],
        "headers": s_headers,
        "rows": s_records,
    }
    filtered_user = filter_records_for_role([wb_sec], role="user")
    surviving_ccfs = [r["CCF"] for r in filtered_user[0]["rows"]]
    assert surviving_ccfs == ["01-2025-05-003"]

    # 3. Mixed split+combined multi-tab CCF Monitoring where Discharge is ONLY on Tab 1 and Certified is ONLY on Tab 2
    wb_mixed_ccf = {
        "spreadsheetId": "id_mix_123456789012",
        "workbookTitle": "CCF Monitoring",
        "mentionKey": "CCF_Monitoring",
        "accessScope": "staff",
        "tabNames": ["CCF Submission to HIMS", "OPD_RFM", "Cabinet Locator"],
        "headers": [
            "_Tab", "_Program_Block", "Client Casefile No.", "CCF", "CCF NUMBER",
            "Client", "LAST NAME", "FIRST NAME", "MIDDLE NAME",
            "Date of Discharge", "Date Fowarded to HIMS",
            "HIMS Date Recieved", "HIMS Date Certified Complete",
            "CABINET\n(OPDCabinetNo.-FloorNo.)", "X - @ Cabinet as of last ISO",
        ],
        "rows": [
            {
                "_Tab": "CCF Submission to HIMS",
                "_Program_Block": "OPD",
                "Client Casefile No.": "01-2025-04-010",
                "Date of Discharge": "2026-01-10",
                "Date Fowarded to HIMS": "2026-01-12",
            },
            {
                "_Tab": "OPD_RFM",
                "Client": "Navarro, Sofia",
                "CCF": "01-2025-04-010",
                "HIMS Date Recieved": "2026-01-12",
                "HIMS Date Certified Complete": "2026-01-20",
            },
            {
                "_Tab": "OPD_RFM",
                "Client": "",
                "CCF": "",
                "HIMS Date Recieved": "",
            },
            {
                "_Tab": "Cabinet Locator",
                "_Program_Block": "OPD",
                "CCF NUMBER": "01-2025-04-011",
                "LAST NAME": "Soriano",
                "FIRST NAME": "Dante",
                "MIDDLE NAME": "Cruz",
                "CABINET\n(OPDCabinetNo.-FloorNo.)": "OPD-1-2",
                "X - @ Cabinet as of last ISO": "N",
            },
        ],
    }
    wb_pwuds_reenroll = {
        "spreadsheetId": "id_pw2_123456789012",
        "workbookTitle": "PWUDs Dashboard",
        "mentionKey": "PWUDs_Dashboard",
        "accessScope": "staff",
        "tabNames": ["(Report) DDE", "(Report) OPD", "(Report) Res"],
        "headers": [
            "_Tab", "Registry No.", "Client Casefile No.", "Final Name", "First Name",
            "Middle Name", "Extension", "Date of Admission", "Status",
        ],
        "rows": [
            {
                "_Tab": "(Report) DDE",
                "Registry No.": "2025-201",
                "Client Casefile No.": "2025-01-050",
                "Final Name": "Navarro",
                "First Name": "Sofia",
                "Date of Admission": "2025-01-05",
                "Status": "Completed",
            },
            {
                "_Tab": "(Report) OPD",
                "Registry No.": "2025-201",
                "Client Casefile No.": "01-2025-04-010",
                "Final Name": "Navarro",
                "First Name": "Sofia",
                "Date of Admission": "2025-04-01",
                "Status": "Graduate",
            },
            {
                "_Tab": "(Report) Res",
                "Registry No.": "2025-201",
                "Client Casefile No.": "03-2026-02-001F",
                "Final Name": "Navarro",
                "First Name": "Sofia",
                "Date of Admission": "2026-02-01",
                "Status": "On-going",
            },
        ],
    }
    prefix_lines = "\n".join(
        build_static_workbook_analytics_prefix([wb_pwuds_reenroll, wb_mixed_ccf], role="staff")
    )
    # Cross-tab CCF turnaround lag (2026-01-10 -> 2026-01-20 = 10.0d) + mixed Client extraction ('Navarro, Sofia')
    assert "CCF Post-Graduation Turnaround (#12): avg=10.0d" in prefix_lines
    assert "Navarro, Sofia" in prefix_lines
    # Unprefixed DDE CCF (2025-01-050) is NOT falsely flagged as missing from HIMS CCF Monitoring
    assert "100% of OPD/Res/ACP graduated CCFs accounted for in HIMS CCF Monitoring" in prefix_lines

    single_ccf_lines = "\n".join(build_static_workbook_analytics_prefix([wb_mixed_ccf], role="staff"))
    assert "Stage 2 RFM Review (OPD_RFM=1)" in single_ccf_lines
    assert "ISO tags: N=1" in single_ccf_lines

    # Active re-enrolled Residential patient ('On-going') is projected for graduation despite prior OPD 'Graduate'
    single_pwud_lines = "\n".join(build_static_workbook_analytics_prefix([wb_pwuds_reenroll], role="staff"))
    assert "ML Cohort Graduation & Bed-Opening Projection" in single_pwud_lines
    assert "2027-02=1 bed(s)" in single_pwud_lines

    # >120-month unsorted calendar series densifies cleanly without truncating at 120 months
    long_unsorted = [("2026-03", 14.0), ("2014-01", 8.0), ("2026-02", 12.0)]
    fc = holt_linear_forecast(long_unsorted, horizon=1)
    assert fc is not None and fc.points[0].period == "2026-04"

