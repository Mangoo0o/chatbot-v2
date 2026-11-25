"""Tests for TRC Reference Manual: Terminologies & Definitions RAG, intent routing, Occupancy Rate, and PCSU/ER/DFW analytics."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile

from app.hamaka_knowledge import is_about_hamaka_query, retrieve_reference_context
from app.semantic_rag import clear_semantic_caches
from app.sheets_service import SheetService


def _extract_docx_plain_text(path: str) -> str:
    with zipfile.ZipFile(path) as archive:
        xml_bytes = archive.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    return "\n".join(
        "".join(t.text for t in p.findall(".//w:t", ns) if t.text)
        for p in root.findall(".//w:p", ns)
    )


def test_data_references_terminologies_docx_replaced_and_clean() -> None:
    """Verifies data_references/Terminologies.docx has the complete clean manual without draft clipboard artifacts."""
    text = _extract_docx_plain_text("data_references/Terminologies.docx")
    assert "TRC Reference Manual: Terminologies & Definitions" in text
    assert "RARA (Released Against Rehabilitation Advice)" in text
    assert "106 beds (100 for males and 6 for females)" in text
    assert "First Tranche" in text
    assert "Intra-referral" in text
    assert "Remote Collection" in text
    assert "Indigent" in text
    assert "ok make it only for 2025" not in text
    assert "Semantic Embedding Search (Vector RAG)" not in text


def test_rag_retrieval_across_all_six_terminology_sections() -> None:
    """Verifies BM25F + concept RRF retrieves every section of the new TRC Terminologies manual."""
    clear_semantic_caches()

    # 1. Discharged classifications
    assert is_about_hamaka_query("What is RARA and Early Release when a patient is discharged?")
    dis_ctx = retrieve_reference_context(
        "What are the Discharged classifications including RARA, Early Release, Escape, and Non-compliance?"
    )
    assert "RARA (Released Against Rehabilitation Advice)" in dis_ctx
    assert "Turned Over as per Court Order" in dis_ctx
    assert "Non-compliance" in dis_ctx

    # 2. Occupancy Rate & 106 Bed Capacity
    assert is_about_hamaka_query("What is TRC's occupancy rate formula and authorized bed capacity?")
    occ_ctx = retrieve_reference_context(
        "What is the Occupancy Rate formula and authorized bed capacity for males and females at TRC?"
    )
    assert "106" in occ_ctx
    assert "100" in occ_ctx
    assert "Total Daily Census for the Rating Period" in occ_ctx

    # 3. SubCART CC1-CC3 & SQD0-SQD8
    sub_ctx = retrieve_reference_context(
        "What do CC1, CC2, and CC3 measure in the SubCART Monitoring Tool?"
    )
    assert "CC1" in sub_ctx
    assert "CC2" in sub_ctx
    assert "CC3" in sub_ctx
    assert "usefulness" in sub_ctx.lower()

    # 4. Form 1 ER Disposition (Managed vs Referred: Intra-referral / Inter-referral)
    assert is_about_hamaka_query("What is Intra-referral vs Inter-referral in Form 1 ER?")
    er_ctx = retrieve_reference_context(
        "In Form 1 ER, what is Disposition, Managed, Intra-referral, and Inter-referral?"
    )
    assert "Managed" in er_ctx
    assert "Intra-referral" in er_ctx
    assert "Inter-referral" in er_ctx

    # 5. Form 2 PCSU / YAKAP First & Second Tranche + Enlistment statuses
    assert is_about_hamaka_query("How much is the First Tranche in YAKAP FPE?")
    pcsu_ctx = retrieve_reference_context(
        "How much is the First Tranche and Second Tranche in Form 2 PCSU YAKAP and what is For Enlistment vs For Enrollment vs For Transfer?"
    )
    assert "680.00" in pcsu_ctx
    assert "40%" in pcsu_ctx
    assert "60%" in pcsu_ctx
    assert "Yaman ng Kalusugan Program" in pcsu_ctx
    assert "For Enlistment" in pcsu_ctx
    assert "For Enrollment" in pcsu_ctx
    assert "For Transfer" in pcsu_ctx

    # 6. Form 6 DFW MOA / Remote Collection & Social Classification Indigent
    assert is_about_hamaka_query("What is Remote Collection in DFW and who is Indigent?")
    dfw_ctx = retrieve_reference_context(
        "What is Remote Collection for DFW Clients covered by an MOA versus Non-DFW Clients, and what does Indigent mean?"
    )
    assert "Memorandum of Agreement" in dfw_ctx
    assert "Remote Collection" in dfw_ctx
    assert "Indigent" in dfw_ctx


def test_pure_knowledge_routing_for_new_terminologies() -> None:
    """Verifies pure definition queries bypass heavy sheet row scanning while injecting official terminology answers."""
    service = SheetService()
    service.set_cached_workbooks(
        [
            {
                "mentionKey": "Form_4_Residential",
                "workbookTitle": "Form 4 - Residential",
                "tabsSummary": "Sheet1",
                "tabNames": ["Sheet1"],
                "rowCount": 1,
                "headers": ["Date Rendered", "Name", "SEX"],
                "rows": [{"Date Rendered": "2026-02-01", "Name": "Sample Resident", "SEX": "Male"}],
                "sharedUrl": "https://docs.google.com/spreadsheets/d/1termRoute0000000001/edit",
                "spreadsheetId": "1termRoute0000000001",
                "connectionState": "Connected",
                "accessScope": "user",
                "lastSyncedAt": "10:00",
            }
        ]
    )

    for query, expected_snippet in (
        ("What does RARA mean when a patient is discharged?", "Released Against Rehabilitation Advice"),
        ("What is the difference between For Enlistment and For Enrollment in YAKAP?", "For Enlistment"),
        ("What is Intra-referral vs Inter-referral?", "Intra-referral"),
    ):
        prompt = service.build_system_instruction(role="user", query=query)
        assert "This query does not require reading spreadsheet rows." in prompt
        assert expected_snippet in prompt

    # Data-operation queries containing status terms MUST still scan connected sheets (never hijacked as pure knowledge)
    sheet_query_prompt = service.build_system_instruction(
        role="user",
        query="List all patients discharged as RARA",
    )
    assert "This query does not require reading spreadsheet rows." not in sheet_query_prompt
    assert "Sample Resident" in sheet_query_prompt

    # Explicit @mention + 'terminologies' attaches reference manual KB without breaking prefix
    explicit_kb_prompt = service.build_system_instruction(
        role="user",
        query="What are the Form 4 terminologies in @Form_4_Residential?",
    )
    assert "Authorized Bed Capacity" in explicit_kb_prompt

    # Enrollment fee query still retrieves Pricelist 2026 without displacement
    pricelist_ctx = retrieve_reference_context("What is the enrollment fee for Out-Patient Program?")
    assert "5,460.00" in pricelist_ctx


def test_residential_occupancy_rate_shift_deduplication_and_rbac_isolation() -> None:
    """Verifies deterministic 106-bed (100M / 6F) Occupancy Rate calculation, same-day shift deduplication, and RBAC zero leakage."""
    service = SheetService()
    rows: list[dict[str, str]] = []
    # 4 days in Feb 2026 (2026-02-01..2026-02-04):
    # Each day: 2 user Male patients + 3 user Female patients = 5 user patient-days/day (20 total user patient-days: 8M, 12F)
    for day in range(1, 5):
        ds = f"2026-02-0{day}"
        rows.extend(
            [
                {
                    "Date Rendered": ds,
                    "Time of Duty": "7:00 AM - 7:00 PM",
                    "Name": "Male Resident Alpha",
                    "SEX": "Male",
                    "Access Role": "user",
                },
                {
                    "Date Rendered": ds,
                    "Time of Duty": "7:00 AM - 7:00 PM",
                    "Name": "Male Resident Beta",
                    "SEX": "Male",
                    "Access Role": "user",
                },
                {
                    "Date Rendered": ds,
                    "Time of Duty": "7:00 AM - 7:00 PM",
                    "Name": "Female Resident One",
                    "SEX": "Female",
                    "Access Role": "user",
                },
                {
                    "Date Rendered": ds,
                    "Time of Duty": "7:00 AM - 7:00 PM",
                    "Name": "Female Resident Two",
                    "SEX": "Female",
                    "Access Role": "user",
                },
                {
                    "Date Rendered": ds,
                    "Time of Duty": "7:00 AM - 7:00 PM",
                    "Name": "Female Resident Three",
                    "SEX": "Female",
                    "Access Role": "user",
                },
            ]
        )
    # Same-day night shift row for Male Resident Alpha on 2026-02-01 -> must NOT double-count as 2 beds on 2026-02-01!
    rows.append(
        {
            "Date Rendered": "2026-02-01",
            "Time of Duty": "7:00 PM - 7:00 AM",
            "Name": "Male Resident Alpha",
            "SEX": "Male",
            "Access Role": "user",
        }
    )
    # Restricted admin-only patient on 2026-02-01 -> must be excluded from user Occupancy Rate!
    rows.append(
        {
            "Date Rendered": "2026-02-01",
            "Time of Duty": "7:00 AM - 7:00 PM",
            "Name": "Classified Admin Resident",
            "SEX": "Female",
            "Access Role": "admin",
        }
    )

    res_wb = {
        "mentionKey": "Form_4_Residential",
        "workbookTitle": "Form 4 - Residential",
        "tabsSummary": "Feb2026",
        "tabNames": ["Feb2026"],
        "rowCount": len(rows),
        "headers": ["Date Rendered", "Time of Duty", "Name", "SEX", "Access Role"],
        "rows": rows,
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1occRes0000000000001/edit",
        "spreadsheetId": "1occRes0000000000001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "11:00",
    }
    opd_wb = {
        "mentionKey": "Form_3_OPD",
        "workbookTitle": "Form 3 - OPD/AP",
        "tabsSummary": "OPD",
        "tabNames": ["OPD"],
        "rowCount": 1,
        "headers": ["Date Rendered", "Name", "SEX"],
        "rows": [{"Date Rendered": "2026-02-01", "Name": "OPD Client One", "SEX": "Male"}],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1occOpd0000000000001/edit",
        "spreadsheetId": "1occOpd0000000000001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "11:00",
    }
    service.set_cached_workbooks([res_wb, opd_wb])

    user_res_prompt = service.build_system_instruction(
        role="user",
        query="compute the occupancy rate for February 2026 in @Form_4_Residential",
    )
    assert "Classified Admin Resident" not in user_res_prompt
    assert "[Residential Bed Occupancy Rate (Terminologies.docx — Authorized Capacity: 106 Beds = 100 Male + 6 Female)]:" in user_res_prompt
    # 20 total patient-days (8 Male, 12 Female) over 4-day span:
    # Overall = 20 / (106 * 4 = 424) = 4.72% | Male = 8 / 400 = 2.00% | Female = 12 / 24 = 50.00%
    assert "Total Daily Census (Patient-Days)=20 (Male=8, Female=12)" in user_res_prompt
    assert "4.72%" in user_res_prompt
    assert "2.00%" in user_res_prompt
    assert "50.00%" in user_res_prompt
    # Full Calendar Month 2026-02 (28 days): 20 / 2968 = 0.67%, Male 8 / 2800 = 0.29%, Female 12 / 168 = 7.14%
    assert "0.67%" in user_res_prompt
    assert "7.14%" in user_res_prompt

    # OPD sheet must NOT emit residential bed occupancy rates
    opd_prompt = service.build_system_instruction(
        role="user",
        query="summarize attendance in @Form_3_OPD",
    )
    assert "[Residential Bed Occupancy Rate" not in opd_prompt


def test_form2_pcsu_tranches_and_db_specific_terminology_profiles() -> None:
    """Verifies Form 2 PCSU First Tranche (₱680.00 x FPE) deterministic calculation and DB #1/#3/#4/#8/#10 terminology profiles."""
    service = SheetService()
    workbooks = [
        {
            "mentionKey": "Form_2_PCSU",
            "workbookTitle": "Form 2 - KONSULTA",
            "tabsSummary": "PCSU",
            "tabNames": ["PCSU"],
            "rowCount": 4,
            "headers": [
                "Date",
                "Client Name",
                "First Patient Encounter",
                "Follow-up Checkup",
                "PhilHealth Enlistment Status",
            ],
            "rows": [
                {
                    "Date": "2026-03-01",
                    "Client Name": "PCSU Client A",
                    "First Patient Encounter": "1",
                    "Follow-up Checkup": "",
                    "PhilHealth Enlistment Status": "For Enlistment",
                },
                {
                    "Date": "2026-03-02",
                    "Client Name": "PCSU Client B",
                    "First Patient Encounter": "1",
                    "Follow-up Checkup": "1",
                    "PhilHealth Enlistment Status": "Enlisted in the Center",
                },
                {
                    "Date": "2026-03-03",
                    "Client Name": "PCSU Client C",
                    "First Patient Encounter": "1",
                    "Follow-up Checkup": "",
                    "PhilHealth Enlistment Status": "For Enrollment",
                },
                {
                    "Date": "2026-03-04",
                    "Client Name": "PCSU Client D",
                    "First Patient Encounter": "",
                    "Follow-up Checkup": "1",
                    "PhilHealth Enlistment Status": "For Transfer",
                },
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1pcsu000000000000001/edit",
            "spreadsheetId": "1pcsu000000000000001",
            "connectionState": "Connected",
            "accessScope": "admin",
            "lastSyncedAt": "11:30",
        },
        {
            "mentionKey": "Form_1_ER",
            "workbookTitle": "Form 1 - ER",
            "tabsSummary": "ER",
            "tabNames": ["ER"],
            "rowCount": 2,
            "headers": ["Date", "Name", "Disposition"],
            "rows": [
                {"Date": "2026-03-01", "Name": "ER Case 1", "Disposition": "Managed"},
                {"Date": "2026-03-02", "Name": "ER Case 2", "Disposition": "Intra-referral"},
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1form1er000000000001/edit",
            "spreadsheetId": "1form1er000000000001",
            "connectionState": "Connected",
            "accessScope": "admin",
            "lastSyncedAt": "11:30",
        },
        {
            "mentionKey": "Form_6_DFW",
            "workbookTitle": "Form 6 - DFW v2",
            "tabsSummary": "Lab",
            "tabNames": ["Lab"],
            "rowCount": 2,
            "headers": ["Date", "Client Name", "Category", "Collection Mode"],
            "rows": [
                {"Date": "2026-03-01", "Client Name": "Agency Worker 1", "Category": "DFW", "Collection Mode": "Remote Collection"},
                {"Date": "2026-03-02", "Client Name": "Walk-in OJT 1", "Category": "Non-DFW", "Collection Mode": "In-house"},
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1form6dfw00000000001/edit",
            "spreadsheetId": "1form6dfw00000000001",
            "connectionState": "Connected",
            "accessScope": "admin",
            "lastSyncedAt": "11:30",
        },
    ]
    service.set_cached_workbooks(workbooks)

    pcsu_prompt = service.build_system_instruction(
        role="admin",
        query="summarize FPE First Tranche capitation and enlistment statuses in @Form_2_PCSU",
    )
    # 3 FPE encounters * ₱680.00 = ₱2,040.00
    assert "₱2,040.00" in pcsu_prompt
    assert "First Tranche" in pcsu_prompt
    assert "Second Tranche" in pcsu_prompt
    assert "For Enlistment" in pcsu_prompt

    er_prompt = service.build_system_instruction(
        role="admin",
        query="summarize dispositions in @Form_1_ER",
    )
    assert "Intra-referral" in er_prompt
    assert "Inter-referral" in er_prompt

    dfw_prompt = service.build_system_instruction(
        role="admin",
        query="summarize collection schemes in @Form_6_DFW",
    )
    assert "Remote Collection" in dfw_prompt
    assert "Memorandum of Agreement" in dfw_prompt

    # Combined FPE/Follow-up column + boolean enlistment columns must never double-count FPE as Follow-up
    combined_pcsu_wb = {
        "mentionKey": "Form_2_Combined",
        "workbookTitle": "Form 2 - PCSU",
        "tabsSummary": "PCSU",
        "tabNames": ["PCSU"],
        "rowCount": 2,
        "headers": ["Date", "Client Name", "First Patient Encounter / Follow-up", "Enlisted in the Center"],
        "rows": [
            {
                "Date": "2026-03-01",
                "Client Name": "Solo FPE Client",
                "First Patient Encounter / Follow-up": "FPE",
                "Enlisted in the Center": "1",
            },
            {
                "Date": "2026-03-02",
                "Client Name": "Solo Followup Client",
                "First Patient Encounter / Follow-up": "Follow-up Checkup",
                "Enlisted in the Center": "",
            },
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1pcsuCombined00000001/edit",
        "spreadsheetId": "1pcsuCombined00000001",
        "connectionState": "Connected",
        "accessScope": "admin",
        "lastSyncedAt": "11:45",
    }
    service.set_cached_workbooks([combined_pcsu_wb])
    comb_prompt = service.build_system_instruction(
        role="admin",
        query="summarize @Form_2_Combined",
    )
    assert "1 FPE row(s) -> ₱680.00 (1 unique client)" in comb_prompt
    assert "Follow-up Checkups (Eligible for Second Tranche 60% Capitation): 1 row(s) (1 unique client)" in comb_prompt
    assert "Enlisted in the Center=1" in comb_prompt
