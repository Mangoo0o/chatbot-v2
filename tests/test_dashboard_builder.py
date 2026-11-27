"""Tests for multi-chart executive dashboard synthesis, DB presets, client-side slicers, custom LLM protocol, verifier, and RBAC."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import date, timedelta
import json
from typing import Any

import pytest

from app import gemini_service
from app.config import settings
from app.dashboard_builder import (
    build_deterministic_dashboard_response,
    extract_explicit_sex_filter,
    is_custom_dashboard_request,
    is_dashboard_request,
)
from app.dashboard_demographics import (
    normalize_case_category,
    normalize_civil_status,
    normalize_education,
    normalize_employment,
    normalize_program_modality,
    parse_safe_float,
)
from app.numeric_verifier import verify_numeric_grounding
from app.sheet_analytics import prepare_workbooks
from app.sheets_service import SheetService, sheet_service


def _extract_dashboard_json(markdown_text: str) -> dict[str, Any]:
    assert "```dashboard\n" in markdown_text
    body = markdown_text.split("```dashboard\n", 1)[1].split("\n```", 1)[0]
    return json.loads(body)


def _sample_residential_wb() -> dict[str, Any]:
    return {
        "mentionKey": "Form_4_Residential",
        "workbookTitle": "Form 4 - Residential",
        "tabsSummary": "Sheet1",
        "tabNames": ["Sheet1"],
        "rowCount": 4,
        "headers": [
            "Date Rendered",
            "Name",
            "SEX",
            "Age",
            "Phase",
            "Location",
            "(A) Medical",
            "(B) Psychiatric",
            "Admin_Notes",
        ],
        "rows": [
            {
                "Date Rendered": "05/01/2025",
                "Name": "Ambrocio, Geryme",
                "SEX": "Male",
                "Age": "32",
                "Phase": "IPA",
                "Location": "Male Dormitory",
                "(A) Medical": "1",
                "(B) Psychiatric": "1",
                "Admin_Notes": "TOP_SECRET_ADMIN_NOTE",
            },
            {
                "Date Rendered": "06/02/2025",
                "Name": "Macmac, Cynthia",
                "SEX": "Female",
                "Age": "24",
                "Phase": "Senior Phase",
                "Location": "Female Dormitory",
                "(A) Medical": "1",
                "(B) Psychiatric": "",
                "Admin_Notes": "TOP_SECRET_ADMIN_NOTE_2",
            },
            {
                "Date Rendered": "01/15/2026",
                "Name": "Reyes, Juan",
                "SEX": "Male",
                "Age": "41",
                "Phase": "Senior Phase",
                "Location": "Male Dormitory",
                "(A) Medical": "1",
                "(B) Psychiatric": "1",
                "Admin_Notes": "TOP_SECRET_ADMIN_NOTE_3",
            },
            {
                "Date Rendered": "02/20/2026",
                "Name": "Santos, Maria",
                "SEX": "Female",
                "Age": "29",
                "Phase": "IPA",
                "Location": "Female Dormitory",
                "(A) Medical": "1",
                "(B) Psychiatric": "1",
                "Admin_Notes": "TOP_SECRET_ADMIN_NOTE_4",
            },
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashResTest00000001/edit",
        "spreadsheetId": "1dashResTest00000001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "08:45",
    }


def _sample_subcart_wb() -> dict[str, Any]:
    return {
        "mentionKey": "SubCART_Monitoring",
        "workbookTitle": "SubCART Monitoring Tool",
        "tabsSummary": "External",
        "tabNames": ["External"],
        "rowCount": 3,
        "headers": ["Date", "Section", "CLIENT TYPE", "SQD0", "SQD1", "SQD1 Remarks", "SQD2"],
        "rows": [
            {
                "Date": "05/01/2025",
                "Section": "PCSU",
                "CLIENT TYPE": "Mamamayan",
                "SQD0": "5 - Strongly Agree",
                "SQD1": "5",
                "SQD1 Remarks": "Great staff",
                "SQD2": "Agree",
            },
            {
                "Date": "05/10/2025",
                "Section": "PCSU",
                "CLIENT TYPE": "Mamamayan",
                "SQD0": "5",
                "SQD1": "5",
                "SQD1 Remarks": "Fast",
                "SQD2": "5",
            },
            {
                "Date": "06/02/2025",
                "Section": "Laboratory",
                "CLIENT TYPE": "Gobyerno",
                "SQD0": "4",
                "SQD1": "4",
                "SQD1 Remarks": "Clean",
                "SQD2": "Disagree",
            },
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashSubcart00000002/edit",
        "spreadsheetId": "1dashSubcart00000002",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "08:45",
    }


def _sample_social_class_wb() -> dict[str, Any]:
    return {
        "mentionKey": "Social_Class",
        "workbookTitle": "Social Classification",
        "tabsSummary": "Raw",
        "tabNames": ["Raw"],
        "rowCount": 4,
        "headers": [
            "Date",
            "Name",
            "Social Classification",
            "Charge to MAIFIP?",
            "Chargable to MAIFIP (Automated)",
        ],
        "rows": [
            {
                "Date": "05/01/2025",
                "Name": "Client A",
                "Social Classification": "Ind 100%",
                "Charge to MAIFIP?": "Yes",
                "Chargable to MAIFIP (Automated)": "PhP 1,000.00",
            },
            {
                "Date": "05/15/2025",
                "Name": "Client B",
                "Social Classification": "C3 75%",
                "Charge to MAIFIP?": "Yes",
                "Chargable to MAIFIP (Automated)": "750",
            },
            {
                "Date": "06/01/2025",
                "Name": "Client C",
                "Social Classification": "A Full Pay",
                "Charge to MAIFIP?": "No",
                # Non-zero automated formula value must NEVER be summed when Charge to MAIFIP? == No
                "Chargable to MAIFIP (Automated)": "5000",
            },
            {
                "Date": "06/02/2025",
                "Name": "Client D",
                "Social Classification": "C2 50%",
                "Charge to MAIFIP?": "Yes",
                # Non-finite string must be safely ignored (no invalid NaN/Infinity JSON)
                "Chargable to MAIFIP (Automated)": "inf",
            },
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashSocial00000003/edit",
        "spreadsheetId": "1dashSocial00000003",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "08:45",
    }


def _sample_pharmacy_wb() -> dict[str, Any]:
    today = date.today()
    expired_str = (today - timedelta(days=30)).strftime("%Y-%m-%d")
    soon_str = (today + timedelta(days=45)).strftime("%Y-%m-%d")
    later_str = (today + timedelta(days=240)).strftime("%Y-%m-%d")
    return {
        "mentionKey": "Pharmacy_Dashboard",
        "workbookTitle": "Pharmacy Dashboard",
        "tabsSummary": "Inventory",
        "tabNames": ["Inventory"],
        "rowCount": 3,
        "headers": ["Date", "Medicine", "Category", "Dispensed", "Stock Balance", "Expiry Date"],
        "rows": [
            {
                "Date": "2025-05-01",
                "Medicine": "Paracetamol 500mg",
                "Category": "Analgesic",
                "Dispensed": "999",
                "Stock Balance": "120",
                "Expiry Date": later_str,
            },
            {
                "Date": "2025-06-01",
                "Medicine": "Amoxicillin 500mg",
                "Category": "Antibiotic",
                "Dispensed": "50",
                "Stock Balance": "8",
                "Expiry Date": soon_str,
            },
            {
                "Date": "2025-06-15",
                "Medicine": "Vitamin B Complex",
                "Category": "Supplement",
                "Dispensed": "20",
                "Stock Balance": "5",
                "Expiry Date": expired_str,
            },
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashPharm000000005/edit",
        "spreadsheetId": "1dashPharm000000005",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "08:45",
    }


def _sample_admin_only_wb() -> dict[str, Any]:
    return {
        "mentionKey": "Admin_Payroll",
        "workbookTitle": "Admin Payroll",
        "tabsSummary": "Payroll",
        "tabNames": ["Payroll"],
        "rowCount": 1,
        "headers": ["Employee", "Salary"],
        "rows": [{"Employee": "Secret_Executive_VIP", "Salary": "999999"}],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashAdmin000000004/edit",
        "spreadsheetId": "1dashAdmin000000004",
        "connectionState": "Connected",
        "accessScope": "admin",
        "lastSyncedAt": "08:45",
    }


def test_dashboard_intent_detection_and_trc_database_name_guards() -> None:
    """Verifies dashboard triggers, custom ML routing, and policy/TRC DB title guards."""
    svc = SheetService()

    assert is_dashboard_request("make a dashboard") is True
    assert is_dashboard_request("Build a dashboard for @Form_4_Residential") is True
    assert is_dashboard_request("Create multiple graphs for May 2025") is True
    assert is_dashboard_request("make a dashboard from PWUDs Dashboard") is True

    # TRC database names and pure access/definition questions must NOT trigger dashboard OR chart mode
    for non_visual_q in (
        "Who has access to PWUDs Dashboard?",
        "Who encodes Pharmacy Dashboard?",
        "What is PHU Activities dashboard?",
        "Who has access to the dashboard?",
        "What is the dashboard used for?",
    ):
        assert is_dashboard_request(non_visual_q) is False
        assert svc.is_chart_request(non_visual_q) is False

    assert is_dashboard_request("Make a bar chart of sex") is False
    assert svc.is_chart_request("Make a bar chart of sex") is True

    # Custom ML/forecast/risk/anomaly dashboards route to Gemini LLM custom protocol
    assert is_custom_dashboard_request("make a dashboard") is False
    assert is_custom_dashboard_request("make a dashboard with forecast and dropout risk") is True
    assert is_custom_dashboard_request("make a dashboard with predictions") is True
    assert is_custom_dashboard_request("build a custom dashboard showing anomalies and correlations") is True


def test_sex_filter_extraction_negation_mentions_and_followup_carryover() -> None:
    """Verifies explicit sex parsing strips @mentions, ignores negations, and carries over follow-ups."""
    assert extract_explicit_sex_filter("make a dashboard for female patients") == "Female"
    assert extract_explicit_sex_filter("make a dashboard for men") == "Male"
    assert extract_explicit_sex_filter("make a dashboard for @Female_Dorm_Sheet") is None
    assert extract_explicit_sex_filter("make a dashboard for non-male patients") is None
    assert extract_explicit_sex_filter("make a dashboard excluding female patients") is None
    assert (
        extract_explicit_sex_filter(
            "make a dashboard", fallback_queries=["how many female patients were admitted?"]
        )
        == "Female"
    )


def test_residential_dashboard_preset_kpis_charts_and_interactive_slicers() -> None:
    """Verifies DB #6 Residential preset generates 4 charts, occupancy KPI, and Sex/Year/Combined slicers (up to 4 years)."""
    wb = _sample_residential_wb()
    wb["rows"] = [
        *wb["rows"],
        {
            "Date Rendered": "03/10/2023",
            "Name": "Cruz, Pedro",
            "SEX": "Male",
            "Age": "35",
            "Phase": "IPA",
            "Location": "Male Dormitory",
            "(A) Medical": "1",
            "(B) Psychiatric": "",
            "Admin_Notes": "NOTE",
        },
        {
            "Date Rendered": "04/12/2024",
            "Name": "Diaz, Elena",
            "SEX": "Female",
            "Age": "28",
            "Phase": "Senior Phase",
            "Location": "Female Dormitory",
            "(A) Medical": "1",
            "(B) Psychiatric": "1",
            "Admin_Notes": "NOTE",
        },
    ]
    prepared = prepare_workbooks([wb])
    md = build_deterministic_dashboard_response(
        [wb], prepared, query="make a dashboard for @Form_4_Residential"
    )
    payload = _extract_dashboard_json(md)

    assert payload["title"] == "Form 4 - Residential Dashboard"
    assert "DB #6" in payload["badge"]
    assert len(payload["charts"]) == 7
    # Deduplication: all chart titles are distinct, and Dormitory 'Location' stays out of Geographic Location
    chart_titles = [c["title"].lower() for c in payload["charts"]]
    assert len(chart_titles) == len(set(chart_titles))
    assert "dormitory / location" in chart_titles
    assert "geographic location" not in chart_titles

    kpi_labels = [k["label"] for k in payload["kpis"]]
    assert "Total Active Patients" in kpi_labels
    assert any("Occupancy" in lbl for lbl in kpi_labels)
    chart_titles_list = [c["title"] for c in payload["charts"]]
    assert "Active Patients" in chart_titles_list
    assert "Bed Occupancy Rate" in chart_titles_list
    assert "Age Group" in chart_titles_list
    # Verify official DOH-TRCLU 7 Age Group bins + horizontal bar layout
    age_chart = next(c for c in payload["charts"] if c["title"] == "Age Group")
    assert age_chart["layout"] == "vertical"
    assert [pt["label"] for pt in age_chart["data"]] == [
        "Below 18", "18-19", "20-30", "31-40", "41-50", "51-60", "61 and Above"
    ]
    # Verify 3-series Overall / Male / Female on Active Patients (COH-IC-011-0)
    active_chart = next(c for c in payload["charts"] if c["title"] == "Active Patients")
    assert [s["key"] for s in active_chart["series"]] == ["Overall", "Male", "Female"]

    slicer_groups = [s["group"] for s in payload["slicers"]]
    assert slicer_groups == ["sex", "year"]
    assert "sex=Male" in payload["slices"]
    assert "sex=Female" in payload["slices"]
    assert "year=2023" in payload["slices"]
    assert "year=2026" in payload["slices"]
    assert "sex=Male|year=2023" in payload["slices"]
    assert "sex=Female|year=2026" in payload["slices"]
    assert payload["slices"]["sex=Female"]["kpis"][0]["value"] == "3"

    after_fence = md.split("```")[-1].strip()
    assert "\n" not in after_fence
    assert "6 active patients" in after_fence


def test_official_demographics_8_panels_and_program_slicer() -> None:
    """Verifies Monthly v4-18.pdf Pages 1-3 COH-IC-010-0 Demographics 8 official headers & Program slicer."""
    pwuds_wb = {
        "mentionKey": "PWUDs_Dashboard",
        "workbookTitle": "PWUDs Dashboard",
        "tabsSummary": "Masterlist",
        "tabNames": ["Masterlist"],
        "rowCount": 4,
        "headers": [
            "Date",
            "Name",
            "Program",
            "Province",
            "Sex",
            "Case Category",
            "Civil Status",
            "Employment",
            "Religion",
            "Educational Attainment",
            "Age",
        ],
        "rows": [
            {
                "Date": "2026-01-10",
                "Name": "Juan Dela Cruz",
                "Program": "Residential",
                "Province": "La Union",
                "Sex": "Male",
                "Case Category": "Court Mandated",
                "Civil Status": "Single",
                "Employment": "Employed",
                "Religion": "Roman Catholic",
                "Educational Attainment": "High School Graduate",
                "Age": "34",
            },
            {
                "Date": "2026-02-12",
                "Name": "Maria Clara",
                "Program": "Residential",
                "Province": "Ilocos Sur",
                "Sex": "Female",
                "Case Category": "Voluntary",
                "Civil Status": "Married",
                "Employment": "Unemployed",
                "Religion": "Iglesia ni Cristo",
                "Educational Attainment": "College Level",
                "Age": "25",
            },
            {
                "Date": "2026-03-14",
                "Name": "Pedro Santos",
                "Program": "OPD",
                "Province": "Pangasinan",
                "Sex": "Male",
                "Case Category": "HCPN",
                "Civil Status": "Live-in",
                "Employment": "Employed",
                "Religion": "Roman Catholic",
                "Educational Attainment": "Vocational/Technical",
                "Age": "45",
            },
            {
                "Date": "2026-04-18",
                "Name": "Jose Rizal",
                "Program": "Aftercare",
                "Province": "Benguet",
                "Sex": "Male",
                "Case Category": "Court Mandated",
                "Civil Status": "Separated",
                "Employment": "Employed",
                "Religion": "Roman Catholic",
                "Educational Attainment": "ALS",
                "Age": "19",
            },
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashPwuds00000010/edit",
        "spreadsheetId": "1dashPwuds00000010",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "09:15",
    }
    md = build_deterministic_dashboard_response(
        [pwuds_wb], prepare_workbooks([pwuds_wb]), query="make a demographics dashboard"
    )
    payload = _extract_dashboard_json(md)
    titles = [c["title"] for c in payload["charts"]]
    assert titles == [
        "Geographic Location",
        "Gender",
        "Case Category",
        "Civil Status",
        "Employment",
        "Religion",
        "Educational Attainment",
        "Age Group",
    ]
    geo = next(c for c in payload["charts"] if c["title"] == "Geographic Location")
    assert {pt["label"]: pt["value"] for pt in geo["data"]} == {
        "La Union": 1,
        "Ilocos Sur": 1,
        "Pangasinan": 1,
        "Others": 1,
    }
    edu = next(c for c in payload["charts"] if c["title"] == "Educational Attainment")
    assert edu["layout"] == "vertical"
    assert len(edu["data"]) == 11
    assert edu["data"][0]["label"] == "ALS"
    assert edu["data"][-1]["label"] == "Post-Graduate"
    # Program slicer exposes Residential, OPD, Aftercare slices
    slicer_groups = [s["group"] for s in payload["slicers"]]
    assert "program" in slicer_groups
    assert "program=Residential" in payload["slices"]
    assert "program=OPD" in payload["slices"]
    assert "program=Aftercare" in payload["slices"]


def test_official_dcf_presets_and_prior_year_average_reference_line() -> None:
    """Verifies Form 1 ER, Form 2 YAKAP (with prior-year average line), Form 5 Patient Nav, Form 6 Lab/DFW, and Form 3 OPD/AP."""
    er_wb = {
        "mentionKey": "Form_1_ER",
        "workbookTitle": "Form 1 - ER Cases and Admission",
        "tabsSummary": "ER",
        "tabNames": ["ER"],
        "rowCount": 4,
        "headers": ["Date", "Name", "Program", "Disposition", "Age"],
        "rows": [
            {"Date": "2025-01-10", "Name": "P1", "Program": "DDE", "Disposition": "Managed", "Age": "28"},
            {"Date": "2025-02-12", "Name": "P2", "Program": "Med Detox", "Disposition": "Managed", "Age": "35"},
            {"Date": "2026-01-15", "Name": "P3", "Program": "OPD", "Disposition": "Intra-Referral", "Age": "41"},
            {"Date": "2026-02-20", "Name": "P4", "Program": "Residential", "Disposition": "Inter-Referral", "Age": "22"},
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashEr00000011/edit",
        "spreadsheetId": "1dashEr00000011",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "09:15",
    }
    er_payload = _extract_dashboard_json(
        build_deterministic_dashboard_response([er_wb], prepare_workbooks([er_wb]), query="make a dashboard for 2026")
    )
    er_titles = [c["title"] for c in er_payload["charts"]]
    assert "New Admission by Program" in er_titles
    assert "ER Cases Disposition" in er_titles
    er_trend = next(c for c in er_payload["charts"] if "Trend" in c["title"])
    assert er_trend["referenceLine"]["value"] == 1.0
    assert "2025 Average" in er_trend["referenceLine"]["label"]

    nav_wb = {
        "mentionKey": "Form_5_Patient_Navigation",
        "workbookTitle": "Form 5 - Patient Navigation",
        "tabsSummary": "Nav",
        "tabNames": ["Nav"],
        "rowCount": 4,
        "headers": ["Date", "If PWUD", "Reason", "Medium"],
        "rows": [
            {"Date": "2025-05-01", "If PWUD": "PWUD", "Reason": "Session", "Medium": "Walk-in"},
            {"Date": "2025-06-01", "If PWUD": "PWUD", "Reason": "Session", "Medium": "Walk-in"},
            {"Date": "2026-01-05", "If PWUD": "PWUD", "Reason": "Session", "Medium": "Walk-in"},
            {"Date": "2026-02-05", "If PWUD": "Non-PWUD", "Reason": "Inquiry", "Medium": "Phone"},
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashNav00000012/edit",
        "spreadsheetId": "1dashNav00000012",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "09:15",
    }
    nav_payload = _extract_dashboard_json(
        build_deterministic_dashboard_response([nav_wb], prepare_workbooks([nav_wb]), query="make a dashboard")
    )
    nav_titles = [c["title"] for c in nav_payload["charts"]]
    assert "Patient Navigation" in nav_titles
    assert "PWUD vs. Non-PWUD" in nav_titles
    assert "Top Reasons" in nav_titles
    assert "Medium" in nav_titles

    lab_wb = {
        "mentionKey": "Form_6_DFW",
        "workbookTitle": "Form 6 - DFW v2",
        "tabsSummary": "Lab",
        "tabNames": ["Lab"],
        "rowCount": 4,
        "headers": ["Date", "DFW Category", "Collection Type", "DFW Status"],
        "rows": [
            {"Date": "2025-05-01", "DFW Category": "DFW", "Collection Type": "TRCLU", "DFW Status": "Awarded"},
            {"Date": "2025-06-01", "DFW Category": "Non-DFW", "Collection Type": "TRCLU", "DFW Status": "Completed Drug Testing"},
            {"Date": "2026-01-10", "DFW Category": "DFW", "Collection Type": "Remote", "DFW Status": "On-Going Drug Testing"},
            {"Date": "2026-02-10", "DFW Category": "Non-DFW", "Collection Type": "TRCLU", "DFW Status": "In Coordination"},
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashLab00000013/edit",
        "spreadsheetId": "1dashLab00000013",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "09:15",
    }
    lab_payload = _extract_dashboard_json(
        build_deterministic_dashboard_response([lab_wb], prepare_workbooks([lab_wb]), query="make a dashboard")
    )
    lab_titles = [c["title"] for c in lab_payload["charts"]]
    assert "Drug Test" in lab_titles
    assert "DFW vs. Non-DFW" in lab_titles
    assert "Collection Type" in lab_titles
    assert "DFW Status Pipeline" in lab_titles

    opd_wb = {
        "mentionKey": "Form_3_OPD_AP",
        "workbookTitle": "Form 3 - OPD/AP",
        "tabsSummary": "OPD",
        "tabNames": ["OPD"],
        "rowCount": 4,
        "headers": ["Date", "Name", "Sex", "Program", "Attended"],
        "rows": [
            {"Date": "2026-01-04", "Name": "C1", "Sex": "Male", "Program": "OPD", "Attended": "Yes"},
            {"Date": "2026-02-04", "Name": "C2", "Sex": "Male", "Program": "OPD", "Attended": "No"},
            {"Date": "2026-01-14", "Name": "C3", "Sex": "Female", "Program": "Aftercare", "Attended": "Yes"},
            {"Date": "2026-02-14", "Name": "C4", "Sex": "Male", "Program": "Aftercare", "Attended": "Yes"},
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1dashOpd00000014/edit",
        "spreadsheetId": "1dashOpd00000014",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "09:15",
    }
    opd_payload = _extract_dashboard_json(
        build_deterministic_dashboard_response([opd_wb], prepare_workbooks([opd_wb]), query="make a dashboard")
    )
    opd_titles = [c["title"] for c in opd_payload["charts"]]
    assert "Active Clients" in opd_titles
    assert "Attendance Rate" in opd_titles
    assert any("Attendance Rate" == k["label"] and "75.0%" in k["value"] for k in opd_payload["kpis"])

    # Multi-sheet trends focus ("make a monthly trends dashboard") builds official service trends with benchmark lines
    multi_trends = _extract_dashboard_json(
        build_deterministic_dashboard_response(
            [er_wb, nav_wb, lab_wb],
            prepare_workbooks([er_wb, nav_wb, lab_wb]),
            query="make a monthly trends dashboard for all sheets",
        )
    )
    assert multi_trends["title"] == "DOH-TRCLU Monthly Statistics Trends"
    assert any(c.get("referenceLine") for c in multi_trends["charts"])


def test_subcart_sqd0_textual_likert_and_zero_valid_na() -> None:
    """Verifies DB #2 SubCART parses SQD0 + textual Likert, ignores Remarks headers, and uses N/A when 0 valid."""
    sub_wb = _sample_subcart_wb()
    sub_md = build_deterministic_dashboard_response(
        [sub_wb], prepare_workbooks([sub_wb]), query="make a dashboard"
    )
    sub_payload = _extract_dashboard_json(sub_md)
    sqd_chart = next(c for c in sub_payload["charts"] if "SQD" in c["title"])
    sqd_labels = [pt["label"] for pt in sqd_chart["data"]]
    assert sqd_labels == ["SQD0", "SQD1", "SQD2"]
    assert any("CSM" in k["label"] and k["value"].endswith("%") for k in sub_payload["kpis"])

    # Workbook with no valid Likert entries must show N/A rather than 0.0% / Poor
    empty_sqd_wb = dict(sub_wb)
    empty_sqd_wb["rows"] = [
        {"Date": "05/01/2025", "Section": "PCSU", "CLIENT TYPE": "Mamamayan", "SQD0": "", "SQD1": "N/A", "SQD1 Remarks": "", "SQD2": ""},
    ]
    na_md = build_deterministic_dashboard_response(
        [empty_sqd_wb], prepare_workbooks([empty_sqd_wb]), query="make a dashboard"
    )
    na_payload = _extract_dashboard_json(na_md)
    kpis_by_lbl = {k["label"]: k["value"] for k in na_payload["kpis"]}
    assert kpis_by_lbl["Overall CSM Score"] == "N/A"
    assert kpis_by_lbl["ARTA Tier"] == "N/A"


def test_social_class_maifip_gating_and_pharmacy_preset() -> None:
    """Verifies DB #10 MAIFIP Flag==Yes gating + Yes/No pie, and DB #13 Pharmacy title, stock, and exact expiry."""
    soc_wb = _sample_social_class_wb()
    soc_md = build_deterministic_dashboard_response(
        [soc_wb], prepare_workbooks([soc_wb]), query="make a dashboard"
    )
    soc_payload = _extract_dashboard_json(soc_md)
    # 1,000 + 750 = 1,750.00 (5000 on 'No' row MUST be excluded; 'inf' safely ignored)
    assert any(k["value"] == "₱1,750.00" for k in soc_payload["kpis"])
    elig_chart = next(c for c in soc_payload["charts"] if "Eligibility" in c["title"])
    elig_map = {pt["label"]: pt["value"] for pt in elig_chart["data"]}
    assert elig_map.get("Yes (Eligible)") == 3
    assert elig_map.get("No (Ineligible)") == 1

    pharm_wb = _sample_pharmacy_wb()
    pharm_md = build_deterministic_dashboard_response(
        [pharm_wb], prepare_workbooks([pharm_wb]), query="make a dashboard"
    )
    pharm_payload = _extract_dashboard_json(pharm_md)
    assert pharm_payload["title"] == "Pharmacy Dashboard"  # no "Pharmacy Dashboard Dashboard"
    pharm_kpis = {k["label"]: k["value"] for k in pharm_payload["kpis"]}
    assert pharm_kpis["Total Stock Units"] == "133"  # 120 + 8 + 5 (not Dispensed=999!)
    assert pharm_kpis["Low Stock (<=10)"] == "2"
    assert pharm_kpis["Expiring <=90d"] == "1"
    exp_chart = next(c for c in pharm_payload["charts"] if "Expiration" in c["title"])
    exp_map = {pt["label"]: pt["value"] for pt in exp_chart["data"]}
    assert exp_map.get("Expired") == 1
    assert exp_map.get("<= 90 Days") == 1
    assert exp_map.get("> 180 Days") == 1


def test_multi_workbook_time_filter_drilldown_and_zero_row_guard() -> None:
    """Verifies multi-workbook dashboard with time_filter.format_label(), drill-down slicer, and 0-row fallback."""
    wbs = [_sample_residential_wb(), _sample_subcart_wb(), _sample_social_class_wb()]
    prepared = prepare_workbooks(wbs)

    # All-time multi-workbook
    multi_md = build_deterministic_dashboard_response(
        wbs, prepared, query="make a dashboard for all sheets"
    )
    multi_payload = _extract_dashboard_json(multi_md)
    assert multi_payload["badge"] == "Multi-Sheet Overview"
    assert len(multi_payload["charts"]) >= 3
    assert multi_payload["slicers"][0]["group"] == "sheet"
    assert "sheet=Form_4_Residential" in multi_payload["slices"]
    assert "sheet=SubCART_Monitoring" in multi_payload["slices"]

    # Time-filtered multi-workbook (regression test for time_filter.format_label())
    may_md = build_deterministic_dashboard_response(
        wbs, prepared, query="make a dashboard for May 2025"
    )
    may_payload = _extract_dashboard_json(may_md)
    assert "Year=2025, Month=05" in may_payload["subtitle"]
    assert "5 total active rows" in may_payload["subtitle"]
    assert len(may_payload["charts"]) >= 2

    # Zero matching rows in multi-workbook must return graceful empty-match message (no broken fence)
    empty_md = build_deterministic_dashboard_response(
        wbs, prepared, query="make a dashboard for January 2020"
    )
    assert "```dashboard" not in empty_md
    assert "No active data rows matched" in empty_md
    assert "Year=2020, Month=01" in empty_md


def test_numeric_verifier_checks_fenced_dashboard_blocks() -> None:
    """Verifies verify_numeric_grounding validates top-level KPIs and nested charts inside ```dashboard JSON."""
    source_ctx = (
        "[DETERMINISTIC PYTHON ANALYTICS]:\n"
        "- Active Patients: 4\n"
        "- Male: 2, Female: 2\n"
        "- CSM Score: 85.5%\n"
    )
    grounded_dash = (
        '```dashboard\n'
        '{"title":"Residential Dashboard","kpis":[{"label":"Active","value":"4"},{"label":"CSM","value":"85.5%"}],'
        '"charts":[{"title":"Sex Split","chartType":"pie","xKey":"label","series":[{"key":"value","label":"Count"}],'
        '"data":[{"label":"Male","value":2},{"label":"Female","value":2}]}]}\n'
        '```\n'
        'Summary of 4 patients.'
    )
    ok_res = verify_numeric_grounding(grounded_dash, source_ctx)
    assert ok_res.verified is True
    assert ok_res.total_claims >= 3

    hallucinated_ref_dash = (
        '```dashboard\n'
        '{"title":"YAKAP Trends","kpis":[{"label":"Active","value":"4"}],'
        '"charts":[{"title":"YAKAP","chartType":"bar","xKey":"label","series":[{"key":"value","label":"Count"}],'
        '"referenceLine":{"value":777,"label":"2025 Average: 777"},'
        '"data":[{"label":"Male","value":2},{"label":"Female","value":2}]}]}\n'
        '```\n'
        'Summary.'
    )
    ref_bad = verify_numeric_grounding(hallucinated_ref_dash, source_ctx)
    assert ref_bad.verified is False
    assert any("777" in claim for claim in ref_bad.ungrounded_claims)

    hallucinated_dash = (
        '```dashboard\n'
        '{"title":"Residential Dashboard","kpis":[{"label":"Active","value":"4"}],'
        '"charts":[{"title":"Sex Split","chartType":"pie","xKey":"label","series":[{"key":"value","label":"Count"}],'
        '"data":[{"label":"Male","value":999},{"label":"Female","value":2}]}]}\n'
        '```\n'
        'Summary.'
    )
    bad_res = verify_numeric_grounding(hallucinated_dash, source_ctx)
    assert bad_res.verified is False
    assert any("999" in claim for claim in bad_res.ungrounded_claims)


def test_pdf_normalizer_edge_cases_and_string_benchmark_verification() -> None:
    """Regression tests for reviewer-caught normalizer edge cases and strict referenceLine verification."""
    assert parse_safe_float(0) == 0.0
    assert normalize_employment("No") == "Unemployed"
    assert normalize_employment("None") == "Unemployed"
    assert normalize_employment("Not working") == "Unemployed"
    assert normalize_employment("N/A") is None
    assert normalize_education("College Undergraduate") == "College Level"
    assert normalize_education("BS Information Technology") == "College Level"
    assert normalize_education("Grade 8") == "Junior High School"
    assert normalize_education("Grade 12") == "Senior High School"
    assert normalize_education("Post-Secondary") is None
    assert normalize_education("Informal Schooling") is None
    assert normalize_case_category("Involuntary") == "Court Mandated"
    assert normalize_civil_status("Unmarried") == "Single"
    assert normalize_program_modality("Out-patient Rehabilitation") == "OPD"

    source_ctx = "[DETERMINISTIC PYTHON ANALYTICS]:\n- Active Patients: 4\n- Male: 2, Female: 2\n"
    # String referenceLine.value AND small hallucinated benchmark (7 not in source) MUST fail verification
    str_ref_bad = (
        '```dashboard\n'
        '{"title":"YAKAP","kpis":[{"label":"Active","value":"4"}],'
        '"charts":[{"title":"YAKAP","chartType":"bar","xKey":"label","series":[{"key":"value","label":"Count"}],'
        '"referenceLine":{"value":"7","label":"2025 Average: 7"},'
        '"data":[{"label":"Male","value":2},{"label":"Female","value":2}]}]}\n```\nSummary.'
    )
    res_bad = verify_numeric_grounding(str_ref_bad, source_ctx)
    assert res_bad.verified is False
    assert any("7" in claim for claim in res_bad.ungrounded_claims)


def test_dashboard_fast_path_zero_llm_rbac_isolation_and_custom_llm_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies standard dashboard runs 0-token Python fast-path with zero RBAC leakage while custom dashboards use Gemini."""
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-gemini-key-dashboard"),
    )

    llm_calls: list[dict[str, Any]] = []

    class FakeModels:
        def generate_content_stream(self, **kwargs: Any) -> Iterator[Any]:
            llm_calls.append(kwargs)
            yield type(
                "Chunk",
                (),
                {
                    "candidates": [],
                    "thought": False,
                    "text": (
                        '```dashboard\n{"title":"Custom ML Dashboard","kpis":[{"label":"Active","value":"4"}],'
                        '"charts":[{"title":"Forecast","chartType":"line","xKey":"label",'
                        '"series":[{"key":"value","label":"Count"}],"data":[{"label":"2025-05","value":2}]}]}\n```\n'
                        "Custom forecast dashboard generated."
                    ),
                },
            )()

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.models = FakeModels()

    gemini_service._CLIENT_CACHE.clear()
    gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

    previous_workbooks = list(sheet_service.get_cached_workbooks())
    try:
        sheet_service.set_cached_workbooks(
            [_sample_residential_wb(), _sample_admin_only_wb()]
        )

        # 1. Standard 'make a dashboard' as role='user' hits 0-token fast path and strips Admin workbook + Admin_Notes
        user_frames = list(
            gemini_service.generate_chat_sse_stream(
                prompt="make a dashboard",
                role="user",
                conversation_id="conv-dash-user",
            )
        )
        user_events = [
            json.loads(f.removeprefix("data: ").strip())
            for f in user_frames
            if f.startswith("data: ")
        ]
        user_text = "".join(e["content"] for e in user_events if e.get("type") == "text")
        assert len(llm_calls) == 0
        assert user_events[-1]["fast_path"] == "python_dashboard"
        assert user_events[-1]["numeric_grounding"]["verified"] is True
        assert "```dashboard" in user_text
        assert "Admin_Payroll" not in user_text
        assert "Secret_Executive_VIP" not in user_text
        assert "TOP_SECRET_ADMIN_NOTE" not in user_text

        # 2. Custom ML dashboard request falls through to Gemini with multi-chart dashboard protocol & 3072 max_output_tokens
        custom_frames = list(
            gemini_service.generate_chat_sse_stream(
                prompt="make a dashboard with forecast and dropout risk for @Form_4_Residential",
                role="admin",
                conversation_id="conv-dash-custom",
            )
        )
        custom_events = [
            json.loads(f.removeprefix("data: ").strip())
            for f in custom_frames
            if f.startswith("data: ")
        ]
        assert len(llm_calls) == 1
        assert "[INTERACTIVE MULTI-CHART DASHBOARD PROTOCOL]:" in llm_calls[0]["config"].system_instruction
        assert llm_calls[0]["config"].max_output_tokens == 3072
        custom_text = "".join(e["content"] for e in custom_events if e.get("type") == "text")
        assert "Custom ML Dashboard" in custom_text

        # 3. Verify static prefix remains intact when switching from normal query to custom dashboard
        svc = SheetService()
        svc.set_cached_workbooks([_sample_residential_wb()])
        p_std = svc.build_system_instruction(role="admin", query="how many patients in @Form_4_Residential?")
        p_dash = svc.build_system_instruction(
            role="admin",
            query="make a dashboard with forecast and dropout risk for @Form_4_Residential",
        )
        assert "[INTERACTIVE MULTI-CHART DASHBOARD PROTOCOL]:" in p_dash
        assert "Form 4 - Residential (@Form_4_Residential)" in p_std
        assert "Form 4 - Residential (@Form_4_Residential)" in p_dash
    finally:
        sheet_service.set_cached_workbooks(previous_workbooks)
