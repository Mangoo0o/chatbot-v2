"""Tests for domain-aware Damerau-Levenshtein spell tolerance across dashboards, charts, counts, workbooks, and filters."""

from __future__ import annotations

from typing import Any

from app.dashboard_builder import is_dashboard_request
from app.fast_responder import try_direct_fast_answer
from app.python_query_tool import run_filtered_sheet_query
from app.query_router import SheetQueryIntent, normalize_bilingual_query
from app.sheets_service import SheetService, sheet_service
from app.spell_normalizer import normalize_domain_spelling


def _sample_workbooks() -> list[dict[str, Any]]:
    return [
        {
            "id": "wb-res",
            "mentionKey": "Form_4_Residential",
            "workbookTitle": "Form 4 - Residential",
            "tabsSummary": "Raw",
            "tabNames": ["Raw"],
            "rowCount": 3,
            "headers": ["Date", "Name", "Sex", "Province", "Phase"],
            "rows": [
                {
                    "_Tab": "Raw",
                    "Date": "2026-01-10",
                    "Name": "Dela Cruz, Juan",
                    "Sex": "Male",
                    "Province": "La Union",
                    "Phase": "Senior Phase",
                },
                {
                    "_Tab": "Raw",
                    "Date": "2026-01-12",
                    "Name": "Santos, Maria",
                    "Sex": "Female",
                    "Province": "La Union",
                    "Phase": "IPA",
                },
                {
                    "_Tab": "Raw",
                    "Date": "2026-01-15",
                    "Name": "Reyes, Pedro",
                    "Sex": "Male",
                    "Province": "Pangasinan",
                    "Phase": "Junior Phase",
                },
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1234567890abcdef/edit",
            "spreadsheetId": "1234567890abcdef",
            "connectionState": "Connected",
            "accessScope": "admin",
            "lastSyncedAt": "2026-02-01T00:00:00Z",
        },
        {
            "id": "wb-subcart",
            "mentionKey": "SubCART_Monitoring",
            "workbookTitle": "SubCART Monitoring",
            "tabsSummary": "External",
            "tabNames": ["External"],
            "rowCount": 1,
            "headers": ["Date", "Client Type", "SQD0"],
            "rows": [{"_Tab": "External", "Date": "2026-01-10", "Client Type": "Mamamayan", "SQD0": "5"}],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/abcdef1234567890/edit",
            "spreadsheetId": "abcdef1234567890",
            "connectionState": "Connected",
            "accessScope": "admin",
            "lastSyncedAt": "2026-02-01T00:00:00Z",
        },
    ]


def test_spell_normalizer_fixes_common_typos_and_preserves_safe_words() -> None:
    """Fixes command/analytics/clinical typos while leaving @Mentions, acronyms, and proper names intact."""
    assert "dashboard" in normalize_domain_spelling("make a dashbord for @Form_4_Residential")
    assert "@Form_4_Residential" in normalize_domain_spelling("make a dashbord for @Form_4_Residential")
    assert "chart" in normalize_domain_spelling("bar chrat of demograpics")
    assert "demographics" in normalize_domain_spelling("bar chrat of demograpics")
    assert "patients" in normalize_domain_spelling("how mny femael pateints")
    assert "female" in normalize_domain_spelling("how mny femael pateints")
    assert "occupancy" in normalize_domain_spelling("check occupncy and forcast")
    assert "forecast" in normalize_domain_spelling("check occupncy and forcast")

    # Safety: never mangle valid English words, TRC acronyms, or mid-sentence surnames
    assert normalize_domain_spelling("Show RARA and OPCR cases for Santos and Reyes") == (
        "Show RARA and OPCR cases for Santos and Reyes"
    )
    assert normalize_domain_spelling("form date care make male") == "form date care make male"

    # Tagalog typo bridge
    assert "male" in normalize_bilingual_query("Ilan ang lalki sa @Form_4_Residential?")


def test_misspelled_dashboard_chart_and_count_hit_zero_token_fast_path() -> None:
    """Misspelled dashboard, single chart, and count queries still trigger 0-token Python fast paths."""
    assert is_dashboard_request("make a dashbaord") is True
    assert SheetService.is_chart_request("bar chrat by sex") is True

    intent = SheetQueryIntent.from_query("check anomalys and occupncy forcast")
    assert intent.wants_anomalies is True
    assert intent.wants_forecast is True
    assert intent.wants_db_specific is True

    prev = sheet_service.get_cached_workbooks()
    sheet_service.set_cached_workbooks(_sample_workbooks())
    try:
        # 1. Misspelled dashboard request -> 0-token Python dashboard
        dash_hit = try_direct_fast_answer(
            svc=sheet_service,
            prompt="make a dashbord for Form 4 Residntial",
            role="admin",
        )
        assert dash_hit is not None
        assert dash_hit.source == "python_dashboard"
        assert "```dashboard" in dash_hit.text

        # 2. Misspelled count + misspelled workbook title -> 0-token Python count
        count_hit = try_direct_fast_answer(
            svc=sheet_service,
            prompt="how mny femael pateints in Form 4 Residntial?",
            role="admin",
        )
        assert count_hit is not None
        assert count_hit.source == "python_exact_count"
        assert "1" in count_hit.text
        assert "female" in count_hit.text.lower()

        # 3. Misspelled single chart request -> 0-token Python chart
        chart_hit = try_direct_fast_answer(
            svc=sheet_service,
            prompt="pie chrat of sex in @Form_4_Residential",
            role="admin",
        )
        assert chart_hit is not None
        assert chart_hit.source == "python_single_chart"
        assert "```chart" in chart_hit.text

        # 4. Misspelled column name & filter value in Python query tool
        tool_res = run_filtered_sheet_query(
            svc=sheet_service,
            role="admin",
            workbook_key="Form_4_Residential",
            filters={"Provice": "La Unoin", "Sex": "Female"},
        )
        assert tool_res["row_count"] == 1

        # 5. Misspelled workbook title matches SubCART
        matched_titles = SheetService._match_workbooks_by_title(
            "show Subcrt Monitroing", _sample_workbooks()
        )
        assert len(matched_titles) == 1
        assert matched_titles[0]["mentionKey"] == "SubCART_Monitoring"
    finally:
        sheet_service.set_cached_workbooks(prev)
