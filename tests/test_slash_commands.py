"""Tests for all 21 analytical, visual, clinical, and policy slash commands + typo tolerance + RBAC isolation."""

from __future__ import annotations

from typing import Any

from app.fast_responder import try_direct_fast_answer
from app.gemini_service import ChatStreamRequestContext, _resolve_effective_model
from app.sheets_service import SheetService, sheet_service
from app.slash_commands import SLASH_COMMAND_SPECS, parse_slash_command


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
    ]


def test_all_21_slash_commands_parse_cleanly_and_exclude_admin_commands() -> None:
    """All 21 analytical/visual/clinical/policy commands parse deterministically; workspace/admin commands excluded."""
    assert len(SLASH_COMMAND_SPECS) == 21
    for excluded in ("link-sheet", "sync-sheet", "verify", "rules"):
        assert excluded not in SLASH_COMMAND_SPECS
        assert parse_slash_command(f"/{excluded}") is None

    for cmd in SLASH_COMMAND_SPECS:
        parsed = parse_slash_command(f"/{cmd} @Form_4_Residential")
        assert parsed is not None
        assert parsed.command == cmd
        assert "@Form_4_Residential" in parsed.expanded_prompt

    # Aliases and typos resolve cleanly
    assert parse_slash_command("/dashbord @Form_4_Residential").command == "dashboard"
    assert parse_slash_command("/forcast @Form_4_Residential").command == "forecast"
    assert parse_slash_command("/anomalys @Form_4_Residential").command == "anomaly"
    assert parse_slash_command("/graph pie sex").command == "chart"
    assert parse_slash_command("/fees").command == "pricelist"


def test_slash_commands_zero_token_execution_model_escalation_and_rbac() -> None:
    """Tests 0-token /dashboard, /demographics, /trends, /chart, /pulse + Auto-Smart escalation + RBAC isolation."""
    prev = sheet_service.get_cached_workbooks()
    sheet_service.set_cached_workbooks(_sample_workbooks())
    try:
        # 1. /dashboard -> 0-token Python dashboard
        dash = try_direct_fast_answer(
            svc=sheet_service, prompt="/dashboard @Form_4_Residential", role="admin"
        )
        assert dash is not None
        assert dash.source == "python_dashboard"
        assert "```dashboard" in dash.text

        # 2. /demographics -> 0-token Demographics dashboard
        demo = try_direct_fast_answer(
            svc=sheet_service, prompt="/demographics @Form_4_Residential", role="admin"
        )
        assert demo is not None
        assert demo.source == "python_dashboard"
        assert "Demographics" in demo.text

        # 3. /chart pie sex -> 0-token single chart
        ch = try_direct_fast_answer(
            svc=sheet_service, prompt="/chart pie sex @Form_4_Residential", role="admin"
        )
        assert ch is not None
        assert ch.source == "python_single_chart"
        assert "```chart" in ch.text

        # 4. /pulse -> 0-token live Daily Clinical Pulse (Admin sees occupancy, User gets zero admin data)
        pulse_admin = try_direct_fast_answer(
            svc=sheet_service, prompt="/pulse", role="admin"
        )
        assert pulse_admin is not None
        assert pulse_admin.source == "python_pulse"
        assert "Occupancy" in pulse_admin.text

        pulse_user = try_direct_fast_answer(
            svc=sheet_service, prompt="/pulse", role="user"
        )
        assert pulse_user is not None
        assert "Occupancy" not in pulse_user.text

        # 5. Deep analytics commands (/forecast, /anomaly, /reconcile) escalate Auto-Smart router to gemini-3.5-flash
        for deep_cmd in ("/forecast", "/risk", "/anomaly", "/correlate", "/reconcile", "/compare"):
            ctx = ChatStreamRequestContext(
                prompt=f"{deep_cmd} @Form_4_Residential",
                role="admin",
                conversation_id="c-slash",
                model_name="auto",
                thinking_level="low",
            )
            assert _resolve_effective_model(ctx) == "gemini-3.5-flash"

        # 6. /pricelist builds policy prompt cleanly for regular users
        svc = SheetService()
        svc.set_cached_workbooks(_sample_workbooks())
        res = svc.build_system_instruction_with_metadata(role="user", query="/pricelist")
        assert "17,500" in res.prompt
        assert "Dela Cruz" not in res.prompt
    finally:
        sheet_service.set_cached_workbooks(prev)
