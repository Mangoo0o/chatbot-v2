"""RBAC-safe Python tool suite exposing HAMAKA app/ capabilities to local Ollama tool-calling models."""

from __future__ import annotations

from collections import Counter
from typing import Any

from app.hamaka_knowledge import retrieve_reference_context_with_ids
from app.knowledge_service import knowledge_service
from app.ml_clinical_risk import (
    build_anomaly_and_kmg_audit_lines,
    build_disengagement_risk_lines,
)
from app.ml_forecasting import (
    build_graduation_and_bed_forecast_lines,
    build_pharmacy_inventory_forecast_lines,
    build_time_series_forecast_lines,
)
from app.ml_types import sanitize_cell_label
from app.person_service_summary import (
    build_structured_service_summary_dict,
    format_grounded_row_with_services,
    sort_person_rows_chronologically,
)
from app.python_query_tool import (
    _resolve_column_name,
    _row_matches_filter,
    build_daily_clinical_pulse,
    run_filtered_sheet_query,
)
from app.reference_docs_service import reference_docs_service
from app.security_guard import MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN
from app.sheet_analytics import (
    _filter_rows_by_time,
    _get_ml_adapters,
    compact_header_label,
    extract_query_time_filter,
    match_institutional_database,
    parse_full_date,
)
from app.sheets_service import SheetService, UserSheetAccessPolicy
from app.trc_terminologies import (
    build_db_specific_analytics_lines,
    build_db_terminology_profile_lines,
)
from app.trc_worksheet_graph import (
    build_worksheet_relational_graph_lines,
    decode_ccf_number,
)

_ADMIN_TOOL_ROW_CAP = 40


def build_ollama_tools() -> list[dict[str, Any]]:
    """Returns OpenAI/Ollama-compatible tool schemas giving local models full RBAC-safe access to app/."""
    return [
        {
            "type": "function",
            "function": {
                "name": "query_sheet_analytics",
                "description": (
                    "Run exact read-only Python aggregations, multi-column filters, group-by breakdowns, "
                    "numeric stats (sum/avg/median/min/max), period comparisons, and optional exact matching "
                    "rows on an RBAC-permitted connected Google Sheet."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "workbook_key": {
                            "type": "string",
                            "description": "Workbook mentionKey or title (e.g., Form_4_Residential, PWUDs_Dashboard).",
                        },
                        "filters": {
                            "type": "object",
                            "description": "Optional column filters (e.g., {\"Sex\": \"Female\", \"Municipality\": \"San Fernando\"}).",
                        },
                        "time_filter": {
                            "type": "string",
                            "description": "Optional period filter (e.g., '2026', 'Q1 2026', 'March 2026', 'this month').",
                        },
                        "group_by": {
                            "type": "string",
                            "description": "Optional column to group counts by (e.g., 'Municipality', 'Phase', 'Status').",
                        },
                        "numeric_column": {
                            "type": "string",
                            "description": "Optional numeric column for sum/avg/median/min/max (e.g., 'Age', 'Price').",
                        },
                        "compare_period_a": {
                            "type": "string",
                            "description": "Optional baseline period for comparison.",
                        },
                        "compare_period_b": {
                            "type": "string",
                            "description": "Optional target period for comparison.",
                        },
                        "include_matching_rows": {
                            "type": "boolean",
                            "description": "Set true to also return verbatim matching rows when names are permitted.",
                        },
                    },
                    "required": ["workbook_key"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_trc_knowledge",
                "description": (
                    "Search DOH-TRCLU official reference manuals (2026 Pricelist, Citizen's Charter, "
                    "DA/KMG Guidelines, OPCR Metadata, Manual Book II, CSM), Admin Verified Rules, "
                    "Admin Uploaded PDFs/DOCX, and TRC Institutional Database terminologies (#1-#14)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Topic, policy, fee, service, or rule to search for.",
                        },
                        "db_number": {
                            "type": "integer",
                            "description": "Optional TRC Institutional Database number (1-14) for official terminology profile.",
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_clinical_ml_analytics",
                "description": (
                    "Run HAMAKA's built-in Python ML & institutional analytics on RBAC-permitted sheets: "
                    "'forecast' (time-series census, graduations/beds, pharmacy stock/expiry), "
                    "'risk_audit' (disengagement risk, MAD/IQR anomalies, KMG audit), "
                    "'trc_database' (DB #1-#14 specialized analytics: OPCR, SubCART, MAIFIP, Yakap, CCF), "
                    "'worksheet_graph' (cross-sheet linkages), or 'clinical_pulse' (live operational alerts)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "analysis_type": {
                            "type": "string",
                            "enum": [
                                "forecast",
                                "risk_audit",
                                "trc_database",
                                "worksheet_graph",
                                "clinical_pulse",
                            ],
                            "description": "Which built-in Python ML/TRC analytics engine to execute.",
                        },
                        "workbook_key": {
                            "type": "string",
                            "description": "Target workbook mentionKey or title (optional for clinical_pulse / worksheet_graph).",
                        },
                    },
                    "required": ["analysis_type"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "decode_ccf_or_list_sheets",
                "description": (
                    "Decode an official TRCLU Client Casefile Folder (CCF) number (e.g., 03-2026-03-001M) "
                    "and/or list all Google Sheets permitted for the current user with exact mention keys, "
                    "column headers, row counts, and privacy access modes."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ccf_code": {
                            "type": "string",
                            "description": "Optional TRCLU CCF code to decode (e.g., 03-2026-03-001M).",
                        },
                    },
                },
            },
        },
    ]


def _resolve_permitted_workbook(
    svc: SheetService,
    *,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
    workbook_key: str,
) -> tuple[dict[str, Any], Any] | None:
    safe_wbs, prepared_wbs, _ = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    if not safe_wbs or len(safe_wbs) != len(prepared_wbs):
        return None
    target = (workbook_key or "").strip().lstrip("@").lower()
    if not target:
        return (safe_wbs[0], prepared_wbs[0]) if len(safe_wbs) == 1 else None
    for wb, prep in zip(safe_wbs, prepared_wbs):
        mk = str(wb.get("mentionKey", "")).strip().lower()
        title = str(wb.get("workbookTitle", "")).strip().lower()
        if target in {mk, title} or target in mk or target in title:
            return wb, prep
    return None


def _format_compact_tool_row(row: dict[str, str], schema: Any, *, names_only: bool) -> str:
    return format_grounded_row_with_services(
        row, schema, names_only=names_only, max_val_len=44
    )


def _exec_query_sheet_analytics(
    arguments: dict[str, Any],
    *,
    svc: SheetService,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
) -> dict[str, Any]:
    workbook_key = str(arguments.get("workbook_key") or "")
    raw_filters = arguments.get("filters")
    filters = raw_filters if isinstance(raw_filters, dict) else None
    time_filter = str(arguments.get("time_filter") or "")
    group_by = str(arguments.get("group_by") or "")
    numeric_column = str(arguments.get("numeric_column") or "")
    compare_a = str(arguments.get("compare_period_a") or "")
    compare_b = str(arguments.get("compare_period_b") or "")
    include_rows = bool(arguments.get("include_matching_rows", False))

    result = run_filtered_sheet_query(
        svc=svc,
        role=role,
        workbook_key=workbook_key,
        filters=filters,
        time_filter=time_filter,
        group_by=group_by,
        numeric_column=numeric_column,
        compare_period_a=compare_a,
        compare_period_b=compare_b,
        access_policy=access_policy,
    )
    if not include_rows or result.get("error"):
        return result

    resolved = _resolve_permitted_workbook(
        svc, role=role, access_policy=access_policy, workbook_key=workbook_key
    )
    if resolved is None:
        return result
    wb, prep = resolved
    # Strict RBAC: NEVER return individual rows when _namesRedacted is active
    if wb.get("_namesRedacted"):
        return result

    schema = prep.schema
    rows = list(prep.active_rows)
    names_only = bool(wb.get("_namesOnly"))
    if not names_only:
        if filters:
            for raw_col, raw_val in list(filters.items())[:6]:
                col_name = _resolve_column_name(schema.headers, str(raw_col))
                val_str = str(raw_val or "").strip()
                if not col_name or not val_str:
                    continue
                is_sex = bool(schema.sex_col and col_name == schema.sex_col)
                rows = [
                    r
                    for r in rows
                    if _row_matches_filter(
                        r, col_name, val_str, is_sex_col=is_sex, schema=schema
                    )
                ]
        if time_filter.strip():
            tf = extract_query_time_filter(time_filter)
            if tf.is_active and schema.date_cols:
                rows, _ = _filter_rows_by_time(rows, schema.date_cols, tf)

    is_admin = bool(
        (access_policy is not None and access_policy.is_admin)
        or (access_policy is None and (role or "user").strip().lower() == "admin")
    )
    row_cap = _ADMIN_TOOL_ROW_CAP if is_admin else MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN
    ordered_rows = (
        sort_person_rows_chronologically(rows, schema) if not names_only else rows
    )
    formatted_rows = [
        line
        for r in ordered_rows[:row_cap]
        if (line := _format_compact_tool_row(r, schema, names_only=names_only))
    ]
    out = dict(result)
    out["matching_rows"] = formatted_rows
    out["matching_rows_shown"] = len(formatted_rows)
    out["matching_rows_total"] = len(rows)
    if not names_only and rows:
        svc_summary = build_structured_service_summary_dict(
            rows, schema, all_workbook_rows=prep.active_rows
        )
        if (
            svc_summary.get("services_received")
            or svc_summary.get("services_with_zero_entries")
            or svc_summary.get("text_services_breakdown")
        ):
            out["service_summary"] = svc_summary
    if len(rows) > len(formatted_rows):
        out["omitted_rows_note"] = (
            f"{len(rows) - len(formatted_rows)} additional row(s) omitted; NEVER invent names for omitted rows."
        )
    return out


def _exec_search_trc_knowledge(
    arguments: dict[str, Any],
    *,
    svc: SheetService,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
) -> dict[str, Any]:
    query = str(arguments.get("query") or "").strip()
    raw_db = arguments.get("db_number")
    safe_wbs, _, _ = svc._get_role_bundle(role=role, access_policy=access_policy)
    permitted_keys = frozenset(
        str(wb.get("mentionKey", "")).strip().lower()
        for wb in safe_wbs
        if wb.get("mentionKey")
    )

    verified_hits = knowledge_service.retrieve_dynamic_matches(
        query=query,
        role=role,
        active_workbook_keys=permitted_keys,
        limit=4,
    )
    verified_payload = [
        {
            "title": sanitize_cell_label(item.title, 100),
            "type": item.entry_type,
            "verified_answer": sanitize_cell_label(item.verified_answer, 600),
        }
        for _score, item in verified_hits
    ]

    uploaded_excerpt, uploaded_ids = reference_docs_service.retrieve_for_role(
        query=query,
        role=role,
        max_chunks=2,
        max_chars_per_chunk=1400,
    )
    corpus_excerpt, corpus_ids = retrieve_reference_context_with_ids(
        query=query,
        max_sections=2,
        max_chars_per_section=2000,
    )

    out: dict[str, Any] = {
        "query": sanitize_cell_label(query, 160),
        "verified_rules": verified_payload,
        "uploaded_docs_excerpt": uploaded_excerpt[:2800],
        "uploaded_doc_ids": list(uploaded_ids),
        "reference_manuals_excerpt": corpus_excerpt[:3600],
        "reference_manual_ids": list(corpus_ids),
    }
    if isinstance(raw_db, int) and 1 <= raw_db <= 14:
        out["terminology_profile"] = build_db_terminology_profile_lines(raw_db)
    return out


def _collect_ym_and_quarter_counts(
    rows: list[dict[str, str]], date_cols: tuple[str, ...]
) -> tuple[Counter[str], Counter[str]]:
    ym_counts: Counter[str] = Counter()
    q_counts: Counter[str] = Counter()
    if not date_cols:
        return ym_counts, q_counts
    primary_date = date_cols[0]
    for r in rows:
        dt = parse_full_date(str(r.get(primary_date, "") or ""))
        if dt is None:
            continue
        ym_counts[f"{dt.year:04d}-{dt.month:02d}"] += 1
        q_num = ((dt.month - 1) // 3) + 1
        q_counts[f"{dt.year:04d}-Q{q_num}"] += 1
    return ym_counts, q_counts


def _exec_run_clinical_ml_analytics(
    arguments: dict[str, Any],
    *,
    svc: SheetService,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
) -> dict[str, Any]:
    analysis_type = str(arguments.get("analysis_type") or "").strip().lower()
    workbook_key = str(arguments.get("workbook_key") or "").strip()

    if analysis_type == "clinical_pulse":
        alerts = build_daily_clinical_pulse(
            svc=svc, role=role, access_policy=access_policy
        )
        return {
            "ok": True,
            "analysis_type": "clinical_pulse",
            "alerts": alerts,
        }

    if analysis_type == "worksheet_graph":
        safe_wbs, _, _ = svc._get_role_bundle(role=role, access_policy=access_policy)
        non_redacted = [
            wb for wb in safe_wbs if not wb.get("_namesRedacted") and not wb.get("_namesOnly")
        ]
        if not non_redacted:
            return {
                "ok": True,
                "analysis_type": "worksheet_graph",
                "lines": [
                    "Cross-workbook entity graph requires full access on at least one permitted sheet."
                ],
            }
        lines = build_worksheet_relational_graph_lines(non_redacted, _get_ml_adapters())
        return {
            "ok": True,
            "analysis_type": "worksheet_graph",
            "lines": lines[:30],
        }

    resolved = _resolve_permitted_workbook(
        svc, role=role, access_policy=access_policy, workbook_key=workbook_key
    )
    if resolved is None:
        return {
            "ok": False,
            "error": f"No permitted workbook matched '{sanitize_cell_label(workbook_key, 48)}'.",
        }
    wb, prep = resolved
    wb_title = sanitize_cell_label(wb.get("workbookTitle", "Workbook"), 64) or "Workbook"
    if wb.get("_namesOnly"):
        return {
            "ok": False,
            "workbook": wb_title,
            "error": "Names-Only access restricts dates, demographics, and ML analytics columns.",
        }

    schema = prep.schema
    rows = list(prep.active_rows)
    headers = list(schema.headers)
    adapters = _get_ml_adapters()
    primary_date = schema.date_cols[0] if schema.date_cols else None
    admitted_col = next(
        (c for c in schema.date_cols if "admit" in c.lower()),
        primary_date,
    )
    db_spec = match_institutional_database(
        workbook_title=str(wb.get("workbookTitle", "")),
        mention_key=str(wb.get("mentionKey", "")),
        headers=headers,
        tab_names=wb.get("tabNames") or (),
    )
    db_num = db_spec.db_number if db_spec is not None else None
    is_redacted = bool(wb.get("_namesRedacted"))
    safe_name_col = None if is_redacted else schema.primary_name

    lines: list[str] = []
    if analysis_type == "forecast":
        ym_counts, q_counts = _collect_ym_and_quarter_counts(rows, schema.date_cols)
        lines.extend(build_time_series_forecast_lines(ym_counts, q_counts))
        if not is_redacted:
            lines.extend(
                build_graduation_and_bed_forecast_lines(
                    rows, headers, (safe_name_col, primary_date, admitted_col), adapters
                )
            )
        lines.extend(
            build_pharmacy_inventory_forecast_lines(
                rows, headers, primary_date, adapters
            )
        )
    elif analysis_type == "risk_audit":
        if not is_redacted:
            lines.extend(
                build_disengagement_risk_lines(
                    rows, headers, (safe_name_col, primary_date), adapters, db_number=db_num
                )
            )
        lines.extend(
            build_anomaly_and_kmg_audit_lines(
                rows, headers, (safe_name_col, primary_date, admitted_col), adapters
            )
        )
    elif analysis_type == "trc_database":
        if db_num is not None:
            lines.extend(
                build_db_specific_analytics_lines(
                    db_num,
                    rows,
                    headers,
                    (safe_name_col, primary_date, admitted_col),
                    adapters,
                )
            )
            lines.extend(build_db_terminology_profile_lines(db_num))
    else:
        return {
            "ok": False,
            "error": f"Unsupported analysis_type '{sanitize_cell_label(analysis_type, 32)}'.",
        }

    return {
        "ok": True,
        "analysis_type": analysis_type,
        "workbook": wb_title,
        "db_number": db_num,
        "lines": lines[:35] if lines else ["No specialized ML findings triggered for this sheet."],
    }


def _exec_decode_ccf_or_list_sheets(
    arguments: dict[str, Any],
    *,
    svc: SheetService,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
) -> dict[str, Any]:
    ccf_raw = str(arguments.get("ccf_code") or "").strip()
    decoded = decode_ccf_number(ccf_raw) if ccf_raw else None
    decoded_dict: dict[str, Any] | None = None
    if decoded is not None:
        decoded_dict = {
            "raw_ccf": decoded.raw_ccf,
            "prefix_code": decoded.prefix_code,
            "program": decoded.program,
            "year": decoded.year,
            "month": decoded.month,
            "sequence": decoded.sequence,
            "dorm_sex_suffix": decoded.dorm_sex_suffix,
        }

    safe_wbs, prepared_wbs, _ = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    sheets_out: list[dict[str, Any]] = []
    for wb, prep in zip(safe_wbs, prepared_wbs):
        access_mode = (
            "names_only"
            if wb.get("_namesOnly")
            else ("other_info_only" if wb.get("_namesRedacted") else "full")
        )
        db_spec = match_institutional_database(
            workbook_title=str(wb.get("workbookTitle", "")),
            mention_key=str(wb.get("mentionKey", "")),
            headers=prep.schema.headers,
            tab_names=wb.get("tabNames") or (),
        )
        sheets_out.append(
            {
                "mention_key": str(wb.get("mentionKey", "")),
                "workbook_title": sanitize_cell_label(wb.get("workbookTitle", ""), 64),
                "active_row_count": len(prep.active_rows),
                "headers": [
                    compact_header_label(h, 28)
                    for h in prep.schema.headers[:14]
                    if h != "_Anon_Person_Id"
                ],
                "access_mode": access_mode,
                "trc_db_number": db_spec.db_number if db_spec is not None else None,
            }
        )

    return {
        "decoded_ccf": decoded_dict,
        "permitted_sheets": sheets_out,
    }


def execute_ollama_tool(
    *,
    tool_name: str,
    arguments: dict[str, Any] | str | None,
    svc: SheetService,
    role: str,
    access_policy: UserSheetAccessPolicy | None = None,
) -> dict[str, Any]:
    """Safely dispatches an Ollama tool call to HAMAKA's RBAC-filtered Python engines."""
    parsed_args: dict[str, Any]
    if isinstance(arguments, dict):
        parsed_args = arguments
    elif isinstance(arguments, str):
        import json

        try:
            loaded = json.loads(arguments)
            parsed_args = loaded if isinstance(loaded, dict) else {}
        except json.JSONDecodeError:
            parsed_args = {}
    else:
        parsed_args = {}

    name = (tool_name or "").strip()
    if name == "query_sheet_analytics":
        return _exec_query_sheet_analytics(
            parsed_args, svc=svc, role=role, access_policy=access_policy
        )
    if name == "search_trc_knowledge":
        return _exec_search_trc_knowledge(
            parsed_args, svc=svc, role=role, access_policy=access_policy
        )
    if name == "run_clinical_ml_analytics":
        return _exec_run_clinical_ml_analytics(
            parsed_args, svc=svc, role=role, access_policy=access_policy
        )
    if name == "decode_ccf_or_list_sheets":
        return _exec_decode_ccf_or_list_sheets(
            parsed_args, svc=svc, role=role, access_policy=access_policy
        )
    return {"error": f"Unknown tool '{sanitize_cell_label(name, 48)}'."}
