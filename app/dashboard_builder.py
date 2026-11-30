"""Deterministic Python multi-chart executive dashboard builder aligned to DOH-TRCLU Official Monthly Reports."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
import re
from typing import Any

from app.dashboard_demographics import (
    PROGRAM_COL_RE,
    build_monthly_trend_with_benchmark_chart,
    normalize_program_modality,
)
from app.dashboard_presets import (
    PresetResult,
    assign_grid_spans,
    build_base_kpis,
    build_demographics_preset,
    build_er_preset,
    build_konsulta_preset,
    build_laboratory_dfw_preset,
    build_opd_aftercare_preset,
    build_patient_navigation_preset,
    build_pharmacy_preset,
    build_residential_preset,
    build_social_class_preset,
    build_subcart_preset,
    entity_label,
    fill_generic_charts,
)
from app.spell_normalizer import normalize_domain_spelling
from app.security_guard import K_ANONYMITY_THRESHOLD, is_small_cell_suppressed
from app.sheet_analytics import (
    PreparedWorkbook,
    TimeFilter,
    WorkbookSchema,
    _collect_scope_clients,
    _filter_rows_by_time,
    _normalize_sex,
    extract_query_time_filter,
    has_person_identity_for_rows,
    match_institutional_database,
    parse_year_month,
    resolve_split_name_columns,
    sanitize_prompt_label,
)

# Strictly guards official TRC institutional database names ("PWUDs Dashboard", "Pharmacy Dashboard", "PHU Activities")
_DASHBOARD_REQUEST_RE = re.compile(
    r"(?:"
    r"(?<!pwuds[\s-])(?<!pwud[\s-])(?<!pharmacy[\s-])(?<!phu[\s-])(?<!activities[\s-])\bdashboards?\b"
    r"|\bmulti[\s-]*(?:chart|graph|panel)s?\b"
    r"|\b(?:multiple|several)\s+(?:charts?|graphs?|plots?)\b"
    r"|\bexecutive\s+(?:visual\s+)?overview\s+(?:charts?|graphs?|view)\b"
    r"|\bmonthly\s+(?:program\s+)?status\s+report\s+(?:charts?|graphs?|dashboard)\b"
    r")",
    re.IGNORECASE,
)

# Rejects pure policy/access/definition questions about a dashboard database unless paired with a creation verb
_KNOWLEDGE_ABOUT_DASHBOARD_RE = re.compile(
    r"^\s*(?:who\s+(?:has\s+access|encodes?|manages?|maintains?|updates?)|"
    r"what\s+(?:is|are)\s+(?:a|the)\b|explain\s+the\b|how\s+(?:do|does)\s+the\b)",
    re.IGNORECASE,
)
_DASHBOARD_ACTION_VERB_RE = re.compile(
    r"\b(?:make|build|create|generate|show|give|turn|visualize|plot|draw|render|display)\b",
    re.IGNORECASE,
)

# Triggers Gemini LLM custom-panel generation instead of the standard deterministic preset
_CUSTOM_DASHBOARD_CUES_RE = re.compile(
    r"(?:"
    r"\bcustom\b[^.!?\n]{0,30}\bdashboards?\b"
    r"|\bwith\s+only\b"
    r"|\bonly\s+(?:a\s+)?(?:forecast\w*|risk|anomal\w*|correlat\w*)"
    r"|\b(?:dropout\s+risk|disengagement\s+risk|at[\s-]*risk|survival|kaplan)\b"
    r"|\b(?:anomal\w*|outliers?|kmg\s+audit)\b"
    r"|\b(?:correlat\w*|co[\s-]*occur(?:rence)?|cramer'?s?)\b"
    r"|\b(?:forecast\w*|predict\w*|projections?)\b"
    r"|\b(?:reconcil\w*|continuum|funnel|caseload\s+equity|gini)\b"
    r")",
    re.IGNORECASE,
)

# Optional report focus cues matching the two official PDFs
_DEMOGRAPHICS_FOCUS_RE = re.compile(
    r"\b(?:demographics?|demographic\s+profile|civil\s+status|educational\s+attainment|religion|case\s+category|age\s+group)\b",
    re.IGNORECASE,
)
_TRENDS_FOCUS_RE = re.compile(
    r"\b(?:monthly\s+trends?|service\s+trends?|year[\s-]*over[\s-]*year|vs\.?\s+previous\s+year|monthly\s+statistics\s+trends?)\b",
    re.IGNORECASE,
)

_WHITESPACE_RE = re.compile(r"\s+")
_INLINE_MENTION_RE = re.compile(r"(?<![\w.])@[a-zA-Z0-9_-]+")
_NEGATED_SEX_RE = re.compile(
    r"\b(?:non[\s-]*|not\s+|excluding\s+|without\s+|except\s+)(?:males?|females?|men|women)\b",
    re.IGNORECASE,
)
_SEX_FILTER_RE = re.compile(r"\b(males?|females?|men|women)\b", re.IGNORECASE)
_MAX_DASHBOARD_JSON_BYTES = 96_000

# Canonical Monthly Statistics Trends headers per DB (Monthly v4-18.pdf Pages 4-7)
_DB_TREND_TITLES: dict[int, str] = {
    3: "Medical Detoxification & ER Admissions",
    4: "YAKAP",
    5: "OPD & Aftercare Active Clients",
    6: "Residential Active Patients",
    7: "Patient Navigation",
    8: "Drug Test",
    10: "Social Classification",
}


def is_dashboard_request(query: str) -> bool:
    """Returns True when the user explicitly requests a multi-graph dashboard (guarding TRC DB titles & policy Qs)."""
    normalized = _WHITESPACE_RE.sub(" ", normalize_domain_spelling(query or ""))
    if not normalized:
        return False
    if _KNOWLEDGE_ABOUT_DASHBOARD_RE.search(normalized) and not _DASHBOARD_ACTION_VERB_RE.search(
        normalized
    ):
        return False
    return bool(_DASHBOARD_REQUEST_RE.search(normalized))


def is_custom_dashboard_request(query: str) -> bool:
    """Returns True when a dashboard prompt asks for custom ML/forecast/risk/anomaly/correlation panels."""
    normalized = _WHITESPACE_RE.sub(" ", normalize_domain_spelling(query or ""))
    return bool(is_dashboard_request(normalized) and _CUSTOM_DASHBOARD_CUES_RE.search(normalized))


def _extract_single_sex(text: str) -> str | None:
    """Extracts an unambiguous non-negated sex filter ('Male' | 'Female') from a single prompt string."""
    stripped = _INLINE_MENTION_RE.sub(" ", normalize_domain_spelling(text or ""))
    stripped = _NEGATED_SEX_RE.sub(" ", stripped)
    matches = {
        "Male" if m.lower() in {"male", "males", "men"} else "Female"
        for m in _SEX_FILTER_RE.findall(stripped)
    }
    return next(iter(matches)) if len(matches) == 1 else None


def extract_explicit_sex_filter(
    query: str,
    fallback_queries: Sequence[str] = (),
) -> str | None:
    """Resolves explicit single-sex filter from current query, falling back newest-first across follow-up turns."""
    primary = _extract_single_sex(query)
    if primary is not None:
        return primary
    for prev in reversed(fallback_queries):
        inherited = _extract_single_sex(prev)
        if inherited is not None:
            return inherited
    return None


def _format_dashboard_title(wb_title: str, *, wants_demographics: bool = False) -> str:
    if wants_demographics:
        return f"{wb_title} — Demographics"
    if wb_title.lower().endswith("dashboard"):
        return wb_title
    return f"{wb_title} Dashboard"


def _format_kpi_value(val: int | float, value_format: str) -> str:
    if value_format == "currency":
        return f"₱{float(val):,.2f}"
    if value_format == "percent":
        return f"{float(val):.1f}%"
    return f"{val:,}"


_CHRONOLOGICAL_CHART_TITLES = frozenset(
    {
        "yakap",
        "drug test",
        "patient navigation",
        "social classification",
        "drug dependency examination",
        "medical detoxification",
        "alcohol brief intervention",
        "psychological examination",
    }
)


def _is_chronological_chart(chart: dict[str, Any]) -> bool:
    if chart.get("chartType") in {"line", "area"} or chart.get("referenceLine"):
        return True
    low = str(chart.get("title", "")).lower()
    return (
        low in _CHRONOLOGICAL_CHART_TITLES
        or "monthly" in low
        or "trend" in low
    )


def _build_single_workbook_view(
    wb: dict[str, Any],
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    db_number: int | None,
    scope_label: str,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
    wants_demographics: bool = False,
) -> dict[str, Any]:
    """Builds {subtitle, kpis, charts} for one RBAC-filtered workbook row subset aligned to DOH-TRCLU PDFs."""
    wb_title = sanitize_prompt_label(wb.get("workbookTitle", "Workbook"), 64) or "Workbook"
    if not rows:
        return {
            "subtitle": f"{wb_title} · {scope_label} (0 active records)",
            "kpis": [{"label": "Active Records", "value": "0"}],
            "charts": [],
        }

    if wants_demographics or db_number == 1:
        preset = build_demographics_preset(rows, schema, db_number)
    elif db_number == 6:
        preset = build_residential_preset(rows, schema, all_rows=all_rows)
    elif db_number == 5:
        preset = build_opd_aftercare_preset(rows, schema, all_rows=all_rows)
    elif db_number == 3:
        preset = build_er_preset(rows, schema, all_rows=all_rows)
    elif db_number == 4:
        preset = build_konsulta_preset(rows, schema, all_rows=all_rows)
    elif db_number == 7:
        preset = build_patient_navigation_preset(rows, schema, all_rows=all_rows)
    elif db_number == 8:
        preset = build_laboratory_dfw_preset(rows, schema, all_rows=all_rows)
    elif db_number == 2:
        preset = build_subcart_preset(rows, schema, all_rows=all_rows)
    elif db_number == 10:
        preset = build_social_class_preset(rows, schema, all_rows=all_rows)
    elif db_number == 13:
        preset = build_pharmacy_preset(rows, schema, all_rows=all_rows)
    else:
        preset = PresetResult(kpis=build_base_kpis(rows, schema, db_number), charts=[])

    final_charts = fill_generic_charts(
        rows, schema, preset, all_rows=all_rows, min_target=4, max_charts=8
    )
    kpis = list(preset.kpis)
    if len(kpis) < 4:
        top_chart = next(
            (
                c
                for c in final_charts
                if c.get("chartType") in {"bar", "pie"}
                and c.get("data")
                and not _is_chronological_chart(c)
            ),
            None,
        )
        if top_chart is not None:
            top_pt = max(
                (pt for pt in top_chart["data"] if isinstance(pt.get("value"), (int, float))),
                key=lambda pt: float(pt["value"]),
                default=None,
            )
            if top_pt is not None:
                top_lbl = str(top_pt.get("label", ""))[:18]
                kpi_lbl = f"Top: {top_lbl}"
                val_raw = top_pt.get("value")
                if (
                    top_lbl
                    and isinstance(val_raw, (int, float))
                    and val_raw > 0
                    and all(k["label"] != kpi_lbl for k in kpis)
                ):
                    kpis.append(
                        {
                            "label": kpi_lbl,
                            "value": _format_kpi_value(
                                val_raw, str(top_chart.get("valueFormat", "number"))
                            ),
                        }
                    )
    return {
        "subtitle": f"{wb_title} · {scope_label} ({len(rows):,} active records)",
        "kpis": kpis[:4],
        "charts": final_charts,
    }


def _extract_distinct_years(rows: list[dict[str, str]], schema: WorkbookSchema) -> list[str]:
    primary_date = schema.primary_date
    if not primary_date:
        return []
    years = {
        yr
        for r in rows
        for yr, _mo in (parse_year_month(str(r.get(primary_date, ""))),)
        if yr
    }
    return sorted(years)[-4:]


def _build_single_workbook_slicers(
    wb: dict[str, Any],
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    db_number: int | None,
    scope_label: str,
    *,
    all_rows: Sequence[dict[str, str]],
    explicit_sex: str | None,
    time_filter: TimeFilter,
    wants_demographics: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Pre-computes client-side Program, Sex, Year, and Combined Sex|Year slices."""
    slicers: list[dict[str, Any]] = []
    slices: dict[str, dict[str, Any]] = {}

    # 1. Program slicer (Residential / OPD / Aftercare) when workbook covers multiple modalities (DB #1 / #5)
    prog_col = next((h for h in schema.headers if PROGRAM_COL_RE.search(h)), None)
    prog_vals: list[str] = []
    if prog_col and rows:
        prog_counts: Counter[str] = Counter()
        for r in rows:
            p = normalize_program_modality(r.get(prog_col, ""))
            if p in {"Residential", "OPD", "Aftercare"}:
                prog_counts[p] += 1
        prog_vals = [p for p in ("Residential", "OPD", "Aftercare") if prog_counts.get(p, 0) > 0]
        if len(prog_vals) >= 2:
            slicers.append(
                {
                    "group": "program",
                    "label": "Program",
                    "options": [
                        {"id": "all", "label": "All Programs"},
                        *[{"id": p, "label": p} for p in prog_vals],
                    ],
                }
            )
            for p_val in prog_vals:
                p_rows = [r for r in rows if normalize_program_modality(r.get(prog_col, "")) == p_val]
                p_db = 6 if p_val == "Residential" else 5
                slices[f"program={p_val}"] = _build_single_workbook_view(
                    wb,
                    p_rows,
                    schema,
                    p_db if not wants_demographics else (6 if p_val == "Residential" else db_number),
                    f"{scope_label} · {p_val}",
                    all_rows=p_rows,
                    wants_demographics=wants_demographics,
                )

    sex_col = schema.sex_col
    sex_values: list[str] = []
    if sex_col and not explicit_sex and rows:
        sex_counts = Counter(_normalize_sex(str(r.get(sex_col, ""))) for r in rows)
        sex_values = [s for s in ("Male", "Female") if sex_counts.get(s, 0) > 0]
        if len(sex_values) >= 2:
            slicers.append(
                {
                    "group": "sex",
                    "label": "Gender",
                    "options": [
                        {"id": "all", "label": "All"},
                        *[{"id": s, "label": s} for s in sex_values],
                    ],
                }
            )
            for s_val in sex_values:
                sub_rows = [
                    r for r in rows if _normalize_sex(str(r.get(sex_col, ""))) == s_val
                ]
                slices[f"sex={s_val}"] = _build_single_workbook_view(
                    wb,
                    sub_rows,
                    schema,
                    db_number,
                    f"{scope_label} · {s_val}",
                    all_rows=[
                        r for r in all_rows if _normalize_sex(str(r.get(sex_col, ""))) == s_val
                    ],
                    wants_demographics=wants_demographics,
                )

    year_values: list[str] = []
    if not time_filter.year and rows and len(slicers) < 3:
        year_values = _extract_distinct_years(rows, schema)
        if len(year_values) >= 2:
            slicers.append(
                {
                    "group": "year",
                    "label": "Year",
                    "options": [
                        {"id": "all", "label": "All Years"},
                        *[{"id": yr, "label": yr} for yr in year_values],
                    ],
                }
            )
            for yr in year_values:
                yr_rows, _ = _filter_rows_by_time(rows, schema.date_cols, TimeFilter(year=yr))
                if yr_rows:
                    slices[f"year={yr}"] = _build_single_workbook_view(
                        wb,
                        yr_rows,
                        schema,
                        db_number,
                        f"Year {yr}",
                        all_rows=all_rows,
                        wants_demographics=wants_demographics,
                    )

    if prog_col and len(prog_vals) >= 2 and sex_col and sex_values:
        for p_val in prog_vals:
            for s_val in sex_values:
                ps_rows = [
                    r
                    for r in rows
                    if normalize_program_modality(r.get(prog_col, "")) == p_val
                    and _normalize_sex(str(r.get(sex_col, ""))) == s_val
                ]
                if ps_rows:
                    p_db = 6 if p_val == "Residential" else (5 if not wants_demographics else db_number)
                    slices[f"program={p_val}|sex={s_val}"] = _build_single_workbook_view(
                        wb,
                        ps_rows,
                        schema,
                        p_db,
                        f"{p_val} · {s_val}",
                        all_rows=ps_rows,
                        wants_demographics=wants_demographics,
                    )

    if sex_col and sex_values and year_values and len(year_values) <= 4:
        for s_val in sex_values:
            for yr in year_values:
                comb_rows, _ = _filter_rows_by_time(rows, schema.date_cols, TimeFilter(year=yr))
                comb_rows = [
                    r for r in comb_rows if _normalize_sex(str(r.get(sex_col, ""))) == s_val
                ]
                if comb_rows:
                    slices[f"sex={s_val}|year={yr}"] = _build_single_workbook_view(
                        wb,
                        comb_rows,
                        schema,
                        db_number,
                        f"{s_val} · Year {yr}",
                        all_rows=[
                            r for r in all_rows if _normalize_sex(str(r.get(sex_col, ""))) == s_val
                        ],
                        wants_demographics=wants_demographics,
                    )
    return slicers, slices


def _build_single_workbook_dashboard_payload(
    wb: dict[str, Any],
    prep: PreparedWorkbook,
    query: str,
    time_filter: TimeFilter,
    fallback_queries: Sequence[str],
) -> tuple[dict[str, Any], str]:
    """Builds a full single-workbook dashboard JSON payload with client-side Program/Gender/Year slicers."""
    schema = prep.schema
    all_active = list(prep.active_rows)
    rows = list(all_active)
    wb_title = sanitize_prompt_label(wb.get("workbookTitle", "Workbook"), 64) or "Workbook"
    db_spec = match_institutional_database(
        workbook_title=wb_title,
        mention_key=str(wb.get("mentionKey", "")),
        headers=schema.headers,
        tab_names=wb.get("tabNames") or (),
    )
    db_number = db_spec.db_number if db_spec is not None else None
    wants_demographics = bool(_DEMOGRAPHICS_FOCUS_RE.search(query or ""))

    scope_parts: list[str] = []
    if time_filter.is_active:
        if schema.date_cols:
            rows, tf_label = _filter_rows_by_time(rows, schema.date_cols, time_filter)
            scope_parts.append(tf_label)
        else:
            scope_parts.append("All Active Records (no date column)")
    else:
        scope_parts.append("All Active Records")

    explicit_sex = extract_explicit_sex_filter(query, fallback_queries)
    sex_col = schema.sex_col
    all_for_benchmark = all_active
    if explicit_sex:
        if sex_col:
            rows = [r for r in rows if _normalize_sex(str(r.get(sex_col, ""))) == explicit_sex]
            all_for_benchmark = [
                r for r in all_active if _normalize_sex(str(r.get(sex_col, ""))) == explicit_sex
            ]
            scope_parts.append(explicit_sex)
        else:
            scope_parts.append("no sex column")

    scope_label = " · ".join(scope_parts)
    base_view = _build_single_workbook_view(
        wb,
        rows,
        schema,
        db_number,
        scope_label,
        all_rows=all_for_benchmark,
        wants_demographics=wants_demographics,
    )
    slicers, slices = _build_single_workbook_slicers(
        wb,
        rows,
        schema,
        db_number,
        scope_label,
        all_rows=all_for_benchmark,
        explicit_sex=explicit_sex,
        time_filter=time_filter,
        wants_demographics=wants_demographics,
    )

    badge = (
        f"DB #{db_spec.db_number} · {db_spec.canonical_name}"
        if db_spec is not None
        else f"@{sanitize_prompt_label(wb.get('mentionKey', 'Sheet'), 36)}"
    )
    dash_title = _format_dashboard_title(wb_title, wants_demographics=wants_demographics)
    payload: dict[str, Any] = {
        "title": dash_title,
        "subtitle": base_view["subtitle"],
        "badge": badge,
        "kpis": base_view["kpis"],
        "charts": base_view["charts"],
    }
    if slicers and slices:
        payload["slicers"] = slicers
        payload["slices"] = slices

    chart_count = len(base_view["charts"])
    noun = entity_label(db_number, plural=(len(rows) != 1)).lower()
    takeaway = (
        f"The {dash_title} summarizes {len(rows):,} active {noun} across "
        f"{chart_count} interactive chart{'s' if chart_count != 1 else ''} ({scope_label})."
    )
    return payload, takeaway


def _build_multi_workbook_dashboard_payload(
    workbooks: Sequence[dict[str, Any]],
    prepared: Sequence[PreparedWorkbook],
    query: str,
    time_filter: TimeFilter,
    fallback_queries: Sequence[str],
) -> tuple[dict[str, Any], str]:
    """Builds a DOH-TRCLU Consolidated Monthly / Trends Dashboard with per-database drill-down slicer."""
    explicit_sex = extract_explicit_sex_filter(query, fallback_queries)
    wants_trends = bool(_TRENDS_FOCUS_RE.search(query or ""))
    wants_demographics = bool(_DEMOGRAPHICS_FOCUS_RE.search(query or ""))
    scope_desc = time_filter.format_label() if time_filter.is_active else "All Active Records"
    if explicit_sex:
        scope_desc = f"{scope_desc} · {explicit_sex}"

    wb_row_points: list[dict[str, Any]] = []
    wb_uniq_points: list[dict[str, Any]] = []
    combined_sex: Counter[str] = Counter()
    combined_ym: Counter[str] = Counter()
    service_trend_charts: list[dict[str, Any]] = []
    total_rows = 0
    total_uniq = 0

    slicer_options: list[dict[str, str]] = [{"id": "all", "label": "All Sheets"}]
    slices: dict[str, dict[str, Any]] = {}

    for wb, prep in zip(workbooks, prepared):
        schema = prep.schema
        all_active = list(prep.active_rows)
        rows = list(all_active)
        if time_filter.is_active and schema.date_cols:
            rows, _ = _filter_rows_by_time(rows, schema.date_cols, time_filter)
        sex_col = schema.sex_col
        all_bench = all_active
        if explicit_sex and sex_col:
            rows = [r for r in rows if _normalize_sex(str(r.get(sex_col, ""))) == explicit_sex]
            all_bench = [r for r in all_active if _normalize_sex(str(r.get(sex_col, ""))) == explicit_sex]

        title = sanitize_prompt_label(wb.get("workbookTitle", "Sheet"), 32) or "Sheet"
        m_key = sanitize_prompt_label(wb.get("mentionKey", title), 32) or title
        db_spec = match_institutional_database(
            workbook_title=title,
            mention_key=m_key,
            headers=schema.headers,
            tab_names=wb.get("tabNames") or (),
        )
        db_num = db_spec.db_number if db_spec else None

        cnt = len(rows)
        total_rows += cnt
        wb_row_points.append({"label": title[:24], "value": cnt})

        has_names = has_person_identity_for_rows(rows, schema)
        uniq = (
            len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
            if (has_names and rows)
            else cnt
        )
        total_uniq += uniq
        wb_uniq_points.append({"label": title[:24], "value": uniq})

        if sex_col:
            for r in rows:
                s = _normalize_sex(str(r.get(sex_col, "")))
                if s in {"Male", "Female"}:
                    combined_sex[s] += 1
        primary_date = schema.primary_date
        if primary_date:
            for r in rows:
                yr, mo = parse_year_month(str(r.get(primary_date, "")))
                if yr and mo:
                    combined_ym[f"{yr}-{mo:02d}"] += 1
            if db_num in _DB_TREND_TITLES and len(service_trend_charts) < 6:
                t_chart = build_monthly_trend_with_benchmark_chart(
                    rows,
                    schema,
                    title=_DB_TREND_TITLES[db_num],
                    all_rows=all_bench,
                )
                if t_chart:
                    service_trend_charts.append(t_chart)

        if len(slicer_options) <= 6 and rows:
            slicer_options.append({"id": m_key, "label": title[:22]})
            slices[f"sheet={m_key}"] = _build_single_workbook_view(
                wb,
                rows,
                schema,
                db_num,
                scope_desc,
                all_rows=all_bench,
                wants_demographics=wants_demographics,
            )

    if total_rows == 0:
        return (
            {
                "title": "DOH-TRCLU Consolidated Monthly Dashboard",
                "subtitle": f"{len(workbooks)} Connected Sheets · {scope_desc} (0 active rows)",
                "badge": "Multi-Sheet Overview",
                "kpis": [{"label": "Total Active Rows", "value": "0"}],
                "charts": [],
            },
            f"No active rows matched {scope_desc} across the connected sheets.",
        )

    wb_row_points.sort(key=lambda item: (-int(item["value"]), str(item["label"])))
    wb_uniq_points.sort(key=lambda item: (-int(item["value"]), str(item["label"])))
    largest_lbl = wb_row_points[0]["label"] if wb_row_points else "—"

    charts: list[dict[str, Any]] = []
    if wants_trends and service_trend_charts:
        charts.extend(service_trend_charts[:6])
    else:
        charts.extend(
            [
                {
                    "title": "Active Records by Database",
                    "subtitle": f"{len(workbooks)} permitted sheet(s)",
                    "chartType": "bar",
                    "valueFormat": "number",
                    "xKey": "label",
                    "series": [{"key": "value", "label": "Records"}],
                    "data": wb_row_points[:10],
                },
                {
                    "title": "Unique Patients / Clients by Sheet",
                    "subtitle": "Deduplicated per database",
                    "chartType": "bar",
                    "valueFormat": "number",
                    "xKey": "label",
                    "series": [{"key": "value", "label": "Unique"}],
                    "data": wb_uniq_points[:10],
                },
            ]
        )
        if len(combined_sex) >= 2:
            charts.append(
                {
                    "title": "Gender",
                    "subtitle": "Combined Male / Female across sheets",
                    "chartType": "pie",
                    "valueFormat": "number",
                    "xKey": "label",
                    "series": [{"key": "value", "label": "Count"}],
                    "data": [{"label": k, "value": v} for k, v in combined_sex.most_common()],
                }
            )
        if len(combined_ym) >= 2:
            ym_sorted = sorted(combined_ym.items())[-12:]
            charts.append(
                {
                    "title": "Combined Monthly Census Trend",
                    "subtitle": f"{len(ym_sorted)} active months",
                    "chartType": "area",
                    "valueFormat": "number",
                    "xKey": "label",
                    "series": [{"key": "value", "label": "Records"}],
                    "data": [{"label": k, "value": v} for k, v in ym_sorted],
                }
            )
        # Append up to 4 official service trend panels (YAKAP, Drug Test, Patient Navigation, Social Classification, etc.)
        for st_chart in service_trend_charts:
            if len(charts) < 8:
                charts.append(st_chart)

    dash_title = (
        "DOH-TRCLU Monthly Statistics Trends"
        if wants_trends and service_trend_charts
        else "DOH-TRCLU Executive Dashboard"
    )
    payload: dict[str, Any] = {
        "title": dash_title,
        "subtitle": f"{len(workbooks)} Connected Sheets · {scope_desc} ({total_rows:,} total active rows)",
        "badge": "Multi-Sheet Overview",
        "kpis": [
            {"label": "Connected Sheets", "value": f"{len(workbooks):,}"},
            {"label": "Total Active Rows", "value": f"{total_rows:,}"},
            {"label": "Total Unique Entries", "value": f"{total_uniq:,}"},
            {"label": "Largest Database", "value": str(largest_lbl)[:20]},
        ],
        "charts": assign_grid_spans(charts, max_charts=8),
    }
    if len(slicer_options) >= 3 and slices:
        payload["slicers"] = [
            {"group": "sheet", "label": "Database", "options": slicer_options}
        ]
        payload["slices"] = slices

    takeaway = (
        f"The {dash_title} consolidates {total_rows:,} active rows across "
        f"{len(workbooks)} connected sheets ({scope_desc}), led by {largest_lbl}."
    )
    return payload, takeaway


def _serialize_dashboard_json(payload: dict[str, Any]) -> str:
    """Serializes dashboard payload safely (no NaN/Infinity, fence-escaped, bounded size)."""
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > _MAX_DASHBOARD_JSON_BYTES and "slices" in payload:
        slim = {k: v for k, v in payload.items() if k not in {"slicers", "slices"}}
        encoded = json.dumps(slim, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return encoded.replace("```", "` ` `")


def _suppress_kpis_k_anonymity(kpis: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe_kpis: list[dict[str, Any]] = []
    for kpi in kpis:
        val_str = str(kpi.get("value", "")).strip()
        if val_str.replace(",", "").isdigit():
            num = int(val_str.replace(",", ""))
            if is_small_cell_suppressed(num, enforce_k=True):
                safe_kpis.append({**kpi, "value": f"< {K_ANONYMITY_THRESHOLD}"})
                continue
        safe_kpis.append(kpi)
    return safe_kpis


def _suppress_chart_k_anonymity(chart: dict[str, Any]) -> dict[str, Any]:
    if chart.get("valueFormat", "number") != "number":
        return chart
    series_keys = [
        str(s.get("key", "")) for s in (chart.get("series") or []) if isinstance(s, dict) and s.get("key")
    ] or ["value"]
    data = chart.get("data")
    if not isinstance(data, list) or not data:
        return chart
    kept: list[dict[str, Any]] = []
    suppressed_totals: dict[str, float] = {k: 0.0 for k in series_keys}
    suppressed_rows = 0
    for row in data:
        if not isinstance(row, dict):
            continue
        row_total = sum(
            float(row.get(k, 0) or 0)
            for k in series_keys
            if isinstance(row.get(k), (int, float))
        )
        if 0 < row_total < K_ANONYMITY_THRESHOLD:
            suppressed_rows += 1
            for k in series_keys:
                v = row.get(k)
                if isinstance(v, (int, float)):
                    suppressed_totals[k] += float(v)
            continue
        clean_row = dict(row)
        for k in series_keys:
            v = clean_row.get(k)
            if isinstance(v, (int, float)) and 0 < v < K_ANONYMITY_THRESHOLD:
                clean_row[k] = 0
        kept.append(clean_row)
    if suppressed_rows > 0:
        combined_sup = sum(suppressed_totals.values())
        if combined_sup >= K_ANONYMITY_THRESHOLD:
            rolled: dict[str, Any] = {str(chart.get("xKey", "label")): f"Other (< {K_ANONYMITY_THRESHOLD} each)"}
            for k in series_keys:
                rolled[k] = int(round(suppressed_totals[k]))
            kept.append(rolled)
    next_chart = {**chart, "data": kept}
    if suppressed_rows > 0:
        sub = str(next_chart.get("subtitle", "")).strip()
        note = f"Subgroups < {K_ANONYMITY_THRESHOLD} suppressed for privacy"
        next_chart["subtitle"] = f"{sub} · {note}" if sub else note
    return next_chart


def _apply_dashboard_k_anonymity(payload: dict[str, Any]) -> dict[str, Any]:
    """Enforces k-anonymity (< 5 small-cell suppression) across dashboard KPIs, charts, and slices."""
    out = dict(payload)
    if isinstance(out.get("kpis"), list):
        out["kpis"] = _suppress_kpis_k_anonymity(out["kpis"])
    if isinstance(out.get("charts"), list):
        out["charts"] = [
            _suppress_chart_k_anonymity(ch)
            for ch in out["charts"]
            if isinstance(ch, dict)
        ]
        out["charts"] = [ch for ch in out["charts"] if ch.get("data")]
    if isinstance(out.get("slices"), dict):
        safe_slices: dict[str, Any] = {}
        for sk, sv in out["slices"].items():
            if not isinstance(sv, dict):
                continue
            s_copy = dict(sv)
            if isinstance(s_copy.get("kpis"), list):
                s_copy["kpis"] = _suppress_kpis_k_anonymity(s_copy["kpis"])
            if isinstance(s_copy.get("charts"), list):
                s_copy["charts"] = [
                    _suppress_chart_k_anonymity(ch)
                    for ch in s_copy["charts"]
                    if isinstance(ch, dict)
                ]
            safe_slices[sk] = s_copy
        out["slices"] = safe_slices
    return out


def build_deterministic_dashboard_response(
    workbooks: Sequence[dict[str, Any]],
    prepared: Sequence[PreparedWorkbook],
    *,
    query: str,
    fallback_queries: Sequence[str] = (),
) -> str:
    """Synthesizes an RBAC-safe fenced ```dashboard JSON block + 1-sentence takeaway from pre-filtered workbooks."""
    if not workbooks or not prepared:
        return (
            "No accessible Google Sheets are connected for your current role to build a dashboard."
        )
    time_filter = extract_query_time_filter(query, fallback_queries=fallback_queries)
    if len(workbooks) == 1:
        payload, takeaway = _build_single_workbook_dashboard_payload(
            workbooks[0], prepared[0], query, time_filter, fallback_queries
        )
    else:
        payload, takeaway = _build_multi_workbook_dashboard_payload(
            workbooks, prepared, query, time_filter, fallback_queries
        )

    has_redacted = any(bool(wb.get("_namesRedacted")) for wb in workbooks)
    if has_redacted:
        payload = _apply_dashboard_k_anonymity(payload)
        total_active = sum(len(p.active_rows) for p in prepared)
        if is_small_cell_suppressed(total_active, enforce_k=True):
            return (
                f"Fewer than {K_ANONYMITY_THRESHOLD} matching records are available in this anonymized view "
                "(suppressed for patient privacy under Other Info Only k-anonymity rules)."
            )
        if not payload.get("charts"):
            return (
                f"Subgroup breakdowns have fewer than {K_ANONYMITY_THRESHOLD} records per category and are suppressed "
                "for patient privacy under Other Info Only k-anonymity rules."
            )

    if not payload.get("charts"):
        scope_text = time_filter.format_label() if time_filter.is_active else "the active sheets"
        return (
            f"No active data rows matched the requested filters ({scope_text}) to build a dashboard."
        )

    json_str = _serialize_dashboard_json(payload)
    return f"```dashboard\n{json_str}\n```\n{takeaway}"
