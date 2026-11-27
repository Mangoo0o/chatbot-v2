"""Program Status, SubCART, Social Classification, Pharmacy & generic dashboard presets (COH-IC-010-0 / 011-0)."""

from __future__ import annotations

import calendar
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import date
import math
import re
from typing import Any

from app.dashboard_dcf_presets import (
    PresetResult,
    build_category_chart,
    build_er_preset,
    build_konsulta_preset,
    build_laboratory_dfw_preset,
    build_patient_navigation_preset,
    sex_pct_kpi,
)
from app.dashboard_demographics import (
    build_monthly_omf_line_chart,
    build_monthly_trend_with_benchmark_chart,
    collect_official_demographic_charts,
    parse_safe_float,
)
from app.sheet_analytics import (
    WorkbookSchema,
    _CAT_COL_HINTS,
    _collect_scope_clients,
    _is_non_service_helper_column,
    _normalize_sex,
    compact_header_label,
    extract_canonical_person_name,
    is_non_empty_entry,
    parse_full_date,
    parse_year_month,
    resolve_split_name_columns,
    sanitize_prompt_label,
)

__all__ = [
    "PresetResult",
    "assign_grid_spans",
    "build_base_kpis",
    "build_category_chart",
    "build_demographics_preset",
    "build_er_preset",
    "build_konsulta_preset",
    "build_laboratory_dfw_preset",
    "build_opd_aftercare_preset",
    "build_patient_navigation_preset",
    "build_pharmacy_preset",
    "build_residential_preset",
    "build_social_class_preset",
    "build_subcart_preset",
    "entity_label",
    "fill_generic_charts",
]

_BLANK_SENTINELS = frozenset({"", "-", "—", "–", ".", "n/a", "na", "null", "nil", "none"})
_SQD_COL_RE = re.compile(r"\bsqd\s*([0-8])\b", re.IGNORECASE)
_SQD_EXCLUDE_RE = re.compile(r"\b(?:remarks?|comment|notes?|reason|feedback)\b", re.IGNORECASE)
_LIKERT_LEADING_RE = re.compile(r"^\s*([1-5])\b")
_LIKERT_TEXT_SCORES: tuple[tuple[str, float], ...] = (
    ("strongly agree", 5.0),
    ("strongly disagree", 1.0),
    ("neither", 3.0),
    ("disagree", 2.0),
    ("agree", 4.0),
)
_SECTION_COL_RE = re.compile(r"\b(section|unit|office|division|department)\b", re.IGNORECASE)
_CLIENT_TYPE_COL_RE = re.compile(r"\b(client\s*type|type\s+of\s+client)\b", re.IGNORECASE)
_MAIFIP_FLAG_RE = re.compile(r"charge\s+to\s+maifip|maifip\s*\?", re.IGNORECASE)
_MAIFIP_AMT_RE = re.compile(
    r"charg(?:e)?able\s+to\s+maifip|maifip\s*(?:amount|covered|fund)",
    re.IGNORECASE,
)
_DISCOUNT_TIER_RE = re.compile(r"social\s+class|discount\s+tier|classification", re.IGNORECASE)
_PRICE_COL_RE = re.compile(r"\b(price|charge|amount|fee|billed|total\s+bill)\b", re.IGNORECASE)
_ADMISSION_DATE_RE = re.compile(r"\b(date\s+(?:of\s+)?admission|admission\s+date|date\s+admitted)\b", re.IGNORECASE)
_DISCHARGE_DATE_RE = re.compile(r"\b(date\s+(?:of\s+)?discharge|discharge\s+date|date\s+discharged)\b", re.IGNORECASE)
_DISCHARGE_STATUS_RE = re.compile(
    r"\b(discharge\s+(?:status|mode|type|classification)|exit\s+status|treatment\s+status|outcome)\b",
    re.IGNORECASE,
)
_ATTENDANCE_COL_RE = re.compile(r"^\s*(?:attended|attendance(?:\s+status)?)\s*$", re.IGNORECASE)
_ABSENT_VAL_RE = re.compile(
    r"\b(?:no|0|false|absent|did\s+not|not\s+attend\w*|unattend\w*|dna|missed|cancel\w*|no\s+show)\b",
    re.IGNORECASE,
)
_PRESENT_VAL_RE = re.compile(r"\b(?:yes|1|true|present|attend\w*|completed|done|ok)\b", re.IGNORECASE)
_PHASE_COL_RE = re.compile(r"\bphase\b", re.IGNORECASE)
_LOCATION_COL_RE = re.compile(r"\b(location|dorm|dormitory|ward)\b", re.IGNORECASE)
_STOCK_COL_RE = re.compile(r"\b(stock(?:\s+balance)?|balance|qty|quantity|on[\s-]*hand|available)\b", re.IGNORECASE)
_DRUG_CAT_RE = re.compile(r"\b(category|class|drug\s+type|classification|group)\b", re.IGNORECASE)
_MED_NAME_RE = re.compile(r"\b(medicine|drug|item|generic|brand|product)\b", re.IGNORECASE)
_EXPIRY_COL_RE = re.compile(r"\b(expir(?:y|ation|ing))\b", re.IGNORECASE)

# Prescribed vs. Support Services keywords (excluding demographic/classification columns)
_SVC_EXCLUDE_RE = re.compile(
    r"\b(attainment|classification|status|category|employment|date|birthday|address|province)\b",
    re.IGNORECASE,
)
_PRESCRIBED_SVC_RE = re.compile(
    r"\b(medical|psychiatric|dental|psychological|social|referral|spiritual|religious|"
    r"sports|recreation|residential|house\s+care|aftercare|follow[\s-]*up|"
    r"screening|assessment|structured|modalit|vocational|skills|coaching|family\s+support|outreach)\b",
    re.IGNORECASE,
)
_SUPPORT_SVC_RE = re.compile(
    r"\b(dde|volunteer|detox(?:ification)?|placement|educational\s+opportunit|drug\s+test|"
    r"hiv|family/social|networking|community\s+reinforcement)\b",
    re.IGNORECASE,
)

_AUTHORIZED_RESIDENTIAL_BEDS = 106
_PATIENT_DB_NUMBERS = frozenset({3, 6})


def entity_label(db_number: int | None, plural: bool = True) -> str:
    """Returns TRC-compliant entity noun (Patients for MedDetox/Residential; Clients for all other TRC DBs)."""
    if db_number in _PATIENT_DB_NUMBERS:
        return "Patients" if plural else "Patient"
    if db_number is not None:
        return "Clients" if plural else "Client"
    return "Records" if plural else "Record"


def _parse_likert_score(raw: Any) -> float | None:
    val = parse_safe_float(raw)
    if val is not None and 1.0 <= val <= 5.0:
        return val
    text = sanitize_prompt_label(str(raw or ""), 48).lower()
    if not text:
        return None
    m = _LIKERT_LEADING_RE.match(text)
    if m:
        return float(m.group(1))
    for phrase, score in _LIKERT_TEXT_SCORES:
        if phrase in text:
            return score
    return None


def assign_grid_spans(
    charts: list[dict[str, Any]],
    *,
    max_charts: int = 8,
) -> list[dict[str, Any]]:
    """Assigns clean 2-column grid spans (up to 8 panels) so odd-count dashboards never leave an orphan cell."""
    if not charts:
        return []
    out = [dict(c) for c in charts[:max_charts]]
    if len(out) == 1:
        out[0]["span"] = "full"
    elif len(out) % 2 == 1 and all(c.get("span") != "full" for c in out):
        out[0]["span"] = "full"
        for item in out[1:]:
            item.setdefault("span", "half")
    else:
        for item in out:
            item.setdefault("span", "half")
    return out


def build_sex_split_chart(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    title: str = "Gender",
) -> dict[str, Any] | None:
    """Builds the official Gender donut/pie chart of Male/Female counts."""
    sex_col = schema.sex_col
    if not sex_col:
        return None
    freq: Counter[str] = Counter(_normalize_sex(str(r.get(sex_col, ""))) for r in rows)
    data = [{"label": k, "value": freq[k]} for k in ("Male", "Female") if freq.get(k, 0) > 0]
    if len(data) < 2:
        return None
    return {
        "title": title,
        "subtitle": f"{sum(d['value'] for d in data):,} classified records",
        "chartType": "pie",
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Count"}],
        "data": data,
    }


def _build_services_breakdown_chart(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    pattern: re.Pattern[str],
    title: str,
) -> dict[str, Any] | None:
    """Builds Prescribed or Support Services bar chart showing Services vs. Recipients counts."""
    service_cols = [
        h
        for h in schema.headers
        if h != schema.sex_col
        and not _is_non_service_helper_column(h)
        and not _SVC_EXCLUDE_RE.search(h)
        and pattern.search(h)
    ]
    if not service_cols:
        return None
    split_cols = resolve_split_name_columns(schema.headers)
    has_names = bool(schema.primary_name or split_cols is not None)
    points: list[dict[str, Any]] = []
    for col in service_cols:
        svc_total = 0.0
        recipients: set[str] = set()
        row_hits = 0
        for idx, r in enumerate(rows):
            raw_v = str(r.get(col, ""))
            if not is_non_empty_entry(raw_v):
                continue
            row_hits += 1
            num = parse_safe_float(raw_v)
            add_val = num if (num is not None and num > 0) else 1.0
            if math.isfinite(svc_total + add_val):
                svc_total += add_val
            if has_names:
                raw_n = extract_canonical_person_name(
                    r, schema.headers, schema.primary_name
                )
                recipients.add(sanitize_prompt_label(raw_n, 64).lower() if is_non_empty_entry(raw_n) else f"r-{idx}")
            else:
                recipients.add(f"r-{idx}")
        if row_hits > 0:
            points.append(
                {
                    "label": compact_header_label(col, 24),
                    "Services": int(round(svc_total)),
                    "Recipients": len(recipients),
                    "_sort": svc_total,
                }
            )
    if len(points) < 2:
        return None
    points.sort(key=lambda item: (-float(item["_sort"]), str(item["label"])))
    clean_pts = [
        {"label": p["label"], "Services": p["Services"], "Recipients": p["Recipients"]}
        for p in points[:10]
    ]
    return {
        "title": title,
        "subtitle": f"Top {len(clean_pts)} active services (Services vs. Recipients)",
        "chartType": "bar",
        "layout": "vertical",
        "valueFormat": "number",
        "xKey": "label",
        "series": [
            {"key": "Services", "label": "Services"},
            {"key": "Recipients", "label": "Recipients"},
        ],
        "data": clean_pts,
    }


def build_services_by_sex_chart(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    title: str = "Services Rendered by Sex",
) -> dict[str, Any] | None:
    """Builds a grouped bar chart of top active service/metric columns split by Male/Female."""
    sex_col = schema.sex_col
    if not sex_col:
        return None
    metric_cols = [
        h
        for h in schema.headers
        if h != sex_col and not _is_non_service_helper_column(h)
    ]
    points: list[dict[str, Any]] = []
    for col in metric_cols:
        m_cnt = 0
        f_cnt = 0
        for r in rows:
            if not is_non_empty_entry(str(r.get(col, ""))):
                continue
            sex = _normalize_sex(str(r.get(sex_col, "")))
            if sex == "Male":
                m_cnt += 1
            elif sex == "Female":
                f_cnt += 1
        if m_cnt + f_cnt > 0:
            points.append(
                {
                    "label": compact_header_label(col, 24),
                    "Male": m_cnt,
                    "Female": f_cnt,
                    "_total": m_cnt + f_cnt,
                }
            )
    if len(points) < 2:
        return None
    points.sort(key=lambda item: (-int(item["_total"]), str(item["label"])))
    clean_pts = [
        {"label": p["label"], "Male": p["Male"], "Female": p["Female"]}
        for p in points[:8]
    ]
    return {
        "title": title,
        "subtitle": f"Top {len(clean_pts)} active columns",
        "chartType": "bar",
        "valueFormat": "number",
        "xKey": "label",
        "series": [
            {"key": "Male", "label": "Male"},
            {"key": "Female", "label": "Female"},
        ],
        "data": clean_pts,
    }


def build_multi_tab_chart(rows: list[dict[str, str]]) -> dict[str, Any] | None:
    """Builds a bar chart comparing record volumes across worksheet tabs."""
    tab_counts = Counter(
        sanitize_prompt_label(r.get("_Tab", ""), 36) or "Primary Tab" for r in rows
    )
    if len(tab_counts) < 2:
        return None
    data = [
        {"label": k, "value": v}
        for k, v in sorted(tab_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]
    return {
        "title": "Records by Worksheet Tab",
        "subtitle": f"{len(tab_counts)} active tabs",
        "chartType": "bar",
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Records"}],
        "data": data,
    }


def build_base_kpis(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    db_number: int | None,
) -> list[dict[str, str]]:
    """Builds generic fallback KPIs respecting official TRC Patients vs. Clients terminology."""
    noun = entity_label(db_number, plural=True)
    kpis: list[dict[str, str]] = [{"label": "Active Records", "value": f"{len(rows):,}"}]
    has_names = bool(
        schema.primary_name or resolve_split_name_columns(schema.headers) is not None
    )
    uniq = (
        len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
        if has_names
        else 0
    )
    if uniq > 0:
        lbl = f"Total Active {noun}" if db_number in _PATIENT_DB_NUMBERS else f"Total Enrolled {noun}"
        kpis.append({"label": lbl, "value": f"{uniq:,}"})
    sex_kpi = sex_pct_kpi(rows, schema.sex_col)
    if sex_kpi:
        kpis.append(sex_kpi)
    return kpis


def build_demographics_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    db_number: int | None,
) -> PresetResult:
    """Official COH-IC-010-0 Monthly Statistics Demographics preset (up to 8 official panels)."""
    noun = entity_label(db_number, plural=True)
    has_names = bool(
        schema.primary_name or resolve_split_name_columns(schema.headers) is not None
    )
    uniq = (
        len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
        if has_names
        else len(rows)
    )
    headline_label = (
        "Total Active Patients" if db_number in _PATIENT_DB_NUMBERS else f"Total Enrolled {noun}"
    )
    kpis: list[dict[str, str]] = [{"label": headline_label, "value": f"{uniq:,}"}]
    if len(rows) != uniq:
        kpis.append({"label": "Active Records", "value": f"{len(rows):,}"})
    sex_kpi = sex_pct_kpi(rows, schema.sex_col)
    if sex_kpi:
        kpis.append(sex_kpi)

    charts, consumed = collect_official_demographic_charts(rows, schema, max_panels=8)
    res = PresetResult(kpis=kpis[:4], charts=charts, used_cols=consumed)
    if schema.sex_col and schema.sex_col.lower() in consumed:
        res.used_kinds.add("sex_split")
    return res


def _compute_avg_los_days(
    rows: Sequence[dict[str, str]],
    adm_col: str | None,
    dis_col: str | None,
) -> int | None:
    if not adm_col or not dis_col:
        return None
    spans: list[int] = []
    for r in rows:
        d1 = parse_full_date(str(r.get(adm_col, "")))
        d2 = parse_full_date(str(r.get(dis_col, "")))
        if d1 and d2 and d2 >= d1:
            days = (d2 - d1).days
            if days <= 1825:
                spans.append(days)
    return int(round(sum(spans) / len(spans))) if spans else None


def build_residential_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
) -> PresetResult:
    """DB #6 Form 4 - Residential preset aligned to Monthly Major Services-19.pdf Page 1 (COH-IC-011-0)."""
    _ = all_rows
    has_names = bool(
        schema.primary_name or resolve_split_name_columns(schema.headers) is not None
    )
    uniq = (
        len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
        if has_names
        else len(rows)
    )
    occ_pct = min(999.9, (uniq / float(_AUTHORIZED_RESIDENTIAL_BEDS)) * 100.0)
    adm_col = next((h for h in schema.headers if _ADMISSION_DATE_RE.search(h)), None)
    dis_date_col = next((h for h in schema.headers if _DISCHARGE_DATE_RE.search(h)), None)
    dis_status_col = next((h for h in schema.headers if _DISCHARGE_STATUS_RE.search(h)), None)
    avg_los = _compute_avg_los_days(rows, adm_col, dis_date_col)

    kpis: list[dict[str, str]] = [
        {"label": "Total Active Patients", "value": f"{uniq:,}"},
        {"label": "Bed Occupancy Rate", "value": f"{occ_pct:.1f}%"},
        (
            {"label": "Average Length of Stay", "value": f"{avg_los:,} Days"}
            if avg_los is not None
            else {"label": "Active Records", "value": f"{len(rows):,}"}
        ),
    ]
    sex_kpi = sex_pct_kpi(rows, schema.sex_col)
    if sex_kpi:
        kpis.append(sex_kpi)

    res = PresetResult(kpis=kpis[:4], charts=[])
    active_line = build_monthly_omf_line_chart(
        rows,
        schema,
        title="Active Patients",
        subtitle="Total Number of Patients Served (Overall / Male / Female)",
        unique_people=True,
    )
    if active_line:
        res.charts.append(active_line)
        res.used_kinds.add("monthly")

    occ_line = build_monthly_omf_line_chart(
        rows,
        schema,
        title="Bed Occupancy Rate",
        subtitle=f"% of {_AUTHORIZED_RESIDENTIAL_BEDS} Authorized Beds (Overall / Male / Female)",
        denominator=float(_AUTHORIZED_RESIDENTIAL_BEDS),
        unique_people=True,
    )
    if occ_line:
        res.charts.append(occ_line)

    if adm_col and adm_col != schema.primary_date:
        adm_chart = build_monthly_omf_line_chart(rows, schema, title="Admission (Inflow)", date_col=adm_col)
        if adm_chart:
            res.charts.append(adm_chart)
    if dis_date_col and dis_date_col != schema.primary_date:
        dis_chart = build_monthly_omf_line_chart(rows, schema, title="Discharge (Outflow)", date_col=dis_date_col)
        if dis_chart:
            res.charts.append(dis_chart)
    if dis_status_col:
        st_chart = build_category_chart(rows, dis_status_col, title="Graduate & Discharge Modes", chart_type="bar")
        if st_chart:
            res.charts.append(st_chart)
            res.used_cols.add(dis_status_col.lower())

    prescribed = _build_services_breakdown_chart(
        rows, schema, pattern=_PRESCRIBED_SVC_RE, title="Prescribed Services"
    )
    if prescribed:
        res.charts.append(prescribed)
        res.used_kinds.add("services_by_sex")
    support = _build_services_breakdown_chart(
        rows, schema, pattern=_SUPPORT_SVC_RE, title="Support Services"
    )
    if support and len(res.charts) < 6:
        res.charts.append(support)
    if "services_by_sex" not in res.used_kinds:
        svc_sex = build_services_by_sex_chart(rows, schema, title="Services Rendered by Sex")
        if svc_sex:
            res.charts.append(svc_sex)
            res.used_kinds.add("services_by_sex")

    phase_col = next((h for h in schema.headers if _PHASE_COL_RE.search(h)), None)
    if phase_col and len(res.charts) < 8:
        phase_chart = build_category_chart(rows, phase_col, title="Patients by Phase", chart_type="pie")
        if phase_chart:
            res.charts.append(phase_chart)
            res.used_cols.add(phase_col.lower())
    loc_col = next((h for h in schema.headers if _LOCATION_COL_RE.search(h)), None)
    if loc_col and len(res.charts) < 8:
        loc_chart = build_category_chart(rows, loc_col, title="Dormitory / Location", chart_type="bar")
        if loc_chart:
            res.charts.append(loc_chart)
            res.used_cols.add(loc_col.lower())

    remaining_slots = max(0, 8 - len(res.charts))
    if remaining_slots > 0:
        demo_charts, demo_cols = collect_official_demographic_charts(
            rows, schema, used_cols=res.used_cols, max_panels=remaining_slots
        )
        res.charts.extend(demo_charts)
        res.used_cols.update(demo_cols)
        if schema.sex_col and schema.sex_col.lower() in demo_cols:
            res.used_kinds.add("sex_split")
    return res


def build_opd_aftercare_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
) -> PresetResult:
    """DB #5 Form 3 - OPD/AP preset aligned to Monthly Major Services-19.pdf Pages 2 & 3 (COH-IC-011-0)."""
    has_names = bool(
        schema.primary_name or resolve_split_name_columns(schema.headers) is not None
    )
    uniq = (
        len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
        if has_names
        else len(rows)
    )
    att_col = next((h for h in schema.headers if _ATTENDANCE_COL_RE.match(h)), None)
    att_yes = 0
    att_no = 0
    if att_col:
        for r in rows:
            val = sanitize_prompt_label(r.get(att_col, ""), 32).lower()
            if val in _BLANK_SENTINELS:
                continue
            if _ABSENT_VAL_RE.search(val):
                att_no += 1
            elif _PRESENT_VAL_RE.search(val):
                att_yes += 1
    att_total = att_yes + att_no

    kpis: list[dict[str, str]] = [
        {"label": "Total Enrolled Clients", "value": f"{uniq:,}"},
        {"label": "Active Encounters", "value": f"{len(rows):,}"},
    ]
    if att_total > 0:
        att_pct = (att_yes / att_total) * 100.0
        kpis.append({"label": "Attendance Rate", "value": f"{att_pct:.1f}% ({att_yes}/{att_total})"})
    sex_kpi = sex_pct_kpi(rows, schema.sex_col)
    if sex_kpi:
        kpis.append(sex_kpi)

    res = PresetResult(kpis=kpis[:4], charts=[])
    active_line = build_monthly_omf_line_chart(
        rows, schema, title="Active Clients", subtitle="Total Number of Clients Served", unique_people=True
    )
    if active_line:
        res.charts.append(active_line)
        res.used_kinds.add("monthly")
    else:
        trend = build_monthly_trend_with_benchmark_chart(
            rows, schema, title="Active Clients", all_rows=all_rows, chart_type="line"
        )
        if trend:
            res.charts.append(trend)
            res.used_kinds.add("monthly")

    if att_total > 0 and att_col:
        res.charts.append(
            {
                "title": "Attendance Rate",
                "subtitle": f"{(att_yes / att_total) * 100.0:.1f}% ({att_yes:,}/{att_total:,} attended)",
                "chartType": "pie",
                "valueFormat": "number",
                "xKey": "label",
                "series": [{"key": "value", "label": "Sessions"}],
                "data": [
                    {"label": "Attended", "value": att_yes},
                    {"label": "Did Not Attend", "value": att_no},
                ],
            }
        )
        res.used_cols.add(att_col.lower())

    adm_col = next((h for h in schema.headers if _ADMISSION_DATE_RE.search(h)), None)
    if adm_col and adm_col != schema.primary_date:
        adm_chart = build_monthly_omf_line_chart(rows, schema, title="Admission (Inflow)", date_col=adm_col)
        if adm_chart:
            res.charts.append(adm_chart)
    dis_date_col = next((h for h in schema.headers if _DISCHARGE_DATE_RE.search(h)), None)
    if dis_date_col and dis_date_col != schema.primary_date:
        dis_chart = build_monthly_omf_line_chart(rows, schema, title="Discharge (Outflow)", date_col=dis_date_col)
        if dis_chart:
            res.charts.append(dis_chart)

    prescribed = _build_services_breakdown_chart(
        rows, schema, pattern=_PRESCRIBED_SVC_RE, title="Prescribed Services"
    )
    if prescribed:
        res.charts.append(prescribed)
        res.used_kinds.add("services_by_sex")
    support = _build_services_breakdown_chart(
        rows, schema, pattern=_SUPPORT_SVC_RE, title="Support Services"
    )
    if support and len(res.charts) < 6:
        res.charts.append(support)

    remaining_slots = max(0, 6 - len(res.charts))
    if remaining_slots > 0:
        demo_charts, demo_cols = collect_official_demographic_charts(
            rows, schema, used_cols=res.used_cols, max_panels=remaining_slots
        )
        res.charts.extend(demo_charts)
        res.used_cols.update(demo_cols)
        if schema.sex_col and schema.sex_col.lower() in demo_cols:
            res.used_kinds.add("sex_split")
    return res


def _compute_sqd_scores(
    rows: list[dict[str, str]],
    sqd_cols: list[tuple[int, str]],
) -> tuple[list[dict[str, Any]], int, int]:
    sqd_data: list[dict[str, Any]] = []
    total_pos = 0
    total_valid = 0
    for num, col in sqd_cols:
        pos = 0
        valid = 0
        for r in rows:
            val = _parse_likert_score(r.get(col, ""))
            if val is not None:
                valid += 1
                if val >= 4.0:
                    pos += 1
        if valid > 0:
            if num >= 1:
                total_pos += pos
                total_valid += valid
            sqd_data.append({"label": f"SQD{num}", "value": round((pos / valid) * 100.0, 1)})
    return sqd_data, total_pos, total_valid


def _build_section_csm_chart(
    rows: list[dict[str, str]],
    sec_col: str,
    sqd_cols: list[tuple[int, str]],
) -> tuple[dict[str, Any] | None, str]:
    rated_cols = [(n, c) for n, c in sqd_cols if n >= 1] or sqd_cols
    sec_pos: Counter[str] = Counter()
    sec_tot: Counter[str] = Counter()
    for r in rows:
        sec_name = sanitize_prompt_label(r.get(sec_col, ""), 28)
        if not is_non_empty_entry(sec_name):
            continue
        for _num, col in rated_cols:
            val = _parse_likert_score(r.get(col, ""))
            if val is not None:
                sec_tot[sec_name] += 1
                if val >= 4.0:
                    sec_pos[sec_name] += 1
    if not sec_tot:
        return None, "N/A"
    sec_pts = [
        {"label": sec, "value": round((sec_pos[sec] / cnt) * 100.0, 1)}
        for sec, cnt in sorted(sec_tot.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ]
    return (
        {
            "title": "CSM Rating by Section",
            "subtitle": "ARTA MC 2023-05 (% Strongly Agree / Agree)",
            "chartType": "bar",
            "valueFormat": "percent",
            "xKey": "label",
            "series": [{"key": "value", "label": "CSM %"}],
            "data": sec_pts,
        },
        str(sec_pts[0]["label"]),
    )


def build_subcart_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
) -> PresetResult:
    """DB #2 SubCART Monitoring Tool ARTA MC 2023-05 CSM / SQD executive preset."""
    seen_sqd: dict[int, str] = {}
    for h in schema.headers:
        if _SQD_EXCLUDE_RE.search(h):
            continue
        m = _SQD_COL_RE.search(h)
        if m and int(m.group(1)) not in seen_sqd:
            seen_sqd[int(m.group(1))] = h
    sqd_cols = sorted(seen_sqd.items(), key=lambda item: item[0])
    sqd_data, total_pos, total_valid = _compute_sqd_scores(rows, sqd_cols)

    if total_valid > 0:
        overall_pct = round((total_pos / total_valid) * 100.0, 1)
        score_str = f"{overall_pct:.1f}%"
        tier = (
            "Outstanding" if overall_pct >= 95.0
            else "Very Satisfactory" if overall_pct >= 90.0
            else "Satisfactory" if overall_pct >= 80.0
            else "Fair" if overall_pct >= 60.0
            else "Poor"
        )
    else:
        score_str, tier = "N/A", "N/A"

    sec_col = next((h for h in schema.headers if _SECTION_COL_RE.search(h)), None)
    sec_chart, top_sec_label = (
        _build_section_csm_chart(rows, sec_col, sqd_cols)
        if (sec_col and sqd_cols)
        else (None, "N/A")
    )

    res = PresetResult(
        kpis=[
            {"label": "Total Surveys", "value": f"{len(rows):,}"},
            {"label": "Overall CSM Score", "value": score_str},
            {"label": "ARTA Tier", "value": tier},
            {"label": "Top Volume Section", "value": top_sec_label[:20]},
        ],
        charts=[],
        used_cols={c.lower() for _, c in sqd_cols},
    )
    if sqd_data:
        res.charts.append(
            {
                "title": "SQD Satisfaction Ratings",
                "subtitle": "% Rated 4–5 (Agree / Strongly Agree)",
                "chartType": "bar",
                "valueFormat": "percent",
                "xKey": "label",
                "series": [{"key": "value", "label": "CSM %"}],
                "data": sqd_data,
            }
        )
    if sec_chart and sec_col:
        res.charts.append(sec_chart)
        res.used_cols.add(sec_col.lower())
    ctype_col = next((h for h in schema.headers if _CLIENT_TYPE_COL_RE.search(h)), None)
    if ctype_col:
        ct_chart = build_category_chart(rows, ctype_col, title="Client Type Breakdown", chart_type="pie")
        if ct_chart:
            res.charts.append(ct_chart)
            res.used_cols.add(ctype_col.lower())
    trend = build_monthly_trend_with_benchmark_chart(
        rows, schema, title="Monthly Survey Volume", all_rows=all_rows, series_label="Surveys"
    )
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    return res


def _build_yes_no_eligibility_chart(rows: list[dict[str, str]], flag_col: str) -> dict[str, Any] | None:
    counts: Counter[str] = Counter()
    for r in rows:
        raw = sanitize_prompt_label(r.get(flag_col, ""), 16).lower()
        if raw == "yes":
            counts["Yes (Eligible)"] += 1
        elif raw == "no":
            counts["No (Ineligible)"] += 1
        elif raw and raw not in _BLANK_SENTINELS:
            counts[raw.title()] += 1
    if not counts:
        return None
    return {
        "title": "MAIFIP Eligibility (Yes / No)",
        "subtitle": f"{sum(counts.values()):,} evaluated records",
        "chartType": "pie",
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Records"}],
        "data": [{"label": k, "value": v} for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))],
    }


def build_social_class_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
) -> PresetResult:
    """DB #10 Social Classification & MAIFIP preset aligned to Monthly v4-18.pdf Page 7."""
    flag_col = next((h for h in schema.headers if _MAIFIP_FLAG_RE.search(h)), None)
    amt_col = next((h for h in schema.headers if h != flag_col and _MAIFIP_AMT_RE.search(h)), None)
    tier_col = next((h for h in schema.headers if _DISCOUNT_TIER_RE.search(h)), None)
    price_col = next(
        (h for h in schema.headers if h not in {flag_col, amt_col} and _PRICE_COL_RE.search(h)),
        None,
    )

    yes_cnt = 0
    maifip_sum = 0.0
    for r in rows:
        is_yes = (
            sanitize_prompt_label(r.get(flag_col, ""), 16).lower() == "yes"
            if flag_col
            else True
        )
        if flag_col and is_yes:
            yes_cnt += 1
        if amt_col and is_yes:
            v = parse_safe_float(r.get(amt_col, ""))
            if v is not None and v > 0 and math.isfinite(maifip_sum + v):
                maifip_sum += v

    pct_yes = (yes_cnt / len(rows) * 100.0) if (rows and flag_col) else 0.0
    kpis = [{"label": "Total Records", "value": f"{len(rows):,}"}]
    if flag_col:
        kpis.append({"label": "MAIFIP Eligible", "value": f"{yes_cnt:,}"})
    if amt_col:
        kpis.append({"label": "Est. MAIFIP Covered", "value": f"₱{maifip_sum:,.2f}"})
    if flag_col:
        kpis.append({"label": "MAIFIP Share", "value": f"{pct_yes:.1f}%"})

    res = PresetResult(kpis=kpis[:4], charts=[])
    trend = build_monthly_trend_with_benchmark_chart(
        rows, schema, title="Social Classification", all_rows=all_rows, series_label="Assessments"
    )
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    if tier_col:
        t_chart = build_category_chart(rows, tier_col, title="Social Classification Tiers", chart_type="bar")
        if t_chart:
            res.charts.append(t_chart)
            res.used_cols.add(tier_col.lower())
    if flag_col:
        f_chart = _build_yes_no_eligibility_chart(rows, flag_col)
        if f_chart:
            res.charts.append(f_chart)
            res.used_cols.add(flag_col.lower())

    val_col = amt_col or price_col
    if tier_col and val_col:
        is_maifip_val = val_col == amt_col and flag_col is not None
        tier_sums: defaultdict[str, float] = defaultdict(float)
        for r in rows:
            if is_maifip_val and sanitize_prompt_label(r.get(flag_col, ""), 16).lower() != "yes":
                continue
            t_lbl = sanitize_prompt_label(r.get(tier_col, ""), 28)
            v = parse_safe_float(r.get(val_col, ""))
            if is_non_empty_entry(t_lbl) and v is not None and v > 0 and math.isfinite(tier_sums[t_lbl] + v):
                tier_sums[t_lbl] += v
        if tier_sums:
            c_data = [
                {"label": k, "value": round(v, 2)}
                for k, v in sorted(tier_sums.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
            ]
            res.charts.append(
                {
                    "title": f"{compact_header_label(val_col, 22)} by Tier",
                    "subtitle": "Eligible amount in PHP" if is_maifip_val else "Total amount in PHP",
                    "chartType": "bar",
                    "valueFormat": "currency",
                    "xKey": "label",
                    "series": [{"key": "value", "label": "PHP"}],
                    "data": c_data,
                }
            )
    return res


def _parse_expiry_date(raw: Any) -> date | None:
    text = str(raw or "").strip()
    if not text:
        return None
    full_dt = parse_full_date(text)
    if full_dt is not None:
        return full_dt
    yr, mo = parse_year_month(text)
    if yr and mo:
        last_day = calendar.monthrange(int(yr), mo)[1]
        return date(int(yr), mo, last_day)
    return None


def build_pharmacy_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
) -> PresetResult:
    """DB #13 Pharmacy Dashboard inventory & exact-date expiry preset."""
    stock_col = next((h for h in schema.headers if _STOCK_COL_RE.search(h)), None)
    cat_col = next((h for h in schema.headers if _DRUG_CAT_RE.search(h)), None)
    med_col = next((h for h in schema.headers if _MED_NAME_RE.search(h)), None) or schema.primary_name
    exp_col = next((h for h in schema.headers if _EXPIRY_COL_RE.search(h)), None)

    total_units = 0.0
    low_stock = 0
    expiring_90 = 0
    today = date.today()
    expiry_buckets: Counter[str] = Counter()

    for r in rows:
        if stock_col:
            v = parse_safe_float(r.get(stock_col, ""))
            if v is not None:
                pos_v = max(0.0, v)
                if math.isfinite(total_units + pos_v):
                    total_units += pos_v
                if v <= 10:
                    low_stock += 1
        if exp_col:
            exp_dt = _parse_expiry_date(r.get(exp_col, ""))
            if exp_dt is not None:
                days = (exp_dt - today).days
                if days < 0:
                    expiry_buckets["Expired"] += 1
                elif days <= 90:
                    expiry_buckets["<= 90 Days"] += 1
                    expiring_90 += 1
                elif days <= 180:
                    expiry_buckets["91–180 Days"] += 1
                else:
                    expiry_buckets["> 180 Days"] += 1

    kpis = [{"label": "Medicine Items", "value": f"{len(rows):,}"}]
    if stock_col:
        kpis.append({"label": "Total Stock Units", "value": f"{int(round(total_units)):,}"})
        kpis.append({"label": "Low Stock (<=10)", "value": f"{low_stock:,}"})
    if exp_col:
        kpis.append({"label": "Expiring <=90d", "value": f"{expiring_90:,}"})

    res = PresetResult(kpis=kpis[:4], charts=[])
    if cat_col:
        c_chart = build_category_chart(rows, cat_col, title="Items by Drug Category", chart_type="bar")
        if c_chart:
            res.charts.append(c_chart)
            res.used_cols.add(cat_col.lower())
    if med_col and stock_col:
        med_totals: defaultdict[str, float] = defaultdict(float)
        for r in rows:
            name = sanitize_prompt_label(r.get(med_col, ""), 28)
            val = parse_safe_float(r.get(stock_col, ""))
            if is_non_empty_entry(name) and val is not None and val > 0 and math.isfinite(med_totals[name] + val):
                med_totals[name] += val
        if med_totals:
            m_data = [
                {"label": k, "value": round(v, 1)}
                for k, v in sorted(med_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
            ]
            res.charts.append(
                {
                    "title": f"Top Medicines by {compact_header_label(stock_col, 18)}",
                    "subtitle": f"Top {len(m_data)} items",
                    "chartType": "bar",
                    "layout": "vertical",
                    "valueFormat": "number",
                    "xKey": "label",
                    "series": [{"key": "value", "label": "Units"}],
                    "data": m_data,
                }
            )
            res.used_cols.add(med_col.lower())
    if expiry_buckets:
        e_data = [{"label": k, "value": v} for k, v in expiry_buckets.items() if v > 0]
        res.charts.append(
            {
                "title": "Expiration Risk Windows",
                "subtitle": f"{sum(expiry_buckets.values()):,} dated items",
                "chartType": "pie",
                "valueFormat": "number",
                "xKey": "label",
                "series": [{"key": "value", "label": "Items"}],
                "data": e_data,
            }
        )
        if exp_col:
            res.used_cols.add(exp_col.lower())
    trend = build_monthly_trend_with_benchmark_chart(
        rows, schema, title="Monthly Pharmacy Activity", all_rows=all_rows, series_label="Entries"
    )
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    return res


def fill_generic_charts(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    preset: PresetResult,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
    min_target: int = 4,
    max_charts: int = 8,
) -> list[dict[str, Any]]:
    """Tops up a workbook dashboard up to min_target non-redundant panels using deduplicated kinds & columns."""
    charts = list(preset.charts[:max_charts])
    used_titles = {c["title"].lower() for c in charts}
    used_kinds = set(preset.used_kinds)
    used_cols = set(preset.used_cols)

    def _add(chart: dict[str, Any] | None, *, kind: str = "", col: str = "") -> None:
        if not chart or len(charts) >= min_target:
            return
        if kind and kind in used_kinds:
            return
        if col and col.lower() in used_cols:
            return
        if chart["title"].lower() in used_titles:
            return
        charts.append(chart)
        used_titles.add(chart["title"].lower())
        if kind:
            used_kinds.add(kind)
        if col:
            used_cols.add(col.lower())

    if len(charts) < min_target:
        demo_charts, demo_cols = collect_official_demographic_charts(
            rows, schema, used_cols=used_cols, max_panels=min_target - len(charts)
        )
        for dc in demo_charts:
            _add(dc)
        used_cols.update(demo_cols)
        if schema.sex_col and schema.sex_col.lower() in demo_cols:
            used_kinds.add("sex_split")

    _add(
        build_monthly_trend_with_benchmark_chart(
            rows, schema, title="Monthly Activity Trend", all_rows=all_rows
        ),
        kind="monthly",
    )
    _add(build_multi_tab_chart(rows), kind="multi_tab")
    _add(build_services_by_sex_chart(rows, schema, title="Services Rendered by Sex"), kind="services_by_sex")
    _add(build_sex_split_chart(rows, schema, title="Gender"), kind="sex_split")

    if len(charts) < min_target:
        for col in schema.headers:
            if (
                col in {"_Tab", schema.sex_col, schema.primary_name}
                or col in schema.date_cols
                or col.lower() in used_cols
            ):
                continue
            if any(h in col.lower() for h in _CAT_COL_HINTS):
                _add(build_category_chart(rows, col), col=col)
                if len(charts) >= min_target:
                    break

    if len(charts) < 2:
        col_counts: list[dict[str, Any]] = []
        for col in schema.headers:
            if col in {"_Tab", schema.primary_name} or col in schema.date_cols:
                continue
            cnt = sum(1 for r in rows if is_non_empty_entry(str(r.get(col, ""))))
            if cnt > 0:
                col_counts.append({"label": compact_header_label(col, 24), "value": cnt})
        col_counts.sort(key=lambda item: (-int(item["value"]), str(item["label"])))
        if col_counts:
            _add(
                {
                    "title": "Most Populated Columns",
                    "subtitle": f"Across {len(rows):,} active records",
                    "chartType": "bar",
                    "valueFormat": "number",
                    "xKey": "label",
                    "series": [{"key": "value", "label": "Non-Empty Rows"}],
                    "data": col_counts[:8],
                },
                kind="populated_cols",
            )
    return assign_grid_spans(charts, max_charts=max_charts)
