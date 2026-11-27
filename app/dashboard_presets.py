"""Database-aware multi-chart executive dashboard presets for DOH-TRCLU Institutional Databases."""

from __future__ import annotations

import calendar
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
import math
import re
from typing import Any

from app.sheet_analytics import (
    WorkbookSchema,
    _CAT_COL_HINTS,
    _collect_scope_clients,
    _is_non_service_helper_column,
    _normalize_sex,
    compact_header_label,
    is_non_empty_entry,
    parse_full_date,
    parse_year_month,
    resolve_split_name_columns,
    sanitize_prompt_label,
)

_NUMERIC_CLEAN_RE = re.compile(r"(?:php|[₱,\s%])", re.IGNORECASE)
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
_YAKAP_STATUS_RE = re.compile(r"\b(enlistment\s+status|yakap\s+status|status)\b", re.IGNORECASE)
_YAKAP_EXCLUDED_STATUS_RE = re.compile(r"\b(civil|marital|employment|payment|billing)\b", re.IGNORECASE)
_YAKAP_CHECKUP_RE = re.compile(r"consultation|check[\s-]*up|service|package", re.IGNORECASE)
_IF_PWUD_RE = re.compile(r"if\s+pwud|pwud\s+vs|client\s+type", re.IGNORECASE)
_PHASE_COL_RE = re.compile(r"\bphase\b", re.IGNORECASE)
_LOCATION_COL_RE = re.compile(r"\b(location|dorm|dormitory|ward)\b", re.IGNORECASE)
_AGE_COL_RE = re.compile(r"^\s*age\s*$|\bage\b", re.IGNORECASE)
_STOCK_COL_RE = re.compile(r"\b(stock(?:\s+balance)?|balance|qty|quantity|on[\s-]*hand|available)\b", re.IGNORECASE)
_DRUG_CAT_RE = re.compile(r"\b(category|class|drug\s+type|classification|group)\b", re.IGNORECASE)
_MED_NAME_RE = re.compile(r"\b(medicine|drug|item|generic|brand|product)\b", re.IGNORECASE)
_EXPIRY_COL_RE = re.compile(r"\b(expir(?:y|ation|ing))\b", re.IGNORECASE)

_AUTHORIZED_RESIDENTIAL_BEDS = 106
_FIRST_TRANCHE_PESO_VALUE = 680.0
_PATIENT_DB_NUMBERS = frozenset({3, 6})


@dataclass
class PresetResult:
    """Structured output of a DB-specific dashboard preset with deduplication metadata."""

    kpis: list[dict[str, str]]
    charts: list[dict[str, Any]]
    used_kinds: set[str] = field(default_factory=set)
    used_cols: set[str] = field(default_factory=set)


def entity_label(db_number: int | None, plural: bool = True) -> str:
    """Returns TRC-compliant entity noun (Patients for MedDetox/Residential; Clients for all other TRC DBs)."""
    if db_number in _PATIENT_DB_NUMBERS:
        return "Patients" if plural else "Patient"
    if db_number is not None:
        return "Clients" if plural else "Client"
    return "Records" if plural else "Record"


def parse_safe_float(raw: Any) -> float | None:
    """Parses finite numbers from cells, stripping PHP/₱/commas/% and rejecting NaN/Inf."""
    text = sanitize_prompt_label(str(raw or ""), 40)
    if not text:
        return None
    cleaned = _NUMERIC_CLEAN_RE.sub("", text).strip()
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_likert_score(raw: Any) -> float | None:
    """Parses numeric (1-5) or textual ('5 - Strongly Agree', 'Agree') ARTA CSM Likert scores."""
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


def assign_grid_spans(charts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assigns clean 2-column grid spans so 1- and 3-chart dashboards never leave an orphan cell."""
    if not charts:
        return []
    out = [dict(c) for c in charts[:4]]
    if len(out) == 1:
        out[0]["span"] = "full"
    elif len(out) == 3:
        out[0]["span"] = "full"
        out[1]["span"] = "half"
        out[2]["span"] = "half"
    else:
        for item in out:
            item.setdefault("span", "half")
    return out


def build_monthly_trend_chart(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    title: str = "Monthly Trend",
) -> dict[str, Any] | None:
    """Builds a chronological monthly area chart (requires >= 2 distinct months)."""
    primary_date = schema.primary_date
    if not primary_date:
        return None
    ym_c: Counter[str] = Counter(
        f"{yr}-{mo:02d}"
        for r in rows
        for yr, mo in (parse_year_month(str(r.get(primary_date, ""))),)
        if yr and mo
    )
    if len(ym_c) < 2:
        return None
    data = [{"label": k, "value": v} for k, v in sorted(ym_c.items())[-12:]]
    return {
        "title": title,
        "subtitle": f"{len(data)} active months",
        "chartType": "area",
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Records"}],
        "data": data,
    }


def build_sex_split_chart(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    title: str = "Distribution by Sex",
) -> dict[str, Any] | None:
    """Builds a pie chart of Male/Female record counts."""
    sex_col = schema.sex_col
    if not sex_col:
        return None
    freq: Counter[str] = Counter(
        _normalize_sex(str(r.get(sex_col, ""))) for r in rows
    )
    data = [
        {"label": k, "value": v}
        for k, v in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
        if v > 0 and k != "Unspecified"
    ]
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


def build_services_by_sex_chart(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    title: str = "Top Services by Sex",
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


def build_category_chart(
    rows: list[dict[str, str]],
    col: str,
    *,
    title: str | None = None,
    chart_type: str | None = None,
    max_items: int = 8,
) -> dict[str, Any] | None:
    """Builds a frequency bar or pie chart for a bounded categorical column."""
    freq: Counter[str] = Counter(
        val
        for r in rows
        for val in (sanitize_prompt_label(r.get(col, ""), 36),)
        if is_non_empty_entry(val)
    )
    if not freq or len(freq) > 25:
        return None
    top_items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:max_items]
    data = [{"label": k, "value": v} for k, v in top_items]
    chosen_type = chart_type or ("pie" if 2 <= len(data) <= 5 else "bar")
    short_col = compact_header_label(col, 28)
    return {
        "title": title or f"Breakdown by {short_col}",
        "subtitle": f"{sum(d['value'] for d in data):,} tagged records",
        "chartType": chosen_type,
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Count"}],
        "data": data,
    }


def build_age_bracket_chart(
    rows: list[dict[str, str]],
    age_col: str,
) -> dict[str, Any] | None:
    """Builds an age-bracket bar chart across standard clinical cohorts."""
    buckets = {
        "<18": 0,
        "18–25": 0,
        "26–35": 0,
        "36–45": 0,
        "46–59": 0,
        "60+": 0,
    }
    total = 0
    for r in rows:
        val = parse_safe_float(r.get(age_col, ""))
        if val is None or val <= 0 or val > 120:
            continue
        total += 1
        if val < 18:
            buckets["<18"] += 1
        elif val <= 25:
            buckets["18–25"] += 1
        elif val <= 35:
            buckets["26–35"] += 1
        elif val <= 45:
            buckets["36–45"] += 1
        elif val <= 59:
            buckets["46–59"] += 1
        else:
            buckets["60+"] += 1
    if total < 2:
        return None
    data = [{"label": k, "value": v} for k, v in buckets.items() if v > 0]
    if len(data) < 2:
        return None
    return {
        "title": "Age Distribution",
        "subtitle": f"{total:,} records with age",
        "chartType": "bar",
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Count"}],
        "data": data,
    }


def build_multi_tab_chart(rows: list[dict[str, str]]) -> dict[str, Any] | None:
    """Builds a bar chart comparing record volumes across worksheet tabs."""
    tab_counts = Counter(
        sanitize_prompt_label(r.get("_Tab", ""), 36) or "Primary Tab"
        for r in rows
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
    kpis: list[dict[str, str]] = [
        {"label": "Active Records", "value": f"{len(rows):,}"},
    ]
    has_names = bool(
        schema.primary_name or resolve_split_name_columns(schema.headers) is not None
    )
    uniq = (
        len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
        if has_names
        else 0
    )
    if uniq > 0:
        kpis.append({"label": f"Unique {noun}", "value": f"{uniq:,}"})
    sex_col = schema.sex_col
    if sex_col:
        sex_c = Counter(_normalize_sex(str(r.get(sex_col, ""))) for r in rows)
        m_cnt = sex_c.get("Male", 0)
        f_cnt = sex_c.get("Female", 0)
        if m_cnt + f_cnt > 0:
            kpis.append({"label": "Male / Female", "value": f"{m_cnt:,} / {f_cnt:,}"})
    return kpis


def build_residential_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> PresetResult:
    """DB #6 Form 4 - Residential executive preset (occupancy vs. 106 authorized beds)."""
    has_names = bool(
        schema.primary_name or resolve_split_name_columns(schema.headers) is not None
    )
    uniq = (
        len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
        if has_names
        else len(rows)
    )
    occ_pct = min(999.9, (uniq / float(_AUTHORIZED_RESIDENTIAL_BEDS)) * 100.0)
    kpis = [
        {"label": "Unique Patients", "value": f"{uniq:,}"},
        {"label": "Active Records", "value": f"{len(rows):,}"},
        {"label": "Est. Occupancy (106 Beds)", "value": f"{occ_pct:.1f}%"},
    ]
    sex_col = schema.sex_col
    if sex_col:
        sex_c = Counter(_normalize_sex(str(r.get(sex_col, ""))) for r in rows)
        kpis.append(
            {
                "label": "Male / Female",
                "value": f"{sex_c.get('Male', 0):,} / {sex_c.get('Female', 0):,}",
            }
        )

    res = PresetResult(kpis=kpis[:4], charts=[])
    trend = build_monthly_trend_chart(rows, schema, title="Monthly Residential Census")
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    svc_sex = build_services_by_sex_chart(rows, schema, title="Services Rendered by Sex")
    if svc_sex:
        res.charts.append(svc_sex)
        res.used_kinds.add("services_by_sex")
    phase_col = next((h for h in schema.headers if _PHASE_COL_RE.search(h)), None)
    if phase_col:
        phase_chart = build_category_chart(rows, phase_col, title="Patients by Phase", chart_type="pie")
        if phase_chart:
            res.charts.append(phase_chart)
            res.used_cols.add(phase_col.lower())
    loc_col = next((h for h in schema.headers if _LOCATION_COL_RE.search(h)), None)
    if loc_col and len(res.charts) < 4:
        loc_chart = build_category_chart(rows, loc_col, title="Dormitory / Location Breakdown", chart_type="bar")
        if loc_chart:
            res.charts.append(loc_chart)
            res.used_cols.add(loc_col.lower())
    age_col = next((h for h in schema.headers if _AGE_COL_RE.search(h)), None)
    if age_col and len(res.charts) < 4:
        age_chart = build_age_bracket_chart(rows, age_col)
        if age_chart:
            res.charts.append(age_chart)
            res.used_cols.add(age_col.lower())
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
            sqd_data.append(
                {"label": f"SQD{num}", "value": round((pos / valid) * 100.0, 1)}
            )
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
            "Outstanding"
            if overall_pct >= 95.0
            else "Very Satisfactory"
            if overall_pct >= 90.0
            else "Satisfactory"
            if overall_pct >= 80.0
            else "Fair"
            if overall_pct >= 60.0
            else "Poor"
        )
    else:
        score_str = "N/A"
        tier = "N/A"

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
    trend = build_monthly_trend_chart(rows, schema, title="Monthly Survey Volume")
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    return res


def build_konsulta_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> PresetResult:
    """DB #4 Form 2 - KONSULTA / Yakap executive preset."""
    check_col = next((h for h in schema.headers if _YAKAP_CHECKUP_RE.search(h)), None)
    fpe_cnt = 0
    followup_cnt = 0
    if check_col:
        for r in rows:
            val = str(r.get(check_col, "")).lower()
            if "fpe" in val or "first patient" in val:
                fpe_cnt += 1
            elif "follow" in val:
                followup_cnt += 1
    tranche_val = fpe_cnt * _FIRST_TRANCHE_PESO_VALUE
    res = PresetResult(
        kpis=[
            {"label": "Total Encounters", "value": f"{len(rows):,}"},
            {"label": "FPE Visits", "value": f"{fpe_cnt:,}"},
            {"label": "Est. 1st Tranche", "value": f"₱{tranche_val:,.2f}"},
            {"label": "Follow-Up Visits", "value": f"{followup_cnt:,}"},
        ],
        charts=[],
    )
    status_col = next(
        (
            h
            for h in schema.headers
            if _YAKAP_STATUS_RE.search(h) and not _YAKAP_EXCLUDED_STATUS_RE.search(h)
        ),
        None,
    )
    if status_col:
        st_chart = build_category_chart(rows, status_col, title="Yakap Enlistment Status", chart_type="pie")
        if st_chart:
            res.charts.append(st_chart)
            res.used_cols.add(status_col.lower())
    if check_col:
        ck_chart = build_category_chart(rows, check_col, title="Consultation / Package Types", chart_type="bar")
        if ck_chart:
            res.charts.append(ck_chart)
            res.used_cols.add(check_col.lower())
    pwud_col = next((h for h in schema.headers if _IF_PWUD_RE.search(h)), None)
    if pwud_col:
        pw_chart = build_category_chart(rows, pwud_col, title="PWUD vs. Non-PWUD Split", chart_type="pie")
        if pw_chart:
            res.charts.append(pw_chart)
            res.used_cols.add(pwud_col.lower())
    trend = build_monthly_trend_chart(rows, schema, title="Monthly PCSU Encounters")
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    return res


def _build_yes_no_eligibility_chart(
    rows: list[dict[str, str]],
    flag_col: str,
) -> dict[str, Any] | None:
    """Counts Yes / No / Unspecified MAIFIP eligibility explicitly without stripping 'No'."""
    counts: Counter[str] = Counter()
    for r in rows:
        raw = sanitize_prompt_label(r.get(flag_col, ""), 16).lower()
        if raw == "yes":
            counts["Yes (Eligible)"] += 1
        elif raw == "no":
            counts["No (Ineligible)"] += 1
        elif raw:
            counts[raw.title()] += 1
    if not counts:
        return None
    data = [
        {"label": k, "value": v}
        for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "title": "MAIFIP Eligibility (Yes / No)",
        "subtitle": f"{sum(counts.values()):,} evaluated records",
        "chartType": "pie",
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Records"}],
        "data": data,
    }


def build_social_class_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> PresetResult:
    """DB #10 Social Classification & MAIFIP preset (strictly gating automated MAIFIP sums on Flag == Yes)."""
    flag_col = next((h for h in schema.headers if _MAIFIP_FLAG_RE.search(h)), None)
    amt_col = next(
        (h for h in schema.headers if h != flag_col and _MAIFIP_AMT_RE.search(h)),
        None,
    )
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
            if v is not None and v > 0:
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
            if is_non_empty_entry(t_lbl) and v is not None and v > 0:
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
    trend = build_monthly_trend_chart(rows, schema, title="Monthly Social Classification")
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    return res


def _parse_expiry_date(raw: Any) -> date | None:
    """Parses exact expiration date first; falls back to calendar month-end when only Year/Month exists."""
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
                total_units += max(0.0, v)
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
            if is_non_empty_entry(name) and val is not None and val > 0:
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
    trend = build_monthly_trend_chart(rows, schema, title="Monthly Pharmacy Activity")
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    return res


def fill_generic_charts(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    preset: PresetResult,
) -> list[dict[str, Any]]:
    """Tops up a workbook dashboard to 3–4 non-redundant panels using deduplicated kinds & columns."""
    charts = list(preset.charts)
    used_titles = {c["title"].lower() for c in charts}
    used_kinds = set(preset.used_kinds)
    used_cols = set(preset.used_cols)

    def _add(chart: dict[str, Any] | None, *, kind: str = "", col: str = "") -> None:
        if not chart or len(charts) >= 4:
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

    _add(build_monthly_trend_chart(rows, schema, title="Monthly Activity Trend"), kind="monthly")
    _add(build_multi_tab_chart(rows), kind="multi_tab")
    _add(build_services_by_sex_chart(rows, schema, title="Services by Sex"), kind="services_by_sex")
    _add(build_sex_split_chart(rows, schema, title="Sex Distribution"), kind="sex_split")

    if len(charts) < 4:
        for col in schema.headers:
            if (
                col in {"_Tab", schema.sex_col, schema.primary_name}
                or col in schema.date_cols
                or col.lower() in used_cols
            ):
                continue
            if any(h in col.lower() for h in _CAT_COL_HINTS):
                _add(build_category_chart(rows, col), col=col)
                if len(charts) >= 4:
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
    return assign_grid_spans(charts)
