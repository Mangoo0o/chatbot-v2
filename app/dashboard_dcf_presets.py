"""Consolidated Daily Census Form dashboard presets (Form 1 ER, Form 2 YAKAP, Form 5 Patient Nav, Form 6 Lab/DFW)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
import re
from typing import Any

from app.dashboard_demographics import (
    AGE_COL_RE,
    build_monthly_trend_with_benchmark_chart,
    build_official_age_group_chart,
    normalize_program_modality,
)
from app.sheet_analytics import (
    WorkbookSchema,
    _normalize_sex,
    compact_header_label,
    is_non_empty_entry,
    sanitize_prompt_label,
)

_BLANK_SENTINELS = frozenset({"", "-", "—", "–", ".", "n/a", "na", "null", "nil"})
_FIRST_TRANCHE_PESO_VALUE = 680.0

_ER_PROGRAM_RE = re.compile(r"\b(program|admission\s+type|service|modality|case\s+type)\b", re.IGNORECASE)
_DISPOSITION_COL_RE = re.compile(
    r"\b(disposition|referral(?:\s+type)?|er\s+outcome|action\s+taken)\b",
    re.IGNORECASE,
)
_INTRA_REF_RE = re.compile(r"\b(?:intra[\s-]*referral|internal(?:\s+referral)?|intra)\b", re.IGNORECASE)
_INTER_REF_RE = re.compile(r"\b(?:inter[\s-]*referral|external(?:\s+referral)?)\b", re.IGNORECASE)
_NEGATED_ADMIT_RE = re.compile(r"\b(?:not\s+admit\w*|unadmit\w*|refused|declined)\b", re.IGNORECASE)
_MANAGED_RE = re.compile(r"\b(?:manag\w*|treat\w*|admit\w*)\b", re.IGNORECASE)

_YAKAP_STATUS_RE = re.compile(r"\b(enlistment\s+status|yakap\s+status|status)\b", re.IGNORECASE)
_YAKAP_EXCLUDED_STATUS_RE = re.compile(
    r"\b(civil|marital|employment|payment|billing)\b",
    re.IGNORECASE,
)
_YAKAP_CHECKUP_RE = re.compile(r"consultation|check[\s-]*up|service|package", re.IGNORECASE)
_IF_PWUD_RE = re.compile(r"if\s+pwud|pwud\s+vs|pwud\s+status|client\s+type", re.IGNORECASE)
_NON_PWUD_RE = re.compile(r"\b(?:non[\s-]*pwud|not\s+pwud)\b", re.IGNORECASE)
_PWUD_RE = re.compile(r"\bpwud\b", re.IGNORECASE)

_NAV_REASON_RE = re.compile(r"\b(reason|purpose|concern|inquiry|service\s+requested)\b", re.IGNORECASE)
_NAV_MEDIUM_RE = re.compile(
    r"\b(medium|channel|mode\s+of\s+(?:contact|visit)|contact\s+type|walk[\s-]*in)\b",
    re.IGNORECASE,
)

_DFW_TYPE_RE = re.compile(r"\b(dfw\s+(?:category|type|class\w*)|category|client\s+type|classification)\b", re.IGNORECASE)
_DFW_TYPE_EXCLUDE_RE = re.compile(r"\b(status|date|award)\b", re.IGNORECASE)
_DFW_COLLECTION_RE = re.compile(r"\b(collection\s+(?:type|mode|venue)|scheme|venue)\b", re.IGNORECASE)
_DFW_STATUS_RE = re.compile(r"\b(dfw\s+status|award\w*\s+status|testing\s+status|status)\b", re.IGNORECASE)
_NON_DFW_RE = re.compile(r"\b(?:non[\s-]*dfw|not\s+dfw)\b", re.IGNORECASE)
_DFW_VAL_RE = re.compile(r"\b(?:dfw|drug[\s-]*free|workplace)\b", re.IGNORECASE)


@dataclass
class PresetResult:
    """Structured output of a DB-specific dashboard preset with deduplication metadata."""

    kpis: list[dict[str, str]]
    charts: list[dict[str, Any]]
    used_kinds: set[str] = field(default_factory=set)
    used_cols: set[str] = field(default_factory=set)


def build_category_chart(
    rows: list[dict[str, str]],
    col: str,
    *,
    title: str | None = None,
    chart_type: str | None = None,
    max_items: int = 8,
    layout: str | None = None,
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
    chart: dict[str, Any] = {
        "title": title or f"Breakdown by {short_col}",
        "subtitle": f"{sum(d['value'] for d in data):,} tagged records",
        "chartType": chosen_type,
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Count"}],
        "data": data,
    }
    if layout == "vertical" and chosen_type == "bar":
        chart["layout"] = "vertical"
    return chart


def sex_pct_kpi(rows: Sequence[dict[str, str]], sex_col: str | None) -> dict[str, str] | None:
    """Formats Male / Female split with counts and percentages matching COH-IC-010-0/011-0."""
    if not sex_col:
        return None
    sex_c = Counter(_normalize_sex(str(r.get(sex_col, ""))) for r in rows)
    m_cnt = sex_c.get("Male", 0)
    f_cnt = sex_c.get("Female", 0)
    tot = m_cnt + f_cnt
    if tot == 0:
        return None
    m_pct = round((m_cnt / tot) * 100)
    f_pct = round((f_cnt / tot) * 100)
    return {"label": "Male / Female", "value": f"{m_cnt:,} ({m_pct}%) / {f_cnt:,} ({f_pct}%)"}


def _count_pwud_split(rows: Sequence[dict[str, str]], pwud_col: str) -> Counter[str]:
    """Counts PWUD vs. Non-PWUD explicitly preserving 'No' and skipping blank/N/A sentinels."""
    counts: Counter[str] = Counter()
    for r in rows:
        raw = sanitize_prompt_label(r.get(pwud_col, ""), 32).lower()
        if raw in _BLANK_SENTINELS or raw == "none":
            continue
        if raw == "no" or _NON_PWUD_RE.search(raw):
            counts["Non-PWUD"] += 1
        elif raw == "yes" or _PWUD_RE.search(raw):
            counts["PWUD"] += 1
        else:
            counts[raw.title()] += 1
    return counts


def build_er_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
) -> PresetResult:
    """DB #3 Form 1 - ER Cases & Admission preset aligned to Monthly v4-18.pdf Page 8 & Pages 4-5."""
    prog_col = next(
        (h for h in schema.headers if _ER_PROGRAM_RE.search(h) and "date" not in h.lower()),
        None,
    )
    disp_col = next(
        (h for h in schema.headers if _DISPOSITION_COL_RE.search(h) and "date" not in h.lower()),
        None,
    )

    prog_counts: Counter[str] = Counter()
    if prog_col:
        for r in rows:
            norm = normalize_program_modality(r.get(prog_col, ""))
            if norm:
                prog_counts[norm] += 1
            else:
                raw = sanitize_prompt_label(r.get(prog_col, ""), 28)
                if is_non_empty_entry(raw):
                    prog_counts[raw] += 1

    disp_counts: Counter[str] = Counter()
    if disp_col:
        for r in rows:
            raw = sanitize_prompt_label(r.get(disp_col, ""), 40).lower()
            if raw in _BLANK_SENTINELS or raw == "none":
                continue
            if _INTRA_REF_RE.search(raw):
                disp_counts["Intra-Referral"] += 1
            elif _INTER_REF_RE.search(raw):
                disp_counts["Inter-Referral"] += 1
            elif _NEGATED_ADMIT_RE.search(raw):
                disp_counts["Not Admitted"] += 1
            elif _MANAGED_RE.search(raw):
                disp_counts["Managed"] += 1
            elif is_non_empty_entry(raw):
                disp_counts[raw.title()] += 1

    kpis: list[dict[str, str]] = [{"label": "Total ER / Admissions", "value": f"{len(rows):,}"}]
    if prog_counts.get("Med Detox", 0) > 0:
        kpis.append({"label": "Medical Detoxification", "value": f"{prog_counts['Med Detox']:,}"})
    if prog_counts.get("DDE", 0) > 0:
        kpis.append({"label": "DDE Admissions", "value": f"{prog_counts['DDE']:,}"})
    if disp_counts.get("Managed", 0) > 0:
        kpis.append({"label": "ER Managed", "value": f"{disp_counts['Managed']:,}"})
    elif (sex_kpi := sex_pct_kpi(rows, schema.sex_col)) is not None:
        kpis.append(sex_kpi)

    res = PresetResult(kpis=kpis[:4], charts=[])
    if prog_counts and prog_col:
        order = ("DDE", "Residential", "Med Detox", "OPD", "ABI", "Aftercare")
        ordered_pts = [{"label": k, "value": prog_counts[k]} for k in order if prog_counts.get(k, 0) > 0]
        for k, v in sorted(prog_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if k not in order and len(ordered_pts) < 8:
                ordered_pts.append({"label": k, "value": v})
        res.charts.append(
            {
                "title": "New Admission by Program",
                "subtitle": f"{sum(p['value'] for p in ordered_pts):,} admissions (DDE / Res / Med Detox / OPD / ABI / ACP)",
                "chartType": "bar",
                "valueFormat": "number",
                "xKey": "label",
                "series": [{"key": "value", "label": "Admissions"}],
                "data": ordered_pts,
            }
        )
        res.used_cols.add(prog_col.lower())

    if disp_counts and disp_col:
        res.charts.append(
            {
                "title": "ER Cases Disposition",
                "subtitle": "Managed vs. Intra-Referral vs. Inter-Referral",
                "chartType": "pie",
                "valueFormat": "number",
                "xKey": "label",
                "series": [{"key": "value", "label": "Cases"}],
                "data": [
                    {"label": k, "value": v}
                    for k, v in sorted(disp_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                ],
            }
        )
        res.used_cols.add(disp_col.lower())

    trend = build_monthly_trend_with_benchmark_chart(
        rows, schema, title="Monthly ER & Admission Trend", all_rows=all_rows, series_label="Cases"
    )
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")

    age_col = next((h for h in schema.headers if AGE_COL_RE.search(h)), None)
    if age_col:
        ac = build_official_age_group_chart(rows, age_col)
        if ac:
            res.charts.append(ac)
            res.used_cols.add(age_col.lower())
    return res


def build_konsulta_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
) -> PresetResult:
    """DB #4 Form 2 - KONSULTA / PhilHealth YAKAP preset aligned to Monthly v4-18.pdf Pages 6 & 8."""
    check_col = next(
        (h for h in schema.headers if _YAKAP_CHECKUP_RE.search(h) and "date" not in h.lower()),
        None,
    )
    status_col = next(
        (
            h
            for h in schema.headers
            if _YAKAP_STATUS_RE.search(h) and not _YAKAP_EXCLUDED_STATUS_RE.search(h)
        ),
        None,
    )
    disp_col = next(
        (h for h in schema.headers if _DISPOSITION_COL_RE.search(h) and "date" not in h.lower()),
        None,
    )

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
            {"label": "YAKAP Cases", "value": f"{len(rows):,}"},
            {"label": "FPE Visits", "value": f"{fpe_cnt:,}"},
            {"label": "Est. 1st Tranche", "value": f"₱{tranche_val:,.2f}"},
            {"label": "Follow-Up Visits", "value": f"{followup_cnt:,}"},
        ],
        charts=[],
    )

    trend = build_monthly_trend_with_benchmark_chart(
        rows, schema, title="YAKAP", all_rows=all_rows, series_label="Clients"
    )
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    if status_col:
        st_chart = build_category_chart(
            rows, status_col, title="PhilHealth YAKAP Enlistment Status", chart_type="bar", layout="vertical"
        )
        if st_chart:
            res.charts.append(st_chart)
            res.used_cols.add(status_col.lower())
    if disp_col:
        dp_chart = build_category_chart(rows, disp_col, title="YAKAP Cases Disposition", chart_type="pie")
        if dp_chart:
            res.charts.append(dp_chart)
            res.used_cols.add(disp_col.lower())
    if check_col:
        ck_chart = build_category_chart(rows, check_col, title="Consultation / Package Types", chart_type="bar")
        if ck_chart:
            res.charts.append(ck_chart)
            res.used_cols.add(check_col.lower())
    pwud_col = next((h for h in schema.headers if _IF_PWUD_RE.search(h)), None)
    if pwud_col and len(res.charts) < 6:
        pw_counts = _count_pwud_split(rows, pwud_col)
        if pw_counts:
            res.charts.append(
                {
                    "title": "PWUD vs. Non-PWUD",
                    "subtitle": f"{sum(pw_counts.values()):,} tagged clients",
                    "chartType": "pie",
                    "valueFormat": "number",
                    "xKey": "label",
                    "series": [{"key": "value", "label": "Clients"}],
                    "data": [{"label": k, "value": v} for k, v in pw_counts.most_common()],
                }
            )
            res.used_cols.add(pwud_col.lower())
    return res


def build_patient_navigation_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
) -> PresetResult:
    """DB #7 Form 5 - Patient Navigation preset aligned to Monthly v4-18.pdf Pages 7 & 8."""
    pwud_col = next((h for h in schema.headers if _IF_PWUD_RE.search(h)), None)
    reason_col = next((h for h in schema.headers if _NAV_REASON_RE.search(h)), None)
    med_col = next((h for h in schema.headers if _NAV_MEDIUM_RE.search(h)), None)

    pwud_c = _count_pwud_split(rows, pwud_col) if pwud_col else Counter()
    kpis: list[dict[str, str]] = [{"label": "Total Navigated Clients", "value": f"{len(rows):,}"}]
    tot_pw = sum(pwud_c.values())
    if tot_pw > 0:
        pw_cnt = pwud_c.get("PWUD", 0)
        npw_cnt = pwud_c.get("Non-PWUD", 0)
        kpis.append({"label": "PWUD", "value": f"{pw_cnt:,} ({round(pw_cnt / tot_pw * 100)}%)"})
        kpis.append({"label": "Non-PWUD", "value": f"{npw_cnt:,} ({round(npw_cnt / tot_pw * 100)}%)"})

    res = PresetResult(kpis=kpis[:4], charts=[])
    trend = build_monthly_trend_with_benchmark_chart(
        rows, schema, title="Patient Navigation", all_rows=all_rows, series_label="Clients"
    )
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    if pwud_c and pwud_col:
        res.charts.append(
            {
                "title": "PWUD vs. Non-PWUD",
                "subtitle": f"{tot_pw:,} navigated clients",
                "chartType": "pie",
                "valueFormat": "number",
                "xKey": "label",
                "series": [{"key": "value", "label": "Clients"}],
                "data": [{"label": k, "value": v} for k, v in pwud_c.most_common()],
            }
        )
        res.used_cols.add(pwud_col.lower())
    if reason_col:
        rc = build_category_chart(rows, reason_col, title="Top Reasons", chart_type="bar", layout="vertical")
        if rc:
            res.charts.append(rc)
            res.used_cols.add(reason_col.lower())
    if med_col:
        mc = build_category_chart(rows, med_col, title="Medium", chart_type="bar")
        if mc:
            res.charts.append(mc)
            res.used_cols.add(med_col.lower())
            if mc["data"] and len(res.kpis) < 4:
                res.kpis.append({"label": "Top Medium", "value": str(mc["data"][0]["label"])[:20]})
    return res


def build_laboratory_dfw_preset(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    all_rows: Sequence[dict[str, str]] | None = None,
) -> PresetResult:
    """DB #8 Form 6 - Laboratory / Drug-Free Workplace preset aligned to Monthly v4-18.pdf Pages 4 & 8."""
    dfw_col = next(
        (
            h
            for h in schema.headers
            if _DFW_TYPE_RE.search(h) and not _DFW_TYPE_EXCLUDE_RE.search(h)
        ),
        None,
    )
    coll_col = next((h for h in schema.headers if _DFW_COLLECTION_RE.search(h)), None)
    status_col = next(
        (
            h
            for h in schema.headers
            if h != dfw_col
            and _DFW_STATUS_RE.search(h)
            and not _YAKAP_EXCLUDED_STATUS_RE.search(h)
        ),
        None,
    )

    dfw_c: Counter[str] = Counter()
    if dfw_col:
        for r in rows:
            raw = sanitize_prompt_label(r.get(dfw_col, ""), 32).lower()
            if raw in _BLANK_SENTINELS or raw == "none":
                continue
            if raw == "no" or _NON_DFW_RE.search(raw):
                dfw_c["Non-DFW"] += 1
            elif raw == "yes" or _DFW_VAL_RE.search(raw):
                dfw_c["DFW"] += 1
            elif is_non_empty_entry(raw):
                dfw_c[raw.title()] += 1

    kpis: list[dict[str, str]] = [{"label": "Total Laboratory Clients", "value": f"{len(rows):,}"}]
    tot_dfw = sum(dfw_c.values())
    if tot_dfw > 0:
        d_cnt = dfw_c.get("DFW", 0)
        nd_cnt = dfw_c.get("Non-DFW", 0)
        kpis.append({"label": "DFW Clients", "value": f"{d_cnt:,} ({round(d_cnt / tot_dfw * 100)}%)"})
        kpis.append({"label": "Non-DFW Clients", "value": f"{nd_cnt:,} ({round(nd_cnt / tot_dfw * 100)}%)"})

    res = PresetResult(kpis=kpis[:4], charts=[])
    trend = build_monthly_trend_with_benchmark_chart(
        rows, schema, title="Drug Test", all_rows=all_rows, series_label="Tests"
    )
    if trend:
        res.charts.append(trend)
        res.used_kinds.add("monthly")
    if dfw_c and dfw_col:
        res.charts.append(
            {
                "title": "DFW vs. Non-DFW",
                "subtitle": f"{tot_dfw:,} laboratory clients",
                "chartType": "pie",
                "valueFormat": "number",
                "xKey": "label",
                "series": [{"key": "value", "label": "Clients"}],
                "data": [{"label": k, "value": v} for k, v in dfw_c.most_common()],
            }
        )
        res.used_cols.add(dfw_col.lower())
    if coll_col:
        cc = build_category_chart(rows, coll_col, title="Collection Type", chart_type="pie")
        if cc:
            res.charts.append(cc)
            res.used_cols.add(coll_col.lower())
    if status_col:
        sc = build_category_chart(rows, status_col, title="DFW Status Pipeline", chart_type="bar", layout="vertical")
        if sc:
            res.charts.append(sc)
            res.used_cols.add(status_col.lower())
    return res
