"""Official DOH-TRCLU Monthly Statistics (COH-IC-010-0 / COH-IC-011-0 / COH-IC-012-0) chart builders."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
import math
import re
from typing import Any

from app.sheet_analytics import (
    WorkbookSchema,
    _normalize_sex,
    extract_canonical_person_name,
    is_non_empty_entry,
    parse_year_month,
    resolve_split_name_columns,
    sanitize_prompt_label,
)

# Official DOH-TRCLU Month Abbreviations (COH-IC-011-0 & COH-IC-012-0)
MONTH_SHORT_NAMES: tuple[str, ...] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)

# Official DOH-TRCLU Demographic Column Matchers (Monthly v4-18.pdf Pages 1-3)
# Excludes bare 'location' so Form 4 Residential 'Location' (Male/Female Dormitory) stays with Dormitory chart
GEO_COL_RE = re.compile(
    r"\b(province|geographic\s+location|address|municipality|city|residence|region)\b",
    re.IGNORECASE,
)
GEO_EXCLUDE_RE = re.compile(r"\b(dorm|dormitory|ward|cabinet|bed|room)\b", re.IGNORECASE)
CASE_CAT_COL_RE = re.compile(
    r"\b(case\s+category|admission\s+category|admission\s+type|entry\s+type|"
    r"type\s+of\s+admission|referral\s+category)\b",
    re.IGNORECASE,
)
CIVIL_STATUS_COL_RE = re.compile(r"\b(civil\s+status|marital\s+status)\b", re.IGNORECASE)
EMPLOYMENT_COL_RE = re.compile(
    r"\b(employment(?:\s+status)?|occupation|work\s+status|employed)\b",
    re.IGNORECASE,
)
EMPLOYMENT_EXCLUDE_RE = re.compile(r"\b(applicant|purpose|reason|fee|exam)\b", re.IGNORECASE)
RELIGION_COL_RE = re.compile(r"\b(religion|faith|denomination)\b", re.IGNORECASE)
EDUCATION_COL_RE = re.compile(
    r"\b(educ(?:ational|ation)?\s+(?:attainment|level|background)|highest\s+educ\w*)\b",
    re.IGNORECASE,
)
AGE_COL_RE = re.compile(r"^\s*age\s*$|\bage\s*(?:group|bracket|in\s+years)?\b", re.IGNORECASE)
PROGRAM_COL_RE = re.compile(
    r"\b(program|treatment\s+program|service\s+program|modality)\b",
    re.IGNORECASE,
)

_NUMERIC_CLEAN_RE = re.compile(r"(?:php|[₱,\s%])", re.IGNORECASE)
_BLANK_SENTINELS = frozenset({"", "-", "—", "–", ".", "n/a", "na", "null", "nil"})

# Strict word-boundary regexes for DOH-TRCLU demographic & program normalizers
_INVOLUNTARY_RE = re.compile(r"\b(?:involuntary|non[\s-]*voluntary|not\s+voluntary)\b", re.IGNORECASE)
_VOLUNTARY_RE = re.compile(r"\b(?:voluntary|vsr|walk[\s-]*in|self[\s-]*referral)\b", re.IGNORECASE)
_COURT_RE = re.compile(r"\b(?:court|plea|mandated|compulsory|jail|bjmp|judicial)\b", re.IGNORECASE)
_UNMARRIED_RE = re.compile(r"\b(?:unmarried|not\s+married|never\s+married)\b", re.IGNORECASE)
_MARRIED_RE = re.compile(r"\bmarried\b", re.IGNORECASE)
_UNEMPLOYED_RE = re.compile(
    r"\b(?:unemployed|not\s+employed|non[\s-]*employed|no\s+work|not\s+working|non[\s-]*working|jobless|without\s+work)\b",
    re.IGNORECASE,
)
_EMPLOYED_RE = re.compile(
    r"\b(?:employed|self[\s-]*employed|working|freelance|farmer|driver|vendor|worker|employee|business)\b",
    re.IGNORECASE,
)
_ALS_RE = re.compile(r"\b(?:als|alternative\s+learning)\b", re.IGNORECASE)
_POSTGRAD_RE = re.compile(r"\b(?:post[\s-]*grad\w*|master'?s?|doctorate|phd|grad\s+school)\b", re.IGNORECASE)
_UNDERGRAD_RE = re.compile(r"\b(?:undergrad\w*|non[\s-]*grad\w*|not\s+grad\w*|level)\b", re.IGNORECASE)
_GRAD_RE = re.compile(r"\b(?:grad(?:uate|uated)?|degree|finish(?:ed)?|complet(?:ed)?)\b", re.IGNORECASE)
_COLLEGE_RE = re.compile(r"\b(?:college|bachelor|tertiary|bs|ba|ab|university|polytechnic)\b", re.IGNORECASE)
_VOC_TECH_RE = re.compile(r"\b(?:vocational|voc[\s-]*tech|technical|tesda)\b", re.IGNORECASE)
_SHS_RE = re.compile(r"\b(?:senior\s+high|shs|grade\s*(?:11|12))\b", re.IGNORECASE)
_JHS_RE = re.compile(r"\b(?:junior\s+high|jhs|grade\s*(?:7|8|9|10))\b", re.IGNORECASE)
_HS_RE = re.compile(r"\b(?:high\s+school|hs)\b|(?<!post-)(?<!post )\bsecondary\b", re.IGNORECASE)
_ELEM_RE = re.compile(r"\b(?:elem(?:entary)?|primary|grade\s*[1-6])\b", re.IGNORECASE)
_PROG_DETOX_RE = re.compile(r"\b(?:med\s*detox|meddetox|detox(?:ification)?)\b", re.IGNORECASE)
_PROG_RES_RE = re.compile(r"\b(?:residential|in[\s-]*patient|res)\b", re.IGNORECASE)
_PROG_ACP_RE = re.compile(r"\b(?:after\s*care|acp)\b", re.IGNORECASE)
_PROG_OPD_RE = re.compile(r"\b(?:out[\s-]*patient|opd)\b", re.IGNORECASE)
_PROG_ABI_RE = re.compile(r"\b(?:alcohol|abi|abip)\b", re.IGNORECASE)
_PROG_DDE_RE = re.compile(r"\b(?:dde|drug\s+dependency)\b", re.IGNORECASE)

OFFICIAL_AGE_BINS: tuple[str, ...] = (
    "Below 18", "18-19", "20-30", "31-40", "41-50", "51-60", "61 and Above",
)
OFFICIAL_EDUCATION_TIERS: tuple[str, ...] = (
    "ALS",
    "Elementary Level",
    "Elementary Graduate",
    "High School Level",
    "High School Graduate",
    "Junior High School",
    "Senior High School",
    "College Level",
    "College Graduate",
    "Vocational/Technical",
    "Post-Graduate",
)
OFFICIAL_GEO_ORDER: tuple[str, ...] = (
    "La Union", "Ilocos Sur", "Pangasinan", "Ilocos Norte", "Others",
)
OFFICIAL_CIVIL_ORDER: tuple[str, ...] = (
    "Single", "Married", "Live-in", "Widow", "Separated",
)
OFFICIAL_CASE_ORDER: tuple[str, ...] = ("Court Mandated", "Voluntary", "HCPN")


def parse_safe_float(raw: Any) -> float | None:
    """Parses finite numbers from cells, preserving 0 and rejecting NaN/Inf."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = sanitize_prompt_label(str(raw), 40)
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


def normalize_geographic_location(raw: Any) -> str | None:
    """Maps Philippine provinces/addresses into official Region I DOH-TRCLU geographic buckets."""
    text = sanitize_prompt_label(str(raw or ""), 96)
    if not is_non_empty_entry(text):
        return None
    low = text.lower()
    if any(tok in low for tok in ("la union", "san fernando", "bauang", "agoo", "naguilian")):
        return "La Union"
    if any(tok in low for tok in ("ilocos sur", "vigan", "candon", "tagudin")):
        return "Ilocos Sur"
    if any(tok in low for tok in ("pangasinan", "dagupan", "urdaneta", "lingayen", "alaminos")):
        return "Pangasinan"
    if any(tok in low for tok in ("ilocos norte", "laoag", "batac")):
        return "Ilocos Norte"
    return "Others"


def normalize_case_category(raw: Any) -> str | None:
    """Maps admission/case category into Court Mandated, Voluntary, or HCPN."""
    text = sanitize_prompt_label(str(raw or ""), 64)
    if not is_non_empty_entry(text):
        return None
    low = text.lower()
    if "hcpn" in low or "health care provider" in low:
        return "HCPN"
    if _COURT_RE.search(low) or _INVOLUNTARY_RE.search(low):
        return "Court Mandated"
    if _VOLUNTARY_RE.search(low):
        return "Voluntary"
    return None


def normalize_civil_status(raw: Any) -> str | None:
    """Maps civil status into Single, Married, Live-in, Widow, or Separated."""
    text = sanitize_prompt_label(str(raw or ""), 48)
    if not is_non_empty_entry(text):
        return None
    low = text.lower()
    if any(tok in low for tok in ("live", "common", "cohabit", "partner")):
        return "Live-in"
    if "widow" in low:
        return "Widow"
    if any(tok in low for tok in ("separat", "annul", "divorc")):
        return "Separated"
    if _UNMARRIED_RE.search(low) or low in {"single", "s"}:
        return "Single"
    if _MARRIED_RE.search(low) or low == "m":
        return "Married"
    return None


def normalize_employment(raw: Any) -> str | None:
    """Maps employment status into Employed vs. Unemployed (explicitly preserving 'No'/'None')."""
    text = sanitize_prompt_label(str(raw or ""), 64)
    low = text.lower()
    if low in _BLANK_SENTINELS:
        return None
    if low in {"no", "none"} or _UNEMPLOYED_RE.search(low):
        return "Unemployed"
    if low == "yes" or _EMPLOYED_RE.search(low):
        return "Employed"
    return None


def normalize_religion(raw: Any) -> str | None:
    """Maps religion into Roman Catholic vs. Others."""
    text = sanitize_prompt_label(str(raw or ""), 64)
    if not is_non_empty_entry(text):
        return None
    low = text.lower()
    if "catholic" in low or low in {"rc", "r.c."}:
        return "Roman Catholic"
    return "Others"


def normalize_education(raw: Any) -> str | None:
    """Maps educational attainment into the official 11-level DOH-TRCLU ladder."""
    text = sanitize_prompt_label(str(raw or ""), 64)
    if not is_non_empty_entry(text):
        return None
    low = text.lower()
    if _ALS_RE.search(low):
        return "ALS"
    if _POSTGRAD_RE.search(low):
        return "Post-Graduate"
    if _COLLEGE_RE.search(low):
        if _UNDERGRAD_RE.search(low):
            return "College Level"
        return "College Graduate" if _GRAD_RE.search(low) else "College Level"
    if _VOC_TECH_RE.search(low):
        return "Vocational/Technical"
    if _SHS_RE.search(low):
        return "Senior High School"
    if _JHS_RE.search(low):
        return "Junior High School"
    if _HS_RE.search(low):
        if _UNDERGRAD_RE.search(low):
            return "High School Level"
        return "High School Graduate" if _GRAD_RE.search(low) else "High School Level"
    if _ELEM_RE.search(low):
        if _UNDERGRAD_RE.search(low):
            return "Elementary Level"
        return "Elementary Graduate" if _GRAD_RE.search(low) else "Elementary Level"
    return None


def classify_official_age_group(raw: Any) -> str | None:
    """Maps numeric age or pre-binned text into official DOH-TRCLU 7 Age Group bins."""
    val = parse_safe_float(raw)
    if val is not None and 0 < val <= 120:
        if val < 18:
            return "Below 18"
        if val <= 19:
            return "18-19"
        if val <= 30:
            return "20-30"
        if val <= 40:
            return "31-40"
        if val <= 50:
            return "41-50"
        if val <= 60:
            return "51-60"
        return "61 and Above"
    text = sanitize_prompt_label(str(raw or ""), 32).lower()
    for bin_lbl in OFFICIAL_AGE_BINS:
        if text == bin_lbl.lower():
            return bin_lbl
    return None


def normalize_program_modality(raw: Any) -> str | None:
    """Normalizes program/modality labels into Residential, OPD, Aftercare, Med Detox, DDE, or ABI."""
    text = sanitize_prompt_label(str(raw or ""), 48)
    if not is_non_empty_entry(text):
        return None
    if _PROG_DETOX_RE.search(text):
        return "Med Detox"
    if _PROG_RES_RE.search(text):
        return "Residential"
    if _PROG_ACP_RE.search(text):
        return "Aftercare"
    if _PROG_OPD_RE.search(text):
        return "OPD"
    if _PROG_ABI_RE.search(text):
        return "ABI"
    if _PROG_DDE_RE.search(text):
        return "DDE"
    return None


def build_official_age_group_chart(
    rows: Sequence[dict[str, str]],
    age_col: str,
) -> dict[str, Any] | None:
    """Builds the official DOH-TRCLU horizontal Age Group bar chart (Below 18 to 61 and Above)."""
    counts: Counter[str] = Counter()
    for r in rows:
        bucket = classify_official_age_group(r.get(age_col, ""))
        if bucket:
            counts[bucket] += 1
    total = sum(counts.values())
    if total < 2:
        return None
    data = [{"label": b, "value": counts.get(b, 0)} for b in OFFICIAL_AGE_BINS]
    return {
        "title": "Age Group",
        "subtitle": f"{total:,} records with age (DOH-TRCLU official brackets)",
        "chartType": "bar",
        "layout": "vertical",
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Count"}],
        "data": data,
    }


def build_official_education_chart(
    rows: Sequence[dict[str, str]],
    edu_col: str,
) -> dict[str, Any] | None:
    """Builds the official 11-tier Educational Attainment horizontal bar chart."""
    counts: Counter[str] = Counter()
    for r in rows:
        tier = normalize_education(r.get(edu_col, ""))
        if tier:
            counts[tier] += 1
    total = sum(counts.values())
    if total < 2:
        return None
    data = [{"label": t, "value": counts.get(t, 0)} for t in OFFICIAL_EDUCATION_TIERS]
    return {
        "title": "Educational Attainment",
        "subtitle": f"{total:,} classified records",
        "chartType": "bar",
        "layout": "vertical",
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Count"}],
        "data": data,
    }


def build_official_geographic_chart(
    rows: Sequence[dict[str, str]],
    geo_col: str,
) -> dict[str, Any] | None:
    """Builds the official Region I Geographic Location bar chart (skipping non-geographic 100%-Others columns)."""
    counts: Counter[str] = Counter()
    for r in rows:
        loc = normalize_geographic_location(r.get(geo_col, ""))
        if loc:
            counts[loc] += 1
    total = sum(counts.values())
    if total < 2:
        return None
    # Guard: do not emit a degenerate single 'Others' bar for non-province columns
    if set(counts.keys()) == {"Others"}:
        return None
    data = [
        {"label": loc, "value": counts[loc]}
        for loc in OFFICIAL_GEO_ORDER
        if counts.get(loc, 0) > 0
    ]
    return {
        "title": "Geographic Location",
        "subtitle": f"{total:,} records across Region I & Others",
        "chartType": "bar",
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Count"}],
        "data": data,
    }


def build_official_ordered_demographic_chart(
    rows: Sequence[dict[str, str]],
    col: str,
    normalizer: Callable[[Any], str | None],
    order: Sequence[str],
    *,
    title: str,
    chart_type: str,
) -> dict[str, Any] | None:
    """Builds a demographic pie/bar chart using official DOH-TRCLU category normalization & ordering."""
    counts: Counter[str] = Counter()
    for r in rows:
        norm = normalizer(r.get(col, ""))
        if norm:
            counts[norm] += 1
    total = sum(counts.values())
    if total < 2:
        return None
    data = [{"label": lbl, "value": counts[lbl]} for lbl in order if counts.get(lbl, 0) > 0]
    if not data:
        return None
    return {
        "title": title,
        "subtitle": f"{total:,} classified records",
        "chartType": chart_type,
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": "Count"}],
        "data": data,
    }


def build_monthly_trend_with_benchmark_chart(
    rows: Sequence[dict[str, str]],
    schema: WorkbookSchema,
    *,
    title: str,
    all_rows: Sequence[dict[str, str]] | None = None,
    series_label: str = "Count",
    chart_type: str = "bar",
) -> dict[str, Any] | None:
    """Builds Monthly Statistics Trend chart (Jan-Dec bars + horizontal Prior-Year Average line)."""
    primary_date = schema.primary_date
    if not primary_date:
        return None

    def _bucket_by_year(src: Sequence[dict[str, str]]) -> dict[int, Counter[int]]:
        by_yr: dict[int, Counter[int]] = defaultdict(Counter)
        for r in src:
            yr_str, mo = parse_year_month(str(r.get(primary_date, "")))
            if yr_str and mo:
                by_yr[int(yr_str)][mo] += 1
        return by_yr

    scoped_by_yr = _bucket_by_year(rows)
    if not scoped_by_yr:
        return None

    full_by_yr = _bucket_by_year(all_rows) if all_rows is not None else scoped_by_yr
    target_year = max(scoped_by_yr)
    target_months = scoped_by_yr[target_year]
    prior_year = target_year - 1
    prior_months = full_by_yr.get(prior_year)

    if len(target_months) < 2 and len(scoped_by_yr) >= 2:
        ym_flat: Counter[str] = Counter()
        for yr, m_counts in scoped_by_yr.items():
            for mo, cnt in m_counts.items():
                ym_flat[f"{yr}-{mo:02d}"] += cnt
        if len(ym_flat) < 2:
            return None
        data = [{"label": k, "value": v} for k, v in sorted(ym_flat.items())[-12:]]
        return {
            "title": title,
            "subtitle": f"{len(data)} active months",
            "chartType": chart_type,
            "valueFormat": "number",
            "xKey": "label",
            "series": [{"key": "value", "label": series_label}],
            "data": data,
        }

    if len(target_months) < 2:
        return None

    yr_short = str(target_year)[-2:]
    max_mo = max(target_months)
    end_mo = 12 if max_mo >= 10 else max_mo
    data = [
        {"label": f"{MONTH_SHORT_NAMES[m - 1]} {yr_short}", "value": target_months.get(m, 0)}
        for m in range(1, end_mo + 1)
    ]

    chart: dict[str, Any] = {
        "title": title,
        "subtitle": f"{target_year} Monthly Volume ({sum(target_months.values()):,} total)",
        "chartType": chart_type,
        "valueFormat": "number",
        "xKey": "label",
        "series": [{"key": "value", "label": f"{target_year} {series_label}"}],
        "data": data,
    }
    if prior_months and sum(prior_months.values()) > 0:
        denom = 12 if len(prior_months) >= 10 else len(prior_months)
        prior_avg = round(sum(prior_months.values()) / float(denom), 1)
        avg_disp = int(round(prior_avg)) if prior_avg >= 10 else prior_avg
        chart["referenceLine"] = {
            "value": prior_avg,
            "label": f"{prior_year} Average: {avg_disp}",
        }
        chart["subtitle"] = f"{target_year} Monthly vs. {prior_year} Average ({avg_disp}/mo)"
    return chart


def build_monthly_omf_line_chart(
    rows: Sequence[dict[str, str]],
    schema: WorkbookSchema,
    *,
    title: str,
    subtitle: str | None = None,
    date_col: str | None = None,
    denominator: float | None = None,
    unique_people: bool = False,
) -> dict[str, Any] | None:
    """Builds Monthly Major Services-19.pdf line chart with Overall, Male, and Female series."""
    col = date_col or schema.primary_date
    if not col:
        return None
    sex_col = schema.sex_col
    has_pct_denom = denominator is not None and denominator > 0
    split_cols = resolve_split_name_columns(schema.headers) if unique_people else None
    dedup_people = bool(unique_people and (schema.primary_name or split_cols is not None))

    by_ym_all: dict[str, set[str]] = defaultdict(set)
    by_ym_m: dict[str, set[str]] = defaultdict(set)
    by_ym_f: dict[str, set[str]] = defaultdict(set)

    for idx, r in enumerate(rows):
        yr, mo = parse_year_month(str(r.get(col, "")))
        if not (yr and mo):
            continue
        ym = f"{yr}-{mo:02d}"
        if dedup_people:
            raw_name = extract_canonical_person_name(
                r, schema.headers, schema.primary_name
            )
            key = sanitize_prompt_label(raw_name, 64).lower() if is_non_empty_entry(raw_name) else f"__row_{idx}"
        else:
            key = f"__row_{idx}"
        by_ym_all[ym].add(key)
        if sex_col:
            sex = _normalize_sex(str(r.get(sex_col, "")))
            if sex == "Male":
                by_ym_m[ym].add(key)
            elif sex == "Female":
                by_ym_f[ym].add(key)

    all_yms = sorted(by_ym_all)[-12:]
    if len(all_yms) < 2:
        return None

    has_sex_split = bool(
        sex_col and any(by_ym_m[ym] or by_ym_f[ym] for ym in all_yms)
    )
    data: list[dict[str, Any]] = []
    for ym in all_yms:
        mo_idx = int(ym.split("-")[1]) - 1
        lbl = f"{MONTH_SHORT_NAMES[mo_idx]} {ym[2:4]}"
        ov_cnt = len(by_ym_all[ym])
        m_cnt = len(by_ym_m[ym])
        f_cnt = len(by_ym_f[ym])
        if has_pct_denom and denominator is not None:
            pt: dict[str, Any] = {"label": lbl, "Overall": round((ov_cnt / denominator) * 100.0, 1)}
            if has_sex_split:
                pt["Male"] = round((m_cnt / denominator) * 100.0, 1)
                pt["Female"] = round((f_cnt / denominator) * 100.0, 1)
        else:
            pt = {"label": lbl, "Overall": ov_cnt}
            if has_sex_split:
                pt["Male"] = m_cnt
                pt["Female"] = f_cnt
        data.append(pt)

    series = (
        [
            {"key": "Overall", "label": "Overall"},
            {"key": "Male", "label": "Male"},
            {"key": "Female", "label": "Female"},
        ]
        if has_sex_split
        else [{"key": "Overall", "label": "Overall"}]
    )
    return {
        "title": title,
        "subtitle": subtitle or f"{len(data)} active months",
        "chartType": "line",
        "valueFormat": "percent" if has_pct_denom else "number",
        "xKey": "label",
        "series": series,
        "data": data,
    }


def _try_candidate_cols(
    headers: Sequence[str],
    consumed: set[str],
    pat: re.Pattern[str],
    builder: Callable[[str], dict[str, Any] | None],
    *,
    exclude: re.Pattern[str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Tries every matching column in order until one yields a non-empty chart."""
    for h in headers:
        if h.lower() in consumed or not pat.search(h):
            continue
        if exclude is not None and exclude.search(h):
            continue
        chart = builder(h)
        if chart is not None:
            return chart, h
    return None, None


def collect_official_demographic_charts(
    rows: Sequence[dict[str, str]],
    schema: WorkbookSchema,
    *,
    used_cols: set[str] | None = None,
    max_panels: int = 8,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Collects all available official DOH-TRCLU Demographic charts (Monthly v4-18.pdf Pages 1-3)."""
    consumed = set(used_cols or ())
    charts: list[dict[str, Any]] = []

    def _append_from_match(
        pat: re.Pattern[str],
        builder: Callable[[str], dict[str, Any] | None],
        *,
        exclude: re.Pattern[str] | None = None,
    ) -> None:
        if len(charts) >= max_panels:
            return
        chart, matched_col = _try_candidate_cols(
            schema.headers, consumed, pat, builder, exclude=exclude
        )
        if chart and matched_col:
            charts.append(chart)
            consumed.add(matched_col.lower())

    _append_from_match(
        GEO_COL_RE, lambda c: build_official_geographic_chart(rows, c), exclude=GEO_EXCLUDE_RE
    )

    if schema.sex_col and schema.sex_col.lower() not in consumed and len(charts) < max_panels:
        sex_counts = Counter(_normalize_sex(str(r.get(schema.sex_col, ""))) for r in rows)
        sex_data = [
            {"label": k, "value": sex_counts[k]}
            for k in ("Male", "Female")
            if sex_counts.get(k, 0) > 0
        ]
        if len(sex_data) >= 2:
            charts.append(
                {
                    "title": "Gender",
                    "subtitle": f"{sum(d['value'] for d in sex_data):,} classified records",
                    "chartType": "pie",
                    "valueFormat": "number",
                    "xKey": "label",
                    "series": [{"key": "value", "label": "Count"}],
                    "data": sex_data,
                }
            )
            consumed.add(schema.sex_col.lower())

    _append_from_match(
        CASE_CAT_COL_RE,
        lambda c: build_official_ordered_demographic_chart(
            rows, c, normalize_case_category, OFFICIAL_CASE_ORDER,
            title="Case Category", chart_type="pie",
        ),
    )
    _append_from_match(
        CIVIL_STATUS_COL_RE,
        lambda c: build_official_ordered_demographic_chart(
            rows, c, normalize_civil_status, OFFICIAL_CIVIL_ORDER,
            title="Civil Status", chart_type="bar",
        ),
    )
    _append_from_match(
        EMPLOYMENT_COL_RE,
        lambda c: build_official_ordered_demographic_chart(
            rows, c, normalize_employment, ("Employed", "Unemployed"),
            title="Employment", chart_type="pie",
        ),
        exclude=EMPLOYMENT_EXCLUDE_RE,
    )
    _append_from_match(
        RELIGION_COL_RE,
        lambda c: build_official_ordered_demographic_chart(
            rows, c, normalize_religion, ("Roman Catholic", "Others"),
            title="Religion", chart_type="pie",
        ),
    )
    _append_from_match(EDUCATION_COL_RE, lambda c: build_official_education_chart(rows, c))
    _append_from_match(AGE_COL_RE, lambda c: build_official_age_group_chart(rows, c))
    return charts, consumed
