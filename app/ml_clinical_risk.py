"""Early-warning client disengagement/dropout ML risk scoring and MAD/IQR anomaly & KMG audit engine."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
import re
from statistics import median
from typing import Sequence

from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label

_PSYCHOSOCIAL_COL_RE = re.compile(
    r"\b(psycholog|social|counsel|therapy|spiritual|aftercare)\b",
    re.IGNORECASE,
)
_SHIFT_COL_RE = re.compile(r"\b(time\s+of\s+duty|shift)\b", re.IGNORECASE)
_NIGHT_SHIFT_RE = re.compile(
    r"(?:7:00\s*pm\s*[-–—]\s*7:00\s*am|3:00\s*pm\s*[-–—]\s*11:00\s*pm|1:00\s*pm\s*[-–—]\s*9:00\s*pm|\bnight\b)",
    re.IGNORECASE,
)
_CONCERN_COL_RE = re.compile(
    r"\b(concern|complaint|suggestion|feedback|comment)\b",
    re.IGNORECASE,
)
_NEGATIVE_FEEDBACK_RE = re.compile(
    r"\b(slow|delay|late|rude|wait|long|dirty|hot|unfair|missing|error|bad|poor|tagal|sungit|init|kulang)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ClientRiskAssessment:
    """Immutable dropout/disengagement risk profile for an individual patient or client."""

    display_name: str
    risk_score: int
    risk_band: str
    recency_days: int
    visit_count: int
    reasons: tuple[str, ...]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def detect_mad_iqr_outliers(
    values: Sequence[float],
) -> tuple[list[float], float, float]:
    """Detects extreme upper/lower numeric outliers using Tukey 1.5*IQR and Modified Z-Score (MAD >= 3.5)."""
    if len(values) < 5:
        return [], 0.0, 0.0
    s_vals = sorted(values)
    q1 = _percentile(s_vals, 0.25)
    q3 = _percentile(s_vals, 0.75)
    iqr = q3 - q1
    med = median(s_vals)
    mad = median(sorted(abs(v - med) for v in s_vals))

    outliers = [
        v
        for v in s_vals
        if iqr > 0
        and (v < (q1 - 1.5 * iqr) or v > (q3 + 1.5 * iqr))
        and (mad <= 1e-9 or (0.6745 * abs(v - med) / mad) >= 3.5)
    ]
    return outliers, q1, q3


def _score_single_client_risk(
    disp_name: str,
    d_list: list[date],
    row_count: int,
    psych_hits: int,
    window: tuple[date, date, int, bool],
) -> ClientRiskAssessment | None:
    as_of, midpoint, window_days, has_psych_cols = window
    u_dates = sorted(set(d_list))
    recency = (as_of - u_dates[-1]).days
    gaps = [
        (u_dates[i + 1] - u_dates[i]).days
        for i in range(len(u_dates) - 1)
        if (u_dates[i + 1] - u_dates[i]).days > 0
    ]
    expected_gap = float(median(gaps)) if gaps else 7.0

    score = 0
    reasons: list[str] = []
    if recency > 90:
        score += 65
        reasons.append(f"OPCR >90d dropout threshold ({recency}d unseen)")
    elif recency >= max(14.0, expected_gap * 2.5):
        score += 45
        reasons.append(f"{recency}d unseen vs {expected_gap:.0f}d cadence")
    elif recency >= max(7.0, expected_gap * 1.8):
        score += 25
        reasons.append(f"{recency}d recency gap")

    if window_days >= 14 and len(d_list) >= 2:
        first_h = sum(1 for d in d_list if d <= midpoint)
        second_h = sum(1 for d in d_list if d > midpoint)
        if first_h >= 2 and second_h == 0:
            score += 25
            reasons.append("0 visits in latest half-window")
        elif first_h >= 3 and second_h < (first_h * 0.4):
            score += 15
            reasons.append(f"velocity drop ({first_h}->{second_h})")

    if has_psych_cols and row_count >= 2 and psych_hits == 0:
        score += 15
        reasons.append("0 psychosocial sessions")

    score = min(100, score)
    if score < 40:
        return None
    return ClientRiskAssessment(
        display_name=disp_name,
        risk_score=score,
        risk_band="High" if score >= 65 else "Moderate",
        recency_days=recency,
        visit_count=row_count,
        reasons=tuple(reasons),
    )


def build_disengagement_risk_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Scores per-client dropout/disengagement risk (0–100) from recency gaps, velocity decay, and care gaps."""
    primary_name, primary_date = cols
    if not primary_name or not primary_date or len(rows) < 4:
        return []

    psych_cols = [h for h in headers if _PSYCHOSOCIAL_COL_RE.search(h)]
    client_dates: dict[str, list[date]] = defaultdict(list)
    client_display: dict[str, str] = {}
    psych_hits: Counter[str] = Counter()
    row_counts: Counter[str] = Counter()

    for r in rows:
        raw_n = sanitize_cell_label(r.get(primary_name, ""), 64)
        if not adapters.non_empty(raw_n):
            continue
        norm_n = adapters.norm_name(raw_n)
        client_display.setdefault(norm_n, raw_n)
        row_counts[norm_n] += 1
        dt = adapters.parse_date(str(r.get(primary_date, "")))
        if dt is not None:
            client_dates[norm_n].append(dt)
        if any(adapters.non_empty(str(r.get(pc, ""))) for pc in psych_cols):
            psych_hits[norm_n] += 1

    all_dates = [d for d_list in client_dates.values() for d in d_list]
    if len(client_dates) < 2 or not all_dates:
        return []
    min_obs, as_of = min(all_dates), max(all_dates)
    window_days = (as_of - min_obs).days
    if window_days < 5:
        return []

    midpoint = min_obs.fromordinal(min_obs.toordinal() + (window_days // 2))
    window_cfg = (as_of, midpoint, window_days, bool(psych_cols))
    assessments = [
        res
        for norm_n, d_list in client_dates.items()
        if (
            res := _score_single_client_risk(
                client_display[norm_n],
                d_list,
                row_counts[norm_n],
                psych_hits[norm_n],
                window_cfg,
            )
        )
        is not None
    ]
    if not assessments:
        return []

    assessments.sort(key=lambda a: (-a.risk_score, -a.recency_days, a.display_name))
    high_cnt = sum(1 for a in assessments if a.risk_band == "High")
    mod_cnt = sum(1 for a in assessments if a.risk_band == "Moderate")
    top_str = "; ".join(
        f"{a.display_name} [{a.risk_band} {a.risk_score}/100: {', '.join(a.reasons)}]"
        for a in assessments[:8]
    )
    return [
        f"  [ML Disengagement & Dropout Early-Warning Risk (as of {as_of.isoformat()} — "
        f"High Risk={high_cnt}, Moderate Risk={mod_cnt}, Low Risk={len(client_dates) - len(assessments)})]:",
        f"    - Priority At-Risk Watchlist: {top_str}",
    ]


def _audit_chronology_and_shifts(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    primary_name, primary_date, admitted_col = cols
    findings: list[str] = []

    if primary_date and admitted_col and primary_date != admitted_col:
        inverted = sum(
            1
            for r in rows
            if (r_dt := adapters.parse_date(str(r.get(primary_date, ""))))
            and (a_dt := adapters.parse_date(str(r.get(admitted_col, ""))))
            and r_dt < a_dt
        )
        if inverted > 0:
            findings.append(
                f"Chronology Discrepancy: {inverted} row(s) have Date Rendered earlier than Date Admitted"
            )

    shift_col = next((h for h in headers if _SHIFT_COL_RE.search(h)), None)
    if primary_name and primary_date:
        seen: Counter[tuple[str, str, str]] = Counter()
        for r in rows:
            rn = str(r.get(primary_name, "")).strip()
            rd = str(r.get(primary_date, "")).strip()
            rs = str(r.get(shift_col, "")).strip().lower() if shift_col else ""
            if adapters.non_empty(rn) and adapters.non_empty(rd):
                seen[(adapters.norm_name(rn), rd, rs)] += 1
        dups = sum(cnt - 1 for cnt in seen.values() if cnt > 1)
        if dups > 0:
            findings.append(
                f"Duplicate Shift Encodings: {dups} extra same-person/same-date"
                + ("/same-shift" if shift_col else "")
                + " row(s) detected"
            )

    if shift_col and len(rows) >= 10:
        filled = sum(1 for r in rows if adapters.non_empty(str(r.get(shift_col, ""))))
        night = sum(1 for r in rows if _NIGHT_SHIFT_RE.search(str(r.get(shift_col, ""))))
        if filled >= 10 and night == 0:
            findings.append(
                f"Shift Coverage Gap: 0 night-shift ('7:00 PM - 7:00 AM') rows across {filled} logged shifts"
            )
    return findings


def _audit_volume_and_numeric_outliers(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    primary_name, primary_date, admitted_col = cols
    findings: list[str] = []

    if primary_date and len(rows) >= 12:
        daily = Counter(
            d.isoformat()
            for r in rows
            for d in (adapters.parse_date(str(r.get(primary_date, ""))),)
            if d is not None
        )
        if len(daily) >= 6:
            outliers, q1, q3 = detect_mad_iqr_outliers(list(daily.values()))
            if outliers:
                out_set = set(outliers)
                flagged = [f"{d}={c}" for d, c in sorted(daily.items()) if float(c) in out_set][:5]
                findings.append(
                    f"Daily Census Volume Outliers (IQR={q1:.0f}–{q3:.0f}): {', '.join(flagged)}"
                )

    skip = {"_Tab", primary_name, primary_date, admitted_col}
    for col in headers:
        if col in skip:
            continue
        vals = [
            v
            for r in rows
            for v in (adapters.parse_float(str(r.get(col, ""))),)
            if v is not None
        ]
        if len(vals) >= 8 and len(set(vals)) >= 5:
            outliers, q1, q3 = detect_mad_iqr_outliers(vals)
            if outliers:
                short_c = adapters.compact_label(col, 28)
                sample_o = ", ".join(f"{v:,.1f}" for v in sorted(set(outliers))[:4])
                findings.append(
                    f"Numeric Outliers in '{short_c}' ({len(outliers)} row(s) outside IQR {q1:,.1f}–{q3:,.1f}): {sample_o}"
                )
    return findings


def _audit_concern_sentiment(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    concern_col = next((h for h in headers if _CONCERN_COL_RE.search(h)), None)
    if not concern_col:
        return []
    neg_concerns: list[str] = []
    total_concerns = 0
    for r in rows:
        txt = sanitize_cell_label(r.get(concern_col, ""), 60)
        if adapters.non_empty(txt):
            total_concerns += 1
            if _NEGATIVE_FEEDBACK_RE.search(txt):
                neg_concerns.append(txt)
    if not neg_concerns:
        return []
    return [
        f"SubCART Negative-Sentiment Concerns ({len(neg_concerns)}/{total_concerns} logged): "
        + "; ".join(f"'{c}'" for c in neg_concerns[:4])
    ]


def build_anomaly_and_kmg_audit_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Runs unsupervised MAD/IQR outlier detection, KMG shift/chronology checks, and concern sentiment clustering."""
    if not rows:
        return []
    findings = [
        *_audit_chronology_and_shifts(rows, headers, cols, adapters),
        *_audit_volume_and_numeric_outliers(rows, headers, cols, adapters),
        *_audit_concern_sentiment(rows, headers, adapters),
    ]
    if not findings:
        return []
    return [
        "  [ML Anomaly, Outlier & KMG Data-Quality Audit (MAD / IQR)]:",
        *(f"    - {item}" for item in findings[:6]),
    ]
