"""Predictive time-series forecasting, Residential bed-turnover projections, and Pharmacy inventory ML."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
import math
import re
from typing import Any, Sequence

from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label

_YM_KEY_RE = re.compile(r"^(20\d{2})-(\d{2})$")
_YQ_KEY_RE = re.compile(r"^(20\d{2})-Q([1-4])$")
_EXPIRY_COL_RE = re.compile(
    r"\b(expir(?:ation|y)|best\s+before|valid\s+until)\b", re.IGNORECASE
)
_STOCK_COL_RE = re.compile(
    r"\b(stock|balance|on\s*hand|remaining|available\s+qty|inventory|quantity)\b",
    re.IGNORECASE,
)
_DISPENSE_COL_RE = re.compile(
    r"\b(dispens(?:ed|ing)|issued|consumed|released|outflow|used)\b",
    re.IGNORECASE,
)
_ITEM_NAME_COL_RE = re.compile(
    r"\b(medicine|drug|item|generic|brand|product|supply)\b",
    re.IGNORECASE,
)
_GRAD_COL_RE = re.compile(
    r"\b(expected\s+graduation|graduation\s+date|target\s+discharge)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ForecastPoint:
    """Single future period forecast with 95% prediction interval."""

    period: str
    point: float
    lower_95: float
    upper_95: float


@dataclass(frozen=True, slots=True)
class HoltForecastResult:
    """Immutable Holt Double Exponential Smoothing forecast output."""

    alpha: float
    beta: float
    rmse: float
    slope_per_period: float
    trend_label: str
    points: tuple[ForecastPoint, ...]


def _advance_period_label(label: str, steps: int) -> str:
    m_ym = _YM_KEY_RE.match(label)
    if m_ym:
        total_m = (int(m_ym.group(1)) * 12 + (int(m_ym.group(2)) - 1)) + steps
        next_yr, next_mo0 = divmod(total_m, 12)
        return f"{next_yr:04d}-{next_mo0 + 1:02d}"
    m_yq = _YQ_KEY_RE.match(label)
    if m_yq:
        total_q = (int(m_yq.group(1)) * 4 + (int(m_yq.group(2)) - 1)) + steps
        next_yr, next_q0 = divmod(total_q, 4)
        return f"{next_yr:04d}-Q{next_q0 + 1}"
    if label.isdigit() and len(label) == 4:
        return f"{int(label) + steps:04d}"
    return f"t+{steps}"


def _fit_holt_params(
    values: Sequence[float],
    alpha: float,
    beta: float,
) -> tuple[float, float, float]:
    level = values[0]
    trend = values[1] - values[0]
    sq_errors: list[float] = []
    for idx in range(1, len(values)):
        err = values[idx] - (level + trend)
        sq_errors.append(err * err)
        prev_level = level
        level = (alpha * values[idx]) + ((1.0 - alpha) * (level + trend))
        trend = (beta * (level - prev_level)) + ((1.0 - beta) * trend)
    rmse = math.sqrt(sum(sq_errors) / max(1, len(sq_errors)))
    return level, trend, rmse


def _select_best_holt_model(
    values: Sequence[float],
) -> tuple[float, float, float, float, float]:
    best = (0.45, 0.25, values[-1], 0.0, float("inf"))
    for alpha in (0.25, 0.45, 0.65, 0.85):
        for beta in (0.10, 0.25, 0.45):
            lvl, trd, rmse = _fit_holt_params(values, alpha, beta)
            if rmse < best[4]:
                best = (alpha, beta, lvl, trd, rmse)
    return best


def holt_linear_forecast(
    series: Sequence[tuple[str, float]],
    horizon: int = 3,
) -> HoltForecastResult | None:
    """Fits grid-tuned Holt Double Exponential Smoothing on >=3 ordered time periods."""
    if len(series) < 3 or horizon < 1:
        return None
    labels = [k for k, _ in series]
    values = [float(v) for _, v in series]
    alpha, beta, lvl, trd, rmse = _select_best_holt_model(values)
    rel_slope = abs(trd) / max(1.0, sum(values) / len(values))
    trend_label = "Stable" if rel_slope < 0.03 else ("Increasing" if trd > 0 else "Decreasing")

    points = tuple(
        ForecastPoint(
            period=_advance_period_label(labels[-1], step),
            point=round(max(0.0, lvl + step * trd), 1),
            lower_95=round(max(0.0, (lvl + step * trd) - 1.96 * rmse * math.sqrt(step)), 1),
            upper_95=round(max(0.0, lvl + step * trd) + 1.96 * rmse * math.sqrt(step), 1),
        )
        for step in range(1, horizon + 1)
    )
    return HoltForecastResult(
        alpha=alpha,
        beta=beta,
        rmse=round(rmse, 2),
        slope_per_period=round(trd, 2),
        trend_label=trend_label,
        points=points,
    )


def build_time_series_forecast_lines(
    ym_counts: Counter[str],
    quarter_counts: Counter[str],
) -> list[str]:
    """Formats deterministic Holt exponential smoothing census forecasts from monthly or quarterly series."""
    if len(ym_counts) >= 3:
        res = holt_linear_forecast(sorted((k, float(v)) for k, v in ym_counts.items()), 3)
        unit_label = "Monthly"
    elif len(quarter_counts) >= 3:
        res = holt_linear_forecast(sorted((k, float(v)) for k, v in quarter_counts.items()), 2)
        unit_label = "Quarterly"
    else:
        return []
    if res is None:
        return []

    proj_str = " | ".join(
        f"{pt.period}: {pt.point:.1f} (95% PI: {pt.lower_95:.0f}–{pt.upper_95:.0f})"
        for pt in res.points
    )
    sign = "+" if res.slope_per_period >= 0 else ""
    return [
        f"  [ML Time-Series Forecast (Holt Linear Smoothing — {unit_label} Trend: {res.trend_label}, "
        f"slope={sign}{res.slope_per_period:.1f}/period, RMSE={res.rmse:.1f})]:",
        f"    - Projected Census / Volume: {proj_str}",
    ]


def build_forecast_chart_series(ym_counts: Counter[str]) -> list[dict[str, Any]]:
    """Builds combined historical + 3-month Holt forecast JSON points for interactive ```chart blocks."""
    if len(ym_counts) < 3:
        return []
    ordered = sorted((k, float(v)) for k, v in ym_counts.items())[-9:]
    res = holt_linear_forecast(ordered, horizon=3)
    if res is None:
        return []
    chart_pts: list[dict[str, Any]] = [
        {"label": sanitize_cell_label(k, 20), "actual": int(v), "forecast": int(v)}
        for k, v in ordered
    ]
    chart_pts.extend(
        {"label": f"{pt.period} (Proj)", "actual": 0, "forecast": round(pt.point, 1)}
        for pt in res.points
    )
    return chart_pts


def _collect_patient_admissions(
    rows: Sequence[dict[str, str]],
    primary_name: str,
    admitted_col: str,
    grad_col: str | None,
    adapters: SheetAnalyticsAdapters,
) -> dict[str, tuple[str, date, date | None]]:
    patient_admitted: dict[str, tuple[str, date, date | None]] = {}
    for r in rows:
        raw_n = sanitize_cell_label(r.get(primary_name, ""), 64)
        if not adapters.non_empty(raw_n):
            continue
        adm_dt = adapters.parse_date(str(r.get(admitted_col, "")))
        if adm_dt is None:
            continue
        exp_grad = adapters.parse_date(str(r.get(grad_col, ""))) if grad_col else None
        norm_n = adapters.norm_name(raw_n)
        prev = patient_admitted.get(norm_n)
        if prev is None or adm_dt > prev[1]:
            patient_admitted[norm_n] = (raw_n, adm_dt, exp_grad)
    return patient_admitted


def build_graduation_and_bed_forecast_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Projects Residential 6–12 month graduations, bed openings, and >365d Extendees (CY 2026 OPCR Annex 6)."""
    primary_name, primary_date, admitted_col = cols
    if not primary_name or not admitted_col or not rows:
        return []

    grad_col = next((h for h in headers if _GRAD_COL_RE.search(h)), None)
    obs_dates = [
        d
        for r in rows
        for col in (primary_date, admitted_col)
        if col
        for d in (adapters.parse_date(str(r.get(col, ""))),)
        if d is not None
    ]
    if not obs_dates:
        return []
    as_of = max(obs_dates)
    admissions = _collect_patient_admissions(
        rows, primary_name, admitted_col, grad_col, adapters
    )
    if not admissions:
        return []

    grad_by_month: Counter[str] = Counter()
    eligible_6m: list[str] = []
    extendees_12m: list[str] = []
    for disp_n, adm_dt, explicit_grad in admissions.values():
        target_grad = explicit_grad or (adm_dt + timedelta(days=365))
        enrolled_days = (as_of - adm_dt).days
        if enrolled_days > 365:
            extendees_12m.append(f"{disp_n} ({enrolled_days}d)")
        elif enrolled_days >= 180:
            eligible_6m.append(f"{disp_n} ({enrolled_days}d)")
        if target_grad >= as_of - timedelta(days=30):
            grad_by_month[f"{target_grad.year:04d}-{target_grad.month:02d}"] += 1

    lines: list[str] = []
    if grad_by_month:
        sched = ", ".join(f"{ym}={c} bed(s)" for ym, c in sorted(grad_by_month.items())[:8])
        lines.append(
            f"  [ML Cohort Graduation & Bed-Opening Projection (as of {as_of.isoformat()})]: {sched}"
        )
    if eligible_6m or extendees_12m:
        parts = [
            *(
                [f"6–12m Primary Completion Window ({len(eligible_6m)}): {', '.join(eligible_6m[:6])}"]
                if eligible_6m
                else []
            ),
            *(
                [f">12m OPCR Carry-Over / Extendees ({len(extendees_12m)}): {', '.join(extendees_12m[:6])}"]
                if extendees_12m
                else []
            ),
        ]
        lines.append("    - Treatment Milestone Cohorts: " + " | ".join(parts))
    return lines


def _resolve_pharmacy_columns(
    headers: Sequence[str],
) -> tuple[str | None, str | None, str | None, str | None]:
    item_col = next((h for h in headers if _ITEM_NAME_COL_RE.search(h)), None)
    expiry_col = next(
        (h for h in headers if h != item_col and _EXPIRY_COL_RE.search(h)), None
    )
    stock_col = next(
        (h for h in headers if h not in {item_col, expiry_col} and _STOCK_COL_RE.search(h)),
        None,
    )
    disp_col = next(
        (
            h
            for h in headers
            if h not in {item_col, expiry_col, stock_col} and _DISPENSE_COL_RE.search(h)
        ),
        None,
    )
    return item_col, expiry_col, stock_col, disp_col


def _evaluate_pharmacy_row(
    row: dict[str, str],
    pharm_cols: tuple[str, str | None, str | None, str | None],
    as_of_date: date | None,
    span_days: int,
    adapters: SheetAnalyticsAdapters,
) -> tuple[str | None, str | None, str | None, str | None]:
    item_col, expiry_col, stock_col, disp_col = pharm_cols
    item_name = sanitize_cell_label(row.get(item_col, ""), 56)
    if not adapters.non_empty(item_name):
        return None, None, None, None

    expired = soon_30 = soon_90 = stock_alert = None
    if expiry_col:
        exp_dt = adapters.parse_date(str(row.get(expiry_col, "")))
        if exp_dt is not None:
            anchor = as_of_date or date(exp_dt.year, 1, 1)
            days_left = (exp_dt - anchor).days
            if days_left < 0:
                expired = f"{item_name} ({exp_dt.isoformat()})"
            elif days_left <= 30:
                soon_30 = f"{item_name} ({days_left}d)"
            elif days_left <= 90:
                soon_90 = f"{item_name} ({days_left}d)"

    if stock_col:
        stk = adapters.parse_float(str(row.get(stock_col, "")))
        dsp = adapters.parse_float(str(row.get(disp_col, ""))) if disp_col else None
        if stk is not None and stk <= 0:
            stock_alert = f"{item_name} (OUT OF STOCK)"
        elif stk is not None and dsp is not None and dsp > 0:
            days_cover = stk / (dsp / float(span_days))
            if days_cover <= 30:
                stock_alert = f"{item_name} (~{days_cover:.0f}d supply left, stock={stk:.0f})"
    return expired, soon_30, soon_90, stock_alert


def build_pharmacy_inventory_forecast_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_date: str | None,
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Predicts medicine expiration windows (30/60/90d) and burn-rate stock-out horizons for Pharmacy Dashboard."""
    item_col, expiry_col, stock_col, disp_col = _resolve_pharmacy_columns(headers)
    if not item_col or (not expiry_col and not stock_col):
        return []

    ref_dates = [
        d
        for r in rows
        if primary_date
        for d in (adapters.parse_date(str(r.get(primary_date, ""))),)
        if d is not None
    ]
    as_of_date = max(ref_dates) if ref_dates else None
    span_days = (
        max(1, (max(ref_dates) - min(ref_dates)).days + 1)
        if len(ref_dates) >= 2
        else 30
    )

    expired_items: list[str] = []
    soon_30d: list[str] = []
    soon_90d: list[str] = []
    stockout_risks: list[str] = []
    pharm_cols = (item_col, expiry_col, stock_col, disp_col)

    for r in rows:
        exp, s30, s90, stk_a = _evaluate_pharmacy_row(
            r, pharm_cols, as_of_date, span_days, adapters
        )
        if exp:
            expired_items.append(exp)
        if s30:
            soon_30d.append(s30)
        if s90:
            soon_90d.append(s90)
        if stk_a:
            stockout_risks.append(stk_a)

    if not (expired_items or soon_30d or soon_90d or stockout_risks):
        return []

    out = ["  [ML Pharmacy Inventory Expiry & Burn-Rate Stock-Out Forecast]:"]
    for label, bucket in (
        ("Expired Medicines", expired_items),
        ("Expiring Within 30 Days", soon_30d),
        ("Expiring in 31–90 Days", soon_90d),
        ("Stock-Out / Burn-Rate Alerts", stockout_risks),
    ):
        if bucket:
            out.append(f"    - {label} ({len(bucket)}): {', '.join(bucket[:8])}")
    return out
