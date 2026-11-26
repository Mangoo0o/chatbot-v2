"""Predictive time-series forecasting (Zero-Leakage Walk-Forward Damped Holt-Winters + Conformal PI), bed projections, and Pharmacy FEFO/ROP ML."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
import math
import re
from typing import Any

from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label
from app.trc_worksheet_graph import (
    extract_canonical_person_name,
    resolve_split_name_columns,
)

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
_DISCHARGE_COL_RE = re.compile(
    r"\b(discharg(?:e\s+status|e\s+classification|e\s+mode|ed)|exit\s+(?:status|mode)|treatment\s+status)\b",
    re.IGNORECASE,
)
_TERMINAL_EXIT_RE = re.compile(
    r"\b(graduat(?:e|ed|ion)|(?<!not\s)(?<!un)completed|rara|early\s+release|turned\s+over|escape[ds]?|abscond|death|deceased|non[\s-]*complian)\b",
    re.IGNORECASE,
)
_ACTIVE_STATUS_RE = re.compile(
    r"\b(on[\s-]*going|active|enrolled|admitted|in[\s-]*progress)\b",
    re.IGNORECASE,
)
_DEFAULT_PHARMACY_LEAD_DAYS = 14.0
_SERVICE_LEVEL_Z_95 = 1.645
_MAX_FORECAST_HORIZON = 24
_MAX_CALENDAR_DENSIFY_STEPS = 1200


@dataclass(frozen=True, slots=True)
class ForecastPoint:
    """Single future period forecast with 95% conformal/calibrated prediction interval."""

    period: str
    point: float
    lower_95: float
    upper_95: float


@dataclass(frozen=True, slots=True)
class HoltForecastResult:
    """Immutable Walk-Forward Damped Holt / Holt-Winters Exponential Smoothing forecast output."""

    alpha: float
    beta: float
    rmse: float
    slope_per_period: float
    trend_label: str
    points: tuple[ForecastPoint, ...]
    phi: float = 1.0
    seasonal_period: int = 0
    cv_mae: float = 0.0
    interval_method: str = "conformal"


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


def _densify_calendar_series(
    series: Sequence[tuple[str, float]],
) -> tuple[list[str], list[float]]:
    """Fills missing intermediate monthly/quarterly periods with 0.0 after sorting chronologically."""
    if len(series) < 2:
        return [k for k, _ in series], [float(v) for _, v in series]
    labels = [k for k, _ in series]
    is_ym = all(
        (m := _YM_KEY_RE.match(k)) is not None and 1 <= int(m.group(2)) <= 12
        for k in labels
    )
    is_yq = all(_YQ_KEY_RE.match(k) is not None for k in labels)
    if not (is_ym or is_yq):
        return labels, [float(v) for _, v in series]

    ordered = sorted(series, key=lambda kv: kv[0])
    lookup = {k: float(v) for k, v in ordered}
    cur = ordered[0][0]
    end = ordered[-1][0]
    out_labels: list[str] = []
    out_vals: list[float] = []
    for _ in range(_MAX_CALENDAR_DENSIFY_STEPS):
        out_labels.append(cur)
        out_vals.append(lookup.get(cur, 0.0))
        if cur >= end:
            break
        cur = _advance_period_label(cur, 1)
    return out_labels, out_vals


def _damped_sum(phi: float, step: int) -> float:
    return sum(phi**i for i in range(1, step + 1))


def _ets_horizon_scale(alpha: float, beta: float, phi: float, step: int) -> float:
    """Computes ETS state-space multi-step innovation uncertainty multiplier."""
    if step <= 1:
        return 1.0
    var_sum = 1.0
    for j in range(1, step):
        c_j = alpha + (alpha * beta * _damped_sum(phi, j))
        var_sum += c_j * c_j
    return math.sqrt(var_sum)


def _fit_damped_holt_walkforward(
    values: Sequence[float],
    alpha: float,
    beta: float,
    phi: float,
) -> tuple[float, float, float, float, list[float]]:
    """Causal rolling-origin walk-forward fit scoring strictly from idx>=2 (zero idx=1 leakage)."""
    level = values[1]
    trend = values[1] - values[0]
    residuals: list[float] = []
    multi_sq: list[float] = []

    for idx in range(2, len(values)):
        one_step_pred = level + (phi * trend)
        err = values[idx] - one_step_pred
        residuals.append(abs(err))
        if idx + 1 < len(values):
            two_step_pred = level + _damped_sum(phi, 2) * trend
            multi_sq.append((values[idx + 1] - two_step_pred) ** 2)
        prev_level = level
        level = (alpha * values[idx]) + ((1.0 - alpha) * one_step_pred)
        trend = (beta * (level - prev_level)) + ((1.0 - beta) * phi * trend)

    one_step_mse = sum(r * r for r in residuals) / max(1, len(residuals))
    if multi_sq:
        two_step_mse = sum(multi_sq) / len(multi_sq)
        cv_rmse = math.sqrt((0.65 * one_step_mse) + (0.35 * two_step_mse))
    else:
        cv_rmse = math.sqrt(one_step_mse)
    cv_mae = sum(residuals) / max(1, len(residuals))
    return level, trend, cv_rmse, cv_mae, residuals


def _select_best_damped_holt(
    values: Sequence[float],
) -> tuple[float, float, float, float, float, float, float, list[float]]:
    """Selects (alpha, beta, phi) by out-of-sample walk-forward CV RMSE."""
    best: tuple[float, float, float, float, float, float, float, list[float]] = (
        0.45,
        0.25,
        0.94,
        values[-1],
        0.0,
        float("inf"),
        float("inf"),
        [],
    )
    for alpha in (0.20, 0.35, 0.55, 0.75):
        for beta in (0.10, 0.25, 0.45):
            for phi in (1.0, 0.98, 0.94, 0.88, 0.80):
                lvl, trd, cv_rmse, cv_mae, resids = _fit_damped_holt_walkforward(
                    values, alpha, beta, phi
                )
                if cv_rmse < best[5] - 1e-9:
                    best = (alpha, beta, phi, lvl, trd, cv_rmse, cv_mae, resids)
    return best


def _fit_additive_holt_winters_walkforward(
    values: Sequence[float],
    period: int,
    alpha: float,
    beta: float,
    gamma: float,
    phi: float,
) -> tuple[float, float, list[float], float, float, list[float]]:
    """Zero-leakage additive Damped Holt-Winters initialized strictly from cycle 1 (`values[:period]`)."""
    first_cycle = values[:period]
    base_mean = sum(first_cycle) / float(period)
    mid = (period - 1) / 2.0
    denom = sum((i - mid) ** 2 for i in range(period)) or 1.0
    # Causal OLS slope over first cycle only — zero future values touched
    trend = sum((i - mid) * (first_cycle[i] - base_mean) for i in range(period)) / denom
    # Advance level to end of cycle 1 (t = period - 1) to eliminate midpoint bias
    level = base_mean + (mid * trend)
    seasonals = [first_cycle[i] - (base_mean + ((i - mid) * trend)) for i in range(period)]

    residuals: list[float] = []
    for idx in range(period, len(values)):
        s_idx = idx % period
        pred = level + (phi * trend) + seasonals[s_idx]
        residuals.append(abs(values[idx] - pred))
        prev_level = level
        level = (alpha * (values[idx] - seasonals[s_idx])) + ((1.0 - alpha) * (level + phi * trend))
        trend = (beta * (level - prev_level)) + ((1.0 - beta) * phi * trend)
        seasonals[s_idx] = (gamma * (values[idx] - level)) + ((1.0 - gamma) * seasonals[s_idx])

    cv_rmse = math.sqrt(sum(r * r for r in residuals) / max(1, len(residuals)))
    cv_mae = sum(residuals) / max(1, len(residuals))
    return level, trend, seasonals, cv_rmse, cv_mae, residuals


def _detect_seasonal_period(labels: Sequence[str], n_points: int) -> int:
    if n_points >= 16 and all(_YM_KEY_RE.match(lbl) for lbl in labels):
        return 12
    if n_points >= 8 and all(_YQ_KEY_RE.match(lbl) for lbl in labels):
        return 4
    return 0


def _select_seasonal_if_better(
    values: Sequence[float],
    cand_period: int,
    linear_residuals: Sequence[float],
) -> tuple[float, float, float, float, float, list[float], float, float, list[float]] | None:
    """Compares seasonal Holt-Winters vs damped Holt on the exact same `[cand_period..N-1]` 1-step window."""
    if cand_period <= 0 or len(values) < cand_period + 2:
        return None
    # Linear residuals start at idx=2, so slice [cand_period - 2:] matches exact [cand_period..N-1] window
    aligned_lin = linear_residuals[max(0, cand_period - 2) :]
    if not aligned_lin:
        return None
    lin_window_rmse = math.sqrt(sum(r * r for r in aligned_lin) / len(aligned_lin))

    best_hw: tuple[float, float, float, float, float, list[float], float, float, list[float]] | None = None
    for a_hw in (0.25, 0.50):
        for b_hw in (0.10, 0.25):
            for g_hw in (0.20, 0.40):
                for p_hw in (0.94, 0.88):
                    h_lvl, h_trd, h_seas, h_rmse, h_mae, h_res = (
                        _fit_additive_holt_winters_walkforward(
                            values, cand_period, a_hw, b_hw, g_hw, p_hw
                        )
                    )
                    if best_hw is None or h_rmse < best_hw[6]:
                        best_hw = (a_hw, b_hw, p_hw, h_lvl, h_trd, h_seas, h_rmse, h_mae, h_res)
    if best_hw is not None and best_hw[6] < (lin_window_rmse * 0.95):
        return best_hw
    return None


def _conformal_half_width(
    residuals: Sequence[float],
    cv_rmse: float,
    alpha: float,
    beta: float,
    phi: float,
    step: int,
) -> tuple[float, str]:
    """Computes ETS-scaled finite-sample conformal/calibrated 95% interval half-width."""
    scale = _ets_horizon_scale(alpha, beta, phi, step)
    if not residuals:
        return 1.96 * cv_rmse * scale, "calibrated"
    ordered = sorted(residuals)
    n_res = len(ordered)
    q_idx = min(n_res - 1, max(0, math.ceil((n_res + 1) * 0.95) - 1))
    q_conf = ordered[q_idx]
    min_floor = 0.5 if cv_rmse <= 1e-6 else 0.0
    if n_res >= 6:
        base_hw = max(min_floor, q_conf, 1.96 * cv_rmse) if n_res < 19 else max(min_floor, q_conf)
        return base_hw * scale, "conformal"
    return max(min_floor, q_conf, 1.96 * cv_rmse) * scale, "conformal-small-n"


def holt_linear_forecast(
    series: Sequence[tuple[str, float]],
    horizon: int = 3,
) -> HoltForecastResult | None:
    """Fits zero-leakage walk-forward Damped Holt / Holt-Winters with ETS-scaled conformal 95% PIs."""
    if len(series) < 3 or horizon < 1:
        return None
    capped_h = min(horizon, _MAX_FORECAST_HORIZON)
    labels, values = _densify_calendar_series(series)
    if len(values) < 3:
        return None

    alpha, beta, phi, lvl, trd, cv_rmse, cv_mae, residuals = _select_best_damped_holt(values)
    seasonal_period = 0
    seasonals: list[float] = []

    cand_period = _detect_seasonal_period(labels, len(values))
    hw_win = _select_seasonal_if_better(values, cand_period, residuals)
    if hw_win is not None:
        alpha, beta, phi, lvl, trd, seasonals, cv_rmse, cv_mae, residuals = hw_win
        seasonal_period = cand_period

    rel_slope = abs(trd) / max(1.0, sum(values) / len(values))
    trend_label = "Stable" if rel_slope < 0.03 else ("Increasing" if trd > 0 else "Decreasing")

    n_obs = len(values)
    points_list: list[ForecastPoint] = []
    interval_method = "conformal"
    for step in range(1, capped_h + 1):
        seas_adj = (
            seasonals[(n_obs + step - 1) % seasonal_period]
            if seasonal_period > 0 and seasonals
            else 0.0
        )
        raw_pt = lvl + (_damped_sum(phi, step) * trd) + seas_adj
        half_w, interval_method = _conformal_half_width(residuals, cv_rmse, alpha, beta, phi, step)
        pt = round(max(0.0, raw_pt), 1)
        # Clip around unclamped raw_pt so negative forecasts never shift upper_95 artificially upward
        lo = round(max(0.0, raw_pt - half_w), 1)
        hi = round(max(pt, raw_pt + half_w), 1)
        points_list.append(
            ForecastPoint(
                period=_advance_period_label(labels[-1], step),
                point=pt,
                lower_95=min(lo, pt),
                upper_95=hi,
            )
        )

    return HoltForecastResult(
        alpha=alpha,
        beta=beta,
        rmse=round(cv_rmse, 2),
        slope_per_period=round(trd, 2),
        trend_label=trend_label,
        points=tuple(points_list),
        phi=phi,
        seasonal_period=seasonal_period,
        cv_mae=round(cv_mae, 2),
        interval_method=interval_method,
    )


def build_time_series_forecast_lines(
    ym_counts: Counter[str],
    quarter_counts: Counter[str],
) -> list[str]:
    """Formats deterministic walk-forward Damped Holt / Holt-Winters census forecasts."""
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
    seas_tag = f", Seasonal m={res.seasonal_period}" if res.seasonal_period else ""
    return [
        f"  [ML Time-Series Forecast (Holt Linear Smoothing — {unit_label} Trend: {res.trend_label}, "
        f"phi={res.phi:.2f}{seas_tag}, slope={sign}{res.slope_per_period:.1f}/period, "
        f"Walk-Forward CV-RMSE={res.rmse:.1f}, CV-MAE={res.cv_mae:.1f}, {res.interval_method})]:",
        f"    - Projected Census / Volume: {proj_str}",
    ]


def build_forecast_chart_series(ym_counts: Counter[str]) -> list[dict[str, Any]]:
    """Builds combined historical + 3-month walk-forward forecast JSON points for interactive ```chart blocks."""
    if len(ym_counts) < 3:
        return []
    ordered_all = sorted((k, float(v)) for k, v in ym_counts.items())
    res = holt_linear_forecast(ordered_all, horizon=3)
    if res is None:
        return []
    display_hist = ordered_all[-9:]
    chart_pts: list[dict[str, Any]] = [
        {"label": sanitize_cell_label(k, 20), "actual": int(v), "forecast": int(v)}
        for k, v in display_hist
    ]
    chart_pts.extend(
        {"label": f"{pt.period} (Proj)", "actual": None, "forecast": round(pt.point, 1)}
        for pt in res.points
    )
    return chart_pts


def _collect_active_patient_admissions(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_name: str | None,
    admitted_col: str,
    grad_col: str | None,
    adapters: SheetAnalyticsAdapters,
) -> dict[str, tuple[str, date, date | None]]:
    dis_col = next(
        (h for h in headers if _DISCHARGE_COL_RE.search(h) and "date" not in h.lower()),
        None,
    )
    if dis_col is None:
        cand_st = next((h for h in headers if h.strip().lower() == "status"), None)
        if cand_st and any(
            _TERMINAL_EXIT_RE.search(v) or _ACTIVE_STATUS_RE.search(v)
            for r in rows
            for v in (str(r.get(cand_st, "")),)
        ):
            dis_col = cand_st

    latest_state: dict[str, tuple[date, bool]] = {}
    patient_admitted: dict[str, tuple[str, date, date | None]] = {}

    for r in rows:
        if adapters.is_summary_row(r, headers):
            continue
        raw_n = sanitize_cell_label(
            extract_canonical_person_name(r, headers, primary_name), 64
        )
        if not adapters.non_empty(raw_n):
            continue
        norm_n = adapters.norm_name(raw_n)
        adm_dt = adapters.parse_date(str(r.get(admitted_col, "")))
        obs_dt = adm_dt or date.min
        if dis_col:
            s_txt = str(r.get(dis_col, ""))
            if _TERMINAL_EXIT_RE.search(s_txt):
                prev_st = latest_state.get(norm_n)
                if prev_st is None or obs_dt >= prev_st[0]:
                    latest_state[norm_n] = (obs_dt, True)
            elif _ACTIVE_STATUS_RE.search(s_txt):
                prev_st = latest_state.get(norm_n)
                if prev_st is None or obs_dt >= prev_st[0]:
                    latest_state[norm_n] = (obs_dt, False)
        if adm_dt is None:
            continue
        exp_grad = adapters.parse_date(str(r.get(grad_col, ""))) if grad_col else None
        prev = patient_admitted.get(norm_n)
        if prev is None or adm_dt > prev[1]:
            patient_admitted[norm_n] = (raw_n, adm_dt, exp_grad)
        elif adm_dt == prev[1] and prev[2] is None and exp_grad is not None:
            patient_admitted[norm_n] = (prev[0], prev[1], exp_grad)
    return {
        k: v
        for k, v in patient_admitted.items()
        if not latest_state.get(k, (date.min, False))[1]
    }


def build_graduation_and_bed_forecast_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Projects active Residential 6–12m graduations, bed openings, and >365d Extendees (CY 2026 OPCR Annex 6)."""
    primary_name, primary_date, admitted_col = cols
    has_split = resolve_split_name_columns(headers) is not None
    if (not primary_name and not has_split) or not admitted_col or not rows:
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
    admissions = _collect_active_patient_admissions(
        rows, headers, primary_name, admitted_col, grad_col, adapters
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
    expiry_col = next((h for h in headers if h != item_col and _EXPIRY_COL_RE.search(h)), None)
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


def _aggregate_pharmacy_items(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    pharm_cols: tuple[str, str | None, str | None, str | None],
    primary_date: str | None,
    adapters: SheetAnalyticsAdapters,
) -> tuple[
    dict[str, list[tuple[date | None, float | None, date | None]]],
    dict[str, list[float]],
    date,
    int,
]:
    """Aggregates dated stock/lot records and dispensing logs per medicine across the sheet span."""
    item_col, expiry_col, stock_col, disp_col = pharm_cols
    ref_dates = [
        d
        for r in rows
        if primary_date
        for d in (adapters.parse_date(str(r.get(primary_date, ""))),)
        if d is not None
    ]
    as_of = max(ref_dates) if ref_dates else date.today()
    span_days = max(1, (max(ref_dates) - min(ref_dates)).days + 1) if len(ref_dates) >= 2 else 30

    item_lots: dict[str, list[tuple[date | None, float | None, date | None]]] = defaultdict(list)
    item_disp: dict[str, list[float]] = defaultdict(list)

    for r in rows:
        if adapters.is_summary_row(r, headers):
            continue
        name = sanitize_cell_label(r.get(item_col, ""), 56)
        if not adapters.non_empty(name):
            continue
        r_dt = adapters.parse_date(str(r.get(primary_date, ""))) if primary_date else None
        exp_dt = adapters.parse_date(str(r.get(expiry_col, ""))) if expiry_col else None
        stk = adapters.parse_float(str(r.get(stock_col, ""))) if stock_col else None
        dsp = adapters.parse_float(str(r.get(disp_col, ""))) if disp_col else None
        if stk is not None and not math.isfinite(stk):
            stk = None
        if dsp is not None and not math.isfinite(dsp):
            dsp = None
        item_lots[name].append((r_dt, stk, exp_dt))
        if dsp is not None and dsp >= 0.0:
            item_disp[name].append(dsp)
    return item_lots, item_disp, as_of, span_days


def _compute_item_daily_burn_and_std(
    disp_logs: Sequence[float],
    span_days: int,
) -> tuple[float, float]:
    """Computes medicine-level daily burn rate and interval-scaled daily standard deviation."""
    if not disp_logs:
        return 0.0, 0.0
    total_disp = sum(disp_logs)
    mean_daily = total_disp / float(span_days)
    if mean_daily <= 0.0:
        return 0.0, 0.0
    if len(disp_logs) >= 2:
        tau = max(1.0, float(span_days) / float(len(disp_logs)))
        obs_mean = total_disp / float(len(disp_logs))
        obs_var = sum((x - obs_mean) ** 2 for x in disp_logs) / float(len(disp_logs) - 1)
        # Properly scale interval variance Var(sum over tau days) = tau * sigma_d^2 -> sigma_d = sqrt(obs_var / tau)
        std_daily = math.sqrt(max(0.0, obs_var / tau))
        return mean_daily, max(std_daily, math.sqrt(mean_daily) * 0.25)
    return mean_daily, math.sqrt(mean_daily)


def build_pharmacy_inventory_forecast_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_date: str | None,
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Predicts expiry windows, aggregated burn-rate stock-outs, lot-ordered FEFO waste, and stochastic ROP alerts."""
    item_col, expiry_col, stock_col, disp_col = _resolve_pharmacy_columns(headers)
    if not item_col or (not expiry_col and not stock_col):
        return []

    pharm_cols = (item_col, expiry_col, stock_col, disp_col)
    item_lots, item_disp, as_of, span_days = _aggregate_pharmacy_items(
        rows, headers, pharm_cols, primary_date, adapters
    )
    if not item_lots:
        return []

    expired_items: list[str] = []
    soon_30d: list[str] = []
    soon_90d: list[str] = []
    stockout_risks: list[str] = []
    fefo_waste_risks: list[str] = []
    rop_alerts: list[str] = []

    for name, records in item_lots.items():
        # Latest stock balance per distinct expiry lot (chronologically latest record wins per lot)
        lot_latest: dict[date | None, tuple[date, float | None]] = {}
        for r_dt, stk, exp_dt in records:
            sort_dt = r_dt or date.min
            prev = lot_latest.get(exp_dt)
            if prev is None or sort_dt >= prev[0]:
                lot_latest[exp_dt] = (sort_dt, stk)

        daily_burn, std_daily = _compute_item_daily_burn_and_std(item_disp.get(name, ()), span_days)
        active_stock = 0.0
        has_stock_val = False
        unexpired_lots: list[tuple[int, float]] = []

        for exp_dt, (_s_dt, stk) in sorted(
            lot_latest.items(), key=lambda kv: kv[0] or date.max
        ):
            if stk is not None:
                has_stock_val = True
                active_stock += max(0.0, stk)
            if exp_dt is not None:
                days_left = (exp_dt - as_of).days
                if days_left < 0:
                    expired_items.append(f"{name} ({exp_dt.isoformat()})")
                elif days_left <= 30:
                    soon_30d.append(f"{name} ({days_left}d)")
                    if stk is not None and stk > 0:
                        unexpired_lots.append((days_left, stk))
                elif days_left <= 90:
                    soon_90d.append(f"{name} ({days_left}d)")
                    if stk is not None and stk > 0:
                        unexpired_lots.append((days_left, stk))
                elif stk is not None and stk > 0:
                    unexpired_lots.append((days_left, stk))

        # Cumulative FEFO lot depletion (earliest expiry consumed first)
        if daily_burn > 0.0 and unexpired_lots:
            cum_days_used = 0.0
            for days_left, lot_stk in sorted(unexpired_lots, key=lambda item: item[0]):
                avail_days = max(0.0, float(days_left) - cum_days_used)
                max_consumable = daily_burn * avail_days
                if lot_stk > max_consumable + 1.0:
                    wasted = lot_stk - max_consumable
                    days_cover = lot_stk / daily_burn
                    fefo_waste_risks.append(
                        f"{name} (~{wasted:.0f} units risk expiring before depletion; "
                        f"{days_left}d shelf-life vs {days_cover:.0f}d supply)"
                    )
                cum_days_used += min(avail_days, lot_stk / daily_burn)

        if has_stock_val:
            if active_stock <= 0.0:
                stockout_risks.append(f"{name} (OUT OF STOCK)")
            elif daily_burn > 0.0:
                days_cover = active_stock / daily_burn
                if days_cover <= 30.0:
                    stockout_risks.append(
                        f"{name} (~{days_cover:.0f}d supply left, stock={active_stock:.0f})"
                    )
                rop = (daily_burn * _DEFAULT_PHARMACY_LEAD_DAYS) + (
                    _SERVICE_LEVEL_Z_95 * std_daily * math.sqrt(_DEFAULT_PHARMACY_LEAD_DAYS)
                )
                if math.isfinite(rop) and active_stock <= rop:
                    rop_alerts.append(
                        f"{name} (stock={active_stock:.0f} <= ROP {math.ceil(rop)} @ 14d lead, 95% SL)"
                    )

    if not (expired_items or soon_30d or soon_90d or stockout_risks or fefo_waste_risks or rop_alerts):
        return []

    out = ["  [ML Pharmacy Inventory Expiry & Burn-Rate Stock-Out Forecast]:"]
    for label, bucket in (
        ("Expired Medicines", expired_items),
        ("Expiring Within 30 Days", soon_30d),
        ("Expiring in 31–90 Days", soon_90d),
        ("Stock-Out / Burn-Rate Alerts", stockout_risks),
        ("FEFO Expiry-Before-Depletion Waste Risk", fefo_waste_risks),
        ("Reorder Point (ROP, 95% SL) Alerts", rop_alerts),
    ):
        if bucket:
            out.append(f"    - {label} ({len(bucket)}): {', '.join(bucket[:8])}")
    return out
