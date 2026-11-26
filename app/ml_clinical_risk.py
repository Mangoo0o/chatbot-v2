"""Program-stratified disengagement risk, O(N log N) Kaplan-Meier survival, leak-free hazard calibration, MAD/IQR anomalies, and multilingual SQD concern routing."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
import math
import re
from statistics import median

from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label
from app.trc_worksheet_graph import (
    extract_canonical_person_name,
    resolve_split_name_columns,
)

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
_DISCHARGE_COL_RE = re.compile(
    r"\b(discharg(?:e\s+status|e\s+classification|e\s+mode|ed)|exit\s+(?:status|mode)|treatment\s+status)\b",
    re.IGNORECASE,
)
_DISCHARGE_DATE_COL_RE = re.compile(
    r"\b(date\s+(?:of\s+)?discharged?|discharge\s+date)\b",
    re.IGNORECASE,
)
_ADMITTED_COL_RE = re.compile(
    r"\b(date\s+(?:of\s+)?admi(?:tted|ssion)|admission\s+date|admitted|date\s+enrolled)\b",
    re.IGNORECASE,
)
_ADVERSE_EXIT_RE = re.compile(
    r"\b(rara|released\s+against|escape[ds]?|abscond|awol|non[\s-]*complian(?:ce|t)|drop[\s-]*out)\b",
    re.IGNORECASE,
)
_GRADUATE_EXIT_RE = re.compile(
    r"\b(graduat(?:e|ed|ion)|(?<!not\s)(?<!un)completed(?:\s+treatment)?)\b",
    re.IGNORECASE,
)
_OTHER_CLOSED_EXIT_RE = re.compile(
    r"\b(early\s+release|turned\s+over|court\s+order|death|deceased)\b",
    re.IGNORECASE,
)
_ACTIVE_STATUS_RE = re.compile(
    r"\b(on[\s-]*going|active|enrolled|admitted|in[\s-]*progress)\b",
    re.IGNORECASE,
)
_NEGATION_GUARD_RE = re.compile(
    r"\b(?:no|not|never|hindi|di|walang)\s+(?:slow|delay(?:ed)?|late|bad|poor|rude|mabagal|matagal|masungit|marumi|mainit)\b",
    re.IGNORECASE,
)

# English + Tagalog + Ilocano negative concern lexicon mapped to ARTA SQD1–SQD8 (scoped to avoid positive false positives)
_SQD_ASPECT_LEXICON: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "SQD1 Responsiveness",
        re.compile(
            r"\b(slow|delay(?:ed)?|late|long\s+(?:wait|queue|line|process)|waiting\s+too\s+long|tagal|matagal|mabagal|naghintay|nabayag|naadaw)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SQD2 Reliability",
        re.compile(
            r"\b(missing|error|mistake|wrong|inaccurate|incomplete|mali|kulang|nawawala|sablay|di\s+maayos|hindi\s+maayos)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SQD3 Access & Facilities",
        re.compile(
            r"\b(dirty|crowded|cramped|broken|sobrang\s+init|mainit|marumi|mabaho|masikip|sira|nainit|narugit|(?:hot|dirty|broken|smelly)\s+(?:room|area|waiting|aircon|restroom|toilet|cr|facility)|no\s+parking)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SQD4 Communication",
        re.compile(
            r"\b(unclear|confusing|no\s+info|uninformed|magulo|di\s+malinaw|hindi\s+malinaw|walang\s+abiso|walang\s+paliwanag)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SQD5 Cost",
        re.compile(
            r"\b(expensive|costly|overcharg(?:e|ed)|mahal|singil|sobra\s+bayad|nangina)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SQD6 Integrity",
        re.compile(
            r"\b(unfair|bias(?:ed)?|palakasan|fixer|favoritism|daya|pabor)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SQD7 Assurance",
        re.compile(
            r"\b(rude|unhelpful|disrespectful|sungit|masungit|suplad[oa]|bastos|walang\s+tao|walang\s+pake|nabastos)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SQD8 Outcome",
        re.compile(
            r"\b(bad\s+(?:service|experience|result)|poor\s+(?:service|quality|care|management)|unresolved|failed|useless|pangit|nabigo|walang\s+nangyari|di\s+natulungan)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class ClientRiskAssessment:
    """Immutable dropout/disengagement risk profile for an active patient or client."""

    display_name: str
    risk_score: int
    risk_band: str
    recency_days: int
    visit_count: int
    reasons: tuple[str, ...]
    calibrated_prob: float | None = None


@dataclass(frozen=True, slots=True)
class KaplanMeierEstimate:
    """Immutable Kaplan-Meier survival probability and log-log complementary 95% CI."""

    milestone_day: int
    survival_pct: float
    ci_lower_pct: float
    ci_upper_pct: float
    at_risk_count: int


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
    """Detects extreme numeric outliers using Tukey 1.5*IQR + Modified Z-Score, with tie-heavy fallback."""
    finite_vals = [float(v) for v in values if math.isfinite(float(v))]
    if len(finite_vals) < 5:
        return [], 0.0, 0.0
    s_vals = sorted(finite_vals)
    q1 = _percentile(s_vals, 0.25)
    q3 = _percentile(s_vals, 0.75)
    iqr = q3 - q1
    med = median(s_vals)
    mad = median(sorted(abs(v - med) for v in s_vals))

    if iqr > 0.0 and mad > 1e-9:
        outliers = [
            v
            for v in s_vals
            if (v < (q1 - 1.5 * iqr) or v > (q3 + 1.5 * iqr))
            and (0.6745 * abs(v - med) / mad) >= 3.5
        ]
        return outliers, q1, q3

    # Robust fallback when tie-heavy/zero-inflated data causes IQR==0 or MAD==0
    mean_v = sum(s_vals) / float(len(s_vals))
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in s_vals) / float(len(s_vals)))
    if std_v <= 1e-9:
        return [], q1, q3
    outliers = [
        v
        for v in s_vals
        if (v < q1 or v > q3)
        and abs(v - med) >= max(3.5 * std_v, 1.5 * iqr)
    ]
    return outliers, q1, q3


def compute_kaplan_meier_retention(
    observations: Sequence[tuple[int, bool]],
    milestones: Sequence[int] = (30, 90, 180, 365),
) -> tuple[KaplanMeierEstimate, ...]:
    """Computes O(N log N) right-censored Kaplan-Meier retention with log-log complementary 95% CIs."""
    cleaned = sorted(
        ((max(0, int(dur)), bool(ev)) for dur, ev in observations if dur >= 0),
        key=lambda item: item[0],
    )
    n_total = len(cleaned)
    if n_total < 3 or not any(ev for _, ev in cleaned):
        return ()

    max_obs_dur = cleaned[-1][0]
    active_milestones = [day for day in milestones if day <= max_obs_dur]
    if not active_milestones:
        return ()

    # Single O(N log N) pass grouping by exact event/censor duration
    grouped_events: dict[int, int] = defaultdict(int)
    grouped_total: dict[int, int] = defaultdict(int)
    for dur, ev in cleaned:
        grouped_total[dur] += 1
        if ev:
            grouped_events[dur] += 1

    unique_times = sorted(grouped_total)
    surv = 1.0
    greenwood_sum = 0.0
    n_at_risk = n_total
    t_ptr = 0
    estimates: list[KaplanMeierEstimate] = []

    for target_day in sorted(active_milestones):
        while t_ptr < len(unique_times) and unique_times[t_ptr] <= target_day:
            t = unique_times[t_ptr]
            d_t = grouped_events.get(t, 0)
            if d_t > 0 and n_at_risk > 0:
                surv *= 1.0 - (d_t / float(n_at_risk))
                if n_at_risk > d_t:
                    greenwood_sum += d_t / float(n_at_risk * (n_at_risk - d_t))
            n_at_risk -= grouped_total[t]
            t_ptr += 1

        if 0.0 < surv < 1.0 and greenwood_sum > 0.0:
            # Complementary log-log CI stays strictly inside (0, 100) with accurate small-n coverage
            neg_log_s = -math.log(surv)
            se_loglog = math.sqrt(greenwood_sum) / max(1e-9, neg_log_s)
            lo_s = surv ** math.exp(1.96 * se_loglog)
            hi_s = surv ** math.exp(-1.96 * se_loglog)
            lo_pct, hi_pct = round(max(0.0, lo_s * 100.0), 1), round(min(100.0, hi_s * 100.0), 1)
        else:
            se = surv * math.sqrt(max(0.0, greenwood_sum))
            lo_pct = round(max(0.0, (surv - 1.96 * se) * 100.0), 1)
            hi_pct = round(min(100.0, (surv + 1.96 * se) * 100.0), 1)

        estimates.append(
            KaplanMeierEstimate(
                milestone_day=target_day,
                survival_pct=round(surv * 100.0, 1),
                ci_lower_pct=lo_pct,
                ci_upper_pct=hi_pct,
                at_risk_count=max(0, n_at_risk),
            )
        )
    return tuple(estimates)


def _sigmoid(x: float) -> float:
    clamped = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-clamped))


def _fit_calibrated_dropout_model(
    samples: Sequence[tuple[tuple[float, float, float], float]],
) -> tuple[tuple[float, float, float], float, tuple[float, float, float], tuple[float, float, float]] | None:
    """Fits standardized L2-regularized logistic calibration on pre-exit episode features (zero as_of leakage)."""
    if len(samples) < 6:
        return None
    positives = sum(1 for _, y in samples if y >= 0.5)
    if positives < 2 or (len(samples) - positives) < 2:
        return None

    n_f = float(len(samples))
    means = tuple(sum(x[i] for x, _ in samples) / n_f for i in range(3))
    stds = tuple(
        math.sqrt(sum((x[i] - means[i]) ** 2 for x, _ in samples) / n_f) or 1.0
        for i in range(3)
    )
    norm_samples = [
        (tuple((x[i] - means[i]) / stds[i] for i in range(3)), y)
        for x, y in samples
    ]

    w = [0.0, 0.0, 0.0]
    bias = 0.0
    lr = 0.25
    l2 = 0.12
    for _ in range(60):
        g = [0.0, 0.0, 0.0]
        gb = 0.0
        for x, y in norm_samples:
            p = _sigmoid(bias + (w[0] * x[0]) + (w[1] * x[1]) + (w[2] * x[2]))
            err = y - p
            g[0] += err * x[0]
            g[1] += err * x[1]
            g[2] += err * x[2]
            gb += err
        max_delta = 0.0
        for i in range(3):
            step_i = lr * ((g[i] / n_f) - l2 * w[i])
            w[i] += step_i
            max_delta = max(max_delta, abs(step_i))
        step_b = lr * (gb / n_f)
        bias += step_b
        if max(max_delta, abs(step_b)) < 1e-5:
            break
    return (w[0], w[1], w[2]), bias, (means[0], means[1], means[2]), (stds[0], stds[1], stds[2])


def _program_cadence_profile(db_number: int | None) -> tuple[float, float, float, str]:
    """Returns (default_gap_days, mod_min_days, high_min_days, program_label) stratified by TRC DB."""
    if db_number == 6:
        return 2.0, 5.0, 14.0, "Residential Inpatient"
    if db_number == 5:
        return 7.0, 14.0, 28.0, "OPD/ACP Outpatient"
    return 7.0, 7.0, 14.0, "General"


def _extract_episode_and_risk_features(
    d_list: list[date],
    row_count: int,
    psych_hits: int,
    window: tuple[date, date, int, bool, float, float, float],
) -> tuple[int, int, tuple[float, float, float], list[str]]:
    """Computes active disengagement score and leak-free within-episode calibration features."""
    as_of, midpoint, window_days, has_psych_cols, default_gap, mod_min, high_min = window
    u_dates = sorted(set(d_list))
    recency = (as_of - u_dates[-1]).days
    gaps = [
        (u_dates[i + 1] - u_dates[i]).days
        for i in range(len(u_dates) - 1)
        if (u_dates[i + 1] - u_dates[i]).days > 0
    ]
    expected_gap = float(median(gaps)) if gaps else default_gap
    max_within_gap = float(max(gaps)) if gaps else expected_gap

    score = 0
    reasons: list[str] = []
    if recency > 90:
        score += 65
        reasons.append(f"OPCR >90d dropout threshold ({recency}d unseen)")
    elif recency >= max(high_min, expected_gap * 2.5):
        score += 45
        reasons.append(f"{recency}d unseen vs {expected_gap:.0f}d cadence")
    elif recency >= max(mod_min, expected_gap * 1.8):
        score += 25
        reasons.append(f"{recency}d recency gap")

    vel_drop_feat = 0.0
    if window_days >= 14 and len(d_list) >= 2:
        first_h = sum(1 for d in d_list if d <= midpoint)
        second_h = sum(1 for d in d_list if d > midpoint)
        if first_h >= 2 and second_h == 0:
            score += 25
            vel_drop_feat = 1.0
            reasons.append("0 visits in latest half-window")
        elif first_h >= 3 and second_h < (first_h * 0.4):
            score += 15
            vel_drop_feat = 0.6
            reasons.append(f"velocity drop ({first_h}->{second_h})")

    no_psych_feat = 0.0
    if has_psych_cols and row_count >= 2 and psych_hits == 0:
        score += 15
        no_psych_feat = 1.0
        reasons.append("0 psychosocial sessions")

    # Leak-free within-episode features: max gap vs program baseline, visit frequency density, and care gap
    gap_ratio = min(4.0, max_within_gap / max(1.0, default_gap * 2.0))
    span_ep = max(1, (u_dates[-1] - u_dates[0]).days + 1)
    visit_density = min(2.0, float(len(u_dates)) / max(1.0, span_ep / max(1.0, default_gap)))
    episode_feats = (gap_ratio, 1.0 - min(1.0, visit_density), no_psych_feat)
    return min(100, score), recency, episode_feats, reasons


def _collect_risk_cohort_records(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_name: str | None,
    primary_date: str,
    adapters: SheetAnalyticsAdapters,
) -> tuple[
    dict[str, list[date]],
    dict[str, str],
    dict[str, date],
    dict[str, tuple[date, str]],
    Counter[str],
    Counter[str],
    bool,
]:
    psych_cols = [h for h in headers if _PSYCHOSOCIAL_COL_RE.search(h)]
    dis_col = next(
        (h for h in headers if _DISCHARGE_COL_RE.search(h) and "date" not in h.lower()),
        None,
    )
    if dis_col is None:
        cand_st = next((h for h in headers if h.strip().lower() == "status"), None)
        if cand_st and any(
            _ADVERSE_EXIT_RE.search(v)
            or _GRADUATE_EXIT_RE.search(v)
            or _OTHER_CLOSED_EXIT_RE.search(v)
            or _ACTIVE_STATUS_RE.search(v)
            for r in rows
            for v in (str(r.get(cand_st, "")),)
        ):
            dis_col = cand_st
    dis_date_col = next((h for h in headers if _DISCHARGE_DATE_COL_RE.search(h)), None)
    adm_col = next((h for h in headers if _ADMITTED_COL_RE.search(h)), None)

    client_dates: dict[str, list[date]] = defaultdict(list)
    client_display: dict[str, str] = {}
    client_admitted: dict[str, date] = {}
    # Chronologically latest status: 'adverse' | 'graduate' | 'closed_other' | 'active'
    client_exit: dict[str, tuple[date, str]] = {}
    psych_hits: Counter[str] = Counter()
    row_counts: Counter[str] = Counter()

    for r in rows:
        raw_n = sanitize_cell_label(
            extract_canonical_person_name(r, headers, primary_name), 64
        )
        if not adapters.non_empty(raw_n):
            continue
        norm_n = adapters.norm_name(raw_n)
        client_display.setdefault(norm_n, raw_n)
        row_counts[norm_n] += 1
        dt = adapters.parse_date(str(r.get(primary_date, "")))
        dis_dt = adapters.parse_date(str(r.get(dis_date_col, ""))) if dis_date_col else None
        if dt is not None:
            client_dates[norm_n].append(dt)
        if dis_dt is not None and dis_dt != dt:
            client_dates[norm_n].append(dis_dt)
        if adm_col:
            adt = adapters.parse_date(str(r.get(adm_col, "")))
            if adt is not None and (norm_n not in client_admitted or adt < client_admitted[norm_n]):
                client_admitted[norm_n] = adt
        if dis_col:
            d_txt = str(r.get(dis_col, ""))
            exit_tag = (
                "adverse"
                if _ADVERSE_EXIT_RE.search(d_txt)
                else (
                    "graduate"
                    if _GRADUATE_EXIT_RE.search(d_txt)
                    else (
                        "closed_other"
                        if _OTHER_CLOSED_EXIT_RE.search(d_txt)
                        else ("active" if _ACTIVE_STATUS_RE.search(d_txt) else "")
                    )
                )
            )
            if exit_tag:
                obs_d = dis_dt or dt or date.min
                prev = client_exit.get(norm_n)
                if prev is None or obs_d >= prev[0]:
                    client_exit[norm_n] = (obs_d, exit_tag)
        if any(adapters.non_empty(str(r.get(pc, ""))) for pc in psych_cols):
            psych_hits[norm_n] += 1
    return client_dates, client_display, client_admitted, client_exit, psych_hits, row_counts, bool(psych_cols)


def build_disengagement_risk_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None],
    adapters: SheetAnalyticsAdapters,
    *,
    db_number: int | None = None,
) -> list[str]:
    """Scores active client dropout risk (excluding Graduates/closed exits), calibrated hazard, and KM retention."""
    primary_name, primary_date = cols
    has_split = resolve_split_name_columns(headers) is not None
    if (not primary_name and not has_split) or not primary_date or len(rows) < 4:
        return []

    (
        client_dates,
        client_display,
        client_admitted,
        client_exit,
        psych_hits,
        row_counts,
        has_psych,
    ) = _collect_risk_cohort_records(rows, headers, primary_name, primary_date, adapters)

    all_dates = [d for d_list in client_dates.values() for d in d_list]
    if len(client_dates) < 2 or not all_dates:
        return []
    min_obs, as_of = min(all_dates), max(all_dates)
    window_days = (as_of - min_obs).days
    if window_days < 5:
        return []

    midpoint = min_obs.fromordinal(min_obs.toordinal() + (window_days // 2))
    default_gap, mod_min, high_min, prog_label = _program_cadence_profile(db_number)
    window_cfg = (as_of, midpoint, window_days, has_psych, default_gap, mod_min, high_min)

    active_extracted: dict[str, tuple[int, int, tuple[float, float, float], list[str]]] = {}
    km_obs: list[tuple[int, bool]] = []
    cal_samples: list[tuple[tuple[float, float, float], float]] = []

    for norm_n, d_list in client_dates.items():
        score, recency, ep_feats, reasons = _extract_episode_and_risk_features(
            d_list, row_counts[norm_n], psych_hits[norm_n], window_cfg
        )
        start_dt = client_admitted.get(norm_n, min(d_list))
        end_dt = max(d_list)
        exit_info = client_exit.get(norm_n)

        if exit_info is not None and exit_info[1] != "active":
            exit_tag = exit_info[1]
            is_adverse = exit_tag == "adverse"
            # Known exits censor/fail at their actual exit date (no immortal time bias; Graduates never become failures!)
            km_obs.append((max(0, (end_dt - start_dt).days), is_adverse))
            if exit_tag in {"adverse", "graduate"}:
                cal_samples.append((ep_feats, 1.0 if is_adverse else 0.0))
            continue

        # Active (non-exited) client
        active_extracted[norm_n] = (score, recency, ep_feats, reasons)
        is_opcr_dropout = recency > 90
        obs_dur = (end_dt - start_dt).days if is_opcr_dropout else (as_of - start_dt).days
        km_obs.append((max(0, obs_dur), is_opcr_dropout))

    cal_model = _fit_calibrated_dropout_model(cal_samples)
    assessments: list[ClientRiskAssessment] = []
    for norm_n, (score, recency, feats, reasons) in active_extracted.items():
        if score < 40:
            continue
        cal_prob: float | None = None
        if cal_model is not None:
            (w0, w1, w2), bias, means, stds = cal_model
            zx = tuple((feats[i] - means[i]) / stds[i] for i in range(3))
            cal_prob = round(_sigmoid(bias + w0 * zx[0] + w1 * zx[1] + w2 * zx[2]) * 100.0, 1)
        assessments.append(
            ClientRiskAssessment(
                display_name=client_display[norm_n],
                risk_score=score,
                risk_band="High" if score >= 65 else "Moderate",
                recency_days=recency,
                visit_count=row_counts[norm_n],
                reasons=tuple(reasons),
                calibrated_prob=cal_prob,
            )
        )

    km_curve = compute_kaplan_meier_retention(km_obs)
    if not assessments and not km_curve:
        return []

    out: list[str] = []
    if assessments:
        assessments.sort(key=lambda a: (-a.risk_score, -a.recency_days, a.display_name))
        high_cnt = sum(1 for a in assessments if a.risk_band == "High")
        mod_cnt = sum(1 for a in assessments if a.risk_band == "Moderate")
        top_str = "; ".join(
            f"{a.display_name} [{a.risk_band} {a.risk_score}/100"
            + (f", P(dropout)={a.calibrated_prob:.0f}%" if a.calibrated_prob is not None else "")
            + f": {', '.join(a.reasons)}]"
            for a in assessments[:8]
        )
        strat_note = f", {prog_label} cadence" if db_number in {5, 6} else ""
        low_cnt = max(0, len(active_extracted) - len(assessments))
        out.append(
            f"  [ML Disengagement & Dropout Early-Warning Risk (as of {as_of.isoformat()}{strat_note} — "
            f"High Risk={high_cnt}, Moderate Risk={mod_cnt}, Low Risk={low_cnt})]:"
        )
        out.append(f"    - Priority At-Risk Watchlist: {top_str}")

    if km_curve:
        km_str = " | ".join(
            f"{est.milestone_day}d={est.survival_pct:.1f}% (95% CI {est.ci_lower_pct:.0f}%–{est.ci_upper_pct:.0f}%, n_risk={est.at_risk_count})"
            for est in km_curve
        )
        out.append(f"    - Kaplan-Meier Retention Curve (Right-Censored Survival): {km_str}")
    return out


def classify_concern_aspects(text: str) -> tuple[str, ...]:
    """Maps an English/Tagalog/Ilocano negative concern to ARTA SQD1–SQD8 dimensions with negation guard."""
    cleaned = sanitize_cell_label(text, 240)
    if not cleaned:
        return ()
    scrubbed = _NEGATION_GUARD_RE.sub(" ", cleaned)
    return tuple(label for label, pat in _SQD_ASPECT_LEXICON if pat.search(scrubbed))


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
    use_split_name = resolve_split_name_columns(headers) is not None
    if (primary_name or use_split_name) and primary_date:
        seen: Counter[tuple[str, str, str]] = Counter()
        for r in rows:
            rn = extract_canonical_person_name(r, headers, primary_name)
            rd_raw = str(r.get(primary_date, "")).strip()
            rs = str(r.get(shift_col, "")).strip().lower() if shift_col else ""
            if adapters.non_empty(rn) and adapters.non_empty(rd_raw):
                parsed_d = adapters.parse_date(rd_raw)
                rd_norm = parsed_d.isoformat() if parsed_d is not None else rd_raw
                seen[(adapters.norm_name(rn), rd_norm, rs)] += 1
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
        if col in skip or adapters.is_helper_col(col):
            continue
        vals = [
            v
            for r in rows
            for v in (adapters.parse_float(str(r.get(col, ""))),)
            if v is not None and math.isfinite(v)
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
    aspect_counts: Counter[str] = Counter()
    total_concerns = 0
    for r in rows:
        full_txt = sanitize_cell_label(r.get(concern_col, ""), 240)
        if adapters.non_empty(full_txt):
            total_concerns += 1
            aspects = classify_concern_aspects(full_txt)
            if aspects:
                preview = sanitize_cell_label(full_txt, 60)
                neg_concerns.append(f"'{preview}' [{aspects[0].split()[0]}]")
                for asp in aspects:
                    aspect_counts[asp] += 1
    if not neg_concerns:
        return []
    aspect_str = ", ".join(f"{asp}={cnt}" for asp, cnt in aspect_counts.most_common(4))
    return [
        f"SubCART Negative-Sentiment Concerns ({len(neg_concerns)}/{total_concerns} logged; "
        f"SQD Aspect Routing: {aspect_str}): " + "; ".join(neg_concerns[:4])
    ]


def build_anomaly_and_kmg_audit_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Runs unsupervised MAD/IQR outlier detection, KMG shift/chronology checks, and multilingual SQD concern routing."""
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
