"""Pure-Python exact small-sample statistics: Wilson CI, Fisher's Exact 2x2, Chi-Square p-values, and Gini."""

from __future__ import annotations

from collections.abc import Sequence
import math


def wilson_score_ci(
    successes: int,
    total: int,
    z: float = 1.96,
) -> tuple[float, float]:
    """Computes the 95% Wilson score confidence interval (lower_pct, upper_pct) in [0.0, 100.0]."""
    if total <= 0 or not math.isfinite(z) or z < 0.0:
        return 0.0, 0.0
    k = max(0, min(successes, total))
    p = k / float(total)
    z2 = z * z
    denom = 1.0 + (z2 / float(total))
    center = (p + (z2 / (2.0 * float(total)))) / denom
    half = (
        z
        * math.sqrt(
            ((p * (1.0 - p)) / float(total)) + (z2 / (4.0 * float(total) * float(total)))
        )
        / denom
    )
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return round(lo, 1), round(hi, 1)


def gini_coefficient(values: Sequence[float]) -> float:
    """Computes the Gini inequality index in [0.0, 1.0] for finite non-negative caseload distributions."""
    cleaned = sorted(
        float(v) for v in values if math.isfinite(float(v)) and float(v) >= 0.0
    )
    n = len(cleaned)
    if n < 2:
        return 0.0
    total = sum(cleaned)
    if total <= 1e-12:
        return 0.0
    weighted_sum = sum((2 * (idx + 1) - n - 1) * val for idx, val in enumerate(cleaned))
    return round(max(0.0, min(1.0, weighted_sum / (float(n) * total))), 3)


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact_two_sided_2x2(a: int, b: int, c: int, d: int) -> float:
    """Computes exact two-sided Fisher's exact p-value for a 2x2 contingency table."""
    if min(a, b, c, d) < 0:
        return 1.0
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n <= 0 or r1 == 0 or r2 == 0 or c1 == 0 or (n - c1) == 0:
        return 1.0

    log_denom = _log_comb(n, c1)

    def _table_prob(x: int) -> float:
        return math.exp(_log_comb(r1, x) + _log_comb(r2, c1 - x) - log_denom)

    p_obs = _table_prob(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    cutoff = p_obs * (1.0 + 1e-7)
    p_sum = sum(prob for x in range(lo, hi + 1) if (prob := _table_prob(x)) <= cutoff)
    return min(1.0, max(0.0, p_sum))


def _gamma_p_series(s: float, x: float) -> float:
    """Regularized lower incomplete gamma P(s, x) via power series (converges fast for x < s + 1)."""
    if x <= 0.0:
        return 0.0
    ap = s
    term = 1.0 / s
    total = term
    for _ in range(200):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) <= abs(total) * 1e-12:
            break
    return total * math.exp(-x + s * math.log(x) - math.lgamma(s))


def _gamma_q_continued_fraction(s: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(s, x) via Lentz's continued fraction (x >= s + 1)."""
    tiny = 1e-30
    b = x + 1.0 - s
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else (1.0 / tiny)
    h = d
    for i in range(1, 200):
        an = -float(i) * (float(i) - s)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return math.exp(-x + s * math.log(x) - math.lgamma(s)) * h


def chi2_survival_p_value(chi2: float, df: int) -> float:
    """Computes upper-tail chi-square p-value Q(df/2, chi2/2) accurately in pure Python."""
    if df <= 0 or chi2 <= 0.0:
        return 1.0
    s = df / 2.0
    x = chi2 / 2.0
    if x < s + 1.0:
        p_val = 1.0 - _gamma_p_series(s, x)
    else:
        p_val = _gamma_q_continued_fraction(s, x)
    return min(1.0, max(0.0, p_val))


def format_p_value(p_val: float) -> str:
    """Formats a p-value concisely for clinical analytics summaries."""
    if p_val < 0.001:
        return "p<0.001"
    return f"p={p_val:.3f}"
