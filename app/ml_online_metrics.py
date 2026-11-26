"""Online ML optimization and evaluation helpers: AdaGrad SGD, contextual UCB/Beta bandits, and calibration metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any, Protocol

_CENSUS_MATH_INTENT_RE = re.compile(
    r"\b(?:how\s+many|count|counts|total|sum|average|median|percent|percentage|rate|occupancy|"
    r"forecast|predict|projection|trend|chart|graph|plot|table|breakdown|list\s+all|"
    r"male|female|2024|2025|2026|q[1-4]|reconcile|funnel|stockout|expiring|dropout|risk|"
    r"outlier|anomaly|maifip|gini|caseload|csm\s+rating)\b",
    re.IGNORECASE,
)
_POLICY_RAG_INTENT_RE = re.compile(
    r"\b(?:define|meaning|difference\s+between|protocol|who\s+has\s+access|"
    r"access\s+permission|pricelist|fee|fees|charter|manual|book\s+ii|opcr|kmg|arta|"
    r"mandate|vision|mission|core\s+values|rara|early\s+release|intra[\s-]+referral|"
    r"inter[\s-]+referral|empanelment|remote\s+collection|indigent|hamaka)\b"
    r"|\bwhat\s+(?:does|is\s+the\s+meaning\s+of|are\s+the\s+requirements)\b",
    re.IGNORECASE,
)


class FeedbackSnapshotLike(Protocol):
    """Structural protocol for feedback snapshots evaluated by online ML helpers."""

    @property
    def user_role(self) -> str: ...
    @property
    def rating(self) -> str: ...
    @property
    def signal_source(self) -> str: ...
    @property
    def trigger_confidence(self) -> int: ...
    @property
    def question_text(self) -> str: ...
    @property
    def matched_corpus_ids(self) -> tuple[str, ...]: ...
    @property
    def matched_knowledge_ids(self) -> tuple[str, ...]: ...
    @property
    def review_status(self) -> str: ...


@dataclass(frozen=True, slots=True)
class TriggerCalibrationMetrics:
    """Offline calibration and accuracy summary over Admin-triaged implicit triggers."""

    evaluated_count: int
    brier_score: float | None
    precision: float | None
    recall: float | None
    f1: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_count": self.evaluated_count,
            "brier_score": self.brier_score,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def classify_query_intent(query: str) -> str:
    """Classifies a query into 'census_math', 'policy_rag', or 'general' for contextual bandit routing."""
    text = (query or "").strip()
    if not text:
        return "general"
    has_math = bool(_CENSUS_MATH_INTENT_RE.search(text))
    has_policy = bool(_POLICY_RAG_INTENT_RE.search(text))
    if has_math and not has_policy:
        return "census_math"
    if has_policy and not has_math:
        return "policy_rag"
    if has_math and has_policy:
        low = text.lower()
        if any(k in low for k in ("how many", "count", "total", "chart", "forecast", "calculate", "compute")):
            return "census_math"
        return "policy_rag"
    return "general"


def compute_adagrad_sgd_update(
    *,
    feats: Mapping[str, float],
    base_weights: Mapping[str, float],
    learned_weights: Mapping[str, float],
    adagrad_sq: Mapping[str, float],
    bias: float,
    sample_count: int,
    target: float,
    base_lr: float = 0.38,
    l2_reg: float = 0.005,
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Computes one immutable L2-regularized AdaGrad Logistic SGD update without starving new features."""
    logit = bias + sum(
        (base_weights.get(k, 0.0) + learned_weights.get(k, 0.0)) * v
        for k, v in feats.items()
    )
    clamped = max(-20.0, min(20.0, logit))
    pred = 1.0 / (1.0 + math.exp(-clamped))
    err = target - pred

    # Gentle L2 decay across all stored weights + per-feature AdaGrad step scaling (no stacked 1/sqrt(t) starvation)
    global_decay = max(0.985, 1.0 - (base_lr * l2_reg * 0.5))
    next_weights = {
        k: round(w * global_decay, 5)
        for k, w in learned_weights.items()
    }
    next_adagrad = dict(adagrad_sq)

    for k, v in feats.items():
        grad = err * v
        prev_g2 = max(0.0, float(next_adagrad.get(k, 0.0)))
        new_g2 = round(min(250.0, prev_g2 + (grad * grad)), 5)
        next_adagrad[k] = new_g2
        eff_lr = base_lr / math.sqrt(1.0 + (0.35 * new_g2))
        cur_w = learned_weights.get(k, 0.0)
        updated_w = (cur_w * (1.0 - eff_lr * l2_reg)) + (eff_lr * grad)
        next_weights[k] = round(max(-5.0, min(5.0, updated_w)), 5)

    bias_lr = (base_lr * 0.35) / math.sqrt(1.0 + (0.04 * float(max(0, sample_count))))
    next_bias = round(max(-3.5, min(2.0, bias + (bias_lr * err))), 5)
    return next_weights, next_adagrad, next_bias, pred


def compute_contextual_bandit_posterior(
    target_id: str,
    entries: Sequence[FeedbackSnapshotLike],
    *,
    is_corpus: bool,
    role_weights: Mapping[str, float],
    alpha_prior: float = 2.0,
    beta_prior: float = 2.0,
    query: str = "",
    ucb_c: float = 0.035,
) -> float:
    """Computes intent-weighted Beta posterior (no double-counting) + weight-consistent UCB adjustment."""
    target_intent = classify_query_intent(query) if query else ""
    alpha_other = 0.0
    beta_other = 0.0
    alpha_intent = 0.0
    beta_intent = 0.0
    item_weight_obs = 0.0
    total_weight_obs = 0.0

    for item in entries:
        if item.review_status == "dismissed":
            continue
        if item.user_role != "admin" and item.review_status != "resolved":
            continue
        bucket = item.matched_corpus_ids if is_corpus else item.matched_knowledge_ids
        if not bucket:
            continue
        role_w = role_weights.get(item.user_role, 1.0)
        src_w = (
            1.0
            if item.signal_source == "explicit"
            else 0.65 * (max(0, min(100, item.trigger_confidence)) / 100.0)
        )
        weight = role_w * src_w
        total_weight_obs += weight
        if target_id not in bucket:
            continue
        item_weight_obs += weight
        same_intent = bool(
            target_intent
            and item.question_text
            and classify_query_intent(item.question_text) == target_intent
        )
        if item.rating == "up":
            if same_intent:
                alpha_intent += weight
            else:
                alpha_other += weight
        elif item.rating == "down":
            if same_intent:
                beta_intent += weight
            else:
                beta_other += weight

    if item_weight_obs <= 0.0:
        return alpha_prior / (alpha_prior + beta_prior)

    # Hierarchical Empirical Bayes: prior + 1.0x cross-intent + 2.0x same-intent (no double-counting)
    eff_alpha = alpha_prior + alpha_other + (2.0 * alpha_intent)
    eff_beta = beta_prior + beta_other + (2.0 * beta_intent)
    theta = eff_alpha / (eff_alpha + eff_beta)

    if total_weight_obs > item_weight_obs and theta >= 0.50:
        ucb = min(0.04, ucb_c * math.sqrt(math.log(total_weight_obs + 1.0) / (item_weight_obs + 1.0)))
        theta = min(1.0, theta + ucb)
    return theta


def compute_trigger_calibration_metrics(
    entries: Sequence[FeedbackSnapshotLike],
    threshold: float = 0.65,
) -> TriggerCalibrationMetrics:
    """Computes Brier score, precision, recall, and raw-count F1 over Admin-triaged implicit triggers."""
    brier_sum = 0.0
    evaluated = 0
    tp = fp = fn = 0

    for item in entries:
        if item.signal_source != "implicit_trigger":
            continue
        if item.review_status not in {"resolved", "dismissed"}:
            continue
        y = 1.0 if item.review_status == "resolved" else 0.0
        p = max(0.0, min(1.0, float(item.trigger_confidence) / 100.0))
        brier_sum += (p - y) ** 2
        evaluated += 1
        pred_pos = p >= threshold
        if pred_pos and y >= 0.5:
            tp += 1
        elif pred_pos and y < 0.5:
            fp += 1
        elif not pred_pos and y >= 0.5:
            fn += 1

    if evaluated == 0:
        return TriggerCalibrationMetrics(
            evaluated_count=0,
            brier_score=None,
            precision=None,
            recall=None,
            f1=None,
        )

    brier = round(brier_sum / float(evaluated), 4)
    prec = round(tp / float(tp + fp), 4) if (tp + fp) > 0 else 0.0
    rec = round(tp / float(tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1_denom = (2 * tp) + fp + fn
    f1 = round((2.0 * tp) / float(f1_denom), 4) if f1_denom > 0 else 0.0
    return TriggerCalibrationMetrics(
        evaluated_count=evaluated,
        brier_score=brier,
        precision=prec,
        recall=rec,
        f1=f1,
    )
