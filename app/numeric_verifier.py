"""Deterministic post-generation numeric grounding verifier for HAMAKA analytics and chart JSON responses."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import Any

from app.ml_types import sanitize_cell_label

_DATE_ISO_RE = re.compile(r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b")
_DATE_MDY_RE = re.compile(r"\b\d{1,2}/\d{1,2}/(?:20)?\d{2}\b")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?:[ \t]*[ap]m)?\b", re.IGNORECASE)
_CODE_REF_RE = re.compile(
    r"\b(?:sqd[ \t]*[0-8]|cc[ \t]*[1-3]|form[ \t]*[1-6]|db[ \t]*#?\d{1,2}|q[1-4]|"
    r"ra[ \t]*\d+|eo[ \t]*\d+|mc[ \t]*20\d{2}-\d+|do[ \t]*20\d{2}-\d+|dm[ \t]*20\d{2}-\d+|"
    r"iso[ \t]*\d+:\d+|r\d+)\b",
    re.IGNORECASE,
)
_ORDINAL_LIST_RE = re.compile(r"(?m)^[ \t]*\d{1,2}\.[ \t]+")
_UNTRUSTED_EXEMPLAR_RE = re.compile(
    r"<untrusted_exemplar>.*?</untrusted_exemplar>",
    re.DOTALL | re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(
    r"(?:(?<!\w)-)?(?:₱|php[ \t]*)?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|"
    r"(?:(?<!\w)-)?(?:₱|php[ \t]*)?\d+(?:\.\d+)?%?",
    re.IGNORECASE,
)
_ANALYTICS_SECTION_MARKERS = (
    "[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS",
    "[QUERY-FILTERED PYTHON ANALYTICS",
    "[LIVE GOOGLE SHEETS CONTEXT",
    "[PYTHON PRE-VERIFIED CHART DATA CANDIDATES",
)
_NON_ANALYTICS_STOP_MARKERS = (
    "[DETAILED EXCERPTS FROM OFFICIAL DOH-TRCLU",
    "[ABOUT HAMAKA & DOH-TRCLU",
    "[ML FEEDBACK QUALITY GUARDRAILS",
    "[INTERACTIVE CHART RENDERING PROTOCOL",
    "[INTERACTIVE MULTI-CHART DASHBOARD PROTOCOL",
)
_SMALL_STRUCTURAL_CONSTANTS: frozenset[float] = frozenset(float(i) for i in range(11))


@dataclass(frozen=True, slots=True)
class NumericVerificationResult:
    """Immutable result of auditing prose and chart JSON numeric claims against deterministic context."""

    verified: bool
    total_claims: int
    grounded_claims: int
    ungrounded_claims: tuple[str, ...]
    grounding_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "verified": self.verified,
            "total_claims": self.total_claims,
            "grounded_claims": self.grounded_claims,
            "ungrounded_claims": list(self.ungrounded_claims),
            "grounding_ratio": self.grounding_ratio,
        }


def extract_deterministic_analytics_scope(system_instruction: str) -> str:
    """Extracts strictly the deterministic Python analytics and table sections (excluding boilerplate & exemplars)."""
    if not system_instruction:
        return ""
    scrubbed = _UNTRUSTED_EXEMPLAR_RE.sub(" ", system_instruction)
    lines = scrubbed.splitlines()
    captured: list[str] = []
    in_scope = False
    for ln in lines:
        stripped = ln.strip()
        if any(stripped.startswith(m) for m in _ANALYTICS_SECTION_MARKERS):
            in_scope = True
        elif any(stripped.startswith(m) for m in _NON_ANALYTICS_STOP_MARKERS):
            in_scope = False
        if in_scope:
            captured.append(ln)
    return "\n".join(captured) if captured else scrubbed


def _strip_non_claim_patterns(text: str) -> str:
    cleaned = _DATE_ISO_RE.sub(" ", text or "")
    cleaned = _DATE_MDY_RE.sub(" ", cleaned)
    cleaned = _TIME_RE.sub(" ", cleaned)
    cleaned = _CODE_REF_RE.sub(" ", cleaned)
    cleaned = _ORDINAL_LIST_RE.sub(" ", cleaned)
    return cleaned


def _parse_numeric_token(raw: str) -> tuple[float | None, str]:
    """Parses a signed numeric token and classifies its unit ('percent' | 'currency' | 'number')."""
    s_raw = (raw or "").strip()
    low = s_raw.lower()
    unit = (
        "percent"
        if "%" in s_raw
        else ("currency" if ("₱" in s_raw or "php" in low) else "number")
    )
    cleaned = low.replace("₱", "").replace("php", "").replace(",", "").rstrip("%").strip()
    try:
        val = float(cleaned)
    except ValueError:
        return None, unit
    if not math.isfinite(val):
        return None, unit
    return val, unit


def _find_next_visual_fence(low: str, pos: int) -> int:
    """Finds the earliest ```chart or ```dashboard fence at or after pos."""
    chart_idx = low.find("```chart", pos)
    dash_idx = low.find("```dashboard", pos)
    if chart_idx == -1:
        return dash_idx
    if dash_idx == -1:
        return chart_idx
    return min(chart_idx, dash_idx)


def _split_prose_and_chart_blocks(answer_text: str) -> tuple[str, list[str]]:
    """Linear-time O(N) extraction of fenced ```chart and ```dashboard blocks (no regex backtracking)."""
    prose_parts: list[str] = []
    visual_blocks: list[str] = []
    pos = 0
    low = answer_text.lower()
    n = len(answer_text)
    while pos < n:
        start = _find_next_visual_fence(low, pos)
        if start == -1:
            prose_parts.append(answer_text[pos:])
            break
        prose_parts.append(answer_text[pos:start])
        body_start = answer_text.find("\n", start)
        if body_start == -1:
            break
        end = answer_text.find("```", body_start + 1)
        if end == -1:
            visual_blocks.append(answer_text[body_start + 1 :])
            break
        visual_blocks.append(answer_text[body_start + 1 : end])
        pos = end + 3
    return " ".join(prose_parts), visual_blocks


def _extract_single_visual_claims(
    payload: dict[str, Any],
    claims: list[tuple[str, float, str]],
) -> None:
    """Extracts numeric claims from one chart or dashboard object's 'kpis' and 'data' arrays."""
    raw_fmt = str(payload.get("valueFormat", "")).lower()
    data_unit = (
        "currency"
        if raw_fmt in {"currency", "peso", "php"}
        else "percent"
        if raw_fmt == "percent"
        else "number"
    )
    x_key = str(payload.get("xKey", "label"))
    for kpi in payload.get("kpis") or ():
        if isinstance(kpi, dict) and kpi.get("value") is not None:
            val_str = sanitize_cell_label(kpi["value"], 32)
            for m in _NUM_TOKEN_RE.finditer(val_str):
                val, unit = _parse_numeric_token(m.group(0))
                if val is not None:
                    claims.append((sanitize_cell_label(m.group(0), 24), val, unit))
    ref_line = payload.get("referenceLine")
    if isinstance(ref_line, dict):
        ref_val = ref_line.get("value")
        if isinstance(ref_val, (int, float)) and not isinstance(ref_val, bool):
            if math.isfinite(float(ref_val)):
                claims.append((f"{ref_val}", float(ref_val), "benchmark"))
        elif isinstance(ref_val, str) and ref_val.strip():
            parsed_val, _ = _parse_numeric_token(sanitize_cell_label(ref_val, 32))
            if parsed_val is not None:
                claims.append((sanitize_cell_label(ref_val, 24), parsed_val, "benchmark"))
        ref_label = ref_line.get("label")
        if isinstance(ref_label, str) and ref_label.strip():
            cleaned_lbl = _strip_non_claim_patterns(sanitize_cell_label(ref_label, 64))
            for m in _NUM_TOKEN_RE.finditer(cleaned_lbl):
                val, unit = _parse_numeric_token(m.group(0))
                if val is not None and not (unit == "number" and 1990 <= val <= 2100 and val.is_integer()):
                    claims.append((sanitize_cell_label(m.group(0), 24), val, "benchmark"))
    for point in payload.get("data") or ():
        if not isinstance(point, dict):
            continue
        for k, v in point.items():
            if k in {"label", x_key} or isinstance(v, bool):
                continue
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                claims.append((f"{v}", float(v), data_unit))


def _extract_chart_claims(chart_blocks: list[str]) -> list[tuple[str, float, str]]:
    """Extracts numeric claims from parsed ```chart and ```dashboard JSON payloads."""
    claims: list[tuple[str, float, str]] = []
    for raw_block in chart_blocks:
        try:
            payload: Any = json.loads(raw_block.strip())
        except (ValueError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        _extract_single_visual_claims(payload, claims)
        sub_charts = payload.get("charts")
        if isinstance(sub_charts, list):
            for sub in sub_charts:
                if isinstance(sub, dict):
                    _extract_single_visual_claims(sub, claims)
    return claims


def _extract_source_numbers(source_context: str) -> tuple[set[float], dict[str, set[float]]]:
    all_nums: set[float] = set(_SMALL_STRUCTURAL_CONSTANTS)
    by_unit: dict[str, set[float]] = {
        "number": set(_SMALL_STRUCTURAL_CONSTANTS),
        "percent": set(),
        "currency": set(),
        "benchmark": set(),
    }
    cleaned = _strip_non_claim_patterns(source_context)
    for m in _NUM_TOKEN_RE.finditer(cleaned):
        val, unit = _parse_numeric_token(m.group(0))
        if val is None:
            continue
        all_nums.add(val)
        by_unit[unit].add(val)
        by_unit["benchmark"].add(val)
        if unit != "number":
            by_unit["number"].add(val)
    return all_nums, by_unit


def _is_value_grounded(
    val: float,
    unit: str,
    all_nums: set[float],
    by_unit: dict[str, set[float]],
) -> bool:
    pool = (
        by_unit.get(unit, all_nums)
        if unit in {"percent", "currency", "benchmark"}
        else all_nums
    )
    if val in pool:
        return True
    # Strict exact match for non-decimal integer counts (prevents off-by-1..2 census hallucinations)
    if unit == "number" and val.is_integer():
        return any(s.is_integer() and s == val for s in pool)
    # Allow 1-decimal display rounding on percentages, benchmarks, and decimals (e.g. 4.7% matching 4.72%)
    tol = 0.15 if unit in {"percent", "benchmark"} else max(0.05, abs(val) * 0.002)
    return any(
        abs(val - s) <= tol and ((val < 0) == (s < 0) or abs(val) <= 0.15)
        for s in pool
    )


def verify_numeric_grounding(
    answer_text: str,
    source_context: str,
) -> NumericVerificationResult:
    """Verifies signed prose and ```chart JSON numeric claims against deterministic Python analytics."""
    if not answer_text or not answer_text.strip() or not source_context:
        return NumericVerificationResult(
            verified=True,
            total_claims=0,
            grounded_claims=0,
            ungrounded_claims=(),
            grounding_ratio=1.0,
        )

    scoped_source = extract_deterministic_analytics_scope(source_context)
    all_nums, by_unit = _extract_source_numbers(scoped_source)
    prose, chart_blocks = _split_prose_and_chart_blocks(answer_text)
    cleaned_prose = _strip_non_claim_patterns(prose)

    candidates: list[tuple[str, float, str]] = []
    seen_keys: set[tuple[float, str]] = set()

    for m in _NUM_TOKEN_RE.finditer(cleaned_prose):
        raw_tok = sanitize_cell_label(m.group(0), 24)
        val, unit = _parse_numeric_token(raw_tok)
        if val is None:
            continue
        # Ignore small bare prose counts (e.g. '2 bullets', '3 steps') unless explicit %/₱/decimal
        if unit == "number" and val.is_integer() and 0.0 <= val <= 10.0 and "." not in raw_tok:
            continue
        key = (val, unit)
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append((raw_tok, val, unit))

    for raw_tok, val, unit in _extract_chart_claims(chart_blocks):
        key = (val, unit)
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append((raw_tok, val, unit))

    if not candidates:
        return NumericVerificationResult(
            verified=True,
            total_claims=0,
            grounded_claims=0,
            ungrounded_claims=(),
            grounding_ratio=1.0,
        )

    ungrounded: list[str] = []
    grounded_cnt = 0
    for raw_tok, val, unit in candidates:
        if _is_value_grounded(val, unit, all_nums, by_unit):
            grounded_cnt += 1
        else:
            ungrounded.append(raw_tok)

    total = len(candidates)
    ratio = round(grounded_cnt / float(total), 4)
    return NumericVerificationResult(
        verified=(len(ungrounded) == 0),
        total_claims=total,
        grounded_claims=grounded_cnt,
        ungrounded_claims=tuple(ungrounded[:10]),
        grounding_ratio=ratio,
    )
