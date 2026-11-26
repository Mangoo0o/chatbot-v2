"""Deterministic TRC Institutional Database analytics for DB #1, #2 (CC1-CC3), #3, #5, #8, #10, and #14."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import math
import re
from statistics import median

from app.ml_stats_math import gini_coefficient, wilson_score_ci
from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label
from app.trc_worksheet_graph import (
    decode_ccf_number,
    extract_canonical_person_name,
)

OPCR_COMPLETION_TARGET_PCT = 85.8

_DISCHARGE_COL_RE = re.compile(
    r"\b(discharg(?:e\s+status|e\s+classification|e\s+mode|e\s+type)|exit\s+(?:status|mode)|treatment\s+status)\b",
    re.IGNORECASE,
)
_GENERIC_STATUS_COL_RE = re.compile(r"^\s*(?:current\s+)?status\s*$", re.IGNORECASE)
_EXCLUDED_STATUS_COL_RE = re.compile(
    r"\b(civil|marital|philhealth|yakap|enlistment|date|payment|billing)\b",
    re.IGNORECASE,
)
_DDE_COL_RE = re.compile(
    r"\b(dde\s+(?:result|assessment|severity|classification|finding)|drug\s+dependency\s+exam(?:ination)?\s+result|dependency\s+level|severity)\b",
    re.IGNORECASE,
)
_DDE_FALLBACK_COL_RE = re.compile(r"\bdde\b", re.IGNORECASE)
_NEGATED_DETOX_RE = re.compile(r"\b(?:no|non|not|without)[\s-]*(?:med\s*)?detox\b", re.IGNORECASE)
_CC_COL_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("CC1", "Awareness", re.compile(r"\bcc\s*1\b|citizen'?s?\s+charter\s+awareness", re.IGNORECASE)),
    ("CC2", "Visibility", re.compile(r"\bcc\s*2\b|citizen'?s?\s+charter\s+visibility", re.IGNORECASE)),
    ("CC3", "Usefulness", re.compile(r"\bcc\s*3\b|citizen'?s?\s+charter\s+(?:usefulness|helpfulness)", re.IGNORECASE)),
)
_ER_DISPOSITION_COL_RE = re.compile(r"\b(disposition|referral\s+type|er\s+outcome|outcome)\b", re.IGNORECASE)
_ER_MEDDETOX_COL_RE = re.compile(r"\b(med\s*detox|detox(?:ification)?|program|service|admission\s+type)\b", re.IGNORECASE)
_ER_STAFF_COL_RE = re.compile(r"\b(nurse[\s-]*on[\s-]*duty|\bnod\b|assessing\s+nurse|medical\s+doctor|attending\s+physician|doctor)\b", re.IGNORECASE)
_DFW_CAT_COL_RE = re.compile(r"\b(category|client\s+type|classification|type|dfw)\b", re.IGNORECASE)
_DFW_MODE_COL_RE = re.compile(r"\b(collection\s+mode|collection\s+type|scheme|venue|mode)\b", re.IGNORECASE)
_DFW_PURPOSE_COL_RE = re.compile(r"\b(purpose|reason|remarks)\b", re.IGNORECASE)
_DFW_RESULT_COL_RE = re.compile(r"\b(result|drug\s+test\s+result|screening\s+result)\b", re.IGNORECASE)
_SOCIAL_CLASS_COL_RE = re.compile(r"\b(social\s+class(?:ification)?|discount\s+tier|classification|tier|class)\b", re.IGNORECASE)
_CHARGE_COL_RE = re.compile(r"\b(total\s+charge|charges?|price|billed|gross|fee|amount\s+due|total\s+bill)\b", re.IGNORECASE)
_MAIFIP_COL_RE = re.compile(r"\b(maifip|assistance|covered|subsidy|malasakit)\b", re.IGNORECASE)
_INDIGENT_TIER_RE = re.compile(r"^\s*ind(?:igent)?\b", re.IGNORECASE)
_DISCOUNT_AMT_COL_RE = re.compile(r"\b(discount(?:\s+amount)?|less\s+discount)\b", re.IGNORECASE)
_NET_PAYABLE_COL_RE = re.compile(r"\b(net\s+payable|balance|paid|out[\s-]*of[\s-]*pocket|bcos)\b", re.IGNORECASE)
_CM_COL_RE = re.compile(r"\b(case\s+manager|assigned\s+cm|designated\s+cm|caseload\s+manager|\bcm\b)\b", re.IGNORECASE)
_PROGRAM_COL_RE = re.compile(r"\b(program|modality|service\s+line|unit|section)\b", re.IGNORECASE)
_INTENSIVE_PROG_RE = re.compile(r"\b(residential|in[\s-]*patient|res\b|med\s*detox|detox)\b", re.IGNORECASE)
_FORM3_ATTENDED_COL_RE = re.compile(r"^\s*(?:attended|attendance(?:\s+status)?)\s*$", re.IGNORECASE)
_FORM3_ABSENT_RE = re.compile(
    r"\b(?:did\s+not|not\s+attend\w*|unattend\w*|non[\s-]*attend\w*|absent|no|dna)\b",
    re.IGNORECASE,
)
_FORM3_ENTRY_COL_RE = re.compile(r"\bnature\s+of\s+entry\b", re.IGNORECASE)
_FORM3_ACP_PHASE_COL_RE = re.compile(r"\b(?:for\s+acp\s+phases?|acp\s+phases?)\b", re.IGNORECASE)
_CCF_DISCHARGE_DATE_RE = re.compile(r"\b(?:date\s+(?:of\s+)?discharged?|discharge\s+date)\b", re.IGNORECASE)
_CCF_FWD_HIMS_DATE_RE = re.compile(r"\bdate\s+for?warded\s+to\s+hims\b", re.IGNORECASE)
_CCF_HIMS_RECV_DATE_RE = re.compile(r"\bhims\s+date\s+rec(?:ei|ie)ved\b", re.IGNORECASE)
_CCF_HIMS_CERT_DATE_RE = re.compile(r"\b(?:hims\s+date\s+certified(?:\s+complete)?|certification\s+of\s+completeness)\b", re.IGNORECASE)
_CCF_CORRECTION_DATE_RE = re.compile(r"\b(?:date\s+for?warded\s+for\s+correction|date\s+informed\s+cm)\b", re.IGNORECASE)
_CCF_REVIEWER_COL_RE = re.compile(r"\bhims\s+reviewer\b", re.IGNORECASE)
_CCF_CABINET_LOC_RE = re.compile(r"\bcabinet\b", re.IGNORECASE)
_CCF_ISO_COL_RE = re.compile(r"(?:^\s*iso\s*$|\blast\s+iso\b)", re.IGNORECASE)

_DISCHARGE_MODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Graduate", re.compile(r"\b(graduat(?:e|ed|ion)|completed(?:\s+treatment)?)\b", re.IGNORECASE)),
    ("RARA", re.compile(r"\b(rara|released\s+against\s+rehab(?:ilitation)?\s+advice)\b", re.IGNORECASE)),
    ("Early Release", re.compile(r"\b(early\s+release|medical\s+release)\b", re.IGNORECASE)),
    ("Turned Over (Court Order)", re.compile(r"\b(turned\s+over|court\s+order|transferred\s+per\s+court)\b", re.IGNORECASE)),
    ("Escape", re.compile(r"\b(escape[ds]?|abscond(?:ed)?|awol)\b", re.IGNORECASE)),
    ("Death", re.compile(r"\b(death|deceased|expired|passed\s+away)\b", re.IGNORECASE)),
    ("Non-compliance", re.compile(r"\b(non[\s-]*complian(?:ce|t)|drop[\s-]*out)\b", re.IGNORECASE)),
)
_PREMATURE_MODES = frozenset({"RARA", "Escape", "Non-compliance"})
_LEADING_CODE_RE = re.compile(r"^\s*(?:cc\s*[1-3]\s*[-:]?\s*)?([1-5])\b", re.IGNORECASE)


def _classify_discharge_mode(raw: str) -> str | None:
    text = sanitize_cell_label(raw, 80)
    if not text:
        return None
    for label, pat in _DISCHARGE_MODE_PATTERNS:
        if pat.search(text):
            return label
    return None


def _find_discharge_and_dde_cols(headers: Sequence[str]) -> tuple[str | None, str | None]:
    dis_col = next(
        (h for h in headers if _DISCHARGE_COL_RE.search(h) and not _EXCLUDED_STATUS_COL_RE.search(h)),
        None,
    )
    if dis_col is None:
        dis_col = next(
            (h for h in headers if _GENERIC_STATUS_COL_RE.match(h) and not _EXCLUDED_STATUS_COL_RE.search(h)),
            None,
        )
    dde_col = next(
        (h for h in headers if h != dis_col and _DDE_COL_RE.search(h) and "date" not in h.lower()),
        None,
    )
    if dde_col is None:
        dde_col = next(
            (h for h in headers if h != dis_col and _DDE_FALLBACK_COL_RE.search(h) and "date" not in h.lower()),
            None,
        )
    return dis_col, dde_col


def build_opcr_discharge_and_dde_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_name: str | None,
    adapters: SheetAnalyticsAdapters,
    db_number: int,
) -> list[str]:
    """Computes OPCR Treatment Completion Rate (vs 85.8% DATRC target), 7-mode discharge split, and DDE results."""
    if not rows:
        return []
    dis_col, dde_col = _find_discharge_and_dde_cols(headers)
    if not dis_col and not dde_col:
        return []

    mode_counts: Counter[str] = Counter()
    seen_person_modes: dict[str, str] = {}
    dde_counts: Counter[str] = Counter()

    for idx, row in enumerate(rows):
        if dis_col:
            mode = _classify_discharge_mode(str(row.get(dis_col, "")))
            if mode is not None:
                raw_n = sanitize_cell_label(
                    extract_canonical_person_name(row, headers, primary_name), 64
                )
                p_key = adapters.norm_name(raw_n) if adapters.non_empty(raw_n) else f"__r{idx}"
                seen_person_modes[p_key] = mode
        if dde_col:
            val = sanitize_cell_label(row.get(dde_col, ""), 48)
            if adapters.non_empty(val):
                dde_counts[val] += 1

    for mode in seen_person_modes.values():
        mode_counts[mode] += 1

    if not mode_counts and not dde_counts:
        return []

    db_label = {1: "PWUDs Dashboard", 5: "Form 3 – OPD/AP", 6: "Form 4 – Residential"}.get(db_number, f"DB #{db_number}")
    lines = [f"  [OPCR Treatment Completion & 7-Mode Discharge Analytics ({db_label} — CY 2026 Target: {OPCR_COMPLETION_TARGET_PCT:.1f}%)]:"]
    total_dis = sum(mode_counts.values())
    if total_dis > 0:
        grads = mode_counts.get("Graduate", 0)
        comp_pct = (grads / float(total_dis)) * 100.0
        lo, hi = wilson_score_ci(grads, total_dis)
        gap = comp_pct - OPCR_COMPLETION_TARGET_PCT
        gap_sign = "+" if gap >= 0 else ""
        status_tag = "On Target" if comp_pct >= OPCR_COMPLETION_TARGET_PCT else "Below Target"
        ci_note = f", 95% Wilson CI: {lo:.1f}%–{hi:.1f}%" if total_dis < 30 else ""
        lines.append(
            f"    - OPCR Completion Rate: {comp_pct:.1f}% ({grads}/{total_dis} discharged graduated; "
            f"{gap_sign}{gap:.1f}pp vs {OPCR_COMPLETION_TARGET_PCT:.1f}% target — {status_tag}{ci_note})"
        )
        premature = sum(mode_counts.get(m, 0) for m in _PREMATURE_MODES)
        prem_pct = (premature / float(total_dis)) * 100.0
        breakdown = ", ".join(
            f"{m}={c} ({(c / total_dis) * 100.0:.1f}%)"
            for m, c in sorted(mode_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        )
        lines.append(
            f"    - Discharged Classifications ({total_dis} total; Premature Attrition RARA/Escape/Non-compliance={premature} [{prem_pct:.1f}%]): {breakdown}"
        )

    if dde_counts:
        dde_tot = sum(dde_counts.values())
        dde_str = ", ".join(
            f"{k}={v} ({(v / dde_tot) * 100.0:.1f}%)"
            for k, v in sorted(dde_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        )
        lines.append(f"    - DDE Assessment Breakdown ({dde_tot} encoded): {dde_str}")
    return lines


def _parse_cc_option(raw: str, cc_code: str) -> int | None:
    text = sanitize_cell_label(raw, 96).lower()
    if not text or text in {"n/a", "na", "none", "-", "—", "not applicable"}:
        return None
    m_num = _LEADING_CODE_RE.match(text)
    if m_num:
        code = int(m_num.group(1))
        if cc_code == "CC1" and code > 4:
            return None
        if cc_code == "CC2" and code >= 5:
            return None
        if cc_code == "CC3" and code >= 4:
            return None
        return code
    if cc_code == "CC1":
        if "not aware" in text or "do not know" in text or "don't know" in text:
            return 4
        if "know" in text or "aware" in text or "saw" in text or "learned" in text:
            return 1
    elif cc_code == "CC2":
        if "easy to see" in text or "visible" in text and "not visible" not in text and "difficult" not in text:
            return 1
        if "difficult" in text:
            return 3
        if "not visible" in text:
            return 4
    elif cc_code == "CC3":
        if "helped" in text and "did not help" not in text and "didn't help" not in text:
            return 1
        if "did not help" in text or "didn't help" in text or "not helpful" in text:
            return 3
    return None


def build_subcart_cc_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes ARTA MC 2023-05 Citizen's Charter CC1 (Awareness), CC2 (Visibility), and CC3 (Usefulness) rates."""
    if not rows:
        return []
    matched_cols: list[tuple[str, str, str]] = []
    for code, title, pat in _CC_COL_PATTERNS:
        col = next((h for h in headers if pat.search(h)), None)
        if col is not None:
            matched_cols.append((code, title, col))
    if not matched_cols:
        return []

    metric_lines: list[str] = []
    for code, title, col in matched_cols:
        opt_counts: Counter[int] = Counter()
        for row in rows:
            raw_v = str(row.get(col, ""))
            if not adapters.non_empty(raw_v):
                continue
            parsed = _parse_cc_option(raw_v, code)
            if parsed is not None:
                opt_counts[parsed] += 1
        valid = sum(opt_counts.values())
        if valid == 0:
            continue
        if code == "CC1":
            positive = opt_counts[1] + opt_counts[2] + opt_counts[3]
            pos_label = "Aware (Options 1–3)"
        else:
            positive = opt_counts[1] + opt_counts[2]
            pos_label = "Easy/Somewhat Easy (Options 1–2)" if code == "CC2" else "Helped Very Much/Somewhat (Options 1–2)"
        rate = (positive / float(valid)) * 100.0
        lo, hi = wilson_score_ci(positive, valid)
        ci_note = f" [95% Wilson CI: {lo:.1f}%–{hi:.1f}%]" if valid < 30 else ""
        dist_str = ", ".join(f"Opt {k}={v}" for k, v in sorted(opt_counts.items()))
        metric_lines.append(
            f"    - {code} ({title}): {rate:.1f}% {pos_label} ({positive}/{valid}{ci_note}) | Breakdown: {dist_str}"
        )

    if not metric_lines:
        return []
    return [
        "  [SubCART Citizen's Charter Compliance Summary (ARTA MC 2023-05 — CC1/CC2/CC3)]:",
        *metric_lines,
    ]


def _classify_er_disposition(raw: str) -> str | None:
    low = sanitize_cell_label(raw, 64).lower()
    if not low:
        return None
    if "intra" in low:
        return "Intra-referral"
    if "inter" in low:
        return "Inter-referral"
    if "refer" in low:
        return "Referred (Unspecified)"
    if "manage" in low or "treated" in low or "stabiliz" in low:
        return "Managed"
    return None


def build_form1_er_analytics_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_name: str | None,
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes Form 1 ER Managed vs Intra/Inter-referral funnel, MedDetox conversion, and NOD/MD shift load."""
    if not rows:
        return []
    disp_col = next((h for h in headers if _ER_DISPOSITION_COL_RE.search(h)), None)
    detox_cols = [h for h in headers if _ER_MEDDETOX_COL_RE.search(h)]
    staff_cols = [h for h in headers if h != primary_name and _ER_STAFF_COL_RE.search(h)]

    disp_counts: Counter[str] = Counter()
    meddetox_rows = 0
    staff_loads: dict[str, Counter[str]] = defaultdict(Counter)

    for row in rows:
        if disp_col:
            cls = _classify_er_disposition(str(row.get(disp_col, "")))
            if cls:
                disp_counts[cls] += 1
        if any(
            (
                ("detox" in col.lower() and adapters.non_empty(raw_v) and not _NEGATED_DETOX_RE.search(raw_v))
                or ("detox" in raw_v.lower() and not _NEGATED_DETOX_RE.search(raw_v))
            )
            for col in detox_cols
            for raw_v in (str(row.get(col, "")),)
        ):
            meddetox_rows += 1
        for scol in staff_cols[:2]:
            val = sanitize_cell_label(row.get(scol, ""), 48)
            if adapters.non_empty(val):
                staff_loads[adapters.compact_label(scol, 24)][val] += 1

    if not disp_counts and meddetox_rows == 0 and not staff_loads:
        return []

    lines = ["  [Form 1 – ER Disposition, Referral Funnel & Shift Load Analytics]:"]
    tot_disp = sum(disp_counts.values())
    if tot_disp > 0:
        managed = disp_counts.get("Managed", 0)
        intra = disp_counts.get("Intra-referral", 0)
        inter = disp_counts.get("Inter-referral", 0)
        ref_other = disp_counts.get("Referred (Unspecified)", 0)
        referred_tot = intra + inter + ref_other
        lines.append(
            f"    - ER Disposition Split ({tot_disp} classified): Managed={managed} ({(managed / tot_disp) * 100.0:.1f}%) | "
            f"Referred={referred_tot} ({(referred_tot / tot_disp) * 100.0:.1f}% — Intra-referral={intra}, Inter-referral={inter}"
            + (f", Other Referred={ref_other}" if ref_other else "")
            + ")"
        )
    if meddetox_rows > 0:
        lines.append(
            f"    - Medical Detoxification (MedDetox) Conversion: {meddetox_rows}/{len(rows)} ER rows ({(meddetox_rows / len(rows)) * 100.0:.1f}%)"
        )
    for col_lbl, counter in staff_loads.items():
        top_staff = ", ".join(f"{name}={cnt}" for name, cnt in counter.most_common(6))
        lines.append(f"    - Clinical Shift Load ({col_lbl}): {top_staff}")
    return lines


def build_form6_dfw_analytics_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_name: str | None,
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes Form 6 DFW MOA vs Non-DFW walk-in mix, Remote vs In-house collection rates, and test results."""
    if not rows:
        return []
    cat_col = next((h for h in headers if h != primary_name and _DFW_CAT_COL_RE.search(h)), None)
    mode_col = next((h for h in headers if h not in {primary_name, cat_col} and _DFW_MODE_COL_RE.search(h)), None)
    purpose_col = next((h for h in headers if h not in {primary_name, cat_col, mode_col} and _DFW_PURPOSE_COL_RE.search(h)), None)
    result_col = next((h for h in headers if h not in {primary_name, cat_col, mode_col} and _DFW_RESULT_COL_RE.search(h)), None)

    dfw_split: Counter[str] = Counter()
    mode_split: Counter[str] = Counter()
    purpose_counts: Counter[str] = Counter()
    result_counts: Counter[str] = Counter()

    for row in rows:
        if cat_col:
            val = sanitize_cell_label(row.get(cat_col, ""), 48)
            low = val.lower()
            if adapters.non_empty(val):
                if "non-dfw" in low or "non dfw" in low or "walk-in" in low or "walk in" in low or "ojt" in low:
                    dfw_split["Non-DFW (Walk-in)"] += 1
                elif "dfw" in low or "moa" in low or "agency" in low:
                    dfw_split["DFW (MOA/Partner)"] += 1
                else:
                    dfw_split[val] += 1
        if mode_col:
            val = sanitize_cell_label(row.get(mode_col, ""), 48)
            low = val.lower()
            if adapters.non_empty(val):
                if "remote" in low or "off-site" in low or "offsite" in low or "on-site" in low:
                    mode_split["Remote Collection"] += 1
                elif "in-house" in low or "in house" in low or "center" in low or "lab" in low:
                    mode_split["In-house"] += 1
                else:
                    mode_split[val] += 1
        if purpose_col:
            p_val = sanitize_cell_label(row.get(purpose_col, ""), 40)
            if adapters.non_empty(p_val):
                purpose_counts[p_val] += 1
        if result_col:
            r_val = sanitize_cell_label(row.get(result_col, ""), 32)
            if adapters.non_empty(r_val):
                result_counts[r_val] += 1

    if not (dfw_split or mode_split or purpose_counts or result_counts):
        return []

    lines = ["  [Form 6 – Laboratory & Drug-Free Workplace (DFW) Collection Analytics]:"]
    if dfw_split:
        tot = sum(dfw_split.values())
        s = ", ".join(f"{k}={v} ({(v / tot) * 100.0:.1f}%)" for k, v in dfw_split.most_common(6))
        lines.append(f"    - Client Scheme Mix ({tot} rows): {s}")
    if mode_split:
        tot = sum(mode_split.values())
        s = ", ".join(f"{k}={v} ({(v / tot) * 100.0:.1f}%)" for k, v in mode_split.most_common(6))
        lines.append(f"    - Specimen Collection Mode ({tot} rows): {s}")
    if purpose_counts:
        s = ", ".join(f"{k}={v}" for k, v in purpose_counts.most_common(6))
        lines.append(f"    - Testing Purpose Breakdown: {s}")
    if result_counts:
        tot = sum(result_counts.values())
        s = ", ".join(f"{k}={v} ({(v / tot) * 100.0:.1f}%)" for k, v in result_counts.most_common(6))
        lines.append(f"    - Drug Test Result Distribution ({tot} results): {s}")
    return lines


def build_social_classification_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_name: str | None,
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes DB #10 MSWS–BCOS Social Classification tiers, Indigent share, and MAIFIP financial reconciliation."""
    if not rows:
        return []
    tier_col = next((h for h in headers if h != primary_name and _SOCIAL_CLASS_COL_RE.search(h)), None)
    charge_col = next((h for h in headers if _CHARGE_COL_RE.search(h) and not _MAIFIP_COL_RE.search(h)), None)
    maifip_candidates = [h for h in headers if _MAIFIP_COL_RE.search(h)]
    maifip_flag_col = next((h for h in maifip_candidates if h.strip().endswith("?")), None)
    maifip_col = next(
        (
            h
            for h in maifip_candidates
            if h != maifip_flag_col
            and any(adapters.parse_float(str(r.get(h, ""))) is not None for r in rows)
        ),
        None,
    )
    disc_col = next((h for h in headers if h != tier_col and _DISCOUNT_AMT_COL_RE.search(h)), None)
    net_col = next(
        (
            h
            for h in headers
            if h not in {charge_col, maifip_col, maifip_flag_col, disc_col}
            and not h.strip().endswith("?")
            and "ref" not in h.lower()
            and _NET_PAYABLE_COL_RE.search(h)
            and any(adapters.parse_float(str(r.get(h, ""))) is not None for r in rows)
        ),
        None,
    )

    tiers: Counter[str] = Counter()
    maifip_flags: Counter[str] = Counter()
    person_maifip_flags: dict[str, set[str]] = defaultdict(set)
    person_display: dict[str, str] = {}
    indigent_cnt = 0
    total_charge = 0.0
    total_maifip = 0.0
    excluded_maifip_formula = 0.0
    total_disc = 0.0
    total_net = 0.0
    fin_hits = 0

    for row in rows:
        if tier_col:
            t_val = sanitize_cell_label(row.get(tier_col, ""), 40)
            if adapters.non_empty(t_val):
                tiers[t_val] += 1
                if _INDIGENT_TIER_RE.match(t_val) or "indigent" in t_val.lower() or t_val.lower() in {"d", "class d"}:
                    indigent_cnt += 1
        row_flag_state = ""
        if maifip_flag_col:
            f_val = sanitize_cell_label(row.get(maifip_flag_col, ""), 16)
            f_low = f_val.lower()
            if f_low in {"yes", "no"}:
                row_flag_state = f_low.title()
                maifip_flags[row_flag_state] += 1
            else:
                row_flag_state = "Blank"
            raw_person = extract_canonical_person_name(row, headers)
            safe_person = sanitize_cell_label(raw_person, 64)
            if adapters.non_empty(safe_person):
                p_norm = adapters.norm_name(safe_person)
                person_display.setdefault(p_norm, safe_person)
                person_maifip_flags[p_norm].add(row_flag_state)
        if charge_col and (v := adapters.parse_float(str(row.get(charge_col, "")))) is not None and math.isfinite(v):
            total_charge += max(0.0, v)
            fin_hits += 1
        if maifip_col and (v := adapters.parse_float(str(row.get(maifip_col, "")))) is not None and math.isfinite(v):
            amt = max(0.0, v)
            # Only count Column K automated amounts toward approved MAIFIP coverage when 'Charge to MAIFIP?' is not No/Blank
            if maifip_flag_col and row_flag_state != "Yes":
                excluded_maifip_formula += amt
            else:
                total_maifip += amt
            fin_hits += 1
        if disc_col and (v := adapters.parse_float(str(row.get(disc_col, "")))) is not None and math.isfinite(v):
            total_disc += max(0.0, v)
            fin_hits += 1
        if net_col and (v := adapters.parse_float(str(row.get(net_col, "")))) is not None and math.isfinite(v):
            total_net += max(0.0, v)
            fin_hits += 1

    if not tiers and fin_hits == 0 and not maifip_flags:
        return []

    lines = ["  [Social Classification & MSWS–BCOS MAIFIP Reconciliation Analytics]:"]
    if tiers:
        tot = sum(tiers.values())
        t_str = ", ".join(f"{k}={v} ({(v / tot) * 100.0:.1f}%)" for k, v in tiers.most_common(8))
        ind_note = f" | Indigent Share={indigent_cnt}/{tot} ({(indigent_cnt / tot) * 100.0:.1f}%)" if indigent_cnt > 0 else ""
        lines.append(f"    - Discount Tier Breakdown ({tot} classified{ind_note}): {t_str}")
    if maifip_flags:
        mf_tot = sum(maifip_flags.values())
        mf_str = ", ".join(f"{k}={v} ({(v / mf_tot) * 100.0:.1f}%)" for k, v in maifip_flags.most_common())
        flag_lbl = adapters.compact_label(maifip_flag_col or "MAIFIP", 24)
        lines.append(f"    - MAIFIP Subsidy Endorsement ('{flag_lbl}'): {mf_str}")
    if maifip_flag_col and person_maifip_flags:
        flag_lbl = adapters.compact_label(maifip_flag_col, 24)
        yes_people: list[str] = []
        no_people: list[str] = []
        mixed_people: list[str] = []
        blank_people: list[str] = []
        for p_norm, flags in person_maifip_flags.items():
            disp = person_display[p_norm]
            has_yes = "Yes" in flags
            has_no = "No" in flags
            if has_yes and has_no:
                mixed_people.append(disp)
            elif has_yes:
                yes_people.append(disp)
            elif has_no:
                no_people.append(disp)
            else:
                blank_people.append(disp)
        lines.append(
            f"    - MAIFIP Eligibility Rule: A client is eligible/charged to MAIFIP ONLY when '{flag_lbl}' = Yes. "
            f"NEVER infer 'Yes' from Social Classification (even Indigent 100%) or from automated MAIFIP formula columns when '{flag_lbl}' is 'No' or Blank. "
            f"When the user asks to list or check clients eligible for MAIFIP, output ONLY the clients with '{flag_lbl}' = Yes and OMIT 'No'/Blank clients "
            f"(include 'No'/Blank clients ONLY if the user explicitly asks for ineligible/not-eligible clients or a full status breakdown)."
        )
        if yes_people:
            yes_sorted = sorted(yes_people)
            lines.append(
                f"    - Clients with '{flag_lbl}' = Yes ({len(yes_sorted)}): "
                + "; ".join(yes_sorted[:40])
            )
        if no_people:
            no_sorted = sorted(no_people)
            lines.append(
                f"    - Clients with '{flag_lbl}' = No ({len(no_sorted)}): "
                + "; ".join(no_sorted[:40])
            )
        if mixed_people:
            mixed_sorted = sorted(mixed_people)
            lines.append(
                f"    - Clients with '{flag_lbl}' = Mixed Yes & No ({len(mixed_sorted)}): "
                + "; ".join(mixed_sorted[:40])
            )
        if blank_people:
            blank_sorted = sorted(blank_people)
            lines.append(
                f"    - Clients with '{flag_lbl}' = Blank/Unset ({len(blank_sorted)}): "
                + "; ".join(blank_sorted[:40])
            )
    if fin_hits > 0:
        parts: list[str] = []
        if charge_col:
            parts.append(f"Total Charges=₱{total_charge:,.2f}")
        if maifip_col:
            cov_note = f" ({(total_maifip / total_charge) * 100.0:.1f}% of charges)" if total_charge > 0 else ""
            parts.append(f"MAIFIP Covered=₱{total_maifip:,.2f}{cov_note}")
            if excluded_maifip_formula > 0.0:
                parts.append(
                    f"Unapproved ('No'/Blank) Formula Amount Excluded=₱{excluded_maifip_formula:,.2f}"
                )
        if disc_col and total_disc > 0:
            parts.append(f"Social Discounts=₱{total_disc:,.2f}")
        if net_col:
            parts.append(f"Net Payable/BCOS=₱{total_net:,.2f}")
        if charge_col and maifip_col:
            computed_bal = max(0.0, total_charge - total_maifip - total_disc)
            if net_col:
                delta = abs(computed_bal - total_net)
                recon_status = "Reconciled" if delta <= 1.0 else f"Variance=₱{delta:,.2f}"
                parts.append(f"MSWS–BCOS Check: {recon_status}")
            else:
                parts.append(f"Computed Remaining Balance=₱{computed_bal:,.2f}")
        lines.append("    - Financial Reconciliation: " + " | ".join(parts))
    return lines


def build_case_manager_decking_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_name: str | None,
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes DB #14 Case Manager caseload counts, intensity-weighted scores, and Gini equity index."""
    if not rows:
        return []
    cm_col = next((h for h in headers if h != primary_name and _CM_COL_RE.search(h)), None)
    if not cm_col:
        return []
    prog_col = next((h for h in headers if h not in {primary_name, cm_col} and _PROGRAM_COL_RE.search(h)), None)

    cm_clients: dict[str, set[str]] = defaultdict(set)
    cm_weighted: Counter[str] = Counter()
    cm_intensive: Counter[str] = Counter()

    for idx, row in enumerate(rows):
        cm_name = sanitize_cell_label(row.get(cm_col, ""), 48)
        if not adapters.non_empty(cm_name):
            continue
        raw_p = sanitize_cell_label(
            extract_canonical_person_name(row, headers, primary_name), 64
        )
        p_key = adapters.norm_name(raw_p) if adapters.non_empty(raw_p) else f"__row_{idx}"
        if p_key in cm_clients[cm_name]:
            continue
        cm_clients[cm_name].add(p_key)
        is_intensive = bool(prog_col and _INTENSIVE_PROG_RE.search(str(row.get(prog_col, ""))))
        cm_weighted[cm_name] += 2 if is_intensive else 1
        if is_intensive:
            cm_intensive[cm_name] += 1

    if not cm_clients:
        return []

    loads = [(cm, len(clients), float(cm_weighted[cm]), cm_intensive[cm]) for cm, clients in cm_clients.items()]
    loads.sort(key=lambda item: (-item[2], -item[1], item[0]))
    gini = gini_coefficient([item[2] for item in loads])
    med_w = median([item[2] for item in loads])
    equity_lbl = "Balanced" if gini < 0.15 else ("Moderate Imbalance" if gini < 0.30 else "High Workload Imbalance")

    top_str = ", ".join(
        f"{cm}={cnt} cases (wt={wt:.0f}" + (f", {intens} Res/Detox" if intens else "") + ")"
        for cm, cnt, wt, intens in loads[:10]
    )
    overloaded = [cm for cm, _c, wt, _i in loads if med_w > 0 and wt > med_w * 1.35]
    lightest = loads[-1][0] if len(loads) >= 2 else ""

    lines = [
        f"  [Case Managers Decking — Caseload Equity & Intensity Balance ({len(loads)} Case Managers, Gini={gini:.3f} — {equity_lbl})]:",
        f"    - Active Caseloads (Residential/MedDetox weighted 2x, OPD/ACP/ABIP 1x): {top_str}",
    ]
    if overloaded and lightest:
        lines.append(
            f"    - Decking Rebalance Alert: Overloaded (>1.35x median)={', '.join(overloaded[:4])} | Lightest Next-Decking Candidate={lightest}"
        )
    return lines


def build_form3_opd_acp_session_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes DB #5 Form 3 OPD/ACP/ABI session program mix, attendance rate, nature of entry, and ACP phases."""
    if not rows:
        return []
    prog_col = next((h for h in headers if h.strip().lower() == "program"), None)
    att_col = next((h for h in headers if _FORM3_ATTENDED_COL_RE.match(h)), None)
    entry_col = next((h for h in headers if _FORM3_ENTRY_COL_RE.search(h)), None)
    acp_phase_col = next((h for h in headers if _FORM3_ACP_PHASE_COL_RE.search(h)), None)

    prog_counts: Counter[str] = Counter()
    attended_cnt = 0
    absent_cnt = 0
    entry_counts: Counter[str] = Counter()
    acp_phases: Counter[str] = Counter()

    for row in rows:
        if prog_col and adapters.non_empty(pv := sanitize_cell_label(row.get(prog_col, ""), 32)):
            prog_counts[pv] += 1
        if att_col:
            av = sanitize_cell_label(row.get(att_col, ""), 32).lower()
            if _FORM3_ABSENT_RE.search(av):
                absent_cnt += 1
            elif "attend" in av or av in {"yes", "present"}:
                attended_cnt += 1
        if entry_col and adapters.non_empty(ev := sanitize_cell_label(row.get(entry_col, ""), 32)):
            entry_counts[ev] += 1
        if acp_phase_col and adapters.non_empty(ph := sanitize_cell_label(row.get(acp_phase_col, ""), 32)):
            acp_phases[ph] += 1

    if not (prog_counts or (attended_cnt + absent_cnt) > 0 or entry_counts or acp_phases):
        return []

    lines = ["  [Form 3 – Outpatient, Aftercare & ABI Session Attendance Analytics]:"]
    if prog_counts:
        tot_p = sum(prog_counts.values())
        p_str = ", ".join(f"{k}={v} ({(v / tot_p) * 100.0:.1f}%)" for k, v in prog_counts.most_common(6))
        lines.append(f"    - Program Session Mix ({tot_p} logs): {p_str}")
    tot_att = attended_cnt + absent_cnt
    if tot_att > 0:
        att_pct = (attended_cnt / float(tot_att)) * 100.0
        lo, hi = wilson_score_ci(attended_cnt, tot_att)
        ci_note = f" [95% session Wilson CI: {lo:.1f}%–{hi:.1f}%]" if tot_att < 30 else ""
        lines.append(
            f"    - Session Attendance Rate: {att_pct:.1f}% ({attended_cnt}/{tot_att} Attended, {absent_cnt} Did Not Attend{ci_note})"
        )
    if entry_counts:
        e_str = ", ".join(f"{k}={v}" for k, v in entry_counts.most_common(6))
        lines.append(f"    - Nature of Entry (Form 5 Navigation Link): {e_str}")
    if acp_phases:
        ph_str = ", ".join(f"{k}={v}" for k, v in sorted(acp_phases.items()))
        lines.append(f"    - Aftercare (ACP) Phase Progression: {ph_str}")
    return lines


def build_ccf_monitoring_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes DB #12 HIMS 3-stage CCF pipeline (Submission -> RFM Review -> Cabinet Locator), turnaround lags, and reviewer load."""
    if not rows:
        return []
    dis_col = next((h for h in headers if _CCF_DISCHARGE_DATE_RE.search(h)), None)
    fwd_col = next((h for h in headers if _CCF_FWD_HIMS_DATE_RE.search(h)), None)
    recv_col = next((h for h in headers if _CCF_HIMS_RECV_DATE_RE.search(h)), None)
    cert_col = next((h for h in headers if _CCF_HIMS_CERT_DATE_RE.search(h)), None)
    corr_col = next((h for h in headers if _CCF_CORRECTION_DATE_RE.search(h)), None)
    rev_col = next((h for h in headers if _CCF_REVIEWER_COL_RE.search(h)), None)
    cab_col = next((h for h in headers if _CCF_CABINET_LOC_RE.search(h) and not _CCF_ISO_COL_RE.search(h)), None)
    iso_col = next((h for h in headers if _CCF_ISO_COL_RE.search(h)), None)
    has_prog_block = "_Program_Block" in headers

    ccf_cols = [h for h in headers if "ccf" in h.lower() or "casefile" in h.lower()]
    sub_blocks: Counter[str] = Counter()
    rfm_tabs: Counter[str] = Counter()
    cab_blocks: Counter[str] = Counter()
    iso_counts: Counter[str] = Counter()
    reviewers: Counter[str] = Counter()
    ccf_prefixes: Counter[str] = Counter()
    cm_fwd_lags: list[int] = []
    hims_rev_lags: list[int] = []
    corr_loops = 0
    inverted_dates = 0

    for row in rows:
        dec_ccf = next(
            (dec for cc in ccf_cols if (dec := decode_ccf_number(str(row.get(cc, "")))) is not None),
            None,
        )
        person_nm = extract_canonical_person_name(row, headers)
        if dec_ccf is None and not adapters.non_empty(person_nm):
            continue
        if dec_ccf is not None:
            ccf_prefixes[dec_ccf.program] += 1

        tab_low = str(row.get("_Tab", "")).lower()
        blk = sanitize_cell_label(row.get("_Program_Block", ""), 40) if has_prog_block else ""
        if "submission" in tab_low:
            sub_blocks[blk or "Submitted"] += 1
        elif "rfm" in tab_low:
            rfm_tabs[sanitize_cell_label(row.get("_Tab", "RFM"), 24)] += 1
            if corr_col and adapters.non_empty(str(row.get(corr_col, ""))):
                corr_loops += 1
        elif "cabinet" in tab_low or (cab_col and adapters.non_empty(str(row.get(cab_col, "")))):
            cab_blocks[blk or "Filed"] += 1
            if iso_col and adapters.non_empty(iv := sanitize_cell_label(row.get(iso_col, ""), 12)):
                iso_counts[iv] += 1

        if dis_col and fwd_col:
            d_dt = adapters.parse_date(str(row.get(dis_col, "")))
            f_dt = adapters.parse_date(str(row.get(fwd_col, "")))
            if d_dt and f_dt:
                if f_dt >= d_dt:
                    cm_fwd_lags.append((f_dt - d_dt).days)
                else:
                    inverted_dates += 1
        if recv_col and cert_col:
            r_dt = adapters.parse_date(str(row.get(recv_col, "")))
            c_dt = adapters.parse_date(str(row.get(cert_col, "")))
            if r_dt and c_dt:
                if c_dt >= r_dt:
                    hims_rev_lags.append((c_dt - r_dt).days)
                else:
                    inverted_dates += 1
        if rev_col and adapters.non_empty(rv := sanitize_cell_label(row.get(rev_col, ""), 24)):
            reviewers[rv] += 1

    if not (sub_blocks or rfm_tabs or cab_blocks or cm_fwd_lags or hims_rev_lags or reviewers):
        return []

    lines = ["  [CCF Monitoring — 3-Stage HIMS Post-Discharge Casefile Pipeline (#12)]:"]
    stage_notes: list[str] = []
    if sub_blocks:
        stage_notes.append("Stage 1 Submission (" + ", ".join(f"{k}={v}" for k, v in sub_blocks.most_common(5)) + ")")
    if rfm_tabs:
        stage_notes.append("Stage 2 RFM Review (" + ", ".join(f"{k}={v}" for k, v in rfm_tabs.most_common(5)) + ")")
    if cab_blocks:
        iso_str = f"; ISO tags: {', '.join(f'{k}={v}' for k, v in iso_counts.most_common(4))}" if iso_counts else ""
        stage_notes.append("Stage 3 Cabinet Archive (" + ", ".join(f"{k}={v}" for k, v in cab_blocks.most_common(5)) + f"{iso_str})")
    if stage_notes:
        lines.append("    - Pipeline Stage Volumes: " + " -> ".join(stage_notes))
    if ccf_prefixes:
        lines.append(
            "    - Decoded CCF Prefix Distribution: "
            + ", ".join(f"{k}={v}" for k, v in ccf_prefixes.most_common(6))
        )
    if cm_fwd_lags:
        lines.append(
            f"    - CM Discharge-to-HIMS Forwarding Lag: avg={sum(cm_fwd_lags) / len(cm_fwd_lags):.1f}d, "
            f"median={median(cm_fwd_lags):.1f}d, max={max(cm_fwd_lags)}d ({len(cm_fwd_lags)} folders)"
        )
    if hims_rev_lags:
        tot_rfm = sum(rfm_tabs.values()) or len(hims_rev_lags)
        corr_note = f" | Returned for CM Correction={corr_loops}/{tot_rfm}" if corr_loops else ""
        lines.append(
            f"    - HIMS RFM Review-to-Certification Turnaround: avg={sum(hims_rev_lags) / len(hims_rev_lags):.1f}d, "
            f"median={median(hims_rev_lags):.1f}d, max={max(hims_rev_lags)}d ({len(hims_rev_lags)} certified{corr_note})"
        )
    if inverted_dates > 0:
        lines.append(
            f"    - CCF Date Chronology Alert: {inverted_dates} folder row(s) have Forwarded/Certified date earlier than Discharge/Received date"
        )
    if reviewers:
        lines.append("    - HIMS Reviewer Workload: " + ", ".join(f"{k}={v}" for k, v in reviewers.most_common(6)))
    return lines
