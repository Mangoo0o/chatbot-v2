"""Cross-database Care Continuum funnel, HIMS/PCSU reconciliation, fuzzy entity resolution, and Cramér's V / Lift."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from statistics import median
from typing import Any, Sequence

from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label
from app.semantic_rag import (
    clinical_name_similarity,
    phonetic_name_skeleton,
    split_surname_given,
)

_DISCHARGE_COL_RE = re.compile(
    r"\b(discharge\s+date|date\s+discharged|graduation\s+date)\b",
    re.IGNORECASE,
)
_CCF_CERT_COL_RE = re.compile(
    r"\b(certification\s+of\s+completeness|ccf\s+submission|date\s+certified|submitted\s+to\s+hims)\b",
    re.IGNORECASE,
)
_MAX_FUZZY_ROSTER = 500


def _surname_bucket_key(disp_name: str) -> str:
    surname, _ = split_surname_given(disp_name)
    skel = phonetic_name_skeleton(surname)
    return skel[:3] if skel else ""


def _build_phonetic_pool_index(pool_by_norm: dict[str, str]) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = defaultdict(list)
    for disp in pool_by_norm.values():
        key = _surname_bucket_key(disp)
        if key:
            buckets[key].append(disp)
    return buckets


def find_fuzzy_duplicate_clients(
    names_by_norm: dict[str, str],
    *,
    threshold: float = 0.80,
    max_pairs: int = 8,
) -> list[tuple[str, str, float]]:
    """Detects probable clerical spelling duplicates via phonetic surname buckets in O(N*k) time."""
    if len(names_by_norm) < 2 or len(names_by_norm) > _MAX_FUZZY_ROSTER:
        return []

    buckets: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for norm_n, disp_n in sorted(names_by_norm.items()):
        safe_disp = sanitize_cell_label(disp_n, 64)
        key = _surname_bucket_key(safe_disp)
        if key:
            buckets[key].append((norm_n, safe_disp))

    pairs: list[tuple[str, str, float]] = []
    for group in buckets.values():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            norm_a, disp_a = group[i]
            for j in range(i + 1, len(group)):
                norm_b, disp_b = group[j]
                if norm_a != norm_b:
                    sim = clinical_name_similarity(disp_a, disp_b)
                    if sim >= threshold:
                        pairs.append((disp_a, disp_b, sim))

    pairs.sort(key=lambda item: (-item[2], item[0], item[1]))
    return pairs[:max_pairs]


def _matches_exact_or_bucketed_fuzzy(
    target_norm: str,
    target_disp: str,
    pool_by_norm: dict[str, str],
    pool_buckets: dict[str, list[str]],
) -> bool:
    if target_norm in pool_by_norm:
        return True
    key = _surname_bucket_key(target_disp)
    candidates = pool_buckets.get(key, ())
    return any(
        clinical_name_similarity(target_disp, cand_disp) >= 0.82
        for cand_disp in candidates[:40]
    )


def _collect_database_rosters_and_ccf_lags(
    safe_workbooks: Sequence[dict[str, Any]],
    adapters: SheetAnalyticsAdapters,
) -> tuple[dict[int, dict[str, str]], dict[str, str], list[int]]:
    db_rosters: dict[int, dict[str, str]] = defaultdict(dict)
    global_roster: dict[str, str] = {}
    ccf_lags: list[int] = []

    for wb in safe_workbooks:
        title = str(wb.get("workbookTitle", "Untitled"))
        mention = str(wb.get("mentionKey", "Sheet"))
        headers: list[str] = list(wb.get("headers") or [])
        tabs: list[str] = list(wb.get("tabNames") or [])
        rows: list[dict[str, str]] = list(wb.get("rows") or [])

        spec = adapters.match_db(title, mention, headers, tabs)
        name_cols = adapters.find_name_cols(headers)
        p_name = name_cols[0] if name_cols else None

        if p_name:
            for r in rows:
                if adapters.is_summary_row(r, headers):
                    continue
                raw_n = sanitize_cell_label(r.get(p_name, ""), 64)
                if not adapters.non_empty(raw_n):
                    continue
                norm_n = adapters.norm_name(raw_n)
                global_roster.setdefault(norm_n, raw_n)
                if spec is not None:
                    db_rosters[spec.db_number].setdefault(norm_n, raw_n)

        if spec is not None and spec.db_number == 12:
            dis_col = next((h for h in headers if _DISCHARGE_COL_RE.search(h)), None)
            cert_col = next((h for h in headers if _CCF_CERT_COL_RE.search(h)), None)
            if dis_col and cert_col:
                ccf_lags.extend(
                    (c_dt - d_dt).days
                    for r in rows
                    if not adapters.is_summary_row(r, headers)
                    and (d_dt := adapters.parse_date(str(r.get(dis_col, ""))))
                    and (c_dt := adapters.parse_date(str(r.get(cert_col, ""))))
                    and c_dt >= d_dt
                )
    return db_rosters, global_roster, ccf_lags


def _reconcile_active_roster(
    db_rosters: dict[int, dict[str, str]],
) -> list[str]:
    active_roster: dict[str, str] = {}
    for db_n in (5, 6):
        active_roster.update(db_rosters.get(db_n, {}))
    if not active_roster or len(active_roster) > _MAX_FUZZY_ROSTER:
        return []

    lines: list[str] = []
    for target_db, target_label in (
        (1, "PWUDs Dashboard (#1)"),
        (14, "Case Managers Decking (#14)"),
        (11, "Yakap Enlistment List (#11)"),
    ):
        if target_db not in db_rosters:
            continue
        pool = db_rosters[target_db]
        buckets = _build_phonetic_pool_index(pool)
        unmatched = [
            disp
            for norm, disp in active_roster.items()
            if not _matches_exact_or_bucketed_fuzzy(norm, disp, pool, buckets)
        ]
        if unmatched:
            lines.append(
                f"  Reconciliation Gap vs {target_label}: {len(unmatched)} active service "
                f"person(s) missing ({', '.join(unmatched[:6])})"
            )
        else:
            lines.append(
                f"  Reconciliation Check vs {target_label}: 100% of active Form 3/4 roster matched"
            )
    return lines


def build_continuum_funnel_and_reconciliation_lines(
    safe_workbooks: Sequence[dict[str, Any]],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes 14-database Care Continuum stage funnel, bucket-indexed reconciliation gaps, and CCF lag days."""
    if not safe_workbooks:
        return []
    db_rosters, global_roster, ccf_lags = _collect_database_rosters_and_ccf_lags(
        safe_workbooks, adapters
    )
    out: list[str] = []

    fuzzy_dups = find_fuzzy_duplicate_clients(global_roster)
    if fuzzy_dups:
        dup_str = "; ".join(
            f"'{a}' <-> '{b}' ({sim * 100:.0f}% match)" for a, b, sim in fuzzy_dups
        )
        out.append(
            f"  Fuzzy Entity Resolution (Probable Spelling Variants={len(fuzzy_dups)}): {dup_str}"
        )

    if len(db_rosters) >= 2:
        stage_defs = (
            ("Stage 1 Pre-TRC (SubCART / Form 5 Nav)", (2, 7)),
            ("Stage 2 Registration & ER (PWUDs Dashboard / Form 1)", (1, 3)),
            ("Stage 3 Active Services (Form 2 / Form 3 / Form 4 / Form 6)", (4, 5, 6, 8)),
            ("Stage 4 Post-Graduation CCF Monitoring (#12)", (12,)),
        )
        stage_parts = [
            f"{s_label}: {len(u_set)} unique"
            for s_label, db_nums in stage_defs
            if (u_set := set().union(*(db_rosters[n].keys() for n in db_nums if n in db_rosters)))
        ]
        if len(stage_parts) >= 2:
            out.append("  TRC Care Continuum Funnel: " + " -> ".join(stage_parts))
        out.extend(_reconcile_active_roster(db_rosters))

    if ccf_lags:
        out.append(
            f"  CCF Post-Graduation Turnaround (#12): avg={sum(ccf_lags) / len(ccf_lags):.1f}d, "
            f"median={median(ccf_lags):.1f}d, max={max(ccf_lags)}d across {len(ccf_lags)} certified folder(s)"
        )
    return out


def compute_cramers_v_and_top_lift(
    pairs: Sequence[tuple[str, str]],
) -> tuple[float, str, float] | None:
    """Computes Cramér's V in [0, 1] and the highest positive Contingency Lift cell (min N=6)."""
    n = len(pairs)
    if n < 6:
        return None
    row_totals: Counter[str] = Counter()
    col_totals: Counter[str] = Counter()
    joint: Counter[tuple[str, str]] = Counter()
    for r_val, c_val in pairs:
        row_totals[r_val] += 1
        col_totals[c_val] += 1
        joint[(r_val, c_val)] += 1

    r_dim, c_dim = len(row_totals), len(col_totals)
    if r_dim < 2 or c_dim < 2 or r_dim > 10 or c_dim > 10:
        return None

    chi2 = 0.0
    best_lift = 1.0
    best_cell = ""
    for r_val, r_cnt in row_totals.items():
        for c_val, c_cnt in col_totals.items():
            expected = (r_cnt * c_cnt) / float(n)
            if expected <= 1e-9:
                continue
            obs = float(joint.get((r_val, c_val), 0))
            chi2 += ((obs - expected) ** 2) / expected
            if obs >= 2.0 and (obs / expected) > best_lift:
                best_lift = obs / expected
                best_cell = f"{r_val} -> {c_val}"

    denom = n * min(r_dim - 1, c_dim - 1)
    if denom <= 0:
        return None
    return round(min(1.0, math.sqrt(chi2 / float(denom))), 3), best_cell, round(best_lift, 2)


def _compute_categorical_associations(
    rows: Sequence[dict[str, str]],
    cat_cols: Sequence[str],
    sex_col: str | None,
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    associations: list[tuple[float, str]] = []
    for i in range(len(cat_cols)):
        for j in range(i + 1, len(cat_cols)):
            col_a, col_b = cat_cols[i], cat_cols[j]
            pairs: list[tuple[str, str]] = []
            for r in rows:
                va = sanitize_cell_label(r.get(col_a, ""), 36)
                vb = sanitize_cell_label(r.get(col_b, ""), 36)
                if not adapters.non_empty(va) or not adapters.non_empty(vb):
                    continue
                va = adapters.norm_sex(va) if col_a == sex_col else va
                vb = adapters.norm_sex(vb) if col_b == sex_col else vb
                pairs.append((va, vb))
            res = compute_cramers_v_and_top_lift(pairs)
            if res is not None and res[0] >= 0.18:
                v_val, top_cell, lift = res
                strength = "Strong" if v_val >= 0.45 else ("Moderate" if v_val >= 0.28 else "Weak-Mod")
                note = f", peak lift {top_cell} ({lift:.2f}x)" if top_cell else ""
                associations.append(
                    (
                        v_val,
                        f"{adapters.compact_label(col_a, 20)} x {adapters.compact_label(col_b, 20)}: Cramer's V={v_val:.2f} ({strength}{note})",
                    )
                )
    associations.sort(key=lambda item: -item[0])
    return [desc for _, desc in associations[:4]]


def _compute_service_cooccurrence_pairs(
    rows: Sequence[dict[str, str]],
    service_cols: Sequence[str],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    active_sets = [
        (adapters.compact_label(col, 24), idx_set)
        for col in service_cols
        if 2
        <= len(
            idx_set := {
                idx for idx, r in enumerate(rows) if adapters.non_empty(str(r.get(col, "")))
            }
        )
        < len(rows)
    ]
    n_rows = float(len(rows))
    co_pairs: list[tuple[float, str]] = []
    for i in range(len(active_sets)):
        name_a, set_a = active_sets[i]
        for j in range(i + 1, len(active_sets)):
            name_b, set_b = active_sets[j]
            inter = len(set_a & set_b)
            if inter < 2:
                continue
            jaccard = inter / float(len(set_a | set_b))
            lift = (inter / n_rows) / ((len(set_a) / n_rows) * (len(set_b) / n_rows))
            if jaccard >= 0.35 or lift >= 1.25:
                co_pairs.append(
                    (
                        jaccard * lift,
                        f"{name_a} + {name_b} (co-occur={inter} rows, Jaccard={jaccard:.2f}, Lift={lift:.2f}x)",
                    )
                )
    co_pairs.sort(key=lambda item: -item[0])
    return [desc for _, desc in co_pairs[:4]]


def build_multivariate_driver_and_cooccurrence_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    schema_cols: tuple[str | None, str | None, Sequence[str]],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes Cramér's V categorical associations and OPCR service pairwise co-occurrence (Jaccard & Lift)."""
    if len(rows) < 6:
        return []
    sex_col, primary_name, date_cols = schema_cols
    skip_base = {"_Tab", primary_name, *date_cols}
    cat_cols = [
        h
        for h in headers
        if h not in skip_base
        and (h == sex_col or any(k in h.lower() for k in adapters.cat_hints))
    ][:5]
    service_cols = [
        h
        for h in headers
        if h not in skip_base
        and h != sex_col
        and not adapters.is_helper_col(h)
        and not any(k in h.lower() for k in adapters.cat_hints)
        and "age" not in h.lower()
        and "stay" not in h.lower()
    ][:12]

    assoc_list = _compute_categorical_associations(rows, cat_cols, sex_col, adapters)
    co_list = _compute_service_cooccurrence_pairs(rows, service_cols, adapters)
    if not assoc_list and not co_list:
        return []

    out = ["  [ML Multivariate Statistical Drivers & Service Co-Occurrence]:"]
    if assoc_list:
        out.append("    - Categorical Associations: " + " | ".join(assoc_list))
    if co_list:
        out.append("    - Top Service Co-Occurrence Pairs: " + " | ".join(co_list))
    return out
