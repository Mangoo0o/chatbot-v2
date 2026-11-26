"""Cross-database Care Continuum funnel, Fellegi-Sunter multi-field entity resolution, and exact small-sample Cramér's V / Lift."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
import math
import re
from statistics import median
from typing import Any

from app.ml_stats_math import (
    chi2_survival_p_value,
    fisher_exact_two_sided_2x2,
    format_p_value,
)
from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label
from app.semantic_rag import (
    clinical_name_similarity,
    phonetic_name_skeleton,
    split_surname_given,
)
from app.trc_worksheet_graph import (
    decode_ccf_number,
    extract_canonical_person_name,
    resolve_split_name_columns,
)

_CCF_KEY_COL_RE = re.compile(
    r"\b(client\s*case\s*file|ccf)\b",
    re.IGNORECASE,
)

_DISCHARGE_COL_RE = re.compile(
    r"\b(discharge\s+date|date\s+(?:of\s+)?discharged?|graduation\s+date)\b",
    re.IGNORECASE,
)
_CCF_CERT_PRIMARY_RE = re.compile(
    r"\b(certification\s+of\s+completeness|hims\s+date\s+certified(?:\s+complete)?|date\s+certified(?:\s+complete)?)\b",
    re.IGNORECASE,
)
_CCF_SUBMISSION_FALLBACK_RE = re.compile(
    r"\b(ccf\s+submission|date\s+for?warded\s+to\s+hims|submitted\s+to\s+hims)\b",
    re.IGNORECASE,
)
_BIRTHDATE_COL_RE = re.compile(
    r"\b(birth\s*date|birthday|date\s+of\s+birth|\bdob\b)\b",
    re.IGNORECASE,
)
_SEX_COL_RE = re.compile(r"\b(sex|gender)\b", re.IGNORECASE)
_LOC_COL_RE = re.compile(r"\b(municipality|city|province|address)\b", re.IGNORECASE)
_MAX_FUZZY_ROSTER = 500


@dataclass(frozen=True, slots=True)
class EntityProfile:
    """Immutable clinical identity record for Fellegi-Sunter probabilistic record linkage."""

    display_name: str
    birthdate: date | None = None
    sex: str = ""
    location: str = ""


@dataclass(frozen=True, slots=True)
class CramersVResult:
    """Immutable Cramér's V association paired with exact Fisher / Chi-Square p-value."""

    v: float
    top_cell: str
    lift: float
    p_value: float
    test_method: str
    is_significant: bool
    small_sample: bool


def _sigmoid(x: float) -> float:
    clamped = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-clamped))


def _surname_bucket_key(disp_name: str) -> str:
    surname, _ = split_surname_given(disp_name)
    skel = phonetic_name_skeleton(surname)
    return skel[:3] if skel else ""


def fellegi_sunter_match_probability(
    prof_a: EntityProfile,
    prof_b: EntityProfile,
) -> float:
    """Computes Fellegi-Sunter log-odds posterior match probability with hard conflict vetoes on birthdate/sex."""
    name_sim = clinical_name_similarity(prof_a.display_name, prof_b.display_name)
    if name_sim <= 0.0:
        return 0.0

    # Hard veto: opposite biological sex prevents false merging of same-name individuals
    sex_a = prof_a.sex if prof_a.sex in {"Male", "Female"} else ""
    sex_b = prof_b.sex if prof_b.sex in {"Male", "Female"} else ""
    if sex_a and sex_b and sex_a != sex_b:
        return round(min(0.15, _sigmoid((name_sim - 0.85) * 8.0 - 4.5)), 4)

    # Hard veto: distinct birthdates (not transposed M/D or 1-day typo) prevent false merge even on exact name+city
    bday_bonus = 0.0
    if prof_a.birthdate is not None and prof_b.birthdate is not None:
        if prof_a.birthdate == prof_b.birthdate:
            bday_bonus = 5.0
        elif (
            prof_a.birthdate.year == prof_b.birthdate.year
            and prof_a.birthdate.month == prof_b.birthdate.day
            and prof_a.birthdate.day == prof_b.birthdate.month
        ):
            bday_bonus = 2.4
        elif (
            prof_a.birthdate.year == prof_b.birthdate.year
            and prof_a.birthdate.month == prof_b.birthdate.month
            and abs(prof_a.birthdate.day - prof_b.birthdate.day) <= 1
        ):
            bday_bonus = 1.6
        else:
            return round(min(0.18, _sigmoid((name_sim - 0.85) * 6.0 - 4.0)), 4)

    # Guard against weak names passing >=0.80 purely on common sex+location without birthdate confirmation
    if bday_bonus <= 0.0 and name_sim < 0.75:
        return round(min(0.74, name_sim), 4)

    log_odds = ((name_sim - 0.72) * 14.0) + bday_bonus
    if sex_a and sex_b:
        log_odds += 0.45

    loc_a = prof_a.location.strip().lower()
    loc_b = prof_b.location.strip().lower()
    if loc_a and loc_b:
        if loc_a == loc_b or loc_a in loc_b or loc_b in loc_a:
            log_odds += 0.85
        else:
            log_odds -= 0.55

    return round(_sigmoid(log_odds), 4)


def _merge_profile(existing: EntityProfile | None, incoming: EntityProfile) -> EntityProfile:
    if existing is None:
        return incoming
    return EntityProfile(
        display_name=existing.display_name,
        birthdate=existing.birthdate or incoming.birthdate,
        sex=existing.sex or incoming.sex,
        location=existing.location or incoming.location,
    )


def _build_phonetic_pool_index(
    pool_by_norm: dict[str, EntityProfile],
) -> dict[str, list[EntityProfile]]:
    buckets: dict[str, list[EntityProfile]] = defaultdict(list)
    for prof in pool_by_norm.values():
        key = _surname_bucket_key(prof.display_name)
        if key:
            buckets[key].append(prof)
    return buckets


def find_fuzzy_duplicate_clients(
    names_by_norm: dict[str, str],
    *,
    threshold: float = 0.80,
    max_pairs: int = 8,
    profiles_by_norm: dict[str, EntityProfile] | None = None,
) -> list[tuple[str, str, float]]:
    """Detects probable clerical spelling duplicates via phonetic surname buckets and Fellegi-Sunter linkage."""
    if len(names_by_norm) < 2 or len(names_by_norm) > _MAX_FUZZY_ROSTER:
        return []

    buckets: dict[str, list[tuple[str, EntityProfile]]] = defaultdict(list)
    for norm_n, disp_n in sorted(names_by_norm.items()):
        safe_disp = sanitize_cell_label(disp_n, 64)
        if profiles_by_norm is not None and norm_n in profiles_by_norm:
            raw_p = profiles_by_norm[norm_n]
            prof = EntityProfile(
                display_name=sanitize_cell_label(raw_p.display_name, 64),
                birthdate=raw_p.birthdate,
                sex=raw_p.sex,
                location=raw_p.location,
            )
        else:
            prof = EntityProfile(display_name=safe_disp)
        key = _surname_bucket_key(prof.display_name)
        if key:
            buckets[key].append((norm_n, prof))

    pairs: list[tuple[str, str, float]] = []
    for group in buckets.values():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            norm_a, prof_a = group[i]
            for j in range(i + 1, len(group)):
                norm_b, prof_b = group[j]
                if norm_a == norm_b:
                    continue
                has_aux = (
                    (prof_a.birthdate is not None and prof_b.birthdate is not None)
                    or (prof_a.sex in {"Male", "Female"} and prof_b.sex in {"Male", "Female"})
                    or (bool(prof_a.location) and bool(prof_b.location))
                )
                score = (
                    fellegi_sunter_match_probability(prof_a, prof_b)
                    if has_aux
                    else clinical_name_similarity(prof_a.display_name, prof_b.display_name)
                )
                if score >= threshold:
                    pairs.append((prof_a.display_name, prof_b.display_name, score))

    pairs.sort(key=lambda item: (-item[2], item[0], item[1]))
    return pairs[:max_pairs]


def _matches_exact_or_bucketed_fuzzy(
    target_norm: str,
    target_prof: EntityProfile,
    pool_by_norm: dict[str, EntityProfile],
    pool_buckets: dict[str, list[EntityProfile]],
) -> bool:
    if target_norm in pool_by_norm:
        cand = pool_by_norm[target_norm]
        has_conflict_fields = (
            (target_prof.birthdate is not None and cand.birthdate is not None)
            or (target_prof.sex in {"Male", "Female"} and cand.sex in {"Male", "Female"})
        )
        if not has_conflict_fields or fellegi_sunter_match_probability(target_prof, cand) >= 0.50:
            return True
    key = _surname_bucket_key(target_prof.display_name)
    candidates = pool_buckets.get(key, ())
    for cand_prof in candidates:
        has_aux = (
            (target_prof.birthdate is not None and cand_prof.birthdate is not None)
            or (target_prof.sex in {"Male", "Female"} and cand_prof.sex in {"Male", "Female"})
            or (bool(target_prof.location) and bool(cand_prof.location))
        )
        score = (
            fellegi_sunter_match_probability(target_prof, cand_prof)
            if has_aux
            else clinical_name_similarity(target_prof.display_name, cand_prof.display_name)
        )
        if score >= 0.80:
            return True
    return False


def _collect_database_rosters_and_ccf_lags(
    safe_workbooks: Sequence[dict[str, Any]],
    adapters: SheetAnalyticsAdapters,
) -> tuple[dict[int, dict[str, EntityProfile]], dict[str, EntityProfile], list[int]]:
    db_rosters: dict[int, dict[str, EntityProfile]] = defaultdict(dict)
    global_roster: dict[str, EntityProfile] = {}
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
        split_cols = resolve_split_name_columns(headers)
        has_person_name = bool(p_name or split_cols is not None)
        skip_name_cols = {p_name} | ({c for c in split_cols if c} if split_cols else set())
        bday_col = next((h for h in headers if h not in skip_name_cols and _BIRTHDATE_COL_RE.search(h)), None)
        sex_col = next((h for h in headers if h not in skip_name_cols and _SEX_COL_RE.search(h)), None)
        loc_col = next((h for h in headers if h not in skip_name_cols and _LOC_COL_RE.search(h)), None)

        if has_person_name:
            for r in rows:
                if adapters.is_summary_row(r, headers):
                    continue
                raw_n = sanitize_cell_label(
                    extract_canonical_person_name(r, headers, p_name), 64
                )
                if not adapters.non_empty(raw_n):
                    continue
                norm_n = adapters.norm_name(raw_n)
                bday = adapters.parse_date(str(r.get(bday_col, ""))) if bday_col else None
                sex_v = adapters.norm_sex(str(r.get(sex_col, ""))) if sex_col else ""
                if sex_v not in {"Male", "Female"}:
                    sex_v = ""
                loc_v = sanitize_cell_label(r.get(loc_col, ""), 40) if loc_col else ""
                if not adapters.non_empty(loc_v):
                    loc_v = ""
                incoming = EntityProfile(
                    display_name=raw_n,
                    birthdate=bday,
                    sex=sex_v,
                    location=loc_v,
                )
                global_roster[norm_n] = _merge_profile(global_roster.get(norm_n), incoming)
                if spec is not None:
                    db_rosters[spec.db_number][norm_n] = _merge_profile(
                        db_rosters[spec.db_number].get(norm_n), incoming
                    )

        if spec is not None and spec.db_number == 12:
            ccf_lags.extend(_extract_ccf_turnaround_lags(rows, headers, adapters))
    return db_rosters, global_roster, ccf_lags


def _extract_ccf_turnaround_lags(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    adapters: SheetAnalyticsAdapters,
) -> list[int]:
    """Computes post-graduation CCF turnaround days, joining Discharge and Certification dates across tabs by CCF key."""
    dis_cols = [h for h in headers if _DISCHARGE_COL_RE.search(h)]
    cert_cols = [h for h in headers if _CCF_CERT_PRIMARY_RE.search(h)]
    sub_cols = [h for h in headers if _CCF_SUBMISSION_FALLBACK_RE.search(h)]
    ccf_cols = [h for h in headers if _CCF_KEY_COL_RE.search(h)]
    if not dis_cols or (not cert_cols and not sub_cols):
        return []

    dis_by_ccf: dict[str, date] = {}
    cert_by_ccf: dict[str, date] = {}
    sub_by_ccf: dict[str, date] = {}
    unkeyed_lags: list[int] = []

    for r in rows:
        if adapters.is_summary_row(r, headers):
            continue
        d_dt = next((dt for dc in dis_cols if (dt := adapters.parse_date(str(r.get(dc, ""))))), None)
        c_dt = next((dt for cc in cert_cols if (dt := adapters.parse_date(str(r.get(cc, ""))))), None)
        s_dt = next((dt for sc in sub_cols if (dt := adapters.parse_date(str(r.get(sc, ""))))), None)
        ccf_key = next(
            (dec.raw_ccf for kc in ccf_cols if (dec := decode_ccf_number(str(r.get(kc, "")))) is not None),
            "",
        )
        if ccf_key:
            if d_dt is not None:
                dis_by_ccf.setdefault(ccf_key, d_dt)
            if c_dt is not None:
                cert_by_ccf[ccf_key] = c_dt
            if s_dt is not None:
                sub_by_ccf.setdefault(ccf_key, s_dt)
        else:
            target_dt = c_dt or (s_dt if not cert_cols else None)
            if d_dt is not None and target_dt is not None and target_dt >= d_dt:
                unkeyed_lags.append((target_dt - d_dt).days)

    target_by_ccf = cert_by_ccf if cert_by_ccf else sub_by_ccf
    keyed_lags = [
        (end_dt - dis_by_ccf[k]).days
        for k, end_dt in target_by_ccf.items()
        if k in dis_by_ccf and end_dt >= dis_by_ccf[k]
    ]
    return [*keyed_lags, *unkeyed_lags]


def _reconcile_active_roster(
    db_rosters: dict[int, dict[str, EntityProfile]],
) -> list[str]:
    active_roster: dict[str, EntityProfile] = {}
    for db_n in (5, 6):
        for norm, prof in db_rosters.get(db_n, {}).items():
            active_roster[norm] = _merge_profile(active_roster.get(norm), prof)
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
            prof.display_name
            for norm, prof in active_roster.items()
            if not _matches_exact_or_bucketed_fuzzy(norm, prof, pool, buckets)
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
    """Computes 14-database Care Continuum funnel, Fellegi-Sunter reconciliation gaps, and CCF turnaround days."""
    if not safe_workbooks:
        return []
    db_rosters, global_roster, ccf_lags = _collect_database_rosters_and_ccf_lags(
        safe_workbooks, adapters
    )
    out: list[str] = []

    fuzzy_dups = find_fuzzy_duplicate_clients(
        {k: v.display_name for k, v in global_roster.items()},
        profiles_by_norm=global_roster,
    )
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


def compute_cramers_v_with_significance(
    pairs: Sequence[tuple[str, str]],
) -> CramersVResult | None:
    """Computes Cramér's V, peak contingency Lift, and exact Fisher's 2x2 / Chi-Square significance."""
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

    r_keys = sorted(row_totals)
    c_keys = sorted(col_totals)
    r_dim, c_dim = len(r_keys), len(c_keys)
    if r_dim < 2 or c_dim < 2 or r_dim > 10 or c_dim > 10:
        return None

    chi2 = 0.0
    low_expected_cells = 0
    best_lift = 1.0
    best_cell = ""
    for r_val in r_keys:
        r_cnt = row_totals[r_val]
        for c_val in c_keys:
            c_cnt = col_totals[c_val]
            expected = (r_cnt * c_cnt) / float(n)
            if expected <= 1e-9:
                continue
            if expected < 5.0:
                low_expected_cells += 1
            obs = float(joint.get((r_val, c_val), 0))
            chi2 += ((obs - expected) ** 2) / expected
            if obs >= 2.0 and (obs / expected) > best_lift:
                best_lift = obs / expected
                best_cell = f"{r_val} -> {c_val}"

    denom = n * min(r_dim - 1, c_dim - 1)
    if denom <= 0:
        return None

    v_val = round(min(1.0, math.sqrt(chi2 / float(denom))), 3)
    small_sample = (low_expected_cells / float(r_dim * c_dim)) > 0.20

    if r_dim == 2 and c_dim == 2:
        a = joint.get((r_keys[0], c_keys[0]), 0)
        b = joint.get((r_keys[0], c_keys[1]), 0)
        c = joint.get((r_keys[1], c_keys[0]), 0)
        d = joint.get((r_keys[1], c_keys[1]), 0)
        p_val = fisher_exact_two_sided_2x2(a, b, c, d)
        method = "Fisher's exact"
    else:
        df = (r_dim - 1) * (c_dim - 1)
        p_val = chi2_survival_p_value(chi2, df)
        method = "Chi2"

    return CramersVResult(
        v=v_val,
        top_cell=best_cell,
        lift=round(best_lift, 2),
        p_value=round(p_val, 5),
        test_method=method,
        is_significant=(p_val < 0.05),
        small_sample=small_sample,
    )


def compute_cramers_v_and_top_lift(
    pairs: Sequence[tuple[str, str]],
) -> tuple[float, str, float] | None:
    """Computes Cramér's V in [0, 1] and the highest positive Contingency Lift cell (min N=6)."""
    res = compute_cramers_v_with_significance(pairs)
    if res is None:
        return None
    return res.v, res.top_cell, res.lift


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
            res = compute_cramers_v_with_significance(pairs)
            if res is None or res.v < 0.18:
                continue
            # Suppress noisy small-sample associations that are clearly non-significant
            if not res.is_significant and res.v < 0.35 and res.p_value >= 0.10:
                continue
            strength = "Strong" if res.v >= 0.45 else ("Moderate" if res.v >= 0.28 else "Weak-Mod")
            sig_note = f", {format_p_value(res.p_value)} {res.test_method}"
            if not res.is_significant:
                sig_note += " [NS]"
            elif res.small_sample:
                sig_note += " [small-n]"
            lift_note = f", peak lift {res.top_cell} ({res.lift:.2f}x)" if res.top_cell else ""
            associations.append(
                (
                    res.v if res.is_significant else res.v * 0.6,
                    f"{adapters.compact_label(col_a, 20)} x {adapters.compact_label(col_b, 20)}: "
                    f"Cramer's V={res.v:.2f} ({strength}{sig_note}{lift_note})",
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
    """Computes exact-significance Cramér's V associations and OPCR service co-occurrence (Jaccard & Lift)."""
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
