"""Safe RBAC-filtered Python analytics tool for Gemini function calling, 0-token follow-up chips, and Daily Clinical Pulse."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
import re
import statistics
from typing import Any

from google.genai import types

from app.ml_feedback_service import ml_feedback_service
from app.ml_types import sanitize_cell_label
from app.security_guard import (
    K_ANONYMITY_THRESHOLD,
    format_k_safe_count,
    is_small_cell_suppressed,
    is_tagalog_query,
)
from app.sheet_analytics import (
    PreparedWorkbook,
    _collect_scope_clients,
    _filter_rows_by_time,
    _normalize_sex,
    compact_header_label,
    extract_query_time_filter,
    has_person_identity_for_rows,
    is_non_empty_entry,
    match_institutional_database,
    resolve_split_name_columns,
)
from app.sheets_service import SheetService, UserSheetAccessPolicy
from app.spell_normalizer import damerau_levenshtein

_AUTHORIZED_RESIDENTIAL_BEDS = 106
_NUM_PARSE_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _parse_numeric_value(raw: str) -> float | None:
    s = (raw or "").strip().replace("₱", "").replace("PHP", "").replace("php", "")
    if not s:
        return None
    m = _NUM_PARSE_RE.search(s)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None
_EXPIRY_COL_RE = re.compile(r"\b(?:expir|exp\s*date|expiration|valid\s*until)\b", re.IGNORECASE)
_STOCK_COL_RE = re.compile(r"\b(?:stock|balance|qty|quantity|remaining|on\s*hand)\b", re.IGNORECASE)
_ITEM_COL_RE = re.compile(r"\b(?:medicine|drug|item|generic|brand|product|name)\b", re.IGNORECASE)
_DATE_PARSE_RE = re.compile(r"\b(20\d{2})[-/](\d{1,2})(?:[-/](\d{1,2}))?\b")
_MDY_PARSE_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2})\b")


def _resolve_column_name(headers: Sequence[str], requested: str) -> str | None:
    """Fuzzily matches a requested column name to an actual permitted workbook header."""
    target = (requested or "").strip().lower()
    if not target:
        return None
    for h in headers:
        if h.strip().lower() == target:
            return h
    for h in headers:
        if target in h.strip().lower():
            return h
    target_tokens = [t for t in re.split(r"[^a-z0-9]+", target) if len(t) >= 2]
    if not target_tokens:
        return None
    best_h: str | None = None
    best_hits = 0
    for h in headers:
        h_low = h.strip().lower()
        hits = sum(1 for tok in target_tokens if tok in h_low)
        if hits > best_hits:
            best_hits = hits
            best_h = h
    if best_hits > 0:
        return best_h
    # Fuzzy column name fallback (e.g., 'Provice' -> 'Province', 'Phse' -> 'Phase')
    if len(target) >= 4:
        budget = 1 if len(target) <= 6 else 2
        best_fuzzy: str | None = None
        best_dist = budget + 1
        for h in headers:
            h_low = h.strip().lower()
            h_words = [w for w in re.split(r"[^a-z0-9]+", h_low) if len(w) >= 4]
            candidates = [h_low, *h_words]
            for cand in candidates:
                d = damerau_levenshtein(target, cand, max_dist=budget)
                if d < best_dist:
                    best_dist = d
                    best_fuzzy = h
        if best_fuzzy is not None:
            return best_fuzzy
    return None


def _row_matches_filter(
    row: dict[str, Any],
    col: str,
    expected: str,
    *,
    is_sex_col: bool,
    schema: Any | None = None,
) -> bool:
    raw_val = str(row.get(col) or "").strip()
    if schema is not None:
        split_cols = resolve_split_name_columns(schema.headers)
        if split_cols is not None and (
            col == schema.primary_name or col in split_cols
        ):
            combined_name = schema.extract_person_name(row, max_len=120).strip()
            if combined_name:
                raw_val = combined_name
    if not raw_val:
        return False
    exp_clean = expected.strip().lower()
    if is_sex_col:
        norm_row = _normalize_sex(raw_val).lower()
        norm_exp = _normalize_sex(expected).lower()
        if norm_exp in {"male", "female"}:
            return norm_row == norm_exp
    val_low = raw_val.lower()
    if val_low == exp_clean or exp_clean in val_low:
        return True
    # Token-order-insensitive match (e.g., "Lucky Joseph Subala" matches "Subala, Lucky Joseph Hernandez")
    exp_tokens = [t for t in re.findall(r"[a-zÀ-ÿ0-9]{2,}", exp_clean) if t]
    if len(exp_tokens) >= 2:
        val_tokens = set(re.findall(r"[a-zÀ-ÿ0-9]{2,}", val_low))
        if all(t in val_tokens or (len(t) >= 4 and t in val_low) for t in exp_tokens):
            return True
    if len(exp_clean) >= 5 and len(val_low) >= 5:
        budget = 1 if len(exp_clean) <= 7 else 2
        if damerau_levenshtein(exp_clean, val_low, max_dist=budget) <= budget:
            return True
    return False


def _summarize_rows(
    rows: Sequence[dict[str, Any]],
    prep: PreparedWorkbook,
    *,
    group_by: str = "",
    numeric_column: str = "",
    enforce_k: bool = False,
) -> dict[str, Any]:
    schema = prep.schema
    has_name = has_person_identity_for_rows(rows, schema)
    unique_count = (
        len(_collect_scope_clients(list(rows), schema.primary_name, schema.headers))
        if (has_name and rows)
        else 0
    )
    row_cnt = len(rows)
    out: dict[str, Any] = {
        "row_count": (
            format_k_safe_count(row_cnt, enforce_k=True)
            if is_small_cell_suppressed(row_cnt, enforce_k=enforce_k)
            else row_cnt
        ),
        "unique_person_count": (
            format_k_safe_count(unique_count, enforce_k=True)
            if is_small_cell_suppressed(unique_count, enforce_k=enforce_k)
            else unique_count
        ),
    }
    if schema.sex_col and rows:
        sex_counts = Counter(
            _normalize_sex(str(r.get(schema.sex_col, "")))
            for r in rows
            if is_non_empty_entry(str(r.get(schema.sex_col, "")))
        )
        out["sex_breakdown"] = {
            k: (
                format_k_safe_count(int(v), enforce_k=True)
                if is_small_cell_suppressed(int(v), enforce_k=enforce_k)
                else int(v)
            )
            for k, v in sex_counts.items()
            if k in {"Male", "Female"}
        }

    if group_by:
        resolved_gb = _resolve_column_name(schema.headers, group_by)
        if resolved_gb:
            freq: Counter[str] = Counter()
            for r in rows:
                val = sanitize_cell_label(r.get(resolved_gb, ""), 48)
                if is_non_empty_entry(val):
                    freq[val] += 1
            out["group_by_column"] = compact_header_label(resolved_gb, 40)
            out["group_counts"] = [
                {
                    "label": k,
                    "count": (
                        format_k_safe_count(int(v), enforce_k=True)
                        if is_small_cell_suppressed(int(v), enforce_k=enforce_k)
                        else int(v)
                    ),
                }
                for k, v in freq.most_common(15)
            ]

    if numeric_column:
        resolved_num = _resolve_column_name(schema.headers, numeric_column)
        if resolved_num:
            vals: list[float] = []
            for r in rows:
                parsed = _parse_numeric_value(str(r.get(resolved_num, "")))
                if parsed is not None:
                    vals.append(parsed)
            if vals:
                out["numeric_column"] = compact_header_label(resolved_num, 40)
                if is_small_cell_suppressed(len(vals), enforce_k=enforce_k):
                    out["numeric_stats"] = {
                        "count": format_k_safe_count(len(vals), enforce_k=True),
                        "note": f"Numeric statistics suppressed for cohorts smaller than {K_ANONYMITY_THRESHOLD}.",
                    }
                else:
                    out["numeric_stats"] = {
                        "count": len(vals),
                        "sum": round(sum(vals), 2),
                        "average": round(statistics.fmean(vals), 2),
                        "median": round(statistics.median(vals), 2),
                        "min": round(min(vals), 2),
                        "max": round(max(vals), 2),
                    }
    return out


def run_filtered_sheet_query(
    *,
    svc: SheetService,
    role: str,
    workbook_key: str,
    filters: dict[str, str] | None = None,
    time_filter: str = "",
    group_by: str = "",
    numeric_column: str = "",
    compare_period_a: str = "",
    compare_period_b: str = "",
    access_policy: UserSheetAccessPolicy | None = None,
) -> dict[str, Any]:
    """Executes an RBAC-safe, read-only multi-filter & comparison query strictly over permitted PreparedWorkbooks."""
    safe_wbs, prepared_wbs, _ = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    if not safe_wbs:
        return {"error": "No workbooks permitted for this user role."}

    target_norm = (workbook_key or "").strip().lstrip("@").lower()
    matched_pair: tuple[dict[str, Any], PreparedWorkbook] | None = None
    for wb, prep in zip(safe_wbs, prepared_wbs):
        mk = str(wb.get("mentionKey", "")).strip().lower()
        title = str(wb.get("workbookTitle", "")).strip().lower()
        if not target_norm or mk == target_norm or title == target_norm or target_norm in title or target_norm in mk:
            matched_pair = (wb, prep)
            break

    if matched_pair is None:
        return {
            "error": "Requested workbook is not accessible or not connected for this role.",
            "available_workbooks": [str(wb.get("mentionKey", "")) for wb in safe_wbs],
        }

    wb, prep = matched_pair
    schema = prep.schema
    rows = list(prep.active_rows)

    if wb.get("_namesOnly"):
        has_non_name_request = bool(
            (isinstance(filters, dict) and filters)
            or time_filter.strip()
            or group_by.strip()
            or numeric_column.strip()
            or compare_period_a.strip()
            or compare_period_b.strip()
        )
        uniq = len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
        return {
            "workbook": sanitize_cell_label(wb.get("workbookTitle", "Workbook"), 64),
            "mention_key": str(wb.get("mentionKey", "")),
            "access_mode": "names_only",
            "row_count": len(rows),
            "unique_person_count": uniq,
            "privacy_note": (
                "Your account has Names-Only (roster) access on this sheet. Demographic, date, "
                "status, and numeric columns are restricted and cannot be filtered or aggregated."
                if has_non_name_request
                else "Names-Only (roster) access: only client/patient names are permitted on this sheet."
            ),
        }

    applied_filters: dict[str, str] = {}

    if isinstance(filters, dict):
        for raw_col, raw_val in list(filters.items())[:6]:
            col_name = _resolve_column_name(schema.headers, str(raw_col))
            val_str = str(raw_val or "").strip()
            if not col_name or not val_str:
                continue
            is_sex = bool(schema.sex_col and col_name == schema.sex_col)
            rows = [
                r
                for r in rows
                if _row_matches_filter(
                    r, col_name, val_str, is_sex_col=is_sex, schema=schema
                )
            ]
            applied_filters[compact_header_label(col_name, 36)] = sanitize_cell_label(val_str, 48)

    enforce_k = bool(wb.get("_namesRedacted"))
    # Period-over-period comparison mode
    if compare_period_a.strip() and compare_period_b.strip():
        tf_a = extract_query_time_filter(compare_period_a)
        tf_b = extract_query_time_filter(compare_period_b)
        rows_a = _filter_rows_by_time(rows, schema.date_cols, tf_a)[0] if tf_a.is_active else rows
        rows_b = _filter_rows_by_time(rows, schema.date_cols, tf_b)[0] if tf_b.is_active else rows
        sum_a = _summarize_rows(rows_a, prep, group_by=group_by, numeric_column=numeric_column, enforce_k=enforce_k)
        sum_b = _summarize_rows(rows_b, prep, group_by=group_by, numeric_column=numeric_column, enforce_k=enforce_k)
        both_int = isinstance(sum_a["row_count"], int) and isinstance(sum_b["row_count"], int)
        diff = (sum_b["row_count"] - sum_a["row_count"]) if both_int else "suppressed"
        pct = (
            round((diff / sum_a["row_count"]) * 100.0, 1)
            if (both_int and isinstance(diff, int) and sum_a["row_count"] > 0)
            else None
        )
        return {
            "workbook": sanitize_cell_label(wb.get("workbookTitle", "Workbook"), 64),
            "mention_key": str(wb.get("mentionKey", "")),
            "applied_filters": applied_filters,
            "comparison": {
                "period_a_label": compare_period_a.strip(),
                "period_a": sum_a,
                "period_b_label": compare_period_b.strip(),
                "period_b": sum_b,
                "row_count_diff": diff,
                "pct_change": pct,
            },
        }

    tf = extract_query_time_filter(time_filter) if time_filter.strip() else None
    if tf is not None and tf.is_active:
        rows, _tf_desc = _filter_rows_by_time(rows, schema.date_cols, tf)

    result = _summarize_rows(
        rows, prep, group_by=group_by, numeric_column=numeric_column, enforce_k=enforce_k
    )
    out_payload: dict[str, Any] = {
        "workbook": sanitize_cell_label(wb.get("workbookTitle", "Workbook"), 64),
        "mention_key": str(wb.get("mentionKey", "")),
        "applied_filters": applied_filters,
        "time_filter": time_filter.strip() if (tf and tf.is_active) else "All Time",
        **result,
    }
    if wb.get("_namesRedacted"):
        out_payload["access_mode"] = "other_info_only"
        out_payload["privacy_note"] = (
            "Client/patient names are restricted on this sheet (Other Info Only); "
            "aggregate counts and non-name breakdowns only."
        )
    return out_payload


def build_sheet_analytics_tool() -> types.Tool:
    """Returns the official google-genai FunctionDeclaration for safe read-only Python sheet analytics."""
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="query_sheet_analytics",
                description=(
                    "Execute exact read-only Python aggregations, multi-column filters, group-by breakdowns, "
                    "numeric averages/sums/medians, and period-over-period comparisons on an RBAC-permitted "
                    "connected Google Sheet. Use this whenever the user asks for multi-condition filters "
                    "(e.g. female patients from La Union in Q1 2026) or period comparisons."
                ),
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "workbook_key": {
                            "type": "STRING",
                            "description": "Workbook mentionKey or title (e.g., Form_4_Residential, PWUDs_Dashboard).",
                        },
                        "filters": {
                            "type": "OBJECT",
                            "description": "Optional key-value column filters (e.g., {\"Sex\": \"Female\", \"Province\": \"La Union\"}).",
                        },
                        "time_filter": {
                            "type": "STRING",
                            "description": "Optional time period phrase (e.g., '2025', 'Q1 2026', 'January 2026', 'this month').",
                        },
                        "group_by": {
                            "type": "STRING",
                            "description": "Optional column name to group counts by (e.g., 'Province', 'Phase', 'Status').",
                        },
                        "numeric_column": {
                            "type": "STRING",
                            "description": "Optional numeric column to compute sum/average/median/min/max (e.g., 'Age', 'Dorm Stay').",
                        },
                        "compare_period_a": {
                            "type": "STRING",
                            "description": "Optional baseline period for comparison (e.g., 'January 2025' or '2025').",
                        },
                        "compare_period_b": {
                            "type": "STRING",
                            "description": "Optional target period to compare against baseline (e.g., 'January 2026' or '2026').",
                        },
                    },
                    "required": ["workbook_key"],
                },
            )
        ]
    )


_NON_FOLLOWUP_ANSWER_RE = re.compile(
    r"^(?:hello!|hi!|you're welcome|walang anuman|i cannot override|hindi ko maaaring|"
    r"you are currently browsing|naka-\*\*guest|full-table bulk exports are limited|"
    r"para sa proteksyon ng datos|>\s*\*\*gemini api notice)",
    re.IGNORECASE,
)


def _extract_answer_grounded_topic_followups(
    answer_text: str,
    *,
    is_tl: bool,
) -> list[str]:
    """Derives follow-up questions strictly from topics actually discussed in `answer_text`."""
    clean = re.sub(r"```(?:chart|dashboard)[\s\S]*?```", "", answer_text or "", flags=re.IGNORECASE)
    low = clean.lower()
    out: list[str] = []

    if any(k in low for k in ("maifip", "social classification", "indigent", "discount tier", "class a", "class d")):
        out.append(
            "Anong mga dokumento ang kailangan para sa MAIFIP / Social Classification discount?"
            if is_tl
            else "What documents are required to apply for MAIFIP / Social Classification discount?"
        )
    if any(k in low for k in ("pricelist", "₱", "php", "drug test", "dde", "clinical abstract", "ctc", "fee")):
        out.append(
            "Ano ang mga hakbang at requirements para sa Drug Dependency Examination (DDE)?"
            if is_tl
            else "What are the step-by-step requirements for Drug Dependency Examination (DDE)?"
        )
        out.append(
            "Paano mag-request at mag-claim ng official certificates sa DOH-TRCLU?"
            if is_tl
            else "How do I request and claim official DOH-TRCLU certificates?"
        )
    if any(k in low for k in ("residential", "meddetox", "detox", "withdrawal", "rehab")):
        out.append(
            "Ano ang admission requirements para sa Residential rehabilitation program?"
            if is_tl
            else "What are the admission requirements for the Residential Program?"
        )
        out.append(
            "Ano ang mga phases at haba ng Residential rehabilitation program?"
            if is_tl
            else "What are the phases and duration of the Residential Program?"
        )
    if any(k in low for k in ("discharge", "aftercare", "outpatient", "opd", "relapse")):
        out.append(
            "Anong aftercare o follow-up services ang ibinibigay pagkatapos ma-discharge?"
            if is_tl
            else "What aftercare and follow-up services apply after discharge?"
        )
    if any(k in low for k in ("yakap", "fpe", "tranche", "capitation", "enlistment")):
        out.append(
            "How are YAKAP Tranche 1 and Tranche 2 capitation payments tracked?"
        )
    if any(k in low for k in ("sqd", "csm", "subcart", "citizen's charter", "pacd")):
        out.append(
            "How is the Client Satisfaction Measurement (CSM / SQD0-SQD8) scored?"
        )
    if any(k in low for k in ("patients", "clients", "terminolog", "institutional database")):
        out.append(
            "Which of the 14 TRC institutional databases track Patients vs Clients?"
        )
    return out


def generate_contextual_followups(
    *,
    prompt: str,
    role: str,
    active_workbook_keys: Sequence[str],
    svc: SheetService,
    is_dashboard: bool = False,
    is_chart: bool = False,
    access_policy: UserSheetAccessPolicy | None = None,
    answer_text: str = "",
) -> list[str]:
    """Deterministically generates 2-3 high-value 1-click bilingual follow-up prompts tailored to the answer and permitted access."""
    from app.followup_extractor import filter_followups_for_answer

    prompt_low = (prompt or "").lower()
    ans_stripped = (answer_text or "").strip()
    if ans_stripped and _NON_FOLLOWUP_ANSWER_RE.match(ans_stripped):
        return []
    ans_low = ans_stripped.lower()
    is_tl = is_tagalog_query(prompt)
    suggestions: list[str] = []
    safe_wbs = svc.get_workbooks_for_role(role=role, access_policy=access_policy)
    has_any_sheets = bool(safe_wbs)
    has_other_info_sheets = any(not wb.get("_namesOnly") for wb in safe_wbs)

    if active_workbook_keys and safe_wbs:
        target_key = active_workbook_keys[0].lower().lstrip("@")
        matched_wb = next(
            (wb for wb in safe_wbs if str(wb.get("mentionKey", "")).lower() == target_key),
            None,
        )
        if matched_wb is not None:
            mention = f"@{matched_wb['mentionKey']}"
            is_names_only = bool(matched_wb.get("_namesOnly"))
            is_names_redacted = bool(matched_wb.get("_namesRedacted"))
            db_spec = match_institutional_database(
                workbook_title=str(matched_wb.get("workbookTitle", "")),
                mention_key=str(matched_wb.get("mentionKey", "")),
                headers=matched_wb.get("headers") or (),
                tab_names=matched_wb.get("tabNames") or (),
            )
            db_num = db_spec.db_number if db_spec else 0
            covered = f"{prompt_low} {ans_low}"

            if is_names_only:
                suggestions.extend(
                    [
                        f"Ilan ang unique na pangalan sa {mention}?" if is_tl else f"How many unique names are listed in {mention}?",
                        f"Ilista ang unang 10 pangalan sa {mention}" if is_tl else f"List the first 10 names in {mention}",
                        "Anong mga sheet ang pwede kong makita?" if is_tl else "What sheets do I have access to?",
                    ]
                )
            else:
                if not is_dashboard:
                    suggestions.append(
                        f"Pa-dashboard para sa {mention}" if is_tl else f"Make a dashboard for {mention}"
                    )
                if db_num == 6:  # Form 4 Residential
                    if not any(k in covered for k in ("sex", "male", "female", "babae", "lalaki")):
                        suggestions.append(
                            f"Ipakita ang sex at province breakdown sa {mention}"
                            if is_tl
                            else f"Break down {mention} patients by sex and province"
                        )
                    suggestions.append(
                        f"Ikompara ang {mention} ngayong buwan vs nakaraang buwan"
                        if is_tl
                        else f"Compare {mention} this month vs. last month"
                    )
                    if "occupancy" not in covered:
                        suggestions.append(f"Check residential occupancy rate and dorm distribution in {mention}")
                elif db_num == 13:  # Pharmacy
                    suggestions.append(
                        f"Ipakita ang mga gamot na malapit mag-expire sa {mention}"
                        if is_tl
                        else f"Show medicines expiring within 30 days in {mention}"
                    )
                    suggestions.append(
                        f"Ilista ang low-stock na gamot sa {mention}"
                        if is_tl
                        else f"List low-stock medicines in {mention}"
                    )
                elif db_num == 2:  # SubCART
                    if "sqd" not in covered:
                        suggestions.append(f"Show CSM SQD ratings and satisfaction breakdown in {mention}")
                    suggestions.append(f"Summarize logged client concerns in {mention}")
                elif db_num == 10:  # Social Class
                    if "maifip" not in covered:
                        suggestions.append(f"Show MAIFIP coverage and discount tier breakdown in {mention}")
                    suggestions.append(f"Compare social classification tiers by month in {mention}")
                else:
                    if not is_chart and not any(k in covered for k in ("sex", "male", "female")):
                        suggestions.append(
                            f"Pa-chart ng {mention} ayon sa kasarian"
                            if is_tl
                            else f"Bar chart of {mention} by sex"
                        )
                    suggestions.append(
                        f"Ikompara ang {mention} ngayong buwan vs nakaraang buwan"
                        if is_tl
                        else f"Compare {mention} this month vs. last month"
                    )
                    if not is_names_redacted:
                        suggestions.append(f"Check data anomalies or duplicates in {mention}")
                    else:
                        suggestions.append(f"Show aggregate status breakdown for {mention}")

    if not suggestions and ans_stripped:
        suggestions.extend(
            _extract_answer_grounded_topic_followups(ans_stripped, is_tl=is_tl)
        )
        return filter_followups_for_answer(
            candidates=suggestions,
            prompt=prompt,
            answer_text=ans_stripped,
            role=role,
            svc=svc,
            access_policy=access_policy,
            max_items=3,
        )

    if not suggestions:
        if any(kw in prompt_low for kw in ("fee", "price", "cost", "magkano", "bayad")):
            suggestions.extend(
                [
                    "Ano ang mga discount tiers sa Social Classification (MAIFIP)?"
                    if is_tl
                    else "What are the social classification discount tiers (MAIFIP)?",
                    "Magkano ang certificate fees (DDE, Clinical Abstract, CTC)?"
                    if is_tl
                    else "List DOH-TRCLU certificate fees (DDE, Clinical Abstract, CTC)",
                ]
            )
        elif any(kw in prompt_low for kw in ("patient", "client", "pasyente", "kliyente", "terminolog", "rara", "discharge")):
            suggestions.extend(
                [
                    "List the 7 official discharge classifications in TRC",
                    "Explain how the 14 TRC institutional databases connect",
                ]
            )
        elif not has_any_sheets:
            suggestions.extend(
                [
                    "Ipakita ang DOH-TRCLU 2026 official pricelist" if is_tl else "Show DOH-TRCLU 2026 official pricelist",
                    "Ano ang pagkakaiba ng Patients at Clients sa TRC?" if is_tl else "Explain the difference between Patients and Clients in TRC",
                    "List the 7 official discharge classifications in TRC",
                ]
            )
        elif not has_other_info_sheets:
            first_mention = f"@{safe_wbs[0]['mentionKey']}"
            suggestions.extend(
                [
                    f"How many unique names are listed in {first_mention}?",
                    "Anong mga sheet ang pwede kong makita?" if is_tl else "What sheets do I have access to?",
                    "Show DOH-TRCLU 2026 official pricelist",
                ]
            )
        else:
            suggestions.extend(
                [
                    "Ipakita ang summary ng lahat ng permitted Google Sheets" if is_tl else "Summarize all permitted Google Sheets and active counts",
                    "Make a demographics dashboard",
                    "Show DOH-TRCLU 2026 official pricelist",
                ]
            )

    return filter_followups_for_answer(
        candidates=suggestions,
        prompt=prompt,
        answer_text=ans_stripped,
        role=role,
        svc=svc,
        access_policy=access_policy,
        max_items=3,
    )


def _parse_date_simple(raw: str) -> datetime | None:
    s = (raw or "").strip()
    if not s:
        return None
    m1 = _DATE_PARSE_RE.search(s)
    if m1:
        try:
            return datetime(int(m1.group(1)), int(m1.group(2)), int(m1.group(3) or 1), tzinfo=timezone.utc)
        except ValueError:
            return None
    m2 = _MDY_PARSE_RE.search(s)
    if m2:
        try:
            return datetime(int(m2.group(3)), int(m2.group(1)), int(m2.group(2)), tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def build_daily_clinical_pulse(
    *,
    svc: SheetService,
    role: str,
    access_policy: UserSheetAccessPolicy | None = None,
) -> list[dict[str, Any]]:
    """Computes live RBAC-filtered operational alerts across connected sheets in <20ms (0 LLM tokens)."""
    safe_wbs, prepared_wbs, _ = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    alerts: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc)

    for wb, prep in zip(safe_wbs, prepared_wbs):
        if wb.get("_namesOnly"):
            continue
        mention_key = str(wb.get("mentionKey", ""))
        wb_title = sanitize_cell_label(wb.get("workbookTitle", mention_key), 60)
        rows = prep.active_rows
        schema = prep.schema
        if not rows:
            continue

        db_spec = match_institutional_database(
            workbook_title=wb_title,
            mention_key=mention_key,
            headers=wb.get("headers") or (),
            tab_names=wb.get("tabNames") or (),
        )
        db_num = db_spec.db_number if db_spec else 0

        # 1. Residential Bed Occupancy check (106 authorized beds: 100M / 6F)
        if db_num == 6:
            has_name = has_person_identity_for_rows(rows, schema)
            active_patients = (
                len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
                if has_name
                else len(rows)
            )
            occ_pct = round((active_patients / _AUTHORIZED_RESIDENTIAL_BEDS) * 100.0, 1)
            sev = "warning" if occ_pct >= 85.0 else "info"
            alerts.append(
                {
                    "id": f"occupancy-{mention_key}",
                    "severity": sev,
                    "title": f"Residential Occupancy: {occ_pct}% ({active_patients}/{_AUTHORIZED_RESIDENTIAL_BEDS} beds)",
                    "detail": f"Computed live from @{mention_key} against TRC's 106 authorized beds (100 Male, 6 Female).",
                    "suggested_prompt": f"Make a dashboard for @{mention_key}",
                    "workbook_scope": mention_key,
                }
            )

        # 2. Pharmacy Expiring / Low-Stock check
        if db_num == 13:
            exp_col = next((h for h in schema.headers if _EXPIRY_COL_RE.search(h)), None)
            stock_col = next((h for h in schema.headers if _STOCK_COL_RE.search(h)), None)
            expiring_cnt = 0
            low_stock_cnt = 0
            for r in rows:
                if exp_col:
                    dt = _parse_date_simple(str(r.get(exp_col, "")))
                    if dt and 0 <= (dt - now).days <= 90:
                        expiring_cnt += 1
                if stock_col:
                    qty = _parse_numeric_value(str(r.get(stock_col, "")))
                    if qty is not None and qty <= 10:
                        low_stock_cnt += 1
            if expiring_cnt > 0 or low_stock_cnt > 0:
                alerts.append(
                    {
                        "id": f"pharmacy-{mention_key}",
                        "severity": "warning",
                        "title": f"Pharmacy Alert: {expiring_cnt} expiring (≤90d), {low_stock_cnt} low stock",
                        "detail": f"Detected in @{mention_key}. Click to review item-level stockout & FEFO priority.",
                        "suggested_prompt": f"List expiring and low-stock medicines in @{mention_key}",
                        "workbook_scope": mention_key,
                    }
                )

        # 3. Duplicate name / multi-entry ratio check (for person registries)
        has_name = has_person_identity_for_rows(rows, schema)
        if has_name and len(rows) >= 5 and db_num in {1, 4, 6, 11, 12}:
            uniq = len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
            dup_gap = len(rows) - uniq
            if uniq > 0 and dup_gap >= max(3, int(len(rows) * 0.12)):
                alerts.append(
                    {
                        "id": f"dups-{mention_key}",
                        "severity": "info",
                        "title": f"{wb_title}: {uniq:,} unique individuals across {len(rows):,} rows",
                        "detail": f"{dup_gap:,} repeat/multi-visit entries detected in @{mention_key}.",
                        "suggested_prompt": (
                            f"Summarize repeat entry counts in @{mention_key}"
                            if wb.get("_namesRedacted")
                            else f"Check duplicate or repeat entries in @{mention_key}"
                        ),
                        "workbook_scope": mention_key,
                    }
                )

    # 4. Admin-only open feedback triage spike
    if (role or "").strip().lower() == "admin":
        fb_entries = ml_feedback_service.get_cached_feedback()
        open_neg = sum(
            1 for f in fb_entries if f.rating == "down" and f.review_status == "open"
        )
        if open_neg > 0:
            alerts.append(
                {
                    "id": "feedback-open-queue",
                    "severity": "warning" if open_neg >= 3 else "info",
                    "title": f"{open_neg} Open Feedback Report(s) Awaiting Admin Review",
                    "detail": "Turn recurring reports into Verified Rules to permanently eliminate repeat mistakes.",
                    "suggested_prompt": "",
                    "workbook_scope": "",
                }
            )

    return alerts[:6]
