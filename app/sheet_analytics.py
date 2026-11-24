"""Deterministic Python-first analytics, filtering, and cross-tabulation engine for connected Google Sheets."""

from __future__ import annotations

import re
from typing import Any

_MONTH_NAME_TO_NUM: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_QUARTER_PATTERNS: tuple[tuple[str, int], ...] = (
    (r"\bq1\b|\b1st\s+quarter\b|\bfirst\s+quarter\b", 1),
    (r"\bq2\b|\b2nd\s+quarter\b|\bsecond\s+quarter\b", 2),
    (r"\bq3\b|\b3rd\s+quarter\b|\bthird\s+quarter\b", 3),
    (r"\bq4\b|\b4th\s+quarter\b|\bfourth\s+quarter\b", 4),
)

_EMPTY_SENTINELS = frozenset(
    {"", "0", "0.0", "false", "no", "none", "n/a", "na", "null", "-", "—", "."}
)

_NAME_COL_HINTS = (
    "name",
    "client",
    "patient",
    "pwud",
    "enrollee",
    "resident",
    "beneficiary",
)


def compact_header_label(raw_header: str, max_len: int = 42) -> str:
    """Collapses multi-line Google Sheet instruction headers into a concise column name."""
    first_line = (raw_header or "").splitlines()[0].strip()
    cleaned = re.sub(r"\s+", " ", first_line).strip()
    cleaned = re.sub(r"^\*+|\*+$", "", cleaned).strip()
    if len(cleaned) <= max_len:
        return cleaned or "Col"
    return f"{cleaned[: max_len - 1].rstrip()}…"


def is_non_empty_entry(raw: str) -> bool:
    """Returns True when a cell value represents an active/present entry rather than empty/zero/NA."""
    return (raw or "").strip().lower() not in _EMPTY_SENTINELS


def _normalize_client_name(raw: str) -> str:
    return re.sub(r"\s+", " ", (raw or "").strip()).lower()


def parse_year_month(raw: str) -> tuple[str | None, int | None]:
    """Extracts (YYYY, MM) from common spreadsheet date formats (M/D/YY, M/D/YYYY, YYYY-MM-DD)."""
    text = (raw or "").strip()
    if not text:
        return None, None

    m_iso = re.search(r"\b(20\d{2})[/-](\d{1,2})[/-]\d{1,2}\b", text)
    if m_iso:
        yr = m_iso.group(1)
        mo = int(m_iso.group(2))
        return yr, (mo if 1 <= mo <= 12 else None)

    m_mdy4 = re.search(r"(?:^|\D)(\d{1,2})[/-]\d{1,2}[/-](20\d{2})(?:\D|$)", text)
    if m_mdy4:
        mo = int(m_mdy4.group(1))
        yr = m_mdy4.group(2)
        return yr, (mo if 1 <= mo <= 12 else None)

    m_mdy2 = re.search(r"(?:^|\D)(\d{1,2})[/-]\d{1,2}[/-](\d{2})(?:\D|$)", text)
    if m_mdy2:
        mo = int(m_mdy2.group(1))
        yr = f"20{m_mdy2.group(2)}"
        return yr, (mo if 1 <= mo <= 12 else None)

    m_yr = re.search(r"\b(20\d{2})\b", text)
    if m_yr:
        yr = m_yr.group(1)
        lower = text.lower()
        for m_name, m_num in _MONTH_NAME_TO_NUM.items():
            if re.search(rf"\b{m_name}\b", lower):
                return yr, m_num
        return yr, None

    return None, None


def _month_to_quarter(month: int) -> int:
    return ((month - 1) // 3) + 1


def _age_to_bracket(age: float) -> str:
    if age < 18:
        return "<18 (Minor)"
    if age <= 24:
        return "18-24 (Youth)"
    if age <= 34:
        return "25-34"
    if age <= 44:
        return "35-44"
    if age <= 59:
        return "45-59"
    return "60+ (Senior)"


def _find_date_columns(headers: list[str]) -> list[str]:
    date_cols = [
        h
        for h in headers
        if any(
            tok in h.lower()
            for tok in ("date rendered", "date", "rendered", "timestamp", "admitted")
        )
    ]
    date_cols.sort(
        key=lambda h: (
            0
            if "date rendered" in h.lower()
            else (1 if h.lower().strip() == "date" else 2)
        )
    )
    return date_cols


def _find_sex_column(headers: list[str]) -> str | None:
    return next(
        (h for h in headers if re.search(r"\b(sex|gender)\b", h.lower())),
        None,
    )


def _find_name_columns(headers: list[str]) -> list[str]:
    cols = [
        h
        for h in headers
        if any(hint in h.lower() for hint in _NAME_COL_HINTS)
        and "file" not in h.lower()
    ]
    cols.sort(key=lambda h: (0 if "name" in h.lower() else 1))
    return cols


def _normalize_sex(raw: str) -> str:
    val = (raw or "").strip().lower()
    if val in {"m", "male", "boy", "men"}:
        return "Male"
    if val in {"f", "female", "girl", "women"}:
        return "Female"
    return raw.strip().title() if raw.strip() else "Unspecified"


def _extract_query_time_filters(
    query: str,
) -> tuple[str | None, int | None, int | None]:
    lowered = (query or "").lower()
    years = sorted(set(re.findall(r"\b(20\d{2})\b", lowered)))
    target_year = years[0] if len(years) == 1 else None
    target_month: int | None = None
    for m_name, m_num in _MONTH_NAME_TO_NUM.items():
        if len(m_name) >= 4 and re.search(rf"\b{m_name}\b", lowered):
            target_month = m_num
            break
    target_quarter: int | None = None
    for pat, q_num in _QUARTER_PATTERNS:
        if re.search(pat, lowered):
            target_quarter = q_num
            break
    return target_year, target_month, target_quarter


def _filter_rows_by_time(
    rows: list[dict[str, str]],
    date_cols: list[str],
    target_year: str | None,
    target_month: int | None,
    target_quarter: int | None = None,
) -> tuple[list[dict[str, str]], str]:
    if not date_cols or (
        not target_year and not target_month and not target_quarter
    ):
        return rows, f"All Rows ({len(rows)})"

    primary_col = date_cols[0]

    def _matches(row: dict[str, str], cols: list[str]) -> bool:
        for c in cols:
            yr, mo = parse_year_month(str(row.get(c, "")))
            if target_year and yr != target_year:
                continue
            if target_month and mo != target_month:
                continue
            if target_quarter and (mo is None or _month_to_quarter(mo) != target_quarter):
                continue
            if yr is not None or mo is not None:
                return True
        return False

    matched = [r for r in rows if _matches(r, [primary_col])]
    col_label = compact_header_label(primary_col, 32)
    if not matched and len(date_cols) > 1:
        matched = [r for r in rows if _matches(r, date_cols)]
        col_label = "Date columns"

    parts: list[str] = []
    if target_year:
        parts.append(f"Year={target_year}")
    if target_quarter:
        parts.append(f"Quarter=Q{target_quarter}")
    if target_month:
        parts.append(f"Month={target_month:02d}")
    filter_desc = ", ".join(parts)
    return (
        matched,
        f"Filtered ({filter_desc} via '{col_label}'): {len(matched)} of {len(rows)} rows",
    )


def _build_sex_crosstab_lines(
    rows: list[dict[str, str]],
    headers: list[str],
    sex_col: str,
    name_col: str | None,
    scope_label: str,
) -> list[str]:
    if not rows:
        return []
    groups: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        grp = _normalize_sex(str(r.get(sex_col, "")))
        groups.setdefault(grp, []).append(r)

    group_order = [g for g in ("Male", "Female") if g in groups] + [
        g for g in sorted(groups) if g not in ("Male", "Female")
    ]
    out: list[str] = [f"\n[Cross-Tab by Sex — {scope_label}]:"]
    out.append(
        "  Total Rows by Sex: "
        + ", ".join(f"{g}={len(groups[g])}" for g in group_order)
    )

    if name_col:
        uniq_by_sex: list[str] = []
        for g in group_order:
            names = {
                _normalize_client_name(str(r.get(name_col, "")))
                for r in groups[g]
                if is_non_empty_entry(str(r.get(name_col, "")))
            }
            uniq_by_sex.append(f"{g}={len(names)}")
        out.append("  Unique Clients by Sex: " + ", ".join(uniq_by_sex))

    skip_hints = (
        "_tab",
        "name",
        "time of duty",
        "date",
        "sex",
        "gender",
        "column_",
    )
    metric_cols = [
        h
        for h in headers
        if h != sex_col
        and not any(hint in h.lower() for hint in skip_hints)
    ]

    table_rows: list[str] = []
    for col in metric_cols:
        per_group_rows: dict[str, int] = {}
        per_group_sum: dict[str, float] = {}
        per_group_clients: dict[str, set[str]] = {g: set() for g in group_order}
        all_numeric = True
        any_present = False

        for g in group_order:
            cnt = 0
            num_sum = 0.0
            for r in groups[g]:
                raw_val = str(r.get(col, "")).strip()
                if is_non_empty_entry(raw_val):
                    cnt += 1
                    any_present = True
                    if name_col:
                        raw_n = str(r.get(name_col, "")).strip()
                        if is_non_empty_entry(raw_n):
                            per_group_clients[g].add(_normalize_client_name(raw_n))
                    cleaned_num = raw_val.replace(",", "").replace("₱", "").strip()
                    try:
                        num_sum += float(cleaned_num)
                    except ValueError:
                        all_numeric = False
            per_group_rows[g] = cnt
            per_group_sum[g] = num_sum

        if not any_present:
            continue

        short_col = compact_header_label(col, 48)
        total_c = sum(per_group_rows.values())
        all_col_clients = (
            set().union(*per_group_clients.values()) if name_col else set()
        )
        uniq_suffix = (
            " (unique clients: "
            + ", ".join(f"{g}={len(per_group_clients[g])}" for g in group_order)
            + f", Total={len(all_col_clients)})"
            if name_col and all_col_clients and len(all_col_clients) < total_c
            else ""
        )

        if all_numeric and any(
            per_group_sum[g] != per_group_rows[g] for g in group_order
        ):
            stats = " | ".join(
                f"{g}: rows={per_group_rows[g]}, sum={per_group_sum[g]:,.0f}"
                if per_group_sum[g].is_integer()
                else f"{g}: rows={per_group_rows[g]}, sum={per_group_sum[g]:,.2f}"
                for g in group_order
            )
        else:
            stats = (
                " | ".join(f"{g}={per_group_rows[g]}" for g in group_order)
                + f" | Total={total_c}"
            )
        table_rows.append(f"  - {short_col}: {stats}{uniq_suffix}")

    if table_rows:
        out.append("  Exact Column / Service Counts by Sex:")
        out.extend(table_rows)
    return out


def _build_tab_crosstab_lines(
    tab_rows: dict[str, list[dict[str, str]]],
    headers: list[str],
    sex_col: str | None,
    name_col: str | None,
) -> list[str]:
    """Computes per-tab breakdowns (rows, unique clients, sex split, and key categories) for multi-tab sheets."""
    if len(tab_rows) <= 1:
        return []
    out: list[str] = ["\n  [Per-Tab Detailed Breakdown]:"]
    cat_col_hints = (
        "province",
        "municipality",
        "city",
        "address",
        "category",
        "status",
        "disposition",
        "class",
        "modality",
        "service",
    )
    extra_cat_cols = [
        h
        for h in headers
        if h not in {"_Tab", sex_col, name_col}
        and any(k in h.lower() for k in cat_col_hints)
    ][:4]

    for t_name, t_list in tab_rows.items():
        parts: list[str] = [f"rows={len(t_list)}"]
        if name_col:
            u_names = {
                _normalize_client_name(str(r.get(name_col, "")))
                for r in t_list
                if is_non_empty_entry(str(r.get(name_col, "")))
            }
            parts.append(f"unique_clients={len(u_names)}")
        if sex_col:
            s_counts: dict[str, int] = {}
            for r in t_list:
                g = _normalize_sex(str(r.get(sex_col, "")))
                s_counts[g] = s_counts.get(g, 0) + 1
            parts.append(
                "sex=("
                + ", ".join(f"{k}={v}" for k, v in sorted(s_counts.items()))
                + ")"
            )
        for c_col in extra_cat_cols:
            c_freq: dict[str, int] = {}
            for r in t_list:
                rv = str(r.get(c_col, "")).strip()
                if is_non_empty_entry(rv) and len(rv) <= 40:
                    c_freq[rv] = c_freq.get(rv, 0) + 1
            if 1 <= len(c_freq) <= 12:
                top_c = sorted(c_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
                short_c = compact_header_label(c_col, 24)
                parts.append(
                    f"{short_c}=("
                    + ", ".join(f"{k}:{v}" for k, v in top_c)
                    + ")"
                )
        out.append(f"    - Tab '{t_name}': " + " | ".join(parts))
    return out


def _build_query_value_filter_lines(
    rows: list[dict[str, str]],
    headers: list[str],
    query: str,
    sex_col: str | None,
    name_cols: list[str],
    date_cols: list[str],
) -> list[str]:
    """Detects specific cell values mentioned in the user's query (e.g. a province, client name, phase) and profiles matching rows."""
    cleaned_q = re.sub(r"@[a-zA-Z0-9_-]+", "", (query or "")).strip().lower()
    if len(cleaned_q) < 3 or not rows:
        return []

    ignore_terms = {
        "male", "female", "sex", "gender", "all", "total", "count", "rows",
        "row", "sheet", "sheets", "tab", "tabs", "table", "chart", "graph",
        "dashboard", "make", "show", "give", "list", "please", "provide",
        "breakdown", "summary", "unique", "client", "clients", "patient",
        "patients", "service", "services", "year", "month", "date", "2024",
        "2025", "2026", "only", "separate", "the", "and", "for", "from", "with",
    }

    matched_filters: list[tuple[str, str, list[dict[str, str]]]] = []
    for col in headers:
        if col == "_Tab" or col == sex_col or col in date_cols:
            continue
        val_buckets: dict[str, list[dict[str, str]]] = {}
        display_val: dict[str, str] = {}
        for r in rows:
            raw_v = str(r.get(col, "")).strip()
            if not is_non_empty_entry(raw_v) or len(raw_v) < 3 or len(raw_v) > 64:
                continue
            low_v = raw_v.lower()
            val_buckets.setdefault(low_v, []).append(r)
            display_val.setdefault(low_v, raw_v)

        for low_v, bucket in val_buckets.items():
            if low_v in ignore_terms:
                continue
            matched = low_v in cleaned_q
            if not matched and col in name_cols:
                tokens = [
                    t
                    for t in re.split(r"[^a-z0-9]+", low_v)
                    if len(t) >= 4 and t not in ignore_terms
                ]
                matched = any(
                    re.search(rf"\b{re.escape(tok)}\b", cleaned_q)
                    for tok in tokens
                )
            if matched and 0 < len(bucket) < len(rows):
                matched_filters.append((col, display_val[low_v], bucket))

    if not matched_filters:
        return []

    matched_filters.sort(key=lambda item: len(item[2]))
    out: list[str] = [
        "\n  [Query-Matched Subset Analytics (100% of rows matching query terms)]:"
    ]
    for col, disp_v, subset in matched_filters[:3]:
        short_col = compact_header_label(col, 32)
        out.append(
            f"    * Filter `{short_col} == '{disp_v}'`: {len(subset)} matching rows (out of {len(rows)})"
        )
        out.extend(_profile_all_columns(subset, headers, name_cols, date_cols))
    return out


def _profile_all_columns(
    rows: list[dict[str, str]],
    headers: list[str],
    name_cols: list[str],
    date_cols: list[str],
) -> list[str]:
    """Profiles 100% of active columns (counts, unique clients, dates/quarters, age brackets, categories, numeric sums, and completeness)."""
    lines: list[str] = []
    if not rows:
        return lines

    primary_name = name_cols[0] if name_cols else None

    # 1. Date distributions (by Year, Quarter, Semester, and YYYY-MM)
    if date_cols:
        primary_date = date_cols[0]
        year_counts: dict[str, int] = {}
        quarter_counts: dict[str, int] = {}
        semester_counts: dict[str, int] = {}
        ym_counts: dict[str, int] = {}
        for r in rows:
            yr, mo = parse_year_month(str(r.get(primary_date, "")))
            if yr:
                year_counts[yr] = year_counts.get(yr, 0) + 1
                if mo:
                    q_num = _month_to_quarter(mo)
                    q_key = f"{yr}-Q{q_num}"
                    quarter_counts[q_key] = quarter_counts.get(q_key, 0) + 1
                    sem_key = f"{yr}-{'H1' if mo <= 6 else 'H2'}"
                    semester_counts[sem_key] = semester_counts.get(sem_key, 0) + 1
                    ym_key = f"{yr}-{mo:02d}"
                    ym_counts[ym_key] = ym_counts.get(ym_key, 0) + 1
        if year_counts:
            short_d = compact_header_label(primary_date, 32)
            lines.append(
                f"  Rows by Year ('{short_d}'): "
                + ", ".join(f"{y}={c}" for y, c in sorted(year_counts.items()))
            )
        if quarter_counts:
            lines.append(
                "  Rows by Quarter: "
                + ", ".join(f"{q}={c}" for q, c in sorted(quarter_counts.items()))
            )
        if semester_counts:
            lines.append(
                "  Rows by Semester: "
                + ", ".join(f"{s}={c}" for s, c in sorted(semester_counts.items()))
            )
        if 1 < len(ym_counts) <= 36:
            lines.append(
                "  Rows by Month (YYYY-MM): "
                + ", ".join(f"{ym}={c}" for ym, c in sorted(ym_counts.items()))
            )

    # 2. Unique Client / Patient Name Deduplication & Top Attendance
    total_unique_clients = 0
    if primary_name:
        client_freq: dict[str, int] = {}
        display_names: dict[str, str] = {}
        client_tabs: dict[str, set[str]] = {}
        for r in rows:
            raw_n = str(r.get(primary_name, "")).strip()
            if not is_non_empty_entry(raw_n):
                continue
            norm_n = _normalize_client_name(raw_n)
            client_freq[norm_n] = client_freq.get(norm_n, 0) + 1
            display_names.setdefault(norm_n, raw_n)
            tab_v = str(r.get("_Tab", "")).strip()
            if tab_v:
                client_tabs.setdefault(norm_n, set()).add(tab_v)

        if client_freq:
            total_unique_clients = len(client_freq)
            short_n = compact_header_label(primary_name, 32)
            total_named = sum(client_freq.values())
            lines.append(
                f"  Unique Clients in '{short_n}': {total_unique_clients} unique clients across {total_named} rows"
            )
            top_clients = sorted(
                client_freq.items(), key=lambda kv: (-kv[1], kv[0])
            )[:30]
            client_readout = ", ".join(
                f"{display_names[k]} ({v} row{'s' if v != 1 else ''}"
                + (
                    f" in {'/'.join(sorted(client_tabs[k]))}"
                    if k in client_tabs and len(client_tabs[k]) <= 3
                    else ""
                )
                + ")"
                for k, v in top_clients
            )
            lines.append(f"  Client Attendance / Record Counts: {client_readout}")

    # 3. Every remaining column (including Age Brackets, Unique Clients per Category, Numeric Stats, and Completeness)
    empty_cols: list[str] = []
    for col in headers:
        if col == "_Tab":
            continue
        freq: dict[str, int] = {}
        cat_clients: dict[str, set[str]] = {}
        numeric_vals: list[float] = []
        non_empty = 0
        for r in rows:
            raw = str(r.get(col, "")).strip()
            if not is_non_empty_entry(raw):
                continue
            non_empty += 1
            cleaned_num = raw.replace(",", "").replace("₱", "").strip()
            try:
                numeric_vals.append(float(cleaned_num))
            except ValueError:
                pass
            if len(raw) <= 64:
                freq[raw] = freq.get(raw, 0) + 1
                if primary_name:
                    rn = str(r.get(primary_name, "")).strip()
                    if is_non_empty_entry(rn):
                        cat_clients.setdefault(raw, set()).add(
                            _normalize_client_name(rn)
                        )

        short_col = compact_header_label(col, 44)
        if non_empty == 0:
            empty_cols.append(short_col)
            continue

        is_age_col = bool(re.search(r"\bage\b", col.lower()))
        if is_age_col and numeric_vals:
            brackets: dict[str, int] = {}
            for av in numeric_vals:
                if 0 < av < 120:
                    b_label = _age_to_bracket(av)
                    brackets[b_label] = brackets.get(b_label, 0) + 1
            avg_age = sum(numeric_vals) / len(numeric_vals)
            bracket_str = ", ".join(
                f"{k}={v}"
                for k, v in sorted(
                    brackets.items(), key=lambda kv: (-kv[1], kv[0])
                )
            )
            lines.append(
                f"  Column '{short_col}' ({non_empty} filled): avg={avg_age:.1f}, "
                f"min={min(numeric_vals):.0f}, max={max(numeric_vals):.0f} | Age Brackets: {bracket_str}"
            )
            continue

        is_mostly_numeric = len(numeric_vals) >= max(3, int(non_empty * 0.75))
        if is_mostly_numeric and len(freq) > 12:
            total_s = sum(numeric_vals)
            avg_s = total_s / len(numeric_vals)
            lines.append(
                f"  Column '{short_col}': {non_empty} active rows | "
                f"sum={total_s:,.2f}, avg={avg_s:,.2f}, min={min(numeric_vals):,.2f}, max={max(numeric_vals):,.2f}"
            )
        elif 1 <= len(freq) <= 45:
            top_items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
            show_uniq_per_cat = (
                primary_name is not None
                and total_unique_clients > 0
                and len(rows) > total_unique_clients
            )
            breakdown = ", ".join(
                f"{k}={v} ({len(cat_clients.get(k, set()))} uniq)"
                if show_uniq_per_cat and len(cat_clients.get(k, set())) < v
                else f"{k}={v}"
                for k, v in top_items
            )
            lines.append(
                f"  Column '{short_col}' ({non_empty}/{len(rows)} rows): {breakdown}"
            )
        else:
            lines.append(
                f"  Column '{short_col}': {non_empty}/{len(rows)} active rows ({len(freq)} distinct values)"
            )

    if empty_cols:
        lines.append(
            f"  Unfilled / Blank Columns ({len(empty_cols)}): "
            + ", ".join(empty_cols[:15])
        )

    return lines


def _build_cross_workbook_client_summary(
    safe_workbooks: list[dict[str, Any]],
) -> list[str]:
    """Deduplicates client names across all connected workbooks in scope and identifies multi-workbook clients."""
    if len(safe_workbooks) <= 1:
        return []
    global_clients: dict[str, dict[str, Any]] = {}
    for wb in safe_workbooks:
        title = wb.get("workbookTitle", "Untitled")
        headers: list[str] = wb.get("headers", [])
        name_cols = _find_name_columns(headers)
        if not name_cols:
            continue
        p_name = name_cols[0]
        for r in wb.get("rows", []):
            raw_n = str(r.get(p_name, "")).strip()
            if not is_non_empty_entry(raw_n):
                continue
            norm_n = _normalize_client_name(raw_n)
            entry = global_clients.setdefault(
                norm_n, {"display": raw_n, "workbooks": {}, "total_rows": 0}
            )
            entry["total_rows"] += 1
            entry["workbooks"][title] = entry["workbooks"].get(title, 0) + 1

    if not global_clients:
        return []

    multi_wb = [
        info
        for info in global_clients.values()
        if len(info["workbooks"]) > 1
    ]
    multi_wb.sort(key=lambda item: (-len(item["workbooks"]), -item["total_rows"]))

    lines = [
        f"\n=== CROSS-WORKBOOK GLOBAL CLIENT DEDUPLICATION ({len(safe_workbooks)} Workbooks) ===",
        f"  Global Unique Clients Across All Connected Workbooks in Scope: {len(global_clients)}",
    ]
    if multi_wb:
        overlap_str = "; ".join(
            f"{item['display']} ("
            + ", ".join(f"{w}: {c} rows" for w, c in item["workbooks"].items())
            + ")"
            for item in multi_wb[:20]
        )
        lines.append(
            f"  Clients Appearing in Multiple Workbooks ({len(multi_wb)}): {overlap_str}"
        )
    return lines


def build_comprehensive_sheet_analytics(
    safe_workbooks: list[dict[str, Any]],
    query: str,
) -> list[str]:
    """Computes complete, deterministic Python analytics across 100% of permitted rows and columns."""
    if not safe_workbooks:
        return []

    target_year, target_month, target_quarter = _extract_query_time_filters(query)
    lines: list[str] = [
        "\n[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS (COMPUTED ACROSS 100% OF PERMITTED ROWS & COLUMNS)]:",
        (
            "CRITICAL RULE: Python has already scanned 100% of rows and 100% of columns below. "
            "ALWAYS use these exact Python-computed numbers for any count, total, unique client list, "
            "provincial breakdown, service table, year/quarter/month filter, age bracket, or chart. "
            "Pay attention to both Total Rows (daily attendance/entries) and Unique Clients (deduplicated people)."
        ),
    ]

    lines.extend(_build_cross_workbook_client_summary(safe_workbooks))

    for wb in safe_workbooks:
        title = wb.get("workbookTitle", "Untitled")
        mention = wb.get("mentionKey", "Sheet")
        rows: list[dict[str, str]] = wb.get("rows", [])
        headers: list[str] = wb.get("headers", [])
        lines.append(
            f"\n=== PYTHON FULL-SHEET REPORT: {title} (@{mention}) — {len(rows)} Total Permitted Rows, {len(headers)} Columns ==="
        )
        if not rows:
            continue

        date_cols = _find_date_columns(headers)
        sex_col = _find_sex_column(headers)
        name_cols = _find_name_columns(headers)
        primary_name = name_cols[0] if name_cols else None

        # 1. Per-Tab breakdown (rows + unique clients per tab)
        tab_rows: dict[str, list[dict[str, str]]] = {}
        for r in rows:
            t_name = str(r.get("_Tab", "")).strip() or "Primary Tab"
            tab_rows.setdefault(t_name, []).append(r)
        if len(tab_rows) > 1:
            tab_summaries: list[str] = []
            for t_name, t_list in tab_rows.items():
                if primary_name:
                    u_names = {
                        _normalize_client_name(str(r.get(primary_name, "")))
                        for r in t_list
                        if is_non_empty_entry(str(r.get(primary_name, "")))
                    }
                    tab_summaries.append(
                        f"{t_name}: {len(t_list)} rows ({len(u_names)} unique clients)"
                    )
                else:
                    tab_summaries.append(f"{t_name}: {len(t_list)} rows")
            lines.append("  Per-Tab Breakdown: " + " | ".join(tab_summaries))
            lines.extend(
                _build_tab_crosstab_lines(
                    tab_rows,
                    headers,
                    sex_col=sex_col,
                    name_col=primary_name,
                )
            )

        # 2. Full Workbook Profile (100% of rows, 100% of columns)
        lines.append(f"\n  [Overall All-Rows Profile ({len(rows)} rows)]:")
        lines.extend(_profile_all_columns(rows, headers, name_cols, date_cols))

        # 2b. Query-specific value filter profile (e.g. specific client, province, phase, or modality)
        lines.extend(
            _build_query_value_filter_lines(
                rows,
                headers,
                query=query,
                sex_col=sex_col,
                name_cols=name_cols,
                date_cols=date_cols,
            )
        )

        # 3. Sex Cross-Tabulation on Overall All-Rows
        if sex_col:
            lines.extend(
                _build_sex_crosstab_lines(
                    rows,
                    headers,
                    sex_col=sex_col,
                    name_col=primary_name,
                    scope_label=f"All Dates ({len(rows)} rows)",
                )
            )

        # 4. Time-Filtered Profile & Sex Cross-Tabulation (Year / Quarter / Month)
        time_filters_to_compute: list[tuple[str | None, int | None, int | None]] = []
        if target_year or target_month or target_quarter:
            time_filters_to_compute.append(
                (target_year, target_month, target_quarter)
            )
        elif date_cols:
            detected_years = sorted(
                {
                    yr
                    for r in rows
                    for yr in [parse_year_month(str(r.get(date_cols[0], "")))[0]]
                    if yr is not None
                }
            )
            if len(detected_years) > 1:
                for y in detected_years[-3:]:
                    time_filters_to_compute.append((y, None, None))

        for y_filter, m_filter, q_filter in time_filters_to_compute:
            filtered_rows, scope_desc = _filter_rows_by_time(
                rows, date_cols, y_filter, m_filter, q_filter
            )
            lines.append(f"\n  [{scope_desc}]:")
            if not filtered_rows:
                lines.append("    0 matching rows.")
                continue
            lines.extend(
                _profile_all_columns(filtered_rows, headers, name_cols, date_cols)
            )
            if sex_col:
                lines.extend(
                    _build_sex_crosstab_lines(
                        filtered_rows,
                        headers,
                        sex_col=sex_col,
                        name_col=primary_name,
                        scope_label=scope_desc,
                    )
                )

    return lines
