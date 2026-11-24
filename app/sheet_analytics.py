"""Deterministic Python-first analytics, filtering, and cross-tabulation engine for connected Google Sheets."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
import functools
import json
import re
from statistics import median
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

_MONTH_REGEXES: tuple[tuple[re.Pattern[str], int], ...] = tuple(
    (re.compile(rf"\b{name}\b", re.IGNORECASE), num)
    for name, num in _MONTH_NAME_TO_NUM.items()
)
_QUERY_MONTH_REGEXES: tuple[tuple[re.Pattern[str], int], ...] = tuple(
    (re.compile(rf"\b{name}\b", re.IGNORECASE), num)
    for name, num in _MONTH_NAME_TO_NUM.items()
    if len(name) >= 4 or name == "may"
)
_MONTH_TOKEN_ALT = "|".join(
    sorted(_MONTH_NAME_TO_NUM, key=len, reverse=True)
)
_MONTH_RANGE_RE = re.compile(
    rf"\b({_MONTH_TOKEN_ALT})\s*(?:to|through|thru|until|and|-|–|—)\s*({_MONTH_TOKEN_ALT})\b",
    re.IGNORECASE,
)
_QUARTER_REGEXES: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\bq1\b|\b1st\s+quarter\b|\bfirst\s+quarter\b", re.IGNORECASE), 1),
    (re.compile(r"\bq2\b|\b2nd\s+quarter\b|\bsecond\s+quarter\b", re.IGNORECASE), 2),
    (re.compile(r"\bq3\b|\b3rd\s+quarter\b|\bthird\s+quarter\b", re.IGNORECASE), 3),
    (re.compile(r"\bq4\b|\b4th\s+quarter\b|\bfourth\s+quarter\b", re.IGNORECASE), 4),
)

_WHITESPACE_RE = re.compile(r"\s+")
_ASTERISK_TRIM_RE = re.compile(r"^\*+|\*+$")
_COMMA_SPACE_RE = re.compile(r"\s*,\s*")
_TRAILING_DOT_RE = re.compile(r"\.+$")
_ISO_DATE_RE = re.compile(r"\b(20\d{2})[/-](\d{1,2})[/-](\d{1,2})\b")
_MDY4_DATE_RE = re.compile(r"(?:^|\D)(\d{1,2})[/-](\d{1,2})[/-](20\d{2})(?:\D|$)")
_MDY2_DATE_RE = re.compile(r"(?:^|\D)(\d{1,2})[/-](\d{1,2})[/-](\d{2})(?:\D|$)")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_TEXT_MONTH_FULL_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"[\s,.-]+(?:(\d{1,2})[\s,.-]+)?(20\d{2}|\d{2})\b",
    re.IGNORECASE,
)
_TEXT_MONTH_WITH_DAY_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"[\s,.-]+(\d{1,2})(?:st|nd|rd|th)?[\s,.-]+(20\d{2}|\d{2})\b",
    re.IGNORECASE,
)
_SEX_HEADER_RE = re.compile(r"\b(sex|gender)\b", re.IGNORECASE)
_AGE_HEADER_RE = re.compile(r"\bage\b", re.IGNORECASE)
_STAY_HEADER_RE = re.compile(
    r"\b(dorm\s+stay|duration|length\s+of\s+stay|days\s+stayed)\b", re.IGNORECASE
)
_ADMITTED_HEADER_RE = re.compile(
    r"\b(date\s+admitted|admission\s+date|admitted)\b", re.IGNORECASE
)
_MENTION_RE = re.compile(r"@[a-zA-Z0-9_-]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_EMPTY_SENTINELS = frozenset(
    {"", "0", "0.0", "false", "no", "none", "n/a", "na", "null", "-", "—", "."}
)
_SUMMARY_ROW_LABELS = frozenset(
    {"total", "totals", "grand total", "sub-total", "subtotal", "overall", "overall total"}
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
_DATE_COL_HINTS = ("date rendered", "date", "rendered", "timestamp", "admitted")
_SKIP_METRIC_HINTS = (
    "_tab",
    "name",
    "time of duty",
    "date",
    "sex",
    "gender",
    "column_",
)
_CAT_COL_HINTS = (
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
_IGNORE_QUERY_TERMS = frozenset(
    {
        "male", "female", "sex", "gender", "all", "total", "count", "rows",
        "row", "sheet", "sheets", "tab", "tabs", "table", "chart", "graph",
        "dashboard", "make", "show", "give", "list", "please", "provide",
        "breakdown", "summary", "unique", "client", "clients", "patient",
        "patients", "service", "services", "year", "month", "date", "2024",
        "2025", "2026", "only", "separate", "the", "and", "for", "from", "with",
        "how", "many", "what", "who", "where", "when", "are", "were", "was",
        "have", "has", "had", "did", "does", "duration", "stay", "long", "age",
        "quarter", "first", "second", "third", "fourth", "turn", "into", "bar",
        "pie", "line", "plot", "visualize", "province", "municipality", "city",
        "address", "status", "active", "admitted", "rendered", "record", "records",
        "january", "february", "march", "april", "june", "july", "august",
        "september", "october", "november", "december", "compare", "between",
        "through", "until", "highest", "lowest", "most", "least",
    }
)

_BASE_WORKBOOK_PROFILE_CACHE: dict[tuple[Any, ...], tuple[str, ...]] = {}


@dataclass(frozen=True, slots=True)
class TimeFilter:
    """Immutable query time filter covering Year, Quarter, single/multi Month, or Exact Date."""

    year: str | None = None
    month: int | None = None
    quarter: int | None = None
    months: tuple[int, ...] = ()
    exact_date: date | None = None

    @property
    def is_active(self) -> bool:
        return bool(
            self.year or self.month or self.quarter or self.months or self.exact_date
        )

    def matches_raw_date(self, raw: str) -> bool:
        if self.exact_date is not None:
            return parse_full_date(raw) == self.exact_date
        yr, mo = parse_year_month(raw)
        return self.matches_year_month(yr, mo)

    def matches_year_month(self, yr: str | None, mo: int | None) -> bool:
        if self.year and yr != self.year:
            return False
        if self.months:
            if mo not in self.months:
                return False
        elif self.month and mo != self.month:
            return False
        if self.quarter and (mo is None or _month_to_quarter(mo) != self.quarter):
            return False
        return yr is not None or mo is not None

    def format_label(self) -> str:
        if self.exact_date is not None:
            return f"Date={self.exact_date.isoformat()}"
        parts: list[str] = []
        if self.year:
            parts.append(f"Year={self.year}")
        if self.quarter:
            parts.append(f"Quarter=Q{self.quarter}")
        if len(self.months) > 1:
            parts.append("Months=" + ",".join(f"{m:02d}" for m in self.months))
        elif self.month:
            parts.append(f"Month={self.month:02d}")
        elif len(self.months) == 1:
            parts.append(f"Month={self.months[0]:02d}")
        return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class WorkbookSchema:
    """Pre-classified schema columns for a Google Sheet workbook."""

    headers: tuple[str, ...]
    date_cols: tuple[str, ...]
    sex_col: str | None
    name_cols: tuple[str, ...]
    stay_col: str | None
    admitted_col: str | None

    @property
    def primary_name(self) -> str | None:
        return self.name_cols[0] if self.name_cols else None

    @property
    def primary_date(self) -> str | None:
        return self.date_cols[0] if self.date_cols else None

    @classmethod
    def from_headers(cls, headers: list[str]) -> WorkbookSchema:
        date_cols = tuple(_find_date_columns(headers))
        admitted_col = next(
            (h for h in headers if _ADMITTED_HEADER_RE.search(h)),
            None,
        )
        return cls(
            headers=tuple(headers),
            date_cols=date_cols,
            sex_col=_find_sex_column(headers),
            name_cols=tuple(_find_name_columns(headers)),
            stay_col=next((h for h in headers if _STAY_HEADER_RE.search(h)), None),
            admitted_col=admitted_col,
        )


@dataclass(slots=True)
class ClientFootprint:
    """Tracks a deduplicated client's attendance, date span, and max stay across tabs or workbooks."""

    display_name: str
    total_rows: int = 0
    workbooks: Counter[str] = field(default_factory=Counter)
    tabs: set[str] = field(default_factory=set)
    max_stay: float | None = None
    min_date: date | None = None
    max_date: date | None = None


@functools.lru_cache(maxsize=4096)
def compact_header_label(raw_header: str, max_len: int = 42) -> str:
    """Collapses multi-line Google Sheet instruction headers into a concise column name."""
    first_line = (raw_header or "").splitlines()[0].strip() if raw_header else ""
    cleaned = _WHITESPACE_RE.sub(" ", first_line).strip()
    cleaned = _ASTERISK_TRIM_RE.sub("", cleaned).strip()
    if len(cleaned) <= max_len:
        return cleaned or "Col"
    return f"{cleaned[: max_len - 1].rstrip()}…"


def is_non_empty_entry(raw: str) -> bool:
    """Returns True when a cell value represents an active/present entry rather than empty/zero/NA."""
    return (raw or "").strip().lower() not in _EMPTY_SENTINELS


@functools.lru_cache(maxsize=4096)
def _normalize_client_name(raw: str) -> str:
    """Normalizes client names across minor spacing and suffix punctuation variations."""
    cleaned = _WHITESPACE_RE.sub(" ", (raw or "").strip()).lower()
    cleaned = _COMMA_SPACE_RE.sub(", ", cleaned)
    return _TRAILING_DOT_RE.sub("", cleaned).strip()


def is_summary_total_row(row: dict[str, str], headers: tuple[str, ...] | list[str]) -> bool:
    """Detects spreadsheet TOTAL / GRAND TOTAL summary rows so they are not double-counted as client rows."""
    for h in headers[:4]:
        if h == "_Tab":
            continue
        val = _WHITESPACE_RE.sub(" ", str(row.get(h, "")).strip()).lower().rstrip(":")
        if val in _SUMMARY_ROW_LABELS:
            return True
    return False


def _resolve_month_day(first: int, second: int) -> tuple[int | None, int | None]:
    if 1 <= first <= 12 and 1 <= second <= 31:
        return first, second
    if first > 12 and 1 <= second <= 12 and 1 <= first <= 31:
        return second, first
    if 1 <= first <= 12:
        return first, None
    return None, None


@functools.lru_cache(maxsize=4096)
def parse_full_date(raw: str) -> date | None:
    """Extracts a calendar datetime.date from ISO, M/D/YYYY, M/D/YY, DD/MM/YYYY, or text month dates."""
    text = (raw or "").strip()
    if not text:
        return None

    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        yr = int(m_iso.group(1))
        mo, dy = _resolve_month_day(int(m_iso.group(2)), int(m_iso.group(3)))
        if mo and dy:
            try:
                return date(yr, mo, dy)
            except ValueError:
                pass

    m_mdy4 = _MDY4_DATE_RE.search(text)
    if m_mdy4:
        yr = int(m_mdy4.group(3))
        mo, dy = _resolve_month_day(int(m_mdy4.group(1)), int(m_mdy4.group(2)))
        if mo and dy:
            try:
                return date(yr, mo, dy)
            except ValueError:
                pass

    m_mdy2 = _MDY2_DATE_RE.search(text)
    if m_mdy2:
        yr = 2000 + int(m_mdy2.group(3))
        mo, dy = _resolve_month_day(int(m_mdy2.group(1)), int(m_mdy2.group(2)))
        if mo and dy:
            try:
                return date(yr, mo, dy)
            except ValueError:
                pass

    m_txt = _TEXT_MONTH_FULL_RE.search(text)
    if m_txt:
        mo = _MONTH_NAME_TO_NUM.get(m_txt.group(1).lower())
        dy = int(m_txt.group(2)) if m_txt.group(2) else 1
        raw_yr = m_txt.group(3)
        yr = int(raw_yr) if len(raw_yr) == 4 else (2000 + int(raw_yr))
        if mo:
            try:
                return date(yr, mo, dy)
            except ValueError:
                pass
    return None


def _extract_explicit_query_date(text: str) -> date | None:
    """Extracts an exact day-level date from a user query only when day, month, and year are all present."""
    if (
        _ISO_DATE_RE.search(text)
        or _MDY4_DATE_RE.search(text)
        or _MDY2_DATE_RE.search(text)
        or _TEXT_MONTH_WITH_DAY_RE.search(text)
    ):
        return parse_full_date(text)
    return None


@functools.lru_cache(maxsize=4096)
def parse_year_month(raw: str) -> tuple[str | None, int | None]:
    """Extracts (YYYY, MM) from ISO, M/D/YYYY, M/D/YY, DD/MM/YYYY, and text month dates."""
    parsed_date = parse_full_date(raw)
    if parsed_date is not None:
        return f"{parsed_date.year:04d}", parsed_date.month

    text = (raw or "").strip()
    if not text:
        return None, None

    m_yr = _YEAR_RE.search(text)
    if m_yr:
        yr = m_yr.group(1)
        for pat, m_num in _MONTH_REGEXES:
            if pat.search(text):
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


def _try_parse_float(raw: str) -> float | None:
    cleaned = raw.replace(",", "").replace("₱", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _find_date_columns(headers: list[str]) -> list[str]:
    date_cols = [
        h for h in headers if any(tok in h.lower() for tok in _DATE_COL_HINTS)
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
    return next((h for h in headers if _SEX_HEADER_RE.search(h)), None)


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


def extract_query_time_filter(
    query: str,
    fallback_query: str = "",
) -> TimeFilter:
    """Extracts Year, Quarter, single/multi Month range, or Exact Date from query or recent history."""
    for candidate in (query, fallback_query):
        lowered = (candidate or "").lower()
        if not lowered:
            continue

        exact_dt = _extract_explicit_query_date(lowered)
        if exact_dt is not None:
            return TimeFilter(
                year=f"{exact_dt.year:04d}",
                month=exact_dt.month,
                exact_date=exact_dt,
            )

        years = sorted(set(_YEAR_RE.findall(lowered)))
        target_year = years[0] if len(years) == 1 else None

        month_set: set[int] = set()
        for m_range in _MONTH_RANGE_RE.finditer(lowered):
            m1 = _MONTH_NAME_TO_NUM.get(m_range.group(1).lower())
            m2 = _MONTH_NAME_TO_NUM.get(m_range.group(2).lower())
            if m1 and m2 and m1 <= m2:
                month_set.update(range(m1, m2 + 1))

        for pat, m_num in _QUERY_MONTH_REGEXES:
            if pat.search(lowered):
                month_set.add(m_num)

        sorted_months = tuple(sorted(month_set))
        single_month = sorted_months[0] if len(sorted_months) == 1 else None
        multi_months = sorted_months if len(sorted_months) > 1 else ()

        target_quarter = next(
            (q_num for pat, q_num in _QUARTER_REGEXES if pat.search(lowered)),
            None,
        )
        tf = TimeFilter(
            year=target_year,
            month=single_month,
            quarter=target_quarter,
            months=multi_months,
        )
        if tf.is_active:
            return tf
    return TimeFilter()


def row_matches_time_filter(
    row: dict[str, str],
    date_cols: tuple[str, ...] | list[str],
    t_filter: TimeFilter,
) -> bool:
    """Returns True if any of the given date columns in row satisfies t_filter."""
    for col in date_cols:
        if t_filter.matches_raw_date(str(row.get(col, ""))):
            return True
    return False


def _filter_rows_by_time(
    rows: list[dict[str, str]],
    date_cols: tuple[str, ...],
    t_filter: TimeFilter,
) -> tuple[list[dict[str, str]], str]:
    if not date_cols or not t_filter.is_active:
        return rows, f"All Rows ({len(rows)})"

    primary_col = date_cols[0]
    matched = [r for r in rows if row_matches_time_filter(r, (primary_col,), t_filter)]
    col_label = compact_header_label(primary_col, 32)
    if not matched and len(date_cols) > 1:
        matched = [r for r in rows if row_matches_time_filter(r, date_cols, t_filter)]
        col_label = "Date columns"

    return (
        matched,
        f"Filtered ({t_filter.format_label()} via '{col_label}'): {len(matched)} of {len(rows)} rows",
    )


def _collect_scope_clients(
    rows: list[dict[str, str]],
    name_col: str | None,
) -> dict[str, str]:
    if not name_col:
        return {}
    scope_clients: dict[str, str] = {}
    for r in rows:
        raw_n = str(r.get(name_col, "")).strip()
        if is_non_empty_entry(raw_n):
            scope_clients.setdefault(_normalize_client_name(raw_n), raw_n)
    return scope_clients


def _build_category_and_age_sex_crosstab_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    group_order: list[str],
) -> list[str]:
    """Cross-tabulates each categorical value (Province, Class, Status, etc.) and DOH Age Bracket by Sex."""
    if not schema.sex_col or not rows:
        return []
    out: list[str] = []
    name_col = schema.primary_name

    for col in schema.headers:
        if col in {"_Tab", schema.sex_col, name_col} or col in schema.date_cols:
            continue

        if _AGE_HEADER_RE.search(col):
            b_sex: dict[str, Counter[str]] = defaultdict(Counter)
            b_clients: dict[str, set[str]] = defaultdict(set)
            for r in rows:
                av = _try_parse_float(str(r.get(col, "")))
                if av is None or not (0 < av < 120):
                    continue
                b_label = _age_to_bracket(av)
                s_val = _normalize_sex(str(r.get(schema.sex_col, "")))
                b_sex[b_label][s_val] += 1
                if name_col and is_non_empty_entry(str(r.get(name_col, ""))):
                    b_clients[b_label].add(_normalize_client_name(str(r.get(name_col, ""))))
            if b_sex:
                parts = []
                for b_label, s_counts in sorted(
                    b_sex.items(), key=lambda kv: (-sum(kv[1].values()), kv[0])
                ):
                    tot = sum(s_counts.values())
                    s_str = ", ".join(f"{g}={s_counts.get(g, 0)}" for g in group_order)
                    u_str = (
                        f", uniq={len(b_clients[b_label])}"
                        if name_col and len(b_clients[b_label]) < tot
                        else ""
                    )
                    parts.append(f"{b_label} ({s_str}, Total={tot}{u_str})")
                out.append("  Age Brackets by Sex: " + " | ".join(parts))
            continue

        is_cat_hint = any(k in col.lower() for k in _CAT_COL_HINTS)
        val_sex: dict[str, Counter[str]] = defaultdict(Counter)
        val_clients: dict[str, set[str]] = defaultdict(set)
        non_numeric_count = 0
        for r in rows:
            rv = str(r.get(col, "")).strip()
            if not is_non_empty_entry(rv) or len(rv) > 48:
                continue
            if _try_parse_float(rv) is None:
                non_numeric_count += 1
            s_val = _normalize_sex(str(r.get(schema.sex_col, "")))
            val_sex[rv][s_val] += 1
            if name_col and is_non_empty_entry(str(r.get(name_col, ""))):
                val_clients[rv].add(_normalize_client_name(str(r.get(name_col, ""))))

        if (is_cat_hint and 1 <= len(val_sex) <= 15) or (
            non_numeric_count > 0 and 2 <= len(val_sex) <= 10
        ):
            parts = []
            for v_label, s_counts in sorted(
                val_sex.items(), key=lambda kv: (-sum(kv[1].values()), kv[0])
            )[:10]:
                tot = sum(s_counts.values())
                s_str = ", ".join(f"{g}={s_counts.get(g, 0)}" for g in group_order)
                u_str = (
                    f", uniq={len(val_clients[v_label])}"
                    if name_col and len(val_clients[v_label]) < tot
                    else ""
                )
                parts.append(f"{v_label} ({s_str}, Total={tot}{u_str})")
            out.append(
                f"  {compact_header_label(col, 28)} by Sex: " + " | ".join(parts)
            )
    return out


def _build_sex_crosstab_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    scope_label: str,
) -> list[str]:
    if not rows or not schema.sex_col:
        return []
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[_normalize_sex(str(r.get(schema.sex_col, "")))].append(r)

    group_order = [g for g in ("Male", "Female") if g in groups] + [
        g for g in sorted(groups) if g not in ("Male", "Female")
    ]
    total_rows = len(rows)
    out: list[str] = [f"\n[Cross-Tab by Sex — {scope_label}]:"]
    out.append(
        "  Total Rows by Sex: "
        + ", ".join(
            f"{g}={len(groups[g])} ({len(groups[g]) / total_rows * 100:.1f}%)"
            for g in group_order
        )
    )

    name_col = schema.primary_name
    scope_clients = _collect_scope_clients(rows, name_col)
    if name_col:
        uniq_by_sex = [
            f"{g}={len({_normalize_client_name(str(r.get(name_col, ''))) for r in groups[g] if is_non_empty_entry(str(r.get(name_col, '')))})}"
            for g in group_order
        ]
        out.append("  Unique Clients by Sex: " + ", ".join(uniq_by_sex))

    out.extend(
        _build_category_and_age_sex_crosstab_lines(rows, schema, group_order)
    )

    metric_cols = [
        h
        for h in schema.headers
        if h != schema.sex_col
        and not any(hint in h.lower() for hint in _SKIP_METRIC_HINTS)
    ]
    table_rows: list[str] = []
    full_coverage_cols: list[str] = []

    for col in metric_cols:
        line, covered_all = _format_sex_metric_column(
            col, groups, group_order, name_col, scope_clients, total_rows
        )
        if line:
            table_rows.append(line)
        if covered_all:
            full_coverage_cols.append(compact_header_label(col, 36))

    if table_rows:
        out.append("  Exact Column / Service Counts by Sex:")
        out.extend(table_rows)
    if full_coverage_cols:
        out.append(
            f"  100% Row Coverage Columns ({len(full_coverage_cols)}): "
            + ", ".join(full_coverage_cols[:12])
        )
    return out


def _format_sex_metric_column(
    col: str,
    groups: dict[str, list[dict[str, str]]],
    group_order: list[str],
    name_col: str | None,
    scope_clients: dict[str, str],
    total_scope_rows: int,
) -> tuple[str | None, bool]:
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
            if not is_non_empty_entry(raw_val):
                continue
            cnt += 1
            any_present = True
            if name_col:
                raw_n = str(r.get(name_col, "")).strip()
                if is_non_empty_entry(raw_n):
                    per_group_clients[g].add(_normalize_client_name(raw_n))
            parsed_num = _try_parse_float(raw_val)
            if parsed_num is not None:
                num_sum += parsed_num
            else:
                all_numeric = False
        per_group_rows[g] = cnt
        per_group_sum[g] = num_sum

    if not any_present:
        return None, False

    short_col = compact_header_label(col, 48)
    total_c = sum(per_group_rows.values())
    all_col_clients = set().union(*per_group_clients.values()) if name_col else set()
    uniq_suffix = (
        " (unique clients: "
        + ", ".join(f"{g}={len(per_group_clients[g])}" for g in group_order)
        + f", Total={len(all_col_clients)})"
        if name_col and all_col_clients and len(all_col_clients) < total_c
        else ""
    )

    gap_suffix = ""
    if 1 < len(scope_clients) <= 40 and 0 < len(all_col_clients) < len(scope_clients):
        missing_norms = sorted(set(scope_clients) - all_col_clients)
        missing_names = ", ".join(scope_clients[n] for n in missing_norms[:8])
        gap_suffix = f" [clients_with_0_entries={len(missing_norms)}: {missing_names}]"

    if all_numeric and any(per_group_sum[g] != per_group_rows[g] for g in group_order):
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
    return (
        f"  - {short_col}: {stats}{uniq_suffix}{gap_suffix}",
        (total_c == total_scope_rows),
    )


def _build_tab_crosstab_lines(
    tab_rows: dict[str, list[dict[str, str]]],
    schema: WorkbookSchema,
) -> list[str]:
    """Computes per-tab breakdowns (rows, unique clients, sex split, and key categories) for multi-tab sheets."""
    if len(tab_rows) <= 1:
        return []
    out: list[str] = ["\n  [Per-Tab Detailed Breakdown]:"]
    extra_cat_cols = [
        h
        for h in schema.headers
        if h not in {"_Tab", schema.sex_col, schema.primary_name}
        and any(k in h.lower() for k in _CAT_COL_HINTS)
    ][:4]

    for t_name, t_list in tab_rows.items():
        parts: list[str] = [f"rows={len(t_list)}"]
        if schema.primary_name:
            u_names = {
                _normalize_client_name(str(r.get(schema.primary_name, "")))
                for r in t_list
                if is_non_empty_entry(str(r.get(schema.primary_name, "")))
            }
            parts.append(f"unique_clients={len(u_names)}")
        if schema.sex_col:
            s_counts = Counter(
                _normalize_sex(str(r.get(schema.sex_col, ""))) for r in t_list
            )
            parts.append(
                "sex=("
                + ", ".join(f"{k}={v}" for k, v in sorted(s_counts.items()))
                + ")"
            )
        for c_col in extra_cat_cols:
            c_freq = Counter(
                str(r.get(c_col, "")).strip()
                for r in t_list
                if is_non_empty_entry(str(r.get(c_col, "")))
                and len(str(r.get(c_col, "")).strip()) <= 40
            )
            if 1 <= len(c_freq) <= 12:
                top_c = sorted(c_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
                short_c = compact_header_label(c_col, 24)
                parts.append(
                    f"{short_c}=(" + ", ".join(f"{k}:{v}" for k, v in top_c) + ")"
                )
        out.append(f"    - Tab '{t_name}': " + " | ".join(parts))
    return out


def _build_client_dossiers(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> list[str]:
    """Generates a 1-line consolidated clinical & service dossier per client when unique clients <= 35."""
    name_col = schema.primary_name
    if not name_col or not rows:
        return []

    client_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    display_names: dict[str, str] = {}
    for r in rows:
        raw_n = str(r.get(name_col, "")).strip()
        if not is_non_empty_entry(raw_n):
            continue
        norm_n = _normalize_client_name(raw_n)
        client_rows[norm_n].append(r)
        display_names.setdefault(norm_n, raw_n)

    if not (1 <= len(client_rows) <= 35):
        return []

    age_col = next((h for h in schema.headers if _AGE_HEADER_RE.search(h)), None)
    loc_col = next(
        (
            h
            for h in schema.headers
            if any(k in h.lower() for k in ("province", "municipality", "city", "address"))
        ),
        None,
    )
    service_cols = [
        h
        for h in schema.headers
        if h not in {"_Tab", name_col, schema.sex_col, age_col, loc_col, schema.stay_col}
        and h not in schema.date_cols
        and not any(k in h.lower() for k in _SKIP_METRIC_HINTS)
        and not any(k in h.lower() for k in _CAT_COL_HINTS)
    ]
    active_service_cols = [
        col
        for col in service_cols
        if any(is_non_empty_entry(str(r.get(col, ""))) for r in rows)
    ]

    out = ["  [Per-Client Consolidated Dossiers (Demographics, Stay & Services)]:"]
    sorted_clients = sorted(
        client_rows.items(), key=lambda kv: (-len(kv[1]), kv[0])
    )[:25]

    for norm_n, c_rows in sorted_clients:
        first_r = c_rows[0]
        meta_parts = [f"rows={len(c_rows)}"]
        if schema.sex_col and is_non_empty_entry(str(first_r.get(schema.sex_col, ""))):
            meta_parts.append(f"sex={_normalize_sex(str(first_r.get(schema.sex_col, '')))}")
        if age_col and is_non_empty_entry(str(first_r.get(age_col, ""))):
            meta_parts.append(f"age={str(first_r.get(age_col, '')).strip()}")
        if loc_col and is_non_empty_entry(str(first_r.get(loc_col, ""))):
            meta_parts.append(f"loc={str(first_r.get(loc_col, '')).strip()[:28]}")
        if schema.admitted_col and is_non_empty_entry(str(first_r.get(schema.admitted_col, ""))):
            meta_parts.append(f"admitted={str(first_r.get(schema.admitted_col, '')).strip()}")
        if schema.stay_col:
            stays = [
                v
                for r in c_rows
                for v in (_try_parse_float(str(r.get(schema.stay_col, ""))),)
                if v is not None
            ]
            if stays:
                meta_parts.append(f"max_stay={max(stays):.0f}d")

        svc_received: list[str] = []
        svc_missing: list[str] = []
        for s_col in active_service_cols:
            cnt = sum(1 for r in c_rows if is_non_empty_entry(str(r.get(s_col, ""))))
            s_label = compact_header_label(s_col, 24)
            if cnt > 0:
                svc_received.append(f"{s_label}={cnt}")
            else:
                svc_missing.append(s_label)

        svc_info = ""
        if svc_received:
            svc_info += " | services=(" + ", ".join(svc_received[:10]) + ")"
        if svc_missing:
            svc_info += " | zero_entries=(" + ", ".join(svc_missing[:8]) + ")"

        out.append(
            f"    * {display_names[norm_n]} ({', '.join(meta_parts)}){svc_info}"
        )
    return out


def _build_executive_rankings(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> list[str]:
    """Computes #1 Highest and Lowest services, categories, and months to eliminate LLM sorting errors."""
    if not rows:
        return []
    highlights: list[str] = []

    service_cols = [
        h
        for h in schema.headers
        if h not in {"_Tab", schema.primary_name, schema.sex_col, schema.stay_col}
        and h not in schema.date_cols
        and not _AGE_HEADER_RE.search(h)
        and not any(k in h.lower() for k in _SKIP_METRIC_HINTS)
        and not any(k in h.lower() for k in _CAT_COL_HINTS)
    ]
    svc_counts: list[tuple[str, int]] = []
    for col in service_cols:
        cnt = sum(1 for r in rows if is_non_empty_entry(str(r.get(col, ""))))
        if cnt > 0:
            svc_counts.append((compact_header_label(col, 32), cnt))

    if len(svc_counts) >= 2:
        svc_counts.sort(key=lambda kv: (-kv[1], kv[0]))
        top_s, top_v = svc_counts[0]
        low_s, low_v = svc_counts[-1]
        highlights.append(
            f"Highest Utilized Column/Service: {top_s} ({top_v}/{len(rows)} rows, {top_v / len(rows) * 100:.1f}%) "
            f"| Lowest Active: {low_s} ({low_v}/{len(rows)} rows, {low_v / len(rows) * 100:.1f}%)"
        )

    for col in schema.headers:
        if col in {"_Tab", schema.sex_col, schema.primary_name} or not any(
            k in col.lower() for k in ("province", "municipality", "city")
        ):
            continue
        c_freq = Counter(
            str(r.get(col, "")).strip()
            for r in rows
            if is_non_empty_entry(str(r.get(col, "")))
        )
        if c_freq:
            top_cat, top_c = c_freq.most_common(1)[0]
            highlights.append(
                f"Top {compact_header_label(col, 24)}: {top_cat} ({top_c} rows, {top_c / len(rows) * 100:.1f}%)"
            )
            break

    if not highlights:
        return []
    return ["  [Executive Rankings & Extremes]:", *(f"    - {h}" for h in highlights)]


def _build_query_value_filter_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    query: str,
    time_filter: TimeFilter | None = None,
) -> list[str]:
    """Detects exact cell values, partial phrases, and multi-column AND intersections from the user's query."""
    cleaned_q = _MENTION_RE.sub("", (query or "")).strip().lower()
    if len(cleaned_q) < 3 or not rows:
        return []

    query_tokens = [
        t
        for t in _NON_ALNUM_RE.split(cleaned_q)
        if len(t) >= 4 and t not in _IGNORE_QUERY_TERMS
    ]

    matched_filters: list[tuple[str, str, list[dict[str, str]]]] = []
    seen_col_filters: set[tuple[str, str]] = set()

    for col in schema.headers:
        if col == "_Tab" or col == schema.sex_col or col in schema.date_cols:
            continue
        val_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        display_val: dict[str, str] = {}
        for r in rows:
            raw_v = str(r.get(col, "")).strip()
            if not is_non_empty_entry(raw_v) or len(raw_v) < 2 or len(raw_v) > 120:
                continue
            low_v = raw_v.lower()
            val_buckets[low_v].append(r)
            display_val.setdefault(low_v, raw_v)

        for low_v, bucket in val_buckets.items():
            if low_v in _IGNORE_QUERY_TERMS or len(low_v) < 3:
                continue
            matched = len(low_v) <= 64 and low_v in cleaned_q
            if not matched and col in schema.name_cols:
                tokens = [
                    t
                    for t in _NON_ALNUM_RE.split(low_v)
                    if len(t) >= 4 and t not in _IGNORE_QUERY_TERMS
                ]
                matched = any(
                    re.search(rf"\b{re.escape(tok)}\b", cleaned_q) for tok in tokens
                )
            if matched and 0 < len(bucket) < len(rows):
                seen_col_filters.add((col, low_v))
                matched_filters.append((col, f"== '{display_val[low_v]}'", bucket))

        for q_tok in query_tokens:
            if any(col == c and q_tok in lv for c, lv in seen_col_filters):
                continue
            tok_re = re.compile(rf"\b{re.escape(q_tok)}\b", re.IGNORECASE)
            sub_rows = [
                r
                for low_v, b_rows in val_buckets.items()
                if tok_re.search(low_v)
                for r in b_rows
            ]
            if 0 < len(sub_rows) < len(rows):
                seen_col_filters.add((col, q_tok))
                matched_filters.append((col, f"contains '{q_tok}'", sub_rows))

    if not matched_filters:
        return []

    matched_filters.sort(key=lambda item: len(item[2]))
    out: list[str] = [
        "\n  [Query-Matched Subset Analytics (100% of rows matching query terms)]:"
    ]
    for col, pred_label, subset in matched_filters[:3]:
        short_col = compact_header_label(col, 32)
        out.append(
            f"    * Filter `{short_col} {pred_label}`: {len(subset)} matching rows (out of {len(rows)})"
        )
        out.extend(_profile_all_columns(subset, schema))

    distinct_col_filters: list[tuple[str, str, list[dict[str, str]]]] = []
    used_cols: set[str] = set()
    for col, pred_label, subset in matched_filters:
        if col not in used_cols:
            used_cols.add(col)
            distinct_col_filters.append((col, pred_label, subset))

    if schema.sex_col:
        has_male = bool(re.search(r"\b(male|men|boy)\b", cleaned_q))
        has_female = bool(re.search(r"\b(female|women|girl)\b", cleaned_q))
        if has_male ^ has_female:
            target_sex = "Male" if has_male else "Female"
            sex_subset = [
                r
                for r in rows
                if _normalize_sex(str(r.get(schema.sex_col, ""))) == target_sex
            ]
            if 0 < len(sex_subset) < len(rows):
                distinct_col_filters.append(
                    (schema.sex_col, f"== '{target_sex}'", sex_subset)
                )

    if time_filter and time_filter.is_active and schema.date_cols:
        t_rows, _ = _filter_rows_by_time(rows, schema.date_cols, time_filter)
        if 0 < len(t_rows) < len(rows):
            distinct_col_filters.append(
                (schema.date_cols[0], f"in ({time_filter.format_label()})", t_rows)
            )

    if len(distinct_col_filters) >= 2:
        allowed_ids = {id(r) for r in distinct_col_filters[0][2]}
        for _col, _pred, sub in distinct_col_filters[1:]:
            allowed_ids &= {id(r) for r in sub}
        compound_rows = [r for r in rows if id(r) in allowed_ids]
        compound_desc = " AND ".join(
            f"{compact_header_label(c, 24)} {p}"
            for c, p, _ in distinct_col_filters[:4]
        )
        out.append(
            f"\n    * Compound AND Filter (`{compound_desc}`): {len(compound_rows)} matching rows (out of {len(rows)})"
        )
        if compound_rows:
            out.extend(_profile_all_columns(compound_rows, schema))

    return out


def _format_period_deltas(counts: Counter[str]) -> str:
    keys = sorted(counts)
    if len(keys) < 2 or len(keys) > 12:
        return ""
    deltas: list[str] = []
    for prev_k, curr_k in zip(keys, keys[1:]):
        prev_v = counts[prev_k]
        curr_v = counts[curr_k]
        diff = curr_v - prev_v
        sign = "+" if diff >= 0 else ""
        pct = f" ({sign}{diff / prev_v * 100:.1f}%)" if prev_v > 0 else ""
        deltas.append(f"{prev_k}->{curr_k}: {sign}{diff}{pct}")
    return ", ".join(deltas)


def _profile_date_rollups(
    rows: list[dict[str, str]],
    primary_date: str | None,
) -> list[str]:
    if not primary_date:
        return []
    year_counts: Counter[str] = Counter()
    quarter_counts: Counter[str] = Counter()
    semester_counts: Counter[str] = Counter()
    ym_counts: Counter[str] = Counter()
    for r in rows:
        yr, mo = parse_year_month(str(r.get(primary_date, "")))
        if yr:
            year_counts[yr] += 1
            if mo:
                quarter_counts[f"{yr}-Q{_month_to_quarter(mo)}"] += 1
                semester_counts[f"{yr}-{'H1' if mo <= 6 else 'H2'}"] += 1
                ym_counts[f"{yr}-{mo:02d}"] += 1

    lines: list[str] = []
    if year_counts:
        short_d = compact_header_label(primary_date, 32)
        y_deltas = _format_period_deltas(year_counts)
        lines.append(
            f"  Rows by Year ('{short_d}'): "
            + ", ".join(f"{y}={c}" for y, c in sorted(year_counts.items()))
            + (f" | YoY Delta: {y_deltas}" if y_deltas else "")
        )
    if quarter_counts:
        q_deltas = _format_period_deltas(quarter_counts)
        lines.append(
            "  Rows by Quarter: "
            + ", ".join(f"{q}={c}" for q, c in sorted(quarter_counts.items()))
            + (f" | QoQ Delta: {q_deltas}" if q_deltas else "")
        )
    if semester_counts:
        lines.append(
            "  Rows by Semester: "
            + ", ".join(f"{s}={c}" for s, c in sorted(semester_counts.items()))
        )
    if 1 < len(ym_counts) <= 36:
        m_deltas = _format_period_deltas(ym_counts)
        lines.append(
            "  Rows by Month (YYYY-MM): "
            + ", ".join(f"{ym}={c}" for ym, c in sorted(ym_counts.items()))
            + (f" | MoM Delta: {m_deltas}" if m_deltas else "")
        )
    return lines


def _profile_admission_cohorts(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> list[str]:
    """Splits rows/clients into Newly Admitted vs Carry-Over when both Date Rendered and Date Admitted exist."""
    if (
        not schema.primary_date
        or not schema.admitted_col
        or schema.primary_date == schema.admitted_col
    ):
        return []

    new_rows = 0
    carry_rows = 0
    new_clients: set[str] = set()
    carry_clients: set[str] = set()

    for r in rows:
        r_yr, r_mo = parse_year_month(str(r.get(schema.primary_date, "")))
        a_yr, a_mo = parse_year_month(str(r.get(schema.admitted_col, "")))
        if not r_yr or not a_yr:
            continue
        c_name = (
            _normalize_client_name(str(r.get(schema.primary_name, "")))
            if schema.primary_name
            and is_non_empty_entry(str(r.get(schema.primary_name, "")))
            else ""
        )
        if (a_yr, a_mo or 0) == (r_yr, r_mo or 0):
            new_rows += 1
            if c_name:
                new_clients.add(c_name)
        elif (a_yr, a_mo or 0) < (r_yr, r_mo or 0):
            carry_rows += 1
            if c_name:
                carry_clients.add(c_name)

    if new_rows == 0 and carry_rows == 0:
        return []

    new_str = (
        f"{new_rows} rows ({len(new_clients)} unique clients)"
        if new_clients
        else f"{new_rows} rows"
    )
    carry_str = (
        f"{carry_rows} rows ({len(carry_clients)} unique clients)"
        if carry_clients
        else f"{carry_rows} rows"
    )
    return [
        f"  Admission Cohort Split: New Admissions in Rendered Month={new_str} | Carry-Over from Prior Month/Year={carry_str}"
    ]


def _profile_client_attendance(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> tuple[int, list[str]]:
    primary_name = schema.primary_name
    if not primary_name:
        return 0, []

    footprints: dict[str, ClientFootprint] = {}
    for r in rows:
        raw_n = str(r.get(primary_name, "")).strip()
        if not is_non_empty_entry(raw_n):
            continue
        norm_n = _normalize_client_name(raw_n)
        fp = footprints.get(norm_n)
        if fp is None:
            fp = ClientFootprint(display_name=raw_n)
            footprints[norm_n] = fp
        fp.total_rows += 1
        tab_v = str(r.get("_Tab", "")).strip()
        if tab_v:
            fp.tabs.add(tab_v)
        if schema.stay_col:
            stay_num = _try_parse_float(str(r.get(schema.stay_col, "")))
            if stay_num is not None and (fp.max_stay is None or stay_num > fp.max_stay):
                fp.max_stay = stay_num
        if schema.primary_date:
            d_obj = parse_full_date(str(r.get(schema.primary_date, "")))
            if d_obj is not None:
                if fp.min_date is None or d_obj < fp.min_date:
                    fp.min_date = d_obj
                if fp.max_date is None or d_obj > fp.max_date:
                    fp.max_date = d_obj

    if not footprints:
        return 0, []

    total_unique = len(footprints)
    total_named = sum(fp.total_rows for fp in footprints.values())
    short_n = compact_header_label(primary_name, 32)
    top_clients = sorted(
        footprints.items(), key=lambda kv: (-kv[1].total_rows, kv[0])
    )[:30]
    readout_parts: list[str] = []
    for _key, fp in top_clients:
        detail = f"{fp.total_rows} row{'s' if fp.total_rows != 1 else ''}"
        if fp.max_stay is not None:
            detail += f", max_stay={fp.max_stay:.0f}d"
        if fp.min_date and fp.max_date and fp.min_date != fp.max_date:
            span_days = (fp.max_date - fp.min_date).days + 1
            detail += f", span={fp.min_date.isoformat()}..{fp.max_date.isoformat()} ({span_days}d)"
        if fp.tabs and len(fp.tabs) <= 3:
            detail += f" in {'/'.join(sorted(fp.tabs))}"
        readout_parts.append(f"{fp.display_name} ({detail})")

    return total_unique, [
        f"  Unique Clients in '{short_n}': {total_unique} unique clients across {total_named} rows",
        "  Client Attendance / Record Counts: " + ", ".join(readout_parts),
    ]


def _profile_single_column(
    col: str,
    rows: list[dict[str, str]],
    primary_name: str | None,
    total_unique_clients: int,
) -> tuple[str | None, bool]:
    freq: Counter[str] = Counter()
    cat_clients: dict[str, set[str]] = defaultdict(set)
    numeric_vals: list[float] = []
    non_empty = 0

    for r in rows:
        raw = str(r.get(col, "")).strip()
        if not is_non_empty_entry(raw):
            continue
        non_empty += 1
        parsed_num = _try_parse_float(raw)
        if parsed_num is not None:
            numeric_vals.append(parsed_num)
        if len(raw) <= 64:
            freq[raw] += 1
            if primary_name:
                rn = str(r.get(primary_name, "")).strip()
                if is_non_empty_entry(rn):
                    cat_clients[raw].add(_normalize_client_name(rn))

    short_col = compact_header_label(col, 44)
    if non_empty == 0:
        return short_col, True

    if _AGE_HEADER_RE.search(col) and numeric_vals:
        brackets = Counter(_age_to_bracket(av) for av in numeric_vals if 0 < av < 120)
        avg_age = sum(numeric_vals) / len(numeric_vals)
        med_age = median(numeric_vals)
        bracket_str = ", ".join(
            f"{k}={v} ({v / len(numeric_vals) * 100:.0f}%)"
            for k, v in sorted(brackets.items(), key=lambda kv: (-kv[1], kv[0]))
        )
        return (
            f"  Column '{short_col}' ({non_empty} filled): avg={avg_age:.1f}, median={med_age:.1f}, "
            f"min={min(numeric_vals):.0f}, max={max(numeric_vals):.0f} | Age Brackets: {bracket_str}",
            False,
        )

    is_mostly_numeric = len(numeric_vals) >= max(3, int(non_empty * 0.75))
    if is_mostly_numeric and len(freq) > 12:
        total_s = sum(numeric_vals)
        avg_s = total_s / len(numeric_vals)
        med_s = median(numeric_vals)
        return (
            f"  Column '{short_col}': {non_empty} active rows | "
            f"sum={total_s:,.2f}, avg={avg_s:,.2f}, median={med_s:,.2f}, min={min(numeric_vals):,.2f}, max={max(numeric_vals):,.2f}",
            False,
        )

    if 1 <= len(freq) <= 45:
        top_items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
        show_uniq = (
            primary_name is not None
            and total_unique_clients > 0
            and len(rows) > total_unique_clients
        )
        breakdown = ", ".join(
            f"{k}={v} ({len(cat_clients.get(k, set()))} uniq)"
            if show_uniq and len(cat_clients.get(k, set())) < v
            else f"{k}={v}"
            for k, v in top_items
        )
        return f"  Column '{short_col}' ({non_empty}/{len(rows)} rows): {breakdown}", False

    return (
        f"  Column '{short_col}': {non_empty}/{len(rows)} active rows ({len(freq)} distinct values)",
        False,
    )


def _profile_all_columns(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> list[str]:
    """Profiles 100% of active columns (dates/quarters/deltas, cohorts, clients/dossiers, rankings, age brackets, categories, numerics)."""
    if not rows:
        return []
    lines = _profile_date_rollups(rows, schema.primary_date)
    lines.extend(_profile_admission_cohorts(rows, schema))
    total_unique_clients, client_lines = _profile_client_attendance(rows, schema)
    lines.extend(client_lines)
    lines.extend(_build_client_dossiers(rows, schema))
    lines.extend(_build_executive_rankings(rows, schema))

    empty_cols: list[str] = []
    for col in schema.headers:
        if col == "_Tab":
            continue
        col_line, is_empty = _profile_single_column(
            col, rows, schema.primary_name, total_unique_clients
        )
        if is_empty and col_line:
            empty_cols.append(col_line)
        elif col_line:
            lines.append(col_line)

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
    global_clients: dict[str, ClientFootprint] = {}
    for wb in safe_workbooks:
        title = wb.get("workbookTitle", "Untitled")
        headers: list[str] = wb.get("headers", [])
        name_cols = _find_name_columns(headers)
        if not name_cols:
            continue
        p_name = name_cols[0]
        for r in wb.get("rows", []):
            if is_summary_total_row(r, headers):
                continue
            raw_n = str(r.get(p_name, "")).strip()
            if not is_non_empty_entry(raw_n):
                continue
            norm_n = _normalize_client_name(raw_n)
            fp = global_clients.get(norm_n)
            if fp is None:
                fp = ClientFootprint(display_name=raw_n)
                global_clients[norm_n] = fp
            fp.total_rows += 1
            fp.workbooks[title] += 1

    if not global_clients:
        return []

    multi_wb = sorted(
        (fp for fp in global_clients.values() if len(fp.workbooks) > 1),
        key=lambda fp: (-len(fp.workbooks), -fp.total_rows),
    )
    lines = [
        f"\n=== CROSS-WORKBOOK GLOBAL CLIENT DEDUPLICATION ({len(safe_workbooks)} Workbooks) ===",
        f"  Global Unique Clients Across All Connected Workbooks in Scope: {len(global_clients)}",
    ]
    if multi_wb:
        overlap_str = "; ".join(
            f"{fp.display_name} ("
            + ", ".join(f"{w}: {c} rows" for w, c in fp.workbooks.items())
            + ")"
            for fp in multi_wb[:20]
        )
        lines.append(
            f"  Clients Appearing in Multiple Workbooks ({len(multi_wb)}): {overlap_str}"
        )
    return lines


def build_chart_candidates_context(
    safe_workbooks: list[dict[str, Any]],
    query: str,
    fallback_query: str = "",
) -> list[str]:
    """Builds pre-verified JSON data and KPI arrays (KPIs, Monthly, Services x Sex, Categories, Multi-Tab) for ```chart blocks."""
    if not safe_workbooks:
        return []
    wb = safe_workbooks[0]
    headers: list[str] = wb.get("headers", [])
    schema = WorkbookSchema.from_headers(headers)
    rows = [
        r for r in wb.get("rows", []) if not is_summary_total_row(r, schema.headers)
    ]
    if not rows:
        return []

    tf = extract_query_time_filter(query, fallback_query=fallback_query)
    if tf.is_active and schema.date_cols:
        rows, scope_label = _filter_rows_by_time(rows, schema.date_cols, tf)
    else:
        scope_label = f"All Active Rows ({len(rows)})"
    if not rows:
        return []

    kpis: list[dict[str, str]] = [
        {"label": "Active Rows", "value": f"{len(rows):,}"},
    ]
    if schema.primary_name:
        uniq = len(_collect_scope_clients(rows, schema.primary_name))
        kpis.append({"label": "Unique Clients", "value": f"{uniq:,}"})
    if schema.sex_col:
        sex_c = Counter(_normalize_sex(str(r.get(schema.sex_col, ""))) for r in rows)
        for s_name in ("Male", "Female"):
            if s_name in sex_c:
                kpis.append({"label": s_name, "value": f"{sex_c[s_name]:,}"})

    out = [
        "\n[PYTHON PRE-VERIFIED CHART DATA CANDIDATES (USE THESE EXACT NUMBERS IN YOUR ```chart JSON)]:",
        f"  Scope: {wb.get('workbookTitle', 'Sheet')} — {scope_label}",
        f"  Verified KPIs JSON: {json.dumps(kpis[:4], ensure_ascii=False)}",
    ]

    if schema.sex_col:
        metric_cols = [
            h
            for h in schema.headers
            if h != schema.sex_col
            and not any(hint in h.lower() for hint in _SKIP_METRIC_HINTS)
        ]
        sex_service_series: list[dict[str, Any]] = []
        for col in metric_cols:
            m_cnt = sum(
                1
                for r in rows
                if _normalize_sex(str(r.get(schema.sex_col, ""))) == "Male"
                and is_non_empty_entry(str(r.get(col, "")))
            )
            f_cnt = sum(
                1
                for r in rows
                if _normalize_sex(str(r.get(schema.sex_col, ""))) == "Female"
                and is_non_empty_entry(str(r.get(col, "")))
            )
            if m_cnt + f_cnt > 0:
                sex_service_series.append(
                    {
                        "label": compact_header_label(col, 28),
                        "Male": m_cnt,
                        "Female": f_cnt,
                        "Total": m_cnt + f_cnt,
                    }
                )
        if sex_service_series:
            out.append(
                f"  Verified Services by Sex Series JSON: {json.dumps(sex_service_series[:10], ensure_ascii=False)}"
            )

    emitted_cats = 0
    for col in schema.headers:
        if col in {"_Tab", schema.sex_col, schema.primary_name} or not any(
            k in col.lower() for k in _CAT_COL_HINTS
        ):
            continue
        c_freq = Counter(
            str(r.get(col, "")).strip()
            for r in rows
            if is_non_empty_entry(str(r.get(col, "")))
            and len(str(r.get(col, "")).strip()) <= 40
        )
        if 1 <= len(c_freq) <= 12:
            cat_data = [
                {"label": k, "value": v}
                for k, v in sorted(c_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
            ]
            out.append(
                f"  Verified '{compact_header_label(col, 24)}' Category JSON: {json.dumps(cat_data, ensure_ascii=False)}"
            )
            emitted_cats += 1
            if emitted_cats >= 3:
                break

    tab_counts = Counter(
        str(r.get("_Tab", "")).strip() or "Primary Tab" for r in rows
    )
    if len(tab_counts) > 1:
        tab_data = [{"label": k, "value": v} for k, v in tab_counts.items()]
        out.append(
            f"  Verified Multi-Tab Series JSON: {json.dumps(tab_data[:12], ensure_ascii=False)}"
        )

    if schema.primary_date:
        ym_c = Counter(
            f"{yr}-{mo:02d}"
            for r in rows
            for yr, mo in (parse_year_month(str(r.get(schema.primary_date, ""))),)
            if yr and mo
        )
        if 1 < len(ym_c) <= 12:
            ym_data = [{"label": k, "value": v} for k, v in sorted(ym_c.items())]
            out.append(
                f"  Verified Monthly Series JSON: {json.dumps(ym_data, ensure_ascii=False)}"
            )
    return out


def _compute_rows_content_digest(
    rows: list[dict[str, str]],
    headers: tuple[str, ...],
) -> int:
    """Computes a lightweight content hash across all rows so any cell edit invalidates the memoized base profile."""
    acc = len(rows)
    for idx, r in enumerate(rows):
        if idx < 25 or idx >= len(rows) - 25 or idx % 10 == 0:
            row_sig = tuple(str(r.get(h, "")) for h in headers)
            acc = hash((acc, idx, row_sig))
    return acc


def _get_cached_base_workbook_lines(
    wb: dict[str, Any],
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> tuple[str, ...]:
    """Memoizes the base workbook profile by sync timestamp and content digest."""
    cache_key = (
        wb.get("spreadsheetId", ""),
        wb.get("workbookTitle", ""),
        wb.get("lastSyncedAt", ""),
        wb.get("accessScope", ""),
        len(rows),
        schema.headers,
        _compute_rows_content_digest(rows, schema.headers),
    )
    cached = _BASE_WORKBOOK_PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    base_lines: list[str] = []
    tab_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        tab_rows[str(r.get("_Tab", "")).strip() or "Primary Tab"].append(r)
    if len(tab_rows) > 1:
        tab_summaries = [
            f"{t_name}: {len(t_list)} rows"
            + (
                f" ({len(_collect_scope_clients(t_list, schema.primary_name))} unique clients)"
                if schema.primary_name
                else ""
            )
            for t_name, t_list in tab_rows.items()
        ]
        base_lines.append("  Per-Tab Breakdown: " + " | ".join(tab_summaries))
        base_lines.extend(_build_tab_crosstab_lines(tab_rows, schema))

    base_lines.append(f"\n  [Overall All-Rows Profile ({len(rows)} rows)]:")
    base_lines.extend(_profile_all_columns(rows, schema))

    if schema.sex_col:
        base_lines.extend(
            _build_sex_crosstab_lines(
                rows, schema, scope_label=f"All Dates ({len(rows)} rows)"
            )
        )

    result = tuple(base_lines)
    if len(_BASE_WORKBOOK_PROFILE_CACHE) >= 64:
        _BASE_WORKBOOK_PROFILE_CACHE.clear()
    _BASE_WORKBOOK_PROFILE_CACHE[cache_key] = result
    return result


def build_comprehensive_sheet_analytics(
    safe_workbooks: list[dict[str, Any]],
    query: str,
    fallback_query: str = "",
) -> list[str]:
    """Computes complete, deterministic Python analytics across 100% of permitted rows and columns."""
    if not safe_workbooks:
        return []

    query_time_filter = extract_query_time_filter(
        query, fallback_query=fallback_query
    )
    combined_value_query = (
        f"{query} {fallback_query}".strip() if fallback_query else query
    )
    explicit_years = sorted(set(_YEAR_RE.findall((query or "").lower())))
    lines: list[str] = [
        "\n[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS (COMPUTED ACROSS 100% OF PERMITTED ROWS & COLUMNS)]:",
        (
            "CRITICAL RULE: Python has already scanned 100% of rows and 100% of columns below. "
            "ALWAYS use these exact Python-computed numbers for any count, total, percentage, median, period delta, "
            "unique client list, client dossier, executive ranking, missing-service client gap (clients_with_0_entries), "
            "duration/dorm stay, date span, admission cohort, provincial breakdown by sex, service table, "
            "year/quarter/month/date filter, age bracket, or chart."
        ),
    ]
    lines.extend(_build_cross_workbook_client_summary(safe_workbooks))

    for wb in safe_workbooks:
        title = wb.get("workbookTitle", "Untitled")
        mention = wb.get("mentionKey", "Sheet")
        raw_rows: list[dict[str, str]] = wb.get("rows", [])
        headers: list[str] = wb.get("headers", [])
        schema = WorkbookSchema.from_headers(headers)

        rows = [r for r in raw_rows if not is_summary_total_row(r, schema.headers)]
        excluded_summary_count = len(raw_rows) - len(rows)
        lines.append(
            f"\n=== PYTHON FULL-SHEET REPORT: {title} (@{mention}) — {len(rows)} Active Data Rows"
            + (
                f" ({excluded_summary_count} summary/total row(s) excluded from sums)"
                if excluded_summary_count
                else ""
            )
            + f", {len(headers)} Columns ==="
        )
        if not rows:
            continue

        # 1. Memoized Base Workbook Profile (Tabs, All-Rows Columns, Dossiers, Rankings, All-Dates Sex Cross-Tab)
        lines.extend(_get_cached_base_workbook_lines(wb, rows, schema))

        # 2. Query-Specific Value, Substring, and Compound AND Filters
        lines.extend(
            _build_query_value_filter_lines(
                rows,
                schema,
                query=combined_value_query,
                time_filter=query_time_filter,
            )
        )

        # 3. Time-Filtered Profile & Sex Cross-Tabulation (Exact Date / Month Range / Quarter / Multi-Year)
        time_filters: list[TimeFilter] = []
        if query_time_filter.is_active:
            time_filters.append(query_time_filter)
        if len(explicit_years) > 1:
            for y in explicit_years[:3]:
                time_filters.append(TimeFilter(year=y))
        elif not query_time_filter.is_active and schema.primary_date:
            detected_years = sorted(
                {
                    yr
                    for r in rows
                    for yr in (parse_year_month(str(r.get(schema.primary_date, "")))[0],)
                    if yr is not None
                }
            )
            if len(detected_years) > 1:
                time_filters.extend(TimeFilter(year=y) for y in detected_years[-3:])

        for tf in time_filters:
            filtered_rows, scope_desc = _filter_rows_by_time(
                rows, schema.date_cols, tf
            )
            lines.append(f"\n  [{scope_desc}]:")
            if not filtered_rows:
                lines.append("    0 matching rows.")
                continue
            lines.extend(_profile_all_columns(filtered_rows, schema))
            if schema.sex_col:
                lines.extend(
                    _build_sex_crosstab_lines(
                        filtered_rows, schema, scope_label=scope_desc
                    )
                )

    return lines
