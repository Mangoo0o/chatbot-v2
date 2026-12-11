"""Pure, RBAC-safe helpers for per-person service aggregation and wide-sheet row formatting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import re
from typing import Any

from app.ml_types import sanitize_cell_label
from app.spell_normalizer import damerau_levenshtein

_OPCR_PREFIX_RE = re.compile(r"(?:^|\s)\([A-Za-z]\)\s+\S")
_OPCR_CODE_EXTRACT_RE = re.compile(r"(?:^|\s)(\([A-Za-z]\)\s+\S.*)")
_OPCR_LETTER_RE = re.compile(r"\(([A-Za-z])\)")
_TEXT_SERVICE_HEADER_RE = re.compile(
    r"\b(?:service(?:s)?\s+(?:provided|rendered|availed|given|type)|type\s+of\s+service|"
    r"all\s+services\s+availed|intervention(?:s)?|activity|activities|treatment\s+given|"
    r"procedure(?:s)?|assistance\s+provided|"
    r"(?:opd|acp|abip|abi|er|pcsu|yakap|social|program|client|patient|medical)[\s/]+(?:[\w/]+\s+)?services?|"
    r"for\s+consultation(?:/check[\s-]*up)?)\b"
    r"|^\s*(?:availed\s+)?services?(?:\s+availed)?\s*$",
    re.IGNORECASE,
)
_AGE_COL_RE = re.compile(r"\bage\b", re.IGNORECASE)
_PROGRAM_COL_RE = re.compile(r"\bprogram\b", re.IGNORECASE)
_PHASE_COL_RE = re.compile(r"\bphase\b", re.IGNORECASE)
_LOC_COL_RE = re.compile(r"\b(?:location|dormitory|province|municipality|city|address)\b", re.IGNORECASE)
_REMARKS_COL_RE = re.compile(r"\b(?:remarks?|notes?)\b", re.IGNORECASE)
_DUTY_COL_RE = re.compile(r"\btime\s+of\s+duty\b", re.IGNORECASE)
_GRAD_COL_RE = re.compile(r"\bexpected\s+graduation\b", re.IGNORECASE)
_STATUS_COL_RE = re.compile(r"\b(?:status|disposition|classification|class|category)\b", re.IGNORECASE)
_NON_MATRIX_SERVICE_HEADER_RE = re.compile(
    r"\b(?:program|case\s*manager|encoder|staff|section|unit|department|office|"
    r"contact|phone|mobile|email|birthday|birth\s*date|dob|philhealth|pin|ccf|"
    r"registry|casefile|case\s*file|referred|referral\s+source|court|batch|"
    r"lot|expiry|expiration|stock|balance|qty|quantity|price|cost|amount|fee|"
    r"discount|classification|income|occupation|civil\s+status|religion|education|"
    r"attended|attendance|nature\s+of\s+entry|client\s+type|if\s+pwud|affiliation|enlistment)\b"
    r"|^no\.?$|^id$",
    re.IGNORECASE,
)
_ALL_SERVICES_ROLLUP_RE = re.compile(r"^all\s+services\s+availed$", re.IGNORECASE)
_PURE_NUM_RE = re.compile(r"^\s*-?\d+(?:\.\d+)?\s*$")
_UNIT_FLAG_VALUES = frozenset({"1", "1.0", "yes", "true", "y", "x", "✓", "✔", "checked", "done"})
_WORD_TOKEN_RE = re.compile(r"[a-zÀ-ÿ0-9]{2,}", re.IGNORECASE)
_MENTION_STRIP_RE = re.compile(r"@[a-zA-Z0-9_-]+")

_PERSON_QUERY_STOPWORDS = frozenset(
    {
        "the", "and", "for", "from", "with", "what", "who", "how", "many", "much",
        "show", "list", "lists", "all", "are", "was", "were", "will", "can", "you", "this",
        "that", "have", "has", "had", "does", "did", "there", "their", "they", "them",
        "his", "her", "its", "our", "your", "please", "kindly", "give", "given", "tell", "about",
        "check", "find", "lookup", "look", "search", "during", "stay", "staying",
        "residential", "program", "programs", "meddetox", "detox", "opd", "aftercare", "outpatient",
        "service", "services", "received", "availed", "provided", "rendered", "record",
        "records", "entry", "entries", "patient", "patients", "client", "clients",
        "resident", "residents", "pasyente", "kliyente", "sheet", "sheets", "workbook",
        "workbooks", "form", "forms", "table", "tables", "row", "rows", "data", "status", "details",
        "summary", "summarize", "report", "reports", "history", "profile", "dossier", "active",
        "inactive", "current", "total", "count", "male", "female", "sex", "gender", "age", "date",
        "dates", "month", "year", "day", "time", "duty", "shift", "dorm", "duration", "phase",
        "phases", "location", "province", "municipality", "senior", "junior", "ipa",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "into", "under", "over",
        "since", "until", "between", "within", "before", "after", "across", "only",
        "without", "each", "every", "where", "when", "which", "why", "also", "just",
        "mga", "ang", "sa", "ng", "na", "po", "ba", "kay", "ni", "si", "sino", "ano",
        "anong", "ilista", "ipakita", "ibigay", "lang", "naman", "yung", "para", "tungkol",
        "lahat", "ngayon", "kailan", "saan", "paano", "bakit", "ilang", "ilan", "mano",
        "asino", "anya", "sadino", "kaano", "apay", "kasano", "dagiti", "iti", "salamat",
        "pharmacy", "konsulta", "yakap", "subcart", "pwuds", "dashboard", "monitoring",
        "social", "classification", "decking", "navigation", "dfw", "phu", "ccf",
        "acp", "dde", "abip", "pcsu", "fpe", "maifip", "indigent", "eligible", "eligibility",
        "formatted", "markdown", "provide", "structured", "concise", "detailed", "breakdown",
        "columns", "column", "chronological", "order", "source", "sources", "chart", "graph",
        "plot", "full", "complete", "verified", "actual", "recorded", "logged", "enrolled",
        "admitted", "discharged", "graduated", "unique", "people", "person", "persons",
        "someone", "anyone", "everyone", "other", "others", "none", "make", "create",
        "generate", "export", "print", "display", "write", "include", "including", "based",
        "last", "next", "here", "thank", "thanks", "type", "types", "class", "tier", "tiers",
        "drug", "test", "testing", "medical", "mental", "health", "nursing", "dental",
        "psychological", "spiritual", "sports", "recreation", "educational", "counseling",
        "counselling", "coaching", "modalities", "individual", "group", "screening",
        "assessment", "remarks", "notes", "note", "contact", "address", "birthday", "dob",
        "formal", "rehabilitation", "rehab", "fee", "fees", "price", "pricelist", "cost",
        "steps", "checklist", "clearance", "requirements", "requirement", "policy", "policies",
        "guideline", "guidelines", "protocol", "protocols", "long", "more", "less", "most",
        "least", "rate", "rates", "occupancy", "capacity", "beds", "bed", "stock", "stocks",
        "medicine", "medicines", "meds", "expiring", "expired", "expiry", "dropout", "risk",
        "anomaly", "anomalies", "forecast", "trend", "trends", "compare", "comparison",
    }
)

_EXPLICIT_PERSON_CUE_RE = re.compile(
    r"\b(?:given\s+to|received\s+by|availed\s+by|rendered\s+to|provided\s+to|"
    r"services?\s+(?:of|for|given\s+to)|records?\s+(?:of|for)|"
    r"history\s+(?:of|for)|dossier\s+(?:of|for)?|profile\s+(?:of|for)|"
    r"status\s+of|find|lookup|look\s+up|search\s+for|"
    r"(?:patient|client|resident)\s+named|para\s+kay|kay|ni|si)\s+"
    r"([a-zÀ-ÿ][a-zÀ-ÿ'., -]{2,48})",
    re.IGNORECASE,
)


def extract_explicit_person_lookup_terms(
    query: str,
    headers: Sequence[str] = (),
    *,
    workbook_title: str = "",
    mention_key: str = "",
) -> tuple[str, ...]:
    """Extracts target name tokens ONLY when the query explicitly uses person-lookup phrasing."""
    cleaned = _MENTION_STRIP_RE.sub(" ", query or "")
    captured_tokens: list[str] = []
    seen: set[str] = set()
    for m in _EXPLICIT_PERSON_CUE_RE.finditer(cleaned):
        span = m.group(1).lower()
        for tok in _WORD_TOKEN_RE.findall(span):
            if len(tok) < 4 or tok.isdigit() or tok in _PERSON_QUERY_STOPWORDS:
                continue
            if tok not in seen:
                seen.add(tok)
                captured_tokens.append(tok)
    if not captured_tokens:
        return ()
    schema_meta_tokens: set[str] = set()
    for h in headers:
        schema_meta_tokens.update(_WORD_TOKEN_RE.findall(str(h or "").lower()))
    if workbook_title:
        schema_meta_tokens.update(_WORD_TOKEN_RE.findall(workbook_title.lower()))
    if mention_key:
        schema_meta_tokens.update(_WORD_TOKEN_RE.findall(mention_key.replace("_", " ").lower()))
    return tuple(tok for tok in captured_tokens if tok not in schema_meta_tokens)


def _is_non_empty(raw: Any) -> bool:
    s = str(raw or "").strip().lower()
    if s in {"", "0", "0.0", "false", "no", "none", "n/a", "na", "null", "-", "—", "."}:
        return False
    if _PURE_NUM_RE.match(s):
        try:
            return float(s) != 0.0
        except ValueError:
            return True
    return True


def _compact_label(col: str, max_len: int = 28) -> str:
    from app.sheet_analytics import compact_header_label

    cleaned = sanitize_cell_label(col, 0)
    m_opcr = _OPCR_CODE_EXTRACT_RE.search(cleaned)
    if m_opcr:
        cleaned = m_opcr.group(1).strip()
    return compact_header_label(cleaned, max_len)


def _is_helper_col(col: str) -> bool:
    from app.sheet_analytics import _is_formula_helper_column

    return _is_formula_helper_column(col)


def identify_service_columns(schema: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Splits workbook headers into (matrix_service_cols, text_service_cols), excluding helpers and metadata."""
    from app.sheet_analytics import _CAT_COL_HINTS, _is_non_service_helper_column
    from app.trc_worksheet_graph import resolve_split_name_columns

    headers = list(schema.headers)
    split_cols = resolve_split_name_columns(headers)
    skip_cols: set[str] = {"_Tab", "_Anon_Person_Id", schema.primary_name, schema.sex_col, schema.stay_col}
    if split_cols:
        skip_cols.update(c for c in split_cols if c)
    skip_cols.update(schema.date_cols)

    matrix_cols: list[str] = []
    text_cols: list[str] = []
    seen_opcr_letters: set[str] = set()

    for col in headers:
        if not col or col in skip_cols or _is_helper_col(col):
            continue
        low = col.strip().lower()
        if _OPCR_PREFIX_RE.search(col.strip()):
            # Keep only the first (primary) column per OPCR letter (A)-(P), dropping un-tagged right-side echo copies
            m_ltr = _OPCR_LETTER_RE.search(col)
            if m_ltr:
                ltr_key = m_ltr.group(1).lower()
                if ltr_key in seen_opcr_letters:
                    continue
                seen_opcr_letters.add(ltr_key)
            matrix_cols.append(col)
            continue
        if _TEXT_SERVICE_HEADER_RE.search(col):
            text_cols.append(col)
            continue
        if (
            _is_non_service_helper_column(col)
            or _AGE_COL_RE.search(col)
            or _LOC_COL_RE.search(col)
            or _PHASE_COL_RE.search(col)
            or _DUTY_COL_RE.search(col)
            or _GRAD_COL_RE.search(col)
            or _REMARKS_COL_RE.search(col)
            or _NON_MATRIX_SERVICE_HEADER_RE.search(col.strip())
            or any(hint in low for hint in _CAT_COL_HINTS)
        ):
            continue
        matrix_cols.append(col)

    return tuple(matrix_cols), tuple(text_cols)


def extract_row_services(
    row: Mapping[str, str],
    schema: Any,
    *,
    matrix_cols: Sequence[str] | None = None,
    text_cols: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Extracts all active services rendered on a single spreadsheet row."""
    if matrix_cols is None or text_cols is None:
        m_cols, t_cols = identify_service_columns(schema)
        matrix_cols = m_cols if matrix_cols is None else matrix_cols
        text_cols = t_cols if text_cols is None else text_cols

    items: list[str] = []
    for col in matrix_cols:
        raw_val = sanitize_cell_label(row.get(col, ""), 36)
        if not _is_non_empty(raw_val):
            continue
        label = _compact_label(col, 34)
        low_val = raw_val.lower()
        m_ltr = _OPCR_LETTER_RE.search(label)
        is_letter_echo_flag = bool(m_ltr and len(low_val) == 1 and low_val == m_ltr.group(1).lower())
        if low_val in _UNIT_FLAG_VALUES or is_letter_echo_flag:
            items.append(label)
        elif _PURE_NUM_RE.match(raw_val):
            items.append(f"{label} ({raw_val})")
        else:
            items.append(f"{label}: {raw_val}")

    if text_cols:
        for col in text_cols:
            # Skip numeric/redundant "All Services Availed" rollup when matrix columns already enumerated services
            if items and _ALL_SERVICES_ROLLUP_RE.match(col.strip()):
                continue
            raw_val = sanitize_cell_label(row.get(col, ""), 96)
            if not _is_non_empty(raw_val) or _PURE_NUM_RE.match(raw_val):
                continue
            items.append(raw_val)

    return tuple(items)


def _select_compact_meta_columns(
    schema: Any,
    skip_cols: set[str],
    service_col_set: set[str],
) -> list[str]:
    """Orders non-service metadata columns so dates, shift, phase/location, and stay appear cleanly before filler."""
    priority: list[str] = []
    secondary: list[str] = []
    seen: set[str] = set()

    def _add_pri(col: str | None) -> None:
        if col and col not in skip_cols and col not in service_col_set and col not in seen and not _is_helper_col(col):
            seen.add(col)
            priority.append(col)

    _add_pri(schema.primary_date)
    for col in schema.headers:
        if _PROGRAM_COL_RE.search(col):
            _add_pri(col)
            break
    for col in schema.headers:
        if _DUTY_COL_RE.search(col):
            _add_pri(col)
            break
    for col in schema.headers:
        if _PHASE_COL_RE.search(col) or _LOC_COL_RE.search(col):
            _add_pri(col)
    for col in schema.headers:
        if _STATUS_COL_RE.search(col):
            _add_pri(col)
    _add_pri(schema.stay_col)
    _add_pri(schema.sex_col)

    for col in schema.headers:
        if col in skip_cols or col in service_col_set or col in seen or _is_helper_col(col):
            continue
        if _REMARKS_COL_RE.search(col):
            continue
        seen.add(col)
        secondary.append(col)

    return priority + secondary


def format_grounded_row_with_services(
    row: Mapping[str, str],
    schema: Any,
    *,
    names_only: bool,
    max_val_len: int = 44,
) -> str:
    """Formats a verified row with compact core fields PLUS all active services (never truncating OPCR services)."""
    from app.trc_worksheet_graph import resolve_split_name_columns

    person_name = schema.extract_person_name(row, max_len=64)
    if names_only:
        return person_name if _is_non_empty(person_name) else ""

    parts: list[str] = []
    if _is_non_empty(person_name):
        parts.append(f"Name={person_name}")

    split_cols = resolve_split_name_columns(schema.headers)
    skip_cols = {"_Tab", "_Anon_Person_Id", schema.primary_name} | (
        {c for c in split_cols if c} if split_cols else set()
    )
    matrix_cols, text_cols = identify_service_columns(schema)
    has_opcr_or_services = bool(
        any(_OPCR_PREFIX_RE.search(c.strip()) for c in matrix_cols) or text_cols
    )

    if not has_opcr_or_services:
        for col in schema.headers:
            if col in skip_cols or _is_helper_col(col):
                continue
            val = sanitize_cell_label(row.get(col, ""), max_val_len)
            if _is_non_empty(val):
                parts.append(f"{_compact_label(col, 24)}={val}")
            if len(parts) >= 6:
                break
        return " | ".join(parts)

    service_col_set = set(matrix_cols) | set(text_cols)
    meta_cols = _select_compact_meta_columns(schema, skip_cols, service_col_set)
    meta_added = 0
    for col in meta_cols:
        val = sanitize_cell_label(row.get(col, ""), max_val_len)
        if _is_non_empty(val):
            parts.append(f"{_compact_label(col, 24)}={val}")
            meta_added += 1
        if meta_added >= 5:
            break

    services = extract_row_services(row, schema, matrix_cols=matrix_cols, text_cols=text_cols)
    if services:
        parts.append("Services=[" + ", ".join(services) + "]")
    else:
        parts.append("Services=[None encoded]")

    remarks_col = next(
        (c for c in schema.headers if _REMARKS_COL_RE.search(c) and c not in skip_cols),
        None,
    )
    if remarks_col:
        rem_val = sanitize_cell_label(row.get(remarks_col, ""), 52)
        if _is_non_empty(rem_val):
            parts.append(f"Remarks={rem_val}")

    return " | ".join(parts)


def find_query_matched_people(
    rows: Sequence[dict[str, str]],
    schema: Any,
    query: str,
    *,
    max_people: int = 5,
) -> list[tuple[str, list[dict[str, str]]]]:
    """Finds specific person(s) explicitly named in `query` and returns ALL of their matching rows."""
    from app.sheet_analytics import _normalize_client_name
    from app.trc_worksheet_graph import resolve_split_name_columns

    if not rows or not (schema.primary_name or resolve_split_name_columns(schema.headers) is not None):
        return []

    cleaned = _MENTION_STRIP_RE.sub(" ", query or "").lower()
    query_tokens = [
        tok
        for tok in dict.fromkeys(_WORD_TOKEN_RE.findall(cleaned))
        if tok not in _PERSON_QUERY_STOPWORDS and not tok.isdigit() and len(tok) >= 3
    ]
    if not query_tokens:
        return []

    by_person: dict[str, list[dict[str, str]]] = defaultdict(list)
    display_names: dict[str, str] = {}
    person_tokens_map: dict[str, set[str]] = {}
    for row in rows:
        raw_name = schema.extract_person_name(row, max_len=80)
        if not _is_non_empty(raw_name):
            continue
        norm = _normalize_client_name(raw_name)
        by_person[norm].append(row)
        if norm not in display_names:
            display_names[norm] = raw_name
            person_tokens_map[norm] = set(_WORD_TOKEN_RE.findall(raw_name.lower()))

    header_tokens: set[str] = set()
    for h in schema.headers:
        header_tokens.update(_WORD_TOKEN_RE.findall(str(h or "").lower()))

    def _is_non_name_value_token(tokens_to_check: set[str]) -> bool:
        if not tokens_to_check:
            return False
        non_name_cols = [
            c
            for c in schema.headers
            if c not in {"_Tab", "_Anon_Person_Id", schema.primary_name}
            and c not in set(schema.name_cols)
            and (
                _LOC_COL_RE.search(c)
                or _STATUS_COL_RE.search(c)
                or _PHASE_COL_RE.search(c)
                or _PROGRAM_COL_RE.search(c)
                or _TEXT_SERVICE_HEADER_RE.search(c)
            )
        ]
        if not non_name_cols:
            return False
        for row in rows:
            for col in non_name_cols:
                cell_toks = set(_WORD_TOKEN_RE.findall(str(row.get(col) or "").lower()))
                if cell_toks & tokens_to_check:
                    return True
        return False

    multi_scored: list[tuple[int, int, str]] = []
    single_exact: list[tuple[str, str]] = []
    single_prefix: list[tuple[str, str]] = []
    single_fuzzy: list[tuple[str, str]] = []

    for norm, p_toks in person_tokens_map.items():
        if not p_toks:
            continue
        exact_matched = [qt for qt in query_tokens if qt in p_toks]
        prefix_matched = [
            qt
            for qt in query_tokens
            if qt not in p_toks
            and len(qt) >= 4
            and any(
                pt.startswith(qt) and (len(qt) >= 5 or len(pt) <= 7)
                for pt in p_toks
            )
        ]
        exact_hits = len(exact_matched)
        prefix_hits = len(prefix_matched)
        total_hits = exact_hits + prefix_hits
        if total_hits >= 2:
            multi_scored.append((total_hits, exact_hits, norm))
        elif exact_hits == 1:
            if len(exact_matched[0]) >= 5:
                single_exact.append((norm, exact_matched[0]))
        elif prefix_hits == 1:
            qt = prefix_matched[0]
            if qt not in header_tokens:
                single_prefix.append((norm, qt))
        else:
            for qt in query_tokens:
                if len(qt) < 5 or qt in header_tokens:
                    continue
                if any(
                    len(pt) >= 5
                    and pt[0] == qt[0]
                    and damerau_levenshtein(qt, pt, max_dist=1) == 1
                    for pt in p_toks
                ):
                    single_fuzzy.append((norm, qt))
                    break

    if multi_scored:
        best_total = max(item[0] for item in multi_scored)
        # Require top-tier multi-token matches (allow missing 1 middle/suffix token if best_total >= 3)
        min_keep = best_total if best_total == 2 else max(2, best_total - 1)
        winners = [norm for tot, _ex, norm in sorted(multi_scored, reverse=True) if tot >= min_keep]
    elif single_exact:
        # Single-token exact match: only treat as explicit person lookup when selective (<= 3 people)
        # AND the matched token is not a location/status/phase/service value in non-name columns
        if len(single_exact) > 3:
            return []
        matched_toks = {qt for _norm, qt in single_exact}
        if _is_non_name_value_token(matched_toks):
            return []
        winners = [norm for norm, _qt in single_exact]
    elif single_prefix:
        # Single-token nickname/prefix match (e.g., "papam" -> "Papama"): selective (<= 3 people) and non-value
        if len(single_prefix) > 3:
            return []
        matched_toks = {qt for _norm, qt in single_prefix}
        if _is_non_name_value_token(matched_toks):
            return []
        winners = [norm for norm, _qt in single_prefix]
    elif single_fuzzy:
        # Single-token 1-edit typo match (e.g., "papma" -> "Papama"): highly selective (<= 2 people)
        if len(single_fuzzy) > 2:
            return []
        matched_toks = {qt for _norm, qt in single_fuzzy}
        if _is_non_name_value_token(matched_toks):
            return []
        winners = [norm for norm, _qt in single_fuzzy]
    else:
        return []

    return [(display_names[norm], by_person[norm]) for norm in winners[:max_people]]


def sort_person_rows_chronologically(
    rows: Sequence[dict[str, str]],
    schema: Any,
) -> list[dict[str, str]]:
    """Orders a matched person's rows chronologically by primary date and shift (Day before Night)."""
    from app.sheet_analytics import parse_full_date

    if len(rows) <= 1 or not schema.primary_date:
        return list(rows)
    duty_col = next((c for c in schema.headers if _DUTY_COL_RE.search(c)), None)

    def _shift_rank(row: dict[str, str]) -> int:
        if not duty_col:
            return 0
        duty_val = str(row.get(duty_col) or "").strip().lower()
        if not duty_val:
            return 2
        if duty_val.startswith("7:00 pm") or duty_val.startswith("7 pm") or "night" in duty_val:
            return 1
        return 0

    def _sort_key(item: tuple[int, dict[str, str]]) -> tuple[int, int, int, int, int]:
        idx, r = item
        dt = parse_full_date(str(r.get(schema.primary_date) or ""))
        if dt is None:
            return (1, 9999, 99, 99, idx)
        return (0, dt.year, dt.month, dt.day, _shift_rank(r) * 100000 + idx)

    return [r for _, r in sorted(enumerate(rows), key=_sort_key)]


def build_structured_service_summary_dict(
    rows: Sequence[dict[str, str]],
    schema: Any,
    *,
    all_workbook_rows: Sequence[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Computes exact Python service entry counts and zero-entry services across all matched rows."""
    from app.sheet_analytics import parse_full_date

    matrix_cols, text_cols = identify_service_columns(schema)
    ref_rows = all_workbook_rows if all_workbook_rows is not None else rows
    active_matrix_cols = [
        col for col in matrix_cols if any(_is_non_empty(str(r.get(col, ""))) for r in ref_rows)
    ]

    received: dict[str, int] = {}
    numeric_sums: dict[str, float] = {}
    zero_entries: list[str] = []

    for col in active_matrix_cols:
        label = _compact_label(col, 32)
        cnt = 0
        val_sum = 0.0
        has_gt_one = False
        for r in rows:
            raw_v = str(r.get(col, "") or "").strip()
            if not _is_non_empty(raw_v):
                continue
            cnt += 1
            if _PURE_NUM_RE.match(raw_v):
                num = float(raw_v)
                val_sum += num
                if num > 1.0:
                    has_gt_one = True
        if cnt > 0:
            received[label] = cnt
            if has_gt_one:
                numeric_sums[label] = round(val_sum, 2)
        else:
            zero_entries.append(label)

    text_service_counts: dict[str, int] = {}
    if not active_matrix_cols and text_cols:
        freq: Counter[str] = Counter()
        for r in rows:
            for col in text_cols:
                val = sanitize_cell_label(r.get(col, ""), 64)
                if _is_non_empty(val) and not _PURE_NUM_RE.match(val):
                    freq[val] += 1
        text_service_counts = dict(freq.most_common(20))

    dates = []
    if schema.primary_date:
        for r in rows:
            dt = parse_full_date(str(r.get(schema.primary_date, "") or ""))
            if dt is not None:
                dates.append(dt)

    sorted_received = dict(sorted(received.items(), key=lambda kv: (-kv[1], kv[0])))
    out: dict[str, Any] = {
        "rows_analyzed": len(rows),
        "services_received": sorted_received,
        "services_with_zero_entries": zero_entries,
        "total_service_entries": sum(sorted_received.values()),
    }
    if numeric_sums:
        out["service_numeric_totals"] = numeric_sums
    if text_service_counts:
        out["text_services_breakdown"] = text_service_counts
    if dates:
        out["date_span"] = f"{min(dates).strftime('%Y-%m-%d')} to {max(dates).strftime('%Y-%m-%d')}"
        out["unique_dates"] = len(set(dates))
    return out


def build_person_service_summary_lines(
    person_name: str,
    person_rows: Sequence[dict[str, str]],
    schema: Any,
    *,
    all_workbook_rows: Sequence[dict[str, str]] | None = None,
    wb_title: str = "",
) -> list[str]:
    """Formats a complete, Python-verified per-person service summary across 100% of that person's rows."""
    from app.sheet_analytics import _normalize_sex, _parse_stay_days

    if not person_rows:
        return []

    def _first_non_empty(col_name: str | None, max_len: int) -> str:
        if not col_name:
            return ""
        for r in person_rows:
            val = sanitize_cell_label(r.get(col_name, ""), max_len)
            if _is_non_empty(val):
                return val
        return ""

    meta: list[str] = [f"total_rows={len(person_rows)}"]
    sex_val = _first_non_empty(schema.sex_col, 24)
    if sex_val:
        meta.append(f"Sex={_normalize_sex(sex_val)}")
    for col in schema.headers:
        if _LOC_COL_RE.search(col):
            loc_val = _first_non_empty(col, 28)
            if loc_val:
                meta.append(f"{_compact_label(col, 16)}={loc_val}")
                break
    for col in schema.headers:
        if _PHASE_COL_RE.search(col):
            phase_val = _first_non_empty(col, 24)
            if phase_val:
                meta.append(f"Phase={phase_val}")
                break
    admitted_val = _first_non_empty(schema.admitted_col, 20)
    if admitted_val:
        meta.append(f"Admitted={admitted_val}")
    if schema.stay_col:
        best_val: float | None = None
        best_lbl: str | None = None
        for r in person_rows:
            s_val, s_lbl = _parse_stay_days(str(r.get(schema.stay_col) or ""))
            if s_val is not None and (best_val is None or s_val > best_val):
                best_val = s_val
                best_lbl = s_lbl
        if best_lbl:
            meta.append(f"Dorm Stay={best_lbl} (stay duration, not a service)")
    for col in schema.headers:
        if _GRAD_COL_RE.search(col):
            grad_val = _first_non_empty(col, 20)
            if grad_val:
                meta.append(f"Expected Graduation={grad_val}")
                break

    summary = build_structured_service_summary_dict(
        person_rows, schema, all_workbook_rows=all_workbook_rows
    )
    if summary.get("date_span"):
        meta.append(f"Date Span={summary['date_span']} ({summary['unique_dates']} day(s))")

    wb_note = f" [{wb_title}]" if wb_title else ""
    lines = [f"  * {person_name}{wb_note} ({', '.join(meta)})"]

    received: dict[str, int] = summary.get("services_received", {})
    num_totals: dict[str, float] = summary.get("service_numeric_totals", {})
    if received:
        svc_parts = [
            (
                f"{lbl}: {cnt} shift(s)/entry (total={num_totals[lbl]:g})"
                if lbl in num_totals
                else f"{lbl}: {cnt}"
            )
            for lbl, cnt in received.items()
        ]
        lines.append(
            f"    - Services Received ({len(received)} types, {summary['total_service_entries']} total entries): "
            + "; ".join(svc_parts)
        )
    elif summary.get("text_services_breakdown"):
        txt_parts = [
            f"{lbl}: {cnt}" for lbl, cnt in summary["text_services_breakdown"].items()
        ]
        lines.append("    - Services / Activities Logged: " + "; ".join(txt_parts))

    zero_svcs: list[str] = summary.get("services_with_zero_entries", [])
    if zero_svcs:
        lines.append("    - Services with 0 entries during stay: " + ", ".join(zero_svcs))

    return lines
