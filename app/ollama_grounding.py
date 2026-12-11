"""Local Ollama grounding guardrails: exact Python row injection, num_ctx budgeting, and name verification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Any

from app.ml_types import sanitize_cell_label
from app.person_service_summary import (
    build_person_service_summary_lines,
    extract_explicit_person_lookup_terms,
    find_query_matched_people,
    format_grounded_row_with_services,
    sort_person_rows_chronologically,
)
from app.security_guard import MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN
from app.sheet_analytics import (
    _filter_rows_by_time,
    _normalize_sex,
    extract_query_time_filter,
    is_non_empty_entry,
    resolve_split_name_columns,
)
from app.sheets_service import SheetService, UserSheetAccessPolicy

_MAX_ADMIN_INJECTED_ROWS = 40
_CHARS_PER_TOKEN_ESTIMATE = 3.0
_MIN_CHAR_BUDGET = 3600
_MIN_PROMPT_PREFIX_CHARS = 900

_STRICT_LOCAL_NAME_RULE = (
    "\n\n[STRICT VERBATIM-NAME GROUNDING — LOCAL MODEL]:\n"
    "- NEVER invent, guess, extrapolate, or fabricate any person's name (patient, client, resident, or staff).\n"
    "- ONLY output a person's name if that exact name appears VERBATIM in the spreadsheet rows or verified excerpts above.\n"
    "- If only a subset of rows is shown (e.g., 15 of 34), list ONLY those exact verbatim names and state how many more exist — "
    "NEVER fill in placeholder or sample names (such as Juan Dela Cruz, Maria Santos, Pedro Reyes).\n"
    "- If 0 matching rows exist or names are restricted/redacted, state that clearly without guessing any names."
)

_LOCAL_TOOLS_DIRECTIVE = (
    "\n\n[LOCAL PYTHON TOOLS AVAILABLE]:\n"
    "- You have live RBAC-safe Python tools: `query_sheet_analytics` (exact filters, sums/averages, group-bys, matching rows), "
    "`search_trc_knowledge` (DOH-TRCLU manuals, Verified Rules, uploaded PDFs, TRC terminologies), "
    "`run_clinical_ml_analytics` (forecasts, dropout risk, KMG audit, DB #1-#14 analytics, clinical pulse), "
    "and `decode_ccf_or_list_sheets` (decode CCF IDs or list permitted sheets & columns).\n"
    "- Call a tool whenever you need exact numbers, filtered rows, manual excerpts, or ML forecasts instead of guessing."
)

_SECTION_BOUNDARY_RE = re.compile(r"\n\n(?=\[[A-Z0-9 _()/&-]{5,}|[A-Z][A-Z0-9 /&-]{6,}:)")


def _strip_section_by_marker(text: str, marker: str) -> str:
    """Removes a bulky section starting at `marker` up to the next major section header (or EOF)."""
    start = text.find(marker)
    if start == -1:
        return text
    after = text[start + len(marker) :]
    next_hdr = _SECTION_BOUNDARY_RE.search(after)
    end = (start + len(marker) + next_hdr.start()) if next_hdr else len(text)
    prefix = text[:start].rstrip()
    suffix = text[end:].lstrip()
    if prefix and suffix:
        return prefix + "\n\n" + suffix
    return prefix or suffix


def _apply_lean_local_prompt_profile(
    system_instruction: str,
    *,
    is_sheet_mode: bool,
    wants_chart: bool,
) -> str:
    """Task-focused lean local prompt profile: strips unrelated boilerplate so 4B-8B models stay fast and sharp."""
    cleaned = system_instruction or ""
    if is_sheet_mode:
        # In Sheet Analytics Mode, strip static institutional bio/history walls that distract small models
        for marker in (
            "[ABOUT HAMAKA & DOH-TRCLU OFFICIAL REFERENCE KNOWLEDGE BASE]:",
            "I. HAMAKA RATIONALE, ORIGIN & OBJECTIVES:",
        ):
            cleaned = _strip_section_by_marker(cleaned, marker)
    else:
        # In Policy / Knowledge Mode, strip chart & spreadsheet-only syntax essays unless user asked for a chart
        if not wants_chart:
            for marker in (
                "CHART / VISUALIZATION CAPABILITY:",
                "DASHBOARD / MULTI-CHART CAPABILITY:",
                "[CONNECTED GOOGLE SHEETS METADATA",
            ):
                cleaned = _strip_section_by_marker(cleaned, marker)
    return cleaned

_QUERY_STOPWORDS = frozenset(
    {
        "the", "and", "for", "from", "with", "what", "who", "how", "many",
        "show", "list", "all", "are", "in", "of", "to", "is", "on", "sheet",
        "sheets", "workbook", "tab", "explain", "summarize", "summary", "analyze",
        "analysis", "profile", "clinical", "status", "details", "record", "records",
        "patient", "patients", "client", "clients", "resident", "residents",
        "pasyente", "kliyente", "active", "current", "total", "give", "given",
        "tell", "please", "their", "them", "they", "this", "that", "about",
        "check", "find", "lookup", "search", "roster", "names", "name", "mga",
        "ang", "sa", "ng", "na", "po", "ba", "sino", "ano", "anong", "ilista",
        "ipakita", "his", "her", "its", "our", "your", "during", "stay",
        "staying", "program", "service", "services", "received", "availed",
        "provided", "rendered", "residential", "history", "report", "table",
        "entry", "entries", "which", "when", "where", "have", "has", "had",
        "was", "were", "been", "did", "does", "will", "would", "could", "should",
        "formatted", "markdown", "provide", "dates", "breakdown", "structured",
        "concise", "detailed", "columns", "column", "between", "since", "until",
        "within", "across", "each", "every",
    }
)

_NON_PERSON_LEAD_WORDS = frozenset(
    {
        "active", "inactive", "total", "summary", "overview", "breakdown", "status",
        "medical", "detoxification", "residential", "program", "outpatient", "aftercare",
        "alcohol", "brief", "intervention", "interventions", "drug", "free", "workplace",
        "dependency", "examination", "emergency", "room", "clinical", "abstract",
        "certificate", "psychological", "counselling", "counseling", "consultation",
        "ambulance", "conduction", "admission", "inception", "phase", "area", "formal",
        "rehabilitation", "daily", "census", "form", "forms", "sheet", "workbook",
        "database", "dashboard", "patient", "patients", "client", "clients", "resident",
        "residents", "male", "female", "unknown", "none", "redacted", "restricted",
        "suppressed", "note", "warning", "notice", "recommendation", "recommendations",
        "analysis", "report", "municipal", "municipality", "province", "barangay",
        "region", "city", "town", "san", "santa", "santo", "la", "union", "ilocos",
        "pangasinan", "benguet", "bauang", "agoo", "bacnotan", "balaoan", "bangar",
        "burgos", "caba", "luna", "naguilian", "pugo", "rosario", "santol", "sudipen",
        "tubao", "aringay", "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december", "monday",
        "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "citizen",
        "charter", "department", "health", "treatment", "center", "hospital", "pharmacy",
        "laboratory", "navigation", "social", "classification", "indigent", "full",
        "payee", "discount", "senior", "minor", "adult", "youth", "elderly", "general",
        "policy", "protocol", "guideline", "guidelines", "process", "owner", "data",
        "analytics", "knowledge", "management", "group", "caseload", "manager",
        "managers", "decking", "monitoring", "tool", "services", "service", "programs",
        "fees", "pricelist", "key", "findings", "highlights", "metrics", "trend",
        "trends", "forecast", "risk", "high", "low", "moderate", "count", "counts",
        "percentage", "ratio", "average", "median", "section", "unit", "division",
        "office", "chief", "director", "trc", "trclu", "doh", "hamaka", "pwud", "pwuds",
        "opd", "acp", "abip", "dde", "dfw", "ccf", "phu", "kmg", "hims", "maifip",
        "konsulta", "yakap", "subcart", "pcsu", "first", "second", "third", "fourth",
        "last", "next", "previous", "current", "no", "yes", "other", "others", "missing",
        "blank", "empty", "unencoded", "name", "grounding", "local", "verified",
        "unverified", "matching", "records", "dorm", "dormitory", "stay", "duration",
        "time", "duty", "shift", "shifts", "date", "admitted", "rendered", "graduation",
        "expected", "location", "remarks", "isolation", "house", "care", "spiritual",
        "religious", "sports", "recreation", "educational", "opportunities", "dental",
        "nursing", "psychiatric", "psychosocial", "vocational", "livelihood", "family",
        "inpatient", "medication", "medicine", "medicines", "inventory", "stock",
        "expiry", "batch", "quantity", "days", "months", "years", "age", "sex", "gender",
        "attendance", "session", "sessions", "activity", "activities", "overall",
        "subtotal", "weekly", "monthly", "quarterly", "annual", "period", "span",
        "window", "floor", "wing", "ward", "bed", "beds", "capacity", "occupancy",
        "rate", "score", "tier", "level", "code", "number", "label", "field", "column",
        "table", "chart", "graph", "list", "history", "timeline", "schedule", "morning",
        "evening", "night", "day", "entries", "provided", "given", "received", "availed",
    }
)

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d{1,3}[.)])\s+(.+)$")
_FIELD_PERSON_RE = re.compile(
    r"(?:^|\b)(?:Full\s+Name|Patient\s+Name|Client\s+Name|Resident\s+Name|Patient|Client|Name)\s*:\s*\*{0,2}([A-Z][A-Za-zÀ-ÿ'., -]{3,60}?)\*{0,2}(?=$|\s*(?:[—–|(\[\n;]|-\s|\d))",
    re.MULTILINE,
)
_PERSON_NAME_SHAPE_RE = re.compile(
    r"^(?:(?:Dr|Mr|Mrs|Ms|Engr|Atty|Hon)\.?\s+)?"
    r"[A-Z][a-zÀ-ÿ']+(?:[-'][A-Z][a-zÀ-ÿ']+)?"
    r"(?:,\s*[A-Z][a-zÀ-ÿ']+(?:\s+[A-Z](?:\.|[a-zÀ-ÿ']+))*"
    r"|(?:\s+(?:de|del|dela|de\s+la|san|sta\.?|[A-Z]\.?|[A-Z][a-zÀ-ÿ']+(?:[-'][A-Z][a-zÀ-ÿ']+)?)){1,4})$"
)
_BOLD_LEAD_RE = re.compile(r"^\*{1,2}([^*]{3,65})\*{1,2}")
_NAME_COL_HEADER_RE = re.compile(
    r"\b(?:name|patient|client|resident|pwud|enrollee|beneficiary)\b", re.IGNORECASE
)
_WORD_ALNUM_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)
_INLINE_MENTION_RE = re.compile(r"@[a-zA-Z0-9_-]+")
_SEX_MALE_RE = re.compile(r"\b(?:males?|men|lalaki)\b", re.IGNORECASE)
_SEX_FEMALE_RE = re.compile(r"\b(?:females?|women|babae)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class NameGroundingResult:
    """Immutable post-stream verification result for structured person names emitted by a local LLM."""

    passed: bool
    unverified_names: tuple[str, ...]
    warning_footnote: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "unverified_names": list(self.unverified_names),
        }


def _normalize_name_key(raw: str) -> str:
    tokens = sorted(_WORD_ALNUM_RE.findall((raw or "").lower()))
    return " ".join(tokens)


def _extract_query_filter_terms(prompt: str) -> list[str]:
    stripped = _INLINE_MENTION_RE.sub(" ", prompt or "")
    raw_tokens = _WORD_ALNUM_RE.findall(stripped.lower())
    seen: set[str] = set()
    terms: list[str] = []
    for tok in raw_tokens:
        if tok in _QUERY_STOPWORDS or tok.isdigit() or len(tok) < 2:
            continue
        if tok not in seen:
            seen.add(tok)
            terms.append(tok)
    return terms


def _select_active_workbooks(
    svc: SheetService,
    *,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
    active_workbook_keys: Sequence[str],
    max_workbooks: int = 3,
) -> list[tuple[dict[str, Any], Any]]:
    safe_wbs, prepared_wbs, _ = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    if not safe_wbs or len(safe_wbs) != len(prepared_wbs):
        return []
    key_set = {k.strip().lower().lstrip("@") for k in active_workbook_keys if k and k.strip()}
    if not key_set:
        return list(zip(safe_wbs, prepared_wbs))[:max_workbooks]
    matched = [
        (wb, prep)
        for wb, prep in zip(safe_wbs, prepared_wbs)
        if str(wb.get("mentionKey", "")).strip().lower() in key_set
        or str(wb.get("workbookTitle", "")).strip().lower() in key_set
    ]
    return matched[:max_workbooks]


def _filter_rows_for_ollama_grounding(
    rows: list[dict[str, str]],
    schema: Any,
    prompt: str,
    *,
    strict_zero_on_miss: bool = False,
    workbook_title: str = "",
    mention_key: str = "",
) -> tuple[list[dict[str, str]], str, list[tuple[str, list[dict[str, str]]]]]:
    """Deterministically filters active rows by time, sex, explicit person match, or query tokens."""
    working = list(rows)
    applied: list[str] = []

    time_filter = extract_query_time_filter(prompt or "")
    if time_filter.is_active and schema.date_cols:
        working, _ = _filter_rows_by_time(working, schema.date_cols, time_filter)
        applied.append(f"period={time_filter.format_label()}")

    wants_male = bool(_SEX_MALE_RE.search(prompt or ""))
    wants_female = bool(_SEX_FEMALE_RE.search(prompt or ""))
    if schema.sex_col and (wants_male ^ wants_female):
        target_sex = "Male" if wants_male else "Female"
        working = [
            r
            for r in working
            if _normalize_sex(str(r.get(schema.sex_col, ""))) == target_sex
        ]
        applied.append(f"sex={target_sex}")

    # Name-first exact person matching guarantees 100% row recall for a named patient/client
    matched_people = find_query_matched_people(working, schema, prompt or "")
    if matched_people:
        person_rows = sort_person_rows_chronologically(
            [r for _, p_rows in matched_people for r in p_rows], schema
        )
        names_preview = ", ".join(nm for nm, _ in matched_people[:3])
        applied.append(f"person={names_preview}")
        return person_rows, ", ".join(applied), matched_people

    if strict_zero_on_miss:
        return [], (", ".join(applied) if applied else "person match required"), []

    terms = [
        t
        for t in _extract_query_filter_terms(prompt)
        if t not in {"male", "males", "female", "females", "men", "women", "lalaki", "babae"}
    ]
    distinctive_value_terms = extract_explicit_person_lookup_terms(
        prompt or "",
        schema.headers,
        workbook_title=workbook_title,
        mention_key=mention_key,
    )
    if terms and working:
        scored: list[tuple[int, int, dict[str, str]]] = []
        for idx, row in enumerate(working):
            hay = " ".join(
                str(v).lower()
                for k, v in row.items()
                if k != "_Anon_Person_Id" and str(v).strip()
            )
            hay_tokens = set(_WORD_ALNUM_RE.findall(hay))
            hits = sum(
                1
                for t in terms
                if (t in hay_tokens if len(t) < 4 else (t in hay_tokens or t in hay))
            )
            if hits > 0:
                scored.append((hits, -idx, row))
        if scored:
            max_hits = max(h for h, _, _ in scored)
            # Prefer rows matching the highest number of filter terms (e.g., "San Fernando" = 2 hits)
            threshold = max_hits if max_hits >= 2 else 1
            filtered = [r for h, _, r in sorted(scored, reverse=True) if h >= threshold]
            if filtered:
                working = filtered
                applied.append("terms=" + ",".join(terms[:4]))
        elif distinctive_value_terms:
            # Fail closed: NEVER return unrelated rows when a specific entity/person term matched 0 rows
            applied.append("terms=" + ",".join(distinctive_value_terms[:4]) + " (0 matches)")
            return [], ", ".join(applied), []

    return working, (", ".join(applied) if applied else "all active rows"), []


def _format_row_for_ollama(row: dict[str, str], schema: Any, *, names_only: bool) -> str:
    formatted = format_grounded_row_with_services(
        row, schema, names_only=names_only, max_val_len=48
    )
    return f"- {formatted}" if formatted else ""


def _build_ollama_matching_rows_block(
    *,
    svc: SheetService,
    prompt: str,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
    active_workbook_keys: Sequence[str],
) -> str:
    """Builds an RBAC-safe block of exact Python-matched rows and per-person service summaries for Ollama."""
    all_pairs = _select_active_workbooks(
        svc,
        role=role,
        access_policy=access_policy,
        active_workbook_keys=active_workbook_keys,
        max_workbooks=12,
    )
    if not all_pairs:
        return ""

    # Pre-scan ALL active workbooks for explicit person matches so a named person is found even in sheet #4+,
    # and non-matching sheets NEVER leak unrelated patients' rows into the person's results.
    person_matches_by_wb: dict[int, list[tuple[str, list[dict[str, str]]]]] = {}
    for idx, (wb, prep) in enumerate(all_pairs):
        if wb.get("_namesRedacted"):
            continue
        schema = prep.schema
        if not (schema.primary_name or resolve_split_name_columns(schema.headers) is not None):
            continue
        mp = find_query_matched_people(prep.active_rows, schema, prompt or "")
        if mp:
            person_matches_by_wb[idx] = mp

    any_person_matched = bool(person_matches_by_wb)
    pairs = (
        [all_pairs[i] for i in sorted(person_matches_by_wb)[:6]]
        if any_person_matched
        else all_pairs[:3]
    )

    is_admin = bool(
        (access_policy is not None and access_policy.is_admin)
        or (access_policy is None and (role or "user").strip().lower() == "admin")
    )
    row_cap = _MAX_ADMIN_INJECTED_ROWS if is_admin else MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN
    blocks: list[str] = []

    for wb, prep in pairs:
        if wb.get("_namesRedacted"):
            # Never inject individual rows or names for Other-Info-Only users
            continue
        schema = prep.schema
        if not (schema.primary_name or resolve_split_name_columns(schema.headers) is not None):
            continue
        wb_title = sanitize_cell_label(wb.get("workbookTitle", "Workbook"), 60) or "Workbook"
        wb_mention = str(wb.get("mentionKey", ""))
        names_only = bool(wb.get("_namesOnly"))
        matched_rows, filter_desc, matched_people = _filter_rows_for_ollama_grounding(
            prep.active_rows,
            schema,
            prompt,
            strict_zero_on_miss=any_person_matched,
            workbook_title=wb_title,
            mention_key=wb_mention,
        )
        total = len(matched_rows)
        if total == 0:
            blocks.append(
                f"Workbook '{wb_title}' ({filter_desc}): 0 matching rows found — DO NOT invent any names."
            )
            continue

        person_summary_block = ""
        if matched_people and not names_only:
            summary_lines: list[str] = []
            for p_name, p_rows in matched_people:
                summary_lines.extend(
                    build_person_service_summary_lines(
                        p_name,
                        p_rows,
                        schema,
                        all_workbook_rows=prep.active_rows,
                        wb_title=wb_title,
                    )
                )
            if summary_lines:
                person_summary_block = (
                    "Consolidated Service & Record Summary (computed across 100% of matching rows):\n"
                    + "\n".join(summary_lines)
                    + "\n"
                )

        shown = matched_rows[:row_cap]
        lines = [
            line
            for r in shown
            if (line := _format_row_for_ollama(r, schema, names_only=names_only))
        ]
        if not lines:
            continue
        omitted = max(total - len(lines), 0)
        omit_note = (
            f" ({omitted} additional row(s) omitted — NEVER invent names for omitted rows)"
            if omitted > 0
            else " (complete match set)"
        )
        blocks.append(
            f"Workbook '{wb_title}' ({filter_desc}) — Showing {len(lines)} of {total} exact rows{omit_note}:\n"
            + person_summary_block
            + "\n".join(lines)
        )

    if any_person_matched:
        matched_wb_keys = {
            str(all_pairs[i][0].get("mentionKey", "")).strip().lower()
            for i in person_matches_by_wb
        }
        all_permitted_wbs, _, _ = svc._get_role_bundle(
            role=role, access_policy=access_policy
        )
        zero_titles = [
            sanitize_cell_label(wb_item.get("workbookTitle", "Workbook"), 48)
            for wb_item in all_permitted_wbs
            if not wb_item.get("_namesRedacted")
            and str(wb_item.get("mentionKey", "")).strip().lower() not in matched_wb_keys
        ]
        if zero_titles:
            blocks.append(
                "Other permitted sheet(s) with 0 matching rows for this person (DO NOT borrow other patients' rows from these): "
                + ", ".join(zero_titles[:8])
            )
        blocks.append(
            "Formatting tip: Include the Sheet/Source (and Program/Phase or Time of Duty shift when present) "
            "so multi-shift or cross-sheet dates are clearly distinguished in chronological order."
        )

    if not blocks:
        return ""
    return (
        "\n\n[EXACT PYTHON-VERIFIED MATCHING ROWS FOR LOCAL MODEL]:\n"
        + "\n\n".join(blocks)
    )


def _trim_system_instruction_to_budget(
    base_instruction: str,
    *,
    pinned_tail: str,
    max_chars: int,
) -> str:
    """Trims low-priority middle boilerplate so top instructions and bottom verified rows/rules survive num_ctx."""
    combined_len = len(base_instruction) + len(pinned_tail)
    if combined_len <= max_chars:
        return base_instruction + pinned_tail

    available_for_base = max(_MIN_PROMPT_PREFIX_CHARS + 400, max_chars - len(pinned_tail) - 80)
    if len(base_instruction) <= available_for_base:
        return base_instruction + pinned_tail

    # Prefer removing bulky static background sections before falling back to head+tail slicing
    trimmed = base_instruction
    for marker in (
        "[ABOUT HAMAKA & DOH-TRCLU OFFICIAL REFERENCE KNOWLEDGE BASE]:",
        "[DETAILED EXCERPTS FROM OFFICIAL DOH-TRCLU REFERENCE DOCUMENTS",
    ):
        if len(trimmed) <= available_for_base:
            break
        start = trimmed.find(marker)
        if start == -1:
            continue
        # Find next bracketed section header after this block
        next_hdr = re.search(r"\n\n\[[A-Z0-9 _()-]{6,}", trimmed[start + len(marker) :])
        end = (start + len(marker) + next_hdr.start()) if next_hdr else len(trimmed)
        section_len = end - start
        if section_len > 600:
            keep_excerpt = trimmed[start : start + 450].rstrip() + "\n...[trimmed to fit local context window]"
            trimmed = trimmed[:start] + keep_excerpt + trimmed[end:]

    if len(trimmed) > available_for_base:
        # Preserve top identity/rules and bottom analytics/verified knowledge
        head_budget = min(_MIN_PROMPT_PREFIX_CHARS, available_for_base // 3)
        tail_budget = max(400, available_for_base - head_budget - 60)
        trimmed = (
            trimmed[:head_budget].rstrip()
            + "\n\n...[middle background trimmed to fit local context window]...\n\n"
            + trimmed[-tail_budget:].lstrip()
        )
    return trimmed + pinned_tail


def prepare_ollama_system_instruction(
    *,
    system_instruction: str,
    prompt: str,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
    active_workbook_keys: Sequence[str],
    svc: SheetService,
    num_ctx: int = 8192,
    max_output_tokens: int = 2048,
    recent_history: Sequence[tuple[str, str]] = (),
    tools_enabled: bool = False,
) -> str:
    """Applies lean local prompt profiling, injects Python-matched rows, and enforces num_ctx budgeting."""
    is_sheet_mode = bool(
        active_workbook_keys
        or "[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS" in (system_instruction or "")
    )
    wants_chart = bool(
        svc.is_chart_request(prompt or "") or svc.is_dashboard_request(prompt or "")
    )
    lean_base = _apply_lean_local_prompt_profile(
        system_instruction or "",
        is_sheet_mode=is_sheet_mode,
        wants_chart=wants_chart,
    )
    matching_block = (
        _build_ollama_matching_rows_block(
            svc=svc,
            prompt=prompt,
            role=role,
            access_policy=access_policy,
            active_workbook_keys=active_workbook_keys,
        )
        if is_sheet_mode
        else ""
    )
    history_chars = sum(len(text or "") for _, text in recent_history) + len(prompt or "")
    history_tokens_est = int(history_chars / _CHARS_PER_TOKEN_ESTIMATE) + 128
    usable_tokens = max(
        1200,
        int(num_ctx) - int(max_output_tokens) - history_tokens_est - 256,
    )
    max_chars = max(_MIN_CHAR_BUDGET, int(usable_tokens * _CHARS_PER_TOKEN_ESTIMATE))

    tools_block = _LOCAL_TOOLS_DIRECTIVE if tools_enabled else ""
    pinned_tail = matching_block + tools_block + _STRICT_LOCAL_NAME_RULE
    if len(pinned_tail) > max_chars - _MIN_PROMPT_PREFIX_CHARS:
        allowed_match_chars = max(
            600,
            max_chars
            - _MIN_PROMPT_PREFIX_CHARS
            - len(tools_block)
            - len(_STRICT_LOCAL_NAME_RULE)
            - 80,
        )
        matching_block = matching_block[:allowed_match_chars].rstrip() + "\n...[additional rows omitted]"
        pinned_tail = matching_block + tools_block + _STRICT_LOCAL_NAME_RULE

    return _trim_system_instruction_to_budget(
        lean_base,
        pinned_tail=pinned_tail,
        max_chars=max_chars,
    )


def collect_permitted_sheet_names(
    *,
    svc: SheetService,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
    active_workbook_keys: Sequence[str],
) -> tuple[frozenset[str], bool]:
    """Collects exact permitted person names across active workbooks and flags if all active sheets are redacted."""
    pairs = _select_active_workbooks(
        svc,
        role=role,
        access_policy=access_policy,
        active_workbook_keys=active_workbook_keys,
    )
    if not pairs:
        return frozenset(), False

    names: set[str] = set()
    any_redacted = False
    any_named_sheet = False
    for wb, prep in pairs:
        if wb.get("_namesRedacted"):
            any_redacted = True
            continue
        schema = prep.schema
        if not (schema.primary_name or resolve_split_name_columns(schema.headers) is not None):
            continue
        any_named_sheet = True
        for row in prep.active_rows:
            nm = schema.extract_person_name(row, max_len=80)
            if is_non_empty_entry(nm):
                names.add(nm)
    return frozenset(names), bool(any_redacted and not any_named_sheet)


def _looks_like_person_name(candidate: str) -> bool:
    cleaned = " ".join((candidate or "").strip(" \t*`\"':;,.()-").split())
    if not cleaned or len(cleaned) < 5 or len(cleaned) > 60:
        return False
    if any(ch.isdigit() for ch in cleaned):
        return False
    if not _PERSON_NAME_SHAPE_RE.match(cleaned):
        return False
    words = [w.strip(".,").lower() for w in cleaned.split() if w.strip(".,")]
    if len(words) < 2 or len(words) > 5:
        return False
    if any(w in _NON_PERSON_LEAD_WORDS for w in words):
        return False
    return True


def _extract_structured_person_candidates(answer_text: str) -> list[str]:
    """Extracts candidate person names from structured list items, labeled fields, and name tables."""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = " ".join((raw or "").strip(" \t*`\"':;").split())
        if not _looks_like_person_name(cleaned):
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            candidates.append(cleaned)

    lines = (answer_text or "").splitlines()
    name_table_col_idx: int | None = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            name_table_col_idx = None
            continue

        # 1. Markdown table tracking (only inspect columns explicitly titled Name/Patient/Client/etc.)
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip().strip("*`") for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r"[:\-\s]+", c or "-") for c in cells):
                continue
            if name_table_col_idx is None:
                for idx, header in enumerate(cells):
                    if _NAME_COL_HEADER_RE.search(header):
                        name_table_col_idx = idx
                        break
                continue
            if 0 <= name_table_col_idx < len(cells):
                _add(cells[name_table_col_idx])
            continue
        name_table_col_idx = None

        # 2. Labeled person fields ("Patient: Juan Dela Cruz", "Name: Maria Santos")
        for match in _FIELD_PERSON_RE.finditer(stripped):
            _add(match.group(1))

        # 3. Bullet or numbered list lead items ("1. **Juan Dela Cruz** — Active", "- Maria Santos (Female)")
        bullet_m = _BULLET_LINE_RE.match(stripped)
        if bullet_m:
            body = bullet_m.group(1).strip()
            bold_m = _BOLD_LEAD_RE.match(body)
            if bold_m:
                _add(bold_m.group(1))
            else:
                lead = re.split(r"\s*(?:[—–|(\[\n:]|\s-\s)", body, maxsplit=1)[0].strip()
                _add(lead)

    return candidates


def verify_ollama_grounded_names(
    *,
    answer_text: str,
    allowed_names: frozenset[str],
    allowed_text: str,
    is_redacted_scope: bool,
) -> NameGroundingResult:
    """Verifies that structured person names in an Ollama answer exist in permitted sheets or prompt context."""
    candidates = _extract_structured_person_candidates(answer_text)
    if not candidates:
        return NameGroundingResult(passed=True, unverified_names=(), warning_footnote="")

    allowed_norm_keys = {_normalize_name_key(n) for n in allowed_names if n}
    allowed_lower_names = {n.strip().lower() for n in allowed_names if n}
    allowed_text_low = (allowed_text or "").lower()

    unverified: list[str] = []
    for cand in candidates:
        cand_low = cand.lower()
        cand_key = _normalize_name_key(cand)
        if not is_redacted_scope and (
            cand_low in allowed_lower_names
            or (cand_key and cand_key in allowed_norm_keys)
        ):
            continue
        if cand_low in allowed_text_low:
            continue
        # Also allow Last/First reversed order match against allowed_text (e.g. "Ramos, Elena" vs "Elena Ramos")
        parts = [p.strip(".,") for p in cand_low.split() if len(p.strip(".,")) >= 2]
        if len(parts) >= 2 and all(
            re.search(rf"\b{re.escape(p)}\b", allowed_text_low) for p in parts
        ):
            continue
        unverified.append(cand)

    if not unverified:
        return NameGroundingResult(passed=True, unverified_names=(), warning_footnote="")

    flagged_preview = ", ".join(f"**{sanitize_cell_label(n, 48)}**" for n in unverified[:5])
    more_note = f" (+{len(unverified) - 5} more)" if len(unverified) > 5 else ""
    footnote = (
        "\n\n> **Name Grounding Check:** The following name(s) in this local AI response could not be "
        f"verified verbatim in the permitted Google Sheet(s): {flagged_preview}{more_note}. "
        "Please treat unverified names as potential local-model hallucinations and ask to list the "
        "exact sheet roster directly (e.g., `List patients in @Workbook`)."
    )
    return NameGroundingResult(
        passed=False,
        unverified_names=tuple(unverified),
        warning_footnote=footnote,
    )


@dataclass(frozen=True, slots=True)
class FeeGroundingResult:
    """Immutable post-stream verification result for official DOH-TRCLU 2026 Pricelist peso fees."""

    passed: bool
    mismatched_fees: tuple[str, ...]
    warning_footnote: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "mismatched_fees": list(self.mismatched_fees),
        }


_PESO_AMOUNT_RE = re.compile(
    r"(?:₱|php\.?\s*)(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_FEE_DISCOUNT_OR_TOTAL_RE = re.compile(
    r"\b(?:discount|maifip|indigent|class\s+[a-d]|c[1-3]|75%|50%|25%|total\s+(?:cost|fee|amount|sum)|combined|subtotal)\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"\n+|;\s+|\.\s+(?=[A-Z])|,\s+and\s+|\s+and\s+(?=the\s+[A-Z]|[A-Z])")

# Official 2026 DOH-TRCLU Pricelist specs ordered most-specific first (verified against UPDATED-PRICELIST-2026-2-NEW.pdf)
_OFFICIAL_2026_FEE_SPECS: tuple[tuple[str, re.Pattern[str], tuple[float, ...], str], ...] = (
    (
        "Drug Dependency Examination (DDE) Certificate",
        re.compile(r"\b(?:drug\s+dependency\s+examination\s*\(dde\)|dde)\s+certificate\b", re.IGNORECASE),
        (100.0,),
        "₱100.00",
    ),
    (
        "Certificate of Treatment and Rehabilitation",
        re.compile(r"\bcertificate\s+of\s+treatment\s+and\s+rehabilitation\b", re.IGNORECASE),
        (100.0,),
        "₱100.00",
    ),
    (
        "Medical Certificate",
        re.compile(r"\bmedical\s+certificate\b", re.IGNORECASE),
        (100.0,),
        "₱100.00",
    ),
    (
        "Clinical Abstract",
        re.compile(r"\bclinical\s+abstract\b", re.IGNORECASE),
        (200.0,),
        "₱200.00",
    ),
    (
        "Certified True Copy (CTC)",
        re.compile(r"\bcertified\s+true\s+copy\b|\bctc\b", re.IGNORECASE),
        (50.0,),
        "₱50.00",
    ),
    (
        "Registered Mail Fee",
        re.compile(r"\bregistered\s+mail\b", re.IGNORECASE),
        (50.0,),
        "₱50.00 per document",
    ),
    (
        "Drug Dependency Examination (DDE)",
        re.compile(r"\bdrug\s+dependency\s+examination\b(?!\s*(?:\(dde\)\s*)?certificate)", re.IGNORECASE),
        (1000.0,),
        "₱1,000.00",
    ),
    (
        "Drug-Free Workplace Program",
        re.compile(r"\bdrug[\s-]+free\s+workplace\b", re.IGNORECASE),
        (1000.0,),
        "₱1,000.00",
    ),
    (
        "Drug Test",
        re.compile(r"\bdrug\s+test\b", re.IGNORECASE),
        (250.0,),
        "₱250.00",
    ),
    (
        "Medical Consultation (Generalist)",
        re.compile(r"\bmedical\s+consultation\s*\(generalist\)", re.IGNORECASE),
        (650.0, 850.0),
        "₱650.00 (₱850.00 with transport)",
    ),
    (
        "Medical Consultation (Specialist)",
        re.compile(r"\bmedical\s+consultation\s*\(specialist\)", re.IGNORECASE),
        (850.0, 1050.0),
        "₱850.00 (₱1,050.00 with transport)",
    ),
    (
        "Psychological Counselling (Face-to-Face)",
        re.compile(r"\bpsychological\s+counsell?ing\s*\(face[\s-]+to[\s-]+face\)", re.IGNORECASE),
        (1700.0,),
        "₱1,700.00",
    ),
    (
        "Psychological Counselling (Online)",
        re.compile(r"\bpsychological\s+counsell?ing\s*\(online(?:\s+service)?\)", re.IGNORECASE),
        (750.0,),
        "₱750.00",
    ),
    (
        "Psychological Test",
        re.compile(r"\bpsychological\s+test\b", re.IGNORECASE),
        (700.0,),
        "₱700.00",
    ),
    (
        "Emergency Room",
        re.compile(r"\bemergency\s+room\b", re.IGNORECASE),
        (650.0,),
        "₱650.00",
    ),
    (
        "Ambulance Conduction",
        re.compile(r"\bambulance\s+conduction\b", re.IGNORECASE),
        (800.0, 50.0),
        "₱800.00 (first 15km) + ₱50.00/km",
    ),
    (
        "Admission to Inception Phase Area (IPA)",
        re.compile(r"\binception\s+phase\s+area\b|\bipa\b", re.IGNORECASE),
        (1900.0,),
        "₱1,900.00",
    ),
    (
        "Formal Rehabilitation",
        re.compile(r"\bformal\s+rehabilitation\b", re.IGNORECASE),
        (17500.0,),
        "₱17,500.00/month",
    ),
    (
        "Out-Patient Program (Livelihood)",
        re.compile(r"\bout[\s-]*patient\s+program\b", re.IGNORECASE),
        (5460.0,),
        "₱5,460.00",
    ),
    (
        "Aftercare Program",
        re.compile(r"\baftercare\s+program\b", re.IGNORECASE),
        (9750.0,),
        "₱9,750.00",
    ),
    (
        "Alcohol Brief Intervention Program (ABIP)",
        re.compile(r"\balcohol\s+brief\s+intervention\b|\babip\b", re.IGNORECASE),
        (2000.0,),
        "₱2,000.00",
    ),
)


def verify_pricelist_fees(answer_text: str) -> FeeGroundingResult:
    """Checks stated PHP/₱ amounts for official DOH-TRCLU 2026 Pricelist items against the official PDF."""
    raw = answer_text or ""
    if not _PESO_AMOUNT_RE.search(raw):
        return FeeGroundingResult(passed=True, mismatched_fees=(), warning_footnote="")

    mismatches: list[str] = []
    seen: set[str] = set()
    for segment in _CLAUSE_SPLIT_RE.split(raw):
        seg = segment.strip()
        if not seg or _FEE_DISCOUNT_OR_TOTAL_RE.search(seg):
            continue
        amounts: list[float] = []
        for m in _PESO_AMOUNT_RE.finditer(seg):
            try:
                amounts.append(float(m.group(1).replace(",", "")))
            except ValueError:
                continue
        if not amounts:
            continue

        matched_specs = [
            spec for spec in _OFFICIAL_2026_FEE_SPECS if spec[1].search(seg)
        ]
        # Skip ambiguous multi-service segments (e.g., "IPA is ₱1,900 and Formal Rehab is ₱17,500" if unsplit)
        if len(matched_specs) != 1:
            continue
        label, _pat, allowed, official_disp = matched_specs[0]
        bad_vals = [
            val
            for val in amounts
            if not any(abs(val - ok_val) <= 0.01 for ok_val in allowed)
        ]
        if bad_vals:
            key = f"{label}:{bad_vals[0]:.2f}"
            if key not in seen:
                seen.add(key)
                mismatches.append(
                    f"**{label}** (stated ₱{bad_vals[0]:,.2f} — official 2026 PDF fee is **{official_disp}**)"
                )

    if not mismatches:
        return FeeGroundingResult(passed=True, mismatched_fees=(), warning_footnote="")

    footnote = (
        "\n\n> **2026 Pricelist Fee Check:** Please double-check the following fee(s) against "
        "`UPDATED-PRICELIST-2026-2-NEW.pdf`: " + "; ".join(mismatches[:4]) + "."
    )
    return FeeGroundingResult(
        passed=False,
        mismatched_fees=tuple(mismatches),
        warning_footnote=footnote,
    )

