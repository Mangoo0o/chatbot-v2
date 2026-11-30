"""RBAC-safe exact response cache and deterministic Python fast-path responder (0 LLM tokens)."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import re
import threading
import time
from typing import Any

import json

from app.dashboard_builder import build_deterministic_dashboard_response
from app.knowledge_service import knowledge_service
from app.query_router import normalize_bilingual_query
from app.slash_commands import parse_slash_command
from app.spell_normalizer import fuzzy_token_matches_any, normalize_domain_spelling
from app.semantic_rag import char_trigram_similarity
from app.sheet_analytics import (
    PreparedWorkbook,
    _collect_scope_clients,
    _filter_rows_by_time,
    _normalize_sex,
    extract_query_time_filter,
    has_person_identity_for_rows,
    match_institutional_database,
    resolve_split_name_columns,
    sanitize_prompt_label,
)
from app.sheets_service import SheetService, UserSheetAccessPolicy

_WHITESPACE_RE = re.compile(r"\s+")
_NORM_EXACT_RE = re.compile(r"[^a-z0-9]+")
_INLINE_MENTION_RE = re.compile(r"(?<![\w.])@([a-zA-Z0-9_-]+)")
_SCOPE_NOISE_WORDS = frozenset(
    {"the", "sheet", "workbook", "spreadsheet", "file", "database", "db", "in", "on", "from", "under", "for"}
)

_PURE_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|kumusta|kamusta|yo)[!., ]*$",
    re.IGNORECASE,
)
_PURE_THANKS_RE = re.compile(
    r"^\s*(?:thanks|thank\s+you|salamat|maraming\s+salamat|ty)[!., ]*$",
    re.IGNORECASE,
)

# Disqualifies any nuanced, analytical, multi-condition, or filtered query from deterministic count bypass
_FAST_PATH_DISQUALIFY_RE = re.compile(
    r"\b(?:why|explain|compare|comparison|versus|vs|trend|trends|forecast|predict|"
    r"risk|dropout|anomal|outlier|correlat|reconcil|summarize|summary|overview|"
    r"recommend|diagnos|treatment|symptom|dosage|medication|withdrawal|side\s+effects?|"
    r"percentage|percent|ratio|rate|average|avg|median|mean|sum|duration|stay|"
    r"except|excluding|without|between|after|before|since|until|during|"
    r"phase|province|municipality|city|barangay|address|dorm|dormitory|tab|age|status|service|services|"
    r"referral|enlist|enlisted|tranche|disposition|category|type|class|reason|remarks?|notes?|"
    r"who|which|what\s+is(?!\s+the\s+total\b)|list|show|find|lookup|search|chart|graph|plot|table|report|breakdown|"
    r"all\s+sheets|all\s+workbooks|all\s+databases|each|per|by)\b",
    re.IGNORECASE,
)

_SIMPLE_COUNT_QUERY_RE = re.compile(
    r"^\s*(?:how\s+many|count(?:\s+of)?|total(?:\s+number\s+of)?|"
    r"what(?:'s|\s+is)\s+the\s+total(?:\s+number\s+of)?)\s+"
    r"(?:(?:the|all|total|active|current|enrolled|admitted|registered)\s+)*"
    r"(?:(?P<sex>males?|females?|men|women)(?:\s+(?:(?:active|current|enrolled|admitted|registered)\s+)*(?:patients?|clients?|residents?|records?|entries|rows?))?"
    r"|(?P<noun>patients?|clients?|residents?|records?|entries|rows?))"
    r"(?:\s+(?:are\s+there|do\s+we\s+have|are|in\s+total|total))?"
    r"(?:\s+(?:in|on|from|under|for)\s+(?:the\s+)?(?P<scope>[^?.,!]+))?\s*\??\s*$",
    re.IGNORECASE,
)

# Patient-only institutional database numbers (DB #3 Form 1 - ER MedDetox, DB #6 Form 4 - Residential)
_PATIENT_DB_NUMBERS = frozenset({3, 6})


@dataclass(frozen=True, slots=True)
class ResponseCacheKey:
    """Immutable RBAC- and permission-fingerprint-scoped key for standalone exact-answer replay."""

    role: str
    sheet_cache_version: int
    knowledge_cache_version: int
    model_name: str
    thinking_level: str
    normalized_query: str
    active_workbook_keys: tuple[str, ...]
    wants_expanded: bool
    api_key_fingerprint: str
    permission_fingerprint: str = ""


@dataclass(frozen=True, slots=True)
class CachedAnswerEntry:
    """Immutable cached response payload stored under strict RBAC key isolation."""

    text: str
    matched_knowledge_ids: tuple[str, ...]
    matched_corpus_ids: tuple[str, ...]
    active_workbook_keys: tuple[str, ...]
    stored_at: float


@dataclass(frozen=True, slots=True)
class DirectFastAnswer:
    """Deterministic Python answer returned without calling Gemini (0 LLM tokens)."""

    text: str
    source: str
    matched_knowledge_ids: tuple[str, ...] = ()
    active_workbook_keys: tuple[str, ...] = ()


def normalize_query_for_cache(text: str) -> str:
    """Normalizes query casing, whitespace, and trailing punctuation for high-hit cache lookup."""
    cleaned = _WHITESPACE_RE.sub(" ", (text or "").strip().lower())
    return cleaned.strip(" ?!.,;:'\"")


def _normalize_alnum(text: str) -> str:
    return _NORM_EXACT_RE.sub(" ", (text or "").strip().lower()).strip()


def fingerprint_api_key(api_key: str) -> str:
    """Returns a short non-reversible digest of the active API key to prevent cross-key cache bleed."""
    if not api_key:
        return "offline"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


class ExactResponseCache:
    """Thread-safe bounded LRU + TTL cache for standalone RBAC-isolated assistant replies."""

    def __init__(self, *, maxsize: int = 384, ttl_seconds: float = 600.0) -> None:
        self._maxsize = max(16, int(maxsize))
        self._ttl_seconds = max(5.0, float(ttl_seconds))
        self._lock = threading.Lock()
        self._store: OrderedDict[ResponseCacheKey, CachedAnswerEntry] = OrderedDict()

    def get(self, key: ResponseCacheKey) -> CachedAnswerEntry | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if (now - entry.stored_at) > self._ttl_seconds:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return entry

    def get_semantic(
        self,
        key: ResponseCacheKey,
        *,
        min_similarity: float = 0.88,
    ) -> CachedAnswerEntry | None:
        """Looks up an exact match first, then falls back to high-similarity paraphrase match within the exact same RBAC/version scope."""
        exact = self.get(key)
        if exact is not None:
            return exact
        if len(key.normalized_query) < 12:
            return None
        now = time.monotonic()
        best_sim = 0.0
        best_key: ResponseCacheKey | None = None
        best_entry: CachedAnswerEntry | None = None
        with self._lock:
            for cand_key, cand_entry in list(self._store.items()):
                if (now - cand_entry.stored_at) > self._ttl_seconds:
                    self._store.pop(cand_key, None)
                    continue
                if (
                    cand_key.role != key.role
                    or cand_key.permission_fingerprint != key.permission_fingerprint
                    or cand_key.sheet_cache_version != key.sheet_cache_version
                    or cand_key.knowledge_cache_version != key.knowledge_cache_version
                    or cand_key.model_name != key.model_name
                    or cand_key.thinking_level != key.thinking_level
                    or cand_key.active_workbook_keys != key.active_workbook_keys
                    or cand_key.wants_expanded != key.wants_expanded
                    or cand_key.api_key_fingerprint != key.api_key_fingerprint
                ):
                    continue
                sim = char_trigram_similarity(
                    key.normalized_query, cand_key.normalized_query
                )
                if sim >= min_similarity and sim > best_sim:
                    best_sim = sim
                    best_key = cand_key
                    best_entry = cand_entry
            if best_key is not None and best_entry is not None:
                self._store.move_to_end(best_key)
                return best_entry
        return None

    def put(self, key: ResponseCacheKey, entry: CachedAnswerEntry) -> None:
        with self._lock:
            self._store[key] = entry
            self._store.move_to_end(key)
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


exact_response_cache = ExactResponseCache()


def clear_response_cache() -> None:
    """Clears the in-memory exact answer cache (used in tests or explicit cache resets)."""
    exact_response_cache.clear()


def _scope_matches_workbook_cleanly(scope_phrase: str, wb: dict[str, Any]) -> bool:
    """Returns True only when every meaningful token in `scope_phrase` belongs to the workbook's title or mentionKey."""
    scope_tokens = [
        t for t in _normalize_alnum(scope_phrase).split() if t and t not in _SCOPE_NOISE_WORDS
    ]
    if not scope_tokens:
        return True
    wb_tokens = tuple(
        set(
            _normalize_alnum(
                f"{wb.get('workbookTitle', '')} {wb.get('mentionKey', '')}"
            ).split()
        )
    )
    return bool(wb_tokens) and all(
        fuzzy_token_matches_any(tok, wb_tokens) for tok in scope_tokens
    )


def _resolve_single_target_workbook(
    svc: SheetService,
    role: str,
    prompt: str,
    context_tabs: Sequence[str],
    scope_phrase: str,
    access_policy: UserSheetAccessPolicy | None = None,
) -> tuple[dict[str, Any], PreparedWorkbook] | None:
    """Resolves a single unambiguous RBAC-permitted workbook for a simple count query, or None."""
    safe_wbs, prepared_wbs, _indexes = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    if not safe_wbs or len(safe_wbs) != len(prepared_wbs):
        return None

    inline_mentions = [m.lower() for m in _INLINE_MENTION_RE.findall(prompt or "")]
    explicit_targets = {
        t.strip().lstrip("@").lower() for t in (context_tabs or ()) if t.strip()
    } | set(inline_mentions)

    if explicit_targets:
        matched = [
            (wb, prep)
            for wb, prep in zip(safe_wbs, prepared_wbs)
            if wb.get("mentionKey", "").lower() in explicit_targets
            or wb.get("workbookTitle", "").lower() in explicit_targets
        ]
        if len(matched) != 1:
            return None
        # Reject extra non-workbook filter terms (e.g., "in Male Dormitory in @Form_4_Residential")
        if scope_phrase and not _scope_matches_workbook_cleanly(scope_phrase, matched[0][0]):
            return None
        return matched[0]

    if scope_phrase:
        scope_tokens = [
            t for t in _normalize_alnum(scope_phrase).split() if t and t not in _SCOPE_NOISE_WORDS
        ]
        if not scope_tokens:
            return (safe_wbs[0], prepared_wbs[0]) if len(safe_wbs) == 1 else None
        matched = [
            (wb, prep)
            for wb, prep in zip(safe_wbs, prepared_wbs)
            if _scope_matches_workbook_cleanly(scope_phrase, wb)
        ]
        return matched[0] if len(matched) == 1 else None

    if len(safe_wbs) == 1:
        return safe_wbs[0], prepared_wbs[0]
    return None


def _entity_noun_for_workbook(wb: dict[str, Any], count: int) -> str:
    """Applies the official TRC Patients (MedDetox/Residential) vs. Clients distinction."""
    db_spec = match_institutional_database(
        workbook_title=str(wb.get("workbookTitle", "")),
        mention_key=str(wb.get("mentionKey", "")),
        headers=wb.get("headers") or (),
        tab_names=wb.get("tabNames") or (),
    )
    if db_spec is not None:
        if db_spec.db_number in _PATIENT_DB_NUMBERS:
            return "patient" if count == 1 else "patients"
        return "client" if count == 1 else "clients"
    return "record" if count == 1 else "records"


_PINNED_OVERRIDE_CUE_RE = re.compile(
    r"\b(?:exclude|except|only\s+count|do\s+not\s+count|override|instead\s+of|formula|recalculate|subtract|add\s+\d+)\b",
    re.IGNORECASE,
)


def _has_blocking_pinned_rule(
    role: str,
    active_wb_keys: frozenset[str],
    *,
    is_count_query: bool = False,
) -> bool:
    """Returns True only if an active pinned rule actually overrides this workbook or calculation (benign global terminology rules don't block fast path)."""
    pinned = knowledge_service.get_pinned_for_role(
        role=role, active_workbook_keys=active_wb_keys
    )
    if not pinned:
        return False
    for item in pinned:
        if item.workbook_scope and item.workbook_scope.lower().lstrip("@") in active_wb_keys:
            return True
        if is_count_query and _PINNED_OVERRIDE_CUE_RE.search(
            f"{item.title} {item.verified_answer}"
        ):
            return True
    return False


def _try_exact_verified_knowledge_answer(
    prompt: str,
    role: str,
    active_wb_keys: frozenset[str],
) -> DirectFastAnswer | None:
    """Returns an Admin-verified fact directly (0 tokens) on exact or high-confidence (>=0.84) paraphrase match."""
    norm_q = _normalize_alnum(prompt)
    if len(norm_q) < 6:
        return None
    if _has_blocking_pinned_rule(role, active_wb_keys, is_count_query=False):
        return None
    matches = knowledge_service.retrieve_dynamic_matches(
        query=prompt,
        role=role,
        active_workbook_keys=active_wb_keys,
        limit=2,
    )
    for _score, item in matches:
        if item.entry_type not in {"fact", "correction"}:
            continue
        answer = (item.verified_answer or "").strip()
        if not answer:
            continue
        pattern_norm = _normalize_alnum(item.question_pattern)
        title_norm = _normalize_alnum(item.title)
        exact_hit = bool(pattern_norm and pattern_norm == norm_q)
        fuzzy_hit = (
            bool(pattern_norm and len(pattern_norm) >= 10 and char_trigram_similarity(norm_q, pattern_norm) >= 0.90)
            or bool(title_norm and len(title_norm) >= 10 and char_trigram_similarity(norm_q, title_norm) >= 0.90)
        )
        if exact_hit or fuzzy_hit:
            if not answer.endswith((".", "!", "?", "…")):
                answer += "."
            return DirectFastAnswer(
                text=answer,
                source="verified_knowledge",
                matched_knowledge_ids=(item.id,),
                active_workbook_keys=tuple(sorted(active_wb_keys)),
            )
    return None


def _try_exact_single_workbook_count(
    svc: SheetService,
    role: str,
    prompt: str,
    context_tabs: Sequence[str],
    access_policy: UserSheetAccessPolicy | None = None,
) -> DirectFastAnswer | None:
    """Answers unambiguous single-workbook total/male/female counts directly from RBAC-filtered PreparedWorkbook."""
    bilingual_prompt = normalize_bilingual_query(prompt or "")
    cleaned_no_mentions = _WHITESPACE_RE.sub(
        " ", _INLINE_MENTION_RE.sub("", bilingual_prompt)
    ).strip()
    if not cleaned_no_mentions or _FAST_PATH_DISQUALIFY_RE.search(cleaned_no_mentions):
        return None
    time_filter = extract_query_time_filter(cleaned_no_mentions)
    # Strip recognized time phrases from the tail so _SIMPLE_COUNT_QUERY_RE cleanly matches date-filtered counts
    cleaned_for_count = re.sub(
        r"\b(?:in|for|during|of)?\s*(?:q[1-4]\s+20\d{2}|(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\s+20\d{2}|20\d{2}|this\s+month|last\s+month|this\s+year|last\s+year)\b",
        "",
        cleaned_no_mentions,
        flags=re.IGNORECASE,
    )
    cleaned_for_count = _WHITESPACE_RE.sub(" ", cleaned_for_count).strip()

    # Allow "@Mention how many male patients?" or "How many male patients in @Mention?"
    normalized_for_match = re.sub(
        r"\s+(?:in|on|from|under|for)\s*[?!., ]*$",
        "",
        cleaned_for_count or cleaned_no_mentions,
        flags=re.IGNORECASE,
    ).strip()
    m = _SIMPLE_COUNT_QUERY_RE.match(normalized_for_match)
    if not m:
        return None

    sex_raw = (m.group("sex") or "").strip().lower()
    scope_raw = (m.group("scope") or "").strip()
    resolved = _resolve_single_target_workbook(
        svc=svc,
        role=role,
        prompt=prompt,
        context_tabs=context_tabs,
        scope_phrase=scope_raw,
        access_policy=access_policy,
    )
    if resolved is None:
        return None

    wb, prep = resolved
    schema = prep.schema
    if time_filter.is_active:
        rows, _tf_desc = _filter_rows_by_time(prep.active_rows, schema.date_cols, time_filter)
        parts = []
        if time_filter.year:
            parts.append(str(time_filter.year))
        if time_filter.months:
            parts.append("Month " + ",".join(str(m) for m in sorted(time_filter.months)))
        period_suffix = f" ({' · '.join(parts)})" if parts else ""
    else:
        rows = prep.active_rows
        period_suffix = "" 
    wb_title = sanitize_prompt_label(wb.get("workbookTitle", "Workbook"), 64) or "Workbook"
    mention_key = str(wb.get("mentionKey", "")).lower()
    active_keys = (mention_key,) if mention_key else ()
    has_name_cols = has_person_identity_for_rows(rows, schema)

    # Never bypass Gemini if an Admin-pinned rule overrides this sheet or count calculation
    if _has_blocking_pinned_rule(role, frozenset(active_keys), is_count_query=True):
        return None

    if sex_raw:
        if not schema.sex_col:
            return None
        target_sex = "Male" if sex_raw in {"male", "males", "men"} else "Female"
        matched_rows = [
            r
            for r in rows
            if _normalize_sex(str(r.get(schema.sex_col, ""))) == target_sex
        ]
        count = len(matched_rows)
        uniq_cnt = (
            len(_collect_scope_clients(matched_rows, schema.primary_name, schema.headers))
            if (has_name_cols and matched_rows)
            else 0
        )
        if 0 < uniq_cnt != count:
            noun = _entity_noun_for_workbook(wb, uniq_cnt)
            verb = "is" if uniq_cnt == 1 else "are"
            rec_noun = "record" if count == 1 else "records"
            return DirectFastAnswer(
                text=(
                    f"There {verb} {uniq_cnt:,} unique {target_sex.lower()} {noun} "
                    f"across {count:,} active {rec_noun} in {wb_title}{period_suffix}."
                ),
                source="python_exact_count",
                active_workbook_keys=active_keys,
            )
        noun = _entity_noun_for_workbook(wb, count)
        verb = "is" if count == 1 else "are"
        return DirectFastAnswer(
            text=f"There {verb} {count:,} {target_sex.lower()} {noun} in {wb_title}{period_suffix}.",
            source="python_exact_count",
            active_workbook_keys=active_keys,
        )

    total = len(rows)
    uniq_cnt = (
        len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
        if (has_name_cols and rows)
        else 0
    )
    if 0 < uniq_cnt != total:
        noun = _entity_noun_for_workbook(wb, uniq_cnt)
        verb = "is" if uniq_cnt == 1 else "are"
        rec_noun = "record" if total == 1 else "records"
        return DirectFastAnswer(
            text=(
                f"There {verb} {uniq_cnt:,} unique {noun} across {total:,} active "
                f"{rec_noun} in {wb_title}{period_suffix}."
            ),
            source="python_exact_count",
            active_workbook_keys=active_keys,
        )
    noun = _entity_noun_for_workbook(wb, total)
    verb = "is" if total == 1 else "are"
    return DirectFastAnswer(
        text=f"There {verb} {total:,} active {noun} in {wb_title}{period_suffix}.",
        source="python_exact_count",
        active_workbook_keys=active_keys,
    )


def _try_deterministic_dashboard_answer(
    *,
    svc: SheetService,
    role: str,
    prompt: str,
    context_tabs: Sequence[str],
    recent_history: tuple[tuple[str, str], ...],
    prior_workbook_scopes: Sequence[str],
    access_policy: UserSheetAccessPolicy | None = None,
) -> DirectFastAnswer | None:
    """Synthesizes a 0-token multi-chart ```dashboard JSON response for standard dashboard requests."""
    if not svc.is_dashboard_request(prompt) or svc.is_custom_dashboard_request(prompt):
        return None
    all_safe_wbs, all_prepared, all_indexes = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    if not all_safe_wbs:
        return None

    prior_user_turns = [
        text for sender, text in recent_history if sender == "user" and text.strip()
    ]
    prior_assistant_snippet = svc.extract_prior_assistant_snippet(recent_history)
    (
        scoped_wbs,
        scoped_prepared,
        _scoped_indexes,
        _requested_targets,
        is_followup,
        is_pure_knowledge,
        _sheet_related,
        switched_workbook,
    ) = svc._resolve_turn_scope(
        safe_workbooks=all_safe_wbs,
        query=prompt,
        context_tabs=context_tabs,
        prior_user_turns=prior_user_turns,
        prior_assistant_snippet=prior_assistant_snippet,
        prior_workbook_scopes=prior_workbook_scopes,
        prepared_workbooks=all_prepared,
        search_indexes=all_indexes,
    )
    if is_pure_knowledge or not scoped_wbs or not scoped_prepared:
        return None

    allow_history = bool(
        is_followup and (not switched_workbook or svc.has_same_period_cue(prompt))
    )
    effective_time_turns: tuple[str, ...] = (
        tuple(prior_user_turns[-4:]) if allow_history else ()
    )
    dashboard_text = build_deterministic_dashboard_response(
        scoped_wbs,
        scoped_prepared,
        query=prompt,
        fallback_queries=effective_time_turns,
    )
    active_keys = tuple(
        sorted(
            str(wb.get("mentionKey", "")).lower()
            for wb in scoped_wbs
            if wb.get("mentionKey")
        )
    )
    return DirectFastAnswer(
        text=dashboard_text,
        source="python_dashboard",
        active_workbook_keys=active_keys,
    )


_SINGLE_CHART_COMPLEX_RE = re.compile(
    r"\b(?:forecast|predict|risk|dropout|anomal|outlier|correlat|reconcil|custom|compare\s+sheets|cross[\s-]*sheet)\b",
    re.IGNORECASE,
)


def _try_deterministic_single_chart_answer(
    *,
    svc: SheetService,
    role: str,
    prompt: str,
    context_tabs: Sequence[str],
    recent_history: tuple[tuple[str, str], ...],
    prior_workbook_scopes: Sequence[str],
    access_policy: UserSheetAccessPolicy | None = None,
) -> DirectFastAnswer | None:
    """Extracts the single best matching official DOH-TRCLU chart from Python presets in <10ms (0 tokens)."""
    if _SINGLE_CHART_COMPLEX_RE.search(prompt):
        return None
    all_safe_wbs, all_prepared, all_indexes = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    if not all_safe_wbs:
        return None
    prior_user_turns = [t for s, t in recent_history if s == "user" and t.strip()]
    prior_assistant_snippet = svc.extract_prior_assistant_snippet(recent_history)
    (
        scoped_wbs,
        scoped_prepared,
        _scoped_indexes,
        _requested_targets,
        is_followup,
        is_pure_knowledge,
        _sheet_related,
        switched_workbook,
    ) = svc._resolve_turn_scope(
        safe_workbooks=all_safe_wbs,
        query=prompt,
        context_tabs=context_tabs,
        prior_user_turns=prior_user_turns,
        prior_assistant_snippet=prior_assistant_snippet,
        prior_workbook_scopes=prior_workbook_scopes,
        prepared_workbooks=all_prepared,
        search_indexes=all_indexes,
    )
    if is_pure_knowledge or len(scoped_wbs) != 1 or len(scoped_prepared) != 1:
        return None
    wb_key = str(scoped_wbs[0].get("mentionKey", "")).lower()
    if wb_key and _has_blocking_pinned_rule(role, frozenset({wb_key}), is_count_query=True):
        return None

    allow_history = bool(is_followup and (not switched_workbook or svc.has_same_period_cue(prompt)))
    dash_md = build_deterministic_dashboard_response(
        scoped_wbs,
        scoped_prepared,
        query=prompt,
        fallback_queries=tuple(prior_user_turns[-4:]) if allow_history else (),
    )
    start = dash_md.find("```dashboard")
    if start == -1:
        return None
    body_start = dash_md.find("\n", start)
    end = dash_md.find("```", body_start + 1)
    if body_start == -1 or end == -1:
        return None
    try:
        dash_obj = json.loads(dash_md[body_start + 1 : end])
    except (ValueError, TypeError):
        return None
    charts = dash_obj.get("charts") if isinstance(dash_obj, dict) else None
    if not isinstance(charts, list) or not charts:
        return None

    p_low = prompt.lower()
    requested_type = (
        "pie" if "pie" in p_low
        else "line" if "line" in p_low
        else "area" if "area" in p_low
        else "bar" if "bar" in p_low
        else ""
    )
    q_tokens = {
        tok
        for tok in re.split(r"[^a-z0-9]+", _INLINE_MENTION_RE.sub("", p_low))
        if len(tok) >= 3
        and tok not in {"make", "chart", "graph", "plot", "bar", "pie", "line", "show", "give", "the", "for", "from", "with"}
    }
    best_chart = None
    best_score = -1
    for ch in charts:
        if not isinstance(ch, dict):
            continue
        hay = f"{ch.get('title', '')} {ch.get('subtitle', '')}".lower()
        score = sum(3 for t in q_tokens if t in hay)
        if score > best_score:
            best_score = score
            best_chart = ch
    # Only fast-path when query clearly matches one of the standard preset panels
    if best_chart is None or best_score <= 0:
        return None

    chosen = dict(best_chart)
    chosen.pop("span", None)
    if requested_type and (requested_type != "pie" or len(chosen.get("series") or []) <= 1):
        chosen["chartType"] = requested_type
    if dash_obj.get("kpis") and not chosen.get("kpis"):
        chosen["kpis"] = list(dash_obj["kpis"])[:3]
    chart_json = json.dumps(chosen, indent=2, ensure_ascii=False)
    wb_title = sanitize_prompt_label(scoped_wbs[0].get("workbookTitle", "Workbook"), 64)
    return DirectFastAnswer(
        text=f"```chart\n{chart_json}\n```\nGenerated **{chosen.get('title', wb_title)}** directly from live {wb_title} records.",
        source="python_single_chart",
        active_workbook_keys=(wb_key,) if wb_key else (),
    )


def try_direct_fast_answer(
    *,
    svc: SheetService,
    prompt: str,
    role: str,
    context_tabs: Sequence[str] = (),
    recent_history: tuple[tuple[str, str], ...] = (),
    prior_workbook_scopes: Sequence[str] = (),
    verify_mode: bool = False,
    implicit_feedback_flagged: bool = False,
    access_policy: UserSheetAccessPolicy | None = None,
) -> DirectFastAnswer | None:
    """Attempts a conservative, 100%-exact, RBAC-safe Python answer (0 Gemini tokens); returns None to fall through."""
    cleaned = (prompt or "").strip()
    if not cleaned or verify_mode or implicit_feedback_flagged:
        return None

    parsed_slash = parse_slash_command(cleaned)
    if parsed_slash is not None:
        if parsed_slash.direct_pulse:
            from app.python_query_tool import build_daily_clinical_pulse

            alerts = build_daily_clinical_pulse(
                svc=svc, role=role, access_policy=access_policy
            )
            if not alerts:
                return DirectFastAnswer(
                    text="Daily Clinical Pulse: All permitted sheets look healthy with no urgent operational alerts right now.",
                    source="python_pulse",
                )
            bullet_lines = [
                f"- **{a['title']}** — {a['detail']}" for a in alerts
            ]
            return DirectFastAnswer(
                text="### Daily Clinical Pulse (Live · 0 API Tokens)\n\n" + "\n".join(bullet_lines),
                source="python_pulse",
            )
        if parsed_slash.force_reasoning:
            return None
        cleaned = parsed_slash.expanded_prompt

    # 0. Standard multi-chart dashboard synthesis (supports Turn 1 + multi-turn filter follow-ups; custom ML dashboards fall through to Gemini)
    spelled = normalize_domain_spelling(cleaned)
    if svc.is_dashboard_request(spelled):
        return _try_deterministic_dashboard_answer(
            svc=svc,
            role=role,
            prompt=spelled,
            context_tabs=context_tabs,
            recent_history=recent_history,
            prior_workbook_scopes=prior_workbook_scopes,
            access_policy=access_policy,
        )

    # 0b. Deterministic single-chart fast path (0 tokens, <10ms) for standard sex/age/trend/status/demographics charts
    bilingual_clean = normalize_bilingual_query(cleaned)
    if svc.is_chart_request(bilingual_clean) and not svc.is_dashboard_request(bilingual_clean):
        single_chart_hit = _try_deterministic_single_chart_answer(
            svc=svc,
            role=role,
            prompt=bilingual_clean,
            context_tabs=context_tabs,
            recent_history=recent_history,
            prior_workbook_scopes=prior_workbook_scopes,
            access_policy=access_policy,
        )
        if single_chart_hit is not None:
            return single_chart_hit
        return None

    if recent_history or svc.wants_expanded_format(bilingual_clean):
        return None

    # 1. Pure casual greetings & acknowledgments
    if _PURE_GREETING_RE.match(cleaned):
        return DirectFastAnswer(
            text=(
                "Hello! I'm HAMAKA, the DOH-TRCLU AI assistant — ask me about "
                "TRC programs, policies, fees, or connected census sheets."
            ),
            source="greeting_fast_path",
        )
    if _PURE_THANKS_RE.match(cleaned):
        return DirectFastAnswer(
            text="You're welcome! Ask anytime if you need help with DOH-TRCLU data or policies.",
            source="greeting_fast_path",
        )

    # 2. Exact Admin-Verified Q&A match (respects RBAC, pinned rules, and explicit context_tabs/@mention scope)
    permitted_keys = frozenset(
        m_key.lower()
        for m_key, _title in svc.get_workbook_metadata_for_role(
            role=role, access_policy=access_policy
        )
        if m_key
    )
    explicit_keys = frozenset(
        t.strip().lstrip("@").lower()
        for t in (*context_tabs, *_INLINE_MENTION_RE.findall(cleaned))
        if t.strip()
    )
    vk_wb_keys = (
        permitted_keys & explicit_keys if explicit_keys else permitted_keys
    )
    vk_hit = _try_exact_verified_knowledge_answer(cleaned, role, vk_wb_keys)
    if vk_hit is not None:
        return vk_hit

    # 3. Unambiguous single-workbook total / male / female count (respects RBAC + Patients vs Clients)
    return _try_exact_single_workbook_count(
        svc=svc,
        role=role,
        prompt=cleaned,
        context_tabs=context_tabs,
        access_policy=access_policy,
    )
