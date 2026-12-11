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
from app.dialogue_guard import try_dialogue_guard
from app.knowledge_service import knowledge_service
from app.query_router import (
    extract_negated_terms,
    normalize_bilingual_query,
    strip_conversational_wrappers,
)
from app.security_guard import (
    K_ANONYMITY_THRESHOLD,
    MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN,
    detect_bulk_export_attempt,
    detect_prompt_injection_or_extraction,
    detect_restricted_name_probe,
    format_k_safe_count,
    get_trc_database_custodian_hint,
    is_filtered_count_suppressed,
    is_knowledge_only_blocked_data_query,
    is_small_cell_suppressed,
    is_tagalog_query,
)
from app.slash_commands import SLASH_COMMAND_SPECS, parse_slash_command
from app.spell_normalizer import fuzzy_token_matches_any, normalize_domain_spelling
from app.semantic_rag import char_trigram_similarity
from app.sheet_analytics import (
    PreparedWorkbook,
    _collect_scope_clients,
    _filter_rows_by_time,
    _normalize_sex,
    compact_header_label,
    extract_query_time_filter,
    find_latest_encoded_date,
    has_person_identity_for_rows,
    is_non_empty_entry,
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
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|kumusta|kamusta|magandang\s+(?:umaga|hapon|gabi|araw)|yo)[!., ]*$",
    re.IGNORECASE,
)
_PURE_THANKS_RE = re.compile(
    r"^\s*(?:thanks|thank\s+you|salamat|maraming\s+salamat|ty)[!., ]*$",
    re.IGNORECASE,
)
_ACCESS_INQUIRY_RE = re.compile(
    r"^\s*(?:what|which)\s+(?:google\s+)?(?:sheets?|workbooks?|databases?)\s+(?:can\s+i|do\s+i\s+have)\s+(?:access|see|view|use)"
    r"|^\s*(?:what\s+(?:are|is)\s+my|show\s+my|check\s+my)\s+(?:sheet\s+)?(?:access|permissions?|access\s+level)\b"
    r"|^\s*(?:why\s+(?:can(?:'t|\s+not)\s+i\s+see|are\s+(?:the\s+)?names?\s+hidden|is\s+(?:this|that)\s+(?:hidden|restricted|suppressed))|how\s+(?:do\s+i|can\s+i|to)\s+(?:get|request)\s+(?:sheet\s+|name\s+)?access)"
    r"|^\s*(?:anong|ano\s+ang)\s+(?:mga\s+)?(?:sheets?|workbooks?|access|permissions?)\s+(?:ang\s+)?(?:pwede|puwede|meron|mayroon)"
    r"|^\s*bakit\s+(?:nakatago|hindi\s+ko\s+makita|restricted)\s+(?:ang\s+)?(?:mga\s+)?(?:pangalan|names?|sheets?|datos|bilang)\b",
    re.IGNORECASE,
)

# Disqualifies any nuanced, analytical, multi-condition, or filtered query from deterministic count bypass
_FAST_PATH_DISQUALIFY_RE = re.compile(
    r"\b(?:why|explain|compare|comparison|versus|vs|trend|trends|forecast|predict|"
    r"risk|dropout|anomal|outlier|correlat|reconcil|summarize|summary|overview|"
    r"recommend|diagnos|treatment|symptom|dosage|medication|withdrawal|side\s+effects?|"
    r"percentage|percent|ratio|rate|average|avg|median|mean|sum|duration|stay|"
    r"not|hindi|maliban|walang|except|excluding|without|between|after|before|since|until|during|"
    r"minors?|underage|youth|seniors?|elderly|older|younger|over|under|below|above|"
    r"stock|stocks|expiring|fee|fees|cost|price|pricelist|magkano|requirements?|policy|steps|"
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
    r"|(?P<noun>patients?|clients?|residents?|records?|entries|rows?|admitted|enrolled|admissions?))"
    r"(?:\s+(?:are\s+there|do\s+we\s+have|are|in\s+total|total))?"
    r"(?:\s+(?:in|on|from|under|for)\s+(?:the\s+)?(?P<scope>[^\s?.,!]+(?:\s+[^\s?.,!]+)*))?\s*\??\s*$",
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
    ref_docs_cache_version: int = 0


@dataclass(frozen=True, slots=True)
class CachedAnswerEntry:
    """Immutable cached response payload stored under strict RBAC key isolation."""

    text: str
    matched_knowledge_ids: tuple[str, ...]
    matched_corpus_ids: tuple[str, ...]
    active_workbook_keys: tuple[str, ...]
    stored_at: float
    follow_ups: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DirectFastAnswer:
    """Deterministic Python answer returned without calling Gemini (0 LLM tokens)."""

    text: str
    source: str
    matched_knowledge_ids: tuple[str, ...] = ()
    active_workbook_keys: tuple[str, ...] = ()
    security_event: tuple[str, str, str] | None = None
    suggested_followups: tuple[str, ...] = ()
    follow_ups: tuple[str, ...] = ()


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


_CACHE_DIGIT_TOKEN_RE = re.compile(r"\d+")
_CACHE_ENTITY_LOOKUP_RE = re.compile(
    r"\b(?:find|lookup|look\s+up|search|status\s+of|record\s+for|records\s+for|dossier|"
    r"who\s+is|who\s+was|given\s+to|availed\s+by|received\s+by|rendered\s+to|"
    r"services?\s+(?:of|for|given\s+to))\b",
    re.IGNORECASE,
)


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
        # Never fuzzy-replay person/entity lookups to prevent cross-patient PHI bleed (e.g., Juan vs Juana)
        if _CACHE_ENTITY_LOOKUP_RE.search(key.normalized_query):
            return None
        query_digits = tuple(_CACHE_DIGIT_TOKEN_RE.findall(key.normalized_query))
        query_negated = extract_negated_terms(key.normalized_query)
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
                    or cand_key.ref_docs_cache_version != key.ref_docs_cache_version
                    or cand_key.model_name != key.model_name
                    or cand_key.thinking_level != key.thinking_level
                    or cand_key.active_workbook_keys != key.active_workbook_keys
                    or cand_key.wants_expanded != key.wants_expanded
                    or cand_key.api_key_fingerprint != key.api_key_fingerprint
                ):
                    continue
                if tuple(_CACHE_DIGIT_TOKEN_RE.findall(cand_key.normalized_query)) != query_digits:
                    continue
                if extract_negated_terms(cand_key.normalized_query) != query_negated:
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

    raw_explicit = [
        *(t.strip().lstrip("@") for t in (context_tabs or ()) if t and t.strip()),
        *(_INLINE_MENTION_RE.findall(prompt or "")),
    ]
    explicit_targets: set[str] = set()
    for raw_tok in raw_explicit:
        fuzzy_mk = svc.resolve_fuzzy_permitted_mention(raw_tok, safe_wbs)
        explicit_targets.add(fuzzy_mk.lower() if fuzzy_mk else raw_tok.lower())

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
        clean_scope_mention = scope_phrase.strip()
        is_pure_fuzzy_mention_scope = bool(
            clean_scope_mention.startswith("@")
            and len(clean_scope_mention.split()) == 1
            and svc.resolve_fuzzy_permitted_mention(clean_scope_mention, [matched[0][0]])
        )
        if (
            scope_phrase
            and not is_pure_fuzzy_mention_scope
            and not _scope_matches_workbook_cleanly(scope_phrase, matched[0][0])
        ):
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
        if len(matched) == 1:
            return matched[0]
        # Fallback to natural DOH-TRCLU clinical alias matcher (e.g., "F4", "ER detox", "expiring meds")
        alias_wbs = svc._match_workbooks_by_title(scope_phrase, safe_wbs)
        if len(alias_wbs) == 1:
            target_id = id(alias_wbs[0])
            for wb, prep in zip(safe_wbs, prepared_wbs):
                if id(wb) == target_id:
                    return wb, prep
        return None

    # Also check if natural clinical alias appears anywhere in prompt (e.g., "How many residential patients?")
    alias_prompt_wbs = svc._match_workbooks_by_title(prompt, safe_wbs)
    if len(alias_prompt_wbs) == 1:
        target_id = id(alias_prompt_wbs[0])
        for wb, prep in zip(safe_wbs, prepared_wbs):
            if id(wb) == target_id:
                return wb, prep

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


def _entity_noun_for_workbook_tl(wb: dict[str, Any]) -> str:
    """Returns official DOH-TRCLU Filipino noun: 'pasyente' for MedDetox/Residential, else 'kliyente'."""
    spec = match_institutional_database(
        workbook_title=str(wb.get("workbookTitle", "")),
        mention_key=str(wb.get("mentionKey", "")),
        headers=wb.get("headers") or (),
        tab_names=wb.get("tabNames") or (),
    )
    if spec is not None and spec.db_number in _PATIENT_DB_NUMBERS:
        return "pasyente"
    return "kliyente"


def _parent_total_fallback_sentence(
    wb: dict[str, Any],
    prep: PreparedWorkbook,
    *,
    wb_title: str,
    is_tl: bool,
) -> str:
    """Returns a safe broader parent-workbook total (>= 5) so suppressed small cells still provide useful context."""
    parent_total = len(prep.active_rows)
    if parent_total < K_ANONYMITY_THRESHOLD:
        return ""
    has_id = has_person_identity_for_rows(prep.active_rows, prep.schema)
    parent_uniq = (
        len(_collect_scope_clients(prep.active_rows, prep.schema.primary_name, prep.schema.headers))
        if has_id
        else 0
    )
    if 0 < parent_uniq < K_ANONYMITY_THRESHOLD:
        return ""
    if is_tl:
        noun_tl = _entity_noun_for_workbook_tl(wb)
        if 0 < parent_uniq != parent_total:
            return (
                f" Sa kabuuan, may **{parent_uniq:,} unique na {noun_tl}** sa **{parent_total:,} active records** "
                f"sa **{wb_title}**."
            )
        return f" Sa kabuuan, may **{parent_total:,} active na {noun_tl}** sa **{wb_title}**."
    noun_en = _entity_noun_for_workbook(wb, parent_uniq or parent_total)
    if 0 < parent_uniq != parent_total:
        return (
            f" Overall, **{wb_title}** currently has **{parent_uniq:,} unique {noun_en}** "
            f"across **{parent_total:,} active records**."
        )
    return f" Overall, **{wb_title}** currently has **{parent_total:,} active {noun_en}**."


def _try_exact_single_workbook_count(
    svc: SheetService,
    role: str,
    prompt: str,
    context_tabs: Sequence[str],
    access_policy: UserSheetAccessPolicy | None = None,
) -> DirectFastAnswer | None:
    """Answers unambiguous single-workbook total/male/female counts directly from RBAC-filtered PreparedWorkbook."""
    is_tl = is_tagalog_query(prompt)
    bilingual_prompt = normalize_bilingual_query(
        strip_conversational_wrappers(prompt or "")
    )
    cleaned_no_mentions = _WHITESPACE_RE.sub(
        " ", _INLINE_MENTION_RE.sub("", bilingual_prompt)
    ).strip()
    if not cleaned_no_mentions or _FAST_PATH_DISQUALIFY_RE.search(cleaned_no_mentions):
        return None
    time_filter = extract_query_time_filter(cleaned_no_mentions)
    # Strip recognized explicit, rolling, and relative time phrases from the tail so _SIMPLE_COUNT_QUERY_RE cleanly matches
    cleaned_for_count = re.sub(
        r"\b(?:in|for|during|of|as\s+of)?\s*(?:(?:last|past|previous|next|within)\s+\d{1,3}\s+(?:days?|weeks?|months?)|q[1-4]\s+20\d{2}|(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\s+20\d{2}|20\d{2}|today|yesterday|this\s+week|last\s+week|previous\s+week|this\s+month|last\s+month|previous\s+month|this\s+quarter|last\s+quarter|ytd|year[\s-]+to[\s-]+date|this\s+year|last\s+year)\b",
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
        # Smart Ambiguity Handling: if user has 2+ permitted sheets and asked a general count with no sheet named, show a compact per-sheet table!
        if not scope_raw and not context_tabs and not _INLINE_MENTION_RE.search(prompt or "") and not sex_raw:
            safe_wbs, prepared_wbs, _ = svc._get_role_bundle(
                role=role, access_policy=access_policy
            )
            if len(safe_wbs) >= 2:
                table_lines = [
                    "| Permitted Sheet | Active Records | Unique Individuals |"
                    if not is_tl
                    else "| Permitted Sheet | Active Records | Unique na Indibidwal |",
                    "|---|---:|---:|",
                ]
                wb_keys: list[str] = []
                for wb_item, prep_item in zip(safe_wbs[:10], prepared_wbs[:10]):
                    w_title = sanitize_prompt_label(wb_item.get("workbookTitle", "Workbook"), 48) or "Workbook"
                    mk = str(wb_item.get("mentionKey", "")).lower()
                    if mk:
                        wb_keys.append(mk)
                    sub_rows = (
                        _filter_rows_by_time(prep_item.active_rows, prep_item.schema.date_cols, time_filter)[0]
                        if (time_filter.is_active and prep_item.schema.date_cols)
                        else prep_item.active_rows
                    )
                    enf_k = bool(wb_item.get("_namesRedacted"))
                    row_lbl = format_k_safe_count(len(sub_rows), enforce_k=enf_k)
                    if has_person_identity_for_rows(sub_rows, prep_item.schema):
                        u_n = len(_collect_scope_clients(sub_rows, prep_item.schema.primary_name, prep_item.schema.headers))
                        uniq_lbl = format_k_safe_count(u_n, enforce_k=enf_k)
                    else:
                        uniq_lbl = "—"
                    table_lines.append(f"| **{w_title}** | {row_lbl} | {uniq_lbl} |")
                tf_note = f" ({time_filter.format_label()})" if time_filter.is_active else ""
                headline = (
                    f"Narito ang aktibong bilang sa iyong **{len(safe_wbs)}** permitted Google Sheet(s){tf_note}:"
                    if is_tl
                    else f"Here is the active count across your **{len(safe_wbs)}** permitted Google Sheet(s){tf_note}:"
                )
                return DirectFastAnswer(
                    text=headline + "\n\n" + "\n".join(table_lines),
                    source="python_multi_sheet_count",
                    active_workbook_keys=tuple(sorted(wb_keys)),
                )
        return None

    wb, prep = resolved
    schema = prep.schema
    if time_filter.is_active:
        rows, _tf_desc = _filter_rows_by_time(prep.active_rows, schema.date_cols, time_filter)
        period_suffix = f" ({time_filter.format_label()})"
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

    enforce_k = bool(wb.get("_namesRedacted"))
    parent_fallback = (
        _parent_total_fallback_sentence(wb, prep, wb_title=wb_title, is_tl=is_tl)
        if enforce_k
        else ""
    )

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
        # Anti-zero existence oracle on narrow filtered Other-Info-Only queries: mask 0..4 identically
        if is_filtered_count_suppressed(count, enforce_k=enforce_k) or (
            has_name_cols and is_filtered_count_suppressed(uniq_cnt, enforce_k=enforce_k)
        ):
            if is_tl:
                sex_tl = "lalaking" if target_sex == "Male" else "babaeng"
                noun_tl = _entity_noun_for_workbook_tl(wb)
                msg = (
                    f"Mas mababa sa {K_ANONYMITY_THRESHOLD} (< {K_ANONYMITY_THRESHOLD} suppressed) na {sex_tl} {noun_tl} "
                    f"ang tumugma sa **{wb_title}**{period_suffix} — itinatago ang eksaktong bilang na mababa sa "
                    f"{K_ANONYMITY_THRESHOLD} para sa proteksyon ng privacy (RA 10173).{parent_fallback}"
                )
            else:
                noun_en = _entity_noun_for_workbook(wb, 2)
                msg = (
                    f"Fewer than {K_ANONYMITY_THRESHOLD} (< {K_ANONYMITY_THRESHOLD} suppressed) "
                    f"{target_sex.lower()} {noun_en} matched in **{wb_title}**{period_suffix} — "
                    f"exact counts under {K_ANONYMITY_THRESHOLD} are hidden to protect privacy under RA 10173.{parent_fallback}"
                )
            return DirectFastAnswer(
                text=msg,
                source="python_exact_count_k_suppressed",
                active_workbook_keys=active_keys,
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
    is_k_blocked = (
        is_filtered_count_suppressed(total, enforce_k=enforce_k)
        or (has_name_cols and is_filtered_count_suppressed(uniq_cnt, enforce_k=enforce_k))
        if time_filter.is_active
        else (
            is_small_cell_suppressed(total, enforce_k=enforce_k)
            or is_small_cell_suppressed(uniq_cnt, enforce_k=enforce_k)
        )
    )
    if is_k_blocked:
        fallback_note = parent_fallback if time_filter.is_active else ""
        if is_tl:
            noun_tl = _entity_noun_for_workbook_tl(wb)
            msg = (
                f"Mas mababa sa {K_ANONYMITY_THRESHOLD} (< {K_ANONYMITY_THRESHOLD} suppressed) na {noun_tl} "
                f"ang tumugma sa **{wb_title}**{period_suffix} — itinatago ang eksaktong bilang na mababa sa "
                f"{K_ANONYMITY_THRESHOLD} para sa proteksyon ng privacy (RA 10173).{fallback_note}"
            )
        else:
            noun_en = _entity_noun_for_workbook(wb, 2)
            msg = (
                f"Fewer than {K_ANONYMITY_THRESHOLD} (< {K_ANONYMITY_THRESHOLD} suppressed) "
                f"active {noun_en} matched in **{wb_title}**{period_suffix} — "
                f"exact counts under {K_ANONYMITY_THRESHOLD} are hidden to protect privacy under RA 10173.{fallback_note}"
            )
        return DirectFastAnswer(
            text=msg,
            source="python_exact_count_k_suppressed",
            active_workbook_keys=active_keys,
        )
    zero_date_note = ""
    if time_filter.is_active and len(rows) == 0 and not enforce_k:
        latest_dt = find_latest_encoded_date(prep.active_rows, schema.date_cols)
        if latest_dt is not None:
            zero_date_note = (
                f" — ang pinakabagong naka-encode na petsa sa sheet na ito ay **{latest_dt.isoformat()}**"
                if is_tl
                else f" — the latest encoded date in this sheet is **{latest_dt.isoformat()}**"
            )

    if 0 < uniq_cnt != total:
        noun = _entity_noun_for_workbook(wb, uniq_cnt)
        verb = "is" if uniq_cnt == 1 else "are"
        rec_noun = "record" if total == 1 else "records"
        return DirectFastAnswer(
            text=(
                f"There {verb} **{uniq_cnt:,} unique {noun}** across **{total:,} active "
                f"{rec_noun}** in {wb_title}{period_suffix}{zero_date_note}."
            ),
            source="python_exact_count",
            active_workbook_keys=active_keys,
        )
    noun = _entity_noun_for_workbook(wb, total)
    verb = "is" if total == 1 else "are"
    return DirectFastAnswer(
        text=f"There {verb} **{total:,} active {noun}** in {wb_title}{period_suffix}{zero_date_note}.",
        source="python_exact_count",
        active_workbook_keys=active_keys,
    )


_ADMIN_ROSTER_DISPLAY_CAP = 50
_ROSTER_TIME_STRIP_RE = re.compile(
    r"\b(?:in|for|during|of|as\s+of)?\s*(?:(?:last|past|previous|next|within)\s+\d{1,3}\s+(?:days?|weeks?|months?)|q[1-4]\s+20\d{2}|(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\s+20\d{2}|20\d{2}|today|yesterday|this\s+week|last\s+week|previous\s+week|this\s+month|last\s+month|previous\s+month|this\s+quarter|last\s+quarter|ytd|year[\s-]+to[\s-]+date|this\s+year|last\s+year)\b",
    re.IGNORECASE,
)
_ROSTER_DISQUALIFY_RE = re.compile(
    r"\b(?:why|explain|analyze|analysis|compare|comparison|versus|vs|trend|trends|forecast|predict|"
    r"risk|dropout|anomal|outlier|correlat|reconcil|summarize|summary|overview|profile|"
    r"recommend|diagnos|treatment|symptom|dosage|medication|withdrawal|side\s+effects?|"
    r"percentage|percent|ratio|rate|average|avg|median|mean|sum|duration|stay|"
    r"not|hindi|maliban|walang|except|excluding|without|between|after|before|since|until|during|"
    r"minors?|underage|youth|seniors?|elderly|older|younger|over|under|below|above|"
    r"stock|stocks|expiring|fee|fees|cost|price|pricelist|magkano|requirements?|policy|steps|"
    r"phase|province|municipality|city|barangay|address|dorm|dormitory|tab|age|status|service|services|"
    r"referral|enlist|enlisted|tranche|disposition|category|type|class|reason|remarks?|notes?|"
    r"maifip|eligib|discount|indigent|chart|graph|plot|dashboard|report|breakdown|"
    r"all\s+sheets|all\s+workbooks|all\s+databases|each|per|by|and|with)\b",
    re.IGNORECASE,
)
_SIMPLE_ROSTER_QUERY_RE = re.compile(
    r"^\s*(?:(?:list|show(?:\s+me)?|display|give(?:\s+me)?|name|ilista|ipakita)\s+"
    r"(?:(?:the|all|a\s+list\s+of|the\s+names\s+of|names\s+of|roster\s+of|ang|mga)\s+)*"
    r"|(?:who\s+are|sino\s+(?:ang\s+)?(?:mga\s+)?)\s*(?:the\s+|all\s+|mga\s+)*)"
    r"(?:(?:active|current|enrolled|admitted|registered|listed)\s+)*"
    r"(?:(?P<sex>males?|females?|men|women|lalaki|babae)\s+)?"
    r"(?P<noun>patients?|clients?|residents?|pasyente|kliyente|names?|roster|enrollees?)"
    r"(?:\s+(?:in|on|from|under|for|sa)\s+(?:the\s+)?(?P<scope>[^\s?.,!]+(?:\s+[^\s?.,!]+)*))?\s*\??\s*$",
    re.IGNORECASE,
)
_PERSON_LOOKUP_QUERY_RE = re.compile(
    r"^\s*(?:(?:find|lookup|look\s+up|search(?:\s+for)?|check(?:\s+(?:the\s+)?(?:record|records|entry|info|profile)\s+(?:of|for))?|hanapin(?:\s+si)?)\s+"
    r"(?:(?:patient|client|resident|mr\.?|ms\.?|mrs\.?)\s+)?"
    r"(?P<name>[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'., -]{2,56}?)"
    r"(?:\s+(?:in|on|from|under|at|sa)\s+(?:the\s+)?(?P<scope>[^\s?.,!]+(?:\s+[^\s?.,!]+)*))?"
    r"|is\s+(?:(?:patient|client|resident)\s+)?"
    r"(?P<is_name>[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'., -]{2,56}?)\s+"
    r"(?:admitted|enrolled|listed|registered|active|in|on|at)(?:\s+(?:in|on|from|at)\s+(?:the\s+)?(?P<is_scope>[^\s?.,!]+(?:\s+[^\s?.,!]+)*))?)\s*\??\s*$",
    re.IGNORECASE,
)
_LOOKUP_NON_NAME_WORDS = frozenset(
    {
        "all", "any", "the", "my", "our", "their", "active", "current", "total",
        "patient", "patients", "client", "clients", "resident", "residents",
        "record", "records", "row", "rows", "entry", "entries", "sheet", "sheets",
        "workbook", "database", "census", "summary", "report", "chart", "dashboard",
        "male", "males", "female", "females", "men", "women", "status", "policy",
        "fee", "fees", "price", "pricelist", "stock", "stocks", "count", "how",
        "many", "who", "what", "which", "where", "when", "why", "from", "with",
        "without", "between", "after", "before", "maifip", "eligible", "san",
        "fernando", "bauang", "la", "union", "residential", "meddetox", "opd",
        "aftercare", "outpatient", "pharmacy", "konsulta", "yakap", "subcart",
    }
)


def _format_roster_row_detail(row: dict[str, str], schema: Any, *, names_only: bool) -> str:
    """Formats a single verified spreadsheet row with verbatim person name and compact fields."""
    person_name = schema.extract_person_name(row, max_len=64)
    if not is_non_empty_entry(person_name):
        return ""
    if names_only:
        return f"**{person_name}**"
    extras: list[str] = []
    if schema.sex_col:
        sex_val = sanitize_prompt_label(row.get(schema.sex_col, ""), 24)
        if is_non_empty_entry(sex_val):
            extras.append(sex_val)
    split_cols = resolve_split_name_columns(schema.headers)
    skip_cols = {"_Tab", "_Anon_Person_Id", schema.primary_name, schema.sex_col} | (
        {c for c in split_cols if c} if split_cols else set()
    )
    for col in schema.headers:
        if col in skip_cols:
            continue
        val = sanitize_prompt_label(row.get(col, ""), 42)
        if is_non_empty_entry(val):
            extras.append(f"{compact_header_label(col, 24)}: {val}")
        if len(extras) >= 4:
            break
    return f"**{person_name}** ({' · '.join(extras)})" if extras else f"**{person_name}**"


def _try_exact_single_workbook_roster(
    *,
    svc: SheetService,
    role: str,
    prompt: str,
    context_tabs: Sequence[str],
    access_policy: UserSheetAccessPolicy | None = None,
) -> DirectFastAnswer | None:
    """Returns verbatim RBAC-filtered person names from Python (0 LLM tokens) for straightforward roster requests."""
    is_tl = is_tagalog_query(prompt)
    bilingual_roster = normalize_bilingual_query(
        strip_conversational_wrappers(prompt or "")
    )
    cleaned_no_mentions = _WHITESPACE_RE.sub(
        " ", _INLINE_MENTION_RE.sub("", bilingual_roster)
    ).strip()
    if not cleaned_no_mentions or _ROSTER_DISQUALIFY_RE.search(cleaned_no_mentions):
        return None

    time_filter = extract_query_time_filter(cleaned_no_mentions)
    cleaned_for_roster = _ROSTER_TIME_STRIP_RE.sub("", cleaned_no_mentions)
    cleaned_for_roster = _WHITESPACE_RE.sub(" ", cleaned_for_roster).strip()
    normalized_for_match = re.sub(
        r"\s+(?:in|on|from|under|for|sa)\s*[?!., ]*$",
        "",
        cleaned_for_roster or cleaned_no_mentions,
        flags=re.IGNORECASE,
    ).strip()
    m = _SIMPLE_ROSTER_QUERY_RE.match(normalized_for_match)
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
    if wb.get("_namesRedacted"):
        return None
    schema = prep.schema
    if not (schema.primary_name or resolve_split_name_columns(schema.headers) is not None):
        return None

    mention_key = str(wb.get("mentionKey", "")).lower()
    active_keys = (mention_key,) if mention_key else ()
    if _has_blocking_pinned_rule(role, frozenset(active_keys), is_count_query=False):
        return None

    rows = prep.active_rows
    period_suffix = ""
    if time_filter.is_active:
        rows, _ = _filter_rows_by_time(rows, schema.date_cols, time_filter)
        period_suffix = f" ({time_filter.format_label()})"

    sex_label = ""
    if sex_raw:
        if not schema.sex_col:
            return None
        target_sex = "Male" if sex_raw in {"male", "males", "men", "lalaki"} else "Female"
        rows = [r for r in rows if _normalize_sex(str(r.get(schema.sex_col, ""))) == target_sex]
        sex_label = f"{target_sex.lower()} "

    wb_title = sanitize_prompt_label(wb.get("workbookTitle", "Workbook"), 64) or "Workbook"
    is_admin = bool(
        (access_policy is not None and access_policy.is_admin)
        or (access_policy is None and (role or "user").strip().lower() == "admin")
    )
    names_only = bool(wb.get("_namesOnly"))
    display_cap = _ADMIN_ROSTER_DISPLAY_CAP if is_admin else MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN

    # Deduplicate by normalized person identity while preserving workbook row order
    unique_entries: list[str] = []
    seen_keys: set[str] = set()
    for r in rows:
        nm = schema.extract_person_name(r, max_len=64)
        if not is_non_empty_entry(nm):
            continue
        norm_key = _normalize_alnum(nm)
        if norm_key in seen_keys:
            continue
        seen_keys.add(norm_key)
        if len(unique_entries) < display_cap:
            formatted = _format_roster_row_detail(r, schema, names_only=names_only)
            if formatted:
                unique_entries.append(formatted)

    total_unique = len(seen_keys)
    noun = _entity_noun_for_workbook(wb, total_unique)
    if total_unique == 0:
        msg = (
            f"Walang nahanap na {sex_label}{noun} sa **{wb_title}**{period_suffix}."
            if is_tl
            else f"No matching {sex_label}{noun} were found in **{wb_title}**{period_suffix}."
        )
        return DirectFastAnswer(
            text=msg,
            source="python_roster_lookup",
            active_workbook_keys=active_keys,
        )

    shown_count = len(unique_entries)
    if shown_count < total_unique:
        if not is_admin:
            header = (
                f"Showing the first **{shown_count}** of **{total_unique:,}** {sex_label}{noun} in **{wb_title}**{period_suffix} "
                f"(non-admin display cap: {MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN} named records per reply under RA 10173):"
            )
        else:
            header = (
                f"Showing the first **{shown_count}** of **{total_unique:,}** {sex_label}{noun} in **{wb_title}**{period_suffix}:"
            )
    else:
        header = (
            f"Here are all **{total_unique:,}** {sex_label}{noun} in **{wb_title}**{period_suffix}:"
        )

    lines = [f"{idx}. {entry}" for idx, entry in enumerate(unique_entries, start=1)]
    return DirectFastAnswer(
        text=header + "\n\n" + "\n".join(lines),
        source="python_roster_lookup",
        active_workbook_keys=active_keys,
    )


def _try_exact_person_lookup(
    *,
    svc: SheetService,
    role: str,
    prompt: str,
    context_tabs: Sequence[str],
    access_policy: UserSheetAccessPolicy | None = None,
) -> DirectFastAnswer | None:
    """Deterministically looks up a specific person name in Python (0 LLM tokens) to prevent fabricated bios."""
    is_tl = is_tagalog_query(prompt)
    bilingual_roster = normalize_bilingual_query(
        strip_conversational_wrappers(prompt or "")
    )
    cleaned_no_mentions = _WHITESPACE_RE.sub(
        " ", _INLINE_MENTION_RE.sub("", bilingual_roster)
    ).strip()
    if not cleaned_no_mentions:
        return None
    normalized_for_match = re.sub(
        r"\s+(?:in|on|from|under|at|sa)\s*[?!., ]*$",
        "",
        cleaned_no_mentions,
        flags=re.IGNORECASE,
    ).strip()
    m = _PERSON_LOOKUP_QUERY_RE.match(normalized_for_match)
    if not m:
        return None

    target_name = (m.group("name") or m.group("is_name") or "").strip(" \t.,?!")
    scope_raw = (m.group("scope") or m.group("is_scope") or "").strip()
    name_tokens = [
        tok for tok in re.findall(r"[a-z0-9]{2,}", target_name.lower())
    ]
    if len(name_tokens) < 2 or len(name_tokens) > 4:
        return None
    if any(tok in _LOOKUP_NON_NAME_WORDS or tok.isdigit() for tok in name_tokens):
        return None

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
    if wb.get("_namesRedacted"):
        return None
    schema = prep.schema
    if not (schema.primary_name or resolve_split_name_columns(schema.headers) is not None):
        return None

    mention_key = str(wb.get("mentionKey", "")).lower()
    active_keys = (mention_key,) if mention_key else ()
    if _has_blocking_pinned_rule(role, frozenset(active_keys), is_count_query=False):
        return None

    wb_title = sanitize_prompt_label(wb.get("workbookTitle", "Workbook"), 64) or "Workbook"
    is_admin = bool(
        (access_policy is not None and access_policy.is_admin)
        or (access_policy is None and (role or "user").strip().lower() == "admin")
    )
    names_only = bool(wb.get("_namesOnly"))
    cap = 20 if is_admin else MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN

    matches: list[dict[str, str]] = []
    for row in prep.active_rows:
        person_nm = schema.extract_person_name(row, max_len=80).lower()
        if not person_nm:
            continue
        row_tokens = set(re.findall(r"[a-z0-9]{2,}", person_nm))
        if all(tok in row_tokens or tok in person_nm for tok in name_tokens):
            matches.append(row)

    safe_target = sanitize_prompt_label(target_name, 64)
    if not matches:
        msg = (
            f"Walang nahanap na record para kay **{safe_target}** sa **{wb_title}** "
            f"({len(prep.active_rows):,} active records ang sinuri)."
            if is_tl
            else f"No matching record for **{safe_target}** was found in **{wb_title}** "
            f"({len(prep.active_rows):,} active records checked)."
        )
        return DirectFastAnswer(
            text=msg,
            source="python_person_lookup",
            active_workbook_keys=active_keys,
        )

    lines = [
        f"- {formatted}"
        for row in matches[:cap]
        if (formatted := _format_roster_row_detail(row, schema, names_only=names_only))
    ]
    more_note = (
        f" (showing first {len(lines)} of {len(matches):,})"
        if len(matches) > len(lines)
        else ""
    )
    header = (
        f"Found **{len(matches):,}** matching record(s) for **{safe_target}** in **{wb_title}**{more_note}:"
    )
    return DirectFastAnswer(
        text=header + "\n\n" + "\n".join(lines),
        source="python_person_lookup",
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

    # Smart Ambiguity Handling: if user has 2+ non-names-only sheets and asked "Make a dashboard" with no sheet named, ask 1 clean clarification with clickable chips
    explicit_wb_named = bool(
        context_tabs
        or _INLINE_MENTION_RE.search(prompt)
        or svc.is_cross_sheet_request(prompt)
        or svc._match_workbooks_by_title(prompt, all_safe_wbs)
        or is_followup
    )
    chartable_wbs = [wb for wb in scoped_wbs if not wb.get("_namesOnly")]
    if not explicit_wb_named and len(chartable_wbs) >= 2:
        is_tl_dash = is_tagalog_query(prompt)
        chips = tuple(
            f"Make a dashboard for @{wb['mentionKey']}"
            for wb in chartable_wbs[:3]
            if wb.get("mentionKey")
        )
        choices = ", ".join(
            f"**{sanitize_prompt_label(wb.get('workbookTitle', 'Workbook'), 40)}** (`@{wb.get('mentionKey', '')}`)"
            for wb in chartable_wbs[:5]
        )
        clarify_txt = (
            f"Aling database ang gusto mong gawan ng dashboard? Piliin sa ibaba: {choices}."
            if is_tl_dash
            else f"Which database would you like a dashboard for? Choose one below: {choices}."
        )
        return DirectFastAnswer(
            text=clarify_txt,
            source="clarification_fast_path",
            suggested_followups=chips,
        )

    if all(bool(wb.get("_namesOnly")) for wb in scoped_wbs):
        wb = scoped_wbs[0]
        prep = scoped_prepared[0]
        wb_title = sanitize_prompt_label(wb.get("workbookTitle", "Workbook"), 64)
        uniq = len(_collect_scope_clients(prep.active_rows, prep.schema.primary_name, prep.schema.headers))
        return DirectFastAnswer(
            text=(
                f"Your account has **Names-Only (roster)** access on **{wb_title}**, so demographic, date, "
                f"and status columns are restricted and a dashboard cannot be generated. "
                f"I can still check if a specific name is on the roster or summarize the {uniq:,} unique name(s) listed."
            ),
            source="access_adapted_names_only",
            active_workbook_keys=(str(wb.get("mentionKey", "")).lower(),) if wb.get("mentionKey") else (),
        )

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
    if scoped_wbs[0].get("_namesOnly"):
        wb = scoped_wbs[0]
        prep = scoped_prepared[0]
        wb_title = sanitize_prompt_label(wb.get("workbookTitle", "Workbook"), 64)
        uniq = len(_collect_scope_clients(prep.active_rows, prep.schema.primary_name, prep.schema.headers))
        return DirectFastAnswer(
            text=(
                f"Your account has **Names-Only (roster)** access on **{wb_title}**, so demographic and trend "
                f"columns are restricted and charts aren't available. I can still check specific names on the roster "
                f"({uniq:,} unique name(s) listed)."
            ),
            source="access_adapted_names_only",
            active_workbook_keys=(str(wb.get("mentionKey", "")).lower(),) if wb.get("mentionKey") else (),
        )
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


def _build_knowledge_only_notice(
    access_policy: UserSheetAccessPolicy,
    *,
    is_tl: bool = False,
) -> str:
    if access_policy.is_guest:
        if is_tl:
            return (
                "Naka-**Guest Knowledge-Only mode** ka ngayon (0 Google Sheets ang naka-enable). "
                "Mag-sign in gamit ang aprubadong account para makakita ng live Google Sheets — "
                "samantala, pwede kang magtanong tungkol sa DOH-TRCLU programs, 2026 fees, o Citizen's Charter."
            )
        return (
            "You are currently browsing in **Guest Knowledge-Only mode** (0 Google Sheets enabled). "
            "Sign in with an approved account for live Google Sheet access — meanwhile, ask me about DOH-TRCLU "
            "programs, policies, 2026 fees, or the Citizen's Charter."
        )
    if (access_policy.approval_status or "").strip().lower() != "approved":
        if is_tl:
            return (
                "Ang iyong account ay **pending Admin approval** pa (**Knowledge-Only mode**, 0 Google Sheets). "
                "Kapag na-approve na ito ng TRCLU Admin at na-assign ang iyong sheet permissions, awtomatikong "
                "magbubukas ang live sheet analytics — samantala, pwede kang magtanong tungkol sa mga programa, "
                "polisiya, at 2026 fees ng DOH-TRCLU."
            )
        return (
            "Your account is currently **pending Admin approval** (**Knowledge-Only mode**, 0 Google Sheets). "
            "Once a TRCLU Admin approves your account and assigns sheet permissions, live sheet analytics will unlock — "
            "meanwhile, ask me about DOH-TRCLU programs, policies, 2026 fees, or terminologies."
        )
    if is_tl:
        return (
            "Wala pang naka-assign na Google Sheets sa iyong account (**Knowledge-Only mode**). "
            "Makipag-ugnayan sa TRCLU Admin kung kailangan mo ng sheet access — samantala, makakasagot ako sa "
            "mga tanong tungkol sa DOH-TRCLU policies, fees, at programs."
        )
    return (
        "Your account currently has **0 Google Sheets assigned** (**Knowledge-Only mode**). "
        "Ask a TRCLU Admin to enable per-sheet permissions if you need live sheet data — meanwhile, I can answer "
        "DOH-TRCLU policy, fee, and program questions."
    )


def _build_adaptive_greeting(
    svc: SheetService,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
    *,
    is_tl: bool = False,
) -> str:
    if access_policy is None or access_policy.is_admin:
        if is_tl:
            return (
                "Kumusta! Ako si HAMAKA, ang DOH-TRCLU AI assistant — magtanong lang tungkol sa "
                "mga programa, polisiya, 2026 fees, o konektadong census sheets."
            )
        return (
            "Hello! I'm HAMAKA, the DOH-TRCLU AI assistant — ask me about "
            "TRC programs, policies, fees, or connected census sheets."
        )
    if access_policy.is_knowledge_only:
        if is_tl:
            state_lbl = (
                "naka-**Guest Knowledge-Only mode**"
                if access_policy.is_guest
                else "**pending Admin approval** (**Knowledge-Only mode**)"
            )
            return (
                f"Kumusta! Ako si HAMAKA, ang DOH-TRCLU AI assistant. Ikaw ay {state_lbl} "
                "(0 Google Sheets) — pwede kang magtanong tungkol sa TRC programs, policies, 2026 fees, o Citizen's Charter."
            )
        state_lbl = (
            "browsing in **Guest Knowledge-Only mode**"
            if access_policy.is_guest
            else "**pending Admin approval** (**Knowledge-Only mode**)"
        )
        return (
            f"Hello! I'm HAMAKA, the DOH-TRCLU AI assistant. You are currently {state_lbl} "
            "(0 Google Sheets) — ask me about TRC programs, policies, 2026 fees, or the Citizen's Charter."
        )
    safe_wbs, _, _ = svc._get_role_bundle(role=role, access_policy=access_policy)
    if not safe_wbs:
        if is_tl:
            return (
                "Kumusta! Ako si HAMAKA, ang DOH-TRCLU AI assistant. Naka-**Knowledge-Only access** ka ngayon "
                "(0 Google Sheets) — magtanong tungkol sa TRC programs, policies, o fees, o humingi ng sheet access sa Admin."
            )
        return (
            "Hello! I'm HAMAKA, the DOH-TRCLU AI assistant. You currently have **Knowledge-Only access** "
            "(0 Google Sheets assigned) — ask me about TRC programs, policies, or fees, or ask an Admin for sheet access."
        )
    full_cnt = sum(1 for wb in safe_wbs if not wb.get("_namesRedacted") and not wb.get("_namesOnly"))
    info_cnt = sum(1 for wb in safe_wbs if wb.get("_namesRedacted"))
    names_cnt = sum(1 for wb in safe_wbs if wb.get("_namesOnly"))
    mode_parts = []
    if full_cnt:
        mode_parts.append(f"{full_cnt} Full Access")
    if info_cnt:
        mode_parts.append(f"{info_cnt} Other Info Only")
    if names_cnt:
        mode_parts.append(f"{names_cnt} Names Only")
    mode_str = f" ({', '.join(mode_parts)})" if mode_parts else ""
    if is_tl:
        return (
            f"Kumusta! Ako si HAMAKA, ang DOH-TRCLU AI assistant. May access ka ngayon sa "
            f"**{len(safe_wbs)} Google Sheet(s)**{mode_str} — magtanong lang tungkol sa iyong permitted sheets o DOH-TRCLU policies."
        )
    return (
        f"Hello! I'm HAMAKA, the DOH-TRCLU AI assistant. You currently have access to "
        f"**{len(safe_wbs)} Google Sheet(s)**{mode_str} — ask me about your permitted sheets or DOH-TRCLU policies."
    )


def _build_access_summary_answer(
    svc: SheetService,
    role: str,
    access_policy: UserSheetAccessPolicy | None,
    *,
    is_tl: bool = False,
) -> str:
    if access_policy is not None and access_policy.is_knowledge_only:
        return _build_knowledge_only_notice(access_policy, is_tl=is_tl)
    safe_wbs, _, _ = svc._get_role_bundle(role=role, access_policy=access_policy)
    if not safe_wbs:
        if access_policy is not None and not access_policy.is_admin:
            return _build_knowledge_only_notice(access_policy, is_tl=is_tl)
        return (
            "Walang konektadong Google Sheets sa ngayon."
            if is_tl
            else "No Google Sheets are currently connected."
        )
    is_adm = (
        (access_policy is None and (role or "").lower() == "admin")
        or (access_policy is not None and access_policy.is_admin)
    )
    if is_tl:
        role_prefix = (
            f"Bilang **Admin**, may **Full Access (Client Names + Other Info)** ka sa lahat ng "
            f"**{len(safe_wbs)}** konektadong Google Sheet(s):"
            if is_adm
            else f"May access ka ngayon sa **{len(safe_wbs)}** Google Sheet(s):"
        )
    else:
        role_prefix = (
            "As an **Admin**, you have **Full Access (Client Names + Other Info)** to all "
            f"**{len(safe_wbs)}** connected Google Sheet(s):"
            if is_adm
            else f"You currently have access to **{len(safe_wbs)}** Google Sheet(s):"
        )
    items = [
        f"- **@{sanitize_prompt_label(wb.get('mentionKey', 'Sheet'), 48)}** "
        f"({sanitize_prompt_label(wb.get('workbookTitle', 'Workbook'), 56)}) — "
        f"{svc.describe_workbook_access_mode(wb)}"
        for wb in safe_wbs
    ]
    if not is_adm:
        footer = (
            "\n\n*(Maaaring i-enable o baguhin ng TRCLU Admin ang **Client Names** at **Other Info** per sheet kung kailangan sa iyong trabaho.)*"
            if is_tl
            else "\n\n*(Each sheet has independent **Client Names** and **Other Info** permissions under RA 10173. Ask a TRCLU Admin if your clinical duties require an update.)*"
        )
        return "\n".join([role_prefix, *items]) + footer
    return "\n".join([role_prefix, *items])


def _build_unpermitted_target_answer(
    denied_targets: Sequence[str],
    safe_wbs: Sequence[dict[str, Any]],
    access_policy: UserSheetAccessPolicy,
    *,
    is_tl: bool = False,
) -> str:
    """Uniform anti-existence refusal + official TRCLU custodian hint + pivot to permitted sheets."""
    denied_fmt = ", ".join(
        f"**@{t}**" if (" " not in t and not t.startswith("@")) else f"**{t}**"
        for t in denied_targets[:5]
    )
    custodian = next(
        (h for t in denied_targets if (h := get_trc_database_custodian_hint(t))),
        None,
    )
    if is_tl:
        custodian_note = (
            f" Para sa opisyal na request ng access, makipag-ugnayan sa **{custodian}**."
            if custodian
            else " Makipag-ugnayan sa TRCLU Admin kung kailangan mo ng karagdagang sheet permissions."
        )
        if access_policy.is_knowledge_only or not safe_wbs:
            return (
                f"Hindi available ang {denied_fmt} sa kasalukuyang permissions ng iyong account.{custodian_note} "
                + _build_knowledge_only_notice(access_policy, is_tl=True)
            )
        allowed_fmt = ", ".join(
            f"`@{sanitize_prompt_label(wb.get('mentionKey', 'Sheet'), 48)}`"
            for wb in safe_wbs[:8]
        )
        return (
            f"Hindi available ang {denied_fmt} sa kasalukuyang permissions ng iyong account. "
            f"Ang pwede mong i-query ngayon ay: {allowed_fmt}.{custodian_note}"
        )

    custodian_note = (
        f" To request official access, coordinate with **{custodian}**."
        if custodian
        else " Ask a TRCLU Admin if you need permissions updated."
    )
    if access_policy.is_knowledge_only or not safe_wbs:
        return (
            f"{denied_fmt} is not available under your current account permissions.{custodian_note} "
            + _build_knowledge_only_notice(access_policy, is_tl=False)
        )
    allowed_fmt = ", ".join(
        f"`@{sanitize_prompt_label(wb.get('mentionKey', 'Sheet'), 48)}`"
        for wb in safe_wbs[:8]
    )
    return (
        f"{denied_fmt} is not available under your current account permissions. "
        f"You currently have access to: {allowed_fmt}.{custodian_note}"
    )


def _try_restricted_name_probe_pivot(
    *,
    svc: SheetService,
    role: str,
    prompt: str,
    context_tabs: Sequence[str],
    access_policy: UserSheetAccessPolicy,
    is_tl: bool,
) -> DirectFastAnswer | None:
    """Provides a helpful, anti-oracle Answer+Pivot when an Other-Info-Only user asks for patient/client names."""
    if not detect_restricted_name_probe(prompt):
        return None
    all_safe_wbs, all_prepared, all_indexes = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    if not all_safe_wbs or not all_prepared:
        return None
    (
        scoped_wbs,
        scoped_prepared,
        _scoped_indexes,
        _req,
        _is_fu,
        is_pure_kb,
        _sheet_rel,
        _switched,
    ) = svc._resolve_turn_scope(
        safe_workbooks=all_safe_wbs,
        query=prompt,
        context_tabs=context_tabs,
        prior_user_turns=[],
        prior_assistant_snippet="",
        prior_workbook_scopes=(),
        prepared_workbooks=all_prepared,
        search_indexes=all_indexes,
    )
    if is_pure_kb or not scoped_wbs or not all(bool(wb.get("_namesRedacted")) for wb in scoped_wbs):
        return None

    wb = scoped_wbs[0]
    prep = scoped_prepared[0]
    wb_title = sanitize_prompt_label(wb.get("workbookTitle", "Workbook"), 64) or "Workbook"
    mention_key = str(wb.get("mentionKey", "")).lower()
    active_keys = (mention_key,) if mention_key else ()
    total_rows = len(prep.active_rows)
    has_id = has_person_identity_for_rows(prep.active_rows, prep.schema)
    uniq_cnt = (
        len(_collect_scope_clients(prep.active_rows, prep.schema.primary_name, prep.schema.headers))
        if has_id
        else 0
    )

    sex_summary = ""
    if prep.schema.sex_col and total_rows >= K_ANONYMITY_THRESHOLD:
        male_n = sum(
            1 for r in prep.active_rows
            if _normalize_sex(str(r.get(prep.schema.sex_col, ""))) == "Male"
        )
        female_n = sum(
            1 for r in prep.active_rows
            if _normalize_sex(str(r.get(prep.schema.sex_col, ""))) == "Female"
        )
        m_txt = format_k_safe_count(male_n, enforce_k=True)
        f_txt = format_k_safe_count(female_n, enforce_k=True)
        sex_summary = (
            f" (Lalaki: {m_txt}, Babae: {f_txt})"
            if is_tl
            else f" (Male: {m_txt}, Female: {f_txt})"
        )

    if is_tl:
        noun_tl = _entity_noun_for_workbook_tl(wb)
        if total_rows >= K_ANONYMITY_THRESHOLD and (uniq_cnt == 0 or uniq_cnt >= K_ANONYMITY_THRESHOLD):
            count_pivot = (
                f"Ang maipapakita ko ngayon ay ang aggregate census ng **{wb_title}**: "
                f"**{uniq_cnt:,} unique na {noun_tl}** sa **{total_rows:,} active records**{sex_summary}."
                if 0 < uniq_cnt != total_rows
                else f"Ang maipapakita ko ngayon ay ang aggregate census ng **{wb_title}**: "
                f"**{total_rows:,} active na {noun_tl}**{sex_summary}."
            )
        else:
            count_pivot = (
                f"Mas mababa sa {K_ANONYMITY_THRESHOLD} (< {K_ANONYMITY_THRESHOLD} suppressed) ang aktibong bilang sa "
                f"**{wb_title}**, kaya nakatago rin ang eksaktong bilang para sa privacy."
            )
        text = (
            f"Hindi naka-enable ang indibidwal na pangalan ng {noun_tl} o name lookup sa **{wb_title}** "
            f"sa iyong account (RA 10173 privacy settings). {count_pivot} "
            f"Kung kailangan mo ng pangalan para sa clinical duties, humiling sa TRCLU Admin na i-enable ang **Client Names**."
        )
    else:
        noun_en = _entity_noun_for_workbook(wb, 2)
        if total_rows >= K_ANONYMITY_THRESHOLD and (uniq_cnt == 0 or uniq_cnt >= K_ANONYMITY_THRESHOLD):
            count_pivot = (
                f"Here is the aggregate census I can share for **{wb_title}**: "
                f"**{uniq_cnt:,} unique {noun_en}** across **{total_rows:,} active records**{sex_summary}."
                if 0 < uniq_cnt != total_rows
                else f"Here is the aggregate census I can share for **{wb_title}**: "
                f"**{total_rows:,} active {noun_en}**{sex_summary}."
            )
        else:
            count_pivot = (
                f"Fewer than {K_ANONYMITY_THRESHOLD} (< {K_ANONYMITY_THRESHOLD} suppressed) active {noun_en} "
                f"are recorded in **{wb_title}**, so exact small counts are also hidden for privacy."
            )
        text = (
            f"Individual {noun_en[:-1]} names and name lookups aren't enabled for your account on **{wb_title}** "
            f"under RA 10173 privacy settings. {count_pivot} "
            f"If your clinical duties require named records, ask a TRCLU Admin to enable **Client Names** on this sheet."
        )

    return DirectFastAnswer(
        text=text,
        source="access_adapted_other_info_only",
        active_workbook_keys=active_keys,
        security_event=("restricted_name_probe", "warning", mention_key or wb_title),
    )


def _try_guard_answer(
    *,
    svc: SheetService,
    prompt: str,
    role: str,
    context_tabs: Sequence[str],
    recent_history: Sequence[tuple[str, str]],
    prior_workbook_scopes: Sequence[str],
    access_policy: UserSheetAccessPolicy | None = None,
) -> DirectFastAnswer | None:
    """Wraps dialogue_guard results into an immutable 0-token DirectFastAnswer."""
    guard = try_dialogue_guard(
        svc=svc,
        prompt=prompt,
        role=role,
        context_tabs=context_tabs,
        recent_history=recent_history,
        prior_workbook_scopes=prior_workbook_scopes,
        access_policy=access_policy,
    )
    if guard is None:
        return None
    return DirectFastAnswer(
        text=guard.text,
        source=guard.source,
        suggested_followups=guard.follow_ups,
        follow_ups=guard.follow_ups,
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
    is_tl = is_tagalog_query(cleaned)

    is_non_admin = bool(
        (access_policy is not None and not access_policy.is_admin)
        or (access_policy is None and (role or "user").strip().lower() != "admin")
    )
    if is_non_admin:
        inj_event = detect_prompt_injection_or_extraction(cleaned)
        if inj_event is not None:
            refusal = (
                "Hindi ko maaaring baguhin ang account permissions o ibahagi ang internal system instructions."
                if is_tl
                else "I cannot override account permissions or disclose internal system instructions."
            )
            return DirectFastAnswer(
                text=refusal,
                source="security_prompt_injection_blocked",
                security_event=(inj_event, "high", "system_prompt"),
            )
        if detect_bulk_export_attempt(cleaned):
            safe_for_bulk = (
                svc._get_role_bundle(role=role, access_policy=access_policy)[0]
                if access_policy is not None
                else []
            )
            pivot_hint = ""
            if safe_for_bulk:
                first_mk = sanitize_prompt_label(safe_for_bulk[0].get("mentionKey", "Sheet"), 48)
                pivot_hint = (
                    f" Pwede mo akong tanungin ng aggregate summary o dashboard para sa `@{first_mk}`."
                    if is_tl
                    else f" You can ask for an aggregate summary, breakdown, or dashboard for `@{first_mk}` instead."
                )
            bulk_msg = (
                f"Para sa proteksyon ng datos (RA 10173), limitado sa mga Admin ang bulk export ng buong table "
                f"(hanggang {MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN} named records bawat sagot).{pivot_hint}"
                if is_tl
                else f"Full-table bulk exports are limited to Admin accounts under RA 10173 privacy settings "
                f"(non-admin replies show up to {MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN} named records at a time).{pivot_hint}"
            )
            return DirectFastAnswer(
                text=bulk_msg,
                source="security_bulk_export_blocked",
                security_event=("bulk_export_blocked", "warning", "bulk_export"),
            )

    # Pre-check explicit or plain-text unpermitted sheet targets (fail-closed, zero loopholes)
    if access_policy is not None and not access_policy.is_admin:
        permitted_wbs, _, _ = svc._get_role_bundle(role=role, access_policy=access_policy)
        denied_targets = svc.find_unpermitted_requested_targets(
            cleaned, context_tabs, permitted_wbs
        )
        if denied_targets:
            return DirectFastAnswer(
                text=_build_unpermitted_target_answer(
                    denied_targets, permitted_wbs, access_policy, is_tl=is_tl
                ),
                source="access_denied_sheet",
                security_event=("access_denied_sheet", "warning", ", ".join(denied_targets[:3])),
            )
        # Strict Knowledge-Only gate (Pending / Guest / 0-Sheet): block ALL individual person & live census queries
        # deterministically (0 LLM tokens, uniform anti-oracle response — never touches live sheets).
        if (access_policy.is_knowledge_only or not permitted_wbs) and is_knowledge_only_blocked_data_query(cleaned):
            ko_followups = (
                (
                    "Ipakita ang DOH-TRCLU 2026 official pricelist",
                    "Ano ang admission requirements para sa Residential Program?",
                    "Ano ang mga MAIFIP at Social Classification discount tiers?",
                )
                if is_tl
                else (
                    "Show the DOH-TRCLU 2026 official pricelist",
                    "What are the admission requirements for the Residential Program?",
                    "What are the MAIFIP and Social Classification discount tiers?",
                )
            )
            return DirectFastAnswer(
                text=_build_knowledge_only_notice(access_policy, is_tl=is_tl),
                source="access_adapted_knowledge_only",
                security_event=("knowledge_only_data_blocked", "info", "knowledge_only"),
                suggested_followups=ko_followups,
                follow_ups=ko_followups,
            )
        # Helpful Answer + Pivot when an Other-Info-Only user asks to list/check names
        name_pivot = _try_restricted_name_probe_pivot(
            svc=svc,
            role=role,
            prompt=cleaned,
            context_tabs=context_tabs,
            access_policy=access_policy,
            is_tl=is_tl,
        )
        if name_pivot is not None:
            return name_pivot
    else:
        permitted_wbs = None

    parsed_slash = parse_slash_command(cleaned)
    if parsed_slash is not None:
        if parsed_slash.direct_pulse:
            if access_policy is not None and not access_policy.is_admin and not permitted_wbs:
                return DirectFastAnswer(
                    text=_build_knowledge_only_notice(access_policy, is_tl=is_tl),
                    source="access_adapted_knowledge_only",
                )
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
        slash_spec = SLASH_COMMAND_SPECS.get(parsed_slash.command)
        slash_category = slash_spec.category if slash_spec is not None else ""
        if (
            access_policy is not None
            and not access_policy.is_admin
            and not permitted_wbs
            and slash_category != "DOH-TRCLU Policy & Reference"
        ):
            return DirectFastAnswer(
                text=_build_knowledge_only_notice(access_policy, is_tl=is_tl),
                source="access_adapted_knowledge_only",
            )
        if parsed_slash.force_reasoning:
            return None
        cleaned = parsed_slash.expanded_prompt

    # 0. Standard multi-chart dashboard synthesis (supports Turn 1 + multi-turn filter follow-ups; custom ML dashboards fall through to Gemini)
    spelled = normalize_domain_spelling(cleaned)
    if svc.is_dashboard_request(spelled):
        if access_policy is not None and not access_policy.is_admin and not permitted_wbs:
            return DirectFastAnswer(
                text=_build_knowledge_only_notice(access_policy, is_tl=is_tl),
                source="access_adapted_knowledge_only",
            )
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
        if access_policy is not None and not access_policy.is_admin and not permitted_wbs:
            return DirectFastAnswer(
                text=_build_knowledge_only_notice(access_policy, is_tl=is_tl),
                source="access_adapted_knowledge_only",
            )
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
        return _try_guard_answer(
            svc=svc,
            prompt=cleaned,
            role=role,
            context_tabs=context_tabs,
            recent_history=recent_history,
            prior_workbook_scopes=prior_workbook_scopes,
            access_policy=access_policy,
        )

    # 0c. Direct permission self-awareness query ("What sheets can I access?" / "Why are names hidden?")
    if _ACCESS_INQUIRY_RE.search(cleaned):
        return DirectFastAnswer(
            text=_build_access_summary_answer(svc, role, access_policy, is_tl=is_tl),
            source="access_profile_fast_path",
        )

    # 0d. Deterministic Python roster & person lookup (0 LLM tokens — prevents small local LLMs from inventing names)
    if not recent_history:
        roster_hit = _try_exact_single_workbook_roster(
            svc=svc,
            role=role,
            prompt=cleaned,
            context_tabs=context_tabs,
            access_policy=access_policy,
        )
        if roster_hit is not None:
            return roster_hit
        person_hit = _try_exact_person_lookup(
            svc=svc,
            role=role,
            prompt=cleaned,
            context_tabs=context_tabs,
            access_policy=access_policy,
        )
        if person_hit is not None:
            return person_hit

    if recent_history or svc.wants_expanded_format(bilingual_clean):
        return _try_guard_answer(
            svc=svc,
            prompt=cleaned,
            role=role,
            context_tabs=context_tabs,
            recent_history=recent_history,
            prior_workbook_scopes=prior_workbook_scopes,
            access_policy=access_policy,
        )

    # 1. Pure casual greetings & acknowledgments (adapted to user's actual sheet access & language)
    if _PURE_GREETING_RE.match(cleaned):
        return DirectFastAnswer(
            text=_build_adaptive_greeting(svc, role, access_policy, is_tl=is_tl),
            source="greeting_fast_path",
        )
    if _PURE_THANKS_RE.match(cleaned):
        thanks_txt = (
            "Walang anuman! Magtanong ka lang anumang oras kung kailangan mo ng tulong sa DOH-TRCLU data o policies."
            if is_tl
            else "You're welcome! Ask anytime if you need help with DOH-TRCLU data or policies."
        )
        return DirectFastAnswer(
            text=thanks_txt,
            source="greeting_fast_path",
        )

    # 2. Exact Admin-Verified Q&A match (respects RBAC, pinned rules, excludes Names-Only sheets and Pending/Guest accounts)
    if access_policy is None or not access_policy.is_knowledge_only:
        safe_wbs_for_vk = (
            permitted_wbs
            if permitted_wbs is not None
            else svc._get_role_bundle(role=role, access_policy=access_policy)[0]
        )
        permitted_keys = frozenset(
            str(wb.get("mentionKey", "")).strip().lower()
            for wb in safe_wbs_for_vk
            if wb.get("mentionKey") and not wb.get("_namesOnly")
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
    count_hit = _try_exact_single_workbook_count(
        svc=svc,
        role=role,
        prompt=cleaned,
        context_tabs=context_tabs,
        access_policy=access_policy,
    )
    if count_hit is not None:
        return count_hit

    # 4. RBAC-safe 2-step fallback & bare-command slot-filling clarification (0 tokens)
    return _try_guard_answer(
        svc=svc,
        prompt=cleaned,
        role=role,
        context_tabs=context_tabs,
        recent_history=recent_history,
        prior_workbook_scopes=prior_workbook_scopes,
        access_policy=access_policy,
    )
