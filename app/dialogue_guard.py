"""RBAC-safe dialogue guard: 2-step fallback escalation and bare-command slot filling (0 LLM tokens)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any

from app.ml_types import sanitize_cell_label

if TYPE_CHECKING:
    from app.sheets_service import SheetService

_PATIENT_DB_NUMBERS = frozenset({3, 6})
_MENTION_RE = re.compile(r"(?<![\w.])@[a-zA-Z0-9_-]+")
_HAS_ALNUM_RE = re.compile(r"[a-zA-Z0-9]")
_ALPHA_ONLY_RE = re.compile(r"[^a-zA-Z]")
_ALPHA_WORD_RE = re.compile(r"[a-zA-Z]+")
_SHORT_CODE_OR_NUM_RE = re.compile(r"^(?:\d{1,6}|[a-zA-Z]{1,4}[-_\s]?\d{1,4})$")
_REPEATED_CHAR_RE = re.compile(r"(\S)\1{4,}")
_KEYBOARD_MASH_RE = re.compile(
    r"(?:asdf|sdfg|dfgh|fghj|ghjk|hjkl|qwer|zxcv|xcvb|cvbn|vbnm|qazw|wsxe)",
    re.IGNORECASE,
)
_SAFE_MENTION_KEY_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_VOWELS = frozenset("aeiouy")
_EXPLICIT_NON_TRC_RE = re.compile(r"\bweather\s+forecast\s+in\b", re.IGNORECASE)

# High-precision TRC / clinical / analytics / bilingual domain guard so real questions are NEVER flagged out-of-scope
_IN_SCOPE_DOMAIN_RE = re.compile(
    r"\b(?:trc|trclu|doh|hamaka|medaxis|pwud|pwuds|meddetox|detox|residential|opd|acp|abip|"
    r"pcsu|konsulta|yakap|subcart|dfw|ccf|phu|kmg|csm|sqd[0-8]?|cc[123]|fpe|hims|maifip|moa|"
    r"dde|ctc|rara|discharge|admission|admitted|enlist|enlistment|tranche|capitation|disposition|"
    r"patient|patients|pasyente|pasiente|client|clients|kliyente|kliente|resident|residents|"
    r"census|sheet|sheets|workbook|workbooks|database|databases|spreadsheet|tab|tabs|row|rows|"
    r"record|records|pharmacy|medicine|medicines|drug|drugs|shabu|alcohol|substance|rehab|"
    r"rehabilitation|withdrawal|relapse|abstinence|counseling|counselor|case\s+manager|decking|"
    r"clinic|clinical|medical|doctor|nurse|hospital|ward|dorm|dormitory|bed|beds|occupancy|"
    r"symptom|symptoms|diagnosis|treatment|dosage|prescription|blood|pressure|hypertension|"
    r"diabetes|fever|cough|pain|infection|mental|psychiatric|therapy|triage|lab|laboratory|"
    r"urinalysis|cbc|ecg|bp|hr|rr|fee|fees|pricelist|bayad|magkano|discount|indigent|"
    r"policy|policies|protocol|access|permission|workflow|chart|graph|plot|dashboard|summary|"
    r"summarize|count|total|how\s+many|ilan|ilang|mano|compare|forecast|predict|risk|dropout|"
    r"anomaly|anomalies|duplicate|duplicates|correlation|reconcile|male|female|lalaki|babae|"
    r"sex|gender|age|province|municipality|barangay|la\s+union|form\s*[1-6]|er\b)\b",
    re.IGNORECASE,
)

# High-precision off-topic / non-TRC entertainment & lifestyle patterns (never matches clinical/TRC cues)
_OUT_OF_SCOPE_RE = re.compile(
    r"\b(?:nba|nfl|mlb|nhl|fifa|uefa|world\s+cup|super\s+bowl|championship|finals|"
    r"valorant|minecraft|roblox|dota|mobile\s+legends|fortnite|genshin|chess\s+move|"
    r"recipe\s+for|how\s+to\s+cook|bake\s+a\s+cake|ingredients\s+for|"
    r"write\s+(?:me\s+)?a\s+(?:poem|song|story|essay|haiku|rap|joke)|tell\s+me\s+a\s+joke|"
    r"horoscope|zodiac\s+sign|movie\s+recommendation|netflix\s+show|anime\s+recommendation|"
    r"k-?pop|celebrity\s+gossip|bitcoin\s+price|crypto\s+price|ethereum\s+price|"
    r"stock\s+price|flight\s+ticket|hotel\s+booking|book\s+a\s+table|order\s+pizza|"
    r"weather\s+forecast\s+in)\b",
    re.IGNORECASE,
)

# Bare underspecified Turn-1 action commands (missing target workbook/entity/metric)
# Matched against single-space-normalized text (<=120 chars) for strictly O(n) execution.
_BARE_CHART_RE = re.compile(
    r"^(?:please )?(?:(?:make|create|show|give|generate|plot|build|gumawa ng|gawan mo ng) )?"
    r"(?:me )?(?:(?:a|an) )?(?:(?:bar|pie|line|area) )?(?:chart|graph|plot|tsart|grap|grapo)[?!. ]*$",
    re.IGNORECASE,
)
_BARE_COUNT_RE = re.compile(
    r"^(?:please )?(?:count|total|how many|ilan|ilang|bilangin|kabuuan)[?!. ]*$",
    re.IGNORECASE,
)
_BARE_LOOKUP_RE = re.compile(
    r"^(?:please )?(?:find|lookup|look up|search|list|show (?:records?|rows?|entries|data))[?!. ]*$",
    re.IGNORECASE,
)
_BARE_COMPARE_RE = re.compile(
    r"^(?:please )?(?:compare|comparison|kumpara|ikompara)[?!. ]*$",
    re.IGNORECASE,
)

_FALLBACK_1_MARKER = "I didn't quite match that to a DOH-TRCLU topic or connected sheet"
_FALLBACK_OOS_MARKER = "outside DOH-TRCLU's clinical & census scope"
_FALLBACK_2_MARKER = "I'm still having trouble matching your request"


@dataclass(frozen=True, slots=True)
class DialogueGuardResult:
    """Immutable 0-token clarification or 2-step fallback response with clickable quick-reply chips."""

    text: str
    source: str
    follow_ups: tuple[str, ...]
    intent: str
    is_escalation: bool = False


def is_gibberish_or_empty_signal(prompt: str) -> bool:
    """Detects punctuation-only, repeated-character, or keyboard-mash noise without flagging TRC acronyms or IDs."""
    raw = " ".join((prompt or "").split())
    if not raw:
        return True
    if raw.startswith("/") or _MENTION_RE.search(raw):
        return False
    if _SHORT_CODE_OR_NUM_RE.match(raw):
        return False
    if not _HAS_ALNUM_RE.search(raw):
        return True
    if _REPEATED_CHAR_RE.search(raw.lower()) or _KEYBOARD_MASH_RE.search(raw):
        return True
    alpha_only = _ALPHA_ONLY_RE.sub("", raw)
    if len(alpha_only) <= 1 and not any(ch.isdigit() for ch in raw):
        return True
    words = _ALPHA_WORD_RE.findall(raw)
    if words and all(len(w) >= 7 for w in words):
        if all(sum(1 for ch in w.lower() if ch in _VOWELS) / len(w) < 0.12 for w in words):
            return True
    return False


def is_clearly_out_of_scope(
    prompt: str,
    *,
    has_domain_or_sheet_hit: bool = False,
) -> bool:
    """Returns True only for clear non-TRC entertainment/lifestyle queries with zero clinical or sheet signals."""
    if has_domain_or_sheet_hit:
        return False
    raw = (prompt or "").strip()
    if not raw or raw.startswith("/") or _MENTION_RE.search(raw):
        return False
    if _EXPLICIT_NON_TRC_RE.search(raw):
        return True
    if _IN_SCOPE_DOMAIN_RE.search(raw):
        return False
    return bool(_OUT_OF_SCOPE_RE.search(raw))


def detect_bare_slot_command(prompt: str) -> str | None:
    """Identifies bare Turn-1 commands missing a target sheet/entity ('chart', 'count', 'lookup', 'compare')."""
    raw = (prompt or "").strip()
    if not raw or raw.startswith("/") or _MENTION_RE.search(raw):
        return None
    if _BARE_CHART_RE.match(raw):
        return "chart"
    if _BARE_COUNT_RE.match(raw):
        return "count"
    if _BARE_LOOKUP_RE.match(raw):
        return "lookup"
    if _BARE_COMPARE_RE.match(raw):
        return "compare"
    return None


def count_consecutive_fallback_turns(
    recent_history: Sequence[tuple[str, str]],
) -> int:
    """Counts consecutive prior fallback assistant turns from the tail of conversation history."""
    count = 0
    for sender, text in reversed(recent_history):
        if sender != "assistant":
            continue
        low = (text or "").lower()
        if (
            _FALLBACK_1_MARKER.lower() in low
            or _FALLBACK_OOS_MARKER.lower() in low
            or _FALLBACK_2_MARKER.lower() in low
        ):
            count += 1
        else:
            break
    return count


def _entity_plural_for_wb(wb: dict[str, Any]) -> str:
    from app.sheet_analytics import match_institutional_database

    db_spec = match_institutional_database(
        workbook_title=str(wb.get("workbookTitle", "")),
        mention_key=str(wb.get("mentionKey", "")),
        headers=wb.get("headers") or (),
        tab_names=wb.get("tabNames") or (),
    )
    if db_spec is not None:
        return "patients" if db_spec.db_number in _PATIENT_DB_NUMBERS else "clients"
    return "records"


def build_role_safe_quick_replies(
    svc: SheetService,
    role: str,
    *,
    action_kind: str = "fallback",
    access_policy: Any | None = None,
) -> tuple[str, ...]:
    """Builds up to 3 clickable quick-reply prompts strictly from Python-side RBAC-permitted workbooks."""
    safe_wbs = svc.get_workbooks_for_role(role=role, access_policy=access_policy)
    permitted: list[tuple[str, dict[str, Any]]] = []
    for wb in safe_wbs:
        raw_key = sanitize_cell_label(str(wb.get("mentionKey", "")), 48)
        m_key = _SAFE_MENTION_KEY_RE.sub("_", raw_key).strip("_")
        if m_key:
            permitted.append((m_key, wb))

    chartable = [(mk, wb) for mk, wb in permitted if not wb.get("_namesOnly")]
    chips: list[str] = []
    if action_kind == "chart":
        for m_key, _wb in chartable[:2]:
            chips.append(f"Bar chart of @{m_key} by sex")
        if chartable:
            chips.append("Make a demographics dashboard")
    elif action_kind == "count":
        for m_key, wb in permitted[:3]:
            noun = _entity_plural_for_wb(wb)
            chips.append(f"How many active {noun} in @{m_key}?")
    elif action_kind == "lookup":
        for m_key, _wb in permitted[:2]:
            chips.append(f"List active entries in @{m_key}")
        chips.append("Show DOH-TRCLU 2026 official pricelist")
    elif action_kind == "compare":
        if len(chartable) >= 2:
            chips.append(f"Compare @{chartable[0][0]} vs @{chartable[1][0]}")
        for m_key, _wb in chartable[:2]:
            chips.append(f"Compare monthly trends in @{m_key}")
    else:
        for m_key, _wb in permitted[:1]:
            chips.append(f"Summarize @{m_key}")
        chips.append("Show DOH-TRCLU 2026 official pricelist")
        chips.append("Explain TRC Patients vs Clients terminology")

    if not chips:
        chips = [
            "Show DOH-TRCLU 2026 official pricelist",
            "Explain TRC Patients vs Clients terminology",
            "List the 7 official discharge classifications in TRC",
        ]

    deduped = list(dict.fromkeys(chips))
    return tuple(deduped[:3])


def _prompt_hits_permitted_workbook(
    svc: SheetService,
    role: str,
    prompt: str,
    access_policy: Any | None = None,
) -> bool:
    """Checks in O(|terms|) whether the prompt matches any permitted workbook title, header, or cell value."""
    tokens = [t for t in re.findall(r"[a-z0-9]{3,}", (prompt or "").lower())]
    if not tokens:
        return False
    _safe_wbs, _prepared, indexes = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    return any(idx.matches_any_term(tokens) for idx in indexes)


def _build_fallback_response(
    *,
    svc: SheetService,
    role: str,
    is_oos: bool,
    prior_misses: int,
    access_policy: Any | None = None,
) -> DialogueGuardResult:
    chips = build_role_safe_quick_replies(
        svc, role, action_kind="fallback", access_policy=access_policy
    )
    if prior_misses >= 1:
        text = (
            f"{_FALLBACK_2_MARKER}. For specialized assistance, please coordinate with "
            "the **DOH-TRCLU Public Assistance & Complaints Desk (PACD)**, your assigned "
            "**Case Manager**, or a **System Administrator** (if you need access to a "
            "restricted institutional database). You can also pick a guided option below."
        )
        return DialogueGuardResult(
            text=text,
            source="dialogue_fallback_2",
            follow_ups=chips,
            intent="fallback",
            is_escalation=True,
        )

    if is_oos:
        text = (
            f"That request appears to be {_FALLBACK_OOS_MARKER}. "
            "I specialize in DOH-TRCLU programs, clinical policies, official fees, and "
            "connected census sheets. Try one of the quick options below or rephrase your TRC question."
        )
    else:
        text = (
            f"{_FALLBACK_1_MARKER}. "
            "Could you rephrase what you need — or choose one of the quick options below?"
        )
    return DialogueGuardResult(
        text=text,
        source="dialogue_fallback_1",
        follow_ups=chips,
        intent="fallback",
        is_escalation=False,
    )


def _build_slot_clarify_response(
    *,
    svc: SheetService,
    role: str,
    action_kind: str,
    access_policy: Any | None = None,
) -> DialogueGuardResult:
    chips = build_role_safe_quick_replies(
        svc, role, action_kind=action_kind, access_policy=access_policy
    )
    prompts = {
        "chart": "Which connected sheet and breakdown would you like me to chart?",
        "count": "Which connected sheet or program would you like me to count?",
        "lookup": "Which sheet, client/patient name, or keyword would you like me to look up?",
        "compare": "Which sheets, periods, or groups would you like me to compare?",
    }
    question = prompts.get(action_kind, "Which connected sheet or topic should I focus on?")
    text = f"{question} Pick a quick option below or specify an `@Workbook` and metric."
    return DialogueGuardResult(
        text=text,
        source="dialogue_slot_clarify",
        follow_ups=chips,
        intent="clarify_slot",
        is_escalation=False,
    )


def try_dialogue_guard(
    *,
    svc: SheetService,
    prompt: str,
    role: str,
    context_tabs: Sequence[str] = (),
    recent_history: Sequence[tuple[str, str]] = (),
    prior_workbook_scopes: Sequence[str] = (),
    access_policy: Any | None = None,
) -> DialogueGuardResult | None:
    """Applies 2-step fallback (all turns) and targeted slot clarification (bare Turn-1 commands only)."""
    cleaned = (prompt or "").strip()
    if not cleaned or cleaned.startswith("/"):
        return None

    has_explicit_scope = bool(context_tabs) or bool(_MENTION_RE.search(cleaned))
    if not has_explicit_scope:
        is_gib = is_gibberish_or_empty_signal(cleaned)
        if is_gib:
            prior_misses = count_consecutive_fallback_turns(recent_history)
            return _build_fallback_response(
                svc=svc,
                role=role,
                is_oos=False,
                prior_misses=prior_misses,
                access_policy=access_policy,
            )

        if is_clearly_out_of_scope(cleaned, has_domain_or_sheet_hit=False):
            if not _prompt_hits_permitted_workbook(
                svc, role, cleaned, access_policy=access_policy
            ):
                prior_misses = count_consecutive_fallback_turns(recent_history)
                return _build_fallback_response(
                    svc=svc,
                    role=role,
                    is_oos=True,
                    prior_misses=prior_misses,
                    access_policy=access_policy,
                )

    # Slot-filling clarification ONLY on bare Turn-1 commands with no history or sheet scope
    if recent_history or prior_workbook_scopes or has_explicit_scope:
        return None
    action_kind = detect_bare_slot_command(cleaned)
    if action_kind is not None:
        return _build_slot_clarify_response(
            svc=svc, role=role, action_kind=action_kind, access_policy=access_policy
        )
    return None
