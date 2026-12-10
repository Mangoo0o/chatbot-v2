"""RBAC-safe dialogue guard: 2-step fallback escalation and bare-command slot filling (0 LLM tokens)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any

from app.ml_types import sanitize_cell_label
from app.security_guard import format_k_safe_count, is_tagalog_query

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
    r"summarize|count|total|how\s+many|ilan|ilang|mano|manu|sagmamano|compare|forecast|predict|risk|dropout|"
    r"anomaly|anomalies|duplicate|duplicates|correlation|reconcile|male|female|lalaki|lallaki|babae|babai|babbai|"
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

# Broad / vague status prompts that deserve an instant RBAC-safe live pulse + 3 clickable chips (never a dead-end)
_VAGUE_PULSE_RE = re.compile(
    r"^(?:(?:hi|hello|hey|hamaka|good\s+(?:morning|afternoon|evening)|please|pls|po)[,!\s]+)*"
    r"(?:any\s+updates?|what'?s\s+(?:new|the\s+(?:update|status|census|latest|situation))|"
    r"how\s+are\s+we\s+doing|check\s+(?:the\s+)?(?:census|numbers|stats|status|sheets?)|"
    r"give\s+(?:me\s+)?(?:the\s+)?(?:numbers|stats|update|updates|census|overview)|"
    r"show\s+(?:me\s+)?(?:the\s+)?(?:numbers|stats|update|updates|census|status)|"
    r"daily\s+census(?:\s+update)?|census\s+(?:update|status|check|overview)|"
    r"quick\s+(?:pulse|update|check|overview|stats)|"
    r"kumusta\s+ang\s+(?:census|datos|sheets?|lagay)|"
    r"may\s+update\s+ba|ano\s+ang\s+(?:update|lagay|bagong\s+datos))[?!.\s]*$",
    re.IGNORECASE,
)

# Onboarding / "what can you do?" / "help" prompts tailored to THIS user's exact permitted sheets & role
_HELP_ONBOARDING_RE = re.compile(
    r"^(?:(?:hi|hello|hey|hamaka|good\s+(?:morning|afternoon|evening)|please|pls|po)[,!\s]+)*"
    r"(?:help(?:\s+me)?|what\s+can\s+(?:you|i)\s+do(?:\s+here)?|"
    r"what\s+are\s+your\s+(?:features|capabilities|commands)|"
    r"how\s+do\s+i\s+use\s+(?:this|hamaka|you)|"
    r"i'?m\s+new(?:\s+here)?|show\s+(?:me\s+)?(?:examples|commands|what\s+you\s+can\s+do)|"
    r"ano(?:ng)?\s+(?:pwede|puwede)(?:\s+mo|\s+kong)?\s+gawin|"
    r"paano\s+(?:ito|ka|gamitin\s+ito)\s*(?:gamitin)?|tulong(?:\s+po)?)[?!.\s]*$",
    re.IGNORECASE,
)

_FALLBACK_1_MARKER = "I didn't quite match that to a DOH-TRCLU topic or connected sheet"
_FALLBACK_OOS_MARKER = "outside DOH-TRCLU's clinical & census scope"
_FALLBACK_2_MARKER = "I'm still having trouble matching your request"

_FRAGMENT_GREETING_OR_ACK_RE = re.compile(
    r"^(?:hi|hello|hey|yo|good\s+(?:morning|afternoon|evening|day)|"
    r"kumusta|kamusta|magandang\s+(?:umaga|hapon|gabi|araw)|"
    r"thanks|thank\s+you|salamat|maraming\s+salamat|ty|ok|okay|yes|no|oo|hindi|sure|got\s+it|noted)[!.,?\s]*$",
    re.IGNORECASE,
)
_FRAGMENT_VERB_OR_QWORD_RE = re.compile(
    r"\b(?:how|what|why|who|when|where|which|can|could|would|should|do|does|did|is|are|was|were|"
    r"show|list|count|find|search|lookup|make|create|build|plot|chart|graph|compare|explain|define|"
    r"summarize|summary|check|give|tell|help|export|dump|ignore|pretend|"
    r"ilan|ilang|mano|manu|sagmamano|sino|asino|sinno|ano|anong|anya|ania|bakit|apay|paano|kasano|saan|sadino|kaano|magkano|ipakita|ibigay|ilista|bilangin|hanapin|gumawa)\b",
    re.IGNORECASE,
)
_FRAGMENT_NAME_COL_HINTS = (
    "name", "client", "patient", "pwud", "enrollee", "resident", "beneficiary",
    "contact", "phone", "mobile", "address", "birthday", "birth", "remarks", "notes",
)
_BARE_SINGLE_MENTION_RE = re.compile(r"^@[a-zA-Z0-9_-]+[?!.\s]*$")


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


def _build_live_pulse_table_lines(
    svc: SheetService,
    role: str,
    *,
    is_tl: bool = False,
    access_policy: Any | None = None,
) -> tuple[list[str], list[tuple[str, dict[str, Any]]]]:
    """Builds a compact, RA 10173 k-safe live pulse Markdown table across permitted sheets."""
    from app.sheet_analytics import (
        _collect_scope_clients,
        find_latest_encoded_date,
        has_person_identity_for_rows,
    )

    safe_wbs, prepared_wbs, _ = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )
    if not safe_wbs:
        return [], []

    header = (
        "| Permitted Sheet | Active Records | Unique na Indibidwal | Pinakabagong Petsa |"
        if is_tl
        else "| Permitted Sheet | Active Records | Unique Individuals | Latest Encoded Date |"
    )
    rows_out = [header, "|---|---:|---:|---|"]
    permitted_pairs: list[tuple[str, dict[str, Any]]] = []
    for wb, prep in zip(safe_wbs[:10], prepared_wbs[:10]):
        title = sanitize_cell_label(str(wb.get("workbookTitle", "Sheet")), 44) or "Sheet"
        raw_mk = sanitize_cell_label(str(wb.get("mentionKey", "")), 44)
        mk = _SAFE_MENTION_KEY_RE.sub("_", raw_mk).strip("_")
        if mk:
            permitted_pairs.append((mk, wb))
        enf_k = bool(wb.get("_namesRedacted"))
        active_n = len(prep.active_rows)
        row_lbl = format_k_safe_count(active_n, enforce_k=enf_k)
        if has_person_identity_for_rows(prep.active_rows, prep.schema):
            uniq_n = len(
                _collect_scope_clients(
                    prep.active_rows, prep.schema.primary_name, prep.schema.headers
                )
            )
            uniq_lbl = format_k_safe_count(uniq_n, enforce_k=enf_k)
        else:
            uniq_lbl = "—"
        latest_dt = (
            find_latest_encoded_date(prep.active_rows, prep.schema.date_cols)
            if prep.schema.date_cols
            else None
        )
        dt_lbl = latest_dt.isoformat() if latest_dt is not None else "—"
        rows_out.append(f"| **{title}** (`@{mk or 'Sheet'}`) | {row_lbl} | {uniq_lbl} | {dt_lbl} |")
    return rows_out, permitted_pairs


def _build_proactive_pulse_response(
    *,
    svc: SheetService,
    role: str,
    is_tl: bool,
    access_policy: Any | None = None,
) -> DialogueGuardResult:
    """Answers broad/vague status prompts with an instant RBAC-filtered live pulse + 3 clickable chips."""
    table_lines, permitted_pairs = _build_live_pulse_table_lines(
        svc, role, is_tl=is_tl, access_policy=access_policy
    )
    chartable = [(mk, wb) for mk, wb in permitted_pairs if not wb.get("_namesOnly")]
    chips: list[str] = []
    if chartable:
        chips.append(f"Make a dashboard for @{chartable[0][0]}")
        if len(chartable) >= 2:
            chips.append(f"Compare monthly trends in @{chartable[1][0]}")
        else:
            noun = _entity_plural_for_wb(chartable[0][1])
            chips.append(f"Break down @{chartable[0][0]} {noun} by sex and province")
    elif permitted_pairs:
        noun = _entity_plural_for_wb(permitted_pairs[0][1])
        chips.append(f"How many active {noun} in @{permitted_pairs[0][0]}?")
    chips.append("Show DOH-TRCLU 2026 official pricelist")
    if len(chips) < 3:
        chips.append("Explain TRC Patients vs Clients terminology")
    chips = list(dict.fromkeys(chips))[:3]

    if not table_lines:
        is_pending = bool(
            access_policy is not None
            and not getattr(access_policy, "is_guest", False)
            and getattr(access_policy, "approval_status", "approved") == "pending"
        )
        if is_tl:
            note = (
                "Naka-**Knowledge-Only Mode** ang iyong account habang hinihintay ang approval ng Admin (0 Google Sheets). "
                if is_pending
                else "Naka-**Knowledge-Only Mode** ka ngayon (0 Google Sheets). "
            )
            text = (
                f"{note}Maaari ka nang magtanong tungkol sa mga opisyal na **DOH-TRCLU policies, 2026 pricelist, "
                "MAIFIP discount tiers, Citizen's Charter, at clinical workflows**. Pumili ng mabilisang tanong sa ibaba:"
            )
        else:
            note = (
                "Your account is in **Knowledge-Only Mode** while awaiting Admin approval (0 Google Sheets). "
                if is_pending
                else "You currently have **Knowledge-Only Mode** access (0 Google Sheets). "
            )
            text = (
                f"{note}Right now I can help with official **DOH-TRCLU policies, 2026 pricelist & fees, "
                "MAIFIP discount tiers, Citizen's Charter procedures, and clinical guidelines**. Pick a quick topic below:"
            )
        return DialogueGuardResult(
            text=text,
            source="dialogue_proactive_pulse",
            follow_ups=tuple(chips),
            intent="pulse",
            is_escalation=False,
        )

    headline = (
        f"Narito ang live snapshot ng iyong **{len(permitted_pairs)}** permitted Google Sheet(s):"
        if is_tl
        else f"Here is a live pulse across your **{len(permitted_pairs)}** permitted Google Sheet(s):"
    )
    footer = (
        "\n\n*Pumili ng mabilisang action sa ibaba, o banggitin ang kahit anong `@Sheet` para sa breakdown, filter, o dashboard.*"
        if is_tl
        else "\n\n*Pick a quick next step below, or ask about any `@Sheet` for breakdowns, filters, forecasts, or a visual dashboard.*"
    )
    return DialogueGuardResult(
        text=headline + "\n\n" + "\n".join(table_lines) + footer,
        source="dialogue_proactive_pulse",
        follow_ups=tuple(chips),
        intent="pulse",
        is_escalation=False,
    )


def _build_onboarding_help_response(
    *,
    svc: SheetService,
    role: str,
    is_tl: bool,
    access_policy: Any | None = None,
) -> DialogueGuardResult:
    """Explains exactly what HAMAKA can do for THIS user's role & permitted sheets (never teasing restricted sheets)."""
    safe_wbs = svc.get_workbooks_for_role(role=role, access_policy=access_policy)
    permitted: list[tuple[str, dict[str, Any]]] = []
    for wb in safe_wbs:
        raw_mk = sanitize_cell_label(str(wb.get("mentionKey", "")), 44)
        mk = _SAFE_MENTION_KEY_RE.sub("_", raw_mk).strip("_")
        if mk:
            permitted.append((mk, wb))

    chartable = [(mk, wb) for mk, wb in permitted if not wb.get("_namesOnly")]
    chips = build_role_safe_quick_replies(
        svc, role, action_kind="chart" if chartable else "fallback", access_policy=access_policy
    )

    if permitted:
        sample_mk, sample_wb = chartable[0] if chartable else permitted[0]
        sample_noun = _entity_plural_for_wb(sample_wb)
        sheets_inline = ", ".join(f"`@{mk}`" for mk, _ in permitted[:6])
        if len(permitted) > 6:
            sheets_inline += f" (+{len(permitted) - 6} more)"
        if is_tl:
            lines = [
                "Narito ang mga kaya kong gawin base sa iyong kasalukuyang access sa **HAMAKA**:",
                f"- **Live Census & Filtering ({len(permitted)} sheet(s): {sheets_inline}):** Magbilang, mag-filter ayon sa petsa (*last 30 days, March 2026*), edad (*minors, seniors*), probinsya (*La Union vs Pangasinan*), o exclusions (*not from La Union*).",
                f"- **Visual Dashboards & Charts:** Sabihin lang ang *\"Make a dashboard for `@{sample_mk}`\"* o *\"Bar chart of `@{sample_mk}` by sex\"*."
                if chartable
                else f"- **Roster Lookup:** Magtanong ng bilang ng {sample_noun} o mag-check ng pangalan sa iyong permitted roster (`@{sample_mk}`).",
                "- **Clinical & Operational Insights:** Bed occupancy, graduating/extendee watchlists, Pharmacy expiring/low-stock alerts, at data quality checks.",
                "- **DOH-TRCLU Policies & Fees:** 2026 official pricelist, MAIFIP discount tiers, admission/enrollment steps, at Citizen's Charter.",
                "\n*Subukan ang kahit anong quick prompt sa ibaba — hindi kailangan ng exact commands!*",
            ]
        else:
            lines = [
                "Here is what I can help you with under your current **HAMAKA** access:",
                f"- **Live Sheet Counts & Filters ({len(permitted)} permitted: {sheets_inline}):** Count {sample_noun}, filter by dates (*last 30 days, since Jan 2026*), age (*minors, seniors*), locations (*La Union vs Pangasinan*), or exclusions (*not from La Union*).",
                f"- **Instant Dashboards & Charts:** Ask *\"Make a dashboard for `@{sample_mk}`\"* or *\"Bar chart of `@{sample_mk}` by sex\"*."
                if chartable
                else f"- **Roster Checks:** Count listed {sample_noun} or check names on your permitted roster (`@{sample_mk}`).",
                "- **Operational Goals (Plain Language):** Ask *\"Do we have free beds?\"*, *\"What medicines are running low?\"*, *\"Prepare a monthly report\"*, or *\"Check for duplicates\"*.",
                "- **DOH-TRCLU Policies & Fees:** Official 2026 pricelist, MAIFIP discount tiers, admission steps, Citizen's Charter, and TRC terminology.",
                "\n*You don't need exact commands — just ask naturally or click a quick start below!*",
            ]
    else:
        if is_tl:
            lines = [
                "Naka-**Knowledge-Only Mode** ang iyong account ngayon (0 Google Sheets). Narito ang mga pwede mong itanong:",
                "- **Opisyal na 2026 Pricelist & Fees:** Drug test, DDE, laboratory, ambulance conduction, at iba pang bayarin.",
                "- **MAIFIP & Social Classification:** Mga discount tier (Class A–D) at requirements.",
                "- **Admission, Enrollment & Citizen's Charter:** Mga hakbang sa pag-admit, pag-request ng records/certificates, at TRC programs.",
                "- **Clinical Terminology & Guidelines:** Pagkakaiba ng *Patients* vs *Clients*, 7 discharge classifications, at mga DOH-TRCLU workflows.",
                "\n*Kapag na-approve at nabigyan ka ng Admin ng Google Sheet permissions, awtomatikong mag-u-unlock ang live census at charts.*",
            ]
        else:
            lines = [
                "Your account is currently in **Knowledge-Only Mode** (0 Google Sheets). Here is what I can help with right now:",
                "- **Official 2026 Pricelist & Fees:** Drug tests, DDE, laboratory, ambulance conduction, and clinical fees.",
                "- **MAIFIP & Social Classification:** Discount tiers (Class A–D) and documentary requirements.",
                "- **Admission, Enrollment & Citizen's Charter:** Step-by-step intake, certificates/Clinical Abstract requests, and TRC service procedures.",
                "- **TRC Terminology & Manuals:** *Patients* vs *Clients* distinction, 7 discharge classifications, and institutional database workflows.",
                "\n*Once a TRCLU Admin assigns Google Sheet permissions to your account, live census counts and charts unlock automatically.*",
            ]

    return DialogueGuardResult(
        text="\n".join(lines),
        source="dialogue_onboarding_help",
        follow_ups=chips,
        intent="help",
        is_escalation=False,
    )


def _build_fallback_response(
    *,
    svc: SheetService,
    role: str,
    is_oos: bool,
    prior_misses: int,
    is_tl: bool = False,
    access_policy: Any | None = None,
) -> DialogueGuardResult:
    chips = build_role_safe_quick_replies(
        svc, role, action_kind="fallback", access_policy=access_policy
    )
    if prior_misses >= 1:
        if is_tl:
            text = (
                f"{_FALLBACK_2_MARKER} (hindi ko pa rin matukoy ang eksaktong tanong). "
                "Para sa espesyal na tulong, makipag-ugnayan sa **DOH-TRCLU Public Assistance & Complaints Desk (PACD)**, "
                "sa iyong **Case Manager**, o sa **System Administrator** kung kailangan mo ng access sa database. "
                "Maaari ka ring pumili ng gabay sa ibaba."
            )
        else:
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
        if is_tl:
            text = (
                f"Mukhang labas sa saklaw ng DOH-TRCLU ({_FALLBACK_OOS_MARKER}) ang tanong na iyan. "
                "Ang matutulungan ko ay ang mga programa, patakaran, official fees, at permitted census sheets ng DOH-TRCLU. "
                "Subukan ang isa sa mga opsyon sa ibaba:"
            )
        else:
            text = (
                f"That request appears to be {_FALLBACK_OOS_MARKER}. "
                "I specialize in DOH-TRCLU programs, clinical policies, official fees, and "
                "connected census sheets. Try one of the quick options below or rephrase your TRC question."
            )
    else:
        if is_tl:
            text = (
                f"{_FALLBACK_1_MARKER} — paki-rephrase lang po nang kaunti kung anong sheet o DOH-TRCLU topic ang kailangan mo, "
                "o pumili ng mabilisang opsyon sa ibaba:"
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
    is_tl: bool = False,
    access_policy: Any | None = None,
) -> DialogueGuardResult:
    chips = build_role_safe_quick_replies(
        svc, role, action_kind=action_kind, access_policy=access_policy
    )
    prompts_en = {
        "chart": "Which connected sheet and breakdown would you like me to chart?",
        "count": "Which connected sheet or program would you like me to count?",
        "lookup": "Which sheet, client/patient name, or keyword would you like me to look up?",
        "compare": "Which sheets, periods, or groups would you like me to compare?",
    }
    prompts_tl = {
        "chart": "Aling connected sheet at breakdown ang gusto mong gawan ng chart?",
        "count": "Aling connected sheet o programa ang gusto mong bilangin?",
        "lookup": "Aling sheet, pangalan, o keyword ang gusto mong hanapin?",
        "compare": "Aling sheets, petsa, o grupo ang gusto mong ikumpara?",
    }
    question = (prompts_tl if is_tl else prompts_en).get(
        action_kind,
        "Aling connected sheet o topic ang gusto mong tingnan?"
        if is_tl
        else "Which connected sheet or topic should I focus on?",
    )
    suffix = (
        " Pumili ng mabilisang opsyon sa ibaba o banggitin ang `@Workbook`."
        if is_tl
        else " Pick a quick option below or specify an `@Workbook` and metric."
    )
    text = f"{question}{suffix}"
    if action_kind == "count":
        pulse_lines, _ = _build_live_pulse_table_lines(
            svc, role, is_tl=is_tl, access_policy=access_policy
        )
        if pulse_lines:
            text = text + "\n\n" + "\n".join(pulse_lines)
    return DialogueGuardResult(
        text=text,
        source="dialogue_slot_clarify",
        follow_ups=chips,
        intent="clarify_slot",
        is_escalation=False,
    )


def _build_single_sheet_mini_card(
    wb: dict[str, Any],
    prep: Any,
    *,
    is_tl: bool,
) -> DialogueGuardResult:
    """Builds a 0-token, RA 10173 k-safe mini live card + 3 chips for a 1-3 word sheet anchor."""
    from app.sheet_analytics import (
        _collect_scope_clients,
        _normalize_sex,
        find_latest_encoded_date,
        has_person_identity_for_rows,
    )

    title = sanitize_cell_label(str(wb.get("workbookTitle", "Sheet")), 48) or "Sheet"
    raw_mk = sanitize_cell_label(str(wb.get("mentionKey", "")), 44)
    mk = _SAFE_MENTION_KEY_RE.sub("_", raw_mk).strip("_") or "Sheet"
    enf_k = bool(wb.get("_namesRedacted"))
    is_names_only = bool(wb.get("_namesOnly"))
    active_rows = prep.active_rows
    schema = prep.schema

    row_lbl = format_k_safe_count(len(active_rows), enforce_k=enf_k)
    uniq_lbl = (
        format_k_safe_count(
            len(_collect_scope_clients(active_rows, schema.primary_name, schema.headers)),
            enforce_k=enf_k,
        )
        if has_person_identity_for_rows(active_rows, schema)
        else "—"
    )
    latest_dt = (
        find_latest_encoded_date(active_rows, schema.date_cols)
        if schema.date_cols
        else None
    )
    dt_lbl = latest_dt.isoformat() if latest_dt is not None else "—"

    sex_line = ""
    if not is_names_only and schema.sex_col and active_rows:
        m_cnt = sum(1 for r in active_rows if _normalize_sex(str(r.get(schema.sex_col, ""))) == "Male")
        f_cnt = sum(1 for r in active_rows if _normalize_sex(str(r.get(schema.sex_col, ""))) == "Female")
        if m_cnt or f_cnt:
            m_lbl = format_k_safe_count(m_cnt, enforce_k=enf_k)
            f_lbl = format_k_safe_count(f_cnt, enforce_k=enf_k)
            sex_line = (
                f"\n- **Kasarian (Sex):** Male: {m_lbl} · Female: {f_lbl}"
                if is_tl
                else f"\n- **Sex Split:** Male: {m_lbl} · Female: {f_lbl}"
            )

    noun = _entity_plural_for_wb(wb)
    if is_tl:
        text = (
            f"Narito ang mabilisang snapshot para sa **{title}** (`@{mk}`):\n"
            f"- **Active Records:** {row_lbl} | **Unique na Indibidwal:** {uniq_lbl}\n"
            f"- **Pinakabagong Petsa:** {dt_lbl}{sex_line}\n\n"
            "*Ano ang gusto mong gawin sa sheet na ito? Pumili sa ibaba o magtanong ng filter/breakdown.*"
        )
    else:
        text = (
            f"Here is a quick live snapshot for **{title}** (`@{mk}`):\n"
            f"- **Active Records:** {row_lbl} | **Unique Individuals:** {uniq_lbl}\n"
            f"- **Latest Encoded Date:** {dt_lbl}{sex_line}\n\n"
            "*What would you like to explore in this sheet? Pick a quick option below or ask any filter/question.*"
        )

    if is_names_only:
        chips = (
            f"How many active {noun} in @{mk}?",
            f"List active entries in @{mk}",
            "Show DOH-TRCLU 2026 official pricelist",
        )
    else:
        chips = (
            f"Make a dashboard for @{mk}",
            f"Break down @{mk} {noun} by sex and province",
            f"Compare monthly trends in @{mk}",
        )
    return DialogueGuardResult(
        text=text,
        source="dialogue_topic_anchor",
        follow_ups=chips,
        intent="topic_anchor",
        is_escalation=False,
    )


def _try_topic_anchor_response(
    *,
    svc: SheetService,
    prompt: str,
    role: str,
    is_tl: bool,
    access_policy: Any | None = None,
) -> DialogueGuardResult | None:
    """Resolves 1-3 word bare noun/topic fragments (#1) and 50/50 dual-track TRC terms (#5) with 0 LLM tokens."""
    from app.query_router import match_dual_track_topic, strip_conversational_wrappers
    from app.security_guard import is_filtered_count_suppressed
    from app.sheet_analytics import (
        _collect_scope_clients,
        _filter_rows_by_time,
        _normalize_sex,
        extract_query_time_filter,
        find_latest_encoded_date,
        has_person_identity_for_rows,
        match_institutional_database,
    )

    cleaned = strip_conversational_wrappers(prompt or "").strip().strip("?!.")
    if not cleaned or _FRAGMENT_GREETING_OR_ACK_RE.match(cleaned):
        return None
    words = cleaned.split()
    if len(words) > 3 or _FRAGMENT_VERB_OR_QWORD_RE.search(cleaned):
        return None

    safe_wbs, prepared_wbs, _ = svc._get_role_bundle(
        role=role, access_policy=access_policy
    )

    # RBAC fail-closed: if user typed an unpermitted @mention or unpermitted TRC DB name, let access_denied_sheet handle it
    if svc.find_unpermitted_requested_targets(f"count {cleaned}", None, safe_wbs):
        return None

    # Case A: Bare single @Mention or single permitted workbook title/alias (e.g., "form 4", "pharmacy", "@Form_4_Residential")
    if _BARE_SINGLE_MENTION_RE.match(cleaned):
        resolved_mk = svc.resolve_fuzzy_permitted_mention(cleaned, safe_wbs)
        if resolved_mk:
            for wb, prep in zip(safe_wbs, prepared_wbs):
                if str(wb.get("mentionKey", "")).lower() == resolved_mk.lower():
                    return _build_single_sheet_mini_card(wb, prep, is_tl=is_tl)
        return None

    if safe_wbs:
        title_hits = svc._match_workbooks_by_title(cleaned, safe_wbs)
        if len(title_hits) == 1:
            target_id = id(title_hits[0])
            for wb, prep in zip(safe_wbs, prepared_wbs):
                if id(wb) == target_id:
                    return _build_single_sheet_mini_card(wb, prep, is_tl=is_tl)

    # Case B (#5 Dual-Track): 50/50 ambiguous TRC term spanning both live sheet metrics and official policy
    dual_spec = match_dual_track_topic(cleaned)
    if dual_spec is not None:
        policy_note = dual_spec.policy_summary_tl if is_tl else dual_spec.policy_summary_en
        policy_chip = dual_spec.policy_chip_tl if is_tl else dual_spec.policy_chip_en

        matching_pairs: list[tuple[dict[str, Any], Any]] = []
        if dual_spec.preferred_db_nums and safe_wbs:
            for wb, prep in zip(safe_wbs, prepared_wbs):
                db_spec = match_institutional_database(
                    workbook_title=str(wb.get("workbookTitle", "")),
                    mention_key=str(wb.get("mentionKey", "")),
                    headers=wb.get("headers") or (),
                    tab_names=wb.get("tabNames") or (),
                )
                if db_spec is not None and db_spec.db_number in dual_spec.preferred_db_nums:
                    matching_pairs.append((wb, prep))

        if matching_pairs:
            wb0, prep0 = matching_pairs[0]
            raw_mk0 = sanitize_cell_label(str(wb0.get("mentionKey", "")), 44)
            mk0 = _SAFE_MENTION_KEY_RE.sub("_", raw_mk0).strip("_") or "Sheet"
            title0 = sanitize_cell_label(str(wb0.get("workbookTitle", "Sheet")), 44) or "Sheet"
            enf_k0 = bool(wb0.get("_namesRedacted"))
            cnt0 = format_k_safe_count(len(prep0.active_rows), enforce_k=enf_k0)
            uniq0 = (
                format_k_safe_count(
                    len(_collect_scope_clients(prep0.active_rows, prep0.schema.primary_name, prep0.schema.headers)),
                    enforce_k=enf_k0,
                )
                if has_person_identity_for_rows(prep0.active_rows, prep0.schema)
                else "—"
            )
            dt0 = (
                find_latest_encoded_date(prep0.active_rows, prep0.schema.date_cols)
                if prep0.schema.date_cols
                else None
            )
            dt_lbl0 = dt0.isoformat() if dt0 is not None else "—"
            if is_tl:
                text = (
                    f"**Live Snapshot (`@{mk0}` — {title0}):** {cnt0} active records ({uniq0} unique; pinakabagong petsa: {dt_lbl0}).\n\n"
                    f"**Opisyal na DOH-TRCLU Gabay ({dual_spec.key.upper()}):** {policy_note}\n\n"
                    "*Pumili kung live sheet breakdown o opisyal na patakaran/detalye ang gusto mong tingnan:*"
                )
            else:
                text = (
                    f"**Live Sheet Snapshot (`@{mk0}` — {title0}):** {cnt0} active records ({uniq0} unique; latest date: {dt_lbl0}).\n\n"
                    f"**Official DOH-TRCLU Context ({dual_spec.key.upper()}):** {policy_note}\n\n"
                    "*Pick whether you want the live sheet breakdown or the official policy details below:*"
                )
            chips_list = [
                f"Summarize {dual_spec.key} breakdown in @{mk0}",
                policy_chip,
                f"Make a dashboard for @{mk0}" if not wb0.get("_namesOnly") else f"How many active {_entity_plural_for_wb(wb0)} in @{mk0}?",
            ]
            return DialogueGuardResult(
                text=text,
                source="dialogue_dual_track_anchor",
                follow_ups=tuple(dict.fromkeys(chips_list))[:3],
                intent="topic_anchor",
                is_escalation=False,
            )

        # Knowledge-only or no matching permitted sheet -> concise policy highlight + clickable deep-dive chips
        if is_tl:
            text = (
                f"**DOH-TRCLU Gabay ({dual_spec.key.upper()}):** {policy_note}\n\n"
                "*Pumili ng mabilisang detalye sa ibaba:*"
            )
        else:
            text = (
                f"**DOH-TRCLU Quick Guide ({dual_spec.key.upper()}):** {policy_note}\n\n"
                "*Pick a quick follow-up below for full details:*"
            )
        chips_ko = tuple(
            dict.fromkeys(
                [
                    policy_chip,
                    "Show DOH-TRCLU 2026 official pricelist",
                    "Explain TRC Patients vs Clients terminology",
                ]
            )
        )[:3]
        return DialogueGuardResult(
            text=text,
            source="dialogue_dual_track_anchor",
            follow_ups=chips_ko,
            intent="topic_anchor",
            is_escalation=False,
        )

    # Case C: Permitted non-name data value or time period fragment (e.g., "la union", "march 2026", "2025", "females")
    if not safe_wbs:
        return None
    low_clean = cleaned.lower()
    tf = extract_query_time_filter(cleaned)
    target_sex = (
        "Male"
        if low_clean in {"male", "males", "men", "lalaki"}
        else ("Female" if low_clean in {"female", "females", "women", "babae"} else "")
    )
    hit_rows_summary: list[tuple[str, str, str, bool]] = []
    for wb, prep in zip(safe_wbs[:8], prepared_wbs[:8]):
        if wb.get("_namesOnly"):
            continue
        enf_k = bool(wb.get("_namesRedacted"))
        schema = prep.schema
        matched_cnt = 0
        if tf.is_active and schema.date_cols:
            sub_rows, _ = _filter_rows_by_time(prep.active_rows, schema.date_cols, tf)
            matched_cnt = len(sub_rows)
        elif target_sex and schema.sex_col:
            matched_cnt = sum(
                1 for r in prep.active_rows if _normalize_sex(str(r.get(schema.sex_col, ""))) == target_sex
            )
        else:
            # Strict non-name, non-PII categorical exact value check (zero name-oracle risk)
            for col in schema.headers:
                if col == "_Tab" or col in schema.name_cols or col in schema.date_cols:
                    continue
                col_low = col.lower()
                if any(h in col_low for h in _FRAGMENT_NAME_COL_HINTS):
                    continue
                col_hits = sum(
                    1 for r in prep.active_rows if str(r.get(col, "")).strip().lower() == low_clean
                )
                if col_hits > matched_cnt:
                    matched_cnt = col_hits
        if matched_cnt > 0:
            raw_mk = sanitize_cell_label(str(wb.get("mentionKey", "")), 44)
            mk = _SAFE_MENTION_KEY_RE.sub("_", raw_mk).strip("_") or "Sheet"
            title = sanitize_cell_label(str(wb.get("workbookTitle", "Sheet")), 44) or "Sheet"
            cnt_lbl = (
                "< 5 (suppressed)"
                if is_filtered_count_suppressed(matched_cnt, enforce_k=enf_k)
                else f"{matched_cnt:,}"
            )
            hit_rows_summary.append((mk, title, cnt_lbl, enf_k))

    if not hit_rows_summary:
        return None

    label_disp = tf.format_label() if tf.is_active else (target_sex or sanitize_cell_label(cleaned, 36))
    tbl = [
        "| Permitted Sheet | Matching Rows |" if not is_tl else "| Permitted Sheet | Tumugmang Records |",
        "|---|---:|",
        *(f"| **{title}** (`@{mk}`) | {cnt_lbl} |" for mk, title, cnt_lbl, _ in hit_rows_summary),
    ]
    top_mk = hit_rows_summary[0][0]
    if is_tl:
        text = (
            f"Narito ang mabilisang bilang para sa **{label_disp}** sa iyong permitted sheet(s):\n\n"
            + "\n".join(tbl)
            + "\n\n*Pumili ng drill-down sa ibaba o sabihin kung anong breakdown ang kailangan mo.*"
        )
    else:
        text = (
            f"Here is a quick match summary for **{label_disp}** across your permitted sheet(s):\n\n"
            + "\n".join(tbl)
            + "\n\n*Pick a drill-down below or tell me which breakdown or chart you'd like.*"
        )
    chips_val = (
        f"Break down @{top_mk} for {label_disp} by sex",
        f"Make a bar chart of @{top_mk} for {label_disp}",
        f"Summarize @{top_mk} for {label_disp}",
    )
    return DialogueGuardResult(
        text=text,
        source="dialogue_topic_anchor",
        follow_ups=chips_val,
        intent="topic_anchor",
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
    """Applies proactive pulse/help, 1-3 word topic anchors, semantic pulse fallback, 2-step fallback, and bare-command clarification."""
    cleaned = (prompt or "").strip()
    if not cleaned or cleaned.startswith("/"):
        return None
    is_tl = is_tagalog_query(cleaned)
    has_explicit_scope = bool(context_tabs) or bool(_MENTION_RE.search(cleaned))

    # Proactive role-aware onboarding help & broad live pulse (never dead-end vague prompts)
    if not has_explicit_scope:
        if _HELP_ONBOARDING_RE.match(cleaned):
            return _build_onboarding_help_response(
                svc=svc, role=role, is_tl=is_tl, access_policy=access_policy
            )
        if _VAGUE_PULSE_RE.match(cleaned) and not recent_history:
            return _build_proactive_pulse_response(
                svc=svc, role=role, is_tl=is_tl, access_policy=access_policy
            )

        is_gib = is_gibberish_or_empty_signal(cleaned)
        if is_gib:
            prior_misses = count_consecutive_fallback_turns(recent_history)
            return _build_fallback_response(
                svc=svc,
                role=role,
                is_oos=False,
                prior_misses=prior_misses,
                is_tl=is_tl,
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
                    is_tl=is_tl,
                    access_policy=access_policy,
                )

    # Bare Turn-1 action commands ('chart', 'count', 'lookup', 'compare') stay in slot clarification
    if not recent_history and not prior_workbook_scopes and not has_explicit_scope:
        action_kind = detect_bare_slot_command(cleaned)
        if action_kind is not None:
            return _build_slot_clarify_response(
                svc=svc,
                role=role,
                action_kind=action_kind,
                is_tl=is_tl,
                access_policy=access_policy,
            )

    # #1 & #5: 1-3 word bare topic anchor (sheet, dual-track TRC topic, or safe categorical/date value) on Turn 1
    if not recent_history and not prior_workbook_scopes and not context_tabs:
        if not has_explicit_scope or _BARE_SINGLE_MENTION_RE.match(cleaned):
            anchor_res = _try_topic_anchor_response(
                svc=svc,
                prompt=cleaned,
                role=role,
                is_tl=is_tl,
                access_policy=access_policy,
            )
            if anchor_res is not None:
                return anchor_res

    # #6: Lightweight semantic pulse fallback for unseen natural status phrasings on Turn 1
    if (
        not recent_history
        and not prior_workbook_scopes
        and not has_explicit_scope
        and len(cleaned.split()) >= 3
        and not re.search(
            r"\b(?:how\s+many|count|list|find|lookup|chart|graph|plot|dashboard|compare|"
            r"explain|define|pricelist|fee|fees|magkano|requirements?|how\s+to|forecast|"
            r"dropout|anomal|duplicate|20\d{2}|male|female|form\s*[1-6]|admit|enroll|restock|beds?)\b",
            cleaned,
            re.IGNORECASE,
        )
    ):
        from app.query_router import score_vague_query_intent

        sem_bucket, sem_score = score_vague_query_intent(cleaned)
        if sem_bucket == "pulse_status" and sem_score >= 0.44:
            return _build_proactive_pulse_response(
                svc=svc, role=role, is_tl=is_tl, access_policy=access_policy
            )
    return None
