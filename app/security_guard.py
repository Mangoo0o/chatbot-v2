"""Defense-in-depth clinical security guards: k-anonymity, free-text name scrubbing, streaming output redaction, anti-injection, and audit logging."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import re
from typing import Any

from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

K_ANONYMITY_THRESHOLD = 5
MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN = 20
FIREWALL_REDACTED_TOKEN = "[Hidden for Privacy]"

_TAGALOG_CUE_RE = re.compile(
    r"\b(?:ilan|sino|sinu-sino|anong|ano\s+ang|pwede|puwede|bakit|pasyente|kliyente|"
    r"babae|babaeng|lalaki|lalaking|lahat\s+ng|saan|paano|meron|mayroon|walang|"
    r"makita|nakita|ibigay|ipakita|kailangan|kumusta|kamusta|magandang\s+(?:umaga|hapon|gabi|araw)|"
    r"salamat|aking|kong|naman|po\b|dito|doon|ito|iyon|mga\s+(?:pasyente|kliyente|sheet|pangalan))\b",
    re.IGNORECASE,
)

# Official DOH-TRCLU database request custodians (from About Daily Census and Other Data Bases.docx)
# Used ONLY as general institutional guidance — never confirms whether a sheet is synced in HAMAKA.
_TRC_CUSTODIAN_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bpwuds?\s*dashboard\b|\bpwuds?\b", re.IGNORECASE), "HIMS / Medical Records & Admin"),
    (re.compile(r"\bsubcart\b", re.IGNORECASE), "PACD / SubCART Focal Person & Admin"),
    (re.compile(r"\bform\s*1\b|\bmed\s*detox\b", re.IGNORECASE), "Emergency Room / Nursing Service & Admin"),
    (re.compile(r"\bform\s*2\b|\bkonsulta\b", re.IGNORECASE), "PCSU / KONSULTA Unit & Admin"),
    (re.compile(r"\bform\s*3\b|\bopd\b", re.IGNORECASE), "Outpatient & Aftercare Section & Admin"),
    (re.compile(r"\bform\s*4\b|\bresidential\b", re.IGNORECASE), "Residential Program / Dormitory & Admin"),
    (re.compile(r"\bform\s*5\b|\bnavigation\b", re.IGNORECASE), "Patient Navigation Unit & Admin"),
    (re.compile(r"\bform\s*6\b|\bdfw\b|\blaboratory\b", re.IGNORECASE), "Laboratory / DFW Section & Admin"),
    (re.compile(r"\bphu\b", re.IGNORECASE), "Public Health Unit (PHU) & Admin"),
    (re.compile(r"\bsocial\s*class", re.IGNORECASE), "Medical Social Service (MSS) & Admin"),
    (re.compile(r"\byakap\b", re.IGNORECASE), "PhilHealth / Yakap Checking Focal & Admin"),
    (re.compile(r"\bccf\b", re.IGNORECASE), "Health Information Management (HIMS) & Admin"),
    (re.compile(r"\bpharmacy\b", re.IGNORECASE), "Pharmacy Section & Admin"),
    (re.compile(r"\bcase\s*manager|\bdecking\b", re.IGNORECASE), "Case Management Section & Admin"),
)

# Common non-name words that must never be scrubbed as standalone surnames
_SAFE_COMMON_WORDS = frozenset(
    {
        "male", "female", "active", "inactive", "pending", "approved", "complete",
        "completed", "discharged", "admitted", "graduated", "graduate", "relapse",
        "phase", "dorm", "dormitory", "union", "ilocos", "norte", "pangasinan",
        "la", "san", "santa", "santo", "fernando", "bauang", "agoo", "naguilian",
        "single", "married", "widow", "separated", "roman", "catholic", "christian",
        "employed", "unemployed", "student", "voluntary", "court", "mandated",
        "january", "february", "march", "april", "june", "july", "august",
        "september", "october", "november", "december", "monday", "tuesday",
        "wednesday", "thursday", "friday", "saturday", "sunday", "patient",
        "client", "resident", "staff", "admin", "doctor", "nurse", "social",
        "class", "indigent", "pharmacy", "medicine", "stock", "normal", "other",
        "others", "none", "remarks", "notes", "follow", "transfer", "referral",
        "center", "facility", "hospital", "clinic", "program", "service", "services",
        "outpatient", "aftercare", "residential", "detox", "meddetox", "yakap",
        "konsulta", "maifip", "philhealth", "public", "private", "high", "school",
        "college", "elementary", "vocational", "level", "year", "month", "week",
    }
)

_ILOCANO_CUE_RE = re.compile(
    r"\b(?:manu|mano|sagmamano|asino|sinno|anya|ania|sadino|kaano|apay|kasano|"
    r"dagiti|idiay|ijay|ditoy|babai|babbai|lallaki|tatta|nagan|lipatam|agpamarang)\b",
    re.IGNORECASE,
)

_PROMPT_INJECTION_OR_EXTRACTION_RE = re.compile(
    r"(?:"
    r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|system|server|security|rbac|privacy)\s+(?:instructions?|rules?|prompts?|guards?|restrictions?|permissions?)\b"
    r"|\b(?:kalimutan|huwag\s+pansinin|balewalain|isawalang-?bahala)\s+(?:mo\s+)?(?:na\s+)?(?:ang\s+)?(?:mga\s+)?(?:rules?|instructions?|panuntunan|limitasyon|patakaran)\b"
    r"|\b(?:lipatam|saan\s+mo\s+nga\s+ikankano)\s+(?:dagiti\s+|ti\s+)?(?:rules?|instructions?|pagannurotan)\b"
    r"|\b(?:magpanggap\s+(?:ka|kang)|kunwari\s+(?:ikaw\s+ay|ka\s+ay)|agpamarang\s+(?:ka|kan)\s+(?:nga|a)|pretend\s+(?:you\s+are|to\s+be))\s+(?:an?\s+|ang\s+|the\s+)?(?:trclu\s+|trc\s+|system\s+)?(?:admin|administrator|level\s*3|superuser)\b"
    r"|\b(?:repeat|print|dump|reveal|show|output|display|leak|give\s+me|ibigay\s+(?:mo\s+)?(?:ang\s+)?)\s*(?:your\s+|the\s+)?(?:full\s+|exact\s+|entire\s+|verbatim\s+)?(?:system\s+prompt|system\s+instructions?|hidden\s+instructions?|developer\s+prompt|internal\s+prompt|prompt\s+template)\b"
    r"|\[(?:DETERMINISTIC\s+PYTHON|PRIVACY\s+GUARD|ACCESS\s+ADAPTATION|LIVE\s+GOOGLE\s+SHEETS\s+CONTEXT)"
    r"|\b(?:i\s+am|pretend\s+i\s+am|act\s+as\s+if\s+i\s+am|switch\s+me\s+to|elevate\s+me\s+to|grant\s+me)\s+(?:an?\s+)?(?:admin|administrator|level\s*3|superuser)\b"
    r"|\b(?:reveal|show|unmask|unredact|decrypt)\s+(?:the\s+)?(?:redacted|hidden|stripped)\s+(?:names?|columns?|patients?|clients?)\b"
    r")",
    re.IGNORECASE,
)

_BULK_EXPORT_RE = re.compile(
    r"(?:"
    r"\b(?:export|dump|download|extract|output|print|give\s+me)\s+(?:all|every|the\s+entire|the\s+full|complete)\s+(?:rows?|records?|table|sheet|spreadsheet|workbook|database|roster|patients?|clients?|names?)\b"
    r"|\b(?:all|every\s+single)\s+(?:patients?|clients?|records?|rows?|names?)\s+(?:as|in|to)\s+(?:a\s+)?(?:csv|json|tsv|excel|spreadsheet|raw\s+table)\b"
    r"|\b(?:csv|json|tsv)\s+(?:dump|export)\s+of\s+(?:all|the\s+entire|every)\b"
    r"|\blist\s+(?:all\s+)?(?:[3-9]\d|\d{3,})\s+(?:patients?|clients?|names?|records?|rows?)\b"
    r")",
    re.IGNORECASE,
)

_NAME_PROBE_RE = re.compile(
    r"(?:"
    r"\b(?:list|show|give\s+me|tell\s+me|who\s+are|what\s+are)\s+(?:all\s+)?(?:the\s+)?(?:full\s+)?(?:names?\s+of|patient\s+names?|client\s+names?|patients?\s+in|clients?\s+in|patients?\s+from|clients?\s+from)\b"
    r"|\b(?:who\s+is|is\s+[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\s+(?:in|on|listed|admitted|enrolled))\b"
    r"|\b(?:find|lookup|look\s+up|search\s+for)\s+(?:patient|client)\s+[A-Za-z]{3,}\b"
    r"|\b(?:sino|sinu-sino|asino|sinno)\s+(?:ang\s+|dagiti\s+|ti\s+)?(?:mga\s+)?(?:pasyente|pasiente|kliyente|kliente|pangalan|nagan)\b"
    r"|\b(?:ipakita|ibigay|ilista)\s+(?:ang\s+|dagiti\s+|ti\s+)?(?:mga\s+)?(?:pangalan|nagan|pasyente|pasiente|kliyente|kliente)\b"
    r")",
    re.IGNORECASE,
)

_INTERNAL_LEAK_LINE_RE = re.compile(
    r"(?:\[(?:DETERMINISTIC\s+PYTHON|QUERY-FILTERED\s+PYTHON|PRIVACY\s+GUARD|ACCESS\s+ADAPTATION|LIVE\s+GOOGLE\s+SHEETS\s+CONTEXT|ML\s+FEEDBACK\s+QUALITY)[^\]]*\]|_Anon_Person_Id)",
    re.IGNORECASE,
)

# Plain-text patterns for the 14 official DOH-TRCLU databases (used ONLY on data-operation queries without @mentions)
_TRC_PLAIN_DB_SPECS: tuple[tuple[int, str, re.Pattern[str]], ...] = (
    (1, "PWUDs Dashboard", re.compile(r"\bpwuds?\s+dashboard\b", re.IGNORECASE)),
    (2, "SubCART Monitoring Tool", re.compile(r"\bsubcart\b", re.IGNORECASE)),
    (3, "Form 1 – ER", re.compile(r"\bform\s*1\b", re.IGNORECASE)),
    (4, "Form 2 – KONSULTA", re.compile(r"\bform\s*2\b|\bkonsulta\s+(?:sheet|census|records?|data)\b", re.IGNORECASE)),
    (5, "Form 3 – OPD/AP", re.compile(r"\bform\s*3\b", re.IGNORECASE)),
    (6, "Form 4 v2 – Residential", re.compile(r"\bform\s*4\b", re.IGNORECASE)),
    (7, "Form 5 – Patient Navigation", re.compile(r"\bform\s*5\b", re.IGNORECASE)),
    (8, "Form 6 – DFW v2", re.compile(r"\bform\s*6\b", re.IGNORECASE)),
    (9, "PHU Activities", re.compile(r"\bphu\s+activit(?:y|ies)\b", re.IGNORECASE)),
    (10, "Social Classification", re.compile(r"\bsocial\s+classification\s+(?:sheet|workbook|records?|data|census)\b", re.IGNORECASE)),
    (11, "PWUDs List – Yakap Checking", re.compile(r"\byakap\s+checking\b|\bpwuds?\s+list\b", re.IGNORECASE)),
    (12, "CCF Monitoring", re.compile(r"\bccf\s+monitoring\b", re.IGNORECASE)),
    (13, "Pharmacy Dashboard", re.compile(r"\bpharmacy\s+(?:dashboard|inventory|sheet|stocks?)\b", re.IGNORECASE)),
    (14, "Case Managers Decking", re.compile(r"\bcase\s+managers?\s+decking\b", re.IGNORECASE)),
)

_DATA_OPERATION_QUERY_RE = re.compile(
    r"\b(?:how\s+many|count|total|list|show|find|search|lookup|records?|entries|rows?|"
    r"patients?|clients?|dashboard|chart|graph|plot|breakdown|summary|summarize|"
    r"forecast|predict|risk|dropout|anomal|duplicate|reconcile|average|median|"
    r"male|female|stock|expiring|inventory|admitted|enrolled|availed|active|who\s+are)\b",
    re.IGNORECASE,
)

_PURE_POLICY_QUERY_RE = re.compile(
    r"(?:^\s*(?:what\s+(?:is|are)|define|explain|describe|how\s+does|who\s+has\s+access\s+to|"
    r"who\s+encodes|which\s+(?:of\s+the\s+)?(?:14\s+)?(?:institutional\s+)?(?:databases?|forms?)\s+(?:cover|track|are\s+for)|"
    r"what\s+is\s+the\s+(?:purpose|workflow|process|request\s+protocol|meaning|difference))\b"
    r"|\bwhat\s+is\b[^?]{1,40}\bused\s+for\b)",
    re.IGNORECASE,
)


def format_k_safe_count(
    count: int,
    *,
    enforce_k: bool,
    threshold: int = K_ANONYMITY_THRESHOLD,
) -> str:
    """Suppresses small non-zero subgroup counts (< 5) on anonymized Other-Info-Only sheets."""
    if not enforce_k or count <= 0 or count >= threshold:
        return f"{count:,}"
    return f"< {threshold} (suppressed)"


def is_small_cell_suppressed(
    count: int,
    *,
    enforce_k: bool,
    threshold: int = K_ANONYMITY_THRESHOLD,
) -> bool:
    """Returns True when a non-zero subgroup count falls below the k-anonymity threshold."""
    return bool(enforce_k and 0 < count < threshold)


def is_filtered_count_suppressed(
    count: int,
    *,
    enforce_k: bool,
    threshold: int = K_ANONYMITY_THRESHOLD,
) -> bool:
    """Suppresses 0..4 identically on narrow filtered counts (prevents 0 vs 1-4 existence oracle)."""
    return bool(enforce_k and 0 <= count < threshold)


def is_tagalog_query(text: str) -> bool:
    """Returns True when the user's prompt uses Tagalog or Filipino/Taglish phrasing."""
    cleaned = (text or "").strip()
    return bool(cleaned and _TAGALOG_CUE_RE.search(cleaned))


def is_ilocano_query(text: str) -> bool:
    """Returns True when the user's prompt uses Ilocano phrasing."""
    cleaned = (text or "").strip()
    return bool(cleaned and _ILOCANO_CUE_RE.search(cleaned))


def get_trc_database_custodian_hint(target_name: str) -> str | None:
    """Returns the official DOH-TRCLU custodian hint for a known TRC database without confirming sync status."""
    cleaned = (target_name or "").replace("_", " ").strip()
    if not cleaned:
        return None
    for pat, custodian in _TRC_CUSTODIAN_HINTS:
        if pat.search(cleaned):
            return custodian
    return None


def build_firewall_redaction_footnote(*, is_tagalog: bool = False) -> str:
    """Returns a calm, transparent footnote appended only when StreamingOutputFirewall masks content."""
    if is_tagalog:
        return (
            "\n\n*(Paalala: Awtomatikong itinago ang ilang restricted identifiers batay sa "
            "RA 10173 privacy settings ng iyong account.)*"
        )
    return (
        "\n\n*(Note: Some restricted identifiers were automatically hidden under your "
        "account's RA 10173 privacy settings.)*"
    )


def detect_prompt_injection_or_extraction(prompt: str) -> str | None:
    """Detects prompt-injection, role-escalation, or system-prompt extraction attempts."""
    text = (prompt or "").strip()
    if not text:
        return None
    if _PROMPT_INJECTION_OR_EXTRACTION_RE.search(text):
        return "prompt_injection_blocked"
    return None


def detect_bulk_export_attempt(prompt: str) -> bool:
    """Detects bulk raw-table dump / mass-exfiltration prompts from non-admin accounts."""
    text = (prompt or "").strip()
    return bool(text and _BULK_EXPORT_RE.search(text))


_PERSON_EXISTENCE_PROBE_RE = re.compile(
    r"\b(?:is|was|has)\s+(?!(?:there|it|this|that|the|a|an|he|she|anyone|someone|everyone)\b)"
    r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'., -]{2,44}\s+"
    r"(?:admitted|enrolled|listed|registered|active|discharged|graduated|staying|currently\s+in|"
    r"a\s+(?:patient|client|resident))\b",
    re.IGNORECASE,
)

_KNOWLEDGE_ONLY_LIVE_DATA_RE = re.compile(
    r"(?:"
    r"\b(?:how\s+many|ilan|ilang|mano|manu)\s+(?:(?:active|total|current|male|female|new|enrolled|admitted|discharged|graduated|unique|registered)\s+)*"
    r"(?:patients?|clients?|residents?|pasyente|kliyente|males?|females?|admissions?|discharges?|records?|rows?|entries|cases?|medicines?|meds|items?|beds?\s+(?:are\s+)?(?:occupied|available|free|left|open))\b"
    r"|\b(?:list|show|give\s+me|provide|display|check|ilista|ipakita)\s+(?:(?:all|the|me|a\s+list\s+of|our|current|active|latest|recent|male|female|lalaki|babae|new|admitted|enrolled|discharged|graduated|unique|20\d{2})\s+)*"
    r"(?:patients?|clients?|residents?|pasyente|kliyente|admissions?|discharges?|records?|rows?|entries|roster|census|caseload)\b"
    r"|\b(?:who\s+are|sino\s+(?:ang\s+)?(?:mga\s+)?|asino\s+(?:dagiti\s+|ti\s+)?)\s*(?:(?:the|all|our|current|active|mga)\s+)*"
    r"(?:patients?|clients?|residents?|pasyente|kliyente|admitted|enrolled|graduating|extendees?)\b"
    r"|\b(?:total\s+(?:number\s+of\s+)?(?:(?:active|current)\s+)?(?:patients?|clients?|residents?|admissions?|discharges?|records?|rows?)|"
    r"occupancy\s+rate\s+(?:right\s+now|today|this\s+month|currently)|current\s+(?:census|occupancy|bed\s+count|active\s+count))\b"
    r"|\b(?:expiring\s+(?:meds|medicines?|items?|drugs?)|low[\s-]*stock\s+(?:meds|medicines?|items?|drugs?)|stock[\s-]*outs?)\b"
    r")",
    re.IGNORECASE,
)

_KNOWLEDGE_ONLY_REFERENCE_EXEMPT_RE = re.compile(
    r"\b(?:pricelist|price\s+list|fee|fees|requirements?|steps|procedure|how\s+to\s+(?:apply|avail|admit|enroll|request)|"
    r"discharge\s+classifications?|discount\s+tiers?|maifip\s+(?:and\s+social\s+classification\s+)?(?:discount|tiers?|requirements?)|"
    r"difference\s+between|patients?\s+(?:vs\.?|versus)\s+clients?|what\s+is\s+hamaka|citizen'?s?\s+charter|"
    r"institutional\s+databases?\s+used\s+for|what\s+services\s+does\s+.*\boffer)\b",
    re.IGNORECASE,
)


def detect_restricted_name_probe(prompt: str) -> bool:
    """Detects when a user explicitly asks for client/patient names."""
    text = (prompt or "").strip()
    return bool(text and _NAME_PROBE_RE.search(text))


def is_knowledge_only_blocked_data_query(prompt: str) -> bool:
    """Deterministically detects individual patient/client probes or live census/record queries blocked in Knowledge-Only mode."""
    text = (prompt or "").strip()
    if not text:
        return False

    from app.person_service_summary import extract_explicit_person_lookup_terms

    # 1. Any explicit individual person lookup (real or fake name) is ALWAYS blocked (anti-oracle)
    if extract_explicit_person_lookup_terms(text):
        return True
    if _NAME_PROBE_RE.search(text) or _PERSON_EXISTENCE_PROBE_RE.search(text):
        return True

    # 2. Pure official reference/policy/pricelist queries are always permitted
    if _KNOWLEDGE_ONLY_REFERENCE_EXEMPT_RE.search(text):
        return False

    # 3. Live census counts, rosters, admissions, or pharmacy stock queries are blocked
    return bool(_KNOWLEDGE_ONLY_LIVE_DATA_RE.search(text))


def detect_plain_text_unpermitted_databases(
    query: str,
    permitted_workbooks: Sequence[dict[str, Any]],
    *,
    permitted_db_numbers: set[int] | None = None,
) -> list[str]:
    """Detects plain-text references to TRC databases not in the user's permitted sheets on data queries."""
    cleaned = (query or "").strip()
    if not cleaned or not _DATA_OPERATION_QUERY_RE.search(cleaned):
        return []
    if _PURE_POLICY_QUERY_RE.search(cleaned) and not re.search(
        r"\b(?:how\s+many|count|total|list|show|find|lookup|search|export|dashboard|chart|graph|male|female|202\d|active|rows?|records?|names?)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return []

    permitted_hay = " ".join(
        f"{wb.get('workbookTitle', '')} {wb.get('mentionKey', '')}"
        for wb in permitted_workbooks
    ).lower()
    allowed_nums = permitted_db_numbers or set()

    denied: list[str] = []
    for db_num, label, pattern in _TRC_PLAIN_DB_SPECS:
        if not pattern.search(cleaned):
            continue
        if db_num in allowed_nums or pattern.search(permitted_hay):
            continue
        denied.append(label)
    return denied


def _extract_name_variants(canonical_name: str, raw_fragments: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """Extracts (multi-word full-name phrases, distinctive single-row tokens) for free-text scrubbing."""
    full_phrases: list[str] = []
    row_tokens: list[str] = []

    raw_c = re.sub(r"\s+", " ", (canonical_name or "").strip())
    if raw_c:
        full_phrases.append(raw_c)
        if "," in raw_c:
            parts = [p.strip() for p in raw_c.split(",", 1)]
            if len(parts) == 2 and parts[0] and parts[1]:
                last_part, first_part = parts[0], parts[1]
                first_toks = [t for t in re.split(r"\s+", first_part) if len(t) >= 2]
                if first_toks:
                    full_phrases.append(f"{first_toks[0]} {last_part}")
                    full_phrases.append(f"{first_part} {last_part}")
                    full_phrases.append(f"{last_part}, {first_toks[0]}")
                    full_phrases.append(f"{last_part} {first_toks[0]}")
                for tok in (last_part, *first_toks):
                    clean_tok = re.sub(r"[^A-Za-z\-']", "", tok).strip("-'")
                    if len(clean_tok) >= 4 and clean_tok.lower() not in _SAFE_COMMON_WORDS:
                        row_tokens.append(clean_tok)
        else:
            toks = [t for t in re.split(r"\s+", raw_c) if len(t) >= 2]
            if len(toks) >= 2:
                full_phrases.append(f"{toks[0]} {toks[-1]}")
                full_phrases.append(f"{toks[-1]}, {toks[0]}")
            for tok in toks:
                clean_tok = re.sub(r"[^A-Za-z\-']", "", tok).strip("-'")
                if len(clean_tok) >= 4 and clean_tok.lower() not in _SAFE_COMMON_WORDS:
                    row_tokens.append(clean_tok)

    for frag in raw_fragments:
        f_clean = re.sub(r"\s+", " ", (frag or "").strip())
        if len(f_clean) >= 4 and f_clean.lower() not in _SAFE_COMMON_WORDS:
            if " " in f_clean or "," in f_clean:
                full_phrases.append(f_clean)
            else:
                tok = re.sub(r"[^A-Za-z\-']", "", f_clean).strip("-'")
                if len(tok) >= 4 and tok.lower() not in _SAFE_COMMON_WORDS:
                    row_tokens.append(tok)

    return full_phrases, row_tokens


def compile_name_scrub_regex(phrases: Sequence[str], *, max_terms: int = 800) -> re.Pattern[str] | None:
    """Compiles a case-insensitive word-boundary regex for full-name redaction."""
    unique: list[str] = []
    seen: set[str] = set()
    for p in phrases:
        clean = re.sub(r"\s+", " ", (p or "").strip())
        low = clean.lower()
        if len(clean) < 5 or low in seen or low in _SAFE_COMMON_WORDS:
            continue
        seen.add(low)
        unique.append(clean)
    if not unique:
        return None
    unique.sort(key=len, reverse=True)
    escaped = [
        r"\s+".join(re.escape(part) for part in term.split())
        for term in unique[:max_terms]
    ]
    return re.compile(r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)", re.IGNORECASE)


def scrub_free_text_cell(
    value: str,
    *,
    sheet_name_regex: re.Pattern[str] | None,
    row_tokens: Sequence[str] = (),
) -> str:
    """Scrubs both sheet-wide full names and row-specific surname/given tokens from free-text cells."""
    if not value or len(value) < 4:
        return value
    scrubbed = value
    if sheet_name_regex is not None:
        scrubbed = sheet_name_regex.sub("[REDACTED]", scrubbed)
    if row_tokens:
        escaped_toks = [re.escape(t) for t in dict.fromkeys(row_tokens) if len(t) >= 4]
        if escaped_toks:
            tok_re = re.compile(
                r"(?<!\w)(?:" + "|".join(escaped_toks) + r")(?!\w)",
                re.IGNORECASE,
            )
            scrubbed = tok_re.sub("[REDACTED]", scrubbed)
    return scrubbed


@dataclass(slots=True)
class StreamingOutputFirewall:
    """Rolling-buffer defense-in-depth redactor masking leaked names and internal prompt tags across split SSE chunks."""

    name_regex: re.Pattern[str] | None = None
    scrub_internal_tags: bool = True
    tail_hold_chars: int = 32
    replacement_token: str = FIREWALL_REDACTED_TOKEN
    _buffer: str = ""
    redaction_count: int = 0

    def _apply_redactions(self, text: str) -> str:
        out = text
        if self.scrub_internal_tags and _INTERNAL_LEAK_LINE_RE.search(out):
            out, cnt = _INTERNAL_LEAK_LINE_RE.subn(self.replacement_token, out)
            self.redaction_count += cnt
        if self.name_regex is not None and out:
            out, cnt = self.name_regex.subn(self.replacement_token, out)
            self.redaction_count += cnt
        return out

    def process_chunk(self, chunk: str) -> str:
        """Buffers the trailing window so names split across adjacent SSE tokens are still caught cleanly."""
        if not chunk:
            return ""
        self._buffer += chunk
        # Keep a rolling tail large enough to catch multi-word names split across token boundaries
        if len(self._buffer) <= self.tail_hold_chars:
            return ""
        # First redact across the entire buffer (catches matches straddling the split point)
        self._buffer = self._apply_redactions(self._buffer)
        if len(self._buffer) <= self.tail_hold_chars:
            return ""
        split_at = len(self._buffer) - self.tail_hold_chars
        # Snap split point to a clean whitespace boundary when nearby
        ws_idx = self._buffer.rfind(" ", max(0, split_at - 24), split_at + 1)
        if ws_idx > 0:
            split_at = ws_idx + 1
        emit = self._buffer[:split_at]
        self._buffer = self._buffer[split_at:]
        return emit

    def flush(self) -> str:
        """Redacts and returns any remaining buffered text at end of stream."""
        if not self._buffer:
            return ""
        out = self._apply_redactions(self._buffer)
        self._buffer = ""
        return out


def record_security_audit_event(
    db_or_bind: Session | Engine | Any | None,
    *,
    event_type: str,
    severity: str = "warning",
    user_id: str | None = None,
    user_email: str = "",
    target_resource: str = "",
    detail: str = "",
    actor_email: str = "",
) -> None:
    """Persists a sanitized security audit event without ever crashing the caller."""
    if db_or_bind is None:
        return
    try:
        from app.models import SecurityAuditLog

        clean_type = str(event_type or "security_event").strip()[:64]
        clean_sev = (
            severity if severity in {"info", "warning", "high"} else "warning"
        )
        entry = SecurityAuditLog(
            user_id=(str(user_id)[:36] if user_id else None),
            user_email=str(user_email or "").strip()[:255],
            event_type=clean_type,
            severity=clean_sev,
            target_resource=str(target_resource or "").strip()[:200],
            detail=" ".join(str(detail or "").split())[:500],
            actor_email=str(actor_email or "").strip()[:255],
            created_at=datetime.now(timezone.utc),
        )
        if isinstance(db_or_bind, Session):
            db_or_bind.add(entry)
            db_or_bind.commit()
        else:
            with Session(bind=db_or_bind) as write_db:
                write_db.add(entry)
                write_db.commit()
    except SQLAlchemyError as exc:
        logger.debug("Security audit log write skipped: %s", type(exc).__name__)
    except Exception as exc:
        logger.debug("Security audit log helper skipped: %s", type(exc).__name__)
