"""Query intent classification and RBAC-safe in-memory workbook search index for selective scanning."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any

from app.dialogue_guard import (
    detect_bare_slot_command,
    is_clearly_out_of_scope,
    is_gibberish_or_empty_signal,
)
from app.ml_types import sanitize_cell_label
from app.semantic_rag import (
    char_trigram_similarity,
    phonetic_name_skeleton,
    tokenize_with_concepts,
)
from app.spell_normalizer import normalize_domain_spelling

INTENT_CATALOG: tuple[str, ...] = (
    "greeting",
    "fallback",
    "clarify_slot",
    "dashboard",
    "chart",
    "forecast",
    "risk",
    "anomaly",
    "correlation",
    "cross_workbook",
    "terminology",
    "lookup",
    "summary",
    "count",
    "ranking",
    "db_analytics",
    "general",
)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_IDENT_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")
_MENTION_RE = re.compile(r"@[a-zA-Z0-9_-]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ALNUM_CODE_RE = re.compile(r"^(?:[a-z]\d|\d[a-z]|er|cm|cc|id|no)$", re.IGNORECASE)
_INDEX_MAX_POSTINGS = 2000

# Official 2-3 char DOH-TRCLU clinical/database codes never dropped by len>=4 filters
TRC_SHORT_DOMAIN_CODES: frozenset[str] = frozenset(
    {
        "er", "opd", "acp", "ccf", "dfw", "phu", "dde", "moa", "ojt", "fpe",
        "ctc", "sud", "csm", "sqd", "cc1", "cc2", "cc3", "rfm", "kmg", "mss",
        "f1", "f2", "f3", "f4", "f5", "f6", "vip", "mdx", "rx", "ytd",
    }
)

# Grammar stopwords excluded from column-matching query_terms (keeps real schema words like status/service/duty/province)
_COLUMN_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "from", "with", "what", "who", "how", "many",
        "much", "show", "list", "all", "are", "was", "were", "will", "can",
        "you", "this", "that", "have", "has", "had", "does", "did", "there",
        "their", "they", "please", "give", "tell", "about", "explain", "define",
        "into", "when", "where", "which", "why", "only", "make", "turn", "some",
        "any", "not", "but", "our", "your", "each", "every", "been", "total",
        "count", "number", "sheet", "sheets", "table", "row", "rows", "record",
        "records", "entry", "entries", "data", "form", "chart", "graph", "plot",
        "bar", "pie", "line", "dashboard", "report", "summary", "summarize",
        "breakdown", "received", "availed", "male", "female", "sex", "gender",
        "year", "month", "date", "day",
    }
)

# Broader cell-value stopwords excluded from WorkbookSearchIndex so generic English words don't false-trigger sheets
_INDEX_STOPWORDS: frozenset[str] = _COLUMN_QUERY_STOPWORDS | frozenset(
    {
        "normal", "side", "effect", "effects", "take", "care", "good", "bad",
        "yes", "none", "routine", "active", "column", "columns", "client",
        "clients", "patient", "patients", "time", "duty", "service", "services",
        "status",
    }
)

_FULL_SUMMARY_RE = re.compile(
    r"\b(?:summarize|summary|overview|full\s+(?:report|profile|breakdown|summary)|"
    r"all\s+(?:the\s+)?(?:services|columns|metrics)|every\s+(?:column|service)|"
    r"each\s+(?:service|column)|per\s+service|"
    r"(?:monthly|weekly|quarterly|annual|executive)\s+(?:report|briefing|summary)|"
    r"report\s+for\s+(?:my\s+)?(?:boss|chief|head|director|doh|meeting)|"
    r"prepare\s+(?:a\s+)?(?:briefing|report|presentation|update))\b",
    re.IGNORECASE,
)
_FORECAST_INTENT_RE = re.compile(
    r"\b(?:forecast|forecasts|predict|prediction|projected|projection|trend|trends|"
    r"graduat(?:ion|ions|ing|e|es)|extendees?|bed(?:\s+openings?)?|stock[\s-]*out|stockouts?|"
    r"expir(?:ing|ed|ation)|waste|fefo|burn\s+rate|reorder|rop|next\s+(?:month|quarter|year|\d+\s+days?)|"
    r"about\s+to\s+(?:go\s+bad|expire)|going\s+bad|almost\s+(?:expired|out|empty|done)|"
    r"running\s+(?:out|low)|nearing\s+6\s+months?|turning\s+6\s+months?|ready\s+to\s+graduate|"
    r"space\s+for\s+new\s+admissions?|free\s+beds?|available\s+beds?|beds?\s+(?:left|available|open)|"
    r"finishing\s+soon|staying\s+too\s+long|overstaying|need\s+to\s+(?:restock|reorder)|"
    r"low\s+(?:on\s+)?stock|out\s+of\s+stock|restock)\b",
    re.IGNORECASE,
)
_RISK_INTENT_RE = re.compile(
    r"\b(?:risk|at[\s-]risk|dropout|drop[\s-]out|disengag(?:ed|ement)|retention|"
    r"survival|kaplan|inactive|abscond|early[\s-]warning|watchlist|"
    r"hasn'?t\s+been\s+seen|haven'?t\s+been\s+seen|stopped\s+coming|not\s+showing\s+up|"
    r"missing\s+follow[\s-]*ups?|lost\s+to\s+follow[\s-]*up|"
    r"needs?\s+(?:a\s+)?(?:follow[\s-]*up|check[\s-]*in)|who\s+needs?\s+(?:a\s+)?call|"
    r"might\s+drop\s+out|haven'?t\s+come\s+back|didn'?t\s+come\s+back|missing\s+sessions?)\b",
    re.IGNORECASE,
)
_ANOMALY_INTENT_RE = re.compile(
    r"\b(?:anomal(?:y|ies)|outlier|outliers|discrepanc(?:y|ies)|audit|kmg|"
    r"chronolog(?:y|ical)|duplicate|duplicates|spelling\s+variant|shift\s+(?:gap|encoding)|"
    r"concern|concerns|sentiment|complaint|complaints|data\s+quality|"
    r"didn'?t\s+get\s+encoded|not\s+encoded|unreconciled|"
    r"check\s+for\s+(?:mistakes?|errors?|typos?|issues?|missing)|"
    r"clean\s+up\s+(?:the\s+)?data|data\s+(?:mistakes?|errors?|cleanup|clean[\s-]*up)|"
    r"missing\s+entries|who\s+hasn'?t\s+been\s+encoded)\b",
    re.IGNORECASE,
)
_CORRELATION_INTENT_RE = re.compile(
    r"\b(?:correlat(?:ion|ions|ed)|association|associations|cramer|co[\s-]*occur(?:rence)?|"
    r"driver|drivers|relationship|lift|jaccard|multivariate|statistical)\b",
    re.IGNORECASE,
)
_CROSS_WB_INTENT_RE = re.compile(
    r"\b(?:reconcil(?:e|iation)|unreconciled|continuum|funnel|across\s+(?:all|connected|databases|sheets|workbooks)|"
    r"all\s+(?:sheets|workbooks|databases)|every\s+sheet|compare\s+sheets|connected\s+(?:sheets|databases)|"
    r"missing\s+from|pipeline|cross[\s-]*sheet|cross[\s-]*workbook|interconnect|"
    r"everyone\s+got\s+(?:their\s+)?(?:social\s+class|ccf|yakap|case\s+manager)|"
    r"missing\s+across)\b",
    re.IGNORECASE,
)
_TERMINOLOGY_INTENT_RE = re.compile(
    r"\b(?:terminolog(?:y|ies)|definition|definitions|define|meaning|formula|csm|sqd[0-8]?|"
    r"cc[123]|tranche|capitation|enlistment|disposition|intra[\s-]*referral|inter[\s-]*referral|"
    r"remote\s+collection|collection\s+schemes?|moa|access\s+permissions?|request\s+protocol|"
    r"who\s+has\s+access|workflow|occupancy\s+rate|authorized\s+beds?)\b",
    re.IGNORECASE,
)
_DB_SPECIFIC_INTENT_RE = re.compile(
    r"\b(?:occupancy|bed\s+capacity|almost\s+full|full\s+capacity|how\s+full|bed\s+space|"
    r"csm|sqd[0-8]?|cc[123]|fpe|first\s+patient\s+encounter|"
    r"follow[\s-]*up|tranche|capitation|enlistment|yakap|disposition|meddetox|er\s+case|"
    r"dfw|remote\s+collection|collection\s+schemes?|drug\s+test|maifip|indigent|discount|"
    r"social\s+class|ccf|turnaround|cabinet|hims|decking|caseload|equity|gini|"
    r"completion\s+rate|dde|discharg(?:e|ed)|attendance|session|phase|opcr)\b",
    re.IGNORECASE,
)
_DOSSIER_INTENT_RE = re.compile(
    r"\b(?:dossier|dossiers|who\b|which\s+(?:clients?|patients?|residents?|medicines?)|"
    r"did\s+not\s+receive|missing|gap|gaps|duration|stay|dorm\s+stay|how\s+long|"
    r"unique\s+(?:clients?|patients?)|attendance|cohort|admitted|carry[\s-]*over|"
    r"new\s+admission|age|median|span)\b",
    re.IGNORECASE,
)
_RANKING_INTENT_RE = re.compile(
    r"\b(?:highest|lowest|top\b|most\b|least\b|rank|ranking|extreme|extremes|"
    r"compare|comparison|versus|\bvs\.?\b)\b",
    re.IGNORECASE,
)
_SEX_CROSSTAB_DIRECT_RE = re.compile(
    r"\b(?:(?:by|per)\s+(?:sex|gender)|sex\s+(?:breakdown|split)|"
    r"gender\s+(?:breakdown|split)|all\s+(?:the\s+)?services|did\s+not\s+receive)\b",
    re.IGNORECASE,
)
_SEX_SEPARATE_CUE_RE = re.compile(r"\bseparate\b", re.IGNORECASE)
_SEX_ANY_GENDER_RE = re.compile(r"\b(?:male|female|sex|gender)\b", re.IGNORECASE)
_SEX_DIM_CUE_RE = re.compile(r"\b(?:province|age|location|phase)\b", re.IGNORECASE)
_SEX_WORD_RE = re.compile(r"\bsex\b", re.IGNORECASE)


def _has_sex_crosstab_intent(text: str) -> bool:
    """Linear O(N) sex-crosstab intent check without quadratic '.*' backtracking."""
    if _SEX_CROSSTAB_DIRECT_RE.search(text):
        return True
    if _SEX_SEPARATE_CUE_RE.search(text) and _SEX_ANY_GENDER_RE.search(text):
        return True
    return bool(_SEX_DIM_CUE_RE.search(text) and _SEX_WORD_RE.search(text))
_RAW_ROW_LOOKUP_RE = re.compile(
    r"\b(?:find|lookup|look\s+up|search|list\s+(?:all\s+)?(?:rows?|records?|entries|clients?|patients?|names?)|"
    r"show\s+(?:me\s+)?(?:the\s+)?(?:rows?|records?|entries|details?)|"
    r"who\s+(?:has|is|was|received|availed|are)|remarks?|notes?|record\s+for|specific\s+row|row\s+\d+)\b",
    re.IGNORECASE,
)
_PURE_AGGREGATE_RE = re.compile(
    r"^\s*(?:how\s+many|count|total|what\s+is\s+the\s+(?:total|count|average|median|percentage|rate)|"
    r"compute|calculate|make\s+(?:a|an|it|that)\s+.*(?:chart|graph|plot)|turn\s+(?:that|it)\s+into\s+.*(?:chart|graph))\b",
    re.IGNORECASE,
)
_COMPLEX_THINKING_RE = re.compile(
    r"\b(?:summarize|summary|reconcile|reconciliation|continuum|funnel|compare|comparison|"
    r"analyze|analysis|recommend|recommendation|forecast|predict|audit|anomaly|anomalies|"
    r"correlat|explain|differential|diagnos|treatment|clinical|withdrawal|symptom|dosage|"
    r"medication|risk|dropout|chart|graph|plot|occupancy|discrepanc|cross[\s-]*sheet)\b",
    re.IGNORECASE,
)
_SIMPLE_FACT_OR_COUNT_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|salamat|"
    r"how\s+much|how\s+many|what\s+(?:is|are)\s+(?:the\s+)?(?:fee|fees|price|cost|total|count|meaning|target|requirements?|steps?|schedule|eligibility|patients?|clients?)|"
    r"what\s+does\s+.{2,40}\s+mean|who\s+(?:is|are|has|created|made|built|can|availed)|"
    r"provide\s+(?:me\s+)?(?:a\s+)?(?:list|count|table|breakdown)|"
    r"give\s+(?:me\s+)?(?:a\s+)?(?:list|count|table|breakdown|the\s+price)|"
    r"show\s+(?:me\s+)?(?:the\s+|all\s+)?(?:list|patients?|clients?|records?|rows?|count|total|medicines?|stocks?)|"
    r"list\s+(?:all\s+|the\s+)?(?:patients?|clients?|records?|rows?|medicines?|services?)|"
    r"check\b|find\b|lookup\b|look\s+up\b|count\b|patients?\s+(?:from|in|not|without|under|over|aged|staying)|"
    r"clients?\s+(?:from|in|not|without|under|over|aged))\b",
    re.IGNORECASE,
)

# Tagalog / Taglish / Ilocano phrase -> English analytics/clinical bridge (preserves @Mentions & numbers)
_BILINGUAL_PHRASE_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:sagmamano\s+ti|sagmamano|magkano\s+ang|magkano|man[ou]\s+ti\s+bayad)\b", re.IGNORECASE), "how much fee"),
    (re.compile(r"\b(?:ilang|ilan\s+ang|ilan\s+lahat|ilan|man[ou]\s+ti|man[ou]\s+nga|man[ou])\b", re.IGNORECASE), "how many"),
    (re.compile(r"\b(?:bayad|presyo)\b", re.IGNORECASE), "fee"),
    (re.compile(r"\b(?:lalaki|lalaking|lalake|lallaki)(?:\s+a)?\b", re.IGNORECASE), "male"),
    (re.compile(r"\b(?:babae|babaeng|babai|babbai)(?:\s+a)?\b", re.IGNORECASE), "female"),
    (re.compile(r"\b(?:pasyente|pasiente)\b", re.IGNORECASE), "patients"),
    (re.compile(r"\b(?:kliyente|kliente)\b", re.IGNORECASE), "clients"),
    (re.compile(r"\b(?:na[\s-]*admit)\b", re.IGNORECASE), "admitted"),
    (re.compile(r"\b(?:na[\s-]*enroll)\b", re.IGNORECASE), "enrolled"),
    (re.compile(r"\b(?:pa[\s-]*dashboard)\b", re.IGNORECASE), "make a dashboard"),
    (re.compile(r"\b(?:pa[\s-]*summary|ibuod)\b", re.IGNORECASE), "summarize"),
    (re.compile(r"\b(?:pa[\s-]*chart|gawan\s+mo\s+ng\s+(?:tsart|grap|grapo|graph|chart)|gumawa\s+ng\s+(?:tsart|grap|grapo|graph|chart)|ipakita\s+ang\s+(?:tsart|grap|grapo|graph|chart))\b", re.IGNORECASE), "make a chart"),
    (re.compile(r"\b(?:pa[\s-]*compare|kumpara|ikompara|ikukumpara)\b", re.IGNORECASE), "compare"),
    (re.compile(r"\b(?:pa[\s-]*list|ilista)\b", re.IGNORECASE), "list"),
    (re.compile(r"\b(?:asino\s+dagiti|asino\s+ti|sinno\s+dagiti|sinu[\s-]*sino)\b", re.IGNORECASE), "who are"),
    (re.compile(r"\b(?:anya\s+ti|ania\s+ti)\b", re.IGNORECASE), "what is"),
    (re.compile(r"\b(?:sadino)\b", re.IGNORECASE), "where"),
    (re.compile(r"\b(?:kaano)\b", re.IGNORECASE), "when"),
    (re.compile(r"\b(?:apay)\b", re.IGNORECASE), "why"),
    (re.compile(r"\b(?:kasano)\b", re.IGNORECASE), "how"),
    (re.compile(r"\b(?:taga[\s-]*saan|saan\s+galing|taga[\s-]*ano|taga[\s-]*sadino)\b", re.IGNORECASE), "province"),
    (re.compile(r"\b(?:kailan\s+(?:ga-?graduate|magtatapos))\b", re.IGNORECASE), "graduation forecast"),
    (re.compile(r"\b(?:ilang\s+araw\s+na|gaano\s+katagal)\b", re.IGNORECASE), "dorm stay duration"),
    (re.compile(r"\b(?:malapit\s+(?:nang\s+)?mag[\s-]*expire)\b", re.IGNORECASE), "expiring soon"),
    (re.compile(r"\b(?:ubos\s+na|paubos\s+na)\b", re.IGNORECASE), "low stock"),
    (re.compile(r"\b(?:kulang|wala\s+pang)\b", re.IGNORECASE), "missing"),
    (re.compile(r"\b(?:tsart|grap|grapo)\b", re.IGNORECASE), "chart"),
    (re.compile(r"\b(?:ngayong\s+araw|ita\s+nga\s+aldaw|tatta)\b", re.IGNORECASE), "today"),
    (re.compile(r"\b(?:kahapon|idi\s+kalman)\b", re.IGNORECASE), "yesterday"),
    (re.compile(r"\b(?:ngayong\s+linggo)\b", re.IGNORECASE), "this week"),
    (re.compile(r"\b(?:nakaraang\s+linggo)\b", re.IGNORECASE), "last week"),
    (re.compile(r"\b(?:ngayong\s+buwan|nitong\s+buwan|ita\s+a\s+bulan)\b", re.IGNORECASE), "this month"),
    (re.compile(r"\b(?:nakaraang\s+buwan|napan\s+a\s+bulan|napalabas\s+a\s+bulan)\b", re.IGNORECASE), "last month"),
    (re.compile(r"\b(?:ngayong\s+taon|nitong\s+taon|ita\s+a\s+tawen)\b", re.IGNORECASE), "this year"),
    (re.compile(r"\b(?:nakaraang\s+taon|napalabas\s+a\s+tawen)\b", re.IGNORECASE), "last year"),
    (re.compile(r"\b(?:bilangin|bilang\s+ng|kabuuang\s+bilang|kabuuan)\b", re.IGNORECASE), "total count"),
    (re.compile(r"\b(?:edad)\b", re.IGNORECASE), "age"),
    (re.compile(r"\b(?:kasarian)\b", re.IGNORECASE), "sex"),
    (re.compile(r"\b(?:buwan|bulan)\b", re.IGNORECASE), "month"),
    (re.compile(r"\b(?:taon|tawen)\b", re.IGNORECASE), "year"),
    (re.compile(r"\b(?:idiay|ijay|ditoy)\b", re.IGNORECASE), "in"),
    (re.compile(r"\b(?:dagiti)\b", re.IGNORECASE), ""),
    (re.compile(r"\b(?:sa|iti)\s+(?=@|__MENTION_)", re.IGNORECASE), "in "),
)


_LEADING_WRAPPER_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|good\s+(?:morning|afternoon|evening|day)|kumusta|kamusta|magandang\s+(?:umaga|hapon|gabi|araw))"
    r"(?:\s+(?:hamaka|there|doc|po|sir|ma'?am))*"
    r"[,!.\s-]+"
    r"|(?:please|pls|plz|kindly|can\s+you(?:\s+please)?|could\s+you(?:\s+please)?|would\s+you(?:\s+please)?|"
    r"i\s+(?:just\s+)?want\s+to\s+(?:ask|know|check|see)|"
    r"ask\s+ko\s+lang(?:\s+sana|\s+po)?|tanong\s+ko\s+lang(?:\s+sana|\s+po)?|"
    r"pwede(?:ng)?\s+magtanong(?:\s+po)?|puwede(?:ng)?\s+magtanong(?:\s+po)?|"
    r"help\s+me(?:\s+to)?|i\s+need\s+(?:you\s+)?to)"
    r"(?:\s+(?:if|about|po))?[,:\s-]+"
    r")+",
    re.IGNORECASE,
)
_TRAILING_WRAPPER_RE = re.compile(
    r"(?:[,!.\s-]+(?:"
    r"thank\s+you(?:\s+(?:so\s+much|in\s+advance|po))?|thanks(?:\s+(?:a\s+lot|in\s+advance|po))?|"
    r"maraming\s+salamat(?:\s+po)?|salamat(?:\s+po)?|please(?:\s+po)?|pls|plz|po"
    r"))+[?!.\s]*$",
    re.IGNORECASE,
)

_PROCESS_POLICY_GOAL_RE = re.compile(
    r"\b(?:"
    r"how\s+(?:do\s+i|to|can\s+i|can\s+we|does\s+(?:a|an|someone))\s+"
    r"(?:admit|enroll|apply|avail|register|request\s+(?:records?|data|clinical\s+abstract|certificate|ctc|dde)|"
    r"get\s+(?:a\s+)?(?:discount|maifip|indigent|certificate|clinical\s+abstract|drug\s+test|dde)|"
    r"file\s+(?:a\s+)?complaint|submit\s+(?:a\s+)?concern)"
    r"|someone\s+wants\s+to\s+(?:enroll|admit|avail|apply)"
    r"|(?:steps?|process|procedure|requirements?)\s+(?:to|for)\s+"
    r"(?:admission|admitting|enrollment|enrolling|maifip|discount|drug\s+test|dde|clinical\s+abstract|requesting\s+records?)"
    r"|paano\s+(?:mag[\s-]*admit|mag[\s-]*enroll|mag[\s-]*apply|kumuha\s+ng|makakuha\s+ng)"
    r")\b",
    re.IGNORECASE,
)

_GOAL_TO_DB_PATTERNS: tuple[tuple[re.Pattern[str], tuple[int, ...]], ...] = (
    (
        re.compile(
            r"\b(?:space\s+for\s+new\s+admissions?|free\s+beds?|available\s+beds?|beds?\s+(?:left|available|open)|"
            r"almost\s+full|how\s+full|bed\s+(?:space|capacity|openings?)|"
            r"graduat(?:ing|ion|e)\s+soon|finishing\s+soon|nearing\s+6\s+months?|turning\s+6\s+months?|"
            r"staying\s+too\s+long|overstaying|extendees?)\b",
            re.IGNORECASE,
        ),
        (6,),  # Form 4 - Residential
    ),
    (
        re.compile(
            r"\b(?:need\s+to\s+(?:restock|reorder)|restock|reorder|running\s+(?:out|low)|"
            r"low\s+(?:on\s+)?stock|out\s+of\s+stock|about\s+to\s+(?:go\s+bad|expire)|going\s+bad|"
            r"expir(?:ing|ation)\s+soon|fefo|stock[\s-]*outs?)\b",
            re.IGNORECASE,
        ),
        (13,),  # Pharmacy Dashboard
    ),
    (
        re.compile(
            r"\b(?:social\s+class(?:ification)?\s+(?:coverage|status|breakdown|missing)|"
            r"everyone\s+got\s+(?:their\s+)?social\s+class)\b",
            re.IGNORECASE,
        ),
        (10, 1),  # Social Classification & PWUDs Dashboard
    ),
    (
        re.compile(
            r"\b(?:ccf\s+(?:turnaround|backlog|cabinet|missing)|everyone\s+got\s+(?:their\s+)?ccf)\b",
            re.IGNORECASE,
        ),
        (12, 1),  # CCF Monitoring & PWUDs Dashboard
    ),
)


def strip_conversational_wrappers(text: str) -> str:
    """Strips leading/trailing greetings and polite filler while keeping standalone greetings untouched."""
    raw = " ".join((text or "").split()).strip()
    if not raw or raw.startswith("/"):
        return raw
    if _GREETING_INTENT_RE.match(raw):
        return raw
    stripped = _LEADING_WRAPPER_RE.sub("", raw).strip()
    stripped = _TRAILING_WRAPPER_RE.sub("", stripped).strip()
    if len(stripped) >= 3 and re.search(r"[a-zA-Z0-9@]", stripped):
        return stripped
    return raw


def detect_process_policy_goal(query: str) -> bool:
    """Returns True when a user describes a procedural/intake/fee/protocol goal best answered by official manuals."""
    cleaned = strip_conversational_wrappers(query or "")
    if not cleaned or _MENTION_RE.search(cleaned):
        return False
    return bool(_PROCESS_POLICY_GOAL_RE.search(cleaned))


def detect_goal_target_databases(query: str) -> tuple[int, ...]:
    """Maps everyday operational goals (free beds, restock, graduation, social class) to canonical TRC DB numbers."""
    cleaned = strip_conversational_wrappers(query or "")
    if not cleaned:
        return ()
    db_nums: list[int] = []
    for pat, targets in _GOAL_TO_DB_PATTERNS:
        if pat.search(cleaned):
            for n in targets:
                if n not in db_nums:
                    db_nums.append(n)
    return tuple(db_nums)


_SITUATION_PLAYBOOK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "executive_briefing",
        re.compile(
            r"\b(?:meeting\s+(?:with|for|later|today|tomorrow)|monday'?s?\s+(?:briefing|meeting)|"
            r"boss\s+is\s+asking|chief\s+is\s+asking|director\s+is\s+asking|"
            r"prepare\s+for\s+(?:the\s+)?(?:meeting|briefing|presentation)|"
            r"shift\s+handover|endorsement\s+(?:report|summary|update)|"
            r"pa[\s-]*handover|para\s+sa\s+(?:meeting|boss|chief|director))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "anomaly_why_drop",
        re.compile(
            r"\b(?:numbers?\s+(?:don't|do\s+not|doesn't)\s+look\s+right|"
            r"something\s+(?:looks?|seems?)\s+(?:off|weird|wrong)|"
            r"why\s+did\s+(?:it|the\s+numbers?|admissions?|census)\s+(?:drop|fall|spike|jump|decrease|increase)|"
            r"is\s+it\s+(?:busy|slow|quiet|heavy)|busy\s+ba|parang\s+mali|"
            r"bakit\s+(?:bumaba|tumaas|kakaunti|marami))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "intake_walkin",
        re.compile(
            r"\b(?:walk[\s-]*in\s+(?:asking|wants?|for\s+rehab|patient|client)|"
            r"wants?\s+(?:rehab|to\s+be\s+admitted|to\s+enroll)|"
            r"family\s+(?:is\s+)?(?:asking|calling|inquiring)\s+(?:about|how\s+to)|"
            r"someone\s+is\s+asking\s+(?:about\s+)?(?:fees?|admission|rehab|requirements?)|"
            r"inquiring\s+about\s+(?:admission|rehab|fees?|dde|outpatient)|"
            r"gusto\s+magpa[\s-]*(?:admit|rehab|enroll|check)|"
            r"nagtatanong\s+tungkol\s+sa\s+(?:bayad|admission|rehab|requirements?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "lookup_troubleshoot",
        re.compile(
            r"\b(?:can'?t\s+find\s+(?:this|the|a)\s+(?:record|patient|client|person|name)|"
            r"cannot\s+find\s+(?:this|the|a)\s+(?:record|patient|client|person|name)|"
            r"not\s+showing\s+up\s+in|missing\s+from\s+the\s+list|"
            r"hindi\s+ko\s+mahanap|wala\s+sa\s+listahan)\b",
            re.IGNORECASE,
        ),
    ),
)

_VAGUE_RECENCY_RE = re.compile(
    r"\b(?:recent|recently|latest|newest|just\s+admitted|just\s+enrolled|"
    r"new\s+(?:admissions?|patients?|clients?|entries|records?|ones?)|"
    r"pinakabago|sino\s+(?:ang\s+)?bago|mga\s+bagong)\b",
    re.IGNORECASE,
)
_VAGUE_RANKING_RE = re.compile(
    r"\b(?:top|most\s+common|most\s+frequent|highest|biggest|largest|leading|"
    r"pinakamarami|pinakamataas|nangunguna)\b",
    re.IGNORECASE,
)
_VAGUE_PACE_RE = re.compile(
    r"\b(?:busy|busier|heavy|quiet|slow|slower|workload|volume|spike|surge|slump|"
    r"dropped?|jumped?|marami\s+ba|konti\s+ba|kumusta\s+(?:ang\s+)?volume)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class DualTrackTopicSpec:
    """Metadata for 50/50 ambiguous TRC terms that span both live sheet metrics and official policy."""

    key: str
    aliases: tuple[str, ...]
    preferred_db_nums: tuple[int, ...]
    policy_summary_en: str
    policy_summary_tl: str
    policy_chip_en: str
    policy_chip_tl: str


AMBIGUOUS_DUAL_TRACK_TOPICS: tuple[DualTrackTopicSpec, ...] = (
    DualTrackTopicSpec(
        key="discharge",
        aliases=("discharge", "discharges", "discharged", "discharge status", "outflow"),
        preferred_db_nums=(6, 1),
        policy_summary_en=(
            "In DOH-TRCLU Residential Program, discharges follow 7 official classifications "
            "(Graduate/Completed, Early Release, RARA, Escape, Non-Compliance, Medical/Referral, and Transfer)."
        ),
        policy_summary_tl=(
            "Sa DOH-TRCLU Residential Program, may 7 opisyal na discharge classifications "
            "(Graduate/Completed, Early Release, RARA, Escape, Non-Compliance, Medical/Referral, at Transfer)."
        ),
        policy_chip_en="Explain the 7 official discharge classifications in TRC",
        policy_chip_tl="Ipaliwanag ang 7 official discharge classifications sa TRC",
    ),
    DualTrackTopicSpec(
        key="occupancy",
        aliases=("occupancy", "bed occupancy", "beds", "bed capacity", "dorm capacity"),
        preferred_db_nums=(6,),
        policy_summary_en=(
            "DOH-TRCLU Bed Occupancy Rate measures active Residential patients against the facility's "
            "authorized bed capacity (reported under COH-IC-011-0)."
        ),
        policy_summary_tl=(
            "Sinusukat ng DOH-TRCLU Bed Occupancy Rate ang aktibong Residential patients kumpara sa "
            "authorized bed capacity (ini-uulat sa COH-IC-011-0)."
        ),
        policy_chip_en="Explain the official TRC occupancy rate formula and authorized bed capacity",
        policy_chip_tl="Ipaliwanag ang occupancy rate formula at authorized bed capacity",
    ),
    DualTrackTopicSpec(
        key="yakap",
        aliases=("yakap", "philhealth yakap", "empanelment", "enlistment"),
        preferred_db_nums=(4, 11),
        policy_summary_en=(
            "PhilHealth YAKAP (formerly Konsulta) covers Primary Care Benefit enlistment, First Patient Encounter (FPE), "
            "and capitation tranches tracked across Form 2 and the Yakap Checking database."
        ),
        policy_summary_tl=(
            "Saklaw ng PhilHealth YAKAP (dating Konsulta) ang Primary Care Benefit enlistment, First Patient Encounter (FPE), "
            "at capitation tranches na naka-track sa Form 2 at Yakap Checking."
        ),
        policy_chip_en="Explain PhilHealth YAKAP enlistment, FPE, and tranche rules",
        policy_chip_tl="Ipaliwanag ang PhilHealth YAKAP enlistment, FPE, at tranches",
    ),
    DualTrackTopicSpec(
        key="konsulta",
        aliases=("konsulta", "pcsu", "fpe"),
        preferred_db_nums=(4,),
        policy_summary_en=(
            "PCSU / KONSULTA (Form 2) handles outpatient primary-care consultations, YAKAP empanelment, "
            "and First Patient Encounters (FPE) for TRC clients."
        ),
        policy_summary_tl=(
            "Ang PCSU / KONSULTA (Form 2) ang humahawak ng primary-care consultations, YAKAP empanelment, "
            "at First Patient Encounters (FPE) ng mga TRC clients."
        ),
        policy_chip_en="Explain Form 2 KONSULTA workflow and data scope",
        policy_chip_tl="Ipaliwanag ang Form 2 KONSULTA workflow at data scope",
    ),
    DualTrackTopicSpec(
        key="dde",
        aliases=("dde", "drug dependency", "drug dependency exam", "drug dependency examination"),
        preferred_db_nums=(1, 5),
        policy_summary_en=(
            "Drug Dependency Examination (DDE) is a physician-conducted clinical assessment for court-mandated "
            "or voluntary clients, with official fees listed in the DOH-TRCLU 2026 Pricelist."
        ),
        policy_summary_tl=(
            "Ang Drug Dependency Examination (DDE) ay pagsusuri ng doktor para sa court-mandated o voluntary clients, "
            "na may opisyal na bayarin sa DOH-TRCLU 2026 Pricelist."
        ),
        policy_chip_en="Show DDE fee and requirements in DOH-TRCLU 2026 pricelist",
        policy_chip_tl="Ipakita ang bayad at requirements ng DDE sa 2026 pricelist",
    ),
    DualTrackTopicSpec(
        key="maifip",
        aliases=("maifip", "indigent", "discount", "discounts", "discount tiers", "social class", "social classification"),
        preferred_db_nums=(10, 1),
        policy_summary_en=(
            "Medical Social Service (MSS) assigns Social Classification tiers (e.g., C1/C2/C3/Indigent) "
            "and processes MAIFIP assistance to reduce or waive eligible DOH-TRCLU service fees."
        ),
        policy_summary_tl=(
            "Ang Medical Social Service (MSS) ang nagtatakda ng Social Classification tiers (tulad ng C1/C2/C3/Indigent) "
            "at nagpoproseso ng MAIFIP assistance para sa bawas o libreng bayarin."
        ),
        policy_chip_en="Explain DOH-TRCLU MAIFIP and social classification discount tiers",
        policy_chip_tl="Ipaliwanag ang MAIFIP at social classification discount tiers",
    ),
    DualTrackTopicSpec(
        key="pricelist",
        aliases=("pricelist", "price list", "fees", "fee", "bayad", "presyo", "rates"),
        preferred_db_nums=(),
        policy_summary_en=(
            "The official DOH-TRCLU 2026 Pricelist covers DDE, drug testing, outpatient/residential fees, "
            "psychological exams, clinical abstracts, and ambulance conduction rates."
        ),
        policy_summary_tl=(
            "Saklaw ng opisyal na DOH-TRCLU 2026 Pricelist ang DDE, drug test, outpatient/residential fees, "
            "psychological exam, clinical abstract, at ambulance rates."
        ),
        policy_chip_en="Show DOH-TRCLU 2026 official pricelist",
        policy_chip_tl="Ipakita ang opisyal na DOH-TRCLU 2026 pricelist",
    ),
    DualTrackTopicSpec(
        key="rara",
        aliases=("rara", "early release", "non-compliance", "escape"),
        preferred_db_nums=(6,),
        policy_summary_en=(
            "RARA (Released Against Rehabilitation Advice) is one of the 7 official Residential discharge "
            "classifications when a patient leaves before completing the prescribed rehabilitation program."
        ),
        policy_summary_tl=(
            "Ang RARA (Released Against Rehabilitation Advice) ay isa sa 7 opisyal na discharge classifications "
            "kapag umalis ang pasyente bago matapos ang rehab program."
        ),
        policy_chip_en="Explain all 7 official discharge classifications in TRC",
        policy_chip_tl="Ipaliwanag ang lahat ng 7 official discharge classifications sa TRC",
    ),
)

_DUAL_TRACK_BY_ALIAS: dict[str, DualTrackTopicSpec] = {
    alias: spec
    for spec in AMBIGUOUS_DUAL_TRACK_TOPICS
    for alias in spec.aliases
}

# Lightweight (<0.5ms) semantic intent prototype buckets for unseen vague phrasings (#6)
_VAGUE_INTENT_PROTOTYPES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "pulse_status",
        (
            "how are things looking lately overall census status",
            "what should i know today give me the latest situation",
            "any new updates on our active numbers and sheets",
            "pa silip ng lagay natin kamusta takbo ng census ngayon",
        ),
    ),
    (
        "executive_briefing",
        (
            "prepare an executive summary monthly report for my boss meeting",
            "shift handover endorsement briefing for the chief director",
            "give me a full accomplishment overview report for presentation",
            "gumawa ng buod at report para sa meeting",
        ),
    ),
    (
        "visual_chart",
        (
            "show me a visual chart bar graph pie chart or dashboard",
            "plot the demographics and trends visually",
            "gumawa ng tsart grapo o dashboard",
        ),
    ),
    (
        "trend_comparison",
        (
            "is it busier or slower this month compared to last month",
            "compare monthly yearly trends volume changes over time",
            "why did the numbers go up or drop down recently",
            "ikompara ang bilang ngayong buwan kumpara nakaraang buwan",
        ),
    ),
    (
        "data_audit",
        (
            "check for mistakes duplicates anomalies or missing entries",
            "something looks off or wrong in the census numbers cleanup",
            "audit data quality blank fields and discrepancies",
            "may mali ba o kulang sa datos suriin ang errors",
        ),
    ),
    (
        "capacity_stock_forecast",
        (
            "do we have free beds available capacity or patients graduating soon",
            "what medicines need restocking running low or expiring soon",
            "forecast projected occupancy stockout and graduation dates",
            "may bakanteng kama pa ba o paubos na gamot",
        ),
    ),
    (
        "intake_policy_fees",
        (
            "how do i admit a walk in patient apply for maifip discount",
            "official fees pricelist requirements steps citizen charter procedure",
            "how to request clinical abstract certificate or dde examination",
            "paano magpa admit magkano ang bayad at requirements",
        ),
    ),
    (
        "record_lookup",
        (
            "find search look up a specific patient client record on the roster",
            "can not find this person missing from the list check status",
            "hanapin ang pangalan o record ng pasyente sa listahan",
        ),
    ),
)


def detect_situation_playbook(query: str) -> str | None:
    """Maps real-world clinical/admin work situations ('meeting with chief', 'walk-in') to a playbook key."""
    cleaned = strip_conversational_wrappers(query or "")
    if not cleaned:
        return None
    for key, pat in _SITUATION_PLAYBOOK_PATTERNS:
        if pat.search(cleaned):
            return key
    return None


def detect_vague_recency_intent(query: str) -> bool:
    """Returns True when a query uses vague recency words ('recent', 'latest', 'new admissions') without dates."""
    cleaned = strip_conversational_wrappers(query or "")
    return bool(cleaned and _VAGUE_RECENCY_RE.search(cleaned))


def detect_vague_ranking_intent(query: str) -> bool:
    """Returns True when a query uses vague ranking words ('top', 'most', 'biggest', 'pinakamarami')."""
    cleaned = strip_conversational_wrappers(query or "")
    return bool(cleaned and _VAGUE_RANKING_RE.search(cleaned))


def detect_vague_pace_intent(query: str) -> bool:
    """Returns True when a query asks about relative volume/pace ('busy', 'slow', 'spike', 'drop')."""
    cleaned = strip_conversational_wrappers(query or "")
    return bool(cleaned and _VAGUE_PACE_RE.search(cleaned))


def match_dual_track_topic(query: str) -> DualTrackTopicSpec | None:
    """Matches a 1-3 word fragment or short query to a 50/50 ambiguous TRC live-data + policy topic."""
    cleaned = re.sub(r"[^\w\s-]+", " ", strip_conversational_wrappers(query or "").lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    if cleaned in _DUAL_TRACK_BY_ALIAS:
        return _DUAL_TRACK_BY_ALIAS[cleaned]
    for alias, spec in _DUAL_TRACK_BY_ALIAS.items():
        if re.search(rf"\b{re.escape(alias)}\b", cleaned):
            return spec
    return None


def score_vague_query_intent(query: str) -> tuple[str, float]:
    """Scores a vague/unseen phrasing against 8 canonical TRC intent buckets in <0.5ms (0 LLM tokens)."""
    cleaned = _MENTION_RE.sub(
        "", normalize_bilingual_query(strip_conversational_wrappers(query or ""))
    ).strip().lower()
    if len(cleaned) < 4:
        return ("", 0.0)

    q_words = set(tokenize_with_concepts(cleaned))
    if not q_words:
        q_words = {w for w in re.findall(r"[a-z0-9]{2,}", cleaned)}
    if not q_words:
        return ("", 0.0)

    best_bucket = ""
    best_score = 0.0
    for bucket, protos in _VAGUE_INTENT_PROTOTYPES:
        for proto in protos:
            p_words = set(tokenize_with_concepts(proto)) or set(
                re.findall(r"[a-z0-9]{2,}", proto)
            )
            overlap = len(q_words & p_words)
            if overlap == 0:
                word_sim = 0.0
            else:
                denom = min(len(q_words), len(p_words)) + 0.35 * abs(len(q_words) - len(p_words))
                word_sim = overlap / max(denom, 1.0)
            trigram_sim = char_trigram_similarity(cleaned, proto)
            score = round(0.65 * word_sim + 0.35 * trigram_sim, 4)
            if score > best_score:
                best_score = score
                best_bucket = bucket
    return (best_bucket, best_score)


def normalize_bilingual_query(query: str) -> str:
    """Translates common Tagalog, Taglish, and Ilocano analytics terms into English while keeping @Mentions intact."""
    text = normalize_domain_spelling(query or "")
    if not text:
        return ""
    placeholders: dict[str, str] = {}

    def _hold_mention(match: re.Match[str]) -> str:
        key = f"__MENTION_{len(placeholders)}__"
        placeholders[key] = match.group(0)
        return key

    protected = _MENTION_RE.sub(_hold_mention, text)
    for pattern, replacement in _BILINGUAL_PHRASE_MAP:
        protected = pattern.sub(replacement, protected)
    for key, original in placeholders.items():
        protected = protected.replace(key, original)
    return re.sub(r"\s+", " ", protected).strip()


def normalize_column_stem(token: str) -> str:
    """Lightly normalizes common English plurals so 'provinces'/'services'/'statuses' match singular headers."""
    low = (token or "").strip().lower()
    if len(low) <= 3:
        return low
    if low.endswith("ies") and len(low) > 4:
        return low[:-3] + "y"
    if low.endswith(("ses", "xes", "zes", "ches", "shes")) and len(low) > 4:
        return low[:-2]
    if low.endswith("s") and not low.endswith("ss"):
        return low[:-1]
    return low


_NEGATION_SCOPE_RE = re.compile(
    r"\b(?:excluding|exclude|except(?:\s+for)?|without|not|hindi|di|walang|maliban\s+sa|bukod\s+sa|madi|awan)\s+"
    r"(?:the\s+|ang\s+|mga\s+)?([a-z0-9_-]{2,}(?:\s+(?:and|or|at|o)\s+[a-z0-9_-]{2,}|\s+[a-z0-9_-]{2,})?)",
    re.IGNORECASE,
)
_NEGATION_SKIP_VERBS = frozenset(
    {
        "receive", "received", "have", "get", "got", "match", "include", "included",
        "show", "list", "count", "find", "need", "want", "know", "only", "just",
        "yet", "still", "been", "being", "any", "all",
    }
)
_DASHBOARD_INTENT_RE = re.compile(r"\bdashbo?a?rds?\b", re.IGNORECASE)
_CHART_INTENT_RE = re.compile(
    r"\b(?:bar\s+chart|pie\s+chart|line\s+chart|area\s+chart|chart|graph|plot|tsart|grap)\b",
    re.IGNORECASE,
)
_GREETING_INTENT_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|kumusta|kamusta|yo|thanks|thank\s+you|salamat)[!., ]*$",
    re.IGNORECASE,
)
_COUNT_INTENT_RE = re.compile(
    r"\b(?:how\s+m(?:a?n|na)y|total\s+count|count\b|total\s+(?:number|active|patients?|clients?|males?|females?)|"
    r"what\s+is\s+the\s+(?:total|count|average|median|percentage|rate))\b",
    re.IGNORECASE,
)


_NEGATION_GRAMMAR_STOPWORDS = frozenset(
    {
        "the", "and", "for", "from", "with", "that", "this", "are", "was", "were",
        "into", "over", "under", "about", "ang", "mga", "sa", "ng", "na", "iti",
    }
)


def extract_negated_terms(query: str) -> tuple[str, ...]:
    """Extracts negated/excluded scope tokens (English/Tagalog/Ilocano) to prevent polarity blindness."""
    normalized = normalize_bilingual_query(query or "")
    if not normalized:
        return ()
    cleaned = normalized.replace("@", "")
    negated: list[str] = []
    for match in _NEGATION_SCOPE_RE.finditer(cleaned):
        phrase = match.group(1).strip().lower()
        tokens = [
            t
            for t in re.split(r"[^a-z0-9_]+", phrase)
            if len(t) >= 3 or _ALNUM_CODE_RE.match(t)
        ]
        if not tokens or tokens[0] in _NEGATION_SKIP_VERBS:
            continue
        for tok in tokens:
            if tok in {"and", "or"}:
                continue
            if tok in _NEGATION_GRAMMAR_STOPWORDS or tok in _NEGATION_SKIP_VERBS:
                break
            negated.append(tok)
            if "_" in tok:
                for part in tok.split("_"):
                    if len(part) >= 3 and part not in _NEGATION_GRAMMAR_STOPWORDS:
                        negated.append(part)
            stem = normalize_column_stem(tok)
            if stem != tok and len(stem) >= 3:
                negated.append(stem)
    return tuple(dict.fromkeys(negated))


def _resolve_primary_intent(
    *,
    raw_q: str,
    cleaned: str,
    full_summary: bool,
    forecast: bool,
    risk: bool,
    anomalies: bool,
    correlations: bool,
    cross_wb: bool,
    terminology: bool,
    explicit_lookup: bool,
    is_chart: bool,
    rankings: bool,
    db_specific: bool,
    dossiers: bool,
    sex_crosstab: bool,
) -> str:
    """Maps query signals into a single canonical primary intent from INTENT_CATALOG."""
    if _GREETING_INTENT_RE.match(cleaned):
        return "greeting"
    if detect_bare_slot_command(raw_q) is not None:
        return "clarify_slot"
    if is_gibberish_or_empty_signal(raw_q) or is_clearly_out_of_scope(raw_q):
        return "fallback"
    if _DASHBOARD_INTENT_RE.search(cleaned):
        return "dashboard"
    if is_chart or _CHART_INTENT_RE.search(cleaned):
        return "chart"
    if forecast:
        return "forecast"
    if risk:
        return "risk"
    if anomalies:
        return "anomaly"
    if correlations:
        return "correlation"
    if cross_wb:
        return "cross_workbook"
    if terminology:
        return "terminology"
    if explicit_lookup:
        return "lookup"
    if full_summary:
        return "summary"
    if _PURE_AGGREGATE_RE.search(cleaned) or _COUNT_INTENT_RE.search(cleaned):
        return "count"
    if rankings:
        return "ranking"
    if db_specific or dossiers or sex_crosstab:
        return "db_analytics"
    return "general"


@dataclass(frozen=True, slots=True)
class SheetQueryIntent:
    """Immutable intent flags controlling which analytics modules and row slices run for a query."""

    wants_full_summary: bool = False
    wants_forecast: bool = False
    wants_risk: bool = False
    wants_anomalies: bool = False
    wants_correlations: bool = False
    wants_cross_wb: bool = False
    wants_terminology: bool = False
    wants_db_specific: bool = False
    wants_dossiers: bool = False
    wants_rankings: bool = False
    wants_sex_crosstab: bool = False
    wants_raw_rows: bool = False
    wants_chart: bool = False
    query_terms: tuple[str, ...] = ()
    primary_intent: str = "general"
    negated_terms: tuple[str, ...] = ()

    @classmethod
    def from_query(
        cls,
        query: str,
        fallback_query: str = "",
        *,
        is_chart: bool = False,
        has_entity_hit: bool = False,
    ) -> SheetQueryIntent:
        """Classifies user query intent to avoid computing and sending unrequested analytics."""
        raw_q = normalize_bilingual_query(strip_conversational_wrappers(query or ""))
        fallback_query = normalize_bilingual_query(
            strip_conversational_wrappers(fallback_query or "")
        )
        if not raw_q:
            return cls(
                wants_full_summary=True,
                wants_db_specific=True,
                wants_sex_crosstab=True,
                wants_raw_rows=True,
                primary_intent="summary",
            )

        combined = f"{raw_q} {fallback_query}".strip() if fallback_query else raw_q
        cleaned = _MENTION_RE.sub("", raw_q).strip()
        cleaned_combined = _MENTION_RE.sub("", combined).strip()
        # Preserve mention tokens as space-separated text for DB-specific matching (e.g., @Form_2_Yakap -> yakap)
        combined_with_mentions = combined.replace("@", " ").replace("_", " ")

        negated = extract_negated_terms(raw_q)
        negated_set = frozenset(negated)

        full_summary = bool(_FULL_SUMMARY_RE.search(cleaned))
        forecast = bool(_FORECAST_INTENT_RE.search(cleaned_combined))
        risk = bool(_RISK_INTENT_RE.search(cleaned_combined))
        anomalies = bool(_ANOMALY_INTENT_RE.search(cleaned_combined))
        correlations = bool(_CORRELATION_INTENT_RE.search(cleaned_combined))
        cross_wb = bool(_CROSS_WB_INTENT_RE.search(cleaned_combined))
        terminology = bool(_TERMINOLOGY_INTENT_RE.search(cleaned))

        playbook = detect_situation_playbook(cleaned)
        if playbook == "executive_briefing":
            full_summary = True
        elif playbook == "anomaly_why_drop":
            anomalies = True

        # Lightweight semantic prototype fallback (#6) when no explicit intent regex fired
        if not (
            full_summary
            or forecast
            or risk
            or anomalies
            or correlations
            or cross_wb
            or is_chart
        ):
            sem_bucket, sem_score = score_vague_query_intent(cleaned)
            if sem_score >= 0.44:
                if sem_bucket == "executive_briefing":
                    full_summary = True
                elif sem_bucket == "data_audit":
                    anomalies = True
                elif sem_bucket == "capacity_stock_forecast":
                    forecast = True

        db_specific = full_summary or terminology or bool(
            _DB_SPECIFIC_INTENT_RE.search(cleaned_combined)
            or (
                _DB_SPECIFIC_INTENT_RE.search(combined_with_mentions)
                and bool(re.search(r"\b(?:status|statuses|disposition|package|tier|backlog|enlist|csm|sqd)\b", cleaned_combined, re.IGNORECASE))
            )
        )
        dossiers = full_summary or bool(_DOSSIER_INTENT_RE.search(cleaned_combined))
        rankings = (
            full_summary
            or playbook in {"executive_briefing", "anomaly_why_drop"}
            or detect_vague_ranking_intent(cleaned)
            or detect_vague_pace_intent(cleaned)
            or bool(_RANKING_INTENT_RE.search(cleaned_combined))
        )
        sex_crosstab = full_summary or (
            not is_chart and _has_sex_crosstab_intent(cleaned_combined)
        )

        explicit_lookup = bool(_RAW_ROW_LOOKUP_RE.search(cleaned)) or playbook == "lookup_troubleshoot"
        pure_agg = bool(_PURE_AGGREGATE_RE.search(cleaned)) and not explicit_lookup
        raw_rows = explicit_lookup or (has_entity_hit and not pure_agg and not is_chart)

        raw_terms = [
            t
            for t in _NON_ALNUM_RE.split(cleaned_combined.lower())
            if len(t) >= 3 and t not in _COLUMN_QUERY_STOPWORDS and t not in negated_set
        ]
        stemmed: list[str] = []
        for tok in raw_terms:
            stemmed.append(tok)
            st = normalize_column_stem(tok)
            if st != tok and len(st) >= 3 and st not in negated_set:
                stemmed.append(st)
        terms = tuple(dict.fromkeys(stemmed))[:24]

        primary = _resolve_primary_intent(
            raw_q=raw_q,
            cleaned=cleaned,
            full_summary=full_summary,
            forecast=forecast,
            risk=risk,
            anomalies=anomalies,
            correlations=correlations,
            cross_wb=cross_wb,
            terminology=terminology,
            explicit_lookup=explicit_lookup,
            is_chart=is_chart,
            rankings=rankings,
            db_specific=db_specific,
            dossiers=dossiers,
            sex_crosstab=sex_crosstab,
        )

        return cls(
            wants_full_summary=full_summary,
            wants_forecast=forecast,
            wants_risk=risk,
            wants_anomalies=anomalies,
            wants_correlations=correlations,
            wants_cross_wb=cross_wb,
            wants_terminology=terminology,
            wants_db_specific=db_specific,
            wants_dossiers=dossiers,
            wants_rankings=rankings,
            wants_sex_crosstab=sex_crosstab,
            wants_raw_rows=raw_rows,
            wants_chart=is_chart,
            query_terms=terms,
            primary_intent=primary,
            negated_terms=negated,
        )


def is_simple_fast_thinking_query(
    prompt: str,
    *,
    verify_mode: bool = False,
    implicit_flagged: bool = False,
) -> bool:
    """Returns True when a prompt is a straightforward greeting, fee lookup, or pre-computed count safe for low thinking."""
    if verify_mode or implicit_flagged:
        return False
    cleaned = _MENTION_RE.sub(
        "", normalize_bilingual_query(strip_conversational_wrappers(prompt or ""))
    ).strip()
    if not cleaned:
        return True
    if _COMPLEX_THINKING_RE.search(cleaned):
        return False
    words = cleaned.split()
    if len(words) <= 3:
        return True
    return len(words) <= 18 and bool(_SIMPLE_FACT_OR_COUNT_RE.match(cleaned))


@dataclass(frozen=True, slots=True)
class WorkbookSearchIndex:
    """Prebuilt RBAC-safe immutable inverted token index for O(1) workbook routing and candidate row selection."""

    mention_key_lower: str
    title_lower: str
    tab_names_lower: tuple[str, ...]
    title_tokens: frozenset[str]
    header_tokens: frozenset[str]
    value_tokens: frozenset[str]
    phonetic_tokens: frozenset[str]
    token_to_rows: Mapping[str, tuple[int, ...]]
    truncated_tokens: frozenset[str]

    def matches_any_term(self, terms: Sequence[str]) -> bool:
        """Checks in O(|terms|) whether query terms hit workbook titles, headers, or indexed permitted cell tokens."""
        for term in terms:
            if term in self.header_tokens or term in self.value_tokens or term in self.title_tokens:
                return True
            if "_" in term:
                parts = [p for p in term.split("_") if len(p) >= 3 and p not in _INDEX_STOPWORDS]
                if parts and all(
                    p in self.header_tokens or p in self.value_tokens for p in parts
                ):
                    return True
        return False

    def has_distinctive_entity_hit(self, terms: Sequence[str]) -> bool:
        """Returns True if query terms hit a specific cell value (name, code, note) rather than generic headers."""
        for term in terms:
            if term in _INDEX_STOPWORDS or (len(term) < 4 and term not in TRC_SHORT_DOMAIN_CODES):
                continue
            if term in self.value_tokens:
                return True
            if len(term) >= 5 and any(vt.startswith(term) for vt in self.value_tokens):
                return True
            if "_" in term:
                parts = [
                    p for p in term.split("_")
                    if (len(p) >= 4 or p in TRC_SHORT_DOMAIN_CODES) and p not in _INDEX_STOPWORDS
                ]
                if parts and any(p in self.value_tokens for p in parts):
                    return True
            skel = phonetic_name_skeleton(term)
            if len(skel) >= 4 and skel in self.phonetic_tokens:
                return True
        return False

    def candidate_row_indices(
        self,
        terms: Sequence[str],
        max_candidates: int = 120,
    ) -> list[int] | None:
        """Returns matching active-row indices via the inverted index, or None if a matched token was truncated."""
        scores: dict[int, int] = defaultdict(int)
        for term in terms:
            if term in self.truncated_tokens:
                return None
            hits = self.token_to_rows.get(term, ())
            for r_idx in hits:
                scores[r_idx] += 2
            if not hits and len(term) >= 5 and term not in _INDEX_STOPWORDS:
                for tok_k, post in self.token_to_rows.items():
                    if tok_k.startswith(term):
                        if tok_k in self.truncated_tokens:
                            return None
                        for r_idx in post:
                            scores[r_idx] += 1
            if not hits and "_" in term:
                for part in term.split("_"):
                    if len(part) >= 3 and part not in _INDEX_STOPWORDS:
                        if part in self.truncated_tokens:
                            return None
                        for r_idx in self.token_to_rows.get(part, ()):
                            scores[r_idx] += 1
        if not scores:
            return []
        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [idx for idx, _ in ordered[:max_candidates]]


def _extract_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2]


def build_workbook_search_index(
    wb: dict[str, Any],
    headers: Sequence[str],
    active_rows: Sequence[dict[str, str]],
) -> WorkbookSearchIndex:
    """Builds an immutable search index strictly from RBAC-filtered active rows."""
    mention_lower = str(wb.get("mentionKey", "")).strip().lower()
    title_lower = str(wb.get("workbookTitle", "")).strip().lower()
    tabs_lower = tuple(
        str(t).strip().lower() for t in (wb.get("tabNames") or ()) if str(t).strip()
    )
    title_tokens = frozenset(
        tok
        for tok in _extract_tokens(
            f"{mention_lower.replace('_', ' ')} {title_lower} {' '.join(tabs_lower)}"
        )
        if tok not in _INDEX_STOPWORDS
    )

    all_header_tokens: set[str] = set()
    for h in headers:
        all_header_tokens.update(_extract_tokens(h))

    token_rows: dict[str, list[int]] = defaultdict(list)
    truncated: set[str] = set()
    value_tokens: set[str] = set()
    phonetics: set[str] = set()
    for row_idx, row in enumerate(active_rows):
        row_seen: set[str] = set()
        for k, val in row.items():
            if k == "_Anon_Person_Id":
                continue
            raw = sanitize_cell_label(val, 160)
            if not raw:
                continue
            low = raw.lower()
            cell_tokens = list(_TOKEN_RE.findall(low))
            if "_" in low:
                cell_tokens.extend(
                    ident for ident in _IDENT_TOKEN_RE.findall(low) if "_" in ident
                )
            for tok in cell_tokens:
                if tok in _INDEX_STOPWORDS or tok in row_seen:
                    continue
                if len(tok) < 3 and not _ALNUM_CODE_RE.match(tok):
                    continue
                row_seen.add(tok)
                value_tokens.add(tok)
                postings = token_rows[tok]
                if len(postings) < _INDEX_MAX_POSTINGS:
                    postings.append(row_idx)
                else:
                    truncated.add(tok)
                if len(tok) >= 4 and "_" not in tok and not tok.isdigit():
                    skel = phonetic_name_skeleton(tok)
                    if len(skel) >= 4:
                        phonetics.add(skel)

    return WorkbookSearchIndex(
        mention_key_lower=mention_lower,
        title_lower=title_lower,
        tab_names_lower=tabs_lower,
        title_tokens=title_tokens,
        header_tokens=frozenset(all_header_tokens),
        value_tokens=frozenset(value_tokens),
        phonetic_tokens=frozenset(phonetics),
        token_to_rows=MappingProxyType({k: tuple(v) for k, v in token_rows.items()}),
        truncated_tokens=frozenset(truncated),
    )


def select_relevant_columns_for_query(
    headers: Sequence[str],
    query: str,
    *,
    core_headers: frozenset[str],
    priority_matched_headers: frozenset[str] = frozenset(),
    max_cols: int = 12,
) -> list[str]:
    """Prunes wide tables to matched-cell columns, core identifier columns, and query-matched headers within max_cols."""
    if len(headers) <= max_cols:
        return list(headers)

    cleaned_q = _MENTION_RE.sub("", (query or "")).strip().lower()
    expanded = set(
        tok.removeprefix("concept:")
        for tok in tokenize_with_concepts(cleaned_q)
        if "_" not in tok
    )
    raw_toks = set(_TOKEN_RE.findall(cleaned_q))
    raw_terms = raw_toks | {normalize_column_stem(t) for t in raw_toks} | expanded

    selected: list[str] = []
    seen: set[str] = set()

    def _add(col: str) -> bool:
        if col in seen or len(selected) >= max_cols:
            return False
        seen.add(col)
        selected.append(col)
        return True

    # 1. Always preserve columns whose selected row cells matched the query first
    for col in headers:
        if col in priority_matched_headers:
            _add(col)

    # 2. Add core identifier/date/sex columns up to max_cols
    for col in headers:
        if col in core_headers:
            _add(col)

    # 3. Add columns whose header tokens match query terms/stems/concepts
    for col in headers:
        if len(selected) >= max_cols:
            return selected
        if col in seen:
            continue
        col_toks = set(_TOKEN_RE.findall(col.lower()))
        col_stems = col_toks | {normalize_column_stem(t) for t in col_toks}
        if col_stems & raw_terms:
            _add(col)

    # 4. Backfill remaining slots with non-helper columns
    for col in headers:
        if len(selected) >= max_cols:
            break
        if col not in seen and "(helper_" not in col.lower():
            _add(col)
    return selected
