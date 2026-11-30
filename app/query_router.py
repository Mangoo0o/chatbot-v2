"""Query intent classification and RBAC-safe in-memory workbook search index for selective scanning."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any

from app.ml_types import sanitize_cell_label
from app.semantic_rag import phonetic_name_skeleton, tokenize_with_concepts
from app.spell_normalizer import normalize_domain_spelling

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
    r"each\s+(?:service|column)|per\s+service)\b",
    re.IGNORECASE,
)
_FORECAST_INTENT_RE = re.compile(
    r"\b(?:forecast|forecasts|predict|prediction|projected|projection|trend|trends|"
    r"graduat(?:ion|ions|ing|e|es)|extendees?|bed(?:\s+openings?)?|stock[\s-]*out|stockouts?|"
    r"expir(?:ing|ed|ation)|waste|fefo|burn\s+rate|reorder|rop|next\s+(?:month|quarter|year|\d+\s+days?)|"
    r"about\s+to\s+(?:go\s+bad|expire)|going\s+bad|almost\s+(?:expired|out|empty|done)|"
    r"running\s+(?:out|low)|nearing\s+6\s+months?|turning\s+6\s+months?|ready\s+to\s+graduate)\b",
    re.IGNORECASE,
)
_RISK_INTENT_RE = re.compile(
    r"\b(?:risk|at[\s-]risk|dropout|drop[\s-]out|disengag(?:ed|ement)|retention|"
    r"survival|kaplan|inactive|abscond|early[\s-]warning|watchlist|"
    r"hasn'?t\s+been\s+seen|haven'?t\s+been\s+seen|stopped\s+coming|not\s+showing\s+up|"
    r"missing\s+follow[\s-]*ups?|lost\s+to\s+follow[\s-]*up)\b",
    re.IGNORECASE,
)
_ANOMALY_INTENT_RE = re.compile(
    r"\b(?:anomal(?:y|ies)|outlier|outliers|discrepanc(?:y|ies)|audit|kmg|"
    r"chronolog(?:y|ical)|duplicate|duplicates|spelling\s+variant|shift\s+(?:gap|encoding)|"
    r"concern|concerns|sentiment|complaint|complaints|data\s+quality|"
    r"didn'?t\s+get\s+encoded|not\s+encoded|unreconciled)\b",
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
    r"everyone\s+got\s+(?:their\s+)?social\s+class)\b",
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
_SEX_CROSSTAB_INTENT_RE = re.compile(
    r"\b(?:separate\b.*(?:male|female|sex|gender)|(?:by|per)\s+(?:sex|gender)|"
    r"sex\s+(?:breakdown|split)|gender\s+(?:breakdown|split)|all\s+(?:the\s+)?services|"
    r"did\s+not\s+receive|province.*sex|age.*sex|location.*sex|phase.*sex)\b",
    re.IGNORECASE,
)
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
    r"how\s+much|how\s+many|what\s+is\s+the\s+(?:fee|price|cost|total|count|meaning|target)|"
    r"what\s+does\s+.{2,40}\s+mean|who\s+(?:is|has|created|made|built)|find\b|lookup\b|count\b)\b",
    re.IGNORECASE,
)

# Tagalog / Taglish / Ilocano phrase -> English analytics/clinical bridge (preserves @Mentions & numbers)
_BILINGUAL_PHRASE_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:ilang|ilan\s+ang|ilan\s+lahat|ilan|mano\s+ti|mano\s+nga|mano)\b", re.IGNORECASE), "how many"),
    (re.compile(r"\b(?:magkano\s+ang|magkano|sagmamano)\b", re.IGNORECASE), "how much fee"),
    (re.compile(r"\b(?:bayad|presyo)\b", re.IGNORECASE), "fee"),
    (re.compile(r"\b(?:lalaki|lalaking|lalake|lallaki)\b", re.IGNORECASE), "male"),
    (re.compile(r"\b(?:babae|babaeng|babbai)\b", re.IGNORECASE), "female"),
    (re.compile(r"\b(?:pasyente|pasiente)\b", re.IGNORECASE), "patients"),
    (re.compile(r"\b(?:kliyente|kliente)\b", re.IGNORECASE), "clients"),
    (re.compile(r"\b(?:pa[\s-]*dashboard)\b", re.IGNORECASE), "make a dashboard"),
    (re.compile(r"\b(?:pa[\s-]*summary|ibuod)\b", re.IGNORECASE), "summarize"),
    (re.compile(r"\b(?:pa[\s-]*chart|gawan\s+mo\s+ng\s+(?:tsart|grap|grapo|graph|chart)|gumawa\s+ng\s+(?:tsart|grap|grapo|graph|chart)|ipakita\s+ang\s+(?:tsart|grap|grapo|graph|chart))\b", re.IGNORECASE), "make a chart"),
    (re.compile(r"\b(?:pa[\s-]*compare|kumpara|ikompara|ikukumpara)\b", re.IGNORECASE), "compare"),
    (re.compile(r"\b(?:pa[\s-]*list|ilista)\b", re.IGNORECASE), "list"),
    (re.compile(r"\b(?:asino\s+dagiti|sinu[\s-]*sino)\b", re.IGNORECASE), "who are"),
    (re.compile(r"\b(?:taga[\s-]*saan|saan\s+galing|taga[\s-]*ano)\b", re.IGNORECASE), "province"),
    (re.compile(r"\b(?:kailan\s+(?:ga-?graduate|magtatapos))\b", re.IGNORECASE), "graduation forecast"),
    (re.compile(r"\b(?:ilang\s+araw\s+na|gaano\s+katagal)\b", re.IGNORECASE), "dorm stay duration"),
    (re.compile(r"\b(?:malapit\s+(?:nang\s+)?mag[\s-]*expire)\b", re.IGNORECASE), "expiring soon"),
    (re.compile(r"\b(?:ubos\s+na|paubos\s+na)\b", re.IGNORECASE), "low stock"),
    (re.compile(r"\b(?:kulang|wala\s+pang)\b", re.IGNORECASE), "missing"),
    (re.compile(r"\b(?:tsart|grap|grapo)\b", re.IGNORECASE), "chart"),
    (re.compile(r"\b(?:ngayong\s+araw|ita\s+nga\s+aldaw)\b", re.IGNORECASE), "today"),
    (re.compile(r"\b(?:kahapon|idi\s+kalman)\b", re.IGNORECASE), "yesterday"),
    (re.compile(r"\b(?:ngayong\s+linggo)\b", re.IGNORECASE), "this week"),
    (re.compile(r"\b(?:nakaraang\s+linggo)\b", re.IGNORECASE), "last week"),
    (re.compile(r"\b(?:ngayong\s+buwan|nitong\s+buwan|ita\s+a\s+bulan)\b", re.IGNORECASE), "this month"),
    (re.compile(r"\b(?:nakaraang\s+buwan|napan\s+a\s+bulan)\b", re.IGNORECASE), "last month"),
    (re.compile(r"\b(?:ngayong\s+taon|nitong\s+taon)\b", re.IGNORECASE), "this year"),
    (re.compile(r"\b(?:nakaraang\s+taon)\b", re.IGNORECASE), "last year"),
    (re.compile(r"\b(?:bilangin|bilang\s+ng|kabuuang\s+bilang|kabuuan)\b", re.IGNORECASE), "total count"),
    (re.compile(r"\b(?:edad|tawen)\b", re.IGNORECASE), "age"),
    (re.compile(r"\b(?:kasarian)\b", re.IGNORECASE), "sex"),
    (re.compile(r"\b(?:buwan|bulan)\b", re.IGNORECASE), "month"),
    (re.compile(r"\b(?:taon|tawen)\b", re.IGNORECASE), "year"),
    (re.compile(r"\b(?:sa|iti)\s+(?=@|__MENTION_)", re.IGNORECASE), "in "),
)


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
        raw_q = normalize_bilingual_query(query or "")
        fallback_query = normalize_bilingual_query(fallback_query or "")
        if not raw_q:
            return cls(
                wants_full_summary=True,
                wants_db_specific=True,
                wants_sex_crosstab=True,
                wants_raw_rows=True,
            )

        combined = f"{raw_q} {fallback_query}".strip() if fallback_query else raw_q
        cleaned = _MENTION_RE.sub("", raw_q).strip()
        cleaned_combined = _MENTION_RE.sub("", combined).strip()
        # Preserve mention tokens as space-separated text for DB-specific matching (e.g., @Form_2_Yakap -> yakap)
        combined_with_mentions = combined.replace("@", " ").replace("_", " ")

        full_summary = bool(_FULL_SUMMARY_RE.search(cleaned))
        forecast = bool(_FORECAST_INTENT_RE.search(cleaned_combined))
        risk = bool(_RISK_INTENT_RE.search(cleaned_combined))
        anomalies = bool(_ANOMALY_INTENT_RE.search(cleaned_combined))
        correlations = bool(_CORRELATION_INTENT_RE.search(cleaned_combined))
        cross_wb = bool(_CROSS_WB_INTENT_RE.search(cleaned_combined))
        terminology = bool(_TERMINOLOGY_INTENT_RE.search(cleaned))
        db_specific = full_summary or terminology or bool(
            _DB_SPECIFIC_INTENT_RE.search(cleaned_combined)
            or (
                _DB_SPECIFIC_INTENT_RE.search(combined_with_mentions)
                and bool(re.search(r"\b(?:status|statuses|disposition|package|tier|backlog|enlist|csm|sqd)\b", cleaned_combined, re.IGNORECASE))
            )
        )
        dossiers = full_summary or bool(_DOSSIER_INTENT_RE.search(cleaned_combined))
        rankings = full_summary or bool(_RANKING_INTENT_RE.search(cleaned_combined))
        sex_crosstab = full_summary or (
            not is_chart and bool(_SEX_CROSSTAB_INTENT_RE.search(cleaned_combined))
        )

        explicit_lookup = bool(_RAW_ROW_LOOKUP_RE.search(cleaned))
        pure_agg = bool(_PURE_AGGREGATE_RE.search(cleaned)) and not explicit_lookup
        raw_rows = explicit_lookup or (has_entity_hit and not pure_agg and not is_chart)

        raw_terms = [
            t
            for t in _NON_ALNUM_RE.split(cleaned_combined.lower())
            if len(t) >= 3 and t not in _COLUMN_QUERY_STOPWORDS
        ]
        stemmed: list[str] = []
        for tok in raw_terms:
            stemmed.append(tok)
            st = normalize_column_stem(tok)
            if st != tok and len(st) >= 3:
                stemmed.append(st)
        terms = tuple(dict.fromkeys(stemmed))[:24]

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
    cleaned = _MENTION_RE.sub("", normalize_bilingual_query(prompt or "")).strip()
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
