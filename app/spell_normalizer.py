"""Fast (<1 ms, 0-token) Damerau-Levenshtein domain spell-normalizer for HAMAKA queries, sheet titles, and filters."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import re

_MENTION_RE = re.compile(r"(?<![\w.])@[a-zA-Z0-9_-]+")
_WORD_TOKEN_RE = re.compile(r"\b[A-Za-z]{3,28}\b")

# Unambiguous 3-letter shorthand/typo fixes (never real English/Tagalog/TRC words)
_SHORT_TYPO_MAP: dict[str, str] = {
    "mny": "many",
    "hwo": "how",
    "cnt": "count",
    "tot": "total",
    "grp": "graph",
    "grf": "graph",
    "chr": "chart",
    "mal": "male",
    "fem": "female",
    "res": "residential",
    "resi": "residential",
    "mdx": "meddetox",
    "meds": "medicines",
    "pat": "patients",
    "cli": "clients",
}

# Canonical DOH-TRCLU, analytics, chart, dashboard, demographic, and Filipino/Ilocano vocabulary
_CANONICAL_VOCAB: tuple[str, ...] = (
    # Commands & visuals
    "dashboard", "dashboards", "chart", "charts", "graph", "graphs",
    "plot", "visualize", "visualization", "summary", "summarize",
    "breakdown", "report", "reports", "table", "compare", "comparison",
    "count", "total", "many", "much", "average", "median", "percentage",
    "percent", "trend", "trends", "histogram", "diagram",
    # Analytics & clinical concepts
    "demographics", "demographic", "occupancy", "forecast", "forecasts",
    "predict", "prediction", "projection", "anomaly", "anomalies",
    "outlier", "outliers", "duplicate", "duplicates", "reconcile",
    "reconciliation", "correlation", "dropout", "disengagement",
    "retention", "completion", "expiring", "expiration", "stockout",
    "stockouts", "inventory", "dispensing", "turnaround", "caseload",
    "attendance", "graduation", "admitted", "admission", "admissions",
    "discharged", "discharge", "enlistment", "empanelment", "referral",
    "referrals", "classification", "terminology", "terminologies",
    "pricelist", "certificate", "certificates", "requirements", "schedule",
    "satisfaction", "complaint", "complaints", "concern", "concerns",
    "continuum", "funnel", "extendee", "extendees", "withdrawal",
    # Entities & demographics
    "patient", "patients", "client", "clients", "resident", "residents",
    "male", "males", "female", "females", "gender", "province",
    "municipality", "barangay", "dormitory", "phase", "status",
    "service", "services", "religion", "education", "educational",
    "attainment", "civil", "month", "months", "monthly", "quarter",
    "quarterly", "annual", "yearly", "january", "february", "march",
    "april", "august", "september", "october", "november", "december",
    # Institutional databases & TRC terms
    "residential", "outpatient", "aftercare", "meddetox", "detoxification",
    "rehabilitation", "konsulta", "yakap", "subcart", "pharmacy",
    "navigation", "laboratory", "social", "decking", "monitoring",
    "activities", "pwuds", "indigent", "maifip", "philhealth", "tranche",
    "capitation", "charter", "manual", "ambulance", "counseling",
    "counselling", "psychological", "medical", "dental", "emergency",
    # Tagalog & Ilocano analytics terms
    "lalaki", "babae", "pasyente", "kliyente", "magkano", "bilangin",
    "kumpara", "kasarian", "lallaki", "babbai", "sagmamano",
)

# Valid English/Tagalog/Ilocano words & TRC acronyms that must NEVER be rewritten into another word
_PROTECTED_WORDS: frozenset[str] = frozenset(_CANONICAL_VOCAB) | frozenset(
    {
        # Common short English words near vocab targets (e.g. form/dorm, make/male, care/case, date/rate)
        "about", "above", "access", "active", "actual", "after", "again",
        "age", "ages", "agency", "agree", "alcohol", "all", "also", "amount",
        "and", "any", "are", "area", "around", "ask", "audit", "available",
        "back", "bar", "base", "based", "bed", "beds", "been", "before",
        "being", "below", "best", "between", "big", "bill", "billing", "birth",
        "board", "both", "brief", "build", "built", "burn", "but", "buy",
        "call", "came", "can", "care", "carry", "case", "cases", "cash",
        "category", "center", "check", "checkup", "chief", "city", "class",
        "clean", "clear", "clinic", "clinical", "close", "closed", "code",
        "column", "columns", "come", "comment", "common", "complete", "confirm",
        "connect", "connected", "contact", "core", "cost", "costs", "could",
        "court", "create", "created", "current", "custom", "daily", "data",
        "database", "databases", "date", "dates", "day", "days", "death",
        "define", "detail", "details", "detox", "did", "different", "direct",
        "discount", "doctor", "doctors", "does", "done", "dorm", "dorms",
        "down", "draw", "drug", "drugs", "during", "duty", "each", "earlier",
        "early", "edit", "email", "empty", "encode", "encoded", "encoding",
        "end", "enrolled", "entries", "entry", "error", "escape", "even",
        "every", "exact", "example", "except", "exclude", "excluding", "exit",
        "expected", "explain", "external", "extra", "face", "facility", "fact",
        "facts", "family", "fast", "fee", "fees", "few", "field", "fields",
        "file", "files", "filter", "final", "find", "first", "five", "fix",
        "floor", "folder", "follow", "for", "form", "formal", "forms",
        "formula", "four", "free", "from", "full", "fund", "funds", "further",
        "gap", "gaps", "general", "generate", "get", "give", "given", "global",
        "good", "group", "groups", "growth", "guide", "guideline", "guidelines",
        "had", "half", "hamaka", "amaka", "hard", "has", "have", "head",
        "health", "hello", "help", "helpful", "her", "here", "hers", "hey",
        "high", "highest", "him", "his", "hospital", "hour", "hours", "house",
        "how", "include", "included", "including", "income", "incomplete",
        "info", "information", "inpatient", "intake", "internal", "into",
        "issue", "issues", "item", "items", "its", "join", "july", "june",
        "junior", "just", "keep", "key", "keys", "kit", "know", "label",
        "last", "late", "latest", "law", "least", "leave", "legal", "length",
        "less", "level", "like", "line", "link", "links", "list", "live",
        "local", "location", "log", "logged", "long", "look", "lookup", "low",
        "lower", "lowest", "made", "mail", "main", "major", "make", "man",
        "manage", "managed", "manager", "managers", "mandate", "mark", "master",
        "match", "may", "mean", "meaning", "medicine", "medicines", "member",
        "memo", "men", "mental", "metric", "metrics", "middle", "mild", "min",
        "minimum", "minor", "miss", "missing", "mission", "mode", "model",
        "more", "morning", "most", "move", "multi", "multiple", "must", "name",
        "names", "nature", "need", "needed", "needs", "new", "newly", "next",
        "nine", "none", "non", "normal", "not", "note", "notes", "notice",
        "now", "number", "numbers", "nurse", "nurses", "nursing", "office",
        "officer", "official", "old", "older", "one", "ones", "online", "only",
        "open", "order", "origin", "other", "others", "our", "out", "outcome",
        "over", "overall", "overview", "own", "package", "page", "pages",
        "panel", "panels", "part", "past", "pay", "payment", "pending", "people",
        "per", "period", "periodic", "person", "personal", "personnel", "phone",
        "pick", "pie", "place", "plan", "please", "point", "policy", "policies",
        "poor", "prefix", "present", "price", "prices", "primary", "print",
        "prior", "private", "process", "profile", "program", "programs",
        "project", "prompt", "protocol", "provider", "public", "pull", "pure",
        "put", "query", "question", "quick", "range", "rank", "ranking", "rate",
        "rates", "rating", "ratings", "ratio", "raw", "read", "ready", "real",
        "reason", "recheck", "record", "records", "recovery", "reduce", "refer",
        "referred", "region", "register", "registered", "registry", "regular",
        "rehab", "related", "release", "released", "remarks", "remote", "remove",
        "render", "repeat", "reply", "request", "requests", "reset", "result",
        "results", "return", "review", "right", "risk", "role", "roles", "room",
        "row", "rows", "rule", "rules", "run", "safe", "same", "sample", "save",
        "saved", "scale", "score", "scores", "search", "second", "section",
        "sections", "see", "send", "senior", "sent", "separate", "session",
        "sessions", "set", "seven", "several", "severe", "sex", "share",
        "shared", "she", "sheet", "sheets", "shift", "shifts", "short", "should",
        "show", "side", "sign", "signed", "simple", "since", "single", "site",
        "six", "size", "slow", "small", "some", "sort", "source", "span",
        "special", "specific", "split", "spreadsheet", "staff", "stage",
        "standard", "start", "state", "statement", "stats", "stay", "step",
        "steps", "still", "stock", "stop", "store", "strict", "study", "style",
        "submit", "substance", "such", "sum", "support", "sure", "survey",
        "survival", "switch", "sync", "synced", "system", "tab", "tabs", "tag",
        "take", "tally", "target", "targets", "task", "team", "tell", "ten",
        "term", "terms", "test", "testing", "text", "than", "thank", "thanks",
        "that", "the", "their", "theirs", "them", "then", "there", "these",
        "they", "thing", "think", "third", "this", "those", "three", "through",
        "tier", "tiers", "time", "timeline", "title", "today", "together",
        "token", "tokens", "too", "tool", "tools", "top", "topic", "track",
        "train", "transfer", "transport", "treat", "treatment", "true", "try",
        "turn", "turned", "two", "type", "types", "under", "union", "unique",
        "unit", "units", "until", "update", "updated", "upload", "urgent",
        "usage", "use", "used", "user", "users", "using", "valid", "value",
        "values", "versus", "very", "view", "vision", "visit", "vital",
        "voluntary", "wait", "walk", "want", "was", "waste", "way", "week",
        "weekly", "weeks", "weight", "well", "were", "what", "when", "where",
        "which", "while", "who", "whole", "why", "will", "with", "within",
        "without", "woman", "women", "word", "words", "work", "workbook",
        "workbooks", "workflow", "working", "workplace", "worksheet", "would",
        "write", "wrong", "year", "years", "yes", "yet", "you", "your",
        # TRC acronyms & codes
        "abip", "acp", "arta", "bcos", "cart", "ccf", "csm", "ctc", "dagdf",
        "datrc", "dcf", "dcfs", "dde", "dfw", "doh", "fpe", "gss", "hims",
        "hrms", "icts", "ipa", "iso", "kmg", "mms", "moa", "msws", "nod",
        "ocoh", "ojt", "opcr", "opd", "pacd", "pcsu", "phu", "pin", "pwud",
        "rara", "rfm", "ris", "sflu", "sqd", "sud", "swo", "trc", "trclu",
        "trd", "uhc", "fad", "foi", "f1", "f2", "f3", "f4", "f5", "f6",
        "ytd", "yoy", "mom", "qoq", "rx", "mss",
        # Common Tagalog & Ilocano words
        "ang", "mga", "para", "naman", "lang", "yung", "iyan", "ito", "dito",
        "doon", "kasi", "pero", "kung", "kapag", "dahil", "kaya", "wala",
        "meron", "may", "mayroon", "ilan", "ilang", "ano", "sino", "saan",
        "kailan", "bakit", "paano", "lahat", "bawat", "buwan", "taon", "araw",
        "ngayon", "ngayong", "nitong", "nakaraang", "bayad", "presyo", "edad",
        "bilang", "gawan", "gumawa", "ipakita", "mali", "tama", "hindi", "oo",
        "salamat", "kumusta", "kamusta", "mano", "manu", "daytoy", "ditoy", "idiay", "ijay",
        "madi", "husto", "biddut", "tawen", "bulan", "insungbat", "kahapon", "linggo",
        "asino", "sinno", "anya", "ania", "sadino", "kaano", "apay", "kasano", "tatta",
        "babai", "nagan", "pasiente", "kliente", "napalabas", "lipatam", "agpamarang",
        "dagiti", "aldaw", "kalman", "napan", "taga", "lalaking", "babaeng",
        "kulang", "ubos", "paubos", "malapit", "ibuod", "ilista",
    }
)


def damerau_levenshtein(a: str, b: str, *, max_dist: int = 2) -> int:
    """Computes bounded optimal string alignment (Damerau-Levenshtein) distance with fast early exit."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1

    prev_prev: list[int] | None = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            val = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
            if (
                prev_prev is not None
                and i > 1
                and j > 1
                and ca == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                trans = prev_prev[j - 2] + 1
                if trans < val:
                    val = trans
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev_prev = prev
        prev = curr
    return prev[lb]


def _is_pure_adjacent_transposition(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    diffs = [i for i in range(len(a)) if a[i] != b[i]]
    return (
        len(diffs) == 2
        and diffs[1] == diffs[0] + 1
        and a[diffs[0]] == b[diffs[1]]
        and a[diffs[1]] == b[diffs[0]]
    )


@lru_cache(maxsize=2048)
def correct_domain_token(token: str) -> str:
    """Corrects an unrecognized typo token against the canonical domain vocabulary without mangling valid words."""
    low = (token or "").strip().lower()
    if len(low) < 3 or low in _PROTECTED_WORDS:
        return token
    if low in _SHORT_TYPO_MAP:
        return _SHORT_TYPO_MAP[low]
    if len(low) < 4:
        return token

    # Strict length-scaled edit budget to guarantee zero false positives on surnames/normal words
    max_dist = 1 if len(low) <= 6 else 2
    best_word: str | None = None
    best_dist = max_dist + 1
    tied = False

    for candidate in _CANONICAL_VOCAB:
        if abs(len(low) - len(candidate)) > max_dist:
            continue
        # For short words (4-5 chars), require same starting letter OR pure adjacent transposition
        if len(low) <= 5 and low[0] != candidate[0]:
            if not _is_pure_adjacent_transposition(low, candidate):
                continue
        # For edit distance 2 on 7-8 char words, require matching first letter
        d = damerau_levenshtein(low, candidate, max_dist=max_dist)
        if d > max_dist:
            continue
        if d == 2 and (len(low) < 7 or low[0] != candidate[0]):
            continue
        if d < best_dist:
            best_dist = d
            best_word = candidate
            tied = False
        elif d == best_dist:
            tied = True

    if best_word is None or tied:
        return token
    return best_word


def normalize_domain_spelling(query: str) -> str:
    """Fixes domain/command/analytics typos in a user query while preserving @Mentions, proper nouns, and numbers."""
    text = (query or "").strip()
    if not text:
        return ""

    placeholders: dict[str, str] = {}

    def _hold(match: re.Match[str]) -> str:
        key = f"__HOLD{len(placeholders)}__"
        placeholders[key] = match.group(0)
        return key

    protected = _MENTION_RE.sub(_hold, text)

    def _fix_word(match: re.Match[str]) -> str:
        word = match.group(0)
        # Skip ALL-CAPS acronyms (e.g. RARA, OPCR, MAIFIP, DFW)
        if word.isupper() and len(word) <= 6:
            return word
        # Skip mid-sentence TitleCase proper names (e.g. "Santos", "Picar") unless exact match to a DB/month/domain typo
        is_mid_proper = match.start() > 0 and word[0].isupper() and word[1:].islower()
        corrected = correct_domain_token(word)
        if corrected == word:
            return word
        if is_mid_proper and corrected not in {
            "residential", "outpatient", "aftercare", "meddetox", "konsulta",
            "yakap", "subcart", "pharmacy", "navigation", "laboratory",
            "social", "decking", "pwuds", "maifip", "philhealth",
            "january", "february", "march", "april", "august",
            "september", "october", "november", "december",
            "dashboard", "demographics",
        }:
            return word
        return corrected

    fixed = _WORD_TOKEN_RE.sub(_fix_word, protected)
    for key, original in placeholders.items():
        fixed = fixed.replace(key, original)
    return fixed


def fuzzy_token_matches_any(
    token: str,
    candidates: Sequence[str],
    *,
    min_len: int = 4,
) -> bool:
    """Returns True if `token` matches any candidate exactly or within safe Damerau-Levenshtein distance."""
    t = (token or "").strip().lower()
    if not t:
        return False
    for cand in candidates:
        c = (cand or "").strip().lower()
        if not c:
            continue
        if t == c:
            return True
        if len(t) >= min_len and len(c) >= min_len:
            budget = 1 if min(len(t), len(c)) <= 6 else 2
            if t[0] == c[0] or _is_pure_adjacent_transposition(t, c):
                if damerau_levenshtein(t, c, max_dist=budget) <= budget:
                    return True
    return False
