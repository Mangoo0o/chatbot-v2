"""Hybrid Semantic Vector RAG Engine for DOH-TRCLU Reference Manuals and RBAC-Filtered Google Sheets.

Combines:
1. Dense neural embeddings via google-genai (`gemini-embedding-001`) with LRU caching.
2. L2-normalized TF-IDF word unigram, bigram, and DOH-TRCLU domain concept vector cosine similarity.
3. Character 3-gram subword cosine similarity for typo-tolerant client name & clinical row retrieval.
"""

from __future__ import annotations

from collections import Counter
import logging
import math
import re
import threading
from typing import Any, Sequence

from app.config import settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "from", "with", "what", "who", "how", "many",
        "much", "show", "list", "all", "are", "was", "were", "will", "can",
        "you", "this", "that", "have", "has", "had", "does", "there", "their",
        "they", "please", "give", "tell", "about", "whats", "explain", "define",
        "into", "onto", "under", "over", "when", "where", "which", "why",
        "record", "records", "row", "rows", "sheet", "sheets", "find",
        "ang", "mga", "para", "sa", "ng", "na", "o", "at", "ay", "ko", "mo",
    }
)

# DOH-TRCLU Clinical, Operational, Tagalog & Ilocano Concept Synonym Graph
_CONCEPT_SYNONYM_GROUPS: tuple[tuple[frozenset[str], tuple[str, ...]], ...] = (
    (
        frozenset(
            {
                "dorm", "dormitory", "sleeping", "quarters", "bunk", "bed",
                "bedding", "curfew", "house", "rules", "violate", "violates",
                "violation", "breaks", "broke", "disciplinary", "contraband",
                "tulugan", "kwarto", "visitation", "resident", "residents",
            }
        ),
        ("dormitory", "management", "procedure", "residential", "house", "rules"),
    ),
    (
        frozenset(
            {
                "buy", "buying", "bumili", "bili", "purchase", "purchasing",
                "equipment", "gamit", "supplies", "supply", "bid", "bidding",
                "supplier", "suppliers", "vendor", "bac", "philgeps", "9184",
                "canvass", "quotation", "procure", "procurement",
            }
        ),
        ("procurement", "control", "procedure", "purchase", "request", "9184", "bidding"),
    ),
    (
        frozenset(
            {
                "ambulance", "ambulansya", "hatid", "magpahatid", "sundo",
                "conduction", "transport", "vehicle", "15km",
            }
        ),
        ("ambulance", "conduction", "pricelist", "fee", "transport", "800"),
    ),
    (
        frozenset(
            {
                "bayad", "magkano", "presyo", "halaga", "price", "prices",
                "pricelist", "fee", "fees", "cost", "costs",
                "payment", "charge", "charges",
            }
        ),
        ("pricelist", "fee", "fees", "price", "cost", "updated"),
    ),
    (
        frozenset(
            {
                "spiritual", "religious", "pastoral", "guidance", "moral",
                "faith", "prayer", "church", "bible", "fellowship", "iro",
                "chaplain", "worship",
            }
        ),
        ("spiritual", "religious", "moral", "counseling", "enhancement", "recovery"),
    ),
    (
        frozenset(
            {
                "detox", "detoxification", "withdrawal", "overdose",
                "intoxication", "acute", "baptismal",
            }
        ),
        ("detoxification", "medical", "admission", "charter"),
    ),
    (
        frozenset(
            {
                "relapse", "dropout", "abscond", "awol", "finish", "graduate",
                "graduation", "complete", "completed", "completion", "extendee",
                "extendees", "carryover",
            }
        ),
        ("completion", "rate", "opcr", "treatment", "datrc", "85"),
    ),
    (
        frozenset(
            {
                "complaint", "reklamo", "feedback", "survey", "satisfaction",
                "courteous", "palakasan", "arta", "csm", "sqd", "likert",
            }
        ),
        ("csm", "client", "satisfaction", "sqd", "arta", "2023"),
    ),
    (
        frozenset(
            {
                "census", "shift", "wednesday", "cutoff", "encoding", "encode",
                "dcf", "dcfs", "dagdf", "hims", "discrepancy", "kmg",
            }
        ),
        ("daily", "census", "form", "dcf", "data", "analytics", "kmg", "guideline"),
    ),
    (
        frozenset(
            {
                "food", "meal", "meals", "kitchen", "menu", "diet", "dietary",
                "nutrition", "pagkain", "canteen",
            }
        ),
        ("dietary", "control", "nutrition", "assessment"),
    ),
    (
        frozenset(
            {
                "leave", "vacation", "sick", "hrms", "personnel", "employee",
                "appointment", "vacant", "csc",
            }
        ),
        ("leave", "administration", "human", "resource", "management", "hrms"),
    ),
    (
        frozenset(
            {
                "livelihood", "vocational", "tesda", "skills", "job",
                "employment", "reintegration", "aftercare",
            }
        ),
        ("aftercare", "livelihood", "vocational", "reintegration", "outpatient"),
    ),
    (
        frozenset(
            {
                "subcart", "subchart", "konsulta", "yakap", "ccf", "decking", "pcsu",
                "bcos", "msws", "fpe", "nod", "ojt", "dfw", "phu", "meddetox",
                "form1", "form2", "form3", "form4", "form5", "form6",
                "database", "databases", "navigation", "pharmacy",
            }
        ),
        (
            "daily", "census", "institutional", "databases", "directory",
            "workflow", "access", "request", "protocol",
        ),
    ),
)

_EMBED_LOCK = threading.Lock()
_DENSE_EMBED_CACHE: dict[str, tuple[float, ...]] = {}
_CORPUS_INDEX_LOCK = threading.Lock()
_CORPUS_IDF_CACHE: tuple[int, dict[str, float], tuple[dict[str, float], ...]] | None = None


def clear_semantic_caches() -> None:
    """Clears cached dense and sparse vector indexes (used in tests)."""
    global _CORPUS_IDF_CACHE
    with _EMBED_LOCK:
        _DENSE_EMBED_CACHE.clear()
    with _CORPUS_INDEX_LOCK:
        _CORPUS_IDF_CACHE = None


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Computes cosine similarity between two dense float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


def sparse_cosine_similarity(
    vec_a: dict[str, float],
    vec_b: dict[str, float],
) -> float:
    """Computes cosine similarity between two L2-normalized sparse feature dicts."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())


def tokenize_with_concepts(text: str) -> list[str]:
    """Tokenizes text into normalized words plus expanded DOH-TRCLU semantic concept tags."""
    lowered = _NON_ALNUM_SPACE_RE.sub(" ", (text or "").lower())
    raw_tokens = [
        t for t in _TOKEN_RE.findall(lowered) if t not in _STOPWORDS
    ]
    if not raw_tokens:
        return []

    token_set = set(raw_tokens)
    expanded = list(raw_tokens)

    # Add word bigrams for phrase preservation
    for idx in range(len(raw_tokens) - 1):
        expanded.append(f"{raw_tokens[idx]}_{raw_tokens[idx + 1]}")

    # Expand domain concept groups when any trigger token matches
    for triggers, concepts in _CONCEPT_SYNONYM_GROUPS:
        overlap = token_set & triggers
        if overlap:
            weight = min(2, len(overlap))
            for concept in concepts:
                for _ in range(weight):
                    expanded.append(f"concept:{concept}")
                if concept not in token_set:
                    expanded.append(concept)

    return expanded


def has_semantic_domain_intent(query: str) -> bool:
    """Returns True if the query maps to any DOH-TRCLU clinical or operational concept group."""
    lowered = _NON_ALNUM_SPACE_RE.sub(" ", (query or "").lower())
    token_set = set(_TOKEN_RE.findall(lowered))
    if not token_set:
        return False
    return any(bool(token_set & triggers) for triggers, _ in _CONCEPT_SYNONYM_GROUPS)


def _l2_normalize_sparse(counts: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm <= 1e-12:
        return {}
    return {k: v / norm for k, v in counts.items()}


def char_trigram_vector(text: str) -> dict[str, float]:
    """Builds an L2-normalized character 3-gram vector for typo-tolerant matching."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
    if not cleaned:
        return {}
    padded = f"  {cleaned}  "
    grams = Counter(padded[i : i + 3] for i in range(len(padded) - 2))
    return _l2_normalize_sparse({k: float(v) for k, v in grams.items()})


def char_trigram_similarity(text_a: str, text_b: str) -> float:
    """Returns character 3-gram cosine similarity in [0.0, 1.0]."""
    return sparse_cosine_similarity(
        char_trigram_vector(text_a),
        char_trigram_vector(text_b),
    )


def _get_genai_client() -> Any | None:
    api_key = settings.gemini_api_key
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    try:
        from google import genai

        return genai.Client(api_key=api_key)
    except Exception as exc:
        logger.debug("Gemini embedding client unavailable: %s", exc)
        return None


def get_query_dense_embedding(text: str) -> tuple[float, ...]:
    """Fetches and caches a dense embedding vector via google-genai (`gemini-embedding-001`)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ()
    cache_key = cleaned[:512].lower()
    with _EMBED_LOCK:
        cached = _DENSE_EMBED_CACHE.get(cache_key)
        if cached is not None:
            return cached

    client = _get_genai_client()
    if client is None:
        return ()

    try:
        resp = client.models.embed_content(
            model="gemini-embedding-001",
            contents=cleaned[:512],
        )
        embeddings = getattr(resp, "embeddings", None) or []
        if embeddings:
            vals = tuple(float(v) for v in (getattr(embeddings[0], "values", None) or ()))
            if vals:
                with _EMBED_LOCK:
                    if len(_DENSE_EMBED_CACHE) >= 256:
                        _DENSE_EMBED_CACHE.clear()
                    _DENSE_EMBED_CACHE[cache_key] = vals
                return vals
    except Exception as exc:
        logger.debug("Dense embedding fallback to local vector index: %s", exc)
    return ()


def _ensure_corpus_vector_index(
    corpus: Sequence[Any],
) -> tuple[dict[str, float], tuple[dict[str, float], ...]]:
    """Builds and memoizes the TF-IDF + Concept Sparse Vector matrix for reference_corpus.json."""
    global _CORPUS_IDF_CACHE
    corpus_len = len(corpus)
    with _CORPUS_INDEX_LOCK:
        if _CORPUS_IDF_CACHE is not None and _CORPUS_IDF_CACHE[0] == corpus_len:
            return _CORPUS_IDF_CACHE[1], _CORPUS_IDF_CACHE[2]

        doc_token_counters: list[Counter[str]] = []
        df_counts: Counter[str] = Counter()

        for sec in corpus:
            # Upweight title and keywords relative to body content
            weighted_text = (
                f"{sec.title} {sec.title} {sec.title} "
                f"{sec.keywords} {sec.keywords} "
                f"{sec.content}"
            )
            tokens = tokenize_with_concepts(weighted_text)
            counts = Counter(tokens)
            doc_token_counters.append(counts)
            for unique_tok in counts:
                df_counts[unique_tok] += 1

        n_docs = max(1, corpus_len)
        idf: dict[str, float] = {
            tok: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for tok, df in df_counts.items()
        }

        doc_vectors: list[dict[str, float]] = []
        for counts in doc_token_counters:
            tfidf = {
                tok: (1.0 + math.log(tf)) * idf.get(tok, 1.0)
                for tok, tf in counts.items()
                if tf > 0
            }
            doc_vectors.append(_l2_normalize_sparse(tfidf))

        vec_tuple = tuple(doc_vectors)
        _CORPUS_IDF_CACHE = (corpus_len, idf, vec_tuple)
        return idf, vec_tuple


def rank_corpus_sections_semantically(
    query: str,
    corpus: Sequence[Any],
    lexical_scores: Sequence[int],
    min_combined_score: float = 8.0,
) -> list[tuple[float, int, Any]]:
    """Ranks DOH-TRCLU reference sections using Hybrid Vector Cosine Similarity + Lexical BM25/Exact Fusion."""
    if not corpus:
        return []

    query_tokens = tokenize_with_concepts(query)
    if not query_tokens:
        return []

    idf, doc_vectors = _ensure_corpus_vector_index(corpus)
    q_counts = Counter(query_tokens)
    q_tfidf = _l2_normalize_sparse(
        {
            tok: (1.0 + math.log(tf)) * idf.get(tok, 1.25)
            for tok, tf in q_counts.items()
            if tf > 0
        }
    )
    q_trigram = char_trigram_vector(query)
    concept_terms = tuple(
        tok.removeprefix("concept:")
        for tok in q_counts
        if tok.startswith("concept:")
    )

    results: list[tuple[float, int, Any]] = []
    for idx, sec in enumerate(corpus):
        lex_score = float(lexical_scores[idx]) if idx < len(lexical_scores) else 0.0
        sem_sim = sparse_cosine_similarity(q_tfidf, doc_vectors[idx])
        title_l = sec.title.lower()
        kw_l = sec.keywords.lower()
        title_trigram_sim = sparse_cosine_similarity(
            q_trigram,
            char_trigram_vector(f"{sec.title} {sec.keywords}"),
        )
        concept_boost = 0.0
        for c_term in concept_terms:
            if c_term in title_l:
                concept_boost += 14.0
            elif c_term in kw_l:
                concept_boost += 7.0

        # Scale semantic cosine similarity [0..1] onto the lexical score scale (~0..60)
        combined = lex_score + concept_boost + (sem_sim * 42.0) + (title_trigram_sim * 14.0)
        if combined >= min_combined_score:
            results.append((combined, idx, sec))

    results.sort(key=lambda item: (-item[0], item[1]))
    return results


def score_sheet_row_semantically(
    row: dict[str, str],
    query_terms: Sequence[str],
    expanded_query_tokens: frozenset[str],
    query_term_trigrams: Sequence[tuple[str, dict[str, float]]],
) -> float:
    """Computes hybrid lexical + concept + typo-tolerant character trigram similarity for a sheet row."""
    non_empty_vals = [
        str(v).strip() for v in row.values() if str(v).strip()
    ]
    if not non_empty_vals:
        return 0.0

    haystack = " ".join(non_empty_vals).lower()
    score = 0.0

    # 1. Exact substring match
    for term in query_terms:
        if term in haystack:
            score += 2.0

    # 2. Concept expansion overlap (e.g. "religious pastoral guidance" -> "spiritual", "moral", "counseling")
    if expanded_query_tokens:
        row_tokens = set(_TOKEN_RE.findall(haystack))
        concept_hits = len(row_tokens & expanded_query_tokens)
        if concept_hits:
            score += concept_hits * 1.25

    # 3. Typo-tolerant character 3-gram cosine similarity on individual cell values / names
    if query_term_trigrams:
        cell_words = [
            w for w in _TOKEN_RE.findall(haystack) if len(w) >= 4
        ]
        for q_term, q_vec in query_term_trigrams:
            if q_term in haystack:
                continue
            best_sim = 0.0
            for word in cell_words:
                if abs(len(word) - len(q_term)) > 3:
                    continue
                sim = sparse_cosine_similarity(q_vec, char_trigram_vector(word))
                if sim > best_sim:
                    best_sim = sim
            if best_sim >= 0.52:
                score += best_sim * 2.2

    return score
