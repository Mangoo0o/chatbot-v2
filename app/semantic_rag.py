"""Hybrid Semantic Vector RAG Engine for DOH-TRCLU Reference Manuals and RBAC-Filtered Google Sheets.

Combines:
1. Okapi BM25F field-weighted lexical & concept scoring (`k1=1.5, b=0.75`) across title, keywords, and body.
2. Dense neural embeddings via google-genai (`gemini-embedding-001`) with batch indexing and OrderedDict LRU caching.
3. L2-normalized TF-IDF word unigram, bigram, and DOH-TRCLU domain concept vector cosine similarity.
4. Character 3-gram subword cosine + clinical phonetic skeleton similarity for typo-tolerant entity resolution.
5. Reciprocal Rank Fusion (RRF) combining sparse, dense, and subword rankings.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import functools
import hashlib
import logging
import math
import os
import re
import threading
import time
from typing import Any

import httpx
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session

from app.config import settings
from app.ollama_provider import build_ollama_headers
from app.embedding_cache_store import (
    load_persisted_embeddings,
    load_persisted_embeddings_by_keys,
    make_embedding_cache_key,
    persist_embeddings_batch,
)
from app.ml_types import CorpusSectionLike, TSection

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")
_COMMA_SPLIT_RE = re.compile(r"\s*,\s*")
_REPEAT_CHAR_RE = re.compile(r"(.)\1+")

_BM25_K1 = 1.5
_BM25_B = 0.75
_RRF_K = 60.0
_MAX_EMBED_CACHE_SIZE = 512

_STOPWORDS: frozenset[str] = frozenset(
    {
        "is", "in", "on", "of", "to", "it", "or", "at", "by", "as", "an",
        "be", "do", "if", "so", "up", "no", "my", "we", "us", "he", "me",
        "the", "and", "for", "from", "with", "what", "who", "how", "many",
        "much", "show", "list", "all", "are", "was", "were", "will", "can",
        "you", "this", "that", "have", "has", "had", "does", "there", "their",
        "they", "please", "give", "tell", "about", "whats", "explain", "define",
        "into", "onto", "under", "over", "when", "where", "which", "why",
        "record", "records", "row", "rows", "sheet", "sheets", "find",
        "ang", "mga", "para", "sa", "ng", "na", "ni", "kay", "po", "ba",
        "pa", "o", "at", "ay", "ko", "mo", "ito", "mula",
    }
)

_SUFFIX_TOKENS: frozenset[str] = frozenset({"jr", "sr", "ii", "iii", "iv"})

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
                "bayad", "presyo", "halaga", "price", "prices",
                "pricelist", "fee", "fees", "cost", "costs",
                "payment", "charge", "charges", "magkano",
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
                "extendees", "carryover", "disengage", "disengaged", "risk",
            }
        ),
        ("completion", "rate", "opcr", "treatment", "datrc", "85"),
    ),
    (
        frozenset(
            {
                "complaint", "reklamo", "feedback", "survey", "satisfaction",
                "courteous", "palakasan", "arta", "csm", "sqd", "likert",
                "cc1", "cc2", "cc3", "usefulness", "helpfulness", "visibility",
            }
        ),
        ("csm", "client", "satisfaction", "sqd", "arta", "2023", "cc1", "cc2", "cc3"),
    ),
    (
        frozenset(
            {
                "rara", "discharged", "turnover", "occupancy",
                "capacity", "106", "kama", "bed", "beds", "sud", "psychometrician",
            }
        ),
        (
            "terminologies", "discharged", "rara", "occupancy", "rate",
            "authorized", "bed", "capacity", "106",
        ),
    ),
    (
        frozenset(
            {
                "disposition", "intra", "inter", "tranche", "capitation", "680",
                "empanelment", "enlistment", "moa", "remote", "indigent",
            }
        ),
        (
            "terminologies", "pcsu", "yakap", "tranche", "680", "enlistment",
            "disposition", "referral", "remote", "collection", "moa", "indigent",
        ),
    ),
    (
        frozenset(
            {
                "census", "shift", "wednesday", "cutoff", "encoding", "encode",
                "dcf", "dcfs", "dagdf", "hims", "discrepancy", "kmg", "anomaly",
                "outlier",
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
                "database", "databases", "navigation", "pharmacy", "reconcile",
                "reconciliation", "funnel",
            }
        ),
        (
            "daily", "census", "institutional", "databases", "directory",
            "workflow", "access", "request", "protocol",
        ),
    ),
    (
        frozenset(
            {
                "interconnect", "interconnected", "interconnection", "interconnections",
                "relational", "foreign", "prefix", "prefixes", "registry", "cabinet",
                "locator", "rfm", "opd_rfm", "acp_rfm", "res_rfm", "mamamayan",
                "negosyo", "gobyerno", "chargable", "c1", "c2", "c3", "pba",
            }
        ),
        (
            "worksheet", "interconnections", "relational", "schema", "registry",
            "ccf", "prefix", "cabinet", "locator", "rfm", "discount", "tier",
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class _CorpusSparseIndex:
    """Immutable precomputed BM25F + TF-IDF sparse index keyed by deterministic SHA-256 signature."""

    signature: str
    avg_doc_len: float
    idf: dict[str, float]
    doc_tf: tuple[dict[str, float], ...]
    doc_lens: tuple[float, ...]
    doc_unit_vectors: tuple[dict[str, float], ...]


_EMBED_LOCK = threading.Lock()
_EMBED_CLIENT_CACHE: dict[str, Any] = {}
_DENSE_EMBED_CACHE: OrderedDict[str, tuple[float, ...]] = OrderedDict()
_EMBED_DB_BIND: Engine | Connection | None = None
_CORPUS_INDEX_LOCK = threading.Lock()
_CORPUS_SPARSE_CACHE: _CorpusSparseIndex | None = None
_CORPUS_DENSE_CACHE: tuple[str, tuple[tuple[float, ...], ...]] | None = None
_REAL_HTTPX_CLIENT = httpx.Client
_OLLAMA_EMBED_COOLDOWN_UNTIL: float = 0.0
_OLLAMA_EMBED_COOLDOWN_SECONDS = 60.0


def _active_embedding_backend() -> tuple[str, str]:
    """Returns ('ollama', 'ollama:<model>') when Ollama local embeddings are active, else Gemini."""
    embed_model = (getattr(settings, "local_llm_embed_model", "") or "").strip()
    if settings.is_ollama_provider and embed_model and settings.local_llm_base_url:
        return "ollama", f"ollama:{embed_model}"
    return "gemini", "gemini-embedding-001"


def reset_ollama_embed_state() -> None:
    """Clears Ollama embed cooldown and LRU cache (used in tests and settings reloads)."""
    global _OLLAMA_EMBED_COOLDOWN_UNTIL
    with _EMBED_LOCK:
        _OLLAMA_EMBED_COOLDOWN_UNTIL = 0.0
        _DENSE_EMBED_CACHE.clear()


def _can_call_ollama_embed() -> bool:
    if os.environ.get("PYTEST_CURRENT_TEST") and httpx.Client is _REAL_HTTPX_CLIENT:
        return False
    with _EMBED_LOCK:
        return time.monotonic() >= _OLLAMA_EMBED_COOLDOWN_UNTIL


def _embed_texts_via_ollama(
    texts: Sequence[str], *, model_name: str
) -> list[tuple[float, ...]]:
    """Calls Ollama POST /api/embed with Bearer/Cloudflare auth and fast failure cooldown."""
    global _OLLAMA_EMBED_COOLDOWN_UNTIL
    if not texts or not _can_call_ollama_embed():
        return []
    url = f"{settings.local_llm_base_url.rstrip('/')}/api/embed"
    headers = build_ollama_headers(
        api_key=settings.local_llm_api_key,
        cf_access_client_id=settings.cf_access_client_id,
        cf_access_client_secret=settings.cf_access_client_secret,
    )
    timeout = httpx.Timeout(connect=3.0, read=12.0, write=5.0, pool=3.0)
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                url,
                headers=headers,
                json={"model": model_name, "input": list(texts)},
            )
            resp.raise_for_status()
            body = resp.json()
        raw_vecs = body.get("embeddings") if isinstance(body, dict) else None
        if not isinstance(raw_vecs, list):
            return []
        return [
            tuple(float(v) for v in vec)
            if isinstance(vec, list) and vec
            else ()
            for vec in raw_vecs
        ]
    except Exception as exc:
        with _EMBED_LOCK:
            _OLLAMA_EMBED_COOLDOWN_UNTIL = (
                time.monotonic() + _OLLAMA_EMBED_COOLDOWN_SECONDS
            )
        logger.debug(
            "Local Ollama /api/embed unavailable (%s); cooling down %ds and falling back to BM25F",
            type(exc).__name__,
            int(_OLLAMA_EMBED_COOLDOWN_SECONDS),
        )
        return []


def register_embedding_db_bind(db_bind: Engine | Connection | None) -> None:
    """Registers (or clears) a SQLAlchemy Engine/bind for persistent dense embedding caching."""
    global _EMBED_DB_BIND
    with _EMBED_LOCK:
        _EMBED_DB_BIND = db_bind


def hydrate_dense_embedding_cache(db: Session) -> int:
    """Warms the in-memory dense embedding LRU cache from persisted corpus/knowledge vectors."""
    _backend, model_key = _active_embedding_backend()
    loaded = load_persisted_embeddings(
        db,
        model_name=model_key,
        limit=_MAX_EMBED_CACHE_SIZE,
        corpus_only=True,
    )
    if not loaded:
        return 0
    with _EMBED_LOCK:
        for cache_key, vec in loaded:
            _DENSE_EMBED_CACHE[cache_key] = vec
            _DENSE_EMBED_CACHE.move_to_end(cache_key)
        while len(_DENSE_EMBED_CACHE) > _MAX_EMBED_CACHE_SIZE:
            _DENSE_EMBED_CACHE.popitem(last=False)
    return len(loaded)


def clear_semantic_caches() -> None:
    """Clears cached dense, sparse, and subword caches (used in tests)."""
    global _CORPUS_SPARSE_CACHE, _CORPUS_DENSE_CACHE, _EMBED_DB_BIND
    with _EMBED_LOCK:
        _DENSE_EMBED_CACHE.clear()
        _EMBED_CLIENT_CACHE.clear()
        _EMBED_DB_BIND = None
    with _CORPUS_INDEX_LOCK:
        _CORPUS_SPARSE_CACHE = None
        _CORPUS_DENSE_CACHE = None
    char_trigram_vector.cache_clear()
    phonetic_name_skeleton.cache_clear()


def _corpus_signature(corpus: Sequence[CorpusSectionLike]) -> str:
    """Computes a cross-process deterministic SHA-256 signature over full corpus content."""
    h = hashlib.sha256()
    h.update(f"n={len(corpus)}\n".encode("utf-8"))
    for sec in corpus:
        h.update(f"{sec.id}\x1f{sec.title}\x1f{sec.keywords}\x1f{sec.content}\x1e".encode("utf-8"))
    return h.hexdigest()[:32]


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
    vec_a: Mapping[str, float],
    vec_b: Mapping[str, float],
) -> float:
    """Computes cosine similarity between two L2-normalized sparse feature mappings."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[int]],
    k: float = _RRF_K,
) -> dict[int, float]:
    """Fuses multiple ranked index lists via Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    fused: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank_pos, doc_idx in enumerate(ranking, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + (1.0 / (k + rank_pos))
    return fused


def tokenize_with_concepts(text: str) -> list[str]:
    """Tokenizes text into normalized words plus expanded DOH-TRCLU semantic concept tags."""
    lowered = _NON_ALNUM_SPACE_RE.sub(" ", (text or "").lower())
    raw_tokens = [t for t in _TOKEN_RE.findall(lowered) if t not in _STOPWORDS]
    if not raw_tokens:
        return []

    token_set = set(raw_tokens)
    expanded = list(raw_tokens)
    expanded.extend(
        f"{raw_tokens[i]}_{raw_tokens[i + 1]}"
        for i in range(len(raw_tokens) - 1)
    )
    for triggers, concepts in _CONCEPT_SYNONYM_GROUPS:
        overlap = token_set & triggers
        if not overlap:
            continue
        weight = min(2, len(overlap))
        for concept in concepts:
            expanded.extend(f"concept:{concept}" for _ in range(weight))
            if concept not in token_set:
                expanded.append(concept)
    return expanded


def has_semantic_domain_intent(query: str) -> bool:
    """Returns True if the query maps to any DOH-TRCLU clinical or operational concept group."""
    lowered = _NON_ALNUM_SPACE_RE.sub(" ", (query or "").lower())
    token_set = set(_TOKEN_RE.findall(lowered))
    return bool(token_set) and any(
        bool(token_set & triggers) for triggers, _ in _CONCEPT_SYNONYM_GROUPS
    )


def _l2_normalize_sparse(counts: Mapping[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm <= 1e-12:
        return {}
    return {k: v / norm for k, v in counts.items()}


@functools.lru_cache(maxsize=4096)
def char_trigram_vector(text: str) -> dict[str, float]:
    """Builds an L2-normalized character 3-gram vector for typo-tolerant matching."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()[:256]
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


@functools.lru_cache(maxsize=4096)
def phonetic_name_skeleton(token: str) -> str:
    """Normalizes Filipino/Spanish/English clinical name spelling variants (ñ/ny, c/s/z, ph/f, k/q, y/i, repeats)."""
    pre = (token or "").lower().replace("ñ", "ny")
    low = re.sub(r"[^a-z]", "", pre)
    if not low:
        return ""
    norm = (
        low.replace("ph", "f")
        .replace("qu", "k")
        .replace("ck", "k")
        .replace("ll", "ly")
    )
    norm = norm.translate(
        str.maketrans({"c": "s", "z": "s", "q": "k", "y": "i", "v": "b"})
    )
    norm = _REPEAT_CHAR_RE.sub(r"\1", norm)
    if len(norm) <= 2:
        return norm
    return f"{norm[0]}{re.sub(r'[aeiou]', '', norm[1:])}"[:8]


def split_surname_given(raw_name: str) -> tuple[str, tuple[str, ...]]:
    """Extracts (surname, given_tokens) from 'Surname, Given Middle' or 'Given Surname' formats."""
    cleaned = re.sub(r"\.+", "", (raw_name or "").strip().lower())
    if "," in cleaned:
        parts = _COMMA_SPLIT_RE.split(cleaned, maxsplit=1)
        surname = re.sub(r"[^a-z0-9 ]", " ", parts[0]).strip()
        given_raw = re.sub(
            r"[^a-z0-9 ]", " ", parts[1] if len(parts) > 1 else ""
        ).split()
        given = tuple(
            t for t in given_raw if len(t) >= 2 and t not in _SUFFIX_TOKENS
        )
        return surname, given
    words = [
        t
        for t in re.sub(r"[^a-z0-9 ]", " ", cleaned).split()
        if len(t) >= 2 and t not in _SUFFIX_TOKENS
    ]
    if not words:
        return "", ()
    return (words[0], ()) if len(words) == 1 else (words[-1], tuple(words[:-1]))


def clinical_name_similarity(name_a: str, name_b: str) -> float:
    """Computes typo- and phonetic-aware similarity in [0.0, 1.0], guarding against distinct siblings."""
    sur_a, giv_a = split_surname_given(name_a)
    sur_b, giv_b = split_surname_given(name_b)
    if not sur_a or not sur_b:
        return 0.0

    if giv_a and giv_b:
        first_a, first_b = giv_a[0], giv_b[0]
        first_tri = char_trigram_similarity(first_a, first_b)
        same_phon = phonetic_name_skeleton(first_a) == phonetic_name_skeleton(first_b)
        if first_tri < 0.55 and not same_phon:
            return 0.0
        given_score = max(first_tri, 0.92 if same_phon else 0.0)
        # Guard against siblings sharing first name + surname with distinct second given names (e.g., Juan Miguel vs Juan Carlos)
        if len(giv_a) >= 2 and len(giv_b) >= 2:
            sec_a, sec_b = giv_a[1], giv_b[1]
            if len(sec_a) >= 3 and len(sec_b) >= 3:
                sec_tri = char_trigram_similarity(sec_a, sec_b)
                if sec_tri < 0.45 and phonetic_name_skeleton(sec_a) != phonetic_name_skeleton(sec_b):
                    given_score *= 0.45
    else:
        given_score = char_trigram_similarity(name_a, name_b)

    sur_tri = char_trigram_similarity(sur_a, sur_b)
    sur_phon = (
        1.0
        if phonetic_name_skeleton(sur_a) == phonetic_name_skeleton(sur_b)
        else 0.0
    )
    sur_score = max(sur_tri, (sur_tri * 0.65) + (sur_phon * 0.35))
    full_tri = char_trigram_similarity(name_a, name_b)
    return round((sur_score * 0.45) + (given_score * 0.35) + (full_tri * 0.20), 4)


def _is_usable_api_key(api_key: str | None) -> bool:
    if not api_key:
        return False
    trimmed = api_key.strip()
    if not trimmed or trimmed == "your_gemini_api_key_here":
        return False
    return not trimmed.lower().startswith(("test-", "fake-", "dummy-", "mock-"))


def _get_genai_client() -> Any | None:
    """Returns a cached google-genai Client per API key (skipped during offline pytest runs)."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    api_key = settings.gemini_api_key
    if not _is_usable_api_key(api_key):
        return None
    key_str = str(api_key).strip()
    with _EMBED_LOCK:
        cached = _EMBED_CLIENT_CACHE.get(key_str)
        if cached is not None:
            return cached
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=key_str,
            http_options=types.HttpOptions(timeout=4_000),
        )
        with _EMBED_LOCK:
            _EMBED_CLIENT_CACHE[key_str] = client
        return client
    except Exception as exc:
        logger.debug("Gemini embedding client unavailable: %s", exc)
        return None


def _lru_get_embed(cache_key: str) -> tuple[float, ...] | None:
    with _EMBED_LOCK:
        vec = _DENSE_EMBED_CACHE.get(cache_key)
        if vec is not None:
            _DENSE_EMBED_CACHE.move_to_end(cache_key)
        return vec


def _lru_put_embed(cache_key: str, vec: tuple[float, ...]) -> None:
    with _EMBED_LOCK:
        _DENSE_EMBED_CACHE[cache_key] = vec
        _DENSE_EMBED_CACHE.move_to_end(cache_key)
        while len(_DENSE_EMBED_CACHE) > _MAX_EMBED_CACHE_SIZE:
            _DENSE_EMBED_CACHE.popitem(last=False)


def get_batch_dense_embeddings(
    texts: Sequence[str],
    *,
    corpus_sig: str = "",
) -> tuple[tuple[float, ...], ...]:
    """Batch-embeds deduplicated texts with RAM LRU + DB lookup + corpus-scoped persistent caching."""
    if not texts:
        return ()
    backend, model_key = _active_embedding_backend()
    results: list[tuple[float, ...]] = [() for _ in texts]
    key_to_indices: dict[str, list[int]] = {}
    key_to_payload: dict[str, str] = {}

    for idx, raw in enumerate(texts):
        cleaned = (raw or "").strip()[:512]
        if not cleaned:
            continue
        ckey = make_embedding_cache_key(model_key, cleaned.lower())
        hit = _lru_get_embed(ckey)
        if hit is not None:
            results[idx] = hit
        else:
            key_to_indices.setdefault(ckey, []).append(idx)
            key_to_payload.setdefault(ckey, cleaned)

    if not key_to_indices:
        return tuple(results)

    # Check persistent SQLite/PostgreSQL cache on RAM LRU miss before calling embedding backend
    with _EMBED_LOCK:
        db_bind = _EMBED_DB_BIND
    if db_bind is not None:
        db_hits = load_persisted_embeddings_by_keys(
            db_bind, list(key_to_indices.keys()), model_name=model_key
        )
        for ckey, vec in db_hits.items():
            _lru_put_embed(ckey, vec)
            for orig_idx in key_to_indices.pop(ckey, ()):
                results[orig_idx] = vec
            key_to_payload.pop(ckey, None)

    if not key_to_indices:
        return tuple(results)

    missing_keys = list(key_to_indices.keys())
    missing_payloads = [key_to_payload[k] for k in missing_keys]
    to_persist: list[tuple[str, str, tuple[float, ...]]] = []

    if backend == "ollama":
        embed_model = (getattr(settings, "local_llm_embed_model", "") or "").strip()
        for start in range(0, len(missing_payloads), 32):
            batch_texts = missing_payloads[start : start + 32]
            batch_keys = missing_keys[start : start + 32]
            vecs = _embed_texts_via_ollama(batch_texts, model_name=embed_model)
            if not vecs:
                break
            for sub_i, vals in enumerate(vecs):
                if sub_i >= len(batch_keys) or not vals:
                    continue
                ckey = batch_keys[sub_i]
                for orig_idx in key_to_indices[ckey]:
                    results[orig_idx] = vals
                _lru_put_embed(ckey, vals)
                if corpus_sig:
                    to_persist.append((ckey, corpus_sig, vals))
    else:
        client = _get_genai_client()
        if client is None:
            return tuple(results)
        try:
            for start in range(0, len(missing_payloads), 64):
                batch_texts = missing_payloads[start : start + 64]
                batch_keys = missing_keys[start : start + 64]
                resp = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch_texts,
                )
                emb_list = getattr(resp, "embeddings", None) or []
                for sub_i, emb in enumerate(emb_list):
                    if sub_i >= len(batch_keys):
                        break
                    vals = tuple(
                        float(v) for v in (getattr(emb, "values", None) or ())
                    )
                    if vals:
                        ckey = batch_keys[sub_i]
                        for orig_idx in key_to_indices[ckey]:
                            results[orig_idx] = vals
                        _lru_put_embed(ckey, vals)
                        if corpus_sig:
                            to_persist.append((ckey, corpus_sig, vals))
        except Exception as exc:
            logger.debug("Batch dense embedding fallback to BM25F: %s", exc)

    if to_persist and db_bind is not None:
        persist_embeddings_batch(db_bind, to_persist, model_name=model_key)
    return tuple(results)


def get_query_dense_embedding(text: str) -> tuple[float, ...]:
    """Fetches and RAM-LRU-caches a single query embedding via local Ollama or Gemini."""
    cleaned = (text or "").strip()[:512]
    if not cleaned:
        return ()
    backend, model_key = _active_embedding_backend()
    ckey = make_embedding_cache_key(model_key, cleaned.lower())
    hit = _lru_get_embed(ckey)
    if hit is not None:
        return hit

    if backend == "ollama":
        embed_model = (getattr(settings, "local_llm_embed_model", "") or "").strip()
        vecs = _embed_texts_via_ollama([cleaned], model_name=embed_model)
        if vecs and vecs[0]:
            _lru_put_embed(ckey, vecs[0])
            return vecs[0]
        return ()

    client = _get_genai_client()
    if client is None:
        return ()
    try:
        resp = client.models.embed_content(
            model="gemini-embedding-001",
            contents=cleaned,
        )
        emb_list = getattr(resp, "embeddings", None) or []
        if not emb_list:
            return ()
        vals = tuple(
            float(v) for v in (getattr(emb_list[0], "values", None) or ())
        )
        if vals:
            _lru_put_embed(ckey, vals)
        return vals
    except Exception as exc:
        logger.debug("Dense embedding fallback to local BM25F index: %s", exc)
        return ()


def _ensure_corpus_dense_index(
    corpus: Sequence[CorpusSectionLike],
) -> tuple[tuple[float, ...], ...]:
    """Lazily batch-embeds reference corpus sections keyed by deterministic SHA-256 signature."""
    global _CORPUS_DENSE_CACHE
    if not corpus:
        return ()
    sig = _corpus_signature(corpus)
    with _CORPUS_INDEX_LOCK:
        if _CORPUS_DENSE_CACHE is not None and _CORPUS_DENSE_CACHE[0] == sig:
            return _CORPUS_DENSE_CACHE[1]

    snippets = [
        f"{sec.title}\nKeywords: {sec.keywords}\n{sec.content[:400]}"[:512]
        for sec in corpus
    ]
    vecs = get_batch_dense_embeddings(snippets, corpus_sig=sig)
    if not vecs or not any(vecs):
        return ()
    with _CORPUS_INDEX_LOCK:
        _CORPUS_DENSE_CACHE = (sig, vecs)
    return vecs


def _build_sparse_index_unlocked(
    corpus: Sequence[CorpusSectionLike],
    sig: str,
) -> _CorpusSparseIndex:
    doc_maps: list[dict[str, float]] = []
    doc_lens: list[float] = []
    df_counts: Counter[str] = Counter()

    for sec in corpus:
        weighted: dict[str, float] = {}
        for t in tokenize_with_concepts(sec.title):
            weighted[t] = weighted.get(t, 0.0) + 3.5
        for t in tokenize_with_concepts(sec.keywords):
            weighted[t] = weighted.get(t, 0.0) + 2.5
        for t in tokenize_with_concepts(sec.content):
            weighted[t] = weighted.get(t, 0.0) + 1.0

        doc_maps.append(weighted)
        doc_lens.append(float(sum(weighted.values())) or 1.0)
        for unique_tok in weighted:
            df_counts[unique_tok] += 1

    n_docs = max(1, len(corpus))
    avg_dl = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
    idf = {
        tok: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for tok, df in df_counts.items()
    }
    unit_vecs = tuple(
        _l2_normalize_sparse(
            {
                tok: (1.0 + math.log(tf)) * max(0.2, idf.get(tok, 1.0))
                for tok, tf in counts.items()
                if tf > 0.0
            }
        )
        for counts in doc_maps
    )
    return _CorpusSparseIndex(
        signature=sig,
        avg_doc_len=avg_dl,
        idf=idf,
        doc_tf=tuple(doc_maps),
        doc_lens=tuple(doc_lens),
        doc_unit_vectors=unit_vecs,
    )


def _ensure_corpus_sparse_index(
    corpus: Sequence[CorpusSectionLike],
) -> _CorpusSparseIndex:
    """Returns memoized BM25F + TF-IDF index keyed by content signature without holding lock during build."""
    global _CORPUS_SPARSE_CACHE
    sig = _corpus_signature(corpus)
    with _CORPUS_INDEX_LOCK:
        if (
            _CORPUS_SPARSE_CACHE is not None
            and _CORPUS_SPARSE_CACHE.signature == sig
        ):
            return _CORPUS_SPARSE_CACHE
    built = _build_sparse_index_unlocked(corpus, sig)
    with _CORPUS_INDEX_LOCK:
        _CORPUS_SPARSE_CACHE = built
    return built


def compute_bm25_score(
    query_counts: Mapping[str, int | float],
    doc_tf: Mapping[str, int | float],
    doc_len: float,
    avg_doc_len: float,
    idf: Mapping[str, float],
) -> float:
    """Computes Okapi BM25F relevance score with length normalization (`k1=1.5, b=0.75`)."""
    if not query_counts or not doc_tf:
        return 0.0
    norm_denom_base = _BM25_K1 * (
        1.0 - _BM25_B + _BM25_B * (doc_len / max(1.0, avg_doc_len))
    )
    score = 0.0
    for tok, q_tf in query_counts.items():
        tf = float(doc_tf.get(tok, 0.0))
        if tf <= 0.0:
            continue
        tok_idf = idf.get(tok, 0.25)
        tf_comp = (tf * (_BM25_K1 + 1.0)) / (tf + norm_denom_base)
        q_weight = 1.0 + 0.25 * math.log(1.0 + float(q_tf))
        score += tok_idf * tf_comp * q_weight
    return score


def _compute_rrf_map(
    bm25_scores: Sequence[float],
    sem_sims: Sequence[float],
    lexical_scores: Sequence[int],
    dense_sims: Sequence[float],
) -> dict[int, float]:
    lists: list[list[int]] = [
        [i for i, s in sorted(enumerate(bm25_scores), key=lambda kv: -kv[1]) if s > 0.0][:15],
        [i for i, s in sorted(enumerate(sem_sims), key=lambda kv: -kv[1]) if s > 0.05][:15],
    ]
    if any(s > 0 for s in lexical_scores):
        lists.append(
            [i for i, s in sorted(enumerate(lexical_scores), key=lambda kv: -kv[1]) if s > 0][:15]
        )
    if any(s > 0.60 for s in dense_sims):
        lists.append(
            [i for i, s in sorted(enumerate(dense_sims), key=lambda kv: -kv[1]) if s > 0.60][:15]
        )
    return reciprocal_rank_fusion(lists)


def warm_corpus_sparse_index(corpus: Sequence[TSection]) -> int:
    """Builds the local Okapi BM25F + concept sparse index at startup with zero network/embedding calls."""
    if not corpus:
        return 0
    _ensure_corpus_sparse_index(corpus)
    return len(corpus)


def rank_corpus_sections_semantically(
    query: str,
    corpus: Sequence[TSection],
    lexical_scores: Sequence[int],
    min_combined_score: float = 8.0,
    *,
    allow_dense_embedding: bool = True,
) -> list[tuple[float, int, TSection]]:
    """Ranks DOH-TRCLU reference sections via Okapi BM25F + Concept Cosine + Dense Embedding RRF."""
    if not corpus:
        return []
    query_tokens = tokenize_with_concepts(query)
    if not query_tokens:
        return []

    sparse_idx = _ensure_corpus_sparse_index(corpus)
    q_counts = Counter(query_tokens)
    q_tfidf = _l2_normalize_sparse(
        {
            tok: (1.0 + math.log(tf)) * max(0.25, sparse_idx.idf.get(tok, 1.25))
            for tok, tf in q_counts.items()
            if tf > 0
        }
    )
    q_trigram = char_trigram_vector(query)
    concepts = tuple(
        tok.removeprefix("concept:") for tok in q_counts if tok.startswith("concept:")
    )
    bm25_scores: list[float] = []
    sem_sims: list[float] = []
    local_scores: list[float] = []

    for idx, sec in enumerate(corpus):
        lex = float(lexical_scores[idx]) if idx < len(lexical_scores) else 0.0
        bm25 = compute_bm25_score(
            q_counts,
            sparse_idx.doc_tf[idx],
            sparse_idx.doc_lens[idx],
            sparse_idx.avg_doc_len,
            sparse_idx.idf,
        )
        sem_sim = sparse_cosine_similarity(q_tfidf, sparse_idx.doc_unit_vectors[idx])
        tri_sim = sparse_cosine_similarity(
            q_trigram, char_trigram_vector(f"{sec.title} {sec.keywords}")
        )
        title_l, kw_l = sec.title.lower(), sec.keywords.lower()
        c_boost = sum(
            14.0 if c in title_l else (7.0 if c in kw_l else 0.0) for c in concepts
        )
        bm25_scores.append(bm25)
        sem_sims.append(sem_sim + (tri_sim * 0.35))
        local_scores.append(
            lex + c_boost + (bm25 * 2.2) + (sem_sim * 38.0) + (tri_sim * 14.0)
        )

    # Gate network dense embeddings: skip HTTP round-trip when local BM25F + lexical + concept match is already decisive
    sorted_local = sorted(local_scores, reverse=True)
    top_local = sorted_local[0] if sorted_local else 0.0
    second_local = sorted_local[1] if len(sorted_local) > 1 else 0.0
    top_lex = max(lexical_scores, default=0)
    needs_dense = bool(
        allow_dense_embedding
        and (
            top_lex <= 5
            or top_local < 24.0
            or (top_local < 40.0 and (top_local - second_local) < 4.0)
        )
    )
    q_dense = get_query_dense_embedding(query) if needs_dense else ()
    corpus_dense = _ensure_corpus_dense_index(corpus) if q_dense else ()

    dense_sims: list[float] = []
    base_scores: list[float] = []
    for idx in range(len(corpus)):
        d_sim = (
            max(0.0, cosine_similarity(q_dense, corpus_dense[idx]))
            if (q_dense and idx < len(corpus_dense) and corpus_dense[idx])
            else 0.0
        )
        # Center dense cosine similarity above empirical unrelated-text floor (0.55) to prevent score inflation
        d_centered = max(0.0, (d_sim - 0.55) / 0.45) if d_sim > 0.55 else 0.0
        dense_sims.append(d_sim)
        base_scores.append(local_scores[idx] + (d_centered * 26.0))

    rrf_map = _compute_rrf_map(bm25_scores, sem_sims, lexical_scores, dense_sims)
    results = [
        (
            base_scores[idx] + ((rrf_map.get(idx, 0.0) * 180.0) if base_scores[idx] >= 4.5 else 0.0),
            idx,
            sec,
        )
        for idx, sec in enumerate(corpus)
        if base_scores[idx] + ((rrf_map.get(idx, 0.0) * 180.0) if base_scores[idx] >= 4.5 else 0.0)
        >= min_combined_score
    ]
    results.sort(key=lambda item: (-item[0], item[1]))
    return results


def _score_row_trigrams(
    haystack: str,
    query_term_trigrams: Sequence[tuple[str, Mapping[str, float]]],
) -> float:
    cell_words = tuple(
        dict.fromkeys(w for w in _TOKEN_RE.findall(haystack) if len(w) >= 4)
    )[:64]
    if not cell_words:
        return 0.0
    cell_skeletons = {phonetic_name_skeleton(w) for w in cell_words}
    bonus = 0.0
    for q_term, q_vec in query_term_trigrams[:24]:
        if q_term in haystack:
            continue
        q_skel = phonetic_name_skeleton(q_term)
        if len(q_skel) >= 4 and q_skel in cell_skeletons:
            bonus += 1.9
            continue
        best_sim = max(
            (
                sparse_cosine_similarity(q_vec, char_trigram_vector(word))
                for word in cell_words
                if abs(len(word) - len(q_term)) <= 3
            ),
            default=0.0,
        )
        if best_sim >= 0.52:
            bonus += best_sim * 2.2
    return bonus


def score_sheet_row_semantically(
    row: dict[str, str],
    query_terms: Sequence[str],
    expanded_query_tokens: frozenset[str],
    query_term_trigrams: Sequence[tuple[str, Mapping[str, float]]],
) -> float:
    """Computes bounded hybrid lexical + concept + phonetic/trigram similarity for a sheet row."""
    non_empty_vals = [
        str(v).strip()
        for k, v in row.items()
        if k != "_Anon_Person_Id" and str(v).strip()
    ]
    if not non_empty_vals:
        return 0.0

    haystack = " ".join(non_empty_vals).lower()
    score = sum(2.0 for term in query_terms[:32] if term in haystack)
    if expanded_query_tokens:
        row_tokens = set(_TOKEN_RE.findall(haystack))
        score += len(row_tokens & expanded_query_tokens) * 1.25
    if query_term_trigrams:
        score += _score_row_trigrams(haystack, query_term_trigrams)
    return score
