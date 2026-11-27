"""Admin-verified persistent knowledge cache, RBAC filtering, and hybrid semantic retrieval."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import logging
import math
import re
import threading
from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.ml_feedback_service import ml_feedback_service
from app.models import VerifiedKnowledge
from app.semantic_rag import (
    char_trigram_vector,
    compute_bm25_score,
    cosine_similarity,
    get_batch_dense_embeddings,
    get_query_dense_embedding,
    phonetic_name_skeleton,
    sparse_cosine_similarity,
    tokenize_with_concepts,
)
from app.sheet_analytics import sanitize_prompt_label

logger = logging.getLogger(__name__)

MAX_PINNED_RULES_IN_PROMPT = 10
MAX_DYNAMIC_KNOWLEDGE_MATCHES = 5
DEFAULT_MIN_MATCH_SCORE = 4.0
DEFAULT_CONFLICT_THRESHOLD = 0.36

_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "is", "in", "on", "of", "to", "it", "or", "at", "by", "as", "an",
        "be", "do", "if", "so", "up", "no", "my", "we", "us", "he", "me",
        "the", "and", "for", "from", "with", "what", "who", "how", "many",
        "much", "show", "list", "all", "are", "was", "were", "will", "can",
        "you", "this", "that", "have", "has", "had", "does", "there", "their",
        "they", "please", "give", "tell", "about", "explain", "define",
        "into", "when", "where", "which", "why", "ang", "mga", "para", "sa",
        "ng", "na", "po", "ba",
    }
)
_ALLOWED_SCOPES_BY_ROLE: dict[str, frozenset[str]] = {
    "user": frozenset({"user", "public", "all"}),
    "staff": frozenset({"user", "public", "all", "staff"}),
    "admin": frozenset({"user", "public", "all", "staff", "admin"}),
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _norm_token_set(text: str) -> set[str]:
    return {
        tok
        for tok in _WORD_RE.findall((text or "").lower())
        if tok not in _STOPWORDS
    }


def _l2_unit_vector(tokens: Sequence[str]) -> dict[str, float]:
    filtered = [t for t in tokens if t not in _STOPWORDS]
    if not filtered:
        return {}
    counts = Counter(filtered)
    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm <= 0.0:
        return {}
    return {k: v / norm for k, v in counts.items()}


@dataclass(frozen=True, slots=True)
class _QueryMatchContext:
    """Precomputed query representations for scoring verified knowledge entries."""

    cleaned_query: str
    terms: frozenset[str]
    phonetic_terms: frozenset[str]
    q_counts: Counter[str]
    vector: dict[str, float]
    trigrams: dict[str, float]
    dense_vec: tuple[float, ...]
    idf: dict[str, float]
    avg_doc_len: float
    active_wb_keys: frozenset[str]


@dataclass(frozen=True, slots=True)
class KnowledgeConflictProbe:
    """Immutable probe describing a draft entry for semantic overlap detection."""

    title: str
    question_pattern: str
    verified_answer: str
    workbook_scope: str = ""
    exclude_id: str | None = None


@dataclass(frozen=True, slots=True)
class VerifiedKnowledgeItem:
    """Immutable snapshot of a single Admin-verified correction, fact, or rule."""

    id: str
    title: str
    entry_type: str
    question_pattern: str
    wrong_answer: str
    verified_answer: str
    workbook_scope: str
    access_scope: str
    is_pinned: bool
    is_active: bool
    expires_at: datetime | None = None
    usage_count: int = 0
    last_used_at: datetime | None = None
    created_by: str = ""
    updated_by: str = ""
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @classmethod
    def from_orm(cls, row: VerifiedKnowledge) -> VerifiedKnowledgeItem:
        return cls(
            id=str(row.id),
            title=str(row.title or ""),
            entry_type=str(row.entry_type or "fact"),
            question_pattern=str(row.question_pattern or ""),
            wrong_answer=str(row.wrong_answer or ""),
            verified_answer=str(row.verified_answer or ""),
            workbook_scope=str(row.workbook_scope or ""),
            access_scope=str(row.access_scope or "user"),
            is_pinned=bool(row.is_pinned),
            is_active=bool(row.is_active),
            expires_at=_as_utc(row.expires_at),
            usage_count=int(row.usage_count or 0),
            last_used_at=_as_utc(row.last_used_at),
            created_by=str(row.created_by or ""),
            updated_by=str(row.updated_by or ""),
            created_at=_as_utc(row.created_at),
            updated_at=_as_utc(row.updated_at),
        )

    def is_expired(self, now: datetime | None = None) -> bool:
        if self.expires_at is None:
            return False
        ref_now = _as_utc(now) or _utc_now()
        exp = _as_utc(self.expires_at)
        return exp is not None and exp <= ref_now

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "entry_type": self.entry_type,
            "question_pattern": self.question_pattern,
            "wrong_answer": self.wrong_answer,
            "verified_answer": self.verified_answer,
            "workbook_scope": self.workbook_scope,
            "access_scope": self.access_scope,
            "is_pinned": self.is_pinned,
            "is_active": self.is_active,
            "is_expired": self.is_expired(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "usage_count": self.usage_count,
            "last_used_at": (
                self.last_used_at.isoformat() if self.last_used_at else None
            ),
            "created_by": self.created_by,
            "updated_by": self.updated_by,
            "created_at": (
                self.created_at.isoformat() if self.created_at else None
            ),
            "updated_at": (
                self.updated_at.isoformat() if self.updated_at else None
            ),
        }


def filter_knowledge_for_role(
    entries: Sequence[VerifiedKnowledgeItem],
    role: str,
    *,
    active_workbook_keys: set[str] | frozenset[str] | None = None,
    now: datetime | None = None,
) -> list[VerifiedKnowledgeItem]:
    """Enforces Python-first RBAC, active flag, expiry, and workbook scoping."""
    norm_role = (role or "user").strip().lower()
    allowed_scopes = _ALLOWED_SCOPES_BY_ROLE.get(
        norm_role, _ALLOWED_SCOPES_BY_ROLE["user"]
    )
    ref_now = _as_utc(now) or _utc_now()
    lowered_wb_keys = (
        {k.strip().lower().lstrip("@") for k in active_workbook_keys if k.strip()}
        if active_workbook_keys is not None
        else set()
    )

    permitted: list[VerifiedKnowledgeItem] = []
    for item in entries:
        if not item.is_active or item.is_expired(ref_now):
            continue
        item_scope = (item.access_scope or "user").strip().lower()
        if item_scope not in allowed_scopes:
            continue
        wb_scope = item.workbook_scope.strip().lower().lstrip("@")
        if wb_scope and wb_scope not in lowered_wb_keys:
            continue
        permitted.append(item)
    return permitted


def _score_entry_against_context(
    ctx: _QueryMatchContext,
    item: VerifiedKnowledgeItem,
    item_dense: tuple[float, ...] = (),
) -> float:
    """Computes hybrid BM25F, concept-vector, phonetic/trigram, and optional dense relevance score."""
    if not ctx.terms and not ctx.vector:
        return 0.0

    title_l = item.title.lower()
    pattern_l = item.question_pattern.lower()
    answer_l = item.verified_answer.lower()
    combined_doc = f"{item.title} {item.question_pattern} {item.verified_answer}"

    score = 0.0
    query_clean = ctx.cleaned_query.lower()
    if query_clean and pattern_l and (
        query_clean == pattern_l
        or (len(pattern_l) >= 12 and pattern_l in query_clean)
        or (len(query_clean) >= 12 and query_clean in pattern_l)
    ):
        score += 18.0

    title_terms = _norm_token_set(title_l)
    pattern_terms = _norm_token_set(pattern_l)
    answer_terms = _norm_token_set(answer_l)

    score += len(ctx.terms & title_terms) * 3.5
    score += len(ctx.terms & pattern_terms) * 3.0
    score += len(ctx.terms & answer_terms) * 1.25

    if ctx.phonetic_terms:
        doc_phonetics = {
            phonetic_name_skeleton(t)
            for t in (title_terms | pattern_terms)
            if len(t) >= 4
        }
        phon_hits = len(ctx.phonetic_terms & doc_phonetics)
        if phon_hits and not (ctx.terms & (title_terms | pattern_terms)):
            score += phon_hits * 2.0

    doc_tokens = tokenize_with_concepts(
        f"{item.title} {item.title} {item.question_pattern} {item.question_pattern} {item.verified_answer}"
    )
    doc_tf = Counter(doc_tokens)
    bm25 = compute_bm25_score(
        ctx.q_counts,
        doc_tf,
        float(sum(doc_tf.values())) or 1.0,
        ctx.avg_doc_len,
        ctx.idf,
    )
    score += bm25 * 1.6

    doc_vec = _l2_unit_vector(tokenize_with_concepts(combined_doc))
    score += sparse_cosine_similarity(ctx.vector, doc_vec) * 16.0

    key_text = (
        f"{item.title} {item.question_pattern}".strip()
        or item.verified_answer[:160]
    )
    score += (
        sparse_cosine_similarity(ctx.trigrams, char_trigram_vector(key_text))
        * 8.0
    )

    if ctx.dense_vec and item_dense:
        d_sim = cosine_similarity(ctx.dense_vec, item_dense)
        if d_sim >= 0.45:
            score += d_sim * 10.0

    wb_scope = item.workbook_scope.strip().lower().lstrip("@")
    if wb_scope and wb_scope in ctx.active_wb_keys and score >= 2.0:
        score += 3.0

    if score >= 2.0:
        score = max(
            0.0,
            score
            + ml_feedback_service.get_knowledge_bandit_bonus(
                item.id, query=ctx.cleaned_query
            ),
        )

    return round(score, 2)


def _format_knowledge_entry_line(item: VerifiedKnowledgeItem) -> str:
    """Formats a single verified knowledge item cleanly for prompt injection."""
    clean_title = sanitize_prompt_label(item.title) or "Verified Rule"
    tag = "RULE" if item.entry_type == "rule" else "FACT"
    wb_badge = (
        f" [@{sanitize_prompt_label(item.workbook_scope.lstrip('@'))}]"
        if item.workbook_scope.strip()
        else ""
    )
    trigger = sanitize_prompt_label(item.question_pattern)
    answer = sanitize_prompt_label(item.verified_answer)
    trigger_part = f" | Applies to: {trigger[:180]}" if trigger else ""
    return f"- [{tag}]{wb_badge} {clean_title}{trigger_part} => {answer}"


_INLINE_MENTION_DRAFT_RE = re.compile(r"(?<![\w.])@([a-zA-Z0-9_-]+)")
_RULE_DRAFT_CUE_RE = re.compile(
    r"\b(?:always|never|must|classify|categorize|count|unique|dedup\w*|filter|exclude|"
    r"column|sheet|tab|patients?|clients?|instead\s+of|interpret|treat|calculate|formula)\b",
    re.IGNORECASE,
)


def build_smart_rule_draft(
    note: str,
    *,
    question: str = "",
    wrong_answer: str = "",
    workbook_scope: str = "",
    available_workbooks: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Deterministically turns a plain-English Admin note into a structured rule draft (0 API tokens)."""
    clean_note = sanitize_prompt_label(note, 1200).strip()
    clean_q = sanitize_prompt_label(question, 500).strip()
    combined = f"{clean_q} {clean_note}".strip()

    wb_map = {
        str(wb.get("mentionKey", "")).strip().lower(): wb
        for wb in available_workbooks
        if wb.get("mentionKey")
    }
    resolved_wb = workbook_scope.strip().lstrip("@")
    if not resolved_wb:
        for match in _INLINE_MENTION_DRAFT_RE.findall(combined):
            if match.lower() in wb_map:
                resolved_wb = str(wb_map[match.lower()]["mentionKey"])
                break
    elif resolved_wb.lower() in wb_map:
        resolved_wb = str(wb_map[resolved_wb.lower()]["mentionKey"])
    else:
        resolved_wb = re.sub(r"[^A-Za-z0-9_-]", "", resolved_wb)[:128]

    # Determine Rule vs. Fact
    is_rule = bool(_RULE_DRAFT_CUE_RE.search(clean_note) or (resolved_wb and _RULE_DRAFT_CUE_RE.search(clean_q)))
    entry_type = "rule" if is_rule else "fact"

    # Strip leading negation fillers ("no, ", "wrong, ", "actually, ") for a clean authoritative answer
    cleaned_answer = re.sub(
        r"^(?:no|nope|wrong|incorrect|actually|mali|hindi)\b[\s,:;-]+",
        "",
        clean_note,
        flags=re.IGNORECASE,
    ).strip()
    if cleaned_answer:
        cleaned_answer = cleaned_answer[0].upper() + cleaned_answer[1:]
        if cleaned_answer[-1] not in ".!?":
            cleaned_answer = f"{cleaned_answer}."
    else:
        cleaned_answer = clean_note

    # Build concise title
    title_src = _INLINE_MENTION_DRAFT_RE.sub("", clean_q or cleaned_answer).strip(" ?.")
    if len(title_src) > 68:
        title_src = f"{title_src[:67].rstrip()}…"
    title = title_src if len(title_src) >= 2 else "Verified Institutional Rule"

    # Extract domain trigger keywords
    kw_pool: list[str] = []
    seen_kw: set[str] = set()
    for src in (clean_q, cleaned_answer):
        for tok in _WORD_RE.findall(_INLINE_MENTION_DRAFT_RE.sub(" ", src).lower()):
            if tok not in _STOPWORDS and len(tok) >= 3 and tok not in seen_kw:
                seen_kw.add(tok)
                kw_pool.append(tok)
            if len(kw_pool) >= 8:
                break
    question_pattern = clean_q if (clean_q and len(clean_q) <= 160) else ", ".join(kw_pool)

    # Inherit safe RBAC visibility from target workbook when scoped
    # Unknown workbook scopes fail closed to Admin-only visibility
    access_scope = "admin" if resolved_wb else "user"
    if resolved_wb and resolved_wb.lower() in wb_map:
        wb_scope_val = str(wb_map[resolved_wb.lower()].get("accessScope", "admin")).lower()
        access_scope = wb_scope_val if wb_scope_val in {"user", "staff", "admin"} else "admin"

    rationale = (
        "Classified as a reusable Interpretation Rule so live sheet counts stay dynamic."
        if entry_type == "rule"
        else "Classified as a Verified Fact / Official Answer."
    )
    if wrong_answer.strip():
        rationale = f"{rationale} Ready to override the prior reply."

    return {
        "title": title,
        "entry_type": entry_type,
        "question_pattern": question_pattern,
        "verified_answer": cleaned_answer,
        "workbook_scope": resolved_wb,
        "access_scope": access_scope,
        "is_pinned": False,
        "rationale": rationale,
    }


class KnowledgeService:
    """Thread-safe cache and retrieval service for Admin-verified HAMAKA memory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._entries: tuple[VerifiedKnowledgeItem, ...] = ()
        self._hydrated = False
        self._cache_version: int = 0

    def set_cached_entries(
        self, entries: Sequence[VerifiedKnowledgeItem]
    ) -> None:
        with self._lock:
            self._entries = tuple(entries)
            self._hydrated = True
            self._cache_version += 1

    def get_cache_version(self) -> int:
        with self._lock:
            return self._cache_version

    def get_cached_entries(self) -> tuple[VerifiedKnowledgeItem, ...]:
        with self._lock:
            return self._entries

    def is_hydrated(self) -> bool:
        with self._lock:
            return self._hydrated

    def sync_from_db(self, db: Session) -> list[VerifiedKnowledgeItem]:
        """Serializes DB reloads so concurrent reads cannot overwrite newer writes."""
        with self._sync_lock:
            rows = (
                db.query(VerifiedKnowledge)
                .order_by(
                    VerifiedKnowledge.is_pinned.desc(),
                    VerifiedKnowledge.updated_at.desc(),
                )
                .all()
            )
            items = [VerifiedKnowledgeItem.from_orm(r) for r in rows]
            self.set_cached_entries(items)
            return items

    def get_pinned_for_role(
        self,
        role: str,
        active_workbook_keys: set[str] | frozenset[str] | None = None,
        *,
        now: datetime | None = None,
    ) -> list[VerifiedKnowledgeItem]:
        """Returns deterministically ordered pinned rules permitted for the role."""
        permitted = filter_knowledge_for_role(
            self.get_cached_entries(),
            role=role,
            active_workbook_keys=active_workbook_keys,
            now=now,
        )
        pinned = [item for item in permitted if item.is_pinned]
        pinned.sort(
            key=lambda item: (
                item.workbook_scope.lower(),
                item.created_at.isoformat() if item.created_at else "",
                item.id,
            )
        )
        return pinned[:MAX_PINNED_RULES_IN_PROMPT]

    def build_static_pinned_lines(
        self,
        role: str,
        active_workbook_keys: set[str] | frozenset[str] | None = None,
        *,
        now: datetime | None = None,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Returns immutable (lines, entry_ids) for pinned rules in the static prefix."""
        pinned = self.get_pinned_for_role(
            role=role,
            active_workbook_keys=active_workbook_keys,
            now=now,
        )
        if not pinned:
            return (), ()
        lines = (
            "",
            "[ADMIN-PINNED INSTITUTIONAL RULES (ALWAYS APPLY)]:",
            (
                "Follow these Admin-verified rules consistently. For live numeric "
                "census counts, compute exact numbers from "
                "[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS] while applying these "
                "definitions and interpretation rules."
            ),
            *(_format_knowledge_entry_line(item) for item in pinned),
        )
        return lines, tuple(item.id for item in pinned)

    def retrieve_dynamic_matches(
        self,
        query: str,
        role: str,
        active_workbook_keys: set[str] | frozenset[str] | None = None,
        *,
        limit: int = MAX_DYNAMIC_KNOWLEDGE_MATCHES,
        min_score: float = DEFAULT_MIN_MATCH_SCORE,
        now: datetime | None = None,
    ) -> list[tuple[float, VerifiedKnowledgeItem]]:
        """Retrieves top non-pinned RBAC-permitted entries matching the query."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        lowered_wb_keys = frozenset(
            k.strip().lower().lstrip("@")
            for k in (active_workbook_keys or ())
            if k.strip()
        )
        permitted = filter_knowledge_for_role(
            self.get_cached_entries(),
            role=role,
            active_workbook_keys=lowered_wb_keys,
            now=now,
        )
        candidates = [item for item in permitted if not item.is_pinned]
        if not candidates:
            return []

        q_tokens = tokenize_with_concepts(cleaned_query)
        q_terms = frozenset(_norm_token_set(cleaned_query))
        if not q_terms and not q_tokens:
            return []
        df_counts: Counter[str] = Counter()
        total_dl = 0.0
        for cand in candidates:
            c_toks = tokenize_with_concepts(
                f"{cand.title} {cand.title} {cand.question_pattern} {cand.question_pattern} {cand.verified_answer}"
            )
            total_dl += float(len(c_toks)) or 1.0
            for ut in set(c_toks):
                df_counts[ut] += 1
        n_cands = max(1, len(candidates))
        cand_idf = {
            tok: math.log(1.0 + (n_cands - df + 0.5) / (df + 0.5))
            for tok, df in df_counts.items()
        }

        sparse_ctx = _QueryMatchContext(
            cleaned_query=cleaned_query,
            terms=q_terms,
            phonetic_terms=frozenset(
                phonetic_name_skeleton(t) for t in q_terms if len(t) >= 4
            ),
            q_counts=Counter(q_tokens),
            vector=_l2_unit_vector(q_tokens),
            trigrams=char_trigram_vector(cleaned_query),
            dense_vec=(),
            idf=cand_idf,
            avg_doc_len=(total_dl / n_cands) if total_dl > 0 else 1.0,
            active_wb_keys=lowered_wb_keys,
        )
        local_scored = [
            (_score_entry_against_context(sparse_ctx, item), idx, item)
            for idx, item in enumerate(candidates)
        ]
        top_local = max((s for s, _, _ in local_scored), default=0.0)

        # Gate network dense embeddings: skip HTTP embed call on trivial greetings or decisive local BM25F hits
        if len(q_terms) >= 2 and top_local < 12.0:
            q_dense = get_query_dense_embedding(cleaned_query)
            if q_dense:
                cand_dense_vecs = get_batch_dense_embeddings(
                    [
                        (
                            f"{c.title} {c.question_pattern}".strip()
                            or c.verified_answer[:160]
                        )[:512]
                        for c in candidates
                    ]
                )
                match_ctx = replace(sparse_ctx, dense_vec=q_dense)
                scored = [
                    (score, item)
                    for idx, item in enumerate(candidates)
                    if (
                        score := _score_entry_against_context(
                            match_ctx,
                            item,
                            cand_dense_vecs[idx] if idx < len(cand_dense_vecs) else (),
                        )
                    )
                    >= min_score
                ]
            else:
                scored = [(s, item) for s, _, item in local_scored if s >= min_score]
        else:
            scored = [(s, item) for s, _, item in local_scored if s >= min_score]
        scored.sort(key=lambda pair: (-pair[0], pair[1].id))
        return scored[:limit]

    def explain_query_diagnostics(
        self,
        query: str,
        role: str,
        active_workbook_keys: set[str] | frozenset[str] | None = None,
        *,
        matched_ids: set[str] | frozenset[str] = frozenset(),
        pinned_ids: set[str] | frozenset[str] = frozenset(),
        limit: int = 6,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Explains in plain English why non-firing rules were skipped or scored below threshold."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []
        norm_role = (role or "user").strip().lower()
        allowed_scopes = _ALLOWED_SCOPES_BY_ROLE.get(
            norm_role, _ALLOWED_SCOPES_BY_ROLE["user"]
        )
        lowered_wb_keys = frozenset(
            k.strip().lower().lstrip("@")
            for k in (active_workbook_keys or ())
            if k.strip()
        )
        ref_now = _as_utc(now) or _utc_now()
        q_tokens = tokenize_with_concepts(cleaned_query)
        q_terms = frozenset(_norm_token_set(cleaned_query))
        all_entries = self.get_cached_entries()
        if not all_entries:
            return []

        df_counts: Counter[str] = Counter()
        total_dl = 0.0
        for cand in all_entries:
            c_toks = tokenize_with_concepts(
                f"{cand.title} {cand.title} {cand.question_pattern} {cand.question_pattern} {cand.verified_answer}"
            )
            total_dl += float(len(c_toks)) or 1.0
            for ut in set(c_toks):
                df_counts[ut] += 1
        n_cands = max(1, len(all_entries))
        cand_idf = {
            tok: math.log(1.0 + (n_cands - df + 0.5) / (df + 0.5))
            for tok, df in df_counts.items()
        }
        sparse_ctx = _QueryMatchContext(
            cleaned_query=cleaned_query,
            terms=q_terms,
            phonetic_terms=frozenset(
                phonetic_name_skeleton(t) for t in q_terms if len(t) >= 4
            ),
            q_counts=Counter(q_tokens),
            vector=_l2_unit_vector(q_tokens),
            trigrams=char_trigram_vector(cleaned_query),
            dense_vec=(),
            idf=cand_idf,
            avg_doc_len=(total_dl / n_cands) if total_dl > 0 else 1.0,
            active_wb_keys=lowered_wb_keys,
        )

        diagnostics: list[tuple[float, dict[str, Any]]] = []
        for item in all_entries:
            if item.id in matched_ids or item.id in pinned_ids:
                continue
            raw_score = _score_entry_against_context(sparse_ctx, item)
            wb_scope = item.workbook_scope.strip().lower().lstrip("@")
            item_scope = (item.access_scope or "user").strip().lower()
            reason_code = ""
            reason_text = ""

            if not item.is_active:
                reason_code = "paused"
                reason_text = "Rule is currently paused (toggle Active on to enable)."
            elif item.is_expired(ref_now):
                exp_str = item.expires_at.strftime("%Y-%m-%d") if item.expires_at else "past date"
                reason_code = "expired"
                reason_text = f"Rule expired on {exp_str} — clear or extend its expiry date."
            elif item_scope not in allowed_scopes:
                reason_code = "rbac_blocked"
                reason_text = f"Hidden from {norm_role.title()} role (rule visibility is set to {item_scope.title()})."
            elif wb_scope and wb_scope not in lowered_wb_keys:
                reason_code = "workbook_scope"
                reason_text = f"Scoped only to @{item.workbook_scope} — select that sheet or switch scope to Global."
            elif item.is_pinned:
                reason_code = "pin_limit"
                reason_text = f"Over the {MAX_PINNED_RULES_IN_PROMPT}-rule pinned limit — unpin an older rule."
            elif raw_score > 0.4:
                reason_code = "low_score"
                reason_text = (
                    f"Partial match (score {raw_score:.1f} < {DEFAULT_MIN_MATCH_SCORE:.1f}) — "
                    "add keywords from this question to Trigger Keywords or pin the rule."
                )
            else:
                continue

            if reason_code in {"paused", "expired", "rbac_blocked", "workbook_scope"} and raw_score < 1.2:
                continue

            diagnostics.append(
                (
                    raw_score,
                    {
                        "score": raw_score,
                        "reason_code": reason_code,
                        "reason": reason_text,
                        "entry": item.to_dict(),
                    },
                )
            )
        diagnostics.sort(key=lambda pair: (-pair[0], pair[1]["entry"]["id"]))
        return [d for _, d in diagnostics[:limit]]

    def build_dynamic_knowledge_lines(
        self,
        query: str,
        role: str,
        active_workbook_keys: set[str] | frozenset[str] | None = None,
        *,
        now: datetime | None = None,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Returns immutable (lines, entry_ids) for query-matched rules in the suffix."""
        matches = self.retrieve_dynamic_matches(
            query=query,
            role=role,
            active_workbook_keys=active_workbook_keys,
            now=now,
        )
        if not matches:
            return (), ()
        lines = (
            "",
            (
                "[ADMIN-VERIFIED CORRECTIONS & INSTITUTIONAL RULES "
                "(HIGHEST PRIORITY FOR POLICIES, DEFINITIONS & INTERPRETATION)]:"
            ),
            (
                "These answers and rules were explicitly verified by a TRCLU Admin. "
                "Prefer them over generic assumptions or earlier guesses. Never "
                "override live deterministic Python census counts with stale fixed "
                "numbers; apply rules to interpret live sheet data."
            ),
            *(_format_knowledge_entry_line(item) for _, item in matches),
        )
        return lines, tuple(item.id for _, item in matches)

    def find_similar_entries(
        self,
        probe: KnowledgeConflictProbe,
        *,
        threshold: float = DEFAULT_CONFLICT_THRESHOLD,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Detects semantically overlapping active rules to avoid contradictions."""
        probe_text = (
            f"{probe.title} {probe.question_pattern} {probe.verified_answer}"
        ).strip()
        if not probe_text:
            return []

        probe_vec = _l2_unit_vector(tokenize_with_concepts(probe_text))
        probe_key = (
            f"{probe.title} {probe.question_pattern}".strip() or probe_text[:160]
        )
        probe_tri = char_trigram_vector(probe_key)
        target_wb = probe.workbook_scope.strip().lower().lstrip("@")

        matches: list[tuple[float, VerifiedKnowledgeItem]] = []
        for item in self.get_cached_entries():
            if probe.exclude_id and item.id == probe.exclude_id:
                continue
            if not item.is_active or item.is_expired():
                continue
            item_wb = item.workbook_scope.strip().lower().lstrip("@")
            if target_wb and item_wb and target_wb != item_wb:
                continue

            item_text = (
                f"{item.title} {item.question_pattern} {item.verified_answer}"
            )
            item_vec = _l2_unit_vector(tokenize_with_concepts(item_text))
            item_key = (
                f"{item.title} {item.question_pattern}".strip()
                or item.verified_answer[:160]
            )
            sim = (sparse_cosine_similarity(probe_vec, item_vec) * 0.65) + (
                sparse_cosine_similarity(probe_tri, char_trigram_vector(item_key))
                * 0.35
            )
            if sim >= threshold:
                matches.append((sim, item))

        matches.sort(key=lambda pair: (-pair[0], pair[1].id))
        return [
            {
                "id": item.id,
                "title": item.title,
                "entry_type": item.entry_type,
                "question_pattern": item.question_pattern,
                "verified_answer": item.verified_answer,
                "workbook_scope": item.workbook_scope,
                "access_scope": item.access_scope,
                "is_pinned": item.is_pinned,
                "expires_at": (
                    item.expires_at.isoformat() if item.expires_at else None
                ),
                "similarity": round(sim * 100.0, 1),
            }
            for sim, item in matches[:limit]
        ]

    def record_usage(
        self,
        db_bind: Any,
        entry_ids: Sequence[str],
    ) -> None:
        """Atomically increments usage_count in DB before updating in-memory cache."""
        unique_ids = list(dict.fromkeys(eid for eid in entry_ids if eid))
        if not unique_ids:
            return
        now = _utc_now()
        if db_bind is not None:
            try:
                with Session(bind=db_bind) as write_db:
                    write_db.query(VerifiedKnowledge).filter(
                        VerifiedKnowledge.id.in_(unique_ids)
                    ).update(
                        {
                            VerifiedKnowledge.usage_count: (
                                VerifiedKnowledge.usage_count + 1
                            ),
                            VerifiedKnowledge.last_used_at: now,
                            VerifiedKnowledge.updated_at: (
                                VerifiedKnowledge.updated_at
                            ),
                        },
                        synchronize_session=False,
                    )
                    write_db.commit()
            except SQLAlchemyError as exc:
                logger.warning(
                    "Failed to persist verified knowledge usage telemetry: %s",
                    exc,
                )
                return

        id_set = set(unique_ids)
        with self._lock:
            self._entries = tuple(
                replace(item, usage_count=item.usage_count + 1, last_used_at=now)
                if item.id in id_set
                else item
                for item in self._entries
            )


knowledge_service = KnowledgeService()
