"""Persistent SQLite/PostgreSQL cache adapter for Gemini dense vector embeddings."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import logging

from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import DenseEmbeddingCache

logger = logging.getLogger(__name__)
_SQL_IN_CHUNK_SIZE = 400


def make_embedding_cache_key(model_name: str, normalized_text: str) -> str:
    """Computes a deterministic SHA-256 primary key for a (model, normalized_text) pair."""
    payload = f"{model_name}::{normalized_text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_persisted_embeddings(
    db: Session,
    *,
    model_name: str = "gemini-embedding-001",
    limit: int = 512,
    corpus_only: bool = True,
) -> list[tuple[str, tuple[float, ...]]]:
    """Loads persisted dense embedding vectors ordered oldest-to-newest for MRU cache hydration."""
    try:
        query = db.query(DenseEmbeddingCache).filter(
            DenseEmbeddingCache.model_name == model_name
        )
        if corpus_only:
            query = query.filter(DenseEmbeddingCache.corpus_signature != "")
        rows = (
            query.order_by(DenseEmbeddingCache.updated_at.desc())
            .limit(limit)
            .all()
        )
    except SQLAlchemyError as exc:
        logger.debug("Dense embedding cache read skipped: %s", exc)
        return []

    loaded: list[tuple[str, tuple[float, ...]]] = []
    # Reverse so oldest is inserted first and newest lands at the MRU end of OrderedDict
    for row in reversed(rows):
        try:
            raw_vec = json.loads(row.vector_json or "[]")
            if isinstance(raw_vec, list) and raw_vec:
                loaded.append((str(row.cache_key), tuple(float(x) for x in raw_vec)))
        except (TypeError, ValueError):
            continue
    return loaded


def load_persisted_embeddings_by_keys(
    db_bind: Engine | Connection | None,
    keys: Sequence[str],
    *,
    model_name: str = "gemini-embedding-001",
) -> dict[str, tuple[float, ...]]:
    """Fetches specific cache keys from SQLite/PostgreSQL on RAM LRU miss (chunked for SQLite safety)."""
    if db_bind is None or not keys:
        return {}
    unique_keys = list(dict.fromkeys(keys))
    found: dict[str, tuple[float, ...]] = {}
    try:
        with Session(bind=db_bind) as db:
            for start in range(0, len(unique_keys), _SQL_IN_CHUNK_SIZE):
                chunk = unique_keys[start : start + _SQL_IN_CHUNK_SIZE]
                rows = (
                    db.query(DenseEmbeddingCache)
                    .filter(
                        DenseEmbeddingCache.model_name == model_name,
                        DenseEmbeddingCache.cache_key.in_(chunk),
                    )
                    .all()
                )
                for row in rows:
                    try:
                        raw_vec = json.loads(row.vector_json or "[]")
                        if isinstance(raw_vec, list) and raw_vec:
                            found[str(row.cache_key)] = tuple(float(x) for x in raw_vec)
                    except (TypeError, ValueError):
                        continue
    except SQLAlchemyError as exc:
        logger.debug("Dense embedding DB key lookup skipped: %s", exc)
    return found


def persist_embeddings_batch(
    db_bind: Engine | Connection | None,
    items: Sequence[tuple[str, str, tuple[float, ...]]],
    *,
    model_name: str = "gemini-embedding-001",
) -> int:
    """Deduplicates and conflict-safely upserts (cache_key, corpus_signature, vector) into DenseEmbeddingCache."""
    if db_bind is None or not items:
        return 0
    deduped: dict[str, tuple[str, tuple[float, ...]]] = {}
    for cache_key, corpus_sig, vec in items:
        if cache_key and vec:
            deduped[cache_key] = (str(corpus_sig or "")[:64], vec)
    if not deduped:
        return 0

    written = 0
    ordered_keys = list(deduped.keys())
    try:
        with Session(bind=db_bind) as db:
            for start in range(0, len(ordered_keys), _SQL_IN_CHUNK_SIZE):
                chunk_keys = ordered_keys[start : start + _SQL_IN_CHUNK_SIZE]
                existing_map = {
                    row.cache_key: row
                    for row in db.query(DenseEmbeddingCache)
                    .filter(DenseEmbeddingCache.cache_key.in_(chunk_keys))
                    .all()
                }
                for ckey in chunk_keys:
                    corpus_sig, vec = deduped[ckey]
                    encoded = json.dumps([round(v, 6) for v in vec])
                    existing = existing_map.get(ckey)
                    if existing is not None:
                        existing.vector_json = encoded
                        existing.corpus_signature = corpus_sig
                        written += 1
                        continue
                    try:
                        with db.begin_nested():
                            row = DenseEmbeddingCache(
                                cache_key=ckey,
                                model_name=model_name,
                                corpus_signature=corpus_sig,
                                vector_json=encoded,
                            )
                            db.add(row)
                            db.flush()
                            existing_map[ckey] = row
                            written += 1
                    except IntegrityError:
                        # Concurrent worker inserted the same key; safely update it instead of failing batch
                        existing_now = (
                            db.query(DenseEmbeddingCache)
                            .filter(DenseEmbeddingCache.cache_key == ckey)
                            .first()
                        )
                        if existing_now is not None:
                            existing_now.vector_json = encoded
                            existing_now.corpus_signature = corpus_sig
                            written += 1
            db.commit()
    except SQLAlchemyError as exc:
        logger.debug("Dense embedding cache persist skipped: %s", exc)
        return 0
    return written
