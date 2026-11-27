"""RBAC-filtered Admin reference document uploader (PDF, DOCX, TXT, MD) and live retriever."""

from __future__ import annotations

from dataclasses import dataclass
import io
import logging
from pathlib import Path
import re
import threading
from typing import Any

from sqlalchemy.orm import Session

from app.ml_types import sanitize_cell_label
from app.models import UploadedReferenceDoc
from app.semantic_rag import tokenize_with_concepts

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB hard cap
MAX_EXTRACTED_CHARS = 120_000
CHUNK_SIZE_CHARS = 1800
CHUNK_OVERLAP_CHARS = 200
MAX_CHUNKS_PER_DOC = 60
ALLOWED_EXTENSIONS = frozenset({".pdf", ".docx", ".txt", ".md"})
_ROLE_RANK = {"user": 0, "staff": 1, "admin": 2}
_WORD_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "from", "with", "that", "this", "are", "was",
        "were", "have", "has", "had", "what", "when", "where", "which", "who",
        "how", "can", "will", "not", "all", "any", "into", "about", "your",
        "our", "their", "they", "you", "does", "did", "been", "being", "than",
    }
)


@dataclass(frozen=True, slots=True)
class ReferenceDocChunk:
    """Single searchable text chunk belonging to an Admin-uploaded reference document."""

    doc_id: str
    title: str
    filename: str
    access_scope: str
    chunk_index: int
    content: str
    tokens: frozenset[str]


@dataclass(frozen=True, slots=True)
class UploadedDocItem:
    """Immutable in-memory snapshot of an Admin-uploaded reference document."""

    id: str
    title: str
    filename: str
    content_type: str
    access_scope: str
    is_active: bool
    extracted_text: str
    chunk_count: int
    uploaded_by: str
    created_at: str | None
    chunks: tuple[ReferenceDocChunk, ...]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "filename": self.filename,
            "content_type": self.content_type,
            "access_scope": self.access_scope,
            "is_active": self.is_active,
            "chunk_count": self.chunk_count,
            "char_count": len(self.extracted_text),
            "preview": self.extracted_text[:280],
            "uploaded_by": self.uploaded_by,
            "created_at": self.created_at,
        }


def sanitize_upload_filename(raw_name: str) -> str:
    """Strips directory segments and unsafe characters from an uploaded filename."""
    base = Path(raw_name or "document.txt").name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", base).strip(" ._")
    return cleaned[:160] or "document.txt"


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    """Safely extracts plain text from PDF, DOCX, TXT, or MD bytes."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("File exceeds the 5 MB upload limit.")

    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Unsupported file type. Allowed formats: PDF (.pdf), Word (.docx), Text (.txt), Markdown (.md)."
        )

    extracted = ""
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages[:150]):
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            if txt.strip():
                pages.append(f"[Page {idx + 1}]\n{txt.strip()}")
        extracted = "\n\n".join(pages)
    elif ext == ".docx":
        import docx

        document = docx.Document(io.BytesIO(raw_bytes))
        blocks: list[str] = []
        for para in document.paragraphs:
            if para.text and para.text.strip():
                blocks.append(para.text.strip())
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    blocks.append(" | ".join(cells))
        extracted = "\n".join(blocks)
    else:
        extracted = raw_bytes.decode("utf-8", errors="replace")

    normalized = extracted.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized).strip()
    if len(normalized) < 10:
        raise ValueError(
            "Could not extract readable text from this file (scanned image PDFs without text layer are not supported)."
        )
    return normalized[:MAX_EXTRACTED_CHARS]


def _chunk_text(
    *,
    doc_id: str,
    title: str,
    filename: str,
    access_scope: str,
    text: str,
) -> tuple[ReferenceDocChunk, ...]:
    if not text:
        return ()
    chunks: list[ReferenceDocChunk] = []
    pos = 0
    idx = 0
    total = len(text)
    step = max(200, CHUNK_SIZE_CHARS - CHUNK_OVERLAP_CHARS)
    while pos < total and idx < MAX_CHUNKS_PER_DOC:
        piece = text[pos : pos + CHUNK_SIZE_CHARS].strip()
        if piece:
            tok_set = frozenset(
                t
                for t in _WORD_RE.findall(f"{title} {piece}".lower())
                if t not in _STOPWORDS
            ) | frozenset(tokenize_with_concepts(f"{title} {piece[:400]}"))
            chunks.append(
                ReferenceDocChunk(
                    doc_id=doc_id,
                    title=title,
                    filename=filename,
                    access_scope=access_scope,
                    chunk_index=idx,
                    content=piece,
                    tokens=tok_set,
                )
            )
            idx += 1
        if pos + CHUNK_SIZE_CHARS >= total:
            break
        pos += step
    return tuple(chunks)


class UploadedDocsService:
    """Thread-safe in-memory RBAC index over Admin-uploaded reference documents."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._docs: tuple[UploadedDocItem, ...] = ()
        self._hydrated = False
        self._version = 0

    def is_hydrated(self) -> bool:
        with self._lock:
            return self._hydrated

    def get_cache_version(self) -> int:
        with self._lock:
            return self._version

    def reset_in_memory_state(self) -> None:
        with self._lock:
            self._docs = ()
            self._hydrated = False
            self._version += 1

    def sync_from_db(self, db: Session) -> tuple[UploadedDocItem, ...]:
        rows = (
            db.query(UploadedReferenceDoc)
            .order_by(UploadedReferenceDoc.created_at.desc())
            .all()
        )
        items: list[UploadedDocItem] = []
        for row in rows:
            chunks = _chunk_text(
                doc_id=row.id,
                title=row.title,
                filename=row.filename,
                access_scope=row.access_scope,
                text=row.extracted_text,
            )
            items.append(
                UploadedDocItem(
                    id=row.id,
                    title=row.title,
                    filename=row.filename,
                    content_type=row.content_type,
                    access_scope=row.access_scope,
                    is_active=bool(row.is_active),
                    extracted_text=row.extracted_text,
                    chunk_count=len(chunks),
                    uploaded_by=row.uploaded_by,
                    created_at=row.created_at.isoformat() if row.created_at else None,
                    chunks=chunks,
                )
            )
        frozen = tuple(items)
        with self._lock:
            self._docs = frozen
            self._hydrated = True
            self._version += 1
        return frozen

    def list_docs(self) -> tuple[UploadedDocItem, ...]:
        with self._lock:
            return self._docs

    def retrieve_for_role(
        self,
        query: str,
        role: str,
        *,
        max_chunks: int = 2,
        max_chars_per_chunk: int = 2000,
    ) -> tuple[str, tuple[str, ...]]:
        """Returns RBAC-filtered prompt excerpts from uploaded reference documents."""
        with self._lock:
            docs = self._docs
        if not docs or not (query or "").strip():
            return "", ()

        caller_rank = _ROLE_RANK.get((role or "user").strip().lower(), 0)
        q_tokens = {
            t for t in _WORD_RE.findall(query.lower()) if t not in _STOPWORDS
        } | set(tokenize_with_concepts(query))
        if not q_tokens:
            return "", ()

        scored: list[tuple[float, ReferenceDocChunk]] = []
        q_low = query.lower()
        for doc in docs:
            if not doc.is_active:
                continue
            doc_rank = _ROLE_RANK.get((doc.access_scope or "admin").strip().lower(), 2)
            if caller_rank < doc_rank:
                continue
            title_low = doc.title.lower()
            title_bonus = 3.0 if (len(title_low) >= 4 and title_low in q_low) else 0.0
            for ch in doc.chunks:
                overlap = len(q_tokens & ch.tokens)
                if overlap == 0 and title_bonus == 0.0:
                    continue
                score = float(overlap) + title_bonus
                if score >= 2.0:
                    scored.append((score, ch))

        if not scored:
            return "", ()
        scored.sort(key=lambda item: (-item[0], item[1].chunk_index))
        chosen = scored[:max_chunks]
        lines = ["[ADMIN-UPLOADED DOH-TRCLU REFERENCE DOCUMENTS (RBAC-FILTERED)]:"]
        doc_ids: list[str] = []
        for _score, ch in chosen:
            safe_title = sanitize_cell_label(ch.title, 100)
            safe_file = sanitize_cell_label(ch.filename, 100)
            excerpt = ch.content[:max_chars_per_chunk]
            lines.append(
                f"--- Uploaded Reference: {safe_title} ({safe_file}) ---\n{excerpt}"
            )
            marker = f"uploaded_doc:{ch.doc_id}"
            if marker not in doc_ids:
                doc_ids.append(marker)
        return "\n\n".join(lines), tuple(doc_ids)


reference_docs_service = UploadedDocsService()
