"""Shared immutable adapter types, protocols, and prompt-injection sanitizers for ML & RAG engines."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Any, Callable, Protocol, Sequence, TypeVar

_CONTROL_CHARS_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]+"
)
_WHITESPACE_RE = re.compile(r"\s+")


def sanitize_cell_label(value: Any, max_len: int = 0) -> str:
    """Strips control, zero-width, and bidi override characters, collapses whitespace, and bounds length."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(value or ""))
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_len > 0 and len(cleaned) > max_len:
        return f"{cleaned[: max_len - 1].rstrip()}…"
    return cleaned


class CorpusSectionLike(Protocol):
    """Structural protocol for reference corpus sections."""

    @property
    def id(self) -> str: ...

    @property
    def title(self) -> str: ...

    @property
    def keywords(self) -> str: ...

    @property
    def content(self) -> str: ...


TSection = TypeVar("TSection", bound=CorpusSectionLike)


class InstitutionalDbSpecLike(Protocol):
    """Structural protocol for matched DOH-TRCLU institutional database specs."""

    @property
    def db_number(self) -> int: ...

    @property
    def canonical_name(self) -> str: ...


@dataclass(frozen=True, slots=True)
class SheetAnalyticsAdapters:
    """Bundles pure parsing/normalization helpers so ML functions require <= 4 parameters."""

    parse_date: Callable[[str], date | None]
    parse_float: Callable[[str], float | None]
    norm_name: Callable[[str], str]
    norm_sex: Callable[[str], str]
    non_empty: Callable[[str], bool]
    compact_label: Callable[[str, int], str]
    is_helper_col: Callable[[str], bool]
    is_summary_row: Callable[[dict[str, str], Sequence[str]], bool]
    find_name_cols: Callable[[list[str]], list[str]]
    match_db: Callable[[str, str, Sequence[str], Sequence[str]], InstitutionalDbSpecLike | None]
    cat_hints: tuple[str, ...]
