"""Streaming hidden follow-up extractor and strict Python RBAC + anti-repetition follow-up filter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import re
from typing import TYPE_CHECKING, Any

from app.semantic_rag import char_trigram_similarity

if TYPE_CHECKING:
    from app.sheets_service import SheetService, UserSheetAccessPolicy

FOLLOWUP_MARKER_PREFIX = "<!--FOLLOWUPS:"
FOLLOWUP_DIRECTIVE = (
    "\n\n[ANSWER-BASED FOLLOW-UP QUESTIONS]:\n"
    "After finishing your complete answer, on a new final line append ONLY a single hidden HTML comment:\n"
    '<!--FOLLOWUPS:["Follow-up question 1?","Follow-up question 2?"]-->\n'
    "Rules: Provide 2 to 3 short, natural follow-up questions strictly grounded in the specific facts, "
    "programs, policies, or metrics in the answer you just wrote. NEVER repeat or rephrase what the user "
    "already asked. Match the user's language (English or Tagalog/Taglish). NEVER mention restricted sheets, "
    "unpermitted workbooks, or hidden client/patient names. For brief greetings, refusals, or turns with no "
    "useful next question, output <!--FOLLOWUPS:[]-->."
)

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_MENTION_RE = re.compile(r"(?<![\w.])@[a-zA-Z0-9_-]+")
_UNSAFE_CHIP_RE = re.compile(
    r"(?:```|<!--|-->|<script|</|\[redacted\]|_anon_person_id)",
    re.IGNORECASE,
)
_NO_SHEET_BLOCKED_RE = re.compile(
    r"\b(?:dashboard|connected\s+(?:google\s+)?sheets?|permitted\s+(?:google\s+)?sheets?|"
    r"workbook|spreadsheet|census\s+sheet)\b",
    re.IGNORECASE,
)
_NAME_REQUEST_RE = re.compile(
    r"\b(?:list\s+(?:all\s+)?(?:the\s+)?(?:client|patient|resident)?\s*names?|"
    r"(?:client|patient|resident)\s+names?|show\s+(?:the\s+)?names?|"
    r"pangalan\s+ng|ilista\s+ang\s+(?:mga\s+)?pangalan)\b",
    re.IGNORECASE,
)
_NAMES_ONLY_BLOCKED_RE = re.compile(
    r"\b(?:dashboard|bar\s+chart|pie\s+chart|line\s+chart|sex|gender|province|age|occupancy|duplicate)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "from", "with", "what", "who", "how", "many", "much",
        "show", "list", "all", "are", "was", "were", "will", "can", "you", "this",
        "that", "have", "has", "had", "does", "did", "there", "their", "they",
        "please", "give", "tell", "about", "explain", "into", "when", "where",
        "which", "why", "only", "make", "some", "any", "not", "but", "our", "your",
        "ang", "mga", "ano", "anong", "saan", "paano", "ilan", "ilang", "para",
        "may", "ung", "yung", "ito", "iyan", "iyon", "nang", "kung",
        "client", "clients", "patient", "patients", "record", "records", "sheet", "sheets",
    }
)


def _content_tokens(text: str) -> frozenset[str]:
    stripped = _MENTION_RE.sub("", (text or "").lower())
    return frozenset(
        tok
        for tok in _TOKEN_RE.findall(stripped)
        if tok not in _STOPWORDS
    )


def _parse_followup_json(marker_text: str) -> tuple[str, ...]:
    """Parses a JSON string array from the hidden <!--FOLLOWUPS:[...]--> payload."""
    body = marker_text
    if body.startswith(FOLLOWUP_MARKER_PREFIX):
        body = body[len(FOLLOWUP_MARKER_PREFIX) :]
    body = body.strip()
    end_idx = body.find("-->")
    if end_idx != -1:
        body = body[:end_idx].strip()
    start_arr = body.find("[")
    if start_arr == -1:
        return ()
    arr_str = body[start_arr:]
    end_arr = arr_str.rfind("]")
    if end_arr != -1:
        arr_str = arr_str[: end_arr + 1]
    else:
        # Recover partial JSON array if closing bracket was truncated at token boundary
        last_quote = arr_str.rfind('"')
        if last_quote > 0:
            arr_str = arr_str[: last_quote + 1].rstrip(", ") + "]"
        else:
            return ()
    try:
        parsed = json.loads(arr_str)
    except (ValueError, TypeError):
        return ()
    if not isinstance(parsed, list):
        return ()
    cleaned: list[str] = []
    for item in parsed:
        if isinstance(item, str):
            val = " ".join(item.split()).strip(" -•*\"'")
            if val:
                cleaned.append(val)
    return tuple(cleaned[:4])


def _trailing_prefix_hold_len(buffer: str) -> int:
    """Returns the length of the longest suffix of `buffer` that is a prefix of FOLLOWUP_MARKER_PREFIX."""
    max_check = min(len(buffer), len(FOLLOWUP_MARKER_PREFIX) - 1)
    for length in range(max_check, 0, -1):
        if buffer.endswith(FOLLOWUP_MARKER_PREFIX[:length]):
            return length
    return 0


@dataclass(slots=True)
class StreamingFollowupStripper:
    """Zero-flicker streaming buffer that strips <!--FOLLOWUPS:[...]--> from SSE text and extracts parsed chips."""

    _buffer: str = ""
    _in_marker: bool = False
    _marker_buf: str = ""
    saw_marker: bool = False
    extracted_followups: tuple[str, ...] = ()

    def process_chunk(self, chunk: str) -> str:
        """Processes one streamed text chunk, emitting only clean visible answer text."""
        if not chunk:
            return ""
        if self._in_marker:
            self._marker_buf += chunk
            return ""
        self._buffer += chunk
        marker_idx = self._buffer.find(FOLLOWUP_MARKER_PREFIX)
        if marker_idx != -1:
            visible = self._buffer[:marker_idx].rstrip(" \t\r\n")
            self._marker_buf = self._buffer[marker_idx:]
            self._buffer = ""
            self._in_marker = True
            self.saw_marker = True
            return visible
        hold = _trailing_prefix_hold_len(self._buffer)
        if hold > 0:
            emit = self._buffer[:-hold]
            self._buffer = self._buffer[-hold:]
            return emit
        emit = self._buffer
        self._buffer = ""
        return emit

    def flush(self) -> str:
        """Flushes any remaining visible tail and parses extracted follow-ups if a marker was seen."""
        if self._in_marker:
            self.extracted_followups = _parse_followup_json(self._marker_buf)
            self._marker_buf = ""
            self._buffer = ""
            return ""
        tail = self._buffer
        self._buffer = ""
        return tail


def strip_followup_marker(text: str) -> tuple[str, tuple[str, ...]]:
    """Strips <!--FOLLOWUPS:[...]--> from a complete text string and returns (clean_text, followups)."""
    stripper = StreamingFollowupStripper()
    visible = stripper.process_chunk(text or "") + stripper.flush()
    return visible.rstrip(), stripper.extracted_followups


def _is_prompt_repeat(candidate: str, prompt: str, prompt_tokens: frozenset[str]) -> bool:
    cand_low = candidate.strip().lower().rstrip(" ?!.")
    prompt_low = (prompt or "").strip().lower().rstrip(" ?!.")
    if not cand_low or cand_low == prompt_low:
        return True
    if len(cand_low) >= 12 and len(prompt_low) >= 12:
        if char_trigram_similarity(cand_low, prompt_low) >= 0.72:
            return True
    cand_tokens = _content_tokens(cand_low)
    if not cand_tokens or not prompt_tokens:
        return False
    shared = len(cand_tokens & prompt_tokens)
    overlap_ratio = shared / len(cand_tokens)
    if overlap_ratio >= 0.55:
        return True
    if shared >= 3 and overlap_ratio >= 0.45:
        return True
    return False


def filter_followups_for_answer(
    *,
    candidates: Sequence[str],
    prompt: str,
    answer_text: str,
    role: str,
    svc: SheetService,
    access_policy: UserSheetAccessPolicy | None = None,
    max_items: int = 3,
) -> list[str]:
    """Filters follow-up questions to enforce Python-first RBAC, zero name leakage, and non-repetition."""
    del answer_text  # reserved for future relevance scoring; caller supplies answer-grounded candidates
    if not candidates:
        return []

    is_non_admin = bool(
        (access_policy is not None and not access_policy.is_admin)
        or (access_policy is None and (role or "user").strip().lower() != "admin")
    )
    safe_wbs = svc.get_workbooks_for_role(role=role, access_policy=access_policy)
    has_any_sheets = bool(safe_wbs)
    all_names_only = has_any_sheets and all(bool(wb.get("_namesOnly")) for wb in safe_wbs)
    any_names_redacted = any(bool(wb.get("_namesRedacted")) for wb in safe_wbs)
    redaction_re = (
        svc.get_output_redaction_regex(role, access_policy=access_policy)
        if is_non_admin
        else None
    )

    prompt_tokens = _content_tokens(prompt)
    result: list[str] = []
    seen_lower: set[str] = set()

    for raw in candidates:
        chip = " ".join(str(raw or "").split()).strip(" -•*\"'")
        if len(chip) < 10 or len(chip) > 120:
            continue
        if _UNSAFE_CHIP_RE.search(chip):
            continue
        if _is_prompt_repeat(chip, prompt, prompt_tokens):
            continue
        if is_non_admin:
            if not has_any_sheets and (
                _MENTION_RE.search(chip) or _NO_SHEET_BLOCKED_RE.search(chip)
            ):
                continue
            if svc.find_unpermitted_requested_targets(chip, (), safe_wbs):
                continue
            if redaction_re is not None and redaction_re.search(chip):
                continue
            if any_names_redacted and _NAME_REQUEST_RE.search(chip):
                continue
            if all_names_only and _NAMES_ONLY_BLOCKED_RE.search(chip):
                continue

        key = chip.lower().rstrip(" ?!.")
        if key in seen_lower:
            continue
        seen_lower.add(key)
        result.append(chip)
        if len(result) >= max_items:
            break
    return result
