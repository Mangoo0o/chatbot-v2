"""Google Sheets integration, multi-tab discovery, TTL caching, and Python-first RBAC filtering."""

from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import html as html_lib
import io
import json
import logging
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import quote

import httpx

from app.config import settings
from app.hamaka_knowledge import (
    HAMAKA_IDENTITY_LINE,
    build_hamaka_knowledge_context,
    is_about_hamaka_query,
    retrieve_reference_context,
)

logger = logging.getLogger(__name__)

RESTRICTED_COLUMN_NAMES = frozenset(
    {
        "internal_notes",
        "admin_notes",
        "phi_notes",
        "ssn",
        "billing_code",
        "cost_override",
        "salary",
        "confidential",
        "admin_only",
    }
)

RESTRICTED_TAB_KEYWORDS = (
    "admin",
    "private",
    "billing",
    "payroll",
    "restricted",
    "internal_only",
    "internal_admin",
    "confidential",
)

ROLE_COLUMN_CANDIDATES = (
    "access_level",
    "access_role",
    "role",
    "visibility",
    "permission",
    "tier",
)

_SPREADSHEET_ID_RE = re.compile(r"^[a-zA-Z0-9-_]{15,64}$")
_SPREADSHEET_URL_RE = re.compile(r"/spreadsheets/d/([a-zA-Z0-9-_]+)")
_GID_RE = re.compile(r"[?#&]gid=(\d+)")


def extract_google_spreadsheet_id(raw_url: str) -> str | None:
    """Extracts the spreadsheet ID from a Google Sheets URL or bare ID string."""
    trimmed = raw_url.strip()
    if not trimmed:
        return None
    match = _SPREADSHEET_URL_RE.search(trimmed)
    if match:
        candidate = match.group(1)
        return candidate if _SPREADSHEET_ID_RE.match(candidate) else None
    if _SPREADSHEET_ID_RE.match(trimmed):
        return trimmed
    return None


def extract_google_sheet_gid(raw_url: str) -> str | None:
    """Extracts an optional worksheet gid parameter from a Google Sheets URL."""
    match = _GID_RE.search(raw_url.strip())
    return match.group(1) if match else None


def sanitize_mention_key(raw: str) -> str:
    """Normalizes a workbook title into an @Mention token."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip())
    cleaned = re.sub(r"_(?:[-_])+", "_", cleaned)
    cleaned = re.sub(r"^_+|_+$", "", cleaned)
    return cleaned or "Sheet_Source"


def is_placeholder_workbook_title(title: str, spreadsheet_id: str = "") -> bool:
    """Returns True if a title is blank or an auto-generated Sheet_<id> placeholder."""
    trimmed = (title or "").strip()
    if not trimmed:
        return True
    if spreadsheet_id and trimmed == f"Sheet_{spreadsheet_id[:6]}":
        return True
    return bool(re.match(r"^Sheet_[a-zA-Z0-9_-]{6,}$", trimmed))


def _clean_google_workbook_title(raw_title: str) -> str:
    """Strips Google Sheets / Google Drive suffixes from an HTML <title> tag."""
    unescaped = html_lib.unescape(raw_title or "").strip()
    cleaned = re.sub(
        r"\s*[-–—]\s*Google\s+(?:Drive|Sheets| Docs)\s*$",
        "",
        unescaped,
        flags=re.IGNORECASE,
    ).strip()
    if cleaned.lower() in {"", "google sheets", "google drive", "sign in - google accounts"}:
        return ""
    return cleaned


def _normalize_col_key(raw_key: str) -> str:
    """Normalizes a column header into lowercase snake_case for RBAC checks."""
    return re.sub(r"[\s\-]+", "_", raw_key.strip().lower()).strip("_")


def _is_restricted_column(col_name: str) -> bool:
    norm = _normalize_col_key(col_name)
    if norm in RESTRICTED_COLUMN_NAMES:
        return True
    return norm.startswith(("admin_", "private_", "restricted_", "phi_"))


def _is_restricted_tab_name(tab_name: str) -> bool:
    norm_tab = _normalize_col_key(tab_name)
    if not norm_tab:
        return False
    segments = set(norm_tab.split("_"))
    for kw in RESTRICTED_TAB_KEYWORDS:
        if kw in segments or norm_tab.startswith(f"{kw}_"):
            return True
    return False


def _extract_row_access_role(row: dict[str, Any]) -> str:
    """Extracts normalized row role value even when headers vary in case or spacing."""
    for raw_key, raw_val in row.items():
        if _normalize_col_key(str(raw_key)) in ROLE_COLUMN_CANDIDATES:
            return _normalize_col_key(str(raw_val or ""))
    return ""


_LEVEL_1_ALLOWED_ROW_ROLES = frozenset(
    {"", "user", "public", "all", "standard", "level_1", "lvl_1"}
)
_LEVEL_2_ALLOWED_ROW_ROLES = _LEVEL_1_ALLOWED_ROW_ROLES | frozenset(
    {"staff", "clinician", "clinical", "level_2", "lvl_2"}
)


def filter_records_for_role(
    workbooks: list[dict[str, Any]],
    role: str,
) -> list[dict[str, Any]]:
    """Enforces Python-first RBAC before data ever reaches a Gemini prompt."""
    normalized_role = (role or "user").strip().lower()
    if normalized_role == "admin":
        return copy.deepcopy(workbooks)

    allowed_row_roles = (
        _LEVEL_2_ALLOWED_ROW_ROLES
        if normalized_role == "staff"
        else _LEVEL_1_ALLOWED_ROW_ROLES
    )

    filtered_workbooks: list[dict[str, Any]] = []
    for wb in workbooks:
        scope = _normalize_col_key(str(wb.get("accessScope", "user") or "user"))
        if normalized_role != "staff" and scope != "user":
            continue

        wb_title = str(wb.get("workbookTitle", ""))
        if _is_restricted_tab_name(wb_title):
            continue

        raw_headers: list[str] = list(wb.get("headers", []))
        allowed_headers = [
            h for h in raw_headers if not _is_restricted_column(h)
        ]

        safe_rows: list[dict[str, str]] = []
        for row in wb.get("rows", []):
            row_tab = str(row.get("_Tab", ""))
            if row_tab and _is_restricted_tab_name(row_tab):
                continue

            row_role = _extract_row_access_role(row)
            if row_role not in allowed_row_roles:
                continue

            clean_row: dict[str, str] = {}
            for key, val in row.items():
                if _is_restricted_column(key):
                    continue
                clean_row[key] = str(val)
            safe_rows.append(clean_row)

        raw_tabs: list[str] = [str(t) for t in wb.get("tabNames", [])]
        allowed_tabs = [t for t in raw_tabs if not _is_restricted_tab_name(t)]
        allowed_summary = (
            ", ".join(allowed_tabs) if allowed_tabs else "Primary Tab"
        )

        filtered_wb = {
            **wb,
            "tabNames": allowed_tabs,
            "tabsSummary": allowed_summary,
            "tabCount": max(1, len(allowed_tabs)),
            "headers": allowed_headers,
            "rows": safe_rows,
            "rowCount": len(safe_rows),
        }
        filtered_workbooks.append(filtered_wb)

    return filtered_workbooks


def _parse_csv_text(csv_text: str) -> list[list[str]]:
    reader = csv.reader(io.StringIO(csv_text))
    rows: list[list[str]] = []
    for row in reader:
        cleaned = [cell.strip() for cell in row]
        if any(cell != "" for cell in cleaned):
            rows.append(cleaned)
    return rows


def _extract_headers_and_records(
    grid: list[list[str]],
    tab_label: str | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    """Finds the best header row in the top 10 lines and converts subsequent rows to dicts."""
    if not grid:
        return [], []

    header_idx = 0
    best_non_empty = 0
    scan_limit = min(len(grid), 10)
    for idx in range(scan_limit):
        non_empty = sum(1 for cell in grid[idx] if cell != "")
        if non_empty > best_non_empty:
            best_non_empty = non_empty
            header_idx = idx

    raw_headers = grid[header_idx]
    headers = [
        col if col != "" else f"Column_{i + 1}"
        for i, col in enumerate(raw_headers)
    ]
    if tab_label and "_Tab" not in headers:
        headers = ["_Tab", *headers]

    records: list[dict[str, str]] = []
    for row in grid[header_idx + 1 :]:
        non_empty = sum(1 for cell in row if cell != "")
        if non_empty == 0:
            continue
        record: dict[str, str] = {}
        if tab_label:
            record["_Tab"] = tab_label
        for idx, col_name in enumerate(raw_headers):
            key = col_name if col_name != "" else f"Column_{idx + 1}"
            record[key] = row[idx] if idx < len(row) else ""
        records.append(record)

    return headers, records


def discover_public_sheet_metadata(
    spreadsheet_id: str,
    timeout_sec: float = 12.0,
) -> tuple[str, list[dict[str, str]]]:
    """Discovers the real workbook title and all worksheet tabs (name + gid) from a shared Google Sheet."""
    if not _SPREADSHEET_ID_RE.match(spreadsheet_id):
        return "", []
    safe_id = quote(spreadsheet_id, safe="")
    urls = [
        f"https://docs.google.com/spreadsheets/d/{safe_id}/htmlview",
        f"https://docs.google.com/spreadsheets/d/{safe_id}/edit",
    ]
    discovered_title = ""
    discovered: list[dict[str, str]] = []
    seen_names: set[str] = set()

    pattern_title = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
    pattern_items = re.compile(
        r'items\.push\(\{name:\s*"((?:[^"\\]|\\.)*)"[^}]*?gid:\s*"(\d+)"'
    )
    pattern_json = re.compile(
        r'\[(\d+),\s*0,\s*"(\d+)",\s*\[\{"1":\s*\[\[0,\s*0,\s*"((?:[^"\\]|\\.)*)"'
    )

    with httpx.Client(follow_redirects=True, timeout=timeout_sec) as client:
        for url in urls:
            try:
                resp = client.get(url)
                if resp.status_code != 200:
                    continue
                html = resp.text
                if not discovered_title:
                    title_match = pattern_title.search(html)
                    if title_match:
                        discovered_title = _clean_google_workbook_title(
                            title_match.group(1)
                        )

                for m in pattern_items.finditer(html):
                    raw_name = bytes(m.group(1), "utf-8").decode(
                        "unicode_escape", errors="replace"
                    )
                    gid = m.group(2)
                    if raw_name not in seen_names:
                        seen_names.add(raw_name)
                        discovered.append({"name": raw_name, "gid": gid})

                if not discovered:
                    for m in pattern_json.finditer(html):
                        gid = m.group(2)
                        raw_name = m.group(3)
                        if raw_name not in seen_names:
                            seen_names.add(raw_name)
                            discovered.append({"name": raw_name, "gid": gid})

                if discovered or discovered_title:
                    break
            except httpx.HTTPError as exc:
                logger.debug("Tab discovery skipped for %s: %s", url, exc)
                continue

    return discovered_title, discovered


def discover_public_sheet_tabs(
    spreadsheet_id: str,
    timeout_sec: float = 12.0,
) -> list[dict[str, str]]:
    """Discovers all worksheet tabs (name + gid) from a shared Google Sheet."""
    return discover_public_sheet_metadata(spreadsheet_id, timeout_sec)[1]


_DIRECT_STYLE_RULES: tuple[str, ...] = (
    (
        "STYLE (STRICT): Be straightforward and concise. Start immediately with the direct answer "
        "in 1–2 sentences or clean bullets. NEVER start with 'Based on...', 'According to...', "
        "'Per the...', 'From the...', 'Here are...', or 'Sure,'."
    ),
    (
        "Example — BAD: 'Based on the DOH-TRCLU 2026 Pricelist, here are the fees: ... "
        "Please let me know if you need anything else.' "
        "| GOOD: '- **Formal Rehabilitation:** ₱17,500.00 / month ...'"
    ),
    (
        "NEVER add closing filler like 'Please let me know if you need...', 'Feel free to ask...', "
        "or 'Let me know if you want more details.' Stop right after the answer."
    ),
    (
        "Only mention a document title, workbook name, or source if the user explicitly asks for "
        "sources or citations."
    ),
    (
        "Never repeat an earlier assistant response verbatim. If the user repeats a question in "
        "the same conversation, rephrase naturally and give a clearer breakdown or additional "
        "relevant details."
    ),
)


class SheetService:
    """Manages Google Sheet fetching, in-memory TTL cache, and Python-first RBAC context synthesis."""

    def __init__(self, ttl_seconds: int | None = None) -> None:
        self.ttl_seconds = (
            ttl_seconds
            if ttl_seconds is not None
            else settings.sheet_cache_ttl_seconds
        )
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._bg_refresh_active = False
        self._cached_workbooks: list[dict[str, Any]] = []
        self._last_sync_epoch: float = 0.0
        self._refresh_callback: Callable[[], list[dict[str, Any]]] | None = None

    def register_refresh_callback(
        self, callback: Callable[[], list[dict[str, Any]]]
    ) -> None:
        """Registers a callback invoked when the TTL cache expires or sync_now() is called."""
        self._refresh_callback = callback

    def is_expired(self) -> bool:
        """Returns True if the cache has never been populated or has exceeded its TTL."""
        with self._lock:
            if self._last_sync_epoch <= 0.0:
                return True
            return (time.time() - self._last_sync_epoch) > self.ttl_seconds

    def set_cached_workbooks(self, workbooks: list[dict[str, Any]]) -> None:
        """Stores a deep copy of workbooks in the thread-safe cache and resets the TTL clock."""
        with self._lock:
            self._cached_workbooks = copy.deepcopy(workbooks)
            self._last_sync_epoch = time.time()

    def cache_age_seconds(self) -> float:
        """Returns seconds elapsed since the last cache sync (or infinity if never synced)."""
        with self._lock:
            if self._last_sync_epoch <= 0.0:
                return float("inf")
            return max(0.0, time.time() - self._last_sync_epoch)

    def _run_background_refresh(self) -> None:
        callback = self._refresh_callback
        if callback is None:
            return
        with self._refresh_lock:
            try:
                if self.is_expired():
                    callback()
            except Exception as exc:
                logger.warning("Background live Google Sheet refresh failed: %s", exc)
            finally:
                with self._lock:
                    self._bg_refresh_active = False

    def get_cached_workbooks(self) -> list[dict[str, Any]]:
        """Returns a thread-safe copy of cached workbooks, refreshing live sheets when TTL expires."""
        if self.is_expired() and self._refresh_callback is not None:
            with self._lock:
                has_warm_cache = bool(self._cached_workbooks)
                short_test_ttl = self.ttl_seconds <= 2
            if has_warm_cache and not short_test_ttl:
                with self._lock:
                    should_spawn = not self._bg_refresh_active
                    if should_spawn:
                        self._bg_refresh_active = True
                if should_spawn:
                    threading.Thread(
                        target=self._run_background_refresh,
                        name="hamaka-sheet-live-refresh",
                        daemon=True,
                    ).start()
            else:
                with self._refresh_lock:
                    if self.is_expired() and self._refresh_callback is not None:
                        try:
                            self._refresh_callback()
                        except Exception as exc:
                            logger.warning("TTL cache refresh callback failed: %s", exc)
        with self._lock:
            return copy.deepcopy(self._cached_workbooks)

    def sync_now(self) -> list[dict[str, Any]]:
        """Forces an immediate cache refresh via the registered callback."""
        if self._refresh_callback is not None:
            with self._refresh_lock:
                try:
                    return copy.deepcopy(self._refresh_callback())
                except Exception as exc:
                    logger.warning("Manual sync_now callback failed: %s", exc)
        return self.get_cached_workbooks()

    def get_workbooks_for_role(self, role: str) -> list[dict[str, Any]]:
        """Returns RBAC-filtered workbooks for the requested user role ('user' or 'admin')."""
        workbooks = self.get_cached_workbooks()
        return filter_records_for_role(workbooks, role=role)

    def _fetch_via_gspread(
        self,
        spreadsheet_id: str,
        requested_tabs: list[str],
    ) -> tuple[str, list[str], list[str], list[dict[str, str]]] | None:
        """Attempts to read all (or requested) tabs via gspread Service Account if configured."""
        sa_raw = settings.google_service_account_json
        if not sa_raw:
            return None

        try:
            import gspread
            from google.oauth2.service_account import Credentials

            scopes = [
                "https://www.googleapis.com/auth/spreadsheets.readonly",
                "https://www.googleapis.com/auth/drive.readonly",
            ]
            if sa_raw.strip().startswith("{"):
                info = json.loads(sa_raw)
                creds = Credentials.from_service_account_info(info, scopes=scopes)
            else:
                creds = Credentials.from_service_account_file(sa_raw, scopes=scopes)

            gc = gspread.authorize(creds)
            sh = gc.open_by_key(spreadsheet_id)
            worksheets = sh.worksheets()

            target_ws = (
                [w for w in worksheets if w.title in requested_tabs]
                if requested_tabs
                else worksheets
            )
            if not target_ws:
                target_ws = worksheets

            all_headers: list[str] = []
            all_rows: list[dict[str, str]] = []
            tab_names: list[str] = []

            for ws in target_ws:
                grid = ws.get_all_values()
                if not grid:
                    continue
                tab_names.append(ws.title)
                headers, records = _extract_headers_and_records(
                    grid,
                    tab_label=ws.title if len(target_ws) > 1 else None,
                )
                for h in headers:
                    if h not in all_headers:
                        all_headers.append(h)
                all_rows.extend(records)

            return str(getattr(sh, "title", "") or "").strip(), tab_names, all_headers, all_rows
        except Exception as exc:
            logger.warning("gspread fetch fallback triggered: %s", exc)
            return None

    def _resolve_public_tabs_to_fetch(
        self,
        spreadsheet_id: str,
        shared_url: str,
        requested_tabs: list[str],
    ) -> tuple[str, list[dict[str, str]]]:
        discovered_title, discovered = discover_public_sheet_metadata(
            spreadsheet_id
        )
        if requested_tabs:
            return discovered_title, [{"name": t, "gid": ""} for t in requested_tabs]
        if discovered:
            return discovered_title, discovered
        gid = extract_google_sheet_gid(shared_url) or ""
        return discovered_title, [{"name": "Primary Tab", "gid": gid}]

    def _fetch_single_public_tab_csv(
        self,
        client: httpx.Client,
        safe_id: str,
        tab_name: str,
        tab_gid: str,
    ) -> str | None:
        urls_to_try: list[str] = []
        if tab_gid:
            safe_gid = quote(tab_gid, safe="")
            urls_to_try.append(
                f"https://docs.google.com/spreadsheets/d/{safe_id}"
                f"/gviz/tq?tqx=out:csv&gid={safe_gid}"
            )
        if tab_name and tab_name != "Primary Tab":
            encoded_sheet = quote(tab_name, safe="")
            urls_to_try.append(
                f"https://docs.google.com/spreadsheets/d/{safe_id}"
                f"/gviz/tq?tqx=out:csv&sheet={encoded_sheet}"
            )
        if not urls_to_try:
            urls_to_try.append(
                f"https://docs.google.com/spreadsheets/d/{safe_id}"
                f"/gviz/tq?tqx=out:csv"
            )
        for csv_url in urls_to_try:
            resp = client.get(csv_url)
            if resp.status_code == 200 and "<!DOCTYPE html>" not in resp.text[:250]:
                return resp.text
        return None

    def fetch_workbook_from_google(
        self,
        spreadsheet_id: str,
        workbook_title: str,
        shared_url: str,
        requested_tabs: list[str] | None = None,
        access_scope: str = "admin",
    ) -> dict[str, Any]:
        """Fetches live rows and columns from all tabs (or requested tabs) of a Google Sheet."""
        if not _SPREADSHEET_ID_RE.match(spreadsheet_id):
            raise ValueError("Invalid Google Spreadsheet ID format.")

        clean_tabs = [t.strip() for t in (requested_tabs or []) if t.strip()]
        gspread_result = self._fetch_via_gspread(spreadsheet_id, clean_tabs)
        if gspread_result is not None:
            discovered_title, tab_names, all_headers, all_rows = gspread_result
        else:
            discovered_title, tab_names, all_headers, all_rows = self._fetch_public_tabs(
                spreadsheet_id, shared_url, clean_tabs
            )

        if is_placeholder_workbook_title(workbook_title, spreadsheet_id):
            final_title = (
                discovered_title.strip()
                or workbook_title.strip()
                or f"Sheet_{spreadsheet_id[:6]}"
            )
        else:
            final_title = workbook_title.strip()

        now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
        return {
            "mentionKey": sanitize_mention_key(final_title),
            "workbookTitle": final_title,
            "tabsSummary": ", ".join(tab_names) if tab_names else "Primary Tab",
            "tabNames": tab_names or ["Primary Tab"],
            "tabCount": len(tab_names) or 1,
            "rowCount": len(all_rows),
            "headers": all_headers,
            "rows": all_rows,
            "sharedUrl": shared_url.strip(),
            "spreadsheetId": spreadsheet_id,
            "connectionState": "Connected",
            "accessScope": access_scope,
            "lastSyncedAt": now_str,
        }

    def _fetch_public_tabs(
        self,
        spreadsheet_id: str,
        shared_url: str,
        clean_tabs: list[str],
    ) -> tuple[str, list[str], list[str], list[dict[str, str]]]:
        discovered_title, tabs_to_fetch = self._resolve_public_tabs_to_fetch(
            spreadsheet_id, shared_url, clean_tabs
        )
        tab_names: list[str] = []
        all_headers: list[str] = []
        all_rows: list[dict[str, str]] = []
        safe_id = quote(spreadsheet_id, safe="")

        with httpx.Client(follow_redirects=True, timeout=20.0) as client:
            for tab_meta in tabs_to_fetch:
                tab_name = tab_meta["name"]
                csv_text = self._fetch_single_public_tab_csv(
                    client, safe_id, tab_name, tab_meta.get("gid", "")
                )
                if not csv_text:
                    continue
                grid = _parse_csv_text(csv_text)
                if not grid:
                    continue
                tab_names.append(tab_name)
                headers, records = _extract_headers_and_records(
                    grid,
                    tab_label=tab_name if len(tabs_to_fetch) > 1 else None,
                )
                for h in headers:
                    if h not in all_headers:
                        all_headers.append(h)
                all_rows.extend(records)

        if not all_headers and not all_rows:
            raise ValueError(
                "Could not fetch live rows from Google Sheet. Ensure it is shared as 'Anyone with the link can view' or shared with the Service Account."
            )
        return discovered_title, tab_names, all_headers, all_rows

    @staticmethod
    def _extract_query_terms(query: str) -> list[str]:
        cleaned = re.sub(r"@[a-zA-Z0-9_-]+", "", query or "").strip().lower()
        stopwords = {
            "the", "and", "for", "from", "with", "what", "who", "how", "many",
            "show", "list", "all", "are", "in", "of", "to", "is", "on", "my",
            "can", "you", "this", "that", "have", "does", "there", "please",
            "give", "tell", "about", "what's", "whats", "explain", "define",
        }
        return [
            t
            for t in re.split(r"[^a-z0-9_]+", cleaned)
            if len(t) >= 2 and t not in stopwords
        ]

    @classmethod
    def _is_sheet_related_query(
        cls,
        query: str,
        safe_workbooks: list[dict[str, Any]],
        context_tabs: list[str] | None = None,
    ) -> bool:
        """Assesses whether a query references connected Google Sheets or can skip loading sheet rows."""
        if not query or not query.strip():
            return True
        if context_tabs or "@" in query:
            return True

        lowered = query.lower()
        sheet_intent_terms = (
            "sheet", "sheets", "spreadsheet", "workbook", "workbooks",
            "tab", "tabs", "row", "rows", "column", "columns", "header",
            "headers", "record", "records", "entry", "entries", "patient",
            "patients", "client", "clients", "data", "table", "list",
            "count", "total", "how many", "summarize", "summary", "lookup",
            "search", "find", "audit", "filter", "registry", "sync",
            "chart", "graph", "plot", "dashboard", "visualize", "visualization",
            "breakdown", "distribution", "statistics", "stats", "metrics",
        )
        if any(
            re.search(rf"\b{re.escape(kw)}\b", lowered)
            for kw in sheet_intent_terms
        ):
            return True

        for wb in safe_workbooks:
            candidates = [
                str(wb.get("mentionKey", "")).lower(),
                str(wb.get("workbookTitle", "")).lower(),
                *(str(t).lower() for t in wb.get("tabNames", [])),
            ]
            if any(name and len(name) >= 2 and name in lowered for name in candidates):
                return True

        terms = [t for t in cls._extract_query_terms(query) if len(t) >= 3]
        if not terms:
            return False

        for wb in safe_workbooks:
            headers_text = " ".join(str(h).lower() for h in wb.get("headers", []))
            if any(term in headers_text for term in terms):
                return True
            for row in wb.get("rows", []):
                row_text = " ".join(str(v).lower() for v in row.values() if v)
                if any(term in row_text for term in terms):
                    return True
        return False

    @staticmethod
    def _select_relevant_rows(
        rows: list[dict[str, str]],
        query: str,
        max_rows: int = 20,
    ) -> list[tuple[int, dict[str, str]]]:
        """Ranks all permitted rows against the user query to keep LLM context compact and fast."""
        if len(rows) <= max_rows:
            return [(idx + 1, row) for idx, row in enumerate(rows)]

        terms = SheetService._extract_query_terms(query)
        if not terms:
            return [(idx + 1, row) for idx, row in enumerate(rows[:5])]

        scored: list[tuple[int, int, dict[str, str]]] = []
        for idx, row in enumerate(rows):
            haystack = " ".join(
                str(v).lower() for v in row.values() if str(v).strip()
            )
            score = sum(1 for term in terms if term in haystack)
            if score > 0:
                scored.append((score, idx, row))

        scored.sort(key=lambda item: (-item[0], item[1]))
        if not scored:
            return [(idx + 1, row) for idx, row in enumerate(rows[:5])]
        return [(idx + 1, row) for _score, idx, row in scored[:max_rows]]

    @staticmethod
    def _is_chart_request(query: str) -> bool:
        """Detects when the user asks for a chart, graph, plot, or visual dashboard."""
        lowered = (query or "").lower()
        chart_keywords = (
            "chart", "graph", "plot", "dashboard", "visualize",
            "visualization", "bar chart", "pie chart", "line chart",
            "histogram", "diagram", "visual breakdown",
        )
        return any(
            re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in chart_keywords
        )

    @staticmethod
    def _extract_year_from_date_str(raw: str) -> str | None:
        """Extracts a 4-digit year from common date formats (M/D/YY, M/D/YYYY, YYYY-MM-DD)."""
        text = (raw or "").strip()
        if not text:
            return None
        m4 = re.search(r"\b(20\d{2})\b", text)
        if m4:
            return m4.group(1)
        m2 = re.search(r"(?:^|\D)\d{1,2}[/-]\d{1,2}[/-](\d{2})(?:\D|$)", text)
        if m2:
            return f"20{m2.group(1)}"
        return None

    @staticmethod
    def _row_matches_year(
        row: dict[str, str],
        date_cols: list[str],
        target_year: str,
    ) -> bool:
        for col in date_cols:
            yr = SheetService._extract_year_from_date_str(str(row.get(col, "")))
            if yr == target_year:
                return True
        return False

    @staticmethod
    def _cell_indicates_service_entry(raw: str) -> bool:
        val = (raw or "").strip().lower()
        if not val or val in {"0", "0.0", "false", "no", "none", "n/a", "na", "-", "—"}:
            return False
        return True

    @classmethod
    def _compute_query_crosstabs(
        cls,
        safe_workbooks: list[dict[str, Any]],
        query: str,
    ) -> list[str]:
        """Computes exact deterministic Python-side filtered cross-tabulations (e.g. Year x Sex x Services)."""
        lowered = (query or "").lower()
        year_matches = sorted(set(re.findall(r"\b(20\d{2})\b", lowered)))
        target_year = year_matches[0] if len(year_matches) == 1 else None
        wants_sex_split = any(
            kw in lowered for kw in ("male", "female", "sex", "gender")
        )
        if not target_year and not wants_sex_split:
            return []

        lines: list[str] = [
            "\n[EXACT PYTHON FILTERED CROSS-TABULATION (100% OF MATCHING ROWS — COPY THESE EXACT NUMBERS VERBATIM)]:",
        ]
        produced_any = False

        for wb in safe_workbooks:
            title = wb.get("workbookTitle", "Untitled")
            mention = wb.get("mentionKey", "Sheet")
            rows: list[dict[str, str]] = wb.get("rows", [])
            headers: list[str] = wb.get("headers", [])
            if not rows:
                continue

            date_cols = [
                h
                for h in headers
                if any(
                    tok in h.lower()
                    for tok in ("date rendered", "date", "rendered", "timestamp")
                )
            ]
            # Prefer 'Date Rendered' first if present
            date_cols.sort(
                key=lambda h: (
                    0
                    if "date rendered" in h.lower()
                    else (1 if h.lower().strip() == "date" else 2)
                )
            )

            filtered_rows = rows
            scope_note = f"All dates ({len(rows)} rows)"
            if target_year and date_cols:
                primary_date_col = [date_cols[0]]
                matched_primary = [
                    r
                    for r in rows
                    if cls._row_matches_year(r, primary_date_col, target_year)
                ]
                if matched_primary:
                    filtered_rows = matched_primary
                    scope_note = (
                        f"Year {target_year} by '{cls._compact_header_label(date_cols[0])}' "
                        f"({len(filtered_rows)} of {len(rows)} total rows)"
                    )
                else:
                    matched_any = [
                        r
                        for r in rows
                        if cls._row_matches_year(r, date_cols, target_year)
                    ]
                    filtered_rows = matched_any
                    scope_note = (
                        f"Year {target_year} ({len(filtered_rows)} of {len(rows)} total rows)"
                    )

            sex_col = next(
                (
                    h
                    for h in headers
                    if re.search(r"\b(sex|gender)\b", h.lower())
                ),
                None,
            )

            lines.append(
                f"\n--- Deterministic Breakdown for {title} (@{mention}) | Scope: {scope_note} ---"
            )
            produced_any = True

            if not filtered_rows:
                lines.append("0 matching rows for this filter.")
                continue

            if wants_sex_split and sex_col:
                groups: dict[str, list[dict[str, str]]] = {}
                for r in filtered_rows:
                    raw_sex = str(r.get(sex_col, "")).strip().lower()
                    if raw_sex in {"m", "male"}:
                        grp = "Male"
                    elif raw_sex in {"f", "female"}:
                        grp = "Female"
                    elif raw_sex:
                        grp = raw_sex.title()
                    else:
                        grp = "Unspecified"
                    groups.setdefault(grp, []).append(r)

                group_order = [
                    g
                    for g in ("Male", "Female")
                    if g in groups
                ] + [g for g in sorted(groups) if g not in ("Male", "Female")]
                lines.append(
                    "Row count by Sex: "
                    + ", ".join(f"{g}={len(groups[g])}" for g in group_order)
                )

                skip_col_hints = (
                    "_tab",
                    "name",
                    "time of duty",
                    "date",
                    "sex",
                    "gender",
                    "age",
                    "dorm stay",
                    "remarks",
                    "column_",
                )
                service_cols = [
                    h
                    for h in headers
                    if h != sex_col
                    and not any(hint in h.lower() for hint in skip_col_hints)
                ]
                for col in service_cols:
                    # Check whether column has comma/semicolon-separated service values or checkmarks/counts
                    per_group_nonempty: dict[str, int] = {}
                    per_group_numeric_sum: dict[str, float] = {}
                    all_numeric = True
                    any_nonempty = False

                    for g in group_order:
                        cnt = 0
                        num_sum = 0.0
                        for r in groups[g]:
                            raw_val = str(r.get(col, "")).strip()
                            if cls._cell_indicates_service_entry(raw_val):
                                cnt += 1
                                any_nonempty = True
                                cleaned_num = raw_val.replace(",", "").strip()
                                try:
                                    num_sum += float(cleaned_num)
                                except ValueError:
                                    all_numeric = False
                        per_group_nonempty[g] = cnt
                        per_group_numeric_sum[g] = num_sum

                    if not any_nonempty:
                        continue

                    short_col = cls._compact_header_label(col, max_len=48)
                    # If column holds service names/codes (like "Services Availed"), also split multi-value items
                    if "service" in col.lower() and not all_numeric:
                        token_counts: dict[str, dict[str, int]] = {}
                        for g in group_order:
                            for r in groups[g]:
                                raw_val = str(r.get(col, "")).strip()
                                if not cls._cell_indicates_service_entry(raw_val):
                                    continue
                                for part in re.split(r"[,;\n]+", raw_val):
                                    item = part.strip()
                                    if item and len(item) <= 64:
                                        token_counts.setdefault(item, {})
                                        token_counts[item][g] = (
                                            token_counts[item].get(g, 0) + 1
                                        )
                        if 1 <= len(token_counts) <= 30:
                            lines.append(f"Breakdown of '{short_col}' by Sex:")
                            for item, grp_map in sorted(
                                token_counts.items(),
                                key=lambda kv: (-sum(kv[1].values()), kv[0]),
                            ):
                                stats = ", ".join(
                                    f"{g}={grp_map.get(g, 0)}" for g in group_order
                                )
                                lines.append(f"  - {item}: {stats}")
                            continue

                    if all_numeric and any(
                        per_group_numeric_sum[g] != per_group_nonempty[g]
                        for g in group_order
                    ):
                        stats = ", ".join(
                            f"{g}={int(per_group_numeric_sum[g]) if per_group_numeric_sum[g].is_integer() else round(per_group_numeric_sum[g], 2)} (rows={per_group_nonempty[g]})"
                            for g in group_order
                        )
                    else:
                        stats = ", ".join(
                            f"{g}={per_group_nonempty[g]}" for g in group_order
                        )
                    lines.append(f"  - {short_col}: {stats}")

        return lines if produced_any else []

    @staticmethod
    def _needs_full_aggregation(query: str) -> bool:
        """Detects when the user asks for counts, totals, unique clients, breakdowns, or charts."""
        lowered = (query or "").lower()
        agg_keywords = (
            "chart", "graph", "plot", "dashboard", "visualize",
            "visualization", "breakdown", "distribution", "count",
            "how many", "total", "unique", "summary", "summarize",
            "statistics", "stats", "metrics", "provincial", "province",
            "by ", "per ", "percentage", "average", "sum", "top ",
            "most", "least", "compare", "comparison",
        )
        return any(kw in lowered for kw in agg_keywords)

    @staticmethod
    def _summarize_workbooks_for_charts(
        safe_workbooks: list[dict[str, Any]],
    ) -> list[str]:
        """Computes exact Python-side aggregations across ALL permitted rows (never a preview)."""
        lines: list[str] = [
            "\n[EXACT FULL-SHEET AGGREGATION SUMMARY (COMPUTED ACROSS 100% OF PERMITTED ROWS)]:",
            "ALWAYS use these exact full-sheet counts when answering totals, breakdowns, or unique counts.",
        ]
        name_col_hints = ("name", "client", "patient", "pwud", "enrollee", "resident")
        for wb in safe_workbooks:
            title = wb.get("workbookTitle", "Untitled")
            mention = wb.get("mentionKey", "Sheet")
            rows: list[dict[str, str]] = wb.get("rows", [])
            headers: list[str] = wb.get("headers", [])
            lines.append(
                f"\n--- Exact Full-Sheet Stats for {title} (@{mention}): {len(rows)} total rows ---"
            )
            if not rows:
                continue

            # 1. Tab distribution if multi-tab
            tab_counts: dict[str, int] = {}
            for r in rows:
                tab_val = str(r.get("_Tab", "")).strip()
                if tab_val:
                    tab_counts[tab_val] = tab_counts.get(tab_val, 0) + 1
            if len(tab_counts) > 1:
                sorted_tabs = sorted(
                    tab_counts.items(), key=lambda kv: (-kv[1], kv[0])
                )[:15]
                lines.append(
                    "Rows by Tab: "
                    + ", ".join(f"{k}={v}" for k, v in sorted_tabs)
                )

            # 2. Unique client/name counts + categorical & numeric aggregations across ALL rows
            aggregated_cols = 0
            for col in headers:
                if col == "_Tab" or aggregated_cols >= 16:
                    continue
                freq: dict[str, int] = {}
                unique_vals: set[str] = set()
                numeric_sum = 0.0
                numeric_count = 0
                non_empty = 0
                col_lower = col.lower()
                is_name_col = any(h in col_lower for h in name_col_hints)

                for r in rows:
                    raw = str(r.get(col, "")).strip()
                    if not raw or raw in {"-", "N/A", "n/a", "None", "null", "NA"}:
                        continue
                    non_empty += 1
                    unique_vals.add(raw.lower())
                    cleaned_num = raw.replace(",", "").replace("₱", "").strip()
                    try:
                        val_f = float(cleaned_num)
                        numeric_sum += val_f
                        numeric_count += 1
                    except ValueError:
                        pass
                    if len(raw) <= 64:
                        freq[raw] = freq.get(raw, 0) + 1

                if non_empty == 0:
                    continue

                short_col = SheetService._compact_header_label(col)
                if is_name_col and len(unique_vals) >= 2:
                    lines.append(
                        f"Column '{short_col}': {non_empty} non-empty rows, {len(unique_vals)} unique values"
                    )
                    aggregated_cols += 1
                    continue

                # Include all informative categorical columns (1..40 unique values, e.g. Province, Sex, Status)
                if 1 <= len(freq) <= 40:
                    top_items = sorted(
                        freq.items(), key=lambda kv: (-kv[1], kv[0])
                    )[:15]
                    lines.append(
                        f"Column '{short_col}' exact counts ({non_empty} filled): "
                        + ", ".join(f"{k}={v}" for k, v in top_items)
                    )
                    aggregated_cols += 1
                elif numeric_count >= max(3, int(non_empty * 0.7)):
                    avg_val = numeric_sum / numeric_count
                    lines.append(
                        f"Column '{short_col}' numeric summary ({numeric_count} values): "
                        f"sum={numeric_sum:,.2f}, avg={avg_val:,.2f}"
                    )
                    aggregated_cols += 1
        return lines

    @staticmethod
    def _compact_header_label(raw_header: str, max_len: int = 38) -> str:
        """Collapses multi-line instruction headers into a short, readable column name."""
        first_line = (raw_header or "").splitlines()[0].strip()
        cleaned = re.sub(r"\s+", " ", first_line).strip()
        cleaned = re.sub(r"^\*+|\*+$", "", cleaned).strip()
        if len(cleaned) <= max_len:
            return cleaned or "Col"
        return f"{cleaned[: max_len - 1].rstrip()}…"

    def _format_workbooks_context(
        self,
        safe_workbooks: list[dict[str, Any]],
        query: str,
    ) -> list[str]:
        """Formats permitted workbooks as compact header-once tables to stay well within token limits."""
        lines: list[str] = ["\n[LIVE GOOGLE SHEETS CONTEXT]:"]
        single_wb = len(safe_workbooks) == 1
        for wb in safe_workbooks:
            title = wb.get("workbookTitle", "Untitled")
            mention = wb.get("mentionKey", "Sheet")
            tabs_summary = wb.get("tabsSummary", "Primary Tab")
            headers = wb.get("headers", [])
            rows = wb.get("rows", [])

            # Keep 100% of rows for <=50-row sheets; compact sample for huge sheets
            if len(rows) <= 50:
                selected = [(idx + 1, row) for idx, row in enumerate(rows)]
            else:
                per_wb_row_limit = 20 if single_wb else 8
                selected = self._select_relevant_rows(
                    rows, query=query, max_rows=per_wb_row_limit
                )

            # Drop columns that are completely empty in the selected rows
            active_headers = [
                h
                for h in headers
                if any(str(r.get(h, "")).strip() != "" for _, r in selected)
            ]
            if not active_headers:
                active_headers = list(headers[:12])
            if not single_wb and len(active_headers) > 14:
                active_headers = active_headers[:14]

            compact_headers = [
                self._compact_header_label(h) for h in active_headers
            ]
            header_banner = (
                f"\n=== Workbook: {title} (@{mention}) | Tabs: {tabs_summary} "
                f"| Total Rows: {len(rows)} | Shown Rows: {len(selected)} ==="
            )
            lines.append(header_banner)
            lines.append("Columns: " + " | ".join(compact_headers))
            for row_num, row in selected:
                vals = [
                    re.sub(r"\s+", " ", str(row.get(h, "")).strip())[:60]
                    for h in active_headers
                ]
                lines.append(f"R{row_num}: " + " | ".join(vals))
        return lines

    def build_system_instruction(
        self,
        role: str,
        context_tabs: list[str] | None = None,
        query: str = "",
    ) -> str:
        """Builds a compact Gemini system prompt, skipping heavy sheet rows for non-sheet questions."""
        role_label = (role or "user").strip().upper()
        safe_workbooks = self.get_workbooks_for_role(role=role)

        inline_mentions = [
            m.lower() for m in re.findall(r"@([a-zA-Z0-9_-]+)", query or "")
        ]
        requested_targets = {t.lower() for t in (context_tabs or [])} | set(
            inline_mentions
        )
        if requested_targets:
            matched_workbooks = [
                wb
                for wb in safe_workbooks
                if wb.get("mentionKey", "").lower() in requested_targets
                or wb.get("workbookTitle", "").lower() in requested_targets
            ]
            if matched_workbooks or context_tabs:
                safe_workbooks = matched_workbooks

        if not safe_workbooks or not self._is_sheet_related_query(
            query=query,
            safe_workbooks=safe_workbooks,
            context_tabs=context_tabs,
        ):
            catalog = ", ".join(
                f"@{wb.get('mentionKey', 'Sheet')} "
                f"({wb.get('workbookTitle', 'Workbook')}, {len(wb.get('rows', []))} rows)"
                for wb in safe_workbooks
            ) or "none for this role"
            return "\n".join(
                [
                    HAMAKA_IDENTITY_LINE,
                    f"Current Role: {role_label}",
                    "This query does not require reading spreadsheet rows.",
                    *_DIRECT_STYLE_RULES,
                    "Do not mention Google Sheets, your role, or system capabilities unless relevant to the question.",
                    (
                        "Answer general medical questions from established clinical knowledge, "
                        "and answer questions about HAMAKA, TRCLU, DAP AI CAPB, Citizen's Charter 2026 "
                        "services/requirements/timelines, the 2026 Updated Pricelist & fees, "
                        "CY 2026 OPCR Indicators Metadata, Data Analytics (DA) & Knowledge Management "
                        "Group (KMG) Guidelines, ARTA MC 2023-05 Client Satisfaction Measurement (CSM), "
                        "or Operations Manual Book II procedures using the official reference data below "
                        "(without announcing 'Based on...' or naming the file unless asked). "
                        "Never invent patient records."
                    ),
                    f"Connected sheets (only mention if asked): {catalog}",
                    "",
                    build_hamaka_knowledge_context(query),
                ]
            )

        lines: list[str] = [
            HAMAKA_IDENTITY_LINE,
            f"Current Role: {role_label}",
            *_DIRECT_STYLE_RULES,
            (
                "Do NOT include 'Record Citation' blocks, Workbook Titles, Tab Names, row numbers, "
                "or repeated field dumps unless the user explicitly asks for sources, row numbers, "
                "or full record details."
            ),
            "If identical matching rows exist for the same person/entity, state the answer once cleanly without repeating row numbers.",
            (
                "For questions about individual patient/client records or sheet counts, answer strictly "
                "from the sheet data below; for questions about TRCLU programs, 2026 Pricelist fees, "
                "Citizen's Charter 2026 services/requirements/timelines, CY 2026 OPCR indicators/targets/formulas, "
                "Data Analytics & KMG Guidelines, ARTA MC 2023-05 CSM, Operations Manual Book II procedures, "
                "or HAMAKA/DAP AI CAPB, answer from the official reference data below; for general "
                "medical questions, use established clinical knowledge. Never fabricate records or values."
            ),
        ]
        detailed_ref = retrieve_reference_context(query)
        if is_about_hamaka_query(query) or detailed_ref:
            lines.append("")
            lines.append(
                build_hamaka_knowledge_context(query, detailed=detailed_ref)
            )

        lines.extend(self._format_workbooks_context(safe_workbooks, query))
        crosstab_lines = self._compute_query_crosstabs(safe_workbooks, query)
        if crosstab_lines:
            lines.extend(crosstab_lines)
        if self._needs_full_aggregation(query) or self._is_chart_request(query):
            lines.extend(self._summarize_workbooks_for_charts(safe_workbooks))
        if crosstab_lines or self._needs_full_aggregation(query):
            lines.append(
                "\nACCURACY RULE (STRICT): NEVER estimate, extrapolate, or count from the sample rows above. "
                "ALWAYS copy the exact numbers from [EXACT PYTHON FILTERED CROSS-TABULATION] or "
                "[EXACT FULL-SHEET AGGREGATION SUMMARY] verbatim. If the user asks for a table, output a clean Markdown table."
            )
        if self._is_chart_request(query):
            lines.extend(
                [
                    "",
                    "[INTERACTIVE CHART RENDERING PROTOCOL (MANDATORY FOR CHART/DASHBOARD REQUESTS)]:",
                    (
                        "The HAMAKA UI renders interactive dashboard charts directly when you output "
                        "a fenced ```chart JSON code block. NEVER reply with instructions on how to make "
                        "a chart — ALWAYS output a real ```chart JSON block using ONLY exact numbers from "
                        "the [FULL-SHEET AGGREGATION SUMMARY] or [LIVE GOOGLE SHEETS CONTEXT] above."
                    ),
                    "Schema for ```chart JSON block (valid JSON, no comments, no trailing commas):",
                    '```chart',
                    '{',
                    '  "title": "Concise Chart Title",',
                    '  "subtitle": "Short dataset scope (e.g. 998 total records)",',
                    '  "chartType": "bar",',
                    '  "valueFormat": "number",',
                    '  "xKey": "label",',
                    '  "series": [{"key": "value", "label": "Count"}],',
                    '  "kpis": [{"label": "Total Records", "value": "998"}],',
                    '  "data": [{"label": "Category A", "value": 120}, {"label": "Category B", "value": 85}]',
                    '}',
                    '```',
                    (
                        "Allowed chartType values: 'bar', 'line', 'area', 'pie'. "
                        "For money, fees, prices, sales, revenue, or budget charts, ALWAYS set "
                        '"valueFormat": "currency" and format KPI monetary values in Philippine Pesos '
                        '(e.g. "₱17,500.00") with commas and two decimals, while keeping numeric values in "data" as plain numbers. '
                        "For counts, use \"valueFormat\": \"number\" and format KPI counts with commas (e.g. \"1,194\"). "
                        "You may include up to 4 concise KPI tiles in 'kpis' and up to 12 data points in 'data'. "
                        "After the ```chart block, add 1-2 short takeaway bullets."
                    ),
                ]
            )
        return "\n".join(lines)


sheet_service = SheetService()
