"""Deterministic Python-first analytics, filtering, and cross-tabulation engine for connected Google Sheets."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import functools
import json
import math
import re
from statistics import median
import threading
from typing import Any, Sequence
try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]

_MANILA_FALLBACK_TZ = timezone(timedelta(hours=8))


def get_manila_today() -> date:
    """Returns the current calendar date in Philippine Time (Asia/Manila, UTC+8)."""
    if ZoneInfo is not None:
        try:
            return datetime.now(ZoneInfo("Asia/Manila")).date()
        except Exception:
            pass
    return datetime.now(_MANILA_FALLBACK_TZ).date()

from app.ml_clinical_risk import (
    build_anomaly_and_kmg_audit_lines,
    build_disengagement_risk_lines,
)
from app.ml_forecasting import (
    build_forecast_chart_series,
    build_graduation_and_bed_forecast_lines,
    build_pharmacy_inventory_forecast_lines,
    build_time_series_forecast_lines,
)
from app.ml_pipeline_stats import (
    build_continuum_funnel_and_reconciliation_lines,
    build_multivariate_driver_and_cooccurrence_lines,
    find_fuzzy_duplicate_clients,
)
from app.ml_stats_math import wilson_score_ci
from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label
from app.query_router import (
    SheetQueryIntent,
    TRC_SHORT_DOMAIN_CODES,
    detect_vague_pace_intent,
    detect_vague_ranking_intent,
    detect_vague_recency_intent,
    normalize_column_stem,
)
from app.security_guard import (
    K_ANONYMITY_THRESHOLD,
    format_k_safe_count,
    is_filtered_count_suppressed,
    is_small_cell_suppressed,
)
from app.semantic_rag import phonetic_name_skeleton
from app.spell_normalizer import damerau_levenshtein
from app.trc_db_analytics import build_subcart_cc_lines
from app.trc_terminologies import (
    SUBCART_SQD_TERMINOLOGIES,
    build_db_specific_analytics_lines,
    build_db_terminology_profile_lines,
)
from app.trc_worksheet_graph import (
    build_worksheet_relational_graph_lines,
    extract_canonical_person_name,
    resolve_split_name_columns,
)

_MONTH_NAME_TO_NUM: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_MONTH_REGEXES: tuple[tuple[re.Pattern[str], int], ...] = tuple(
    (re.compile(rf"\b{name}\b", re.IGNORECASE), num)
    for name, num in _MONTH_NAME_TO_NUM.items()
)
_QUERY_MONTH_REGEXES: tuple[tuple[re.Pattern[str], int], ...] = tuple(
    (re.compile(rf"\b{name}\b", re.IGNORECASE), num)
    for name, num in _MONTH_NAME_TO_NUM.items()
    if len(name) >= 4 or name == "may"
)
_MONTH_TOKEN_ALT = "|".join(
    sorted(_MONTH_NAME_TO_NUM, key=len, reverse=True)
)
_MONTH_RANGE_RE = re.compile(
    rf"\b({_MONTH_TOKEN_ALT})\s*(?:to|through|thru|until|and|-|–|—)\s*({_MONTH_TOKEN_ALT})\b",
    re.IGNORECASE,
)
_QUARTER_REGEXES: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\bq1\b|\b1st\s+quarter\b|\bfirst\s+quarter\b", re.IGNORECASE), 1),
    (re.compile(r"\bq2\b|\b2nd\s+quarter\b|\bsecond\s+quarter\b", re.IGNORECASE), 2),
    (re.compile(r"\bq3\b|\b3rd\s+quarter\b|\bthird\s+quarter\b", re.IGNORECASE), 3),
    (re.compile(r"\bq4\b|\b4th\s+quarter\b|\bfourth\s+quarter\b", re.IGNORECASE), 4),
)

_WHITESPACE_RE = re.compile(r"\s+")
_ASTERISK_TRIM_RE = re.compile(r"^\*+|\*+$")
_COMMA_SPACE_RE = re.compile(r"\s*,\s*")
_TRAILING_DOT_RE = re.compile(r"\.+$")
_ISO_DATE_RE = re.compile(r"\b(20\d{2})[/-](\d{1,2})[/-](\d{1,2})\b")
_MDY4_DATE_RE = re.compile(r"(?:^|\D)(\d{1,2})[/-](\d{1,2})[/-](20\d{2})(?:\D|$)")
_MDY2_DATE_RE = re.compile(r"(?:^|\D)(\d{1,2})[/-](\d{1,2})[/-](\d{2})(?:\D|$)")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_TEXT_MONTH_FULL_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"[\s,.-]+(?:(\d{1,2})[\s,.-]+)?(20\d{2}|\d{2})\b",
    re.IGNORECASE,
)
_TEXT_MONTH_WITH_DAY_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"[\s,.-]+(\d{1,2})(?:st|nd|rd|th)?[\s,.-]+(20\d{2}|\d{2})\b",
    re.IGNORECASE,
)
_SEX_HEADER_RE = re.compile(r"\b(sex|gender)\b", re.IGNORECASE)
_AGE_HEADER_RE = re.compile(r"\bage\b", re.IGNORECASE)
_STAY_HEADER_RE = re.compile(
    r"\b(dorm\s+stay|duration|length\s+of\s+stay|days\s+stayed)\b", re.IGNORECASE
)
_STAY_MONTH_DAY_RE = re.compile(
    r"^\s*(\d+)\s*m(?:onths?)?\s*(?:(\d+)\s*d(?:ays?)?)?\s*$",
    re.IGNORECASE,
)
_SERVICE_CODE_LINE_RE = re.compile(r"\([A-Z]\)\s*[A-Za-z]")
_ADMITTED_HEADER_RE = re.compile(
    r"\b(date\s+(?:of\s+)?admi(?:tted|ssion)|admission\s+date|admitted)\b",
    re.IGNORECASE,
)
_PHASE_HEADER_RE = re.compile(r"\bphase\b", re.IGNORECASE)
_SQD_CODE_RE = re.compile(r"\bsqd\s*([0-8])\b", re.IGNORECASE)
_SQD_HEADER_RE = re.compile(
    r"\b(sqd\s*[0-8]|responsiveness|reliability|access\s+and\s+facilities|communication|integrity|assurance|outcome|overall\s+satisfaction)\b",
    re.IGNORECASE,
)
_SECTION_HEADER_RE = re.compile(
    r"\b(section|office|unit|division|service\s+availed|department)\b",
    re.IGNORECASE,
)
_MENTION_RE = re.compile(r"@[a-zA-Z0-9_-]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_EMPTY_SENTINELS = frozenset(
    {"", "0", "0.0", "false", "no", "none", "n/a", "na", "null", "-", "—", "."}
)
_SUMMARY_ROW_LABELS = frozenset(
    {"total", "totals", "grand total", "sub-total", "subtotal", "overall", "overall total"}
)
_NAME_COL_HINTS = (
    "name",
    "client",
    "patient",
    "pwud",
    "enrollee",
    "resident",
    "beneficiary",
)
_DATE_COL_HINTS = ("date rendered", "date", "rendered", "timestamp", "admitted")
_SKIP_METRIC_HINTS = (
    "_tab",
    "(helper_",
    "name",
    "time of duty",
    "date",
    "sex",
    "gender",
    "column_",
    "expected graduation",
    "created at",
    "time rendered",
    "remarks",
)
_EXACT_HELPER_COL_NAMES = frozenset(
    {
        "_program_block",
        "day",
        "month",
        "year",
        "date rendered month",
        "all services availed",
        "remarks",
        "done",
        "extension",
    }
)
_CAT_COL_HINTS = (
    "_program_block",
    "province",
    "municipality",
    "city",
    "address",
    "location",
    "phase",
    "time of duty",
    "category",
    "status",
    "disposition",
    "class",
    "modality",
    "service",
)
_IGNORE_QUERY_TERMS = frozenset(
    {
        "male", "female", "sex", "gender", "all", "total", "count", "rows",
        "row", "sheet", "sheets", "tab", "tabs", "table", "chart", "graph",
        "dashboard", "make", "show", "give", "list", "please", "provide",
        "breakdown", "summary", "unique", "client", "clients", "patient",
        "patients", "service", "services", "year", "month", "date", "2024",
        "2025", "2026", "only", "separate", "the", "and", "for", "from", "with",
        "how", "many", "what", "who", "where", "when", "are", "were", "was",
        "have", "has", "had", "did", "does", "duration", "stay", "long", "age",
        "quarter", "first", "second", "third", "fourth", "turn", "into", "bar",
        "pie", "line", "plot", "visualize", "province", "municipality", "city",
        "address", "status", "active", "admitted", "rendered", "record", "records",
        "january", "february", "march", "april", "june", "july", "august",
        "september", "october", "november", "december", "compare", "between",
        "through", "until", "highest", "lowest", "most", "least",
    }
)

_BASE_WORKBOOK_PROFILE_CACHE: dict[tuple[Any, ...], tuple[str, ...]] = {}
_BASE_WORKBOOK_PROFILE_LOCK = threading.Lock()


def sanitize_prompt_label(value: Any, max_len: int = 0) -> str:
    """Strips control chars/newlines, collapses whitespace, and optionally bounds length for safe single-line prompt labels."""
    return sanitize_cell_label(value, max_len=max_len)


@dataclass(frozen=True, slots=True)
class TimeFilter:
    """Immutable query time filter covering Year, Quarter, single/multi Month, Exact Date, or Date Range."""

    year: str | None = None
    month: int | None = None
    quarter: int | None = None
    months: tuple[int, ...] = ()
    exact_date: date | None = None
    date_start: date | None = None
    date_end: date | None = None

    @property
    def is_active(self) -> bool:
        return bool(
            self.year
            or self.month
            or self.quarter
            or self.months
            or self.exact_date
            or self.date_start
            or self.date_end
        )

    def matches_raw_date(self, raw: str) -> bool:
        if self.exact_date is not None:
            return parse_full_date(raw) == self.exact_date
        if self.date_start is not None or self.date_end is not None:
            parsed = parse_full_date(raw)
            if parsed is None:
                return False
            if self.date_start is not None and parsed < self.date_start:
                return False
            if self.date_end is not None and parsed > self.date_end:
                return False
            return True
        yr, mo = parse_year_month(raw)
        return self.matches_year_month(yr, mo)

    def matches_year_month(self, yr: str | None, mo: int | None) -> bool:
        if self.year and yr != self.year:
            return False
        if self.months:
            if mo not in self.months:
                return False
        elif self.month and mo != self.month:
            return False
        if self.quarter and (mo is None or _month_to_quarter(mo) != self.quarter):
            return False
        return yr is not None or mo is not None

    def format_label(self) -> str:
        if self.exact_date is not None:
            return f"Date={self.exact_date.isoformat()}"
        if self.date_start is not None or self.date_end is not None:
            lo = self.date_start.isoformat() if self.date_start else "…"
            hi = self.date_end.isoformat() if self.date_end else "…"
            return f"Range={lo}..{hi}"
        parts: list[str] = []
        if self.year:
            parts.append(f"Year={self.year}")
        if self.quarter:
            parts.append(f"Quarter=Q{self.quarter}")
        if len(self.months) > 1:
            parts.append("Months=" + ",".join(f"{m:02d}" for m in self.months))
        elif self.month:
            parts.append(f"Month={self.month:02d}")
        elif len(self.months) == 1:
            parts.append(f"Month={self.months[0]:02d}")
        return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class WorkbookSchema:
    """Pre-classified schema columns for a Google Sheet workbook."""

    headers: tuple[str, ...]
    date_cols: tuple[str, ...]
    sex_col: str | None
    name_cols: tuple[str, ...]
    stay_col: str | None
    admitted_col: str | None

    @property
    def primary_name(self) -> str | None:
        return self.name_cols[0] if self.name_cols else None

    def extract_person_name(self, row: dict[str, str], max_len: int = 64) -> str:
        """Extracts canonical 'Last, First Middle Ext' across split, combined, or mixed multi-tab schemas."""
        return sanitize_prompt_label(
            extract_canonical_person_name(row, self.headers, self.primary_name),
            max_len,
        )

    def extract_person_identity_key(self, row: dict[str, str]) -> str:
        """Returns normalized person name or internal anonymous hash key strictly for unique-person counting."""
        nm = self.extract_person_name(row)
        if is_non_empty_entry(nm):
            return _normalize_client_name(nm)
        anon = str(row.get("_Anon_Person_Id", "") or "").strip()
        return f"anon:{anon}" if anon else ""

    @property
    def primary_date(self) -> str | None:
        return self.date_cols[0] if self.date_cols else None

    @classmethod
    def from_headers(cls, headers: list[str]) -> WorkbookSchema:
        date_cols = tuple(_find_date_columns(headers))
        admitted_col = next(
            (h for h in headers if _ADMITTED_HEADER_RE.search(h)),
            None,
        )
        return cls(
            headers=tuple(headers),
            date_cols=date_cols,
            sex_col=_find_sex_column(headers),
            name_cols=tuple(_find_name_columns(headers)),
            stay_col=next((h for h in headers if _STAY_HEADER_RE.search(h)), None),
            admitted_col=admitted_col,
        )


@dataclass(slots=True)
class ClientFootprint:
    """Tracks a deduplicated client's attendance, date span, and max stay across tabs or workbooks."""

    display_name: str
    total_rows: int = 0
    workbooks: Counter[str] = field(default_factory=Counter)
    tabs: set[str] = field(default_factory=set)
    max_stay: float | None = None
    max_stay_label: str | None = None
    min_date: date | None = None
    max_date: date | None = None


@dataclass(frozen=True, slots=True)
class InstitutionalDatabaseSpec:
    """Official DOH-TRCLU database specification from About Daily Census and Other Data Bases.docx."""

    db_number: int
    canonical_name: str
    entity_terminology: str
    pipeline_stage: str
    description: str
    data_scope: str
    process: str
    access: str
    request_protocol: str
    connections: str
    title_patterns: tuple[str, ...]
    header_signatures: tuple[str, ...]


_INSTITUTIONAL_DATABASE_DIRECTORY: tuple[InstitutionalDatabaseSpec, ...] = (
    InstitutionalDatabaseSpec(
        db_number=1,
        canonical_name="PWUDs Dashboard",
        entity_terminology="Clients (DDE, OPD, ACP, ABIP) & Patients (Residential, MedDetox)",
        pipeline_stage="Registrations of PWUDs (Master Database)",
        description="Master database containing sensitive client and patient information tracking length of stay, current status, and DDE results.",
        data_scope="All clients from DDE, OPD, ACP, and ABIP, as well as patients from Residential Program (Res) and Medical Detoxification (MedDetox).",
        process="After verifying identity and requirements, HIMS collects and encodes information into the PWUDs Dashboard and issues a Registration Number and Client Casefile Folder (CCF) Number.",
        access="HIMS personnel and Legal Officers only.",
        request_protocol="Case Managers, Nurses, and Medical Doctors may request client or patient information upon approval of the HIMS Head.",
        connections="Receives intake from Form 1 (ER, Admission, MedDetox); feeds Services (Form 3 OPD/ACP/ABIP & Form 4 Residential); updated upon Graduation and routes to Internal Monitoring Folders (CCF Monitoring).",
        title_patterns=("pwuds dashboard", "pwud dashboard", "pwuds_dashboard"),
        header_signatures=(
            "registration number",
            "registry no",
            "client casefile no",
            "ccf number",
            "final name",
            "primary trd",
            "(report) dde",
            "(report) opd",
            "(report) res",
            "report(acp)",
        ),
    ),
    InstitutionalDatabaseSpec(
        db_number=2,
        canonical_name="SubCART Monitoring Tool",
        entity_terminology="Clients & Patients",
        pipeline_stage="Pre-TRC (Client Satisfaction Measurement / CSM — SQD0 to SQD8)",
        description="Monitoring tool used by the Committee on Anti-Red Tape (CART) to evaluate service performance of the center, sections, and services through Client Satisfaction Measurement (CSM) across SQD0 (Overall Satisfaction) and SQD1–SQD8 (Responsiveness, Reliability, Access and Facilities, Communication, Cost, Integrity, Assurance, Outcome) on a 1–5 Likert scale (5 Strongly Agree, 4 Agree, 3 Neither Agree nor Disagree, 2 Disagree, 1 Strongly Disagree), where CSM Rating = (Total clients rated 5 + Total clients rated 4) / Total number of clients in the given period.",
        data_scope="All clients and patients entering the facility, specific sections or services utilized, SQD0–SQD8 Likert ratings (1–5), and submitted client concerns.",
        process="Upon entering the facility, clients/patients receive a CSM form and drop it at the PACD after service completion, where the PACD Officer encodes it into SubCART.",
        access="PACD Officer, CART members, and the Statistician.",
        request_protocol="All personnel may request their respective section's CSM rating; CART directly notifies the concerned section regarding any logged client concerns.",
        connections="Pre-TRC entry stage alongside Form 5 (Patient Navigation), routing PWUDs to Registrations of PWUDs and Non-PWUDs to Services (Form 2 PCSU & Form 6 Laboratory).",
        title_patterns=("subcart", "sub_cart", "subchart", "sub_chart", "sub-cart", "csm monitoring", "client satisfaction"),
        header_signatures=("sqd0", "sqd1", "sqd2", "sqd3", "sqd4", "sqd5", "sqd6", "sqd7", "sqd8", "responsiveness", "pacd", "client concern"),
    ),
    InstitutionalDatabaseSpec(
        db_number=3,
        canonical_name="Form 1 – ER",
        entity_terminology="Clients (DDE, OPD, ACP, ABIP, ER) & Patients (Res, MedDetox)",
        pipeline_stage="Registrations of PWUDs (ER, Admission, MedDetox)",
        description="Tracking tool used by nurses to monitor admissions, registrations, Emergency Room (ER) cases, dispositions (Managed vs. Referred: Intra-referral / Inter-referral), and MedDetox patients.",
        data_scope="All clients from DDE, OPD, ACP, ABIP, and ER cases; patients from Res and MedDetox; ER Disposition (Managed vs. Referred: Intra-referral internal to TRC or Inter-referral external facility); assessing Nurse-on-Duty (NOD) and Medical Doctor; and medical interventions administered in MedDetox.",
        process="Following HIMS registration and enrollment, clients undergo intake, vital signs monitoring, and a brief ER interview; NOD and Medical Doctor determine whether to admit or defer.",
        access="Nurses and the Statistician.",
        request_protocol="Medical Doctors may request information as needed.",
        connections="Feeds master PWUDs Dashboard and advances PWUDs to Services (Form 3 OPD/AP or Form 4 Residential); consolidated by the Statistician into Form 5 (Patient Navigation).",
        title_patterns=("form 1", "form_1", "form1", "er admission"),
        header_signatures=("nurse-on-duty", "meddetox", "vital signs", "disposition", "intra-referral", "inter-referral"),
    ),
    InstitutionalDatabaseSpec(
        db_number=4,
        canonical_name="Form 2 – KONSULTA (PCSU / YAKAP)",
        entity_terminology="Clients (PWUDs & Non-PWUDs with valid PhilHealth PIN in Primary Care)",
        pipeline_stage="Services (Primary Care Services Unit / PCSU — YAKAP)",
        description="Official census database used by the Primary Care Services Unit (PCSU) under the Yaman ng Kalusugan Program (YAKAP).",
        data_scope="All PCSU clients (with valid PhilHealth Identification Number / PIN) and availed services (PhilHealth Mental Health Package, Dental Package, First Patient Encounter / FPE checkups charging First Tranche 40% = PhP 680.00, follow-up checkups claiming Second Tranche 60%, and MedDetox for methamphetamine-related cases), classified by client type (PWUDs vs. Non-PWUDs), affiliation / designated YAKAP provider (Government, Private, Individual), and YAKAP/PhilHealth enlistment status (Enlisted in the Center, For Enlistment, For Enrollment, For Transfer, No PhilHealth).",
        process="Once a client is navigated to PCSU, PCSU administrative staff encode the client's information into Form 2.",
        access="PCSU personnel and the Statistician.",
        request_protocol="Medical Doctors may request information as needed.",
        connections="Receives Non-PWUDs directly from Pre-TRC and cross-referrals from Form 3/Form 4; links when needed to Internal Monitoring (YAKAP Enlistment / PWUDs List & Pharmacy Dashboard) and Social Services (Social Classification).",
        title_patterns=(
            "form 2 - yakap",
            "form 2 yakap",
            "form_2_yakap",
            "form 2",
            "form_2",
            "form2",
            "konsulta",
            "pcsu",
        ),
        header_signatures=(
            "first patient encounter",
            "fpe",
            "mental health package",
            "enlisted in the center",
            "for enlistment",
            "first tranche",
            "follow-up checkup",
            "for consultation/check-up",
            "if pwud",
            "attending physician",
            "enlistment referral",
        ),
    ),
    InstitutionalDatabaseSpec(
        db_number=5,
        canonical_name="Form 3 – OPD/AP",
        entity_terminology="Clients (OPD, ACP, ABIP)",
        pipeline_stage="Services (Outpatient, Aftercare & Alcohol Brief Intervention)",
        description="Weekly reporting and attendance log for OPD, ACP, and ABIP clients.",
        data_scope="All services provided during OPD, ACP, or ABIP sessions, alongside client attendance records.",
        process="Enrolled OPD, ACP, and ABIP clients attend scheduled sessions during which they receive multiple services as defined in the metadata.",
        access="All Case Managers (CMs) assigned to OPD, ACP, and ABIP.",
        request_protocol="Personnel involved in direct patient care may request information, subject to the approval of the respective Section Head and the Statistician.",
        connections="Receives registered PWUDs from Form 1 / PWUDs Dashboard; cross-refers with Form 2 (PCSU), Form 6 (Laboratory), and Social Classification; consolidated into Form 5; graduates update PWUDs Dashboard and route to CCF Monitoring.",
        title_patterns=("form 3 - opd_acp", "form 3", "form_3", "form3", "opd/ap", "opd_ap", "opd_acp", "opd acp"),
        header_signatures=("structured outpatient", "aftercare modalities", "abip", "opd services", "acp services", "for acp phases", "nature of entry"),
    ),
    InstitutionalDatabaseSpec(
        db_number=6,
        canonical_name="Form 4 v2 – Residential",
        entity_terminology="Patients (Individuals in Residential Program & Medical Detoxification are strictly classified as Patients, whereas other TRC service users are Clients)",
        pipeline_stage="Services (Residential Treatment & Rehabilitation Program)",
        description="Daily service report for the Residential Program.",
        data_scope="All daily services provided to residential patients from date of enrollment (Date Admitted) through discharge/graduation (Expected Graduation Day = Date Admitted + 365), including Dorm Stay, Location (Male/Female Dormitory), Phase (IPA / Senior Phase), Time of Duty shift windows (7:00 AM - 7:00 PM / 7:00 PM - 7:00 AM), and OPCR Inpatient Services (A) Medical through (P) Others.",
        process="Residential Program Case Managers (CMs) encode all services rendered to each patient daily, from the date of enrollment through the date of discharge.",
        access="All Residential Program Case Managers (CMs).",
        request_protocol="Personnel involved in direct patient care may request information, subject to the approval of the respective Section Head and the Statistician.",
        connections="Pre-TRC (SubCART, Form 5 Patient Navigation) -> Registrations of PWUDs (Form 1 ER, PWUDs Dashboard) -> Services (Form 4 v2 Residential; cross-referrals with Form 2 PCSU/KONSULTA, Form 6 Laboratory/DFW, and Social Classification when needed) -> Upon Graduation: status updated in PWUDs Dashboard and routed to Internal Monitoring Folders (CCF Monitoring).",
        title_patterns=("form 4", "form_4", "form4", "residential"),
        header_signatures=("dorm stay", "expected graduation day", "(i) residential & house care", "all services availed"),
    ),
    InstitutionalDatabaseSpec(
        db_number=7,
        canonical_name="Form 5 – Patient Navigation",
        entity_terminology="Clients & Patients",
        pipeline_stage="Pre-TRC (Patient Navigation)",
        description="Daily log of patients and clients navigated to the center.",
        data_scope="All actual patients and clients within the Treatment and Rehabilitation Division who were navigated via phone call, email, text message, or walk-in.",
        process="At the end of each shift, the Nurse-on-Duty logs all phone inquiries into Form 5, while the Statistician consolidates data from Form 1 and Form 3 into Form 5.",
        access="Patient Navigation personnel, Nurses, and the Statistician.",
        request_protocol="Personnel involved in direct patient care may request information, subject to the approval of the Patient Navigation Head and the Statistician.",
        connections="Pre-TRC entry point alongside SubCART; routes Non-PWUDs to Form 2 (PCSU) & Form 6 (Laboratory) and PWUDs to Registrations of PWUDs (Form 1 ER & PWUDs Dashboard); consolidates Form 1 and Form 3.",
        title_patterns=("form 5", "form_5", "form5", "patient navigation", "patient navi"),
        header_signatures=("walk-in", "phone call", "navigated"),
    ),
    InstitutionalDatabaseSpec(
        db_number=8,
        canonical_name="Form 6 – DFW v2",
        entity_terminology="Clients & Patients (DFW MOA vs. Non-DFW Walk-in Drug Testing)",
        pipeline_stage="Services (Laboratory Section & Drug-Free Workplace)",
        description="Daily census report for the Laboratory Section and the Drug-Free Workplace (DFW) initiative.",
        data_scope="All clients and patients undergoing drug testing, categorized as DFW Clients (covered by an existing Memorandum of Agreement / MOA or partnership with TRC, via in-house or Remote Collection at the stakeholder's workplace/site) or Non-DFW Clients (walk-in clients for pre-employment, TRC On-the-Job Training / OJT requirements, or personal purposes).",
        process="Laboratory Section staff accomplish Form 6 at the end of each workday.",
        access="Laboratory Section staff and the Statistician.",
        request_protocol="Personnel involved in direct patient care and the Billing Section may request information, subject to the approval of the Patient Navigation Head and the Statistician.",
        connections="Receives Non-PWUDs directly from Pre-TRC and cross-referrals from Form 3 (OPD/ACP/ABIP) and Form 4 (Residential); links to Social Classification when needed.",
        title_patterns=("form 6", "form_6", "form6", "dfw", "drug-free workplace", "laboratory"),
        header_signatures=("non-dfw", "employment applicant", "ojt", "remote collection", "moa"),
    ),
    InstitutionalDatabaseSpec(
        db_number=9,
        canonical_name="PHU Activities",
        entity_terminology="Clients & Community Participants",
        pipeline_stage="Public Health (Independent Pipeline)",
        description="Dashboard designed to monitor Public Health Unit (PHU) activities and outreach census.",
        data_scope="All services and initiatives conducted or endorsed by the PHU, including drug prevention campaigns, health promotion advocacy, and technical assistance.",
        process="PHU personnel update and encode data into the dashboard regularly.",
        access="PHU personnel.",
        request_protocol="Open to all center personnel upon request.",
        connections="Operates independently alongside the clinical and administrative TRC pipeline.",
        title_patterns=("phu activities", "phu_activities", "public health"),
        header_signatures=("drug prevention", "health promotion", "advocacy"),
    ),
    InstitutionalDatabaseSpec(
        db_number=10,
        canonical_name="Social Classification",
        entity_terminology="Clients & Patients",
        pipeline_stage="Social Services (When Needed — MSWS & BCOS Reconciliation)",
        description="Database established for data reconciliation between the Medical Social Welfare Section (MSWS) and the Billing and Cash Operations Section (BCOS).",
        data_scope="All availed services, client/patient classifications by discount tier, and charges covered under MAIFIP funds.",
        process="MSWS personnel update the database after a client or patient undergoes social classification. At the end of each month, MSWS and BCOS reconcile their records.",
        access="MSWS and BCOS personnel.",
        request_protocol="Accessible to MSWS, BCOS, and the Section Heads of Accounting, Budget, and Laboratory.",
        connections="Triggered when needed from Services (Form 2, Form 3, Form 4, Form 6) for discounts, financial assistance, and MAIFIP coverage.",
        title_patterns=("social classification", "social_classification", "social class", "social_class", "msws", "maifip"),
        header_signatures=("discount tier", "social classification", "charge to maifip", "chargable to maifip", "chargeable to maifip", "maifip", "bcos"),
    ),
    InstitutionalDatabaseSpec(
        db_number=11,
        canonical_name="PWUDs List – Full Name & Birthday (Yakap Checking)",
        entity_terminology="Clients & Patients (Enrolled PWUDs)",
        pipeline_stage="Internal Monitoring (When Needed — YAKAP Enlistment)",
        description="Reference database of enrolled PWUDs used by the PCSU to verify which clients are officially enlisted in the center.",
        data_scope="Full names, birthdates, and Yakap enlistment statuses of enrolled clients and patients.",
        process="The Statistician maintains and updates the master list, while the PCSU verifies whether each PWUD is enlisted in the TRC.",
        access="Statistician and PCSU personnel.",
        request_protocol="PCSU, MSWS, BCOS, Accounting Section, and Budget Section.",
        connections="Linked from Form 2 (PCSU / KONSULTA) under Internal Monitoring alongside the Pharmacy Dashboard.",
        title_patterns=("yakap", "pwuds list", "pwuds_list", "full name & birthday"),
        header_signatures=("yakap", "birthday", "birthdate", "enlistment status"),
    ),
    InstitutionalDatabaseSpec(
        db_number=12,
        canonical_name="CCF Monitoring",
        entity_terminology="Program Graduates (Clients & Patients)",
        pipeline_stage="Internal Monitoring Folders (Post-Graduation CCF Completeness)",
        description="Tracking database for program graduates and the status of their Client Casefile Folders (CCFs).",
        data_scope="List of program graduates, discharge dates, and dates of CCF submission, review, and certification of completeness.",
        process="HIMS regularly updates the database as casefiles move through review and certification.",
        access="HIMS personnel.",
        request_protocol="Case Managers and HIMS personnel.",
        connections="Receives program graduates after treatment completion in Services (Form 3 / Form 4) and status update in the master PWUDs Dashboard.",
        title_patterns=(
            "ccf monitoring",
            "ccf_monitoring",
            "casefile folder",
            "ccf submission to hims",
            "opd rfm",
            "acp rfm",
            "res rfm",
            "cabinet locator",
        ),
        header_signatures=(
            "ccf submission",
            "certification of completeness",
            "hims date certified complete",
            "hims date recieved",
            "hims reviewer",
            "date fowarded to hims",
            "date of discharge",
            "cabinet location",
            "discharge date",
        ),
    ),
    InstitutionalDatabaseSpec(
        db_number=13,
        canonical_name="Pharmacy Dashboard",
        entity_terminology="Medicine Inventory & Dispensing Logs",
        pipeline_stage="Internal Monitoring (When Needed — Pharmacy Unit under PCSU)",
        description="Inventory and dispensing database for the Pharmacy Unit under the PCSU.",
        data_scope="Medicine inventory, drug categories, expiration dates, and dispensing logs.",
        process="Managed and updated regularly by Pharmacy Unit and PCSU personnel.",
        access="Pharmacy Unit and PCSU personnel.",
        request_protocol="BCOS, Accounting Section, and Budget Section.",
        connections="Linked from Form 2 (PCSU) under Internal Monitoring alongside YAKAP Enlistment (PWUDs List).",
        title_patterns=("pharmacy dashboard", "pharmacy_dashboard", "pharmacy"),
        header_signatures=("medicine inventory", "drug categories", "expiration date", "dispensing"),
    ),
    InstitutionalDatabaseSpec(
        db_number=14,
        canonical_name="Case Managers Decking",
        entity_terminology="Clients & Patients",
        pipeline_stage="Case Management Assignment",
        description="Assignment database tracking clients and patients alongside their designated Case Managers.",
        data_scope="Enrolled clients/patients and their assigned Case Manager.",
        process="Following client enrollment, the Case Management team assigns a designated Case Manager and logs the assignment in the database.",
        access="Case Managers.",
        request_protocol="Personnel involved in direct patient care.",
        connections="Links enrolled clients and patients from Registration / PWUDs Dashboard to their designated Case Manager in OPD, ACP, ABIP, or Residential programs.",
        title_patterns=("case managers decking", "case_managers_decking", "decking"),
        header_signatures=("assigned case manager", "designated case manager", "decking"),
    ),
)


def match_institutional_database(
    workbook_title: str,
    mention_key: str,
    headers: Sequence[str] | tuple[str, ...],
    tab_names: Sequence[str] = (),
) -> InstitutionalDatabaseSpec | None:
    """Matches a connected Google Sheet to one of the 14 official TRC Institutional Databases by title, mention, or column headers."""
    title_haystack = _WHITESPACE_RE.sub(
        " ",
        " ".join(
            part.lower().replace("_", " ").replace("-", " ")
            for part in (workbook_title, mention_key, *tab_names)
            if part
        ),
    ).strip()
    headers_haystack = _WHITESPACE_RE.sub(
        " ", " ".join(str(h).lower() for h in headers if h)
    ).strip()

    best_spec: InstitutionalDatabaseSpec | None = None
    best_score = 0
    for spec in _INSTITUTIONAL_DATABASE_DIRECTORY:
        score = 0
        seen_norm_pats: set[str] = set()
        for pat in spec.title_patterns:
            norm_pat = _WHITESPACE_RE.sub(
                " ", pat.lower().replace("_", " ").replace("-", " ")
            ).strip()
            if norm_pat and norm_pat not in seen_norm_pats:
                seen_norm_pats.add(norm_pat)
                if norm_pat in title_haystack:
                    score += 10
        for sig in spec.header_signatures:
            if sig.lower() in headers_haystack:
                score += 4
        if score > best_score:
            best_score = score
            best_spec = spec
    return best_spec if best_score >= 4 else None


def _build_compact_institutional_db_header(
    wb: dict[str, Any],
    schema: WorkbookSchema,
) -> list[str]:
    """Formats a 2-line Official Institutional DB badge for lean static prompt prefixes."""
    spec = match_institutional_database(
        workbook_title=str(wb.get("workbookTitle", "")),
        mention_key=str(wb.get("mentionKey", "")),
        headers=schema.headers,
        tab_names=wb.get("tabNames", ()),
    )
    if spec is None:
        return []
    return [
        f"  - Official Directory Match: Database #{spec.db_number} — {spec.canonical_name} ({spec.pipeline_stage})",
        f"  - Official Entity Terminology: {spec.entity_terminology}",
    ]


def _build_institutional_database_match_lines(
    wb: dict[str, Any],
    schema: WorkbookSchema,
) -> list[str]:
    """Formats the matched official institutional database metadata from About Daily Census and Other Data Bases.docx."""
    spec = match_institutional_database(
        workbook_title=str(wb.get("workbookTitle", "")),
        mention_key=str(wb.get("mentionKey", "")),
        headers=schema.headers,
        tab_names=wb.get("tabNames", ()),
    )
    if spec is None:
        return []
    lines = [
        "  [Matched DOH-TRCLU Institutional Database Profile (About Daily Census and Other Data Bases.docx)]:",
        f"    - Official Directory Match: Database #{spec.db_number} — {spec.canonical_name}",
        f"    - Official Entity Terminology: {spec.entity_terminology}",
        f"    - Pipeline Stage: {spec.pipeline_stage}",
        f"    - Description: {spec.description}",
        f"    - Data Scope: {spec.data_scope}",
        f"    - Operational Process: {spec.process}",
        f"    - Access Permissions: {spec.access}",
        f"    - Data Request Protocol: {spec.request_protocol}",
        f"    - Database Workflow Connections: {spec.connections}",
    ]
    lines.extend(build_db_terminology_profile_lines(spec.db_number))
    return lines


@functools.lru_cache(maxsize=4096)
def compact_header_label(raw_header: str, max_len: int = 42) -> str:
    """Collapses multi-line Google Sheet instruction headers into a concise column name."""
    lines = [ln.strip() for ln in (raw_header or "").splitlines() if ln.strip()]
    first_line = lines[0] if lines else ""
    cleaned = sanitize_cell_label(first_line).strip("*").strip()
    if cleaned.lower() in {"services", "service"} and len(lines) > 1:
        for extra_ln in lines[1:]:
            m_code = _SERVICE_CODE_LINE_RE.search(extra_ln)
            if m_code:
                code_part = sanitize_cell_label(extra_ln[m_code.start() :])
                cleaned = f"{cleaned} {code_part}"
                break
    if len(cleaned) <= max_len:
        return cleaned or "Col"
    return f"{cleaned[: max_len - 1].rstrip()}…"


_FORMULA_DATE_PART_HELPERS = frozenset(
    {"day", "month", "year", "date rendered month"}
)


def _is_formula_helper_column(col: str) -> bool:
    """Returns True only for duplicate formula echo cols '(Helper_N)' or date-part helpers, preserving Name/Remarks/Time of Duty/_Program_Block."""
    low = _WHITESPACE_RE.sub(" ", (col or "").strip()).lower()
    if "(helper_" in low or low in _FORMULA_DATE_PART_HELPERS:
        return True
    short_low = compact_header_label(col, 48).lower()
    return short_low in _FORMULA_DATE_PART_HELPERS


def _col_matches_query_terms(col: str, query_term_set: set[str]) -> bool:
    """Matches column header tokens (including light singular/plural stems) against intent query terms."""
    col_toks = [t for t in _NON_ALNUM_RE.split(col.lower()) if len(t) >= 3]
    for tok in col_toks:
        if tok in query_term_set or normalize_column_stem(tok) in query_term_set:
            return True
    return False


def _is_non_service_helper_column(col: str) -> bool:
    """Returns True if a column is a formula date-part or helper column rather than a clinical service or metric."""
    low = _WHITESPACE_RE.sub(" ", (col or "").strip()).lower()
    if low in _EXACT_HELPER_COL_NAMES:
        return True
    short_low = compact_header_label(col, 48).lower()
    if short_low in _EXACT_HELPER_COL_NAMES:
        return True
    return any(hint in low for hint in _SKIP_METRIC_HINTS)


def _parse_stay_days(raw: str) -> tuple[float | None, str | None]:
    """Parses Dorm Stay values in plain days ('13') or Months+Days ('9M 1D'), ignoring 1899 epoch artifacts (>240M)."""
    text = sanitize_cell_label(raw, 64)
    if not text:
        return None, None
    num = _try_parse_float(text)
    if num is not None and 0 <= num <= 7300:
        return num, f"{num:.0f}d"
    m_md = _STAY_MONTH_DAY_RE.match(text)
    if m_md:
        months = int(m_md.group(1))
        days = int(m_md.group(2) or 0)
        if 0 <= months <= 240 and 0 <= days <= 365:
            approx_days = float(months * 30 + days)
            return approx_days, text.upper()
    return None, None


def is_unencoded_template_row(
    row: dict[str, str],
    schema: WorkbookSchema,
) -> bool:
    """Detects unencoded Google Sheets template rows containing only dragged-down 1899/1900 zero-date formulas and dropdown defaults."""
    if str(row.get("_Anon_Person_Id", "") or "").strip():
        return False
    person_name = schema.extract_person_name(row)
    if person_name and is_non_empty_entry(person_name):
        return False
    if schema.primary_date and is_non_empty_entry(str(row.get(schema.primary_date, ""))):
        return False
    if schema.admitted_col and is_non_empty_entry(str(row.get(schema.admitted_col, ""))):
        return False
    if schema.sex_col and is_non_empty_entry(str(row.get(schema.sex_col, ""))):
        return False

    yr_val = str(row.get("year", "")).strip()
    if yr_val in {"1899", "1900"}:
        return True
    for val in row.values():
        s_val = str(val).strip()
        if s_val in {"12/30/1900", "1899-12-30", "12/30/1899"} or s_val.startswith("1522M"):
            return True
    return False


def is_non_empty_entry(raw: str) -> bool:
    """Returns True when a cell value represents an active/present entry rather than empty/zero/NA."""
    return (raw or "").strip().lower() not in _EMPTY_SENTINELS


@functools.lru_cache(maxsize=4096)
def _normalize_client_name(raw: str) -> str:
    """Normalizes client names across minor spacing and suffix punctuation variations."""
    cleaned = _WHITESPACE_RE.sub(" ", (raw or "").strip()).lower()
    cleaned = _COMMA_SPACE_RE.sub(", ", cleaned)
    return cleaned.rstrip(".").strip()


def is_summary_total_row(row: dict[str, str], headers: tuple[str, ...] | list[str]) -> bool:
    """Detects spreadsheet TOTAL / GRAND TOTAL summary rows so they are not double-counted as client rows."""
    for h in headers[:6]:
        if h in {"_Tab", "_Program_Block"}:
            continue
        val = _WHITESPACE_RE.sub(" ", str(row.get(h, "")).strip()).lower().rstrip(":")
        if val in _SUMMARY_ROW_LABELS:
            return True
    return False


def _resolve_month_day(first: int, second: int) -> tuple[int | None, int | None]:
    if 1 <= first <= 12 and 1 <= second <= 31:
        return first, second
    if first > 12 and 1 <= second <= 12 and 1 <= first <= 31:
        return second, first
    if 1 <= first <= 12:
        return first, None
    return None, None


@functools.lru_cache(maxsize=4096)
def parse_full_date(raw: str) -> date | None:
    """Extracts a calendar datetime.date from ISO, M/D/YYYY, M/D/YY, DD/MM/YYYY, or text month dates."""
    text = (raw or "").strip()
    if not text:
        return None

    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        yr = int(m_iso.group(1))
        mo, dy = _resolve_month_day(int(m_iso.group(2)), int(m_iso.group(3)))
        if mo and dy:
            try:
                return date(yr, mo, dy)
            except ValueError:
                pass

    m_mdy4 = _MDY4_DATE_RE.search(text)
    if m_mdy4:
        yr = int(m_mdy4.group(3))
        mo, dy = _resolve_month_day(int(m_mdy4.group(1)), int(m_mdy4.group(2)))
        if mo and dy:
            try:
                return date(yr, mo, dy)
            except ValueError:
                pass

    m_mdy2 = _MDY2_DATE_RE.search(text)
    if m_mdy2:
        yr = 2000 + int(m_mdy2.group(3))
        mo, dy = _resolve_month_day(int(m_mdy2.group(1)), int(m_mdy2.group(2)))
        if mo and dy:
            try:
                return date(yr, mo, dy)
            except ValueError:
                pass

    m_txt = _TEXT_MONTH_FULL_RE.search(text)
    if m_txt:
        mo = _MONTH_NAME_TO_NUM.get(m_txt.group(1).lower())
        dy = int(m_txt.group(2)) if m_txt.group(2) else 1
        raw_yr = m_txt.group(3)
        yr = int(raw_yr) if len(raw_yr) == 4 else (2000 + int(raw_yr))
        if mo:
            try:
                return date(yr, mo, dy)
            except ValueError:
                pass
    return None


def _extract_explicit_query_date(text: str) -> date | None:
    """Extracts an exact day-level date from a user query only when day, month, and year are all present."""
    if (
        _ISO_DATE_RE.search(text)
        or _MDY4_DATE_RE.search(text)
        or _MDY2_DATE_RE.search(text)
        or _TEXT_MONTH_WITH_DAY_RE.search(text)
    ):
        return parse_full_date(text)
    return None


@functools.lru_cache(maxsize=4096)
def parse_year_month(raw: str) -> tuple[str | None, int | None]:
    """Extracts (YYYY, MM) from ISO, M/D/YYYY, M/D/YY, DD/MM/YYYY, and text month dates."""
    parsed_date = parse_full_date(raw)
    if parsed_date is not None:
        return f"{parsed_date.year:04d}", parsed_date.month

    text = (raw or "").strip()
    if not text:
        return None, None

    m_yr = _YEAR_RE.search(text)
    if m_yr:
        yr = m_yr.group(1)
        for pat, m_num in _MONTH_REGEXES:
            if pat.search(text):
                return yr, m_num
        return yr, None
    return None, None


def _month_to_quarter(month: int) -> int:
    return ((month - 1) // 3) + 1


def _age_to_bracket(age: float) -> str:
    if age < 18:
        return "<18 (Minor)"
    if age <= 24:
        return "18-24 (Youth)"
    if age <= 34:
        return "25-34"
    if age <= 44:
        return "35-44"
    if age <= 59:
        return "45-59"
    return "60+ (Senior)"


def _try_parse_float(raw: str) -> float | None:
    cleaned = raw.replace(",", "").replace("₱", "").strip()
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _find_date_columns(headers: list[str]) -> list[str]:
    date_cols = [
        h for h in headers if any(tok in h.lower() for tok in _DATE_COL_HINTS)
    ]
    date_cols.sort(
        key=lambda h: (
            0
            if "date rendered" in h.lower()
            else (1 if h.lower().strip() == "date" else 2)
        )
    )
    return date_cols


def _find_sex_column(headers: list[str]) -> str | None:
    return next((h for h in headers if _SEX_HEADER_RE.search(h)), None)


def _find_name_columns(headers: list[str]) -> list[str]:
    cols = [
        h
        for h in headers
        if any(hint in h.lower() for hint in _NAME_COL_HINTS)
        and "file" not in h.lower()
    ]
    cols.sort(key=lambda h: (0 if "name" in h.lower() else 1))
    return cols


def _normalize_sex(raw: str) -> str:
    clean = sanitize_prompt_label(raw, 24)
    val = clean.lower()
    if val in {"m", "male", "boy", "men"}:
        return "Male"
    if val in {"f", "female", "girl", "women"}:
        return "Female"
    return clean.title() if clean else "Unspecified"


_REL_TODAY_RE = re.compile(r"\b(?:today|ngayong\s+araw|ita\s+nga\s+aldaw)\b", re.IGNORECASE)
_REL_YESTERDAY_RE = re.compile(r"\b(?:yesterday|kahapon|idi\s+kalman)\b", re.IGNORECASE)
_REL_THIS_WEEK_RE = re.compile(r"\b(?:this\s+week|ngayong\s+linggo)\b", re.IGNORECASE)
_REL_LAST_WEEK_RE = re.compile(r"\b(?:last\s+week|past\s+week|previous\s+week|nakaraang\s+linggo)\b", re.IGNORECASE)
_REL_THIS_MONTH_RE = re.compile(r"\b(?:this\s+month|current\s+month|ngayong\s+buwan|nitong\s+buwan|ita\s+a\s+bulan)\b", re.IGNORECASE)
_REL_LAST_MONTH_RE = re.compile(r"\b(?:last\s+month|previous\s+month|prior\s+month|nakaraang\s+buwan|napan\s+a\s+bulan)\b", re.IGNORECASE)
_REL_THIS_QUARTER_RE = re.compile(r"\b(?:this\s+quarter|current\s+quarter)\b", re.IGNORECASE)
_REL_LAST_QUARTER_RE = re.compile(r"\b(?:last\s+quarter|previous\s+quarter|prior\s+quarter)\b", re.IGNORECASE)
_REL_YTD_RE = re.compile(r"\b(?:ytd|year[\s-]+to[\s-]+date)\b", re.IGNORECASE)
_REL_THIS_YEAR_RE = re.compile(r"\b(?:this\s+year|current\s+year|ngayong\s+taon|nitong\s+taon)\b", re.IGNORECASE)
_REL_LAST_YEAR_RE = re.compile(r"\b(?:last\s+year|previous\s+year|prior\s+year|nakaraang\s+taon)\b", re.IGNORECASE)
_REL_ROLLING_PAST_RE = re.compile(
    r"\b(?:last|past|previous|nakaraang)\s+(\d{1,3})\s+(days?|weeks?|months?|araw|linggo|buwan)\b",
    re.IGNORECASE,
)
_REL_ROLLING_NEXT_RE = re.compile(
    r"\b(?:next|within|in\s+the\s+next|susunod\s+na)\s+(\d{1,3})\s+(days?|weeks?|months?|araw|linggo|buwan)\b",
    re.IGNORECASE,
)
_EXPLICIT_DATE_RANGE_RE = re.compile(
    r"\b(?:from\s+)?("
    r"20\d{2}[/-]\d{1,2}[/-]\d{1,2}"
    r"|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:,?\s*20\d{2})?"
    r")\s+(?:to|through|thru|until|-|–|—)\s+("
    r"20\d{2}[/-]\d{1,2}[/-]\d{1,2}"
    r"|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:,?\s*20\d{2})?"
    r")\b",
    re.IGNORECASE,
)
_OPEN_SINCE_RE = re.compile(
    r"\b(?:since|after|starting)\s+("
    r"20\d{2}[/-]\d{1,2}[/-]\d{1,2}"
    r"|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+\d{1,2})?(?:,?\s*20\d{2})"
    r"|20\d{2}"
    r")\b",
    re.IGNORECASE,
)
_OPEN_BEFORE_RE = re.compile(
    r"\b(?:before|until|prior\s+to)\s+("
    r"20\d{2}[/-]\d{1,2}[/-]\d{1,2}"
    r"|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+\d{1,2})?(?:,?\s*20\d{2})"
    r"|20\d{2}"
    r")\b",
    re.IGNORECASE,
)


def _subtract_calendar_months(ref: date, months: int) -> date:
    """Safely rolls a calendar date back by N months clamping day to month length."""
    total_mo = (ref.year * 12 + (ref.month - 1)) - max(1, months)
    yr, mo0 = divmod(total_mo, 12)
    mo = mo0 + 1
    max_day = 28 if mo == 2 else (30 if mo in {4, 6, 9, 11} else 31)
    return date(yr, mo, min(ref.day, max_day))


def _add_calendar_months(ref: date, months: int) -> date:
    """Safely advances a calendar date forward by N months clamping day to month length."""
    total_mo = (ref.year * 12 + (ref.month - 1)) + max(1, months)
    yr, mo0 = divmod(total_mo, 12)
    mo = mo0 + 1
    max_day = 28 if mo == 2 else (30 if mo in {4, 6, 9, 11} else 31)
    return date(yr, mo, min(ref.day, max_day))


def _parse_bound_date(raw: str, *, default_year: int, is_upper_exclusive: bool = False) -> date | None:
    """Parses a date bound like '2026-02-01', 'Jan 15, 2026', 'Jan 15', 'March 2026', or '2026'."""
    s = (raw or "").strip()
    if not s:
        return None
    full = parse_full_date(s)
    if full is not None:
        return (full - timedelta(days=1)) if is_upper_exclusive else full
    # Handle "Jan 15" (no year) using default_year
    m_md = re.match(
        r"^(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})$",
        s,
        re.IGNORECASE,
    )
    if m_md:
        mo = _MONTH_NAME_TO_NUM.get(m_md.group(1).lower())
        dy = int(m_md.group(2))
        if mo:
            try:
                dt = date(default_year, mo, dy)
                return (dt - timedelta(days=1)) if is_upper_exclusive else dt
            except ValueError:
                return None
    yr_s, mo_i = parse_year_month(s)
    if yr_s:
        yr_i = int(yr_s)
        if mo_i:
            first_of_mo = date(yr_i, mo_i, 1)
            return (first_of_mo - timedelta(days=1)) if is_upper_exclusive else first_of_mo
        first_of_yr = date(yr_i, 1, 1)
        return (first_of_yr - timedelta(days=1)) if is_upper_exclusive else first_of_yr
    return None


def find_latest_encoded_date(
    rows: Sequence[dict[str, str]],
    date_cols: Sequence[str],
) -> date | None:
    """Finds the most recent valid calendar date encoded across a workbook's date columns (ignoring 1899/1900)."""
    latest: date | None = None
    if not rows or not date_cols:
        return None
    primary_col = date_cols[0]
    for r in rows:
        dt = parse_full_date(str(r.get(primary_col, "")))
        if dt is not None and dt.year >= 2000 and (latest is None or dt > latest):
            latest = dt
    if latest is None and len(date_cols) > 1:
        for r in rows:
            for col in date_cols[1:]:
                dt = parse_full_date(str(r.get(col, "")))
                if dt is not None and dt.year >= 2000 and (latest is None or dt > latest):
                    latest = dt
    return latest


def _parse_single_time_filter(text: str, *, today: date | None = None) -> TimeFilter:
    """Parses explicit Year/Quarter/Month/Date Ranges, Open Bounds (since/before), and live Asia/Manila rolling/relative dates."""
    lowered = (text or "").lower()
    if not lowered:
        return TimeFilter()

    ref_today = today if today is not None else get_manila_today()

    # 1. Explicit date range: "from Jan 15 to Feb 10, 2026" or "2026-01-15 to 2026-02-10"
    m_range_dt = _EXPLICIT_DATE_RANGE_RE.search(lowered)
    if m_range_dt:
        yrs_in_range = _YEAR_RE.findall(m_range_dt.group(0))
        range_yr = int(yrs_in_range[-1]) if yrs_in_range else ref_today.year
        d_lo = _parse_bound_date(m_range_dt.group(1), default_year=range_yr)
        d_hi = _parse_bound_date(m_range_dt.group(2), default_year=range_yr)
        if d_lo is not None and d_hi is not None and d_lo <= d_hi:
            return TimeFilter(date_start=d_lo, date_end=d_hi)

    # 2. Open-ended bounds: "since January 2026", "after 2026-02-01", "before March 2026"
    m_since = _OPEN_SINCE_RE.search(lowered)
    m_before = _OPEN_BEFORE_RE.search(lowered)
    if m_since or m_before:
        d_lo = _parse_bound_date(m_since.group(1), default_year=ref_today.year) if m_since else None
        is_excl = bool(m_before and m_before.group(0).lower().startswith(("before", "prior")))
        d_hi = (
            _parse_bound_date(m_before.group(1), default_year=ref_today.year, is_upper_exclusive=is_excl)
            if m_before
            else None
        )
        if d_lo is not None or d_hi is not None:
            return TimeFilter(date_start=d_lo, date_end=d_hi)

    exact_dt = _extract_explicit_query_date(lowered)
    if exact_dt is not None:
        return TimeFilter(
            year=f"{exact_dt.year:04d}",
            month=exact_dt.month,
            exact_date=exact_dt,
        )

    years = sorted(set(_YEAR_RE.findall(lowered)))
    target_year = years[0] if len(years) == 1 else None

    month_set: set[int] = set()
    for m_range in _MONTH_RANGE_RE.finditer(lowered):
        m1 = _MONTH_NAME_TO_NUM.get(m_range.group(1).lower())
        m2 = _MONTH_NAME_TO_NUM.get(m_range.group(2).lower())
        if m1 and m2 and m1 <= m2:
            month_set.update(range(m1, m2 + 1))

    for pat, m_num in _QUERY_MONTH_REGEXES:
        if pat.search(lowered):
            month_set.add(m_num)

    sorted_months = tuple(sorted(month_set))
    single_month = sorted_months[0] if len(sorted_months) == 1 else None
    multi_months = sorted_months if len(sorted_months) > 1 else ()

    target_quarter = next(
        (q_num for pat, q_num in _QUARTER_REGEXES if pat.search(lowered)),
        None,
    )
    if target_year or single_month or multi_months or target_quarter:
        return TimeFilter(
            year=target_year,
            month=single_month,
            quarter=target_quarter,
            months=multi_months,
        )

    # 3. Rolling windows: "last 7 days", "past 30 days", "last 3 months", "next 30 days"
    m_past = _REL_ROLLING_PAST_RE.search(lowered)
    if m_past:
        n_val = max(1, min(int(m_past.group(1)), 365))
        unit = m_past.group(2).lower()
        if unit.startswith(("day", "araw")):
            return TimeFilter(date_start=ref_today - timedelta(days=n_val), date_end=ref_today)
        if unit.startswith(("week", "linggo")):
            return TimeFilter(date_start=ref_today - timedelta(days=n_val * 7), date_end=ref_today)
        return TimeFilter(date_start=_subtract_calendar_months(ref_today, n_val), date_end=ref_today)

    m_next = _REL_ROLLING_NEXT_RE.search(lowered)
    if m_next:
        n_val = max(1, min(int(m_next.group(1)), 365))
        unit = m_next.group(2).lower()
        if unit.startswith(("day", "araw")):
            return TimeFilter(date_start=ref_today, date_end=ref_today + timedelta(days=n_val))
        if unit.startswith(("week", "linggo")):
            return TimeFilter(date_start=ref_today, date_end=ref_today + timedelta(days=n_val * 7))
        return TimeFilter(date_start=ref_today, date_end=_add_calendar_months(ref_today, n_val))

    # 4. Relative calendar windows (Philippine Time Asia/Manila)
    if _REL_TODAY_RE.search(lowered):
        return TimeFilter(
            year=f"{ref_today.year:04d}",
            month=ref_today.month,
            exact_date=ref_today,
        )
    if _REL_YESTERDAY_RE.search(lowered):
        yest = ref_today - timedelta(days=1)
        return TimeFilter(
            year=f"{yest.year:04d}",
            month=yest.month,
            exact_date=yest,
        )
    if _REL_THIS_WEEK_RE.search(lowered):
        week_start = ref_today - timedelta(days=ref_today.weekday())
        return TimeFilter(date_start=week_start, date_end=ref_today)
    if _REL_LAST_WEEK_RE.search(lowered):
        this_mon = ref_today - timedelta(days=ref_today.weekday())
        return TimeFilter(
            date_start=this_mon - timedelta(days=7),
            date_end=this_mon - timedelta(days=1),
        )
    if _REL_THIS_MONTH_RE.search(lowered) and not _REL_LAST_MONTH_RE.search(lowered):
        return TimeFilter(year=f"{ref_today.year:04d}", month=ref_today.month)
    if _REL_LAST_MONTH_RE.search(lowered) and not _REL_THIS_MONTH_RE.search(lowered):
        prev_mo = 12 if ref_today.month == 1 else (ref_today.month - 1)
        prev_yr = (ref_today.year - 1) if ref_today.month == 1 else ref_today.year
        return TimeFilter(year=f"{prev_yr:04d}", month=prev_mo)
    if _REL_THIS_QUARTER_RE.search(lowered) and not _REL_LAST_QUARTER_RE.search(lowered):
        return TimeFilter(
            year=f"{ref_today.year:04d}",
            quarter=_month_to_quarter(ref_today.month),
        )
    if _REL_LAST_QUARTER_RE.search(lowered) and not _REL_THIS_QUARTER_RE.search(lowered):
        curr_q = _month_to_quarter(ref_today.month)
        prev_q = 4 if curr_q == 1 else (curr_q - 1)
        prev_yr = (ref_today.year - 1) if curr_q == 1 else ref_today.year
        return TimeFilter(year=f"{prev_yr:04d}", quarter=prev_q)
    if _REL_YTD_RE.search(lowered):
        return TimeFilter(
            year=f"{ref_today.year:04d}",
            date_start=date(ref_today.year, 1, 1),
            date_end=ref_today,
        )
    if _REL_THIS_YEAR_RE.search(lowered) and not _REL_LAST_YEAR_RE.search(lowered):
        return TimeFilter(year=f"{ref_today.year:04d}")
    if _REL_LAST_YEAR_RE.search(lowered) and not _REL_THIS_YEAR_RE.search(lowered):
        return TimeFilter(year=f"{ref_today.year - 1:04d}")

    return TimeFilter()


def extract_query_time_filter(
    query: str,
    fallback_query: str = "",
    *,
    fallback_queries: Sequence[str] = (),
) -> TimeFilter:
    """Extracts Year, Quarter, Month range, or Exact Date, inheriting Year from the nearest prior turn."""
    ordered_fallbacks: list[str] = (
        [q for q in reversed(fallback_queries) if q and q.strip()]
        if fallback_queries
        else ([fallback_query] if fallback_query and fallback_query.strip() else [])
    )

    def _nearest_fallback_year(candidates: Sequence[str]) -> str | None:
        for cand in candidates:
            parsed = _parse_single_time_filter(cand)
            if parsed.year is not None:
                return parsed.year
        return None

    primary = _parse_single_time_filter(query)
    if primary.is_active:
        if (
            primary.exact_date is None
            and primary.date_start is None
            and primary.date_end is None
            and primary.year is None
        ):
            inherited_year = _nearest_fallback_year(ordered_fallbacks)
            if inherited_year is not None:
                return TimeFilter(
                    year=inherited_year,
                    month=primary.month,
                    quarter=primary.quarter,
                    months=primary.months,
                )
        return primary

    for idx, cand in enumerate(ordered_fallbacks):
        fb = _parse_single_time_filter(cand)
        if fb.is_active:
            if (
                fb.exact_date is None
                and fb.date_start is None
                and fb.date_end is None
                and fb.year is None
            ):
                inherited_year = _nearest_fallback_year(ordered_fallbacks[idx + 1 :])
                if inherited_year is not None:
                    return TimeFilter(
                        year=inherited_year,
                        month=fb.month,
                        quarter=fb.quarter,
                        months=fb.months,
                    )
            return fb
    return TimeFilter()


def row_matches_time_filter(
    row: dict[str, str],
    date_cols: tuple[str, ...] | list[str],
    t_filter: TimeFilter,
) -> bool:
    """Returns True if any of the given date columns in row satisfies t_filter."""
    for col in date_cols:
        if t_filter.matches_raw_date(str(row.get(col, ""))):
            return True
    return False


def _filter_rows_by_time(
    rows: list[dict[str, str]],
    date_cols: tuple[str, ...],
    t_filter: TimeFilter,
) -> tuple[list[dict[str, str]], str]:
    if not date_cols or not t_filter.is_active:
        return rows, f"All Rows ({len(rows)})"

    primary_col = date_cols[0]
    matched = [r for r in rows if row_matches_time_filter(r, (primary_col,), t_filter)]
    col_label = compact_header_label(primary_col, 32)
    if not matched and len(date_cols) > 1:
        matched = [r for r in rows if row_matches_time_filter(r, date_cols, t_filter)]
        col_label = "Date columns"

    return (
        matched,
        f"Filtered ({t_filter.format_label()} via '{col_label}'): {len(matched)} of {len(rows)} rows",
    )


def has_person_identity_for_rows(
    rows: Sequence[dict[str, str]],
    schema: WorkbookSchema,
) -> bool:
    """Returns True when rows carry either real person-name columns or internal anonymous dedup IDs."""
    if schema.primary_name or resolve_split_name_columns(schema.headers) is not None:
        return True
    return any(bool(r.get("_Anon_Person_Id")) for r in rows)


def _collect_scope_clients(
    rows: list[dict[str, str]],
    name_col: str | None,
    headers: Sequence[str] = (),
) -> dict[str, str]:
    use_split = bool(headers and resolve_split_name_columns(headers) is not None)
    scope_clients: dict[str, str] = {}
    if not name_col and not use_split:
        for r in rows:
            anon_id = str(r.get("_Anon_Person_Id", "") or "").strip()
            if anon_id:
                # Empty display value guarantees anonymous IDs are counted via len() but NEVER printed as names
                scope_clients.setdefault(f"anon:{anon_id}", "")
        return scope_clients
    for r in rows:
        raw_n = (
            sanitize_prompt_label(extract_canonical_person_name(r, headers, name_col), 64)
            if use_split
            else sanitize_prompt_label(r.get(name_col or "", ""), 64)
        )
        if is_non_empty_entry(raw_n):
            scope_clients.setdefault(_normalize_client_name(raw_n), raw_n)
    return scope_clients


def _build_category_and_age_sex_crosstab_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    group_order: list[str],
    *,
    enforce_k: bool = False,
) -> list[str]:
    """Cross-tabulates each categorical value (Province, Class, Status, etc.) and DOH Age Bracket by Sex."""
    if not schema.sex_col or not rows:
        return []
    out: list[str] = []
    name_col = schema.primary_name
    split_cols = resolve_split_name_columns(schema.headers)
    has_person_name = bool(name_col or split_cols is not None)
    skip_name_cols = {name_col} | ({c for c in split_cols if c} if split_cols else set())

    for col in schema.headers:
        if col in {"_Tab", schema.sex_col} or col in skip_name_cols or col in schema.date_cols:
            continue

        if _AGE_HEADER_RE.search(col):
            b_sex: dict[str, Counter[str]] = defaultdict(Counter)
            b_clients: dict[str, set[str]] = defaultdict(set)
            for r in rows:
                av = _try_parse_float(str(r.get(col, "")))
                if av is None or not (0 < av < 120):
                    continue
                b_label = _age_to_bracket(av)
                s_val = _normalize_sex(str(r.get(schema.sex_col, "")))
                b_sex[b_label][s_val] += 1
                if has_person_name and is_non_empty_entry(p_nm := schema.extract_person_name(r)):
                    b_clients[b_label].add(_normalize_client_name(p_nm))
            if b_sex:
                parts = []
                for b_label, s_counts in sorted(
                    b_sex.items(), key=lambda kv: (-sum(kv[1].values()), kv[0])
                ):
                    tot = sum(s_counts.values())
                    s_str = ", ".join(
                        f"{g}={format_k_safe_count(s_counts.get(g, 0), enforce_k=enforce_k)}"
                        for g in group_order
                    )
                    u_str = (
                        f", uniq={format_k_safe_count(len(b_clients[b_label]), enforce_k=enforce_k)}"
                        if has_person_name and len(b_clients[b_label]) < tot
                        else ""
                    )
                    parts.append(
                        f"{b_label} ({s_str}, Total={format_k_safe_count(tot, enforce_k=enforce_k)}{u_str})"
                    )
                out.append("  Age Brackets by Sex: " + " | ".join(parts))
            continue

        is_cat_hint = any(k in col.lower() for k in _CAT_COL_HINTS)
        val_sex: dict[str, Counter[str]] = defaultdict(Counter)
        val_clients: dict[str, set[str]] = defaultdict(set)
        non_numeric_count = 0
        for r in rows:
            rv = sanitize_prompt_label(r.get(col, ""), 48)
            if not is_non_empty_entry(rv):
                continue
            if _try_parse_float(rv) is None:
                non_numeric_count += 1
            s_val = _normalize_sex(str(r.get(schema.sex_col, "")))
            val_sex[rv][s_val] += 1
            if has_person_name and is_non_empty_entry(p_nm := schema.extract_person_name(r)):
                val_clients[rv].add(_normalize_client_name(p_nm))

        if (is_cat_hint and 1 <= len(val_sex) <= 15) or (
            non_numeric_count > 0 and 2 <= len(val_sex) <= 10
        ):
            parts = []
            for v_label, s_counts in sorted(
                val_sex.items(), key=lambda kv: (-sum(kv[1].values()), kv[0])
            )[:10]:
                tot = sum(s_counts.values())
                s_str = ", ".join(
                    f"{g}={format_k_safe_count(s_counts.get(g, 0), enforce_k=enforce_k)}"
                    for g in group_order
                )
                u_str = (
                    f", uniq={format_k_safe_count(len(val_clients[v_label]), enforce_k=enforce_k)}"
                    if has_person_name and len(val_clients[v_label]) < tot
                    else ""
                )
                parts.append(
                    f"{v_label} ({s_str}, Total={format_k_safe_count(tot, enforce_k=enforce_k)}{u_str})"
                )
            out.append(
                f"  {compact_header_label(col, 28)} by Sex: " + " | ".join(parts)
            )
    return out


def _build_sex_crosstab_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    scope_label: str,
    *,
    enforce_k: bool = False,
) -> list[str]:
    if not rows or not schema.sex_col:
        return []
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[_normalize_sex(str(r.get(schema.sex_col, "")))].append(r)

    group_order = [g for g in ("Male", "Female") if g in groups] + [
        g for g in sorted(groups) if g not in ("Male", "Female")
    ]
    total_rows = len(rows)
    out: list[str] = [f"\n[Cross-Tab by Sex — {scope_label}]:"]
    out.append(
        "  Total Rows by Sex: "
        + ", ".join(
            (
                f"{g}={format_k_safe_count(len(groups[g]), enforce_k=True)}"
                if is_small_cell_suppressed(len(groups[g]), enforce_k=enforce_k)
                else f"{g}={len(groups[g])} ({len(groups[g]) / total_rows * 100:.1f}%)"
            )
            for g in group_order
        )
    )

    name_col = schema.primary_name
    has_person_name = has_person_identity_for_rows(rows, schema)
    scope_clients = _collect_scope_clients(rows, name_col, schema.headers)
    if has_person_name:
        uniq_by_sex = [
            f"{g}={format_k_safe_count(len({pid for r in groups[g] if (pid := schema.extract_person_identity_key(r))}), enforce_k=enforce_k)}"
            for g in group_order
        ]
        out.append("  Unique Clients by Sex: " + ", ".join(uniq_by_sex))

    out.extend(
        _build_category_and_age_sex_crosstab_lines(
            rows, schema, group_order, enforce_k=enforce_k
        )
    )

    metric_cols = [
        h
        for h in schema.headers
        if h != schema.sex_col
        and not _is_non_service_helper_column(h)
    ]
    table_rows: list[str] = []
    full_coverage_cols: list[str] = []

    for col in metric_cols:
        line, covered_all = _format_sex_metric_column(
            col,
            groups,
            group_order,
            schema,
            scope_clients,
            total_rows,
            enforce_k=enforce_k,
        )
        if line:
            table_rows.append(line)
        if covered_all:
            full_coverage_cols.append(compact_header_label(col, 36))

    if table_rows:
        out.append("  Exact Column / Service Counts by Sex:")
        out.extend(table_rows)
    if full_coverage_cols:
        out.append(
            f"  100% Row Coverage Columns ({len(full_coverage_cols)}): "
            + ", ".join(full_coverage_cols[:12])
        )
    return out


def _format_sex_metric_column(
    col: str,
    groups: dict[str, list[dict[str, str]]],
    group_order: list[str],
    schema: WorkbookSchema,
    scope_clients: dict[str, str],
    total_scope_rows: int,
    *,
    enforce_k: bool = False,
) -> tuple[str | None, bool]:
    has_person_name = bool(
        schema.primary_name or resolve_split_name_columns(schema.headers) is not None
    )
    per_group_rows: dict[str, int] = {}
    per_group_sum: dict[str, float] = {}
    per_group_clients: dict[str, set[str]] = {g: set() for g in group_order}
    all_numeric = True
    any_present = False

    for g in group_order:
        cnt = 0
        num_sum = 0.0
        for r in groups[g]:
            raw_val = str(r.get(col, "")).strip()
            if not is_non_empty_entry(raw_val):
                continue
            cnt += 1
            any_present = True
            if has_person_name:
                raw_n = schema.extract_person_name(r)
                if is_non_empty_entry(raw_n):
                    per_group_clients[g].add(_normalize_client_name(raw_n))
            parsed_num = _try_parse_float(raw_val)
            if parsed_num is not None:
                num_sum += parsed_num
            else:
                all_numeric = False
        per_group_rows[g] = cnt
        per_group_sum[g] = num_sum

    if not any_present:
        return None, False

    short_col = compact_header_label(col, 48)
    total_c = sum(per_group_rows.values())
    all_col_clients = set().union(*per_group_clients.values()) if has_person_name else set()
    uniq_suffix = (
        " (unique clients: "
        + ", ".join(
            f"{g}={format_k_safe_count(len(per_group_clients[g]), enforce_k=enforce_k)}"
            for g in group_order
        )
        + f", Total={format_k_safe_count(len(all_col_clients), enforce_k=enforce_k)})"
        if has_person_name and all_col_clients and len(all_col_clients) < total_c
        else ""
    )

    gap_suffix = ""
    if (
        not enforce_k
        and 1 < len(scope_clients) <= 40
        and 0 < len(all_col_clients) < len(scope_clients)
    ):
        missing_norms = sorted(set(scope_clients) - all_col_clients)
        missing_names = ", ".join(scope_clients[n] for n in missing_norms[:8] if scope_clients[n])
        if missing_names:
            gap_suffix = f" [clients_with_0_entries={len(missing_norms)}: {missing_names}]"

    if all_numeric and any(per_group_sum[g] != per_group_rows[g] for g in group_order):
        stat_parts: list[str] = []
        for g in group_order:
            if is_small_cell_suppressed(per_group_rows[g], enforce_k=enforce_k):
                stat_parts.append(
                    f"{g}: rows={format_k_safe_count(per_group_rows[g], enforce_k=True)}"
                )
            elif per_group_sum[g].is_integer():
                stat_parts.append(f"{g}: rows={per_group_rows[g]}, sum={per_group_sum[g]:,.0f}")
            else:
                stat_parts.append(f"{g}: rows={per_group_rows[g]}, sum={per_group_sum[g]:,.2f}")
        stats = " | ".join(stat_parts)
    else:
        stats = (
            " | ".join(
                f"{g}={format_k_safe_count(per_group_rows[g], enforce_k=enforce_k)}"
                for g in group_order
            )
            + f" | Total={format_k_safe_count(total_c, enforce_k=enforce_k)}"
        )
    return (
        f"  - {short_col}: {stats}{uniq_suffix}{gap_suffix}",
        (total_c == total_scope_rows),
    )


def _build_tab_crosstab_lines(
    tab_rows: dict[str, list[dict[str, str]]],
    schema: WorkbookSchema,
    *,
    enforce_k: bool = False,
) -> list[str]:
    """Computes per-tab breakdowns (rows, unique clients, sex split, and key categories) for multi-tab sheets."""
    if len(tab_rows) <= 1:
        return []
    out: list[str] = ["\n  [Per-Tab Detailed Breakdown]:"]
    split_cols = resolve_split_name_columns(schema.headers)
    has_person_name = bool(schema.primary_name or split_cols is not None)
    skip_name_cols = {schema.primary_name} | ({c for c in split_cols if c} if split_cols else set())
    extra_cat_cols = [
        h
        for h in schema.headers
        if h not in {"_Tab", schema.sex_col}
        and h not in skip_name_cols
        and any(k in h.lower() for k in _CAT_COL_HINTS)
    ][:4]

    for t_name, t_list in tab_rows.items():
        parts: list[str] = [f"rows={format_k_safe_count(len(t_list), enforce_k=enforce_k)}"]
        if has_person_name or any(r.get("_Anon_Person_Id") for r in t_list):
            u_count = len(_collect_scope_clients(t_list, schema.primary_name, schema.headers))
            parts.append(f"unique_clients={format_k_safe_count(u_count, enforce_k=enforce_k)}")
        if schema.sex_col:
            s_counts = Counter(
                _normalize_sex(str(r.get(schema.sex_col, ""))) for r in t_list
            )
            parts.append(
                "sex=("
                + ", ".join(
                    f"{k}={format_k_safe_count(v, enforce_k=enforce_k)}"
                    for k, v in sorted(s_counts.items())
                )
                + ")"
            )
        for c_col in extra_cat_cols:
            c_freq = Counter(
                sanitize_prompt_label(r.get(c_col, ""), 40)
                for r in t_list
                if is_non_empty_entry(str(r.get(c_col, "")))
            )
            if 1 <= len(c_freq) <= 12:
                top_c = sorted(c_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
                short_c = compact_header_label(c_col, 24)
                parts.append(
                    f"{short_c}=("
                    + ", ".join(
                        f"{k}:{format_k_safe_count(v, enforce_k=enforce_k)}"
                        for k, v in top_c
                    )
                    + ")"
                )
        out.append(f"    - Tab '{sanitize_prompt_label(t_name, 48)}': " + " | ".join(parts))
    return out


def _build_client_dossiers(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> list[str]:
    """Generates a 1-line consolidated clinical & service dossier per client when unique clients <= 35."""
    name_col = schema.primary_name
    split_cols = resolve_split_name_columns(schema.headers)
    if (not name_col and split_cols is None) or not rows:
        return []

    client_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    display_names: dict[str, str] = {}
    for r in rows:
        raw_n = schema.extract_person_name(r, 64)
        if not is_non_empty_entry(raw_n):
            continue
        norm_n = _normalize_client_name(raw_n)
        client_rows[norm_n].append(r)
        display_names.setdefault(norm_n, raw_n)

    if not (1 <= len(client_rows) <= 35):
        return []

    age_col = next((h for h in schema.headers if _AGE_HEADER_RE.search(h)), None)
    loc_col = next(
        (
            h
            for h in schema.headers
            if any(
                k in h.lower()
                for k in ("province", "municipality", "city", "address", "location")
            )
        ),
        None,
    )
    phase_col = next((h for h in schema.headers if _PHASE_HEADER_RE.search(h)), None)
    skip_name_cols = {name_col} | ({c for c in split_cols if c} if split_cols else set())
    service_cols = [
        h
        for h in schema.headers
        if h not in {"_Tab", schema.sex_col, age_col, loc_col, phase_col, schema.stay_col}
        and h not in skip_name_cols
        and h not in schema.date_cols
        and not _is_non_service_helper_column(h)
        and not any(k in h.lower() for k in _CAT_COL_HINTS)
    ]
    active_service_cols = [
        col
        for col in service_cols
        if any(is_non_empty_entry(str(r.get(col, ""))) for r in rows)
    ]

    out = ["  [Per-Client Consolidated Dossiers (Demographics, Stay & Services)]:"]
    sorted_clients = sorted(
        client_rows.items(), key=lambda kv: (-len(kv[1]), kv[0])
    )[:25]

    for norm_n, c_rows in sorted_clients:
        first_r = c_rows[0]
        meta_parts = [f"rows={len(c_rows)}"]
        if schema.sex_col and is_non_empty_entry(str(first_r.get(schema.sex_col, ""))):
            meta_parts.append(f"sex={_normalize_sex(str(first_r.get(schema.sex_col, '')))}")
        if age_col and is_non_empty_entry(str(first_r.get(age_col, ""))):
            meta_parts.append(f"age={sanitize_prompt_label(first_r.get(age_col, ''), 16)}")
        if loc_col and is_non_empty_entry(str(first_r.get(loc_col, ""))):
            meta_parts.append(f"loc={sanitize_prompt_label(first_r.get(loc_col, ''), 28)}")
        if phase_col and is_non_empty_entry(str(first_r.get(phase_col, ""))):
            phases = Counter(
                sanitize_prompt_label(r.get(phase_col, ""), 28)
                for r in c_rows
                if is_non_empty_entry(str(r.get(phase_col, "")))
            )
            if len(phases) == 1:
                meta_parts.append(f"phase={next(iter(phases))}")
            elif phases:
                meta_parts.append(
                    "phase=" + "/".join(f"{k}:{v}" for k, v in phases.most_common(3))
                )
        if schema.admitted_col and is_non_empty_entry(str(first_r.get(schema.admitted_col, ""))):
            meta_parts.append(f"admitted={sanitize_prompt_label(first_r.get(schema.admitted_col, ''), 24)}")
        if schema.stay_col:
            best_stay_val: float | None = None
            best_stay_lbl: str | None = None
            for r in c_rows:
                s_val, s_lbl = _parse_stay_days(str(r.get(schema.stay_col, "")))
                if s_val is not None and (best_stay_val is None or s_val > best_stay_val):
                    best_stay_val = s_val
                    best_stay_lbl = s_lbl
            if best_stay_lbl:
                meta_parts.append(f"max_stay={best_stay_lbl}")

        svc_received: list[str] = []
        svc_missing: list[str] = []
        for s_col in active_service_cols:
            cnt = sum(1 for r in c_rows if is_non_empty_entry(str(r.get(s_col, ""))))
            s_label = compact_header_label(s_col, 24)
            if cnt > 0:
                svc_received.append(f"{s_label}={cnt}")
            else:
                svc_missing.append(s_label)

        svc_info = ""
        if svc_received:
            svc_info += " | services=(" + ", ".join(svc_received[:10]) + ")"
        if svc_missing:
            svc_info += " | zero_entries=(" + ", ".join(svc_missing[:8]) + ")"

        out.append(
            f"    * {display_names[norm_n]} ({', '.join(meta_parts)}){svc_info}"
        )
    return out


def _build_executive_rankings(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> list[str]:
    """Computes #1 Highest and Lowest services, categories, and months to eliminate LLM sorting errors."""
    if not rows:
        return []
    highlights: list[str] = []

    service_cols = [
        h
        for h in schema.headers
        if h not in {"_Tab", schema.primary_name, schema.sex_col, schema.stay_col}
        and h not in schema.date_cols
        and not _AGE_HEADER_RE.search(h)
        and not _is_non_service_helper_column(h)
        and not any(k in h.lower() for k in _CAT_COL_HINTS)
    ]
    svc_counts: list[tuple[str, int]] = []
    for col in service_cols:
        cnt = sum(1 for r in rows if is_non_empty_entry(str(r.get(col, ""))))
        if cnt > 0:
            svc_counts.append((compact_header_label(col, 32), cnt))

    if len(svc_counts) >= 2:
        svc_counts.sort(key=lambda kv: (-kv[1], kv[0]))
        top_s, top_v = svc_counts[0]
        low_s, low_v = svc_counts[-1]
        highlights.append(
            f"Highest Utilized Column/Service: {top_s} ({top_v}/{len(rows)} rows, {top_v / len(rows) * 100:.1f}%) "
            f"| Lowest Active: {low_s} ({low_v}/{len(rows)} rows, {low_v / len(rows) * 100:.1f}%)"
        )

    for col in schema.headers:
        if col in {"_Tab", schema.sex_col, schema.primary_name} or not any(
            k in col.lower() for k in ("province", "municipality", "city")
        ):
            continue
        c_freq = Counter(
            sanitize_prompt_label(r.get(col, ""), 48)
            for r in rows
            if is_non_empty_entry(str(r.get(col, "")))
        )
        if c_freq:
            top_cat, top_c = c_freq.most_common(1)[0]
            highlights.append(
                f"Top {compact_header_label(col, 24)}: {top_cat} ({top_c} rows, {top_c / len(rows) * 100:.1f}%)"
            )
            break

    if not highlights:
        return []
    return ["  [Executive Rankings & Extremes]:", *(f"    - {h}" for h in highlights)]


_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:not|except|excluding|exclude|without|hindi|maliban\s+sa|walang|wala\s+sa)\b|\bnon-)"
    r"(?:\s+(?:from|in|sa|taga|ang|mga|of|the|at|with|by))*\s*$",
    re.IGNORECASE,
)
_WITHOUT_COL_RE = re.compile(
    r"\b(?:without|walang|missing)\s+([a-z0-9][a-z0-9\s_-]{1,28}?)"
    r"(?=\s+(?:in|from|on|for|during|this|last|next|and|or|vs|versus|patients?|clients?|rows?|records?)\b|$|[?,.;])",
    re.IGNORECASE,
)
_STOCK_HEADER_RE = re.compile(
    r"\b(stock|balance|qty|quantity|on[\s_-]*hand|remaining|inventory)\b",
    re.IGNORECASE,
)
_NEAR_MISS_PREPOSITION_RE = re.compile(
    r"\b(?:from|in|taga|province|municipality|city|barangay|phase|medicine|drug|med)\s+([a-z][a-z0-9-]{3,28})\b",
    re.IGNORECASE,
)
_NEAR_MISS_SKIP_COL_HINTS = (
    "remark",
    "note",
    "comment",
    "concern",
    "reason",
    "description",
    "address",
    "contact",
    "phone",
    "mobile",
    "email",
    "birth",
    "bday",
    "dob",
    "philhealth",
    "pin",
    "registry",
    "registration",
    "ccf",
)


def _is_value_negated_in_query(cleaned_q: str, phrase: str) -> bool:
    """Returns True when a matched filter phrase is immediately preceded by a negation/exclusion cue."""
    if not cleaned_q or not phrase:
        return False
    m = re.search(rf"\b{re.escape(phrase)}\b", cleaned_q)
    start = m.start() if m is not None else cleaned_q.find(phrase)
    if start <= 0:
        return False
    prefix = cleaned_q[max(0, start - 36) : start]
    return bool(_NEGATION_PREFIX_RE.search(prefix))


def _build_numeric_predicate_filter_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    cleaned_q: str,
) -> list[tuple[str, str, list[dict[str, str]]]]:
    """Extracts deterministic Age, Dorm Stay, and Stock/Quantity numeric predicates from natural-language queries."""
    predicates: list[tuple[str, str, list[dict[str, str]]]] = []
    if not rows or not cleaned_q:
        return predicates

    # 1. Age predicates & clinical age-group shortcuts
    age_col = next((h for h in schema.headers if _AGE_HEADER_RE.search(h)), None)
    if age_col:
        age_pairs: list[tuple[dict[str, str], float]] = []
        for r in rows:
            val = _try_parse_float(sanitize_prompt_label(r.get(age_col, ""), 32))
            if val is not None and 0 <= val <= 120:
                age_pairs.append((r, val))

        if age_pairs:
            age_rules: list[tuple[str, list[dict[str, str]]]] = []
            if re.search(r"\b(?:minors?|underage|under\s+18|below\s+18)\b", cleaned_q):
                age_rules.append(
                    ("< 18 (Minors)", [r for r, v in age_pairs if v < 18])
                )
            if re.search(r"\b(?:youth|young\s+adults?)\b", cleaned_q):
                age_rules.append(
                    ("18-24 (Youth)", [r for r, v in age_pairs if 18 <= v <= 24])
                )
            if re.search(
                r"\b(?:seniors?|elderly|60\+|60\s+and\s+(?:above|older|over))\b",
                cleaned_q,
            ):
                age_rules.append(
                    (">= 60 (Seniors)", [r for r, v in age_pairs if v >= 60])
                )

            m_age_rng = re.search(
                r"\bage(?:d|s)?\s+(?:between\s+)?(\d{1,3})\s*(?:to|and|-|–)\s*(\d{1,3})\b",
                cleaned_q,
            )
            if m_age_rng:
                lo, hi = float(m_age_rng.group(1)), float(m_age_rng.group(2))
                if lo > hi:
                    lo, hi = hi, lo
                age_rules.append(
                    (f"between {lo:g} and {hi:g}", [r for r, v in age_pairs if lo <= v <= hi])
                )
            else:
                m_age_ge = re.search(
                    r"\bage(?:d|s)?\s*(?:>=|at\s+least)\s*(\d{1,3})\b",
                    cleaned_q,
                )
                if m_age_ge:
                    n = float(m_age_ge.group(1))
                    age_rules.append((f">= {n:g}", [r for r, v in age_pairs if v >= n]))
                m_age_le = re.search(
                    r"\bage(?:d|s)?\s*(?:<=|at\s+most)\s*(\d{1,3})\b",
                    cleaned_q,
                )
                if m_age_le:
                    n = float(m_age_le.group(1))
                    age_rules.append((f"<= {n:g}", [r for r, v in age_pairs if v <= n]))
                m_age_gt = re.search(
                    r"\b(?:age(?:d|s)?\s*(?:>|over|above|older\s+than|more\s+than)|older\s+than)\s*(\d{1,3})\b",
                    cleaned_q,
                )
                if m_age_gt:
                    n = float(m_age_gt.group(1))
                    age_rules.append((f"> {n:g}", [r for r, v in age_pairs if v > n]))
                m_age_lt = re.search(
                    r"\b(?:age(?:d|s)?\s*(?:<|under|below|younger\s+than|less\s+than)|younger\s+than)\s*(\d{1,3})\b",
                    cleaned_q,
                )
                if m_age_lt:
                    n = float(m_age_lt.group(1))
                    if not (n == 18 and any(lbl.startswith("< 18") for lbl, _ in age_rules)):
                        age_rules.append((f"< {n:g}", [r for r, v in age_pairs if v < n]))

            seen_age_lbls: set[str] = set()
            for lbl, sub in age_rules:
                if lbl not in seen_age_lbls:
                    seen_age_lbls.add(lbl)
                    predicates.append((age_col, lbl, sub))

    # 2. Dorm Stay / Duration numeric predicates (days or months * 30)
    if schema.stay_col:
        stay_pairs: list[tuple[dict[str, str], float]] = []
        for r in rows:
            days, _ = _parse_stay_days(str(r.get(schema.stay_col, "")))
            if days is not None:
                stay_pairs.append((r, days))

        if stay_pairs:
            m_stay_gt = re.search(
                r"\b(?:stay|staying|stayed|dorm|duration)\s+(?:for\s+)?(over|above|more\s+than|longer\s+than|>=?|at\s+least)\s*(\d{1,4})\s*(days?|months?|mos?|araw|buwan)\b",
                cleaned_q,
            )
            if m_stay_gt:
                op_raw, num_s, unit = m_stay_gt.group(1), m_stay_gt.group(2), m_stay_gt.group(3).lower()
                n = float(num_s)
                is_mo = unit.startswith(("m", "buwan"))
                thresh = n * 30.0 if is_mo else n
                inclusive = op_raw in {">=", "at least"}
                sub = [r for r, d in stay_pairs if (d >= thresh if inclusive else d > thresh)]
                op_sym = ">=" if inclusive else ">"
                unit_lbl = f"{n:g} months (~{thresh:g}d)" if is_mo else f"{n:g} days"
                predicates.append((schema.stay_col, f"{op_sym} {unit_lbl}", sub))

            m_stay_lt = re.search(
                r"\b(?:stay|staying|stayed|dorm|duration)\s+(?:for\s+)?(under|below|less\s+than|shorter\s+than|<=?|at\s+most)\s*(\d{1,4})\s*(days?|months?|mos?|araw|buwan)\b",
                cleaned_q,
            )
            if m_stay_lt:
                op_raw, num_s, unit = m_stay_lt.group(1), m_stay_lt.group(2), m_stay_lt.group(3).lower()
                n = float(num_s)
                is_mo = unit.startswith(("m", "buwan"))
                thresh = n * 30.0 if is_mo else n
                inclusive = op_raw in {"<=", "at most"}
                sub = [r for r, d in stay_pairs if (d <= thresh if inclusive else d < thresh)]
                op_sym = "<=" if inclusive else "<"
                unit_lbl = f"{n:g} months (~{thresh:g}d)" if is_mo else f"{n:g} days"
                predicates.append((schema.stay_col, f"{op_sym} {unit_lbl}", sub))

    # 3. Stock / Balance / Quantity numeric predicates
    stock_col = next(
        (
            h
            for h in schema.headers
            if _STOCK_HEADER_RE.search(h)
            and h not in schema.date_cols
            and h not in schema.name_cols
        ),
        None,
    )
    if stock_col:
        stock_pairs: list[tuple[dict[str, str], float]] = []
        for r in rows:
            val = _try_parse_float(sanitize_prompt_label(r.get(stock_col, ""), 32))
            if val is not None:
                stock_pairs.append((r, val))

        if stock_pairs:
            m_st_lt = re.search(
                r"\b(?:stock|stocks|balance|qty|quantity|inventory|remaining|on[\s_-]*hand)\s*(below|under|less\s+than|<=?|at\s+most)\s*(\d+(?:\.\d+)?)\b",
                cleaned_q,
            )
            if m_st_lt:
                op_raw, n = m_st_lt.group(1), float(m_st_lt.group(2))
                inclusive = op_raw in {"<=", "at most"}
                sub = [r for r, v in stock_pairs if (v <= n if inclusive else v < n)]
                predicates.append((stock_col, f"{'<=' if inclusive else '<'} {n:g}", sub))

            m_st_gt = re.search(
                r"\b(?:stock|stocks|balance|qty|quantity|inventory|remaining|on[\s_-]*hand)\s*(over|above|more\s+than|>=?|at\s+least)\s*(\d+(?:\.\d+)?)\b",
                cleaned_q,
            )
            if m_st_gt:
                op_raw, n = m_st_gt.group(1), float(m_st_gt.group(2))
                inclusive = op_raw in {">=", "at least"}
                sub = [r for r, v in stock_pairs if (v >= n if inclusive else v > n)]
                predicates.append((stock_col, f"{'>=' if inclusive else '>'} {n:g}", sub))

    return predicates


def _build_near_miss_suggestions_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    cleaned_q: str,
    query_tokens: list[str],
    matched_filters: list[tuple[str, str, list[dict[str, str]]]],
    *,
    enforce_k: bool = False,
) -> list[str]:
    """Suggests closest encoded values strictly on permitted non-name columns when a user filter term misses."""
    explicit_terms = [
        m.group(1).lower()
        for m in _NEAR_MISS_PREPOSITION_RE.finditer(cleaned_q)
        if m.group(1).lower() not in _IGNORE_QUERY_TERMS
    ]
    candidate_terms: list[str] = list(dict.fromkeys(explicit_terms))
    if not candidate_terms and not matched_filters:
        candidate_terms = [
            t for t in query_tokens if len(t) >= 5 and t not in _IGNORE_QUERY_TERMS
        ][:4]
    if not candidate_terms:
        return []

    matched_terms_blob = " ".join(pred.lower() for _, pred, _ in matched_filters)
    unmatched_terms = [t for t in candidate_terms if t not in matched_terms_blob]
    if not unmatched_terms:
        return []

    # Build a strict non-name, non-PII categorical vocabulary and safe header list from permitted columns only
    vocab: list[tuple[str, str, str, tuple[str, ...]]] = []
    header_vocab: list[tuple[str, str, tuple[str, ...]]] = []
    for col in schema.headers:
        if (
            col == "_Tab"
            or col in schema.name_cols
            or _is_formula_helper_column(col)
        ):
            continue
        col_low = col.lower()
        if any(h in col_low for h in _NAME_COL_HINTS) or any(
            h in col_low for h in _NEAR_MISS_SKIP_COL_HINTS
        ):
            continue
        short_col = compact_header_label(col, 28)
        h_low = short_col.lower()
        h_toks = tuple(t for t in _NON_ALNUM_RE.split(h_low) if len(t) >= 4)
        if h_toks:
            header_vocab.append((short_col, h_low, h_toks))
        if col == schema.sex_col or col in schema.date_cols:
            continue
        counts: Counter[str] = Counter()
        display_map: dict[str, str] = {}
        for r in rows:
            raw_v = sanitize_prompt_label(r.get(col, ""), 64)
            if not is_non_empty_entry(raw_v) or len(raw_v) < 3:
                continue
            low_v = raw_v.lower()
            counts[low_v] += 1
            display_map.setdefault(low_v, raw_v)
        if len(counts) > 120:
            continue
        for low_v, cnt in counts.most_common(60):
            if enforce_k and is_small_cell_suppressed(cnt, enforce_k=True):
                continue
            v_toks = tuple(t for t in _NON_ALNUM_RE.split(low_v) if len(t) >= 4)
            vocab.append((short_col, display_map[low_v], low_v, v_toks))

    if not vocab and not header_vocab:
        return []

    # Also build 2-word phrase candidates from cleaned_q (e.g. "la unoin" -> "La Union")
    raw_words = [w for w in _NON_ALNUM_RE.split(cleaned_q.lower()) if len(w) >= 2]
    phrase_terms: list[str] = []
    for w1, w2 in zip(raw_words, raw_words[1:]):
        if w1 in _IGNORE_QUERY_TERMS and w2 in _IGNORE_QUERY_TERMS:
            continue
        phrase = f"{w1} {w2}"
        if len(phrase) >= 6 and phrase not in matched_terms_blob:
            phrase_terms.append(phrase)

    suggestions_out: list[str] = []
    seen_terms: set[str] = set()
    for term in [*unmatched_terms[:2], *phrase_terms[:2]]:
        if term in seen_terms:
            continue
        seen_terms.add(term)
        scored: list[tuple[int, str, str]] = []
        max_d = 2 if len(term) >= 6 else 1
        seen_vals: set[tuple[str, str]] = set()
        for short_col, disp, low_v, v_toks in vocab:
            if term == low_v or term in v_toks:
                scored = []
                break
            best_d = max_d + 1
            targets = (low_v,) if " " in term else (low_v, *v_toks)
            for vt in targets:
                d = damerau_levenshtein(term, vt, max_dist=max_d)
                if d < best_d:
                    best_d = d
                elif " " not in term and len(term) >= 5 and len(vt) >= 5 and term[:4] == vt[:4]:
                    best_d = min(best_d, max_d)
            if best_d <= max_d and (short_col, disp) not in seen_vals:
                seen_vals.add((short_col, disp))
                scored.append((best_d, short_col, disp))
        if scored:
            scored.sort(key=lambda item: (item[0], item[2]))
            top_str = ", ".join(f"{c}='{v}'" for _, c, v in scored[:3])
            suggestions_out.append(
                f"    - Query term '{term}' matched 0 encoded rows cleanly. "
                f"Closest encoded values in permitted columns: {top_str}. "
                "Politely ask if the user meant one of these."
            )
            continue
        # Fallback: check permitted non-name column headers for typo recovery (e.g. 'provice' -> 'Province')
        if " " not in term and len(term) >= 5 and header_vocab:
            hdr_scored: list[tuple[int, str]] = []
            seen_hdrs: set[str] = set()
            for short_col, h_low, h_toks in header_vocab:
                if term == h_low or term in h_toks:
                    hdr_scored = []
                    break
                best_d = max_d + 1
                for ht in (h_low, *h_toks):
                    d = damerau_levenshtein(term, ht, max_dist=max_d)
                    if d < best_d:
                        best_d = d
                if best_d <= max_d and short_col not in seen_hdrs:
                    seen_hdrs.add(short_col)
                    hdr_scored.append((best_d, short_col))
            if hdr_scored:
                hdr_scored.sort(key=lambda item: (item[0], item[1]))
                top_hdrs = ", ".join(f"'{h}'" for _, h in hdr_scored[:3])
                suggestions_out.append(
                    f"    - Query term '{term}' did not match an exact column, but resembles permitted column(s): {top_hdrs}. "
                    "Use or suggest the closest column naturally."
                )

    if not suggestions_out:
        return []
    return ["\n  [Near-Miss Value Suggestions (Did You Mean?)]:", *suggestions_out]


def _build_query_value_filter_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    query: str,
    time_filter: TimeFilter | None = None,
    db_spec: InstitutionalDatabaseSpec | None = None,
    *,
    chat_mode: bool = False,
    intent: SheetQueryIntent | None = None,
    enforce_k: bool = False,
) -> list[str]:
    """Detects exact/fuzzy cell values, short TRC codes, negations, numeric ranges, same-column OR/vs comparisons, and AND intersections."""
    cleaned_q = _MENTION_RE.sub("", (query or "")).strip().lower()
    if len(cleaned_q) < 2 or not rows:
        return []

    query_word_set = frozenset(
        t
        for t in _NON_ALNUM_RE.split(cleaned_q)
        if len(t) >= 4 or t in TRC_SHORT_DOMAIN_CODES
    )
    query_tokens = list(
        dict.fromkeys(
            t
            for t in _NON_ALNUM_RE.split(cleaned_q)
            if (len(t) >= 4 or t in TRC_SHORT_DOMAIN_CODES)
            and t not in _IGNORE_QUERY_TERMS
        )
    )[:20]
    compiled_query_tokens = tuple(
        (q_tok, re.compile(rf"\b{re.escape(q_tok)}\b", re.IGNORECASE))
        for q_tok in query_tokens
    )

    matched_filters: list[tuple[str, str, list[dict[str, str]]]] = []
    seen_col_filters: set[tuple[str, str]] = set()
    exact_matched_tokens: set[str] = set()

    # 1. Numeric predicates (Age, clinical age shortcuts, Dorm Stay, Stock/Quantity)
    numeric_preds = _build_numeric_predicate_filter_lines(rows, schema, cleaned_q)
    for col, pred_label, subset in numeric_preds:
        seen_col_filters.add((col, pred_label.lower()))
        matched_filters.append((col, pred_label, subset))

    # 2. "without <column>" / "walang <column>" blank-cell exclusion filters
    for m_wo in _WITHOUT_COL_RE.finditer(cleaned_q):
        target_phrase = _WHITESPACE_RE.sub(" ", m_wo.group(1)).strip().lower()
        if not target_phrase or target_phrase in _IGNORE_QUERY_TERMS:
            continue
        for col in schema.headers:
            if col == "_Tab" or (enforce_k and col in schema.name_cols):
                continue
            col_short_low = compact_header_label(col, 48).lower()
            col_toks = {
                t
                for t in _NON_ALNUM_RE.split(col.lower())
                if len(t) >= 4 or t in TRC_SHORT_DOMAIN_CODES
            }
            if target_phrase == col_short_low or target_phrase in col_toks:
                blank_rows = [
                    r
                    for r in rows
                    if not is_non_empty_entry(sanitize_prompt_label(r.get(col, ""), 120))
                ]
                if 0 < len(blank_rows) < len(rows) and (col, f"without:{target_phrase}") not in seen_col_filters:
                    seen_col_filters.add((col, f"without:{target_phrase}"))
                    matched_filters.append((col, "is BLANK / NO (WITHOUT)", blank_rows))
                    break

    # 3. Exact, short-code, token-contains, negation, and typo/phonetic live cell matching
    for col in schema.headers:
        if col == "_Tab" or col == schema.sex_col or col in schema.date_cols:
            continue
        if enforce_k and col in schema.name_cols:
            continue
        if chat_mode and _is_formula_helper_column(col):
            continue
        val_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        display_val: dict[str, str] = {}
        for r in rows:
            raw_v = sanitize_prompt_label(r.get(col, ""), 120)
            if not is_non_empty_entry(raw_v) or len(raw_v) < 2:
                continue
            low_v = raw_v.lower()
            val_buckets[low_v].append(r)
            display_val.setdefault(low_v, raw_v)

        for low_v, bucket in val_buckets.items():
            if low_v in _IGNORE_QUERY_TERMS:
                continue
            if len(low_v) < 3 and low_v not in TRC_SHORT_DOMAIN_CODES:
                continue
            if len(low_v) <= 3:
                matched = bool(re.search(rf"\b{re.escape(low_v)}\b", cleaned_q))
            else:
                matched = len(low_v) <= 64 and low_v in cleaned_q
            if not matched and col in schema.name_cols:
                matched = any(
                    tok in query_word_set
                    for tok in _NON_ALNUM_RE.split(low_v)
                    if len(tok) >= 4 and tok not in _IGNORE_QUERY_TERMS
                )
            if matched and 0 < len(bucket) < len(rows):
                seen_col_filters.add((col, low_v))
                exact_matched_tokens.update(
                    t for t in _NON_ALNUM_RE.split(low_v) if len(t) >= 4
                )
                if _is_value_negated_in_query(cleaned_q, low_v):
                    b_ids = {id(r) for r in bucket}
                    inv_rows = [r for r in rows if id(r) not in b_ids]
                    if 0 < len(inv_rows) < len(rows):
                        matched_filters.append(
                            (col, f"!= '{display_val[low_v]}' (EXCLUDED)", inv_rows)
                        )
                else:
                    matched_filters.append((col, f"== '{display_val[low_v]}'", bucket))

        for q_tok, tok_re in compiled_query_tokens:
            if any(col == c and q_tok in lv for c, lv in seen_col_filters):
                continue
            sub_rows = [
                r
                for low_v, b_rows in val_buckets.items()
                if tok_re.search(low_v)
                for r in b_rows
            ]
            if 0 < len(sub_rows) < len(rows):
                seen_col_filters.add((col, q_tok))
                exact_matched_tokens.add(q_tok)
                if _is_value_negated_in_query(cleaned_q, q_tok):
                    s_ids = {id(r) for r in sub_rows}
                    inv_rows = [r for r in rows if id(r) not in s_ids]
                    if 0 < len(inv_rows) < len(rows):
                        matched_filters.append(
                            (col, f"not contains '{q_tok}' (EXCLUDED)", inv_rows)
                        )
                else:
                    matched_filters.append((col, f"contains '{q_tok}'", sub_rows))
                continue

            # Typo-tolerant & phonetic matching against live encoded values on permitted columns (skip tokens already matched cleanly)
            if q_tok in exact_matched_tokens or len(q_tok) < 5 or len(val_buckets) > 400:
                continue
            max_d = 1 if len(q_tok) <= 6 else 2
            q_skel = phonetic_name_skeleton(q_tok) if col in schema.name_cols else ""
            best_dist = max_d + 1
            best_low_vals: list[str] = []
            for low_v in val_buckets:
                v_toks = [t for t in _NON_ALNUM_RE.split(low_v) if len(t) >= 4]
                for vt in v_toks:
                    if len(q_tok) <= 6 and q_tok[0] != vt[0]:
                        continue
                    d = damerau_levenshtein(q_tok, vt, max_dist=max_d)
                    if (
                        d > max_d
                        and q_skel
                        and len(q_skel) >= 3
                        and phonetic_name_skeleton(vt) == q_skel
                    ):
                        d = max_d
                    if d < best_dist:
                        best_dist = d
                        best_low_vals = [low_v]
                    elif d == best_dist and d <= max_d and low_v not in best_low_vals:
                        best_low_vals.append(low_v)
            if best_low_vals and len(best_low_vals) <= 3:
                fuzzy_rows = [
                    r for lv in best_low_vals for r in val_buckets[lv]
                ]
                if 0 < len(fuzzy_rows) < len(rows):
                    disp_lbl = display_val[best_low_vals[0]]
                    seen_col_filters.add((col, q_tok))
                    seen_col_filters.add((col, best_low_vals[0]))
                    if _is_value_negated_in_query(cleaned_q, q_tok):
                        f_ids = {id(r) for r in fuzzy_rows}
                        inv_rows = [r for r in rows if id(r) not in f_ids]
                        if 0 < len(inv_rows) < len(rows):
                            matched_filters.append(
                                (col, f"!= '{disp_lbl}' (fuzzy EXCLUDED for '{q_tok}')", inv_rows)
                            )
                    else:
                        matched_filters.append(
                            (col, f"≈ '{disp_lbl}' (fuzzy match for '{q_tok}')", fuzzy_rows)
                        )

    near_miss_lines = _build_near_miss_suggestions_lines(
        rows,
        schema,
        cleaned_q,
        query_tokens,
        matched_filters,
        enforce_k=enforce_k,
    )

    if not matched_filters:
        return near_miss_lines

    matched_filters.sort(key=lambda item: len(item[2]))
    out: list[str] = [
        "\n  [Query-Matched Subset Analytics (100% of rows matching query terms)]:"
    ]
    for col, pred_label, subset in matched_filters[:4]:
        short_col = compact_header_label(col, 32)
        if is_filtered_count_suppressed(len(subset), enforce_k=enforce_k):
            out.append(
                f"    * Filter `{short_col} {pred_label}`: "
                f"< {K_ANONYMITY_THRESHOLD} (suppressed) matching rows "
                "(details suppressed for RA 10173 k-anonymity)"
            )
            continue
        out.append(
            f"    * Filter `{short_col} {pred_label}`: "
            f"{format_k_safe_count(len(subset), enforce_k=enforce_k)} matching rows "
            f"(out of {format_k_safe_count(len(rows), enforce_k=enforce_k)})"
        )
        if subset:
            if chat_mode:
                out.extend(
                    _build_compact_subset_profile(
                        subset, schema, db_spec=db_spec, intent=intent, enforce_k=enforce_k
                    )
                )
            else:
                out.extend(
                    _profile_all_columns(
                        subset, schema, db_spec=db_spec, enforce_k=enforce_k
                    )
                )

    # 4. Same-Column OR Union & Side-by-Side Comparison (e.g., "La Union vs Pangasinan", "Phase 1 or Phase 2")
    same_col_positive: dict[str, list[tuple[str, list[dict[str, str]]]]] = defaultdict(list)
    for col, pred_label, subset in matched_filters:
        if "EXCLUDED" in pred_label or "WITHOUT" in pred_label:
            continue
        sub_sig = frozenset(id(r) for r in subset)
        if any(frozenset(id(r) for r in prev_sub) == sub_sig for _, prev_sub in same_col_positive[col]):
            continue
        same_col_positive[col].append((pred_label, subset))

    same_col_unions: dict[str, tuple[str, list[dict[str, str]]]] = {}
    for col, items in same_col_positive.items():
        if len(items) < 2:
            continue
        short_col = compact_header_label(col, 32)
        union_ids: set[int] = set()
        for _, sub in items[:4]:
            union_ids.update(id(r) for r in sub)
        union_rows = [r for r in rows if id(r) in union_ids]
        union_desc = " OR ".join(lbl for lbl, _ in items[:4])
        same_col_unions[col] = (f"({union_desc})", union_rows)

        out.append(f"\n  [Same-Column Comparison & OR Union — {short_col}]:")
        for lbl, sub in items[:4]:
            if is_filtered_count_suppressed(len(sub), enforce_k=enforce_k):
                out.append(
                    f"    - {lbl}: < {K_ANONYMITY_THRESHOLD} (suppressed) rows"
                )
            else:
                pct = (len(sub) / len(rows) * 100.0) if rows else 0.0
                out.append(
                    f"    - {lbl}: {format_k_safe_count(len(sub), enforce_k=enforce_k)} rows ({pct:.1f}%)"
                )
        if len(items) == 2:
            lbl_a, sub_a = items[0]
            lbl_b, sub_b = items[1]
            if not is_filtered_count_suppressed(len(sub_a), enforce_k=enforce_k) and not is_filtered_count_suppressed(
                len(sub_b), enforce_k=enforce_k
            ):
                diff = len(sub_a) - len(sub_b)
                if diff == 0:
                    delta_txt = "tied (0 difference)"
                elif diff > 0:
                    delta_txt = f"{lbl_a} leads by +{diff:,} rows"
                else:
                    delta_txt = f"{lbl_b} leads by +{-diff:,} rows"
                out.append(f"    - Head-to-Head Delta: {delta_txt}")
        if is_filtered_count_suppressed(len(union_rows), enforce_k=enforce_k):
            out.append(
                f"    - Combined OR Union ({union_desc}): < {K_ANONYMITY_THRESHOLD} (suppressed) rows"
            )
        else:
            u_pct = (len(union_rows) / len(rows) * 100.0) if rows else 0.0
            out.append(
                f"    - Combined OR Union ({union_desc}): "
                f"{format_k_safe_count(len(union_rows), enforce_k=enforce_k)} rows ({u_pct:.1f}%)"
            )

    distinct_col_filters: list[tuple[str, str, list[dict[str, str]]]] = []
    used_cols: set[str] = set()
    for col, pred_label, subset in matched_filters:
        if col not in used_cols:
            used_cols.add(col)
            if col in same_col_unions:
                u_lbl, u_rows = same_col_unions[col]
                distinct_col_filters.append((col, u_lbl, u_rows))
            else:
                distinct_col_filters.append((col, pred_label, subset))

    if schema.sex_col:
        m_male = re.search(r"\b(male|men|boy|lalaki|lallaki)\b", cleaned_q)
        m_female = re.search(r"\b(female|women|girl|babae|babbai)\b", cleaned_q)
        has_male = bool(m_male)
        has_female = bool(m_female)
        if has_male ^ has_female:
            matched_word = (m_male.group(1) if m_male else m_female.group(1)) if (m_male or m_female) else ""
            base_sex = "Male" if has_male else "Female"
            negated_sex = _is_value_negated_in_query(cleaned_q, matched_word)
            if negated_sex:
                sex_subset = [
                    r
                    for r in rows
                    if _normalize_sex(str(r.get(schema.sex_col, ""))) != base_sex
                ]
                sex_pred = f"!= '{base_sex}' (EXCLUDED)"
            else:
                sex_subset = [
                    r
                    for r in rows
                    if _normalize_sex(str(r.get(schema.sex_col, ""))) == base_sex
                ]
                sex_pred = f"== '{base_sex}'"
            if 0 < len(sex_subset) < len(rows):
                distinct_col_filters.append((schema.sex_col, sex_pred, sex_subset))

    if time_filter and time_filter.is_active and schema.date_cols:
        t_rows, _ = _filter_rows_by_time(rows, schema.date_cols, time_filter)
        if 0 < len(t_rows) < len(rows):
            distinct_col_filters.append(
                (schema.date_cols[0], f"in ({time_filter.format_label()})", t_rows)
            )

    if len(distinct_col_filters) >= 2:
        allowed_ids = {id(r) for r in distinct_col_filters[0][2]}
        for _col, _pred, sub in distinct_col_filters[1:]:
            allowed_ids &= {id(r) for r in sub}
        compound_rows = [r for r in rows if id(r) in allowed_ids]
        compound_desc = " AND ".join(
            f"{compact_header_label(c, 24)} {p}"
            for c, p, _ in distinct_col_filters[:4]
        )
        if is_filtered_count_suppressed(len(compound_rows), enforce_k=enforce_k):
            out.append(
                f"\n    * Compound AND Filter (`{compound_desc}`): "
                f"< {K_ANONYMITY_THRESHOLD} (suppressed) matching rows "
                "(details suppressed for RA 10173 k-anonymity)"
            )
            # Anti-oracle safe relaxation hint: identical wording for 0..4, listing only individual filters with >= 5 rows
            safe_individual = [
                f"{compact_header_label(c, 24)} {p} ({format_k_safe_count(len(sub), enforce_k=True)})"
                for c, p, sub in distinct_col_filters[:4]
                if len(sub) >= K_ANONYMITY_THRESHOLD
            ]
            if safe_individual:
                out.append(
                    "    * [Compound-Filter Relaxation Hint]: "
                    "Fewer than 5 rows matched the combined filter, but broader individual filters have safe counts: "
                    + "; ".join(safe_individual)
                    + ". Offer to check one broader condition at a time."
                )
        else:
            out.append(
                f"\n    * Compound AND Filter (`{compound_desc}`): "
                f"{format_k_safe_count(len(compound_rows), enforce_k=enforce_k)} matching rows "
                f"(out of {format_k_safe_count(len(rows), enforce_k=enforce_k)})"
            )
            if not compound_rows:
                individual_parts = [
                    f"{compact_header_label(c, 24)} {p} ({len(sub)} rows)"
                    for c, p, sub in distinct_col_filters[:4]
                    if len(sub) > 0
                ]
                if individual_parts:
                    out.append(
                        "    * [Compound-Filter Relaxation Hint]: "
                        "0 rows matched all combined conditions simultaneously, though individual conditions still have rows: "
                        + "; ".join(individual_parts)
                        + ". Explain the lack of overlap clearly and offer to relax one filter."
                    )
            elif compound_rows:
                if chat_mode:
                    out.extend(
                        _build_compact_subset_profile(
                            compound_rows,
                            schema,
                            db_spec=db_spec,
                            intent=intent,
                            enforce_k=enforce_k,
                        )
                    )
                else:
                    out.extend(
                        _profile_all_columns(
                            compound_rows,
                            schema,
                            db_spec=db_spec,
                            enforce_k=enforce_k,
                        )
                    )

    if near_miss_lines:
        out.extend(near_miss_lines)

    return out


def _format_period_deltas(
    counts: Counter[str],
    *,
    enforce_k: bool = False,
) -> str:
    keys = sorted(counts)
    if len(keys) < 2 or len(keys) > 12:
        return ""
    deltas: list[str] = []
    for prev_k, curr_k in zip(keys, keys[1:]):
        prev_v = counts[prev_k]
        curr_v = counts[curr_k]
        if is_small_cell_suppressed(prev_v, enforce_k=enforce_k) or is_small_cell_suppressed(
            curr_v, enforce_k=enforce_k
        ):
            continue
        diff = curr_v - prev_v
        sign = "+" if diff >= 0 else ""
        pct = f" ({sign}{diff / prev_v * 100:.1f}%)" if prev_v > 0 else ""
        deltas.append(f"{prev_k}->{curr_k}: {sign}{diff}{pct}")
    return ", ".join(deltas)


def _profile_date_rollups(
    rows: list[dict[str, str]],
    primary_date: str | None,
    *,
    include_forecast: bool = True,
    enforce_k: bool = False,
) -> list[str]:
    if not primary_date:
        return []
    year_counts: Counter[str] = Counter()
    quarter_counts: Counter[str] = Counter()
    semester_counts: Counter[str] = Counter()
    ym_counts: Counter[str] = Counter()
    for r in rows:
        yr, mo = parse_year_month(str(r.get(primary_date, "")))
        if yr:
            year_counts[yr] += 1
            if mo:
                quarter_counts[f"{yr}-Q{_month_to_quarter(mo)}"] += 1
                semester_counts[f"{yr}-{'H1' if mo <= 6 else 'H2'}"] += 1
                ym_counts[f"{yr}-{mo:02d}"] += 1

    lines: list[str] = []
    if year_counts:
        short_d = compact_header_label(primary_date, 32)
        y_deltas = _format_period_deltas(year_counts, enforce_k=enforce_k)
        lines.append(
            f"  Rows by Year ('{short_d}'): "
            + ", ".join(
                f"{y}={format_k_safe_count(c, enforce_k=enforce_k)}"
                for y, c in sorted(year_counts.items())
            )
            + (f" | YoY Delta: {y_deltas}" if y_deltas else "")
        )
    if quarter_counts:
        q_deltas = _format_period_deltas(quarter_counts, enforce_k=enforce_k)
        lines.append(
            "  Rows by Quarter: "
            + ", ".join(
                f"{q}={format_k_safe_count(c, enforce_k=enforce_k)}"
                for q, c in sorted(quarter_counts.items())
            )
            + (f" | QoQ Delta: {q_deltas}" if q_deltas else "")
        )
    if semester_counts:
        lines.append(
            "  Rows by Semester: "
            + ", ".join(
                f"{s}={format_k_safe_count(c, enforce_k=enforce_k)}"
                for s, c in sorted(semester_counts.items())
            )
        )
    if 1 < len(ym_counts) <= 36:
        m_deltas = _format_period_deltas(ym_counts, enforce_k=enforce_k)
        lines.append(
            "  Rows by Month (YYYY-MM): "
            + ", ".join(
                f"{ym}={format_k_safe_count(c, enforce_k=enforce_k)}"
                for ym, c in sorted(ym_counts.items())
            )
            + (f" | MoM Delta: {m_deltas}" if m_deltas else "")
        )
    if include_forecast and not (
        enforce_k and any(is_small_cell_suppressed(c, enforce_k=True) for c in ym_counts.values())
    ):
        lines.extend(build_time_series_forecast_lines(ym_counts, quarter_counts))
    return lines


def _build_forecast_only_lines(
    rows: list[dict[str, str]],
    primary_date: str | None,
) -> list[str]:
    """Computes Holt-Winters time-series forecast lines on demand without repeating full date rollups."""
    if not primary_date:
        return []
    quarter_counts: Counter[str] = Counter()
    ym_counts: Counter[str] = Counter()
    for r in rows:
        yr, mo = parse_year_month(str(r.get(primary_date, "")))
        if yr and mo:
            quarter_counts[f"{yr}-Q{_month_to_quarter(mo)}"] += 1
            ym_counts[f"{yr}-{mo:02d}"] += 1
    return build_time_series_forecast_lines(ym_counts, quarter_counts)


def _profile_admission_cohorts(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    enforce_k: bool = False,
) -> list[str]:
    """Splits rows/clients into Newly Admitted vs Carry-Over when both Date Rendered and Date Admitted exist."""
    if (
        not schema.primary_date
        or not schema.admitted_col
        or schema.primary_date == schema.admitted_col
    ):
        return []

    new_rows = 0
    carry_rows = 0
    new_clients: set[str] = set()
    carry_clients: set[str] = set()

    for r in rows:
        r_yr, r_mo = parse_year_month(str(r.get(schema.primary_date, "")))
        a_yr, a_mo = parse_year_month(str(r.get(schema.admitted_col, "")))
        if not r_yr or not a_yr:
            continue
        c_key = schema.extract_person_identity_key(r)
        if (a_yr, a_mo or 0) == (r_yr, r_mo or 0):
            new_rows += 1
            if c_key:
                new_clients.add(c_key)
        elif (a_yr, a_mo or 0) < (r_yr, r_mo or 0):
            carry_rows += 1
            if c_key:
                carry_clients.add(c_key)

    if new_rows == 0 and carry_rows == 0:
        return []

    new_r_txt = format_k_safe_count(new_rows, enforce_k=enforce_k)
    carry_r_txt = format_k_safe_count(carry_rows, enforce_k=enforce_k)
    new_str = (
        f"{new_r_txt} rows ({format_k_safe_count(len(new_clients), enforce_k=enforce_k)} unique clients)"
        if new_clients
        else f"{new_r_txt} rows"
    )
    carry_str = (
        f"{carry_r_txt} rows ({format_k_safe_count(len(carry_clients), enforce_k=enforce_k)} unique clients)"
        if carry_clients
        else f"{carry_r_txt} rows"
    )
    return [
        f"  Admission Cohort Split: New Admissions in Rendered Month={new_str} | Carry-Over from Prior Month/Year={carry_str}"
    ]


def _profile_client_attendance(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    include_fuzzy: bool = True,
) -> tuple[int, list[str]]:
    primary_name = schema.primary_name
    has_split = resolve_split_name_columns(schema.headers) is not None
    if not primary_name and not has_split:
        return 0, []

    footprints: dict[str, ClientFootprint] = {}
    for r in rows:
        raw_n = schema.extract_person_name(r, 64)
        if not is_non_empty_entry(raw_n):
            continue
        norm_n = _normalize_client_name(raw_n)
        fp = footprints.get(norm_n)
        if fp is None:
            fp = ClientFootprint(display_name=raw_n)
            footprints[norm_n] = fp
        fp.total_rows += 1
        tab_v = sanitize_prompt_label(r.get("_Tab", ""), 40)
        if tab_v:
            fp.tabs.add(tab_v)
        if schema.stay_col:
            stay_num, stay_lbl = _parse_stay_days(str(r.get(schema.stay_col, "")))
            if stay_num is not None and (fp.max_stay is None or stay_num > fp.max_stay):
                fp.max_stay = stay_num
                fp.max_stay_label = stay_lbl
        if schema.primary_date:
            d_obj = parse_full_date(str(r.get(schema.primary_date, "")))
            if d_obj is not None:
                if fp.min_date is None or d_obj < fp.min_date:
                    fp.min_date = d_obj
                if fp.max_date is None or d_obj > fp.max_date:
                    fp.max_date = d_obj

    if not footprints:
        return 0, []

    total_unique = len(footprints)
    total_named = sum(fp.total_rows for fp in footprints.values())
    short_n = compact_header_label(primary_name or "Full Name", 32)
    top_clients = sorted(
        footprints.items(), key=lambda kv: (-kv[1].total_rows, kv[0])
    )[:30]
    readout_parts: list[str] = []
    for _key, fp in top_clients:
        detail = f"{fp.total_rows} row{'s' if fp.total_rows != 1 else ''}"
        if fp.max_stay_label is not None:
            detail += f", max_stay={fp.max_stay_label}"
        elif fp.max_stay is not None:
            detail += f", max_stay={fp.max_stay:.0f}d"
        if fp.min_date and fp.max_date and fp.min_date != fp.max_date:
            span_days = (fp.max_date - fp.min_date).days + 1
            detail += f", span={fp.min_date.isoformat()}..{fp.max_date.isoformat()} ({span_days}d)"
        if fp.tabs and len(fp.tabs) <= 3:
            detail += f" in {'/'.join(sorted(fp.tabs))}"
        readout_parts.append(f"{fp.display_name} ({detail})")

    out_lines = [
        f"  Unique Clients in '{short_n}': {total_unique} unique clients across {total_named} rows",
        "  Client Attendance / Record Counts: " + ", ".join(readout_parts),
    ]
    if include_fuzzy:
        fuzzy_dups = find_fuzzy_duplicate_clients(
            {k: fp.display_name for k, fp in footprints.items()}
        )
        if fuzzy_dups:
            dup_str = "; ".join(
                f"'{a}' <-> '{b}' ({sim * 100:.0f}%)" for a, b, sim in fuzzy_dups
            )
            out_lines.append(
                f"  Fuzzy Name Resolution Alerts ({len(fuzzy_dups)} probable spelling variant(s)): {dup_str}"
            )
    return total_unique, out_lines


def _profile_single_column(
    col: str,
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    total_unique_clients: int,
    *,
    enforce_k: bool = False,
) -> tuple[str | None, bool]:
    freq: Counter[str] = Counter()
    cat_clients: dict[str, set[str]] = defaultdict(set)
    numeric_vals: list[float] = []
    non_empty = 0
    has_person_name = bool(
        schema.primary_name or resolve_split_name_columns(schema.headers) is not None
    )
    # Preserve explicit 'No' / 'False' values in Yes/No question columns (e.g. 'Charge to MAIFIP?')
    is_boolean_flag_col = col.strip().endswith("?") or any(
        (r.get(col) or "").strip().lower() in {"yes", "true"}
        for r in rows[:50]
    )

    for r in rows:
        raw = sanitize_prompt_label(r.get(col, ""), 120)
        if not is_non_empty_entry(raw) and not (
            is_boolean_flag_col and raw.lower() in {"no", "false"}
        ):
            continue
        non_empty += 1
        parsed_num = _try_parse_float(raw)
        if parsed_num is not None:
            numeric_vals.append(parsed_num)
        if len(raw) <= 64:
            freq[raw] += 1
            if has_person_name:
                rn = schema.extract_person_name(r)
                if is_non_empty_entry(rn):
                    cat_clients[raw].add(_normalize_client_name(rn))

    short_col = compact_header_label(col, 44)
    if non_empty == 0:
        return short_col, True

    if is_small_cell_suppressed(non_empty, enforce_k=enforce_k):
        return (
            f"  Column '{short_col}': {format_k_safe_count(non_empty, enforce_k=True)} active rows "
            "(values suppressed for RA 10173 k-anonymity)",
            False,
        )

    if _AGE_HEADER_RE.search(col) and numeric_vals:
        brackets = Counter(_age_to_bracket(av) for av in numeric_vals if 0 < av < 120)
        avg_age = sum(numeric_vals) / len(numeric_vals)
        med_age = median(numeric_vals)
        bracket_str = ", ".join(
            (
                f"{k}={format_k_safe_count(v, enforce_k=True)}"
                if is_small_cell_suppressed(v, enforce_k=enforce_k)
                else f"{k}={v} ({v / len(numeric_vals) * 100:.0f}%)"
            )
            for k, v in sorted(brackets.items(), key=lambda kv: (-kv[1], kv[0]))
        )
        range_part = (
            ""
            if enforce_k
            else f", min={min(numeric_vals):.0f}, max={max(numeric_vals):.0f}"
        )
        return (
            f"  Column '{short_col}' ({format_k_safe_count(non_empty, enforce_k=enforce_k)} filled): "
            f"avg={avg_age:.1f}, median={med_age:.1f}{range_part} | Age Brackets: {bracket_str}",
            False,
        )

    is_mostly_numeric = len(numeric_vals) >= max(3, int(non_empty * 0.75))
    if is_mostly_numeric and len(freq) > 12:
        total_s = sum(numeric_vals)
        avg_s = total_s / len(numeric_vals)
        med_s = median(numeric_vals)
        range_part = (
            ""
            if enforce_k
            else f", min={min(numeric_vals):,.2f}, max={max(numeric_vals):,.2f}"
        )
        return (
            f"  Column '{short_col}': {format_k_safe_count(non_empty, enforce_k=enforce_k)} active rows | "
            f"sum={total_s:,.2f}, avg={avg_s:,.2f}, median={med_s:,.2f}{range_part}",
            False,
        )

    if 1 <= len(freq) <= 45:
        top_items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
        show_uniq = (
            has_person_name
            and total_unique_clients > 0
            and len(rows) > total_unique_clients
        )
        breakdown = ", ".join(
            f"{k}={format_k_safe_count(v, enforce_k=enforce_k)} "
            f"({format_k_safe_count(len(cat_clients.get(k, set())), enforce_k=enforce_k)} uniq)"
            if show_uniq and len(cat_clients.get(k, set())) < v
            else f"{k}={format_k_safe_count(v, enforce_k=enforce_k)}"
            for k, v in top_items
        )
        return (
            f"  Column '{short_col}' "
            f"({format_k_safe_count(non_empty, enforce_k=enforce_k)}/{format_k_safe_count(len(rows), enforce_k=enforce_k)} rows): "
            f"{breakdown}",
            False,
        )

    return (
        f"  Column '{short_col}': {format_k_safe_count(non_empty, enforce_k=enforce_k)}/"
        f"{format_k_safe_count(len(rows), enforce_k=enforce_k)} active rows ({len(freq)} distinct values)",
        False,
    )


def _parse_csm_likert_score(raw: str) -> int | None:
    """Parses a 1–5 SubCART CSM Likert rating from numeric ('5', '4') or label ('5 - Strongly Agree', 'Agree') values."""
    text = (raw or "").strip().lower()
    if not text or text in _EMPTY_SENTINELS:
        return None
    if text in {"5", "5.0"} or text.startswith("5 ") or text.startswith("5-") or "strongly agree" in text:
        return 5
    if text in {"4", "4.0"} or text.startswith("4 ") or text.startswith("4-"):
        return 4
    if text in {"3", "3.0"} or text.startswith("3 ") or text.startswith("3-") or "neither" in text:
        return 3
    if text in {"2", "2.0"} or text.startswith("2 ") or text.startswith("2-") or "strongly disagree" in text:
        return 1 if "strongly disagree" in text else 2
    if text in {"1", "1.0"} or text.startswith("1 ") or text.startswith("1-"):
        return 1
    if text == "agree":
        return 4
    if text == "disagree":
        return 2
    return None


def _csm_adjectival_rating(score_pct: float) -> str:
    if score_pct >= 95.0:
        return "Outstanding"
    if score_pct >= 90.0:
        return "Very Satisfactory"
    if score_pct >= 80.0:
        return "Satisfactory"
    if score_pct >= 60.0:
        return "Fair"
    return "Poor"


def _format_sqd_column_label(col: str) -> str:
    """Formats an SQD column header with its canonical SubCART dimension name from Terminologies.docx."""
    short = compact_header_label(col, 36)
    m_code = _SQD_CODE_RE.search(col)
    if m_code:
        code = f"SQD{m_code.group(1)}"
        title, _ = SUBCART_SQD_TERMINOLOGIES.get(code, ("", ""))
        if title and title.lower() not in short.lower():
            return f"{code} {title}"
    return short


def _profile_csm_sqd_ratings(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
) -> list[str]:
    """Computes SubCART Monitoring Tool CSM Ratings ((Rated 5 + Rated 4) / Total Clients in given period) across SQD0–SQD8 and per Section."""
    sqd_cols = [h for h in schema.headers if _SQD_HEADER_RE.search(h)]
    if not sqd_cols or not rows:
        return []

    dim_lines: list[str] = []
    overall_top2 = 0
    overall_valid = 0

    for col in sqd_cols:
        counts: Counter[int] = Counter()
        for r in rows:
            score = _parse_csm_likert_score(str(r.get(col, "")))
            if score is not None:
                counts[score] += 1
        total_valid = sum(counts.values())
        if total_valid == 0:
            continue
        top2 = counts[5] + counts[4]
        csm_pct = (top2 / total_valid) * 100.0
        adj = _csm_adjectival_rating(csm_pct)
        label = _format_sqd_column_label(col)
        ci_str = ""
        if total_valid < 30:
            lo_d, hi_d = wilson_score_ci(top2, total_valid)
            ci_str = f" [95% Wilson CI: {lo_d:.1f}%–{hi_d:.1f}%]"
        dim_lines.append(
            f"    - {label}: CSM Rating={csm_pct:.1f}% ({adj}) [{top2}/{total_valid} clients rated 5 or 4]{ci_str} | "
            f"(5 Strongly Agree={counts[5]}, 4 Agree={counts[4]}, 3 Neither={counts[3]}, "
            f"2 Disagree={counts[2]}, 1 Strongly Disagree={counts[1]}; Total Clients={total_valid})"
        )
        if "sqd0" not in col.lower():
            overall_top2 += top2
            overall_valid += total_valid

    if not dim_lines:
        return []

    out = [
        "  [SubCART Monitoring Tool CSM Rating Summary (Terminologies.docx — (Rated 5 + Rated 4) / Total Clients in Given Period)]:"
    ]
    if overall_valid > 0:
        overall_pct = (overall_top2 / overall_valid) * 100.0
        out.append(
            f"    * Overall Composite CSM Rating (SQD1–SQD8): {overall_pct:.1f}% ({_csm_adjectival_rating(overall_pct)}) "
            f"[{overall_top2}/{overall_valid} responses rated 5 or 4]"
        )
    out.extend(dim_lines)

    # Per-Section CSM Rating breakdown (supports SubCART Request Protocol: 'All personnel may request their respective section's CSM rating')
    section_col = next(
        (
            h
            for h in schema.headers
            if h not in sqd_cols
            and h not in schema.date_cols
            and h != schema.primary_name
            and _SECTION_HEADER_RE.search(h)
        ),
        None,
    )
    if section_col:
        sec_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in rows:
            s_val = sanitize_prompt_label(r.get(section_col, ""), 48)
            if is_non_empty_entry(s_val):
                sec_rows[s_val].append(r)
        if 1 <= len(sec_rows) <= 20:
            active_sqd_cols = [
                c for c in sqd_cols if "sqd0" not in c.lower()
            ] or sqd_cols
            scored_sections: list[tuple[float, int, str, str]] = []
            small_n_cis: list[str] = []
            for s_name, s_list in sec_rows.items():
                s_top2 = 0
                s_tot = 0
                for r in s_list:
                    for c in active_sqd_cols:
                        sc = _parse_csm_likert_score(str(r.get(c, "")))
                        if sc is not None:
                            s_tot += 1
                            if sc in (4, 5):
                                s_top2 += 1
                if s_tot > 0:
                    s_pct = (s_top2 / s_tot) * 100.0
                    scored_sections.append(
                        (
                            s_pct,
                            len(s_list),
                            s_name,
                            f"{s_name}: {s_pct:.1f}% ({_csm_adjectival_rating(s_pct)}, {s_top2}/{s_tot} rated 5 or 4 across {len(s_list)} clients)",
                        )
                    )
                    if s_tot < 30:
                        lo_s, hi_s = wilson_score_ci(s_top2, s_tot)
                        small_n_cis.append(f"{s_name}: 95% Wilson CI {lo_s:.1f}%–{hi_s:.1f}% (n={s_tot})")
            if scored_sections:
                scored_sections.sort(key=lambda item: (-item[0], -item[1], item[2]))
                out.append(
                    f"    * CSM Rating by {compact_header_label(section_col, 24)}: "
                    + " | ".join(item[3] for item in scored_sections[:12])
                )
                if small_n_cis:
                    out.append(
                        "    * Small-Sample Section 95% Wilson CIs (n<30): "
                        + " | ".join(small_n_cis[:12])
                    )
    return out


def _get_ml_adapters() -> SheetAnalyticsAdapters:
    return SheetAnalyticsAdapters(
        parse_date=parse_full_date,
        parse_float=_try_parse_float,
        norm_name=_normalize_client_name,
        norm_sex=_normalize_sex,
        non_empty=is_non_empty_entry,
        compact_label=compact_header_label,
        is_helper_col=_is_non_service_helper_column,
        is_summary_row=is_summary_total_row,
        find_name_cols=_find_name_columns,
        match_db=match_institutional_database,
        cat_hints=_CAT_COL_HINTS,
    )


def _build_compact_subset_profile(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    db_spec: InstitutionalDatabaseSpec | None = None,
    intent: SheetQueryIntent | None = None,
    enforce_k: bool = False,
) -> list[str]:
    """Produces a compact, high-signal profile for query-filtered subsets without re-running heavy ML engines."""
    if not rows:
        return []
    lines: list[str] = []
    lines.extend(
        _profile_date_rollups(
            rows, schema.primary_date, include_forecast=False, enforce_k=enforce_k
        )
    )
    has_person_name = has_person_identity_for_rows(rows, schema)
    total_unique = 0
    if has_person_name:
        uniq = _collect_scope_clients(rows, schema.primary_name, schema.headers)
        total_unique = len(uniq)
        if uniq:
            display_names = [v for v in uniq.values() if v] if not enforce_k else []
            sample = ", ".join(display_names[:10])
            suffix = f" (e.g., {sample})" if (display_names and len(display_names) <= 10) else ""
            lines.append(
                f"  Unique Clients: {format_k_safe_count(total_unique, enforce_k=enforce_k)} unique clients across "
                f"{format_k_safe_count(len(rows), enforce_k=enforce_k)} matching rows{suffix}"
            )
    if schema.sex_col:
        sex_counts = Counter(
            _normalize_sex(str(r.get(schema.sex_col, ""))) for r in rows
        )
        lines.append(
            "  Total Rows by Sex: "
            + ", ".join(
                (
                    f"{k}={format_k_safe_count(v, enforce_k=True)}"
                    if is_small_cell_suppressed(v, enforce_k=enforce_k)
                    else f"{k}={v} ({v / len(rows) * 100:.1f}%)"
                )
                for k, v in sorted(sex_counts.items())
            )
        )
    if intent and intent.wants_db_specific and db_spec is not None and not enforce_k:
        lines.extend(
            build_db_specific_analytics_lines(
                db_spec.db_number,
                rows,
                schema.headers,
                (schema.primary_name, schema.primary_date, schema.sex_col),
                _get_ml_adapters(),
            )
        )
    if intent and intent.query_terms:
        q_set = set(intent.query_terms)
        for col in schema.headers:
            if col in {"_Tab", schema.sex_col} or col in schema.date_cols or _is_formula_helper_column(col):
                continue
            if _col_matches_query_terms(col, q_set):
                col_line, is_empty = _profile_single_column(
                    col, rows, schema, total_unique, enforce_k=enforce_k
                )
                if not is_empty and col_line:
                    lines.append(col_line)
    return lines


def _profile_columns_for_intent(
    wb: dict[str, Any],
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    db_spec: InstitutionalDatabaseSpec | None,
    intent: SheetQueryIntent,
    scope_label: str,
    is_time_slice: bool = False,
) -> list[str]:
    """Selectively computes only the analytics modules and columns requested by `intent`."""
    if not rows:
        return []
    adapters = _get_ml_adapters()
    core_cols = (schema.primary_name, schema.primary_date, schema.admitted_col)
    names_redacted = bool(wb.get("_namesRedacted"))
    enforce_k = names_redacted
    is_tiny_wb = len(rows) <= 10 and not is_time_slice
    lines: list[str] = []

    if not is_time_slice and (intent.wants_terminology or intent.wants_full_summary):
        lines.extend(_build_institutional_database_match_lines(wb, schema))

    if is_time_slice:
        lines.extend(
            _profile_date_rollups(
                rows,
                schema.primary_date,
                include_forecast=intent.wants_forecast,
                enforce_k=enforce_k,
            )
        )
    elif intent.wants_forecast and not enforce_k:
        lines.extend(_build_forecast_only_lines(rows, schema.primary_date))

    if (intent.wants_db_specific or intent.wants_full_summary) and not enforce_k:
        lines.extend(
            build_db_specific_analytics_lines(
                db_spec.db_number if db_spec else None,
                rows,
                schema.headers,
                (schema.primary_name, schema.primary_date, schema.sex_col),
                adapters,
            )
        )
        lines.extend(_profile_csm_sqd_ratings(rows, schema))
        if db_spec is None or db_spec.db_number != 2:
            lines.extend(build_subcart_cc_lines(rows, schema.headers, adapters))

    if intent.wants_dossiers or intent.wants_full_summary or is_tiny_wb:
        lines.extend(_profile_admission_cohorts(rows, schema, enforce_k=enforce_k))

    if intent.wants_forecast and not enforce_k:
        lines.extend(
            build_graduation_and_bed_forecast_lines(
                rows, schema.headers, core_cols, adapters
            )
        )
        lines.extend(
            build_pharmacy_inventory_forecast_lines(
                rows, schema.headers, schema.primary_date, adapters
            )
        )

    total_unique_clients = 0
    if names_redacted:
        if has_person_identity_for_rows(rows, schema):
            total_unique_clients = len(
                _collect_scope_clients(rows, schema.primary_name, schema.headers)
            )
    elif intent.wants_dossiers or intent.wants_full_summary or intent.wants_anomalies or is_time_slice:
        total_unique_clients, client_lines = _profile_client_attendance(
            rows,
            schema,
            include_fuzzy=(intent.wants_anomalies or intent.wants_cross_wb),
        )
        lines.extend(client_lines)
    elif schema.primary_name or resolve_split_name_columns(schema.headers) is not None:
        total_unique_clients = len(
            _collect_scope_clients(rows, schema.primary_name, schema.headers)
        )

    if intent.wants_risk and not is_time_slice and not names_redacted:
        lines.extend(
            build_disengagement_risk_lines(
                rows,
                schema.headers,
                (schema.primary_name, schema.primary_date),
                adapters,
                db_number=db_spec.db_number if db_spec else None,
            )
        )

    if not is_time_slice and not names_redacted and (intent.wants_dossiers or intent.wants_full_summary):
        lines.extend(_build_client_dossiers(rows, schema))

    if not is_time_slice and not names_redacted and (intent.wants_rankings or intent.wants_full_summary):
        lines.extend(_build_executive_rankings(rows, schema))

    if not is_time_slice and not names_redacted and (
        intent.wants_anomalies
        or (db_spec is not None and db_spec.db_number == 2 and intent.wants_full_summary)
    ):
        lines.extend(
            build_anomaly_and_kmg_audit_lines(rows, schema.headers, core_cols, adapters)
        )

    if intent.wants_correlations and not is_time_slice and not names_redacted:
        lines.extend(
            build_multivariate_driver_and_cooccurrence_lines(
                rows,
                schema.headers,
                (schema.sex_col, schema.primary_name, schema.date_cols),
                adapters,
            )
        )

    # Column profiling: full non-helper columns on explicit summary or micro-tables; query-pruned otherwise
    if intent.wants_full_summary or is_tiny_wb:
        cols_to_profile = [
            col
            for col in schema.headers
            if col != "_Tab"
            and (is_tiny_wb or not _is_formula_helper_column(col))
        ]
    elif intent.query_terms:
        q_set = set(intent.query_terms)
        cols_to_profile = [
            col
            for col in schema.headers
            if col not in {"_Tab", schema.sex_col}
            and col not in schema.date_cols
            and not _is_formula_helper_column(col)
            and _col_matches_query_terms(col, q_set)
        ]
    else:
        cols_to_profile = []

    empty_cols: list[str] = []
    for col in cols_to_profile:
        col_line, is_empty = _profile_single_column(
            col, rows, schema, total_unique_clients, enforce_k=enforce_k
        )
        if is_empty and col_line:
            empty_cols.append(col_line)
        elif col_line:
            lines.append(col_line)

    if empty_cols and intent.wants_full_summary:
        lines.append(
            f"  Unfilled / Blank Columns ({len(empty_cols)}): "
            + ", ".join(empty_cols[:15])
        )

    if (
        schema.sex_col
        and not (intent.wants_chart and not intent.wants_full_summary)
        and (
            intent.wants_sex_crosstab
            or intent.wants_full_summary
            or is_tiny_wb
            or is_time_slice
        )
    ):
        lines.extend(
            _build_sex_crosstab_lines(
                rows, schema, scope_label=scope_label, enforce_k=enforce_k
            )
        )

    return lines


def _profile_all_columns(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    db_spec: InstitutionalDatabaseSpec | None = None,
    *,
    enforce_k: bool = False,
) -> list[str]:
    """Profiles 100% of active columns plus ML forecasts, occupancy/tranche rules, risk scores, anomalies, and statistical drivers."""
    if not rows:
        return []
    adapters = _get_ml_adapters()
    core_cols = (schema.primary_name, schema.primary_date, schema.admitted_col)

    lines = _profile_date_rollups(rows, schema.primary_date, enforce_k=enforce_k)
    if not enforce_k:
        lines.extend(
            build_db_specific_analytics_lines(
                db_spec.db_number if db_spec else None,
                rows,
                schema.headers,
                (schema.primary_name, schema.primary_date, schema.sex_col),
                adapters,
            )
        )
    lines.extend(_profile_admission_cohorts(rows, schema, enforce_k=enforce_k))
    if not enforce_k:
        lines.extend(
            build_graduation_and_bed_forecast_lines(
                rows, schema.headers, core_cols, adapters
            )
        )
        lines.extend(
            build_pharmacy_inventory_forecast_lines(
                rows, schema.headers, schema.primary_date, adapters
            )
        )
        total_unique_clients, client_lines = _profile_client_attendance(rows, schema)
        lines.extend(client_lines)
        lines.extend(
            build_disengagement_risk_lines(
                rows,
                schema.headers,
                (schema.primary_name, schema.primary_date),
                adapters,
                db_number=db_spec.db_number if db_spec else None,
            )
        )
        lines.extend(_build_client_dossiers(rows, schema))
        lines.extend(_build_executive_rankings(rows, schema))
        lines.extend(_profile_csm_sqd_ratings(rows, schema))
        if db_spec is None or db_spec.db_number != 2:
            lines.extend(build_subcart_cc_lines(rows, schema.headers, adapters))
        lines.extend(
            build_anomaly_and_kmg_audit_lines(rows, schema.headers, core_cols, adapters)
        )
        lines.extend(
            build_multivariate_driver_and_cooccurrence_lines(
                rows,
                schema.headers,
                (schema.sex_col, schema.primary_name, schema.date_cols),
                adapters,
            )
        )
    else:
        total_unique_clients = (
            len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
            if has_person_identity_for_rows(rows, schema)
            else 0
        )

    empty_cols: list[str] = []
    for col in schema.headers:
        if col == "_Tab":
            continue
        col_line, is_empty = _profile_single_column(
            col, rows, schema, total_unique_clients, enforce_k=enforce_k
        )
        if is_empty and col_line:
            empty_cols.append(col_line)
        elif col_line:
            lines.append(col_line)

    if empty_cols:
        lines.append(
            f"  Unfilled / Blank Columns ({len(empty_cols)}): "
            + ", ".join(empty_cols[:15])
        )
    return lines


_CROSS_WB_SUMMARY_CACHE: dict[tuple[Any, ...], tuple[str, ...]] = {}


def _build_cross_workbook_client_summary(
    safe_workbooks: list[dict[str, Any]],
    *,
    role: str = "",
) -> list[str]:
    """Deduplicates client names across connected workbooks, resolves fuzzy duplicates, and audits Care Continuum reconciliation."""
    if not safe_workbooks:
        return []
    norm_role = (role or "").strip().lower()
    sig = (
        norm_role,
        tuple(
            (
                wb.get("spreadsheetId", ""),
                wb.get("workbookTitle", ""),
                wb.get("mentionKey", ""),
                wb.get("lastSyncedAt", ""),
                wb.get("accessScope", ""),
                bool(wb.get("_namesRedacted")),
                bool(wb.get("_namesOnly")),
                tuple(wb.get("tabNames") or ()),
                tuple(wb.get("headers") or ()),
                _compute_rows_content_digest(
                    list(wb.get("rows") or []),
                    tuple(wb.get("headers") or ()),
                ),
            )
            for wb in safe_workbooks
        ),
    )
    with _BASE_WORKBOOK_PROFILE_LOCK:
        cached = _CROSS_WB_SUMMARY_CACHE.get(sig)
    if cached is not None:
        return list(cached)

    # Never synthesize cross-workbook named rosters/footprints when any workbook has Names redacted
    if any(bool(wb.get("_namesRedacted")) for wb in safe_workbooks):
        return []

    clean_workbooks: list[dict[str, Any]] = []
    partitioned_wbs: list[tuple[str, WorkbookSchema, list[dict[str, str]]]] = []
    for wb in safe_workbooks:
        title = sanitize_prompt_label(wb.get("workbookTitle", "Untitled"), 64) or "Untitled"
        schema, active_rows, _sum_cnt, _tpl_cnt = partition_active_workbook_rows(wb)
        clean_workbooks.append({**wb, "rows": active_rows})
        partitioned_wbs.append((title, schema, active_rows))

    continuum_lines = [
        *build_continuum_funnel_and_reconciliation_lines(
            clean_workbooks, _get_ml_adapters()
        ),
        *build_worksheet_relational_graph_lines(
            clean_workbooks, _get_ml_adapters()
        ),
    ]
    if len(safe_workbooks) <= 1:
        res = (
            ["\n=== INSTITUTIONAL PIPELINE & TURNAROUND ANALYTICS ===", *continuum_lines]
            if continuum_lines
            else []
        )
        with _BASE_WORKBOOK_PROFILE_LOCK:
            if len(_CROSS_WB_SUMMARY_CACHE) >= 32:
                _CROSS_WB_SUMMARY_CACHE.clear()
            _CROSS_WB_SUMMARY_CACHE[sig] = tuple(res)
        return res

    global_clients: dict[str, ClientFootprint] = {}
    for title, schema, active_rows in partitioned_wbs:
        if not schema.primary_name and resolve_split_name_columns(schema.headers) is None:
            continue
        for r in active_rows:
            raw_n = schema.extract_person_name(r, 64)
            if not is_non_empty_entry(raw_n):
                continue
            norm_n = _normalize_client_name(raw_n)
            fp = global_clients.get(norm_n)
            if fp is None:
                fp = ClientFootprint(display_name=raw_n)
                global_clients[norm_n] = fp
            fp.total_rows += 1
            fp.workbooks[title] += 1

    if not global_clients and not continuum_lines:
        return []

    multi_wb = sorted(
        (fp for fp in global_clients.values() if len(fp.workbooks) > 1),
        key=lambda fp: (-len(fp.workbooks), -fp.total_rows),
    )
    lines = [
        f"\n=== CROSS-WORKBOOK GLOBAL CLIENT DEDUPLICATION & PIPELINE RECONCILIATION ({len(safe_workbooks)} Workbooks) ===",
        f"  Global Unique Clients Across All Connected Workbooks in Scope: {len(global_clients)}",
    ]
    if multi_wb:
        overlap_str = "; ".join(
            f"{fp.display_name} ("
            + ", ".join(f"{w}: {c} rows" for w, c in fp.workbooks.items())
            + ")"
            for fp in multi_wb[:20]
        )
        lines.append(
            f"  Clients Appearing in Multiple Workbooks ({len(multi_wb)}): {overlap_str}"
        )
    lines.extend(continuum_lines)
    with _BASE_WORKBOOK_PROFILE_LOCK:
        if len(_CROSS_WB_SUMMARY_CACHE) >= 32:
            _CROSS_WB_SUMMARY_CACHE.clear()
        _CROSS_WB_SUMMARY_CACHE[sig] = tuple(lines)
    return lines


def build_chart_candidates_context(
    safe_workbooks: list[dict[str, Any]],
    query: str,
    fallback_query: str = "",
    *,
    fallback_queries: Sequence[str] = (),
    prepared: list[PreparedWorkbook] | None = None,
) -> list[str]:
    """Builds pre-verified JSON data and KPI arrays (KPIs, Monthly, Services x Sex, Categories, Multi-Tab) for ```chart blocks."""
    if not safe_workbooks:
        return []
    wb = safe_workbooks[0]
    if prepared:
        schema = prepared[0].schema
        headers = list(schema.headers)
        rows = list(prepared[0].active_rows)
    else:
        headers = wb.get("headers", [])
        schema = WorkbookSchema.from_headers(headers)
        rows = [
            r
            for r in wb.get("rows", [])
            if not is_summary_total_row(r, schema.headers)
            and not is_unencoded_template_row(r, schema)
        ]
    if not rows:
        return []

    tf = extract_query_time_filter(
        query, fallback_query=fallback_query, fallback_queries=fallback_queries
    )
    if tf.is_active and schema.date_cols:
        rows, scope_label = _filter_rows_by_time(rows, schema.date_cols, tf)
    else:
        scope_label = f"All Active Rows ({len(rows)})"
    if not rows:
        return []

    enforce_k = bool(wb.get("_namesRedacted"))
    safe_wb_title = sanitize_prompt_label(wb.get("workbookTitle", "Sheet"), 64) or "Sheet"
    if is_small_cell_suppressed(len(rows), enforce_k=enforce_k):
        return [
            "\n[K-ANONYMITY PRIVACY GUARD]:",
            f"  Scope: {safe_wb_title} — Fewer than {K_ANONYMITY_THRESHOLD} matching rows "
            f"({format_k_safe_count(len(rows), enforce_k=True)}); subgroup chart data is suppressed for RA 10173 privacy.",
        ]

    kpis: list[dict[str, str]] = [
        {"label": "Active Rows", "value": format_k_safe_count(len(rows), enforce_k=enforce_k)},
    ]
    if has_person_identity_for_rows(rows, schema):
        uniq = len(_collect_scope_clients(rows, schema.primary_name, schema.headers))
        kpis.append({"label": "Unique Clients", "value": format_k_safe_count(uniq, enforce_k=enforce_k)})
    if schema.sex_col:
        sex_c = Counter(_normalize_sex(str(r.get(schema.sex_col, ""))) for r in rows)
        for s_name in ("Male", "Female"):
            if s_name in sex_c:
                kpis.append({"label": s_name, "value": format_k_safe_count(sex_c[s_name], enforce_k=enforce_k)})

    out = [
        "\n[PYTHON PRE-VERIFIED CHART DATA CANDIDATES (USE THESE EXACT NUMBERS IN YOUR ```chart JSON)]:",
        f"  Scope: {safe_wb_title} — {scope_label}",
        f"  Verified KPIs JSON: {json.dumps(kpis[:4], ensure_ascii=False)}",
    ]

    if schema.sex_col:
        metric_cols = [
            h
            for h in schema.headers
            if h != schema.sex_col
            and not _is_non_service_helper_column(h)
        ]
        sex_service_series: list[dict[str, Any]] = []
        for col in metric_cols:
            m_cnt = sum(
                1
                for r in rows
                if _normalize_sex(str(r.get(schema.sex_col, ""))) == "Male"
                and is_non_empty_entry(str(r.get(col, "")))
            )
            f_cnt = sum(
                1
                for r in rows
                if _normalize_sex(str(r.get(schema.sex_col, ""))) == "Female"
                and is_non_empty_entry(str(r.get(col, "")))
            )
            tot_cnt = m_cnt + f_cnt
            if tot_cnt > 0:
                if enforce_k and (
                    is_small_cell_suppressed(tot_cnt, enforce_k=True)
                    or is_small_cell_suppressed(m_cnt, enforce_k=True)
                    or is_small_cell_suppressed(f_cnt, enforce_k=True)
                ):
                    continue
                sex_service_series.append(
                    {
                        "label": compact_header_label(col, 28),
                        "Male": m_cnt,
                        "Female": f_cnt,
                        "Total": tot_cnt,
                    }
                )
        if sex_service_series:
            out.append(
                f"  Verified Services by Sex Series JSON: {json.dumps(sex_service_series[:10], ensure_ascii=False)}"
            )

    emitted_cats = 0
    for col in schema.headers:
        if col in {"_Tab", schema.sex_col, schema.primary_name} or not any(
            k in col.lower() for k in _CAT_COL_HINTS
        ):
            continue
        c_freq = Counter(
            val
            for r in rows
            for val in (sanitize_prompt_label(r.get(col, ""), 40),)
            if is_non_empty_entry(val)
        )
        if 1 <= len(c_freq) <= 12:
            cat_data = [
                {"label": k, "value": v}
                for k, v in sorted(c_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
                if not is_small_cell_suppressed(v, enforce_k=enforce_k)
            ]
            if not cat_data:
                continue
            out.append(
                f"  Verified '{compact_header_label(col, 24)}' Category JSON: {json.dumps(cat_data, ensure_ascii=False)}"
            )
            emitted_cats += 1
            if emitted_cats >= 3:
                break

    tab_counts = Counter(
        sanitize_prompt_label(r.get("_Tab", ""), 48) or "Primary Tab" for r in rows
    )
    if len(tab_counts) > 1:
        tab_data = [
            {"label": k, "value": v}
            for k, v in tab_counts.items()
            if not is_small_cell_suppressed(v, enforce_k=enforce_k)
        ]
        if tab_data:
            out.append(
                f"  Verified Multi-Tab Series JSON: {json.dumps(tab_data[:12], ensure_ascii=False)}"
            )

    if schema.primary_date:
        ym_c = Counter(
            f"{yr}-{mo:02d}"
            for r in rows
            for yr, mo in (parse_year_month(str(r.get(schema.primary_date, ""))),)
            if yr and mo
        )
        if 1 < len(ym_c) <= 12:
            ym_data = [
                {"label": k, "value": v}
                for k, v in sorted(ym_c.items())
                if not is_small_cell_suppressed(v, enforce_k=enforce_k)
            ]
            if ym_data:
                out.append(
                    f"  Verified Monthly Series JSON: {json.dumps(ym_data, ensure_ascii=False)}"
                )
        if not (enforce_k and any(is_small_cell_suppressed(v, enforce_k=True) for v in ym_c.values())):
            forecast_pts = build_forecast_chart_series(ym_c)
            if forecast_pts:
                out.append(
                    f"  Verified Monthly Holt Forecast Series JSON: {json.dumps(forecast_pts, ensure_ascii=False)}"
                )
    return out


_CHAT_STATIC_PROFILE_CACHE: dict[tuple[Any, ...], tuple[str, ...]] = {}


def _compute_rows_content_digest(
    rows: list[dict[str, str]],
    headers: tuple[str, ...],
) -> int:
    """Computes a full-table content digest across all active rows so any cell edit invalidates memoized profiles."""
    acc = len(rows)
    for idx, r in enumerate(rows):
        row_sig = tuple(str(r.get(h, "")) for h in headers)
        acc = hash((acc, idx, row_sig))
    return acc


def compute_rows_content_digest(
    rows: list[dict[str, str]],
    headers: tuple[str, ...],
) -> int:
    """Public helper for precomputing a workbook's full content digest once per sync."""
    return _compute_rows_content_digest(rows, headers)


def _get_cached_chat_static_workbook_lines(
    wb: dict[str, Any],
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    role: str = "",
    *,
    content_digest: int | None = None,
) -> tuple[str, ...]:
    """Memoizes the ultra-lean query-independent workbook digest for Gemini implicit prefix caching."""
    norm_role = (role or "").strip().lower()
    digest = (
        content_digest
        if type(content_digest) is int
        else _compute_rows_content_digest(rows, schema.headers)
    )
    cache_key = (
        norm_role,
        wb.get("spreadsheetId", ""),
        wb.get("workbookTitle", ""),
        wb.get("mentionKey", ""),
        wb.get("lastSyncedAt", ""),
        wb.get("accessScope", ""),
        bool(wb.get("_namesRedacted")),
        bool(wb.get("_namesOnly")),
        tuple(wb.get("tabNames") or ()),
        len(rows),
        schema.headers,
        digest,
    )
    with _BASE_WORKBOOK_PROFILE_LOCK:
        cached = _CHAT_STATIC_PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    lines: list[str] = []
    enforce_k = bool(wb.get("_namesRedacted"))
    if enforce_k:
        lines.append(
            f"  [K-ANONYMITY PRIVACY GUARD]: Subgroup counts between 1 and {K_ANONYMITY_THRESHOLD - 1} are suppressed "
            f"as '< {K_ANONYMITY_THRESHOLD} (suppressed)' for RA 10173 privacy. Never deduce suppressed cells by subtraction."
        )
    tab_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        tab_rows[sanitize_prompt_label(r.get("_Tab", ""), 48) or "Primary Tab"].append(r)
    has_person_name = has_person_identity_for_rows(rows, schema)
    if len(tab_rows) > 1:
        tab_summaries = [
            f"{t_name}: {format_k_safe_count(len(t_list), enforce_k=enforce_k)} rows"
            + (
                f" ({format_k_safe_count(len(_collect_scope_clients(t_list, schema.primary_name, schema.headers)), enforce_k=enforce_k)} unique clients)"
                if has_person_name
                else ""
            )
            for t_name, t_list in tab_rows.items()
        ]
        lines.append("  Per-Tab Breakdown: " + " | ".join(tab_summaries))

    lines.extend(
        _profile_date_rollups(
            rows, schema.primary_date, include_forecast=False, enforce_k=enforce_k
        )
    )
    if has_person_name:
        uniq = _collect_scope_clients(rows, schema.primary_name, schema.headers)
        if uniq:
            short_n = (
                "Anonymized Roster"
                if wb.get("_namesRedacted")
                else compact_header_label(schema.primary_name or "Full Name", 32)
            )
            lines.append(
                f"  Unique Clients in '{short_n}': "
                f"{format_k_safe_count(len(uniq), enforce_k=enforce_k)} unique clients across "
                f"{format_k_safe_count(len(rows), enforce_k=enforce_k)} rows"
            )

    if schema.sex_col:
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in rows:
            groups[_normalize_sex(str(r.get(schema.sex_col, "")))].append(r)
        order = [g for g in ("Male", "Female") if g in groups] + [
            g for g in sorted(groups) if g not in ("Male", "Female")
        ]
        lines.append(
            "  Total Rows by Sex: "
            + ", ".join(
                (
                    f"{g}={format_k_safe_count(len(groups[g]), enforce_k=True)}"
                    if is_small_cell_suppressed(len(groups[g]), enforce_k=enforce_k)
                    else f"{g}={len(groups[g])} ({len(groups[g]) / len(rows) * 100:.1f}%)"
                )
                for g in order
            )
        )
        if has_person_name:
            uniq_by_sex = [
                f"{g}={format_k_safe_count(len({pid for r in groups[g] if (pid := schema.extract_person_identity_key(r))}), enforce_k=enforce_k)}"
                for g in order
            ]
            lines.append("  Unique Clients by Sex: " + ", ".join(uniq_by_sex))

    clean_cols = [
        compact_header_label(h, 32)
        for h in schema.headers
        if h != "_Tab" and "(helper_" not in h.lower()
    ]
    if clean_cols:
        lines.append(f"  Schema Columns ({len(clean_cols)}): " + ", ".join(clean_cols[:24]))

    result = tuple(lines)
    with _BASE_WORKBOOK_PROFILE_LOCK:
        if len(_CHAT_STATIC_PROFILE_CACHE) >= 64:
            _CHAT_STATIC_PROFILE_CACHE.clear()
        _CHAT_STATIC_PROFILE_CACHE[cache_key] = result
    return result


def _get_cached_base_workbook_lines(
    wb: dict[str, Any],
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    role: str = "",
) -> tuple[str, ...]:
    """Thread-safely memoizes the base workbook profile by role, sync timestamp, and full content digest."""
    norm_role = (role or "").strip().lower()
    cache_key = (
        norm_role,
        wb.get("spreadsheetId", ""),
        wb.get("workbookTitle", ""),
        wb.get("mentionKey", ""),
        wb.get("lastSyncedAt", ""),
        wb.get("accessScope", ""),
        bool(wb.get("_namesRedacted")),
        bool(wb.get("_namesOnly")),
        tuple(wb.get("tabNames") or ()),
        len(rows),
        schema.headers,
        _compute_rows_content_digest(rows, schema.headers),
    )
    with _BASE_WORKBOOK_PROFILE_LOCK:
        cached = _BASE_WORKBOOK_PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    base_lines: list[str] = []
    enforce_k = bool(wb.get("_namesRedacted"))
    if enforce_k:
        base_lines.append(
            f"  [K-ANONYMITY PRIVACY GUARD]: Subgroup counts between 1 and {K_ANONYMITY_THRESHOLD - 1} are suppressed "
            f"as '< {K_ANONYMITY_THRESHOLD} (suppressed)' for RA 10173 privacy. Never deduce suppressed cells by subtraction."
        )
    tab_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        tab_rows[sanitize_prompt_label(r.get("_Tab", ""), 48) or "Primary Tab"].append(r)
    if len(tab_rows) > 1:
        has_person_name = has_person_identity_for_rows(rows, schema)
        tab_summaries = [
            f"{t_name}: {format_k_safe_count(len(t_list), enforce_k=enforce_k)} rows"
            + (
                f" ({format_k_safe_count(len(_collect_scope_clients(t_list, schema.primary_name, schema.headers)), enforce_k=enforce_k)} unique clients)"
                if has_person_name
                else ""
            )
            for t_name, t_list in tab_rows.items()
        ]
        base_lines.append("  Per-Tab Breakdown: " + " | ".join(tab_summaries))
        base_lines.extend(
            _build_tab_crosstab_lines(tab_rows, schema, enforce_k=enforce_k)
        )

    base_lines.append(
        f"\n  [Overall All-Rows Profile ({format_k_safe_count(len(rows), enforce_k=enforce_k)} rows)]:"
    )
    spec = match_institutional_database(
        workbook_title=str(wb.get("workbookTitle", "")),
        mention_key=str(wb.get("mentionKey", "")),
        headers=schema.headers,
        tab_names=wb.get("tabNames", ()),
    )
    base_lines.extend(
        _profile_all_columns(rows, schema, db_spec=spec, enforce_k=enforce_k)
    )

    if schema.sex_col:
        base_lines.extend(
            _build_sex_crosstab_lines(
                rows,
                schema,
                scope_label=f"All Dates ({format_k_safe_count(len(rows), enforce_k=enforce_k)} rows)",
                enforce_k=enforce_k,
            )
        )

    result = tuple(base_lines)
    with _BASE_WORKBOOK_PROFILE_LOCK:
        if len(_BASE_WORKBOOK_PROFILE_CACHE) >= 64:
            _BASE_WORKBOOK_PROFILE_CACHE.clear()
        _BASE_WORKBOOK_PROFILE_CACHE[cache_key] = result
    return result


_YEAR_COMPARE_INTENT_RE = re.compile(
    r"\b(?:by\s+year|per\s+year|each\s+year|yearly|annual|annually|year\s+over\s+year|yoy|compare|comparison|trend)\b",
    re.IGNORECASE,
)


def _build_compact_workbook_summary_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    db_spec: InstitutionalDatabaseSpec | None = None,
    *,
    enforce_k: bool = False,
) -> list[str]:
    """Produces a compact multi-workbook summary (dates, unique clients, sex split, occupancy/PCSU, and CSM/SQD) to stay well within Free-Tier token budgets."""
    if not rows:
        return []
    adapters = _get_ml_adapters()
    lines = _profile_date_rollups(rows, schema.primary_date, enforce_k=enforce_k)
    if not enforce_k:
        lines.extend(
            build_db_specific_analytics_lines(
                db_spec.db_number if db_spec else None,
                rows,
                schema.headers,
                (schema.primary_name, schema.primary_date, schema.sex_col),
                adapters,
            )
        )
    if has_person_identity_for_rows(rows, schema):
        uniq_clients = _collect_scope_clients(rows, schema.primary_name, schema.headers)
        if uniq_clients:
            label = (
                "Anonymized Roster"
                if not schema.primary_name and resolve_split_name_columns(schema.headers) is None
                else compact_header_label(schema.primary_name or "Full Name", 32)
            )
            lines.append(
                f"  Unique Clients in '{label}': {format_k_safe_count(len(uniq_clients), enforce_k=enforce_k)} "
                f"unique clients across {format_k_safe_count(len(rows), enforce_k=enforce_k)} rows"
            )
    if schema.sex_col:
        sex_counts = Counter(
            _normalize_sex(str(r.get(schema.sex_col, ""))) for r in rows
        )
        lines.append(
            "  Total Rows by Sex: "
            + ", ".join(
                (
                    f"{k}={format_k_safe_count(v, enforce_k=True)}"
                    if is_small_cell_suppressed(v, enforce_k=enforce_k)
                    else f"{k}={v} ({v / len(rows) * 100:.1f}%)"
                )
                for k, v in sorted(sex_counts.items())
            )
        )
    if not enforce_k:
        lines.extend(_profile_csm_sqd_ratings(rows, schema))
    return lines


@dataclass(frozen=True, slots=True)
class PreparedWorkbook:
    """Immutable pre-partitioned RBAC-filtered workbook for single-pass analytics and table rendering."""

    workbook: dict[str, Any]
    schema: WorkbookSchema
    active_rows: list[dict[str, str]]
    excluded_summary_count: int
    excluded_template_count: int
    content_digest: int | None = None


def partition_active_workbook_rows(
    wb: dict[str, Any],
) -> tuple[WorkbookSchema, list[dict[str, str]], int, int]:
    """Splits a workbook into schema, active data rows, excluded summary count, and excluded template count."""
    raw_rows: list[dict[str, str]] = list(wb.get("rows") or [])
    headers: list[str] = list(wb.get("headers") or [])
    schema = WorkbookSchema.from_headers(headers)

    non_summary_rows = [
        r for r in raw_rows if not is_summary_total_row(r, schema.headers)
    ]
    excluded_summary_count = len(raw_rows) - len(non_summary_rows)
    active_rows = [
        r for r in non_summary_rows if not is_unencoded_template_row(r, schema)
    ]
    excluded_template_count = len(non_summary_rows) - len(active_rows)
    return schema, active_rows, excluded_summary_count, excluded_template_count


def prepare_workbooks(
    safe_workbooks: Sequence[dict[str, Any]],
) -> list[PreparedWorkbook]:
    """Partitions each permitted workbook once for shared analytics and table rendering."""
    prepared: list[PreparedWorkbook] = []
    for wb in safe_workbooks:
        schema, active_rows, excl_summary, excl_template = (
            partition_active_workbook_rows(wb)
        )
        prepared.append(
            PreparedWorkbook(
                workbook=wb,
                schema=schema,
                active_rows=active_rows,
                excluded_summary_count=excl_summary,
                excluded_template_count=excl_template,
            )
        )
    return prepared


def _format_exclusion_suffix(
    excluded_summary_count: int,
    excluded_template_count: int,
) -> str:
    """Formats a parenthetical exclusion note for summary and unencoded template rows."""
    notes: list[str] = []
    if excluded_summary_count:
        notes.append(
            f"{excluded_summary_count} summary/total row(s) excluded from sums"
        )
    if excluded_template_count:
        notes.append(
            f"{excluded_template_count} unencoded template/formula row(s) excluded from sums"
        )
    return f" ({'; '.join(notes)})" if notes else ""


def build_static_workbook_analytics_prefix(
    safe_workbooks: list[dict[str, Any]],
    *,
    role: str = "",
    prepared: Sequence[PreparedWorkbook] | None = None,
    chat_mode: bool = False,
) -> list[str]:
    """Builds the query-independent Python analytics prefix for Gemini implicit caching."""
    if not safe_workbooks:
        return []

    items = (
        list(prepared)
        if prepared is not None
        else prepare_workbooks(safe_workbooks)
    )
    multi_compact = len(safe_workbooks) >= 3
    lines: list[str] = [
        "\n[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS (COMPUTED ACROSS 100% OF PERMITTED ROWS & COLUMNS)]:",
        (
            "CRITICAL RULE: Python has already scanned 100% of permitted rows and columns. "
            "ALWAYS use these exact Python-computed numbers (and any [QUERY-FILTERED PYTHON ANALYTICS] below) "
            "for counts, totals, percentages, medians, deltas, rankings, stay durations, cohorts, "
            "filters, or charts. NEVER count or sum manually from the row table."
        ),
    ]
    if not chat_mode:
        lines.extend(_build_cross_workbook_client_summary(safe_workbooks, role=role))

    for item in items:
        wb = item.workbook
        title = sanitize_prompt_label(wb.get("workbookTitle", "Untitled")) or "Untitled"
        mention = sanitize_prompt_label(wb.get("mentionKey", "Sheet")) or "Sheet"
        exclusion_suffix = _format_exclusion_suffix(
            item.excluded_summary_count, item.excluded_template_count
        )
        enforce_k_wb = bool(wb.get("_namesRedacted"))
        lines.append(
            f"\n=== PYTHON FULL-SHEET REPORT: {title} (@{mention}) — "
            f"{format_k_safe_count(len(item.active_rows), enforce_k=enforce_k_wb)} Active Data Rows{exclusion_suffix}, "
            f"{len(item.schema.headers)} Columns ==="
        )
        if chat_mode:
            lines.extend(_build_compact_institutional_db_header(wb, item.schema))
            if not item.active_rows:
                continue
            lines.extend(
                _get_cached_chat_static_workbook_lines(
                    wb,
                    item.active_rows,
                    item.schema,
                    role=role,
                    content_digest=item.content_digest,
                )
            )
            continue

        lines.extend(_build_institutional_database_match_lines(wb, item.schema))
        if not item.active_rows:
            continue
        spec = match_institutional_database(
            workbook_title=str(wb.get("workbookTitle", "")),
            mention_key=str(wb.get("mentionKey", "")),
            headers=item.schema.headers,
            tab_names=wb.get("tabNames", ()),
        )
        if multi_compact:
            lines.extend(
                _build_compact_workbook_summary_lines(
                    item.active_rows, item.schema, db_spec=spec, enforce_k=enforce_k_wb
                )
            )
        else:
            lines.extend(
                _get_cached_base_workbook_lines(
                    wb, item.active_rows, item.schema, role=role
                )
            )

    return lines


def _collect_workbook_time_filters(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    query_time_filter: TimeFilter,
    explicit_years: list[str],
    *,
    wants_yearly_split: bool,
    multi_compact: bool,
) -> list[TimeFilter]:
    """Resolves query-requested time filters (exact date, quarter, month range, or multi-year split)."""
    time_filters: list[TimeFilter] = []
    if query_time_filter.is_active:
        time_filters.append(query_time_filter)
    if len(explicit_years) > 1:
        for year_val in explicit_years[:3]:
            time_filters.append(TimeFilter(year=year_val))
    elif (
        not multi_compact
        and wants_yearly_split
        and not query_time_filter.is_active
        and schema.primary_date
    ):
        detected_years = sorted(
            {
                yr
                for r in rows
                for yr in (
                    parse_year_month(str(r.get(schema.primary_date, "")))[0],
                )
                if yr is not None
            }
        )
        if len(detected_years) > 1:
            time_filters.extend(TimeFilter(year=y) for y in detected_years[-3:])
    return time_filters


def _build_zero_row_date_recovery_lines(
    rows: list[dict[str, str]],
    schema: WorkbookSchema,
    *,
    wb_title: str,
    time_filter: TimeFilter,
    enforce_k: bool = False,
) -> list[str]:
    """Emits actual encoded date coverage and closest populated month when a time filter matches 0 rows."""
    earliest: date | None = None
    latest: date | None = None
    ym_counts: Counter[str] = Counter()
    for row in rows:
        row_dates: list[date] = []
        for col in schema.date_cols[:4]:
            parsed = parse_full_date(str(row.get(col, "")))
            if parsed is not None and 2000 <= parsed.year <= 2100:
                row_dates.append(parsed)
        if not row_dates:
            continue
        chosen = max(row_dates)
        if earliest is None or chosen < earliest:
            earliest = chosen
        if latest is None or chosen > latest:
            latest = chosen
        ym_counts[f"{chosen.year:04d}-{chosen.month:02d}"] += 1
    if earliest is None or latest is None or not ym_counts:
        return []
    latest_ym = max(ym_counts)
    latest_cnt = format_k_safe_count(ym_counts[latest_ym], enforce_k=enforce_k)
    safe_title = sanitize_prompt_label(wb_title, 48) or "Workbook"
    return [
        "    [Zero-Row Date Recovery Hint]:",
        f"      - 0 active rows matched `{time_filter.format_label()}` in `{safe_title}`.",
        f"      - Actual encoded date coverage in `{safe_title}`: {earliest.isoformat()} to {latest.isoformat()} "
        f"(most recent populated month: {latest_ym} with {latest_cnt} rows).",
        "      - State clearly that 0 rows exist for the requested period and offer the closest populated period above.",
    ]


def _build_vague_modifier_default_lines(
    item: PreparedWorkbook,
    *,
    query: str,
    query_time_filter: TimeFilter,
    enforce_k: bool = False,
) -> list[str]:
    """Applies smart sensible defaults (#2) for vague 'recent/latest', 'top/most', and 'busy/slow/spike' queries."""
    if item.workbook.get("_namesOnly") or not item.active_rows:
        return []
    rows = item.active_rows
    schema = item.schema
    wb_title = sanitize_prompt_label(str(item.workbook.get("workbookTitle", "Workbook")), 48) or "Workbook"
    out: list[str] = []

    # 1. Vague recency default ("recent", "latest", "new admissions", "bago") when no explicit TimeFilter was given
    if (
        not query_time_filter.is_active
        and schema.date_cols
        and detect_vague_recency_intent(query)
    ):
        today = get_manila_today()
        last_7_tf = TimeFilter(date_start=today - timedelta(days=6), date_end=today)
        recent_rows, _ = _filter_rows_by_time(rows, schema.date_cols, last_7_tf)
        assumed_label = ""
        assumed_rows: list[dict[str, str]] = []
        if recent_rows and not is_filtered_count_suppressed(len(recent_rows), enforce_k=enforce_k):
            assumed_label = f"Last 7 Days ({last_7_tf.date_start.isoformat()} to {today.isoformat()})"
            assumed_rows = recent_rows
        else:
            ym_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in rows:
                parsed_dates = [
                    d
                    for col in schema.date_cols[:4]
                    if (d := parse_full_date(str(row.get(col, "")))) is not None
                    and 2000 <= d.year <= 2100
                ]
                if parsed_dates:
                    chosen = max(parsed_dates)
                    ym_buckets[f"{chosen.year:04d}-{chosen.month:02d}"].append(row)
            if ym_buckets:
                latest_ym = max(ym_buckets)
                assumed_label = f"Most Recent Populated Month ({latest_ym})"
                assumed_rows = ym_buckets[latest_ym]
        if assumed_label and assumed_rows:
            cnt_lbl = format_k_safe_count(len(assumed_rows), enforce_k=enforce_k)
            uniq_note = ""
            if has_person_identity_for_rows(assumed_rows, schema):
                uniq_n = len(
                    _collect_scope_clients(assumed_rows, schema.primary_name, schema.headers)
                )
                uniq_note = f"; {format_k_safe_count(uniq_n, enforce_k=enforce_k)} unique individuals"
            out.extend(
                [
                    "\n  [Smart Default Applied — Assumed Recent Period]:",
                    f"    - User asked for recent/latest/new records in `{wb_title}` without specifying exact dates.",
                    f"    - Assumed period: **{assumed_label}** → {cnt_lbl} active rows{uniq_note}.",
                    "    - State the assumed period transparently and mention they can say 'last 30 days', a specific month, or 'all time' to adjust.",
                ]
            )

    # 2. Vague ranking default ("top", "most common", "highest", "pinakamarami")
    if detect_vague_ranking_intent(query):
        rank_lines: list[str] = []
        preferred_cat_cols = [
            col
            for col in schema.headers
            if col != "_Tab"
            and col not in schema.name_cols
            and col not in schema.date_cols
            and col != schema.sex_col
            and not _is_formula_helper_column(col)
            and not any(h in col.lower() for h in _NAME_COL_HINTS)
            and any(h in col.lower() for h in _CAT_COL_HINTS)
        ]
        for col in preferred_cat_cols[:3]:
            counts: Counter[str] = Counter()
            for r in rows:
                v = sanitize_prompt_label(r.get(col, ""), 48)
                if is_non_empty_entry(v):
                    counts[v] += 1
            if not (2 <= len(counts) <= 100):
                continue
            top_items = [
                f"{val} ({format_k_safe_count(cnt, enforce_k=enforce_k)})"
                for val, cnt in counts.most_common(5)
                if not (enforce_k and is_small_cell_suppressed(cnt, enforce_k=True))
            ]
            if top_items:
                rank_lines.append(
                    f"    - Top {compact_header_label(col, 28)}: " + ", ".join(top_items)
                )
        if rank_lines:
            out.append("\n  [Smart Default Ranking (Top Categories)]:")
            out.extend(rank_lines)

    # 3. Vague volume/pace benchmark ("busy", "slow", "spike", "drop", "volume")
    if schema.date_cols and detect_vague_pace_intent(query):
        ym_counts: Counter[str] = Counter()
        for row in rows:
            parsed_dates = [
                d
                for col in schema.date_cols[:4]
                if (d := parse_full_date(str(row.get(col, "")))) is not None
                and 2000 <= d.year <= 2100
            ]
            if parsed_dates:
                chosen = max(parsed_dates)
                ym_counts[f"{chosen.year:04d}-{chosen.month:02d}"] += 1
        if len(ym_counts) >= 2:
            sorted_yms = sorted(ym_counts)
            latest_ym = sorted_yms[-1]
            prev_ym = sorted_yms[-2]
            latest_n = ym_counts[latest_ym]
            prev_n = ym_counts[prev_ym]
            avg_n = sum(ym_counts.values()) / len(ym_counts)
            latest_lbl = format_k_safe_count(latest_n, enforce_k=enforce_k)
            prev_lbl = format_k_safe_count(prev_n, enforce_k=enforce_k)
            avg_lbl = f"{avg_n:.1f}" if (not enforce_k or avg_n >= K_ANONYMITY_THRESHOLD) else f"< {K_ANONYMITY_THRESHOLD}"
            delta_note = ""
            if (not enforce_k or (latest_n >= K_ANONYMITY_THRESHOLD and prev_n >= K_ANONYMITY_THRESHOLD)) and prev_n > 0:
                pct = ((latest_n - prev_n) / prev_n) * 100.0
                sign = "+" if pct >= 0 else ""
                delta_note = f"; MoM change: {sign}{pct:.1f}%"
            out.extend(
                [
                    "\n  [Smart Default Pace Benchmark (Busy vs. Quiet Context)]:",
                    f"    - `{wb_title}` latest populated month `{latest_ym}`: {latest_lbl} rows vs prior month `{prev_ym}`: {prev_lbl} rows "
                    f"(historical average: {avg_lbl} rows/month across {len(ym_counts)} months{delta_note}).",
                    "    - Explain plainly whether recent volume is busier, quieter, or on pace with normal levels.",
                ]
            )

    return out


def _build_single_workbook_dynamic_lines(
    item: PreparedWorkbook,
    *,
    combined_value_query: str,
    query_time_filter: TimeFilter,
    explicit_years: list[str],
    wants_yearly_split: bool,
    multi_compact: bool,
    chat_mode: bool = False,
    intent: SheetQueryIntent | None = None,
) -> list[str]:
    """Builds query-specific value filters, intent-scoped analytics, and time-sliced analytics for a single workbook."""
    rows = item.active_rows
    schema = item.schema
    if not rows:
        return []

    enforce_k = bool(item.workbook.get("_namesRedacted"))
    spec = match_institutional_database(
        workbook_title=str(item.workbook.get("workbookTitle", "")),
        mention_key=str(item.workbook.get("mentionKey", "")),
        headers=schema.headers,
        tab_names=item.workbook.get("tabNames", ()),
    )
    wb_lines: list[str] = []

    matched_people: list[tuple[str, list[dict[str, str]]]] = []
    if not enforce_k and not item.workbook.get("_namesOnly") and combined_value_query:
        from app.person_service_summary import (
            build_person_service_summary_lines,
            extract_explicit_person_lookup_terms,
            find_query_matched_people,
        )

        person_scope_rows = (
            _filter_rows_by_time(rows, schema.date_cols, query_time_filter)[0]
            if (query_time_filter.is_active and schema.date_cols)
            else rows
        )
        matched_people = find_query_matched_people(
            person_scope_rows, schema, combined_value_query, max_people=5
        )
        wb_distinctive_terms = extract_explicit_person_lookup_terms(
            combined_value_query,
            schema.headers,
            workbook_title=str(item.workbook.get("workbookTitle", "")),
            mention_key=str(item.workbook.get("mentionKey", "")),
        )
    else:
        wb_distinctive_terms = ()

    wants_global_ml = bool(
        intent is not None
        and (
            intent.wants_full_summary
            or intent.wants_chart
            or intent.wants_forecast
            or intent.wants_risk
            or intent.wants_anomalies
            or intent.wants_correlations
            or intent.wants_db_specific
            or intent.wants_sex_crosstab
            or intent.wants_rankings
        )
    )
    is_focused_person_or_entity_lookup = bool(
        chat_mode
        and not wants_global_ml
        and (matched_people or (wb_distinctive_terms and intent is not None and intent.wants_raw_rows))
    )

    if chat_mode and intent is not None and not is_focused_person_or_entity_lookup:
        if multi_compact:
            if intent.wants_db_specific or intent.wants_full_summary:
                wb_lines.extend(
                    _build_compact_workbook_summary_lines(
                        rows, schema, db_spec=spec, enforce_k=enforce_k
                    )
                )
            if (
                intent.wants_forecast
                or intent.wants_risk
                or intent.wants_anomalies
                or intent.wants_correlations
                or intent.query_terms
            ):
                compact_intent = SheetQueryIntent(
                    wants_full_summary=False,
                    wants_forecast=intent.wants_forecast,
                    wants_risk=intent.wants_risk,
                    wants_anomalies=intent.wants_anomalies,
                    wants_correlations=intent.wants_correlations,
                    wants_db_specific=False,
                    wants_dossiers=False,
                    wants_rankings=False,
                    wants_sex_crosstab=False,
                    query_terms=intent.query_terms,
                )
                wb_lines.extend(
                    _profile_columns_for_intent(
                        item.workbook,
                        rows,
                        schema,
                        db_spec=spec,
                        intent=compact_intent,
                        scope_label=f"All Dates ({format_k_safe_count(len(rows), enforce_k=enforce_k)} rows)",
                        is_time_slice=False,
                    )
                )
        else:
            wb_lines.extend(
                _profile_columns_for_intent(
                    item.workbook,
                    rows,
                    schema,
                    db_spec=spec,
                    intent=intent,
                    scope_label=f"All Dates ({format_k_safe_count(len(rows), enforce_k=enforce_k)} rows)",
                    is_time_slice=False,
                )
            )

    if not matched_people:
        wb_lines.extend(
            _build_query_value_filter_lines(
                rows,
                schema,
                query=combined_value_query,
                time_filter=query_time_filter,
                db_spec=spec,
                chat_mode=chat_mode,
                intent=intent,
                enforce_k=enforce_k,
            )
        )
    wb_lines.extend(
        _build_vague_modifier_default_lines(
            item,
            query=combined_value_query,
            query_time_filter=query_time_filter,
            enforce_k=enforce_k,
        )
    )
    if matched_people:
        wb_lines.append(
            "\n  [Matched Person Consolidated Service & Record Summary (100% of matching rows)]:"
        )
        for p_name, p_rows in matched_people:
            wb_lines.extend(
                build_person_service_summary_lines(
                    p_name,
                    p_rows,
                    schema,
                    all_workbook_rows=rows,
                )
            )
    time_filters = _collect_workbook_time_filters(
        rows,
        schema,
        query_time_filter,
        explicit_years,
        wants_yearly_split=wants_yearly_split,
        multi_compact=multi_compact,
    )
    for tf in time_filters:
        filtered_rows, scope_desc = _filter_rows_by_time(
            rows, schema.date_cols, tf
        )
        if is_small_cell_suppressed(len(filtered_rows), enforce_k=enforce_k):
            wb_lines.append(
                f"\n  [Filtered ({tf.format_label()}): {format_k_safe_count(len(filtered_rows), enforce_k=True)} matching rows]:"
            )
            wb_lines.append(
                f"    {format_k_safe_count(len(filtered_rows), enforce_k=True)} matching rows "
                "(details suppressed for RA 10173 k-anonymity)."
            )
            continue
        wb_lines.append(f"\n  [{scope_desc}]:")
        if not filtered_rows:
            wb_lines.append("    0 matching rows.")
            if rows and schema.date_cols:
                wb_lines.extend(
                    _build_zero_row_date_recovery_lines(
                        rows,
                        schema,
                        wb_title=str(item.workbook.get("workbookTitle", "Workbook")),
                        time_filter=tf,
                        enforce_k=enforce_k,
                    )
                )
            continue
        if multi_compact:
            wb_lines.extend(
                _build_compact_workbook_summary_lines(
                    filtered_rows, schema, db_spec=spec, enforce_k=enforce_k
                )
            )
        elif chat_mode and intent is not None:
            wb_lines.extend(
                _profile_columns_for_intent(
                    item.workbook,
                    filtered_rows,
                    schema,
                    db_spec=spec,
                    intent=intent,
                    scope_label=scope_desc,
                    is_time_slice=True,
                )
            )
        else:
            wb_lines.extend(
                _profile_all_columns(
                    filtered_rows, schema, db_spec=spec, enforce_k=enforce_k
                )
            )
            if schema.sex_col:
                wb_lines.extend(
                    _build_sex_crosstab_lines(
                        filtered_rows,
                        schema,
                        scope_label=scope_desc,
                        enforce_k=enforce_k,
                    )
                )
    return wb_lines


def build_dynamic_query_analytics_suffix(
    safe_workbooks: list[dict[str, Any]],
    query: str,
    fallback_query: str = "",
    *,
    fallback_queries: Sequence[str] = (),
    entity_fallback_query: str = "",
    prepared: Sequence[PreparedWorkbook] | None = None,
    chat_mode: bool = False,
    intent: SheetQueryIntent | None = None,
    role: str = "",
) -> list[str]:
    """Builds query-specific Python filters, intent-gated ML modules, and time slices after the cached static prefix."""
    if not safe_workbooks:
        return []

    items = (
        list(prepared)
        if prepared is not None
        else prepare_workbooks(safe_workbooks)
    )
    resolved_intent = (
        intent
        if intent is not None
        else (
            SheetQueryIntent.from_query(query, fallback_query)
            if chat_mode
            else None
        )
    )
    query_time_filter = extract_query_time_filter(
        query, fallback_query=fallback_query, fallback_queries=fallback_queries
    )
    combined_value_query = " ".join(
        part for part in (query, fallback_query, entity_fallback_query) if part
    ).strip()
    explicit_years = sorted(set(_YEAR_RE.findall((query or "").lower())))
    wants_yearly_split = bool(_YEAR_COMPARE_INTENT_RE.search(query or ""))
    multi_compact = len(safe_workbooks) >= 3

    dynamic_blocks: list[str] = []
    if chat_mode and resolved_intent is not None and resolved_intent.wants_cross_wb:
        dynamic_blocks.extend(
            _build_cross_workbook_client_summary(safe_workbooks, role=role)
        )

    for item in items:
        wb_lines = _build_single_workbook_dynamic_lines(
            item,
            combined_value_query=combined_value_query,
            query_time_filter=query_time_filter,
            explicit_years=explicit_years,
            wants_yearly_split=wants_yearly_split,
            multi_compact=multi_compact,
            chat_mode=chat_mode,
            intent=resolved_intent,
        )
        if wb_lines:
            title = (
                sanitize_prompt_label(item.workbook.get("workbookTitle", "Untitled"))
                or "Untitled"
            )
            mention = (
                sanitize_prompt_label(item.workbook.get("mentionKey", "Sheet"))
                or "Sheet"
            )
            dynamic_blocks.append(f"\n=== QUERY FILTERS: {title} (@{mention}) ===")
            dynamic_blocks.extend(wb_lines)

    if not dynamic_blocks:
        return []
    return ["\n[QUERY-FILTERED PYTHON ANALYTICS]:", *dynamic_blocks]


def build_comprehensive_sheet_analytics(
    safe_workbooks: list[dict[str, Any]],
    query: str,
    fallback_query: str = "",
    *,
    role: str = "",
) -> list[str]:
    """Computes complete, deterministic Python analytics across 100% of permitted rows and columns."""
    if not safe_workbooks:
        return []
    prepared = prepare_workbooks(safe_workbooks)
    return [
        *build_static_workbook_analytics_prefix(
            safe_workbooks, role=role, prepared=prepared
        ),
        *build_dynamic_query_analytics_suffix(
            safe_workbooks,
            query=query,
            fallback_query=fallback_query,
            prepared=prepared,
        ),
    ]
