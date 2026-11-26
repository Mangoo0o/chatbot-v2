"""Official TRC Reference Manual terminologies, DB-specific definitions, Occupancy Rate, and PCSU YAKAP capitation analytics."""

from __future__ import annotations

import calendar
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
import re
from types import MappingProxyType

from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label
from app.trc_db_analytics import (
    build_case_manager_decking_lines,
    build_ccf_monitoring_lines,
    build_form1_er_analytics_lines,
    build_form3_opd_acp_session_lines,
    build_form6_dfw_analytics_lines,
    build_opcr_discharge_and_dde_lines,
    build_social_classification_lines,
    build_subcart_cc_lines,
)
from app.trc_worksheet_graph import extract_canonical_person_name

TRC_AUTHORIZED_BEDS_TOTAL = 106
TRC_AUTHORIZED_BEDS_MALE = 100
TRC_AUTHORIZED_BEDS_FEMALE = 6
PCSU_FPE_FIRST_TRANCHE_PHP = 680.0
PCSU_SECOND_TRANCHE_PHP = 1020.0

_FPE_HEADER_RE = re.compile(
    r"\b(first\s+patient\s+encounter|fpe|first\s+tranche)\b",
    re.IGNORECASE,
)
_FOLLOWUP_HEADER_RE = re.compile(
    r"\b(follow[\s-]*up(?:\s+check[\s-]*ups?)?|second\s+tranche)\b",
    re.IGNORECASE,
)
_ENLISTMENT_HEADER_RE = re.compile(
    r"\b(enlistment|empanelment|yakap\s+status|philhealth\s+(?:enlistment\s+)?status)\b",
    re.IGNORECASE,
)
_ENLISTMENT_STATUS_VAL_RE = re.compile(
    r"\b(for\s+enlist?ment|for\s+enrollment|for\s+transfer|enlisted|no\s+philhealth|no\s+action)\b",
    re.IGNORECASE,
)
_ENLISTMENT_BOOL_COL_RE = re.compile(
    r"^\s*(enlisted(?:\s+in\s+(?:the\s+)?center)?|for\s+enlist?ment|for\s+enrollment|for\s+transfer|no\s+philhealth)\s*$",
    re.IGNORECASE,
)
_IF_PWUD_HEADER_RE = re.compile(r"\bif\s+pwud\b", re.IGNORECASE)
_NON_PWUD_VAL_RE = re.compile(r"^\s*(?:non[\s-]*pwuds?|not\s+pwud|not\s+applicable)\s*$", re.IGNORECASE)
_CONSULT_PKG_HEADER_RE = re.compile(r"\bfor\s+consultation/check[\s-]*up\b", re.IGNORECASE)
_SERVICE_TYPE_HEADER_RE = re.compile(
    r"\b(services?|consultations?|visit\s+types?|availments?|encounters?|check[\s-]*ups?)\b",
    re.IGNORECASE,
)
_LOCATION_DORM_RE = re.compile(r"\b(location|dorm(?:itory)?)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _EncounterSpec:
    """Immutable column/pattern spec for counting FPE or Follow-up encounters."""

    dedicated_col: str | None
    service_cols: tuple[str, ...]
    pattern: re.Pattern[str]


SUBCART_SQD_TERMINOLOGIES: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "SQD0": (
            "Overall Satisfaction",
            "Overall satisfaction with the service availed.",
        ),
        "SQD1": (
            "Responsiveness",
            "the willingness to help, assist, and provide prompt service to citizens/ clients.",
        ),
        "SQD2": (
            "Reliability",
            "the provision of what is needed and what was promised, following the policy and standard, with zero to minimal error rate.",
        ),
        "SQD3": (
            "Access and Facilities",
            "the convenience of location, ample amenities for comfortable transactions, use of clear signages and modes of technology.",
        ),
        "SQD4": (
            "Communication",
            "the act of keeping citizens and clients informed in a language they can easily understand, as well as listening to their feedback.",
        ),
        "SQD5": (
            "Cost",
            "the satisfaction with timeliness of the billing, billing process/es, preferred methods of payments, reasonable payment period, value for money, the acceptable range of cost, and qualitative information on the cost of each service.",
        ),
        "SQD6": (
            "Integrity",
            "the assurance that there is honesty, justice, fairness, and trust in each service while dealing with the citizens/ clients.",
        ),
        "SQD7": (
            "Assurance",
            "the capability of frontline staff to perform their duties, products, and service knowledge, understand citizen/ client needs, helpfulness, and good work relationships.",
        ),
        "SQD8": (
            "Outcome",
            "the extent of achieving outcomes or realizing the intended benefits of government services.",
        ),
    }
)

_DISCHARGED_CLASSIFICATIONS_LINE = (
    "Discharged Classifications (7 Official Modes): "
    "RARA (Released Against Rehabilitation Advice — premature exit due to emergencies, family, or humanitarian concerns) | "
    "Early Release (medical/psychiatric complications or comorbidities, possibly referred to other facilities) | "
    "Turned Over as per Court Order (transferred to other agencies per court mandate) | "
    "Graduate (successfully completed treatment program) | "
    "Escape (left center without authorization) | "
    "Death (passed away while enrolled) | "
    "Non-compliance (unable to comply with outpatient treatment program requirements)."
)

_DB_TERMINOLOGY_NOTES: Mapping[int, tuple[str, tuple[str, ...]]] = MappingProxyType(
    {
        1: (
            "PWUDs Dashboard Reference Terminologies (Terminologies.docx)",
            (
                "Patients vs. Clients: Patients = Medical Detoxification & Residential Program; Clients = all other TRC services.",
                "Drug Dependency Examination (DDE): Medical evaluation conducted by a DOH-Accredited Physician to determine the extent of substance use.",
                "Client Casefile Folder (CCF): Comprehensive record from admission/registration through discharge or service completion.",
                _DISCHARGED_CLASSIFICATIONS_LINE,
            ),
        ),
        2: (
            "SubCART Monitoring Sheet Reference Terminologies & CSM Rating Rule (Terminologies.docx)",
            (
                "Citizen's Charter Questions: CC1 = Awareness of TRC Citizen's Charter | CC2 = Visibility of TRC Citizen's Charter | CC3 = Usefulness of TRC Citizen's Charter.",
                "Rating Scale: 5 = Strongly Agree | 4 = Agree | 3 = Neither Agree nor Disagree | 2 = Disagree | 1 = Strongly Disagree",
                "CSM Rating Formula: CSM Rating = ((Total Ratings of 5 + Total Ratings of 4) / Total Number of Respondents in the given period) x 100.",
                *(
                    f"{code} {title}: {defn}"
                    for code, (title, defn) in SUBCART_SQD_TERMINOLOGIES.items()
                ),
            ),
        ),
        3: (
            "Form 1 – Emergency Room (ER) Reference Terminologies (Terminologies.docx)",
            (
                "Emergency Case: Medical condition requiring immediate clinical attention and intervention.",
                "Disposition: Final outcome of an ER visit, categorized strictly as Managed (TRC directly provided medical assistance) or Referred.",
                "Referred Classifications: Intra-referral (referred internally to another service/unit within TRC) vs. Inter-referral (referred externally to or from an outside healthcare facility).",
            ),
        ),
        4: (
            "Form 2 – Primary Care Services Unit (PCSU / YAKAP) Reference Terminologies (Terminologies.docx)",
            (
                "PCSU Client & Affiliation: Individual with a valid PhilHealth Identification Number (PIN) availing primary care at TRC; Affiliation is the designated YAKAP service provider.",
                "First Patient Encounter (FPE) & First Tranche: Mandatory initial primary care visit; charges First Tranche = initial 40% capitation payment (worth PhP 680.00).",
                "Follow-up Checkup & Second Tranche: Subsequent primary care consultation following FPE; claims Second Tranche = remaining 60% annual capitation payment.",
                "YAKAP Enlistment (Empanelment — Yaman ng Kalusugan Program) Statuses: For Enlistment (active eligible PhilHealth member ready to be linked to a provider) | For Enrollment (needs foundational PhilHealth registration) | For Transfer (moving registration from current YAKAP clinic to another accredited facility).",
            ),
        ),
        5: (
            "Form 3 – OPD/AP Reference Terminologies (Terminologies.docx)",
            (
                "Outpatient Service (mild to moderate dependency): Prescribed (Screening/Assessment/DDE, Medical & Mental Health Assessment, Structured Outpatient Modalities) + Optional Support (Drug Testing Lab, Psychiatric, HIV Prevention Education, Community Reinforcement Approach, Multi-dimensional Family/Social Networking).",
                "Aftercare Service (post-primary treatment): Main (Medical & Mental Health, Structured Aftercare Modalities, Skills & Vocational, Spiritual, Individual Coaching, Recreational, Social & Psychological, Family Support, Referral, Outreach) + Optional Support.",
                _DISCHARGED_CLASSIFICATIONS_LINE,
            ),
        ),
        6: (
            "Form 4 – Residential Reference Terminologies & Bed Capacity Rule (Terminologies.docx)",
            (
                f"Authorized Bed Capacity & Occupancy Rate Formula: TRC has {TRC_AUTHORIZED_BEDS_TOTAL} authorized beds ({TRC_AUTHORIZED_BEDS_MALE} Male, {TRC_AUTHORIZED_BEDS_FEMALE} Female). Occupancy Rate = (Total Daily Census for Rating Period / (Authorized Bed Capacity x Number of Days in Rating Period)) x 100.",
                _DISCHARGED_CLASSIFICATIONS_LINE,
            ),
        ),
        8: (
            "Form 6 – Drug-Free Workplace (DFW) v2 Reference Terminologies (Terminologies.docx)",
            (
                "Drug-Free Workplace Program (DFW): Prevents workplace illegal drug use and substance misuse via mandatory and random drug testing.",
                "DFW Clients: Covered by an existing Memorandum of Agreement (MOA) or partnership with TRC (via in-house or Remote Collection).",
                "Remote Collection: TRC personnel travel directly to the stakeholder's workplace or designated site to conduct specimen collection.",
                "Non-DFW Clients: Walk-in clients availing drug testing at the center for pre-employment, On-the-Job Training (OJT) requirements, or personal purposes.",
            ),
        ),
        10: (
            "Social Classification Reference Terminologies (Terminologies.docx)",
            (
                "Indigent: Clients experiencing extreme poverty and lacking the financial means to secure basic life necessities.",
            ),
        ),
        11: (
            "YAKAP Checking Reference Terminologies (Terminologies.docx)",
            (
                "YAKAP Enlistment (Empanelment): Formal registration of a PhilHealth member or qualified dependent with an accredited primary care clinic under the Yaman ng Kalusugan Program (YAKAP) (Statuses: Enlisted, For Enlistment, For Enrollment, For Transfer).",
            ),
        ),
        12: (
            "CCF Monitoring Reference Terminologies (Terminologies.docx)",
            (
                "Client Casefile Folder (CCF): Comprehensive record containing all documentation for a client or patient from admission/registration through discharge or service completion.",
                _DISCHARGED_CLASSIFICATIONS_LINE,
            ),
        ),
        14: (
            "Case Management Reference Terminologies (Terminologies.docx)",
            (
                "Case Management & Case Manager: Structured collaborative process of assessing needs, planning care, coordinating services, and monitoring recovery, led by a Case Manager (typically a psychometrician or social worker).",
            ),
        ),
    }
)


def build_db_terminology_profile_lines(db_number: int) -> list[str]:
    """Returns official Terminologies.docx profile lines for a matched TRC institutional database."""
    entry = _DB_TERMINOLOGY_NOTES.get(db_number)
    if entry is None:
        return []
    heading, bullets = entry
    return [f"  [{heading}]:", *(f"    - {bullet}" for bullet in bullets)]


def _infer_resident_sex(
    row: dict[str, str],
    sex_col: str | None,
    dorm_col: str | None,
    adapters: SheetAnalyticsAdapters,
) -> str:
    """Infers normalized Male/Female classification from SEX column or Dormitory Location fallback."""
    if sex_col:
        norm = adapters.norm_sex(str(row.get(sex_col, "")))
        if norm in {"Male", "Female"}:
            return norm
    if dorm_col:
        dorm_low = str(row.get(dorm_col, "")).lower()
        if "female" in dorm_low:
            return "Female"
        if "male" in dorm_low:
            return "Male"
    return "Unspecified"


def _collect_daily_census_by_date(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> dict[date, dict[str, str]]:
    """Deduplicates same-day shift rows into unique patient-days per calendar date."""
    primary_name, primary_date, sex_col = cols
    if not primary_date:
        return {}
    dorm_col = next((h for h in headers if _LOCATION_DORM_RE.search(h)), None)
    daily: dict[date, dict[str, str]] = {}

    for idx, row in enumerate(rows):
        dt = adapters.parse_date(str(row.get(primary_date, "")))
        if dt is None:
            continue
        raw_name = sanitize_cell_label(
            extract_canonical_person_name(row, headers, primary_name), 64
        )
        person_key = (
            adapters.norm_name(raw_name)
            if adapters.non_empty(raw_name)
            else f"__row_{idx}"
        )
        sex = _infer_resident_sex(row, sex_col, dorm_col, adapters)
        day_map = daily.setdefault(dt, {})
        if person_key not in day_map or day_map[person_key] == "Unspecified":
            day_map[person_key] = sex
    return daily


def _format_occupancy_triplet(total_pd: int, male_pd: int, female_pd: int, days: int) -> str:
    """Formats Overall (106), Male (100), and Female (6) occupancy rates over `days`."""
    tot_cap = TRC_AUTHORIZED_BEDS_TOTAL * days
    m_cap = TRC_AUTHORIZED_BEDS_MALE * days
    f_cap = TRC_AUTHORIZED_BEDS_FEMALE * days
    return (
        f"Overall={(total_pd / tot_cap) * 100.0:.2f}% ({total_pd}/{tot_cap} bed-days) | "
        f"Male={(male_pd / m_cap) * 100.0:.2f}% ({male_pd}/{m_cap} bed-days) | "
        f"Female={(female_pd / f_cap) * 100.0:.2f}% ({female_pd}/{f_cap} bed-days)"
    )


def build_residential_occupancy_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes deterministic Residential Occupancy Rates across 106 authorized beds (100 Male, 6 Female)."""
    daily = _collect_daily_census_by_date(rows, headers, cols, adapters)
    if not daily:
        return []

    ordered_dates = sorted(daily)
    span_days = max(1, (ordered_dates[-1] - ordered_dates[0]).days + 1)
    total_pd = sum(len(m) for m in daily.values())
    male_pd = sum(1 for m in daily.values() for sx in m.values() if sx == "Male")
    female_pd = sum(1 for m in daily.values() for sx in m.values() if sx == "Female")
    unspec_pd = total_pd - male_pd - female_pd
    unspec_note = f", Unspecified={unspec_pd}" if unspec_pd > 0 else ""

    lines = [
        f"  [Residential Bed Occupancy Rate (Terminologies.docx — Authorized Capacity: "
        f"{TRC_AUTHORIZED_BEDS_TOTAL} Beds = {TRC_AUTHORIZED_BEDS_MALE} Male + {TRC_AUTHORIZED_BEDS_FEMALE} Female)]:",
        f"    - Deduplicated Daily Census ({len(ordered_dates)} encoded date(s), span "
        f"{ordered_dates[0].isoformat()}..{ordered_dates[-1].isoformat()} = {span_days}d): "
        f"Total Daily Census (Patient-Days)={total_pd} (Male={male_pd}, Female={female_pd}{unspec_note})",
        f"    - Span Occupancy Rate ({span_days}d window): "
        f"{_format_occupancy_triplet(total_pd, male_pd, female_pd, span_days)}",
    ]

    monthly: dict[tuple[int, int], tuple[int, int, int]] = {}
    for dt, p_map in daily.items():
        ym = (dt.year, dt.month)
        prev_t, prev_m, prev_f = monthly.get(ym, (0, 0, 0))
        monthly[ym] = (
            prev_t + len(p_map),
            prev_m + sum(1 for sx in p_map.values() if sx == "Male"),
            prev_f + sum(1 for sx in p_map.values() if sx == "Female"),
        )
    all_months = sorted(monthly.items())
    trunc_label = f" (latest 12 of {len(all_months)} months)" if len(all_months) > 12 else ""
    month_parts = [
        f"{yr:04d}-{mo:02d} (Full Month {(cd := calendar.monthrange(yr, mo)[1])}d): "
        f"{_format_occupancy_triplet(m_tot, m_male, m_fem, cd)}"
        for (yr, mo), (m_tot, m_male, m_fem) in all_months[-12:]
    ]
    if month_parts:
        lines.append(
            f"    - Full Calendar Month Occupancy Rate{trunc_label}: " + " ; ".join(month_parts)
        )
    return lines


def _count_matching_encounters(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    spec: _EncounterSpec,
    primary_name: str | None,
    adapters: SheetAnalyticsAdapters,
) -> tuple[int, dict[str, str]]:
    """Counts matching encounter rows and deduplicated client display names keyed by normalized name."""
    hit_rows = 0
    uniq_clients: dict[str, str] = {}
    for row in rows:
        matched = (
            adapters.non_empty(str(row.get(spec.dedicated_col, "")))
            if spec.dedicated_col
            else any(spec.pattern.search(str(row.get(sc, ""))) for sc in spec.service_cols)
        )
        if not matched:
            continue
        hit_rows += 1
        raw_n = sanitize_cell_label(
            extract_canonical_person_name(row, headers, primary_name), 64
        )
        if adapters.non_empty(raw_n):
            uniq_clients.setdefault(adapters.norm_name(raw_n), raw_n)
    return hit_rows, uniq_clients


def _collect_enlistment_counts(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    adapters: SheetAnalyticsAdapters,
) -> Counter[str]:
    """Aggregates YAKAP enlistment statuses across categorical or boolean status columns."""
    bool_cols = [h for h in headers if _ENLISTMENT_BOOL_COL_RE.match(h)]
    explicit_enl_cols = [
        h for h in headers if _ENLISTMENT_HEADER_RE.search(h) and "referral" not in h.lower()
    ]
    status_cols = [h for h in headers if h.strip().lower() == "status" and h not in explicit_enl_cols]

    best_col: str | None = None
    best_lifecycle_hits = 0
    for col in (*explicit_enl_cols, *status_cols):
        hits = sum(
            1 for r in rows if _ENLISTMENT_STATUS_VAL_RE.search(str(r.get(col, "")))
        )
        if hits > best_lifecycle_hits:
            best_lifecycle_hits = hits
            best_col = col

    if best_col is None and not bool_cols and explicit_enl_cols:
        best_col = explicit_enl_cols[0]

    counts: Counter[str] = Counter()
    if best_col is not None:
        for row in rows:
            val = sanitize_cell_label(row.get(best_col, ""), 48)
            if adapters.non_empty(val):
                counts[val] += 1
        return counts

    for col in bool_cols:
        label = sanitize_cell_label(col, 48)
        hit = sum(1 for row in rows if adapters.non_empty(str(row.get(col, ""))))
        if hit > 0:
            counts[label] += hit
    return counts


def _format_pcsu_summary_lines(
    fpe_counts: tuple[int, dict[str, str]],
    fup_counts: tuple[int, dict[str, str]],
    enl_counts: Counter[str],
) -> list[str]:
    """Formats bounded PCSU FPE First Tranche, Follow-up Second Tranche conversion/leakage, and YAKAP status lines."""
    fpe_rows, fpe_clients = fpe_counts
    fup_rows, fup_clients = fup_counts
    fpe_uniq = len(fpe_clients)
    fup_uniq = len(fup_clients)
    lines = ["  [PCSU YAKAP Enlistment & PhilHealth Capitation Summary (Terminologies.docx)]:"]
    if fpe_rows > 0:
        tranche1_php = fpe_rows * PCSU_FPE_FIRST_TRANCHE_PHP
        noun = "client" if fpe_uniq == 1 else "clients"
        uniq_note = (
            f" ({fpe_uniq} unique {noun} = ₱{fpe_uniq * PCSU_FPE_FIRST_TRANCHE_PHP:,.2f})"
            if fpe_uniq and fpe_uniq != fpe_rows
            else (f" ({fpe_uniq} unique {noun})" if fpe_uniq else "")
        )
        lines.append(
            f"    - First Patient Encounter (FPE) & First Tranche (40% @ ₱{PCSU_FPE_FIRST_TRANCHE_PHP:,.2f}/FPE): "
            f"{fpe_rows} FPE row(s) -> ₱{tranche1_php:,.2f}{uniq_note}"
        )
    if fup_rows > 0:
        fup_noun = "client" if fup_uniq == 1 else "clients"
        fup_uniq_note = f" ({fup_uniq} unique {fup_noun})" if fup_uniq else ""
        tranche2_php = (fup_uniq or fup_rows) * PCSU_SECOND_TRANCHE_PHP
        lines.append(
            f"    - Follow-up Checkups (Eligible for Second Tranche 60% Capitation): {fup_rows} row(s){fup_uniq_note} -> ₱{tranche2_php:,.2f} est. @ ₱{PCSU_SECOND_TRANCHE_PHP:,.2f}"
        )
    if fpe_clients:
        converted = set(fpe_clients) & set(fup_clients)
        unclaimed_keys = sorted(set(fpe_clients) - set(fup_clients))
        conv_pct = (len(converted) / float(fpe_uniq)) * 100.0
        leakage_php = len(unclaimed_keys) * PCSU_SECOND_TRANCHE_PHP
        pending_sample = ", ".join(fpe_clients[k] for k in unclaimed_keys[:6])
        pending_note = f" | Pending Follow-up: {pending_sample}" if pending_sample else ""
        lines.append(
            f"    - FPE-to-Follow-up Second-Tranche Conversion: {len(converted)}/{fpe_uniq} ({conv_pct:.1f}%) | "
            f"Unclaimed 60% Second-Tranche Revenue Gap: {len(unclaimed_keys)} FPE client(s) = ₱{leakage_php:,.2f}{pending_note}"
        )
    if enl_counts:
        ordered = sorted(enl_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        status_str = ", ".join(f"{status}={cnt}" for status, cnt in ordered[:15])
        extra = f" (+{len(ordered) - 15} more)" if len(ordered) > 15 else ""
        lines.append(f"    - YAKAP / PhilHealth Enlistment Status Breakdown: {status_str}{extra}")
        tot_enl = sum(enl_counts.values())
        backlog = sum(
            cnt
            for st, cnt in enl_counts.items()
            if any(
                k in st.lower()
                for k in ("for enlistment", "for enlisment", "for enrollment", "for transfer")
            )
        )
        if backlog > 0 and tot_enl > 0:
            lines.append(
                f"    - YAKAP Enlistment Action Backlog (For Enlistment/Enrollment/Transfer): {backlog}/{tot_enl} ({(backlog / tot_enl) * 100.0:.1f}%)"
            )
    return lines


def build_pcsu_yakap_tranche_lines(
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    primary_name: str | None,
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Computes deterministic Form 2 PCSU First Tranche (₱680.00 x FPE) capitation, Follow-up Second Tranche leakage, and YAKAP statuses."""
    if not rows:
        return []
    fpe_col = next(
        (h for h in headers if _FPE_HEADER_RE.search(h) and not _FOLLOWUP_HEADER_RE.search(h)),
        None,
    )
    fup_col = next(
        (h for h in headers if _FOLLOWUP_HEADER_RE.search(h) and not _FPE_HEADER_RE.search(h)),
        None,
    )
    svc_cols = tuple(
        h
        for h in headers
        if h not in {fpe_col, fup_col}
        and (
            _SERVICE_TYPE_HEADER_RE.search(h)
            or (_FPE_HEADER_RE.search(h) and _FOLLOWUP_HEADER_RE.search(h))
        )
    )
    fpe_counts = _count_matching_encounters(
        rows, headers, _EncounterSpec(fpe_col, svc_cols, _FPE_HEADER_RE), primary_name, adapters
    )
    fup_counts = _count_matching_encounters(
        rows, headers, _EncounterSpec(fup_col, svc_cols, _FOLLOWUP_HEADER_RE), primary_name, adapters
    )
    enl_counts = _collect_enlistment_counts(rows, headers, adapters)
    if not (fpe_counts[0] or fup_counts[0] or enl_counts):
        return []
    lines = _format_pcsu_summary_lines(fpe_counts, fup_counts, enl_counts)

    pkg_col = next((h for h in headers if _CONSULT_PKG_HEADER_RE.search(h)), None)
    if pkg_col:
        pkgs = Counter(
            pv
            for r in rows
            if adapters.non_empty(pv := sanitize_cell_label(r.get(pkg_col, ""), 40))
        )
        if pkgs:
            lines.append(
                "    - PCSU Consultation / Package Mix: "
                + ", ".join(f"{k}={v}" for k, v in pkgs.most_common(6))
            )
    pwud_col = next((h for h in headers if _IF_PWUD_HEADER_RE.search(h)), None)
    if pwud_col:
        pwud_refs = Counter(
            rv
            for r in rows
            if adapters.non_empty(rv := sanitize_cell_label(r.get(pwud_col, ""), 32))
            and not _NON_PWUD_VAL_RE.match(rv)
        )
        if pwud_refs:
            lines.append(
                "    - Active PWUD Cross-Referrals ('If PWUD'): "
                + ", ".join(f"{k}={v}" for k, v in pwud_refs.most_common(6))
            )
    return lines


def build_db_specific_analytics_lines(
    db_number: int | None,
    rows: Sequence[dict[str, str]],
    headers: Sequence[str],
    cols: tuple[str | None, str | None, str | None],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Dispatches DB-specific deterministic analytics across matched TRC Institutional Databases (#1–#14)."""
    if db_number == 1:
        return build_opcr_discharge_and_dde_lines(rows, headers, cols[0], adapters, db_number=1)
    if db_number == 2:
        return build_subcart_cc_lines(rows, headers, adapters)
    if db_number == 3:
        return build_form1_er_analytics_lines(rows, headers, cols[0], adapters)
    if db_number == 4:
        return build_pcsu_yakap_tranche_lines(rows, headers, cols[0], adapters)
    if db_number == 5:
        return [
            *build_form3_opd_acp_session_lines(rows, headers, adapters),
            *build_opcr_discharge_and_dde_lines(rows, headers, cols[0], adapters, db_number=5),
        ]
    if db_number == 6:
        return [
            *build_residential_occupancy_lines(rows, headers, cols, adapters),
            *build_opcr_discharge_and_dde_lines(rows, headers, cols[0], adapters, db_number=6),
        ]
    if db_number == 8:
        return build_form6_dfw_analytics_lines(rows, headers, cols[0], adapters)
    if db_number == 10:
        return build_social_classification_lines(rows, headers, cols[0], adapters)
    if db_number == 11:
        enl_counts = _collect_enlistment_counts(rows, headers, adapters)
        return _format_pcsu_summary_lines((0, {}), (0, {}), enl_counts) if enl_counts else []
    if db_number == 12:
        return build_ccf_monitoring_lines(rows, headers, adapters)
    if db_number == 14:
        return build_case_manager_decking_lines(rows, headers, cols[0], adapters)
    return []
