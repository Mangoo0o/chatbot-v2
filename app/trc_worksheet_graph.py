"""Cross-worksheet relational graph, CCF/Registry ID decoder, split-name synthesizer, and multi-stage pathway engine."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any

from app.ml_types import SheetAnalyticsAdapters, sanitize_cell_label
from app.semantic_rag import (
    clinical_name_similarity,
    phonetic_name_skeleton,
    split_surname_given,
)

_REGISTRY_COL_RE = re.compile(
    r"\b(registry\s*(?:no\.?|number)|registration\s*(?:no\.?|number))\b",
    re.IGNORECASE,
)
_CCF_COL_RE = re.compile(
    r"\b(client\s*case\s*file\s*(?:no\.?|number)|ccf(?:\s*(?:no\.?|number))?)\b",
    re.IGNORECASE,
)
_LAST_NAME_COL_RE = re.compile(r"^\s*(?:last\s+name|final\s+name|surname|family\s+name)\s*$", re.IGNORECASE)
_FIRST_NAME_COL_RE = re.compile(r"^\s*(?:first\s+name|given\s+name)\s*$", re.IGNORECASE)
_MIDDLE_NAME_COL_RE = re.compile(r"^\s*(?:middle\s+name|middle\s+initial|m\.?i\.?)\s*$", re.IGNORECASE)
_EXT_NAME_COL_RE = re.compile(r"^\s*(?:extension|name\s+extension|suffix|ext\.?)\s*$", re.IGNORECASE)
_FULL_NAME_COL_RE = re.compile(
    r"\b(?:client\s+name|patient\s+name|full\s+name|\bname\b|\bclient\b|\bpatient\b)\b",
    re.IGNORECASE,
)
_PRIMARY_TRD_COL_RE = re.compile(r"\bprimary\s+trd\b", re.IGNORECASE)
_IF_PWUD_COL_RE = re.compile(r"\bif\s+pwud\b", re.IGNORECASE)
_NON_PWUD_VAL_RE = re.compile(r"^\s*(?:non[\s-]*pwuds?|not\s+pwud|not\s+applicable)\s*$", re.IGNORECASE)

_CCF_PREFIXED_RE = re.compile(
    r"^(0[1-5])-(20\d{2})-(\d{2})-(\d{3,4})([MF])?$",
    re.IGNORECASE,
)
_CCF_UNPREFIXED_DDE_RE = re.compile(r"^(20\d{2})-(\d{2})-(\d{3,4})$")
_REGISTRY_NO_RE = re.compile(r"^(20\d{2})-(\d{3,5})$")
_MAX_FUZZY_SOCIAL_ROSTER = 500
_NAME_SENTINELS: frozenset[str] = frozenset({"", "none", "n/a", "na", "null", "0", "-", "—", "."})

_CCF_PREFIX_PROGRAM_MAP: Mapping[str, str] = MappingProxyType(
    {
        "01": "OPD (Outpatient)",
        "02": "ACP (Aftercare)",
        "03": "Residential",
        "04": "MedDetox",
        "05": "ABI/ABIP",
    }
)


@dataclass(frozen=True, slots=True)
class DecodedCCF:
    """Immutable parsed representation of an official TRCLU Client Casefile Folder (CCF) code."""

    raw_ccf: str
    prefix_code: str
    program: str
    year: str
    month: str
    sequence: str
    dorm_sex_suffix: str = ""


def decode_ccf_number(raw: str) -> DecodedCCF | None:
    """Decodes an official TRCLU CCF number into its program stage, enrollment year-month, and M/F dorm tag."""
    cleaned = sanitize_cell_label(raw, 40).upper()
    if not cleaned or cleaned in {"-", "N/A", "NONE"}:
        return None
    m_pref = _CCF_PREFIXED_RE.match(cleaned)
    if m_pref:
        pref, yr, mo, seq, mf = (
            m_pref.group(1),
            m_pref.group(2),
            m_pref.group(3),
            m_pref.group(4),
            m_pref.group(5) or "",
        )
        prog = _CCF_PREFIX_PROGRAM_MAP.get(pref, "Unknown")
        if pref == "03" and mf:
            prog = f"Residential ({'Male Dorm' if mf == 'M' else 'Female Dorm'})"
        return DecodedCCF(
            raw_ccf=cleaned,
            prefix_code=pref,
            program=prog,
            year=yr,
            month=mo,
            sequence=seq,
            dorm_sex_suffix=mf,
        )
    m_dde = _CCF_UNPREFIXED_DDE_RE.match(cleaned)
    if m_dde:
        return DecodedCCF(
            raw_ccf=cleaned,
            prefix_code="00",
            program="DDE (Assessment)",
            year=m_dde.group(1),
            month=m_dde.group(2),
            sequence=m_dde.group(3),
        )
    return None


def _clean_name_part(raw: str, max_len: int = 40) -> str:
    val = sanitize_cell_label(raw, max_len).strip(" -")
    return "" if val.lower() in _NAME_SENTINELS else val


def _is_split_name_header(col: str) -> bool:
    return bool(
        _LAST_NAME_COL_RE.match(col)
        or _FIRST_NAME_COL_RE.match(col)
        or _MIDDLE_NAME_COL_RE.match(col)
        or _EXT_NAME_COL_RE.match(col)
    )


def resolve_split_name_columns(
    headers: Sequence[str],
) -> tuple[str | None, str | None, str | None, str | None] | None:
    """Detects split name columns (Last/Final Name + First Name + optional Middle/Extension) when present."""
    last_c = next((h for h in headers if _LAST_NAME_COL_RE.match(h)), None)
    first_c = next((h for h in headers if _FIRST_NAME_COL_RE.match(h)), None)
    if not last_c or not first_c:
        return None
    mid_c = next((h for h in headers if _MIDDLE_NAME_COL_RE.match(h)), None)
    ext_c = next((h for h in headers if _EXT_NAME_COL_RE.match(h)), None)
    return last_c, first_c, mid_c, ext_c


def extract_canonical_person_name(
    row: dict[str, str],
    headers: Sequence[str],
    primary_name_col: str | None = None,
) -> str:
    """Extracts 'Last, First Middle Ext' from split columns or falls back to combined full-name columns."""
    split_cols = resolve_split_name_columns(headers)
    if split_cols is not None:
        last_c, first_c, mid_c, ext_c = split_cols
        last_v = _clean_name_part(row.get(last_c, ""), 40) if last_c else ""
        first_v = _clean_name_part(row.get(first_c, ""), 40) if first_c else ""
        mid_v = _clean_name_part(row.get(mid_c, ""), 32) if mid_c else ""
        ext_v = _clean_name_part(row.get(ext_c, ""), 16) if ext_c else ""
        if last_v and first_v:
            tail = " ".join(p for p in (first_v, mid_v, ext_v) if p)
            return sanitize_cell_label(f"{last_v}, {tail}", 72)
        if last_v or first_v:
            return sanitize_cell_label(last_v or first_v, 64)

    if primary_name_col and not _is_split_name_header(primary_name_col):
        val = _clean_name_part(row.get(primary_name_col, ""), 72)
        if val:
            return val

    for h in headers:
        if (
            _FULL_NAME_COL_RE.search(h)
            and "file" not in h.lower()
            and "referral" not in h.lower()
            and not _is_split_name_header(h)
        ):
            val = _clean_name_part(row.get(h, ""), 72)
            if val:
                return val
    return ""


def _analyze_pwuds_master_pathways(
    wbs: Sequence[dict[str, Any]],
    adapters: SheetAnalyticsAdapters,
) -> tuple[dict[str, str], dict[str, tuple[str, str]], list[str]]:
    """Reconstructs longitudinal multi-tab clinical journeys inside PWUDs Dashboard (#1) via Registry No. & CCF."""
    reg_to_name: dict[str, str] = {}
    name_to_reg: dict[str, str] = {}
    staged_rows: list[tuple[str, str, str, DecodedCCF | None, str, str]] = []
    ccf_prog_counts: Counter[str] = Counter()
    acp_origins: Counter[str] = Counter()

    for wb in wbs:
        headers: list[str] = list(wb.get("headers") or [])
        reg_col = next((h for h in headers if _REGISTRY_COL_RE.search(h)), None)
        ccf_col = next((h for h in headers if _CCF_COL_RE.search(h)), None)
        trd_col = next((h for h in headers if _PRIMARY_TRD_COL_RE.search(h)), None)
        status_col = next((h for h in headers if h.strip().lower() == "status"), None)

        for r in wb.get("rows") or []:
            if adapters.is_summary_row(r, headers):
                continue
            disp_name = extract_canonical_person_name(r, headers)
            norm_n = adapters.norm_name(disp_name) if adapters.non_empty(disp_name) else ""
            reg_no = sanitize_cell_label(r.get(reg_col, ""), 24).upper() if reg_col else ""
            if reg_no and not _REGISTRY_NO_RE.match(reg_no):
                reg_no = ""
            if reg_no and norm_n:
                name_to_reg.setdefault(norm_n, reg_no)
            ccf_raw = sanitize_cell_label(r.get(ccf_col, ""), 32).upper() if ccf_col else ""
            decoded = decode_ccf_number(ccf_raw) if ccf_raw else None
            tab_lbl = sanitize_cell_label(r.get("_Tab", ""), 32)
            status_v = sanitize_cell_label(r.get(status_col, ""), 24) if status_col else ""
            if trd_col and adapters.non_empty(orig := sanitize_cell_label(r.get(trd_col, ""), 32)):
                acp_origins[orig] += 1
            staged_rows.append((reg_no, norm_n, disp_name, decoded, tab_lbl, status_v))

    reg_to_stages: dict[str, list[str]] = defaultdict(list)
    grad_ccfs: dict[str, tuple[str, str]] = {}
    for reg_no, norm_n, disp_name, decoded, tab_lbl, status_v in staged_rows:
        stage_name = decoded.program.split()[0] if decoded else (tab_lbl or "Enrolled")
        if decoded:
            ccf_prog_counts[decoded.program] += 1
            s_low = status_v.lower()
            if ("graduat" in s_low or ("complet" in s_low and "not complet" not in s_low)):
                grad_ccfs[decoded.raw_ccf] = (disp_name or reg_no, decoded.program)
        person_id = reg_no or name_to_reg.get(norm_n, "") or norm_n
        if person_id:
            if adapters.non_empty(disp_name):
                reg_to_name.setdefault(person_id, disp_name)
            tag = f"{stage_name}({status_v})" if adapters.non_empty(status_v) else stage_name
            if tag not in reg_to_stages[person_id]:
                reg_to_stages[person_id].append(tag)

    lines: list[str] = []
    if reg_to_stages:
        lines.append(
            f"  PWUDs Master Registry Deduplication: {len(reg_to_stages)} unique Registry/Person ID(s) across "
            f"{sum(len(v) for v in reg_to_stages.values())} program enrollment(s)"
        )
    if ccf_prog_counts:
        c_str = ", ".join(f"{k}={v}" for k, v in ccf_prog_counts.most_common(8))
        lines.append(f"  CCF Prefix Program Enrollments (01=OPD, 02=ACP, 03=Res M/F, 04=MedDetox, 05=ABI): {c_str}")
    multi_stage = [(pid, st) for pid, st in reg_to_stages.items() if len(st) >= 2]
    if multi_stage:
        p_str = "; ".join(
            f"{reg_to_name.get(pid, pid)} [{pid if _REGISTRY_NO_RE.match(pid) else 'Name'}]: {' -> '.join(st)}"
            for pid, st in multi_stage[:6]
        )
        lines.append(
            f"  Multi-Stage Continuum Transitions ({len(multi_stage)} person(s) advancing across stages): {p_str}"
        )
    if acp_origins:
        o_str = ", ".join(f"{k}={v}" for k, v in acp_origins.most_common(6))
        lines.append(f"  Aftercare (ACP) Step-Down Origins ('Primary TRD'): {o_str}")
    return reg_to_name, grad_ccfs, lines


def _classify_ccf_row_stage(row: dict[str, str], headers: Sequence[str], adapters: SheetAnalyticsAdapters) -> str:
    tab_low = str(row.get("_Tab", "")).lower()
    if "submission" in tab_low:
        return "sub"
    if "rfm" in tab_low:
        return "rfm"
    if "cabinet" in tab_low:
        return "cab"
    if any("cabinet" in h.lower() and adapters.non_empty(str(row.get(h, ""))) for h in headers):
        return "cab"
    if any(("fowarded" in h.lower() or "forwarded to hims" in h.lower()) and adapters.non_empty(str(row.get(h, ""))) for h in headers):
        return "sub"
    return "rfm"


def _reconcile_ccf_monitoring_chain(
    ccf_wbs: Sequence[dict[str, Any]],
    grad_ccfs: dict[str, tuple[str, str]],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Audits the 3-stage internal CCF Monitoring chain (Submission -> RFM -> Cabinet) + PWUDs Dashboard graduates."""
    submitted_ccfs: set[str] = set()
    rfm_ccfs: set[str] = set()
    cabinet_ccfs: set[str] = set()

    for ccf_wb in ccf_wbs:
        headers: list[str] = list(ccf_wb.get("headers") or [])
        ccf_cols = [h for h in headers if _CCF_COL_RE.search(h)]
        for r in ccf_wb.get("rows") or []:
            if adapters.is_summary_row(r, headers):
                continue
            stage = _classify_ccf_row_stage(r, headers, adapters)
            for c_col in ccf_cols:
                dec = decode_ccf_number(str(r.get(c_col, "")))
                if dec is None:
                    continue
                if stage == "sub":
                    submitted_ccfs.add(dec.raw_ccf)
                elif stage == "cab":
                    cabinet_ccfs.add(dec.raw_ccf)
                else:
                    rfm_ccfs.add(dec.raw_ccf)

    lines: list[str] = []
    if submitted_ccfs or rfm_ccfs or cabinet_ccfs:
        unreviewed = sorted(submitted_ccfs - rfm_ccfs)
        lines.append(
            f"  CCF Monitoring Internal Chain (#12): Forwarded to HIMS={len(submitted_ccfs)} CCF(s) -> "
            f"RFM Reviewed/Certified={len(rfm_ccfs)} CCF(s) -> Cabinet Filed={len(cabinet_ccfs)} CCF(s)"
            + (f" | Pending RFM Review: {', '.join(unreviewed[:5])}" if unreviewed else "")
        )
    tracked_hims = submitted_ccfs | rfm_ccfs | cabinet_ccfs
    if grad_ccfs and tracked_hims:
        missing_grads = [
            f"{ccf} ({name})"
            for ccf, (name, _prog) in sorted(grad_ccfs.items())
            if ccf not in tracked_hims
            and (dec := decode_ccf_number(ccf)) is not None
            and dec.prefix_code in {"01", "02", "03"}
        ]
        if missing_grads:
            lines.append(
                f"  Cross-Sheet CCF Graduation Audit (#1 -> #12): {len(missing_grads)} OPD/Res/ACP graduate CCF(s) "
                f"not yet logged in CCF Monitoring ({', '.join(missing_grads[:5])})"
            )
        else:
            lines.append(
                "  Cross-Sheet CCF Graduation Audit (#1 -> #12): 100% of OPD/Res/ACP graduated CCFs accounted for in HIMS CCF Monitoring"
            )
    return lines


def _surname_bucket(raw_name: str) -> str:
    surname, _ = split_surname_given(raw_name)
    skel = phonetic_name_skeleton(surname)
    return skel[:3] if skel else ""


def _analyze_cross_referrals_and_social_links(
    by_db: dict[int, list[dict[str, Any]]],
    pwud_norms: set[str],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Detects Form 2 PCSU PWUD cross-referrals ('If PWUD') and Social Classification (#10) coverage of active PWUDs."""
    lines: list[str] = []

    if 4 in by_db:
        pwud_refs: Counter[str] = Counter()
        non_pwud = 0
        for wb2 in by_db[4]:
            h2: list[str] = list(wb2.get("headers") or [])
            if_pwud_col = next((h for h in h2 if _IF_PWUD_COL_RE.search(h)), None)
            if not if_pwud_col:
                continue
            for r in wb2.get("rows") or []:
                if adapters.is_summary_row(r, h2):
                    continue
                val = sanitize_cell_label(r.get(if_pwud_col, ""), 32)
                if not adapters.non_empty(val) or _NON_PWUD_VAL_RE.match(val):
                    non_pwud += 1
                else:
                    pwud_refs[val] += 1
        if pwud_refs:
            ref_str = ", ".join(f"{k}={v}" for k, v in pwud_refs.most_common(6))
            lines.append(
                f"  PCSU Cross-Referral Bridge (Form 2 'If PWUD'): PWUD Cross-Referrals={sum(pwud_refs.values())} ({ref_str}) | Non-PWUD Direct Clients={non_pwud}"
            )

    if 10 in by_db and pwud_norms:
        soc_norms: set[str] = set()
        for wb10 in by_db[10]:
            h10: list[str] = list(wb10.get("headers") or [])
            for r in wb10.get("rows") or []:
                if adapters.is_summary_row(r, h10):
                    continue
                nm = extract_canonical_person_name(r, h10)
                if adapters.non_empty(nm):
                    soc_norms.add(adapters.norm_name(nm))
        if soc_norms:
            use_fuzzy = len(pwud_norms) <= _MAX_FUZZY_SOCIAL_ROSTER and len(soc_norms) <= _MAX_FUZZY_SOCIAL_ROSTER
            soc_buckets: dict[str, list[str]] = defaultdict(list)
            if use_fuzzy:
                for sn in soc_norms:
                    if b_key := _surname_bucket(sn):
                        soc_buckets[b_key].append(sn)
            matched = sum(
                1
                for pn in pwud_norms
                if pn in soc_norms
                or (
                    use_fuzzy
                    and any(
                        clinical_name_similarity(pn, sn) >= 0.82
                        for sn in soc_buckets.get(_surname_bucket(pn), ())
                    )
                )
            )
            lines.append(
                f"  MSWS Social Classification Coverage (#1/#5/#6 <-> #10): {matched}/{len(pwud_norms)} enrolled PWUD(s) "
                f"have linked Social Classification / MAIFIP subsidy records"
            )
    return lines


def build_worksheet_relational_graph_lines(
    safe_workbooks: Sequence[dict[str, Any]],
    adapters: SheetAnalyticsAdapters,
) -> list[str]:
    """Synthesizes cross-tab and cross-workbook relational insights via Registry No., CCF codes, and split/full names."""
    if not safe_workbooks:
        return []

    by_db: dict[int, list[dict[str, Any]]] = defaultdict(list)
    pwud_norms: set[str] = set()
    for wb in safe_workbooks:
        title = str(wb.get("workbookTitle", "Untitled"))
        mention = str(wb.get("mentionKey", "Sheet"))
        headers: list[str] = list(wb.get("headers") or [])
        tabs: list[str] = list(wb.get("tabNames") or [])
        spec = adapters.match_db(title, mention, headers, tabs)
        if spec is not None:
            by_db[spec.db_number].append(wb)
        if spec is not None and spec.db_number in {1, 5, 6}:
            for r in wb.get("rows") or []:
                if adapters.is_summary_row(r, headers):
                    continue
                nm = extract_canonical_person_name(r, headers)
                if adapters.non_empty(nm):
                    pwud_norms.add(adapters.norm_name(nm))

    out: list[str] = []
    grad_ccfs: dict[str, tuple[str, str]] = {}
    if 1 in by_db:
        _reg_map, grad_ccfs, pwud_lines = _analyze_pwuds_master_pathways(by_db[1], adapters)
        out.extend(pwud_lines)
    if 12 in by_db:
        out.extend(_reconcile_ccf_monitoring_chain(by_db[12], grad_ccfs, adapters))
    out.extend(_analyze_cross_referrals_and_social_links(by_db, pwud_norms, adapters))
    return out
