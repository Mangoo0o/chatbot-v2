"""Deterministic, typo-tolerant slash-command parser for HAMAKA's 21 analytical, visual, clinical, and policy skills."""

from __future__ import annotations

from dataclasses import dataclass
import re

from app.spell_normalizer import damerau_levenshtein

_LEADING_SLASH_RE = re.compile(r"^\s*/([a-zA-Z][a-zA-Z0-9_-]{1,32})(?:\s+([\s\S]*))?$")


@dataclass(frozen=True, slots=True)
class SlashCommandSpec:
    """Metadata and deterministic routing instructions for a single analytical slash skill."""

    name: str
    category: str
    default_prompt: str
    prompt_prefix: str
    intent_overrides: tuple[tuple[str, bool], ...] = ()
    force_reasoning: bool = False
    direct_pulse: bool = False


@dataclass(frozen=True, slots=True)
class ParsedSlashCommand:
    """Resolved slash command ready for 0-token execution or deterministic intent injection."""

    command: str
    raw_args: str
    expanded_prompt: str
    intent_overrides: dict[str, bool]
    force_reasoning: bool = False
    direct_pulse: bool = False


SLASH_COMMAND_SPECS: dict[str, SlashCommandSpec] = {
    # --- Visuals & Reports (6) ---
    "dashboard": SlashCommandSpec(
        name="dashboard",
        category="Visuals & Reports",
        default_prompt="Make a dashboard",
        prompt_prefix="Make a dashboard",
        intent_overrides=(("wants_chart", True),),
    ),
    "demographics": SlashCommandSpec(
        name="demographics",
        category="Visuals & Reports",
        default_prompt="Make a demographics dashboard",
        prompt_prefix="Make a demographics dashboard",
        intent_overrides=(("wants_chart", True),),
    ),
    "trends": SlashCommandSpec(
        name="trends",
        category="Visuals & Reports",
        default_prompt="Make a monthly statistics trends dashboard vs previous year",
        prompt_prefix="Make a monthly statistics trends dashboard vs previous year",
        intent_overrides=(("wants_chart", True),),
    ),
    "chart": SlashCommandSpec(
        name="chart",
        category="Visuals & Reports",
        default_prompt="Make a bar chart of sex breakdown",
        prompt_prefix="Make a chart:",
        intent_overrides=(("wants_chart", True),),
    ),
    "summary": SlashCommandSpec(
        name="summary",
        category="Visuals & Reports",
        default_prompt="Summarize all connected sheets, active counts, sex split, and key highlights",
        prompt_prefix="Provide a structured summary for",
        intent_overrides=(("wants_full_summary", True), ("wants_sex_crosstab", True)),
    ),
    "table": SlashCommandSpec(
        name="table",
        category="Visuals & Reports",
        default_prompt="Show a formatted markdown table of active records and category breakdown",
        prompt_prefix="Show a formatted markdown table for",
        intent_overrides=(("wants_raw_rows", True),),
    ),
    # --- Statistical & Clinical Analytics (12) ---
    "forecast": SlashCommandSpec(
        name="forecast",
        category="Statistical & Clinical Analytics",
        default_prompt="Forecast projections, expected graduations, extendees, bed openings, and upcoming trends",
        prompt_prefix="Forecast projections, graduations, extendees, and trends for",
        intent_overrides=(("wants_forecast", True),),
        force_reasoning=True,
    ),
    "risk": SlashCommandSpec(
        name="risk",
        category="Statistical & Clinical Analytics",
        default_prompt="Analyze patient and client dropout/disengagement risk watchlist and retention signals",
        prompt_prefix="Analyze dropout and disengagement risk watchlist for",
        intent_overrides=(("wants_risk", True),),
        force_reasoning=True,
    ),
    "anomaly": SlashCommandSpec(
        name="anomaly",
        category="Statistical & Clinical Analytics",
        default_prompt="Audit data anomalies, KMG discrepancies, duplicate entries, spelling variants, shift gaps, and outliers",
        prompt_prefix="Audit data anomalies, KMG discrepancies, duplicates, and outliers in",
        intent_overrides=(("wants_anomalies", True),),
        force_reasoning=True,
    ),
    "correlate": SlashCommandSpec(
        name="correlate",
        category="Statistical & Clinical Analytics",
        default_prompt="Analyze statistical correlations, Cramér's V associations, and service co-occurrence drivers",
        prompt_prefix="Analyze statistical correlations, Cramér's V associations, and drivers in",
        intent_overrides=(("wants_correlations", True),),
        force_reasoning=True,
    ),
    "reconcile": SlashCommandSpec(
        name="reconcile",
        category="Statistical & Clinical Analytics",
        default_prompt="Reconcile records and trace continuum funnel across all connected databases",
        prompt_prefix="Reconcile records and trace cross-sheet continuum funnel for",
        intent_overrides=(("wants_cross_wb", True),),
        force_reasoning=True,
    ),
    "compare": SlashCommandSpec(
        name="compare",
        category="Statistical & Clinical Analytics",
        default_prompt="Compare counts, demographics, and changes across periods and groups",
        prompt_prefix="Compare exact counts and percentage changes for",
        intent_overrides=(("wants_rankings", True), ("wants_sex_crosstab", True)),
        force_reasoning=True,
    ),
    "occupancy": SlashCommandSpec(
        name="occupancy",
        category="Statistical & Clinical Analytics",
        default_prompt="Compute residential bed occupancy rate against 106 authorized beds (100 Male / 6 Female) and dormitory split",
        prompt_prefix="Compute residential bed occupancy rate (106 authorized beds) and dormitory split for",
        intent_overrides=(("wants_db_specific", True),),
    ),
    "pharmacy": SlashCommandSpec(
        name="pharmacy",
        category="Statistical & Clinical Analytics",
        default_prompt="Check expiring medicines (FEFO <=90 days), low-stock alerts, burn rate, and top dispensed categories",
        prompt_prefix="Analyze pharmacy inventory, expiring stock (FEFO), and low-stock alerts for",
        intent_overrides=(("wants_db_specific", True), ("wants_forecast", True)),
    ),
    "csm": SlashCommandSpec(
        name="csm",
        category="Statistical & Clinical Analytics",
        default_prompt="Analyze SubCART Client Satisfaction Measurement (SQD0-SQD8, CC1-CC3) ratings and logged concerns",
        prompt_prefix="Analyze SubCART CSM ratings (SQD0-SQD8, CC1-CC3) and client concerns for",
        intent_overrides=(("wants_db_specific", True),),
    ),
    "maifip": SlashCommandSpec(
        name="maifip",
        category="Statistical & Clinical Analytics",
        default_prompt="Analyze Social Classification discount tiers (Indigent, C3, C2, C1, A) and MAIFIP coverage reconciliation",
        prompt_prefix="Analyze Social Classification discount tiers and MAIFIP financial coverage for",
        intent_overrides=(("wants_db_specific", True),),
    ),
    "dossier": SlashCommandSpec(
        name="dossier",
        category="Statistical & Clinical Analytics",
        default_prompt="Look up individual client/patient dossier, length of stay, attendance span, and missing services",
        prompt_prefix="Look up individual dossier, stay duration, attendance, and missing services for",
        intent_overrides=(("wants_dossiers", True), ("wants_raw_rows", True)),
    ),
    "pulse": SlashCommandSpec(
        name="pulse",
        category="Statistical & Clinical Analytics",
        default_prompt="Show Daily Clinical Pulse operational alerts across all permitted sheets",
        prompt_prefix="Show Daily Clinical Pulse operational alerts",
        direct_pulse=True,
    ),
    # --- DOH-TRCLU Policy & Reference Knowledge (3) ---
    "pricelist": SlashCommandSpec(
        name="pricelist",
        category="DOH-TRCLU Policy & Reference",
        default_prompt="Show the official DOH-TRCLU 2026 pricelist of programs, services, and certificates",
        prompt_prefix="Answer using the official DOH-TRCLU 2026 pricelist:",
    ),
    "terminology": SlashCommandSpec(
        name="terminology",
        category="DOH-TRCLU Policy & Reference",
        default_prompt="Explain official DOH-TRCLU terminologies (Patients vs. Clients, 7 discharge classifications / RARA, occupancy formula, YAKAP tranches, and 14 databases)",
        prompt_prefix="Explain official DOH-TRCLU terminology for:",
        intent_overrides=(("wants_terminology", True),),
    ),
    "opcr": SlashCommandSpec(
        name="opcr",
        category="DOH-TRCLU Policy & Reference",
        default_prompt="Summarize CY 2026 OPCR core and support indicators, targets, formulas, and rating scales",
        prompt_prefix="Answer using CY 2026 OPCR indicators and metadata:",
    ),
}

_COMMAND_ALIASES: dict[str, str] = {
    "graph": "chart",
    "graphs": "dashboard",
    "plot": "chart",
    "demo": "demographics",
    "trend": "trends",
    "anomalies": "anomaly",
    "audit": "anomaly",
    "duplicates": "anomaly",
    "correlation": "correlate",
    "correlations": "correlate",
    "dropout": "risk",
    "watchlist": "risk",
    "reconciliation": "reconcile",
    "funnel": "reconcile",
    "beds": "occupancy",
    "meds": "pharmacy",
    "stock": "pharmacy",
    "subcart": "csm",
    "social": "maifip",
    "fees": "pricelist",
    "price": "pricelist",
    "prices": "pricelist",
    "terms": "terminology",
    "define": "terminology",
    "lookup": "dossier",
    "alerts": "pulse",
}


def _resolve_command_name(raw_name: str) -> str | None:
    low = (raw_name or "").strip().lower()
    if low in SLASH_COMMAND_SPECS:
        return low
    if low in _COMMAND_ALIASES:
        return _COMMAND_ALIASES[low]
    if len(low) < 4:
        return None
    budget = 1 if len(low) <= 6 else 2
    best_name: str | None = None
    best_dist = budget + 1
    for cand in SLASH_COMMAND_SPECS:
        if abs(len(low) - len(cand)) > budget:
            continue
        d = damerau_levenshtein(low, cand, max_dist=budget)
        if d < best_dist:
            best_dist = d
            best_name = cand
    return best_name


def parse_slash_command(prompt: str) -> ParsedSlashCommand | None:
    """Parses a leading `/command [args]` into a deterministic skill specification, or None if not a slash skill."""
    match = _LEADING_SLASH_RE.match(prompt or "")
    if not match:
        return None
    raw_cmd = match.group(1) or ""
    raw_args = (match.group(2) or "").strip()
    resolved_name = _resolve_command_name(raw_cmd)
    if resolved_name is None:
        return None

    spec = SLASH_COMMAND_SPECS[resolved_name]
    if raw_args:
        expanded = f"{spec.prompt_prefix} {raw_args}".strip()
    else:
        expanded = spec.default_prompt

    return ParsedSlashCommand(
        command=spec.name,
        raw_args=raw_args,
        expanded_prompt=expanded,
        intent_overrides=dict(spec.intent_overrides),
        force_reasoning=spec.force_reasoning,
        direct_pulse=spec.direct_pulse,
    )
