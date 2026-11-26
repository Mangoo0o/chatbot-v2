"""Comprehensive tests for upgraded 14-database TRC analytics, Damped Holt-Winters, Kaplan-Meier survival, Fellegi-Sunter linkage, AdaGrad/UCB feedback, persistent embeddings, and numeric grounding."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
import json
import math
from types import SimpleNamespace
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import gemini_service
from app.config import settings
from app.database import Base, ensure_schema_migrations
from app.ml_clinical_risk import (
    classify_concern_aspects,
    compute_kaplan_meier_retention,
)
from app.ml_feedback_service import FeedbackEntrySnapshot, MLFeedbackService
from app.ml_forecasting import holt_linear_forecast
from app.ml_online_metrics import (
    classify_query_intent,
    compute_adagrad_sgd_update,
    compute_trigger_calibration_metrics,
)
from app.ml_pipeline_stats import (
    EntityProfile,
    compute_cramers_v_with_significance,
    fellegi_sunter_match_probability,
)
from app.ml_stats_math import (
    chi2_survival_p_value,
    fisher_exact_two_sided_2x2,
    gini_coefficient,
    wilson_score_ci,
)
from app.numeric_verifier import verify_numeric_grounding
from app.semantic_rag import (
    clear_semantic_caches,
    get_batch_dense_embeddings,
    hydrate_dense_embedding_cache,
    register_embedding_db_bind,
)
from app.sheets_service import SheetService


def _wb(
    mention: str,
    title: str,
    headers: list[str],
    rows: list[dict[str, str]],
    *,
    scope: str = "admin",
) -> dict[str, Any]:
    return {
        "mentionKey": mention,
        "workbookTitle": title,
        "tabsSummary": "Sheet1",
        "tabNames": ["Sheet1"],
        "rowCount": len(rows),
        "headers": headers,
        "rows": rows,
        "sharedUrl": f"https://docs.google.com/spreadsheets/d/1test{mention[:12]}0000001/edit",
        "spreadsheetId": f"1test{mention[:12]}0000001",
        "connectionState": "Connected",
        "accessScope": scope,
        "lastSyncedAt": "12:00 UTC",
    }


def test_trc_14db_deterministic_analytics_and_rbac() -> None:
    """Verifies DB #1, #2 (CC1-CC3 + Wilson CI), #3, #4 (2nd Tranche leakage), #5, #8, #10, and #14 analytics."""
    service = SheetService()

    pwuds_wb = _wb(
        "PWUDs_Dashboard",
        "PWUDs Dashboard",
        ["Registration Number", "CCF Number", "Name", "Discharge Status", "DDE Result", "Access Role"],
        [
            {"Registration Number": "R1", "CCF Number": "C1", "Name": "Grad One", "Discharge Status": "Graduate", "DDE Result": "Moderate", "Access Role": "user"},
            {"Registration Number": "R2", "CCF Number": "C2", "Name": "Grad Two", "Discharge Status": "Graduate", "DDE Result": "Severe", "Access Role": "user"},
            {"Registration Number": "R3", "CCF Number": "C3", "Name": "Grad Three", "Discharge Status": "Graduate", "DDE Result": "Moderate", "Access Role": "user"},
            {"Registration Number": "R4", "CCF Number": "C4", "Name": "Exit Rara", "Discharge Status": "RARA", "DDE Result": "Severe", "Access Role": "user"},
            {"Registration Number": "R5", "CCF Number": "C5", "Name": "Exit NonComp", "Discharge Status": "Non-compliance", "DDE Result": "Mild", "Access Role": "user"},
            {"Registration Number": "R6", "CCF Number": "C6", "Name": "Secret Admin Grad", "Discharge Status": "Graduate", "DDE Result": "Severe", "Access Role": "admin"},
        ],
        scope="user",
    )
    subcart_wb = _wb(
        "SubCART_Monitoring",
        "SubCART Monitoring Tool",
        ["Date", "Section", "CC1", "CC2", "CC3", "SQD1 Responsiveness", "Client Concern"],
        [
            {"Date": "2026-03-01", "Section": "HIMS", "CC1": "1 - I know what a CC is", "CC2": "1 - Easy to see", "CC3": "1 - Helped very much", "SQD1 Responsiveness": "5", "Client Concern": ""},
            {"Date": "2026-03-02", "Section": "HIMS", "CC1": "2 - Learned when I saw it", "CC2": "2 - Somewhat easy", "CC3": "2 - Somewhat helped", "SQD1 Responsiveness": "4", "Client Concern": "Mabagal ang pila at mainit sa waiting area"},
            {"Date": "2026-03-03", "Section": "PCSU", "CC1": "4 - Not aware", "CC2": "5 - N/A", "CC3": "4 - N/A", "SQD1 Responsiveness": "2", "Client Concern": "Masungit ang staff at may palakasan"},
        ],
    )
    er_wb = _wb(
        "Form_1_ER",
        "Form 1 - ER",
        ["Date", "Name", "Disposition", "MedDetox", "Nurse-on-Duty"],
        [
            {"Date": "2026-03-01", "Name": "ER P1", "Disposition": "Managed", "MedDetox": "Yes", "Nurse-on-Duty": "Nurse Ana"},
            {"Date": "2026-03-02", "Name": "ER P2", "Disposition": "Intra-referral", "MedDetox": "", "Nurse-on-Duty": "Nurse Ana"},
            {"Date": "2026-03-03", "Name": "ER P3", "Disposition": "Inter-referral", "MedDetox": "", "Nurse-on-Duty": "Nurse Ben"},
        ],
    )
    pcsu_wb = _wb(
        "Form_2_PCSU",
        "Form 2 - KONSULTA",
        ["Date", "Client Name", "First Patient Encounter", "Follow-up Checkup", "PhilHealth Enlistment Status"],
        [
            {"Date": "2026-03-01", "Client Name": "Client Alpha", "First Patient Encounter": "1", "Follow-up Checkup": "", "PhilHealth Enlistment Status": "For Enlistment"},
            {"Date": "2026-03-02", "Client Name": "Client Beta", "First Patient Encounter": "1", "Follow-up Checkup": "1", "PhilHealth Enlistment Status": "Enlisted in the Center"},
            {"Date": "2026-03-03", "Client Name": "Client Gamma", "First Patient Encounter": "1", "Follow-up Checkup": "", "PhilHealth Enlistment Status": "For Transfer"},
        ],
    )
    dfw_wb = _wb(
        "Form_6_DFW",
        "Form 6 - DFW v2",
        ["Date", "Client Name", "Category", "Collection Mode", "Purpose", "Drug Test Result"],
        [
            {"Date": "2026-03-01", "Client Name": "Worker A", "Category": "DFW MOA", "Collection Mode": "Remote Collection", "Purpose": "Random", "Drug Test Result": "Negative"},
            {"Date": "2026-03-02", "Client Name": "Worker B", "Category": "DFW MOA", "Collection Mode": "Remote Collection", "Purpose": "Mandatory", "Drug Test Result": "Negative"},
            {"Date": "2026-03-03", "Client Name": "Applicant C", "Category": "Non-DFW", "Collection Mode": "In-house", "Purpose": "Pre-employment", "Drug Test Result": "Positive"},
        ],
    )
    social_wb = _wb(
        "Social_Classification",
        "Social Classification",
        ["Date", "Name", "Discount Tier", "Total Charges", "MAIFIP Covered", "Net Payable"],
        [
            {"Date": "2026-03-01", "Name": "Client S1", "Discount Tier": "Indigent", "Total Charges": "10000", "MAIFIP Covered": "10000", "Net Payable": "0"},
            {"Date": "2026-03-02", "Name": "Client S2", "Discount Tier": "Class C1", "Total Charges": "5000", "MAIFIP Covered": "2000", "Net Payable": "3000"},
        ],
    )
    decking_wb = _wb(
        "Case_Managers_Decking",
        "Case Managers Decking",
        ["Client Name", "Assigned Case Manager", "Program"],
        [
            {"Client Name": "P1", "Assigned Case Manager": "CM Heavy", "Program": "Residential"},
            {"Client Name": "P2", "Assigned Case Manager": "CM Heavy", "Program": "Residential"},
            {"Client Name": "P3", "Assigned Case Manager": "CM Heavy", "Program": "MedDetox"},
            {"Client Name": "P4", "Assigned Case Manager": "CM Heavy", "Program": "Residential"},
            {"Client Name": "C1", "Assigned Case Manager": "CM Light", "Program": "OPD"},
            {"Client Name": "C2", "Assigned Case Manager": "CM Mid", "Program": "OPD"},
            {"Client Name": "C3", "Assigned Case Manager": "CM Mid", "Program": "OPD"},
        ],
    )
    service.set_cached_workbooks([pwuds_wb, subcart_wb, er_wb, pcsu_wb, dfw_wb, social_wb, decking_wb])

    # DB #1 RBAC user view: 3/5 graduated (60.0%), never includes Secret Admin Grad
    pwud_user_p = service.build_system_instruction(role="user", query="summarize @PWUDs_Dashboard")
    assert "OPCR Completion Rate: 60.0% (3/5 discharged graduated" in pwud_user_p
    assert "Premature Attrition RARA/Escape/Non-compliance=2 [40.0%]" in pwud_user_p
    assert "DDE Assessment Breakdown" in pwud_user_p
    assert "Secret Admin Grad" not in pwud_user_p

    # DB #2 CC1-CC3 + Wilson CI + Multilingual SQD aspect routing
    sub_p = service.build_system_instruction(role="admin", query="summarize @SubCART_Monitoring")
    assert "[SubCART Citizen's Charter Compliance Summary (ARTA MC 2023-05 — CC1/CC2/CC3)]:" in sub_p
    assert "CC1 (Awareness): 66.7% Aware (Options 1–3) (2/3" in sub_p
    assert "CC2 (Visibility): 100.0% Easy/Somewhat Easy (Options 1–2) (2/2" in sub_p
    assert "CC3 (Usefulness): 100.0% Helped Very Much/Somewhat (Options 1–2) (2/2" in sub_p
    assert "95% Wilson CI:" in sub_p
    assert "SQD Aspect Routing:" in sub_p

    # DB #3 Form 1 ER
    er_p = service.build_system_instruction(role="admin", query="summarize @Form_1_ER")
    assert "Managed=1 (33.3%) | Referred=2 (66.7% — Intra-referral=1, Inter-referral=1)" in er_p
    assert "Medical Detoxification (MedDetox) Conversion: 1/3 ER rows (33.3%)" in er_p
    assert "Nurse Ana=2" in er_p

    # DB #4 PCSU Second Tranche leakage (2 of 3 FPE clients unconverted = ₱2,040.00 gap)
    pcsu_p = service.build_system_instruction(role="admin", query="summarize @Form_2_PCSU")
    assert "FPE-to-Follow-up Second-Tranche Conversion: 1/3 (33.3%)" in pcsu_p
    assert "Unclaimed 60% Second-Tranche Revenue Gap: 2 FPE client(s) = ₱2,040.00" in pcsu_p
    assert "YAKAP Enlistment Action Backlog (For Enlistment/Enrollment/Transfer): 2/3 (66.7%)" in pcsu_p

    # DB #8 Form 6 DFW
    dfw_p = service.build_system_instruction(role="admin", query="summarize @Form_6_DFW")
    assert "DFW (MOA/Partner)=2 (66.7%)" in dfw_p
    assert "Remote Collection=2 (66.7%)" in dfw_p
    assert "Negative=2 (66.7%)" in dfw_p

    # DB #10 Social Classification MSWS-BCOS
    soc_p = service.build_system_instruction(role="admin", query="summarize @Social_Classification")
    assert "Indigent Share=1/2 (50.0%)" in soc_p
    assert "Total Charges=₱15,000.00" in soc_p
    assert "MAIFIP Covered=₱12,000.00 (80.0% of charges)" in soc_p
    assert "MSWS–BCOS Check: Reconciled" in soc_p

    # DB #14 Case Managers Decking Gini + Intensity Rebalance
    deck_p = service.build_system_instruction(role="admin", query="summarize @Case_Managers_Decking")
    assert "Case Managers Decking — Caseload Equity & Intensity Balance" in deck_p
    assert "CM Heavy=4 cases (wt=8, 4 Res/Detox)" in deck_p
    assert "Overloaded (>1.35x median)=CM Heavy" in deck_p
    assert "Lightest Next-Decking Candidate=CM Light" in deck_p


def test_walk_forward_damped_holt_winters_and_pharmacy_fefo_rop() -> None:
    """Verifies walk-forward damped Holt, seasonal Holt-Winters selection, conformal PIs, FEFO waste, and stochastic ROP."""
    # Decelerating / saturating series -> walk-forward CV should damp trend (phi < 1.0)
    decel = [
        ("2025-01", 20.0), ("2025-02", 42.0), ("2025-03", 55.0),
        ("2025-04", 62.0), ("2025-05", 66.0), ("2025-06", 68.0),
        ("2025-07", 69.0), ("2025-08", 70.0),
    ]
    damped_res = holt_linear_forecast(decel, horizon=3)
    assert damped_res is not None
    assert damped_res.phi < 1.0
    assert damped_res.interval_method == "conformal"
    assert damped_res.points[0].lower_95 <= damped_res.points[0].point <= damped_res.points[0].upper_95

    # Strong 12-month seasonal series (18 months) -> walk-forward CV should select Holt-Winters seasonal m=12
    seasonal_pattern = [30, 28, 35, 40, 50, 65, 70, 62, 48, 38, 32, 26]
    seasonal_series = [
        (f"{2024 + (i // 12):04d}-{(i % 12) + 1:02d}", float(seasonal_pattern[i % 12] + (i * 0.4)))
        for i in range(18)
    ]
    seas_res = holt_linear_forecast(seasonal_series, horizon=3)
    assert seas_res is not None
    assert seas_res.seasonal_period == 12
    assert seas_res.points[0].period == "2025-07"
    assert seas_res.points[0].point > 60.0

    # Pharmacy FEFO expiry-before-depletion waste + stochastic ROP
    service = SheetService()
    pharm_wb = _wb(
        "Pharmacy_Dashboard",
        "Pharmacy Dashboard",
        ["Date", "Medicine Inventory", "Stock Balance", "Dispensed", "Expiration Date"],
        [
            # 500 stock, 20 dispensed over 30d (~0.67/d -> 750d supply) but expires in 63d -> FEFO waste!
            {"Date": "2026-03-01", "Medicine Inventory": "Overstock Vitamin", "Stock Balance": "500", "Dispensed": "20", "Expiration Date": "2026-06-01"},
            # 18 stock, 45 dispensed across 2 rows -> ROP alert at 14d lead time!
            {"Date": "2026-03-01", "Medicine Inventory": "Thiamine 100mg", "Stock Balance": "30", "Dispensed": "20", "Expiration Date": "2027-01-01"},
            {"Date": "2026-03-30", "Medicine Inventory": "Thiamine 100mg", "Stock Balance": "18", "Dispensed": "25", "Expiration Date": "2027-01-01"},
        ],
    )
    service.set_cached_workbooks([pharm_wb])
    p_prompt = service.build_system_instruction(role="admin", query="check stockout and waste in @Pharmacy_Dashboard")
    assert "FEFO Expiry-Before-Depletion Waste Risk" in p_prompt
    assert "Overstock Vitamin" in p_prompt
    assert "Reorder Point (ROP, 95% SL) Alerts" in p_prompt
    assert "Thiamine 100mg" in p_prompt


def test_kaplan_meier_survival_multilingual_concerns_fellegi_sunter_and_exact_stats() -> None:
    """Verifies Kaplan-Meier right-censored survival, multilingual SQD concerns, Fellegi-Sunter linkage, and Fisher/Chi2/Wilson math."""
    # 1. Exact small-sample statistical primitives
    lo, hi = wilson_score_ci(8, 10)
    assert 45.0 <= lo <= 52.0 and 93.0 <= hi <= 98.0
    assert wilson_score_ci(0, 0) == (0.0, 0.0)
    assert gini_coefficient([10, 10, 10]) == 0.0
    assert gini_coefficient([5]) == 0.0
    assert gini_coefficient([0, 0, 100]) > 0.60
    p_fisher = fisher_exact_two_sided_2x2(8, 0, 0, 8)
    assert p_fisher < 0.001
    p_chi2_tail = chi2_survival_p_value(10.828, 1)
    assert math.isclose(p_chi2_tail, 0.001, abs_tol=0.0005)
    p_chi2_series = chi2_survival_p_value(0.5, 4)
    assert 0.95 <= p_chi2_series <= 0.99

    # 1b. Program-stratified calibrated dropout hazard: Graduates (>90d ago) MUST NOT appear on active watchlist!
    cal_svc = SheetService()
    cal_rows: list[dict[str, str]] = []
    for idx in range(3):
        cal_rows.append({"Date Rendered": "2025-10-05", "Date Admitted": "2025-10-01", "Name": f"Dropout Case {idx}", "Discharge Status": "RARA", "(D) Psychological": ""})
        cal_rows.append({"Date Rendered": "2025-11-15", "Date Admitted": "2025-10-01", "Name": f"Dropout Case {idx}", "Discharge Status": "RARA", "(D) Psychological": ""})
    for idx in range(3):
        cal_rows.append({"Date Rendered": "2025-10-05", "Date Admitted": "2025-10-01", "Name": f"Past Grad {idx}", "Discharge Status": "Graduate", "(D) Psychological": "1"})
        cal_rows.append({"Date Rendered": "2025-10-12", "Date Admitted": "2025-10-01", "Name": f"Past Grad {idx}", "Discharge Status": "Graduate", "(D) Psychological": "1"})
    # Active (non-exited) client who stopped attending >90d ago + active steady client anchoring as_of=2026-03-15
    cal_rows.extend([
        {"Date Rendered": "2025-11-01", "Date Admitted": "2025-10-20", "Name": "Active Disengaged Client", "Discharge Status": "", "(D) Psychological": ""},
        {"Date Rendered": "2025-11-25", "Date Admitted": "2025-10-20", "Name": "Active Disengaged Client", "Discharge Status": "", "(D) Psychological": ""},
        {"Date Rendered": "2026-03-01", "Date Admitted": "2026-02-01", "Name": "Active Steady Client", "Discharge Status": "", "(D) Psychological": "1"},
        {"Date Rendered": "2026-03-15", "Date Admitted": "2026-02-01", "Name": "Active Steady Client", "Discharge Status": "", "(D) Psychological": "1"},
    ])
    cal_svc.set_cached_workbooks([
        _wb("Form_3_Calibrated", "Form 3 - OPD/AP", ["Date Rendered", "Date Admitted", "Name", "Discharge Status", "(D) Psychological"], cal_rows)
    ])
    cal_prompt = cal_svc.build_system_instruction(role="admin", query="check dropout risk in @Form_3_Calibrated")
    assert "OPD/ACP Outpatient cadence" in cal_prompt
    assert "Active Disengaged Client [High" in cal_prompt
    assert "P(dropout)=" in cal_prompt
    assert "Past Grad 0 [High" not in cal_prompt
    assert "Kaplan-Meier Retention Curve (Right-Censored Survival):" in cal_prompt

    # 2. Kaplan-Meier survival curve
    km = compute_kaplan_meier_retention(
        [
            (20, True),    # dropped out at day 20 -> S(30) = 4/5 = 80%
            (45, False),   # right-censored at day 45
            (80, True),    # dropped out at day 80 (out of 3 at risk) -> S(90) = 0.8 * (2/3) = 53.3%
            (120, False),
            (200, False),
        ],
        milestones=(30, 90, 180),
    )
    assert len(km) == 3
    assert km[0].milestone_day == 30 and km[0].survival_pct == 80.0
    assert km[1].milestone_day == 90 and math.isclose(km[1].survival_pct, 53.3, abs_tol=0.2)
    assert km[1].ci_lower_pct <= km[1].survival_pct <= km[1].ci_upper_pct

    # 3. Multilingual Tagalog/Ilocano/English SQD aspect classifier + positive/negation guards
    assert "SQD1 Responsiveness" in classify_concern_aspects("Nabayag ken mabagal ti proseso")
    assert "SQD3 Access & Facilities" in classify_concern_aspects("Sobrang mainit at marumi ang CR")
    assert "SQD6 Integrity" in classify_concern_aspects("May palakasan at favoritism")
    assert "SQD7 Assurance" in classify_concern_aspects("Masungit at bastos yung nag-assist")
    assert classify_concern_aspects("Clean restroom, good aircon, long live TRCLU") == ()
    assert classify_concern_aspects("Thank you for helping the poor and not bad service") == ()

    # 4. Fellegi-Sunter multi-field probabilistic entity resolution + hard conflict vetoes + ñ phonetic
    from app.semantic_rag import phonetic_name_skeleton
    assert phonetic_name_skeleton("Peña") == phonetic_name_skeleton("Penya")
    same_person_typo = fellegi_sunter_match_probability(
        EntityProfile("Ambrocio, Geryme", birthdate=date(1992, 5, 14), sex="Male", location="San Fernando"),
        EntityProfile("Ambrosio, Geryme", birthdate=date(1992, 5, 14), sex="Male", location="San Fernando"),
    )
    different_person_same_name_and_city = fellegi_sunter_match_probability(
        EntityProfile("Santos, Juan", birthdate=date(1985, 3, 10), sex="Male", location="San Fernando"),
        EntityProfile("Santos, Juan", birthdate=date(2001, 11, 22), sex="Male", location="San Fernando"),
    )
    assert same_person_typo >= 0.95
    assert different_person_same_name_and_city < 0.25

    # 5. Cramér's V with Fisher's exact significance
    cv_sig = compute_cramers_v_with_significance(
        [*(("Male", "Male Dorm") for _ in range(6)), *(("Female", "Female Dorm") for _ in range(6))]
    )
    assert cv_sig is not None
    assert cv_sig.test_method == "Fisher's exact"
    assert cv_sig.is_significant is True
    assert cv_sig.p_value < 0.01


def test_adagrad_decay_contextual_bandit_calibration_persistent_embeddings_and_numeric_verifier(
    monkeypatch,
) -> None:
    """Verifies AdaGrad decay, intent-contextual bandits, Brier/F1 metrics, DB-persisted dense embeddings, and SSE numeric grounding."""
    import app.semantic_rag as srag

    # 1. AdaGrad step size decays smoothly with higher sample count & squared gradient
    w_early, g_early, _b1, _p1 = compute_adagrad_sgd_update(
        feats={"sablay": 1.0},
        base_weights={},
        learned_weights={},
        adagrad_sq={},
        bias=-1.15,
        sample_count=0,
        target=1.0,
    )
    w_late, _g_late, _b2, _p2 = compute_adagrad_sgd_update(
        feats={"sablay": 1.0},
        base_weights={},
        learned_weights={},
        adagrad_sq={"sablay": 25.0},
        bias=-1.15,
        sample_count=100,
        target=1.0,
    )
    assert abs(w_late["sablay"]) < abs(w_early["sablay"])
    assert g_early["sablay"] > 0.0

    # 2. Contextual bandit splits policy_rag vs census_math intents & calibration computes exact Brier/F1
    assert classify_query_intent("What is RARA and Early Release?") == "policy_rag"
    assert classify_query_intent("How many patients in Form 4 in 2026?") == "census_math"

    fb_svc = MLFeedbackService()
    fb_svc.set_cached_feedback(
        [
            FeedbackEntrySnapshot(
                id="f1", message_id="m1", conversation_id="c1", user_id="u1", user_role="admin",
                rating="up", signal_source="explicit", reason_tag="", comment="",
                trigger_confidence=100, question_text="What is RARA and Early Release?",
                answer_text="Official definition", workbook_scope="",
                matched_corpus_ids=("sec_policy",), matched_knowledge_ids=(),
                review_status="resolved",
            ),
            FeedbackEntrySnapshot(
                id="f2", message_id="m2", conversation_id="c2", user_id="u1", user_role="admin",
                rating="down", signal_source="implicit_trigger", reason_tag="implicit_dissatisfaction",
                comment="wrong count", trigger_confidence=80,
                question_text="How many patients in Form 4 in 2026?", answer_text="Bad count",
                workbook_scope="Form_4", matched_corpus_ids=("sec_policy",), matched_knowledge_ids=(),
                review_status="resolved",
            ),
            FeedbackEntrySnapshot(
                id="f3", message_id="m3", conversation_id="c3", user_id="u1", user_role="admin",
                rating="down", signal_source="implicit_trigger", reason_tag="implicit_dissatisfaction",
                comment="false alarm", trigger_confidence=70,
                question_text="What is SQD2?", answer_text="Good answer",
                workbook_scope="", matched_corpus_ids=(), matched_knowledge_ids=(),
                review_status="dismissed",
            ),
        ]
    )
    mult_policy = fb_svc.get_corpus_bandit_multiplier("sec_policy", query="Define RARA")
    mult_math = fb_svc.get_corpus_bandit_multiplier("sec_policy", query="How many total patients in 2026?")
    assert mult_policy > mult_math

    cal = compute_trigger_calibration_metrics(fb_svc.get_cached_feedback())
    assert cal.evaluated_count == 2
    assert cal.precision == 0.5
    assert cal.recall == 1.0
    assert cal.brier_score is not None and 0.20 <= cal.brier_score <= 0.30

    # 3. Persistent dense embedding cache hydrates across process cache resets without re-calling API
    clear_semantic_caches()
    mem_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=mem_engine)
    ensure_schema_migrations(mem_engine)
    MemSession = sessionmaker(autocommit=False, autoflush=False, bind=mem_engine)
    register_embedding_db_bind(mem_engine)

    embed_calls = {"count": 0}

    class CountingEmbedClient:
        class models:
            @staticmethod
            def embed_content(model: str, contents: Any) -> Any:
                embed_calls["count"] += 1
                return SimpleNamespace(
                    embeddings=[SimpleNamespace(values=[0.25, 0.75, 0.5]) for _ in contents]
                )

    monkeypatch.setattr(srag, "_get_genai_client", lambda: CountingEmbedClient())
    # Duplicate inputs in a single batch are deduplicated and persisted safely without IntegrityError
    vecs_first = get_batch_dense_embeddings(
        ["Medical Detoxification Protocol", "medical detoxification protocol"],
        corpus_sig="sig-1",
    )
    assert embed_calls["count"] == 1
    assert vecs_first == ((0.25, 0.75, 0.5), (0.25, 0.75, 0.5))

    # Simulate cold-start deploy: wipe RAM cache, hydrate from SQLite, verify 0 API calls!
    clear_semantic_caches()
    with MemSession() as db:
        hydrated = hydrate_dense_embedding_cache(db)
    assert hydrated == 1
    vecs_second = get_batch_dense_embeddings(["Medical Detoxification Protocol"], corpus_sig="sig-1")
    assert embed_calls["count"] == 1
    assert vecs_second == ((0.25, 0.75, 0.5),)

    # 4. Post-generation numeric grounding verifier (prose, ```chart JSON, sign flips, overflow safety)
    source_ctx = (
        "[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS]:\n"
        "Total Daily Census=20 | Overall=4.72% | First Tranche=₱2,040.00 | Unique Clients=142"
    )
    good_check = verify_numeric_grounding(
        "There were 142 unique clients with 4.7% occupancy and ₱2,040.00 in First Tranche billing.",
        source_ctx,
    )
    assert good_check.verified is True
    assert good_check.grounding_ratio == 1.0

    bad_check = verify_numeric_grounding(
        "There were 144 unique clients with -4.7% occupancy and ₱99,450.00 in charges.\n"
        '```chart\n{"data": [{"label": "Jan", "value": 99999}]}\n```\n'
        + ("9" * 400),
        source_ctx,
    )
    assert bad_check.verified is False
    assert "144" in bad_check.ungrounded_claims
    assert "-4.7%" in bad_check.ungrounded_claims
    assert "₱99,450.00" in bad_check.ungrounded_claims
    assert "99999" in bad_check.ungrounded_claims

    # Verify live SSE stream attaches numeric_grounding metadata when sheet analytics are active
    monkeypatch.setattr(
        gemini_service, "settings", replace(settings, gemini_api_key="fake-test-key")
    )
    monkeypatch.setattr(gemini_service, "_get_genai_client", lambda _k: object())
    monkeypatch.setattr(
        gemini_service,
        "_run_gemini_with_failover",
        lambda _c, _r, _s: iter([("There are 2 active records.", "int-num-1")]),
    )
    orig_wbs = gemini_service.sheet_service.get_cached_workbooks()
    try:
        gemini_service.sheet_service.set_cached_workbooks(
            [
                _wb(
                    "Form_4_Test",
                    "Form 4 - Residential",
                    ["Date Rendered", "Name", "SEX"],
                    [
                        {"Date Rendered": "2026-03-01", "Name": "Res A", "SEX": "Male"},
                        {"Date Rendered": "2026-03-02", "Name": "Res B", "SEX": "Female"},
                    ],
                )
            ]
        )
        frames = [
            json.loads(line[5:].strip())
            for chunk in gemini_service.generate_chat_sse_stream(
                prompt="How many rows in @Form_4_Test?",
                role="admin",
                conversation_id="conv-num-1",
            )
            for line in chunk.splitlines()
            if line.startswith("data:")
        ]
        done_frame = next(f for f in frames if f.get("type") == "done")
        assert done_frame["numeric_grounding"]["verified"] is True
    finally:
        gemini_service.sheet_service.set_cached_workbooks(orig_wbs)
        clear_semantic_caches()
