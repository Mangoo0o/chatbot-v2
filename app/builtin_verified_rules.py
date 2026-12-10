"""Hard-coded, reference-verified DOH-TRCLU rules and facts seeded idempotently into VerifiedKnowledge at startup."""

from __future__ import annotations

from dataclasses import dataclass
import logging

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import VerifiedKnowledge

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BuiltinKnowledgeSpec:
    """Immutable specification for a built-in DOH-TRCLU verified rule or fact (zero PII)."""

    id: str
    title: str
    entry_type: str
    question_pattern: str
    verified_answer: str
    access_scope: str = "user"
    is_pinned: bool = False
    wrong_answer: str = ""
    workbook_scope: str = ""


BUILTIN_VERIFIED_RULES: tuple[BuiltinKnowledgeSpec, ...] = (
    # --- 5 Pinned Universal Institutional Rules (leaves 5 free pinned slots for Admin) ---
    BuiltinKnowledgeSpec(
        id="builtin-rule-patients-vs-clients",
        title="Official TRC Terminology: Patients vs. Clients",
        entry_type="rule",
        is_pinned=True,
        question_pattern=(
            "difference between patient and client patients vs clients pasyente kliyente "
            "meddetox residential opd aftercare dde abip dfw"
        ),
        verified_answer=(
            "At DOH-TRCLU, 'Patients' strictly refers to individuals availing Medical Detoxification "
            "(MedDetox, Form 1 – ER) and the Residential Program (Form 4 v2 – Residential). "
            "'Clients' refers to individuals availing all other TRC services: DDE, Outpatient (OPD), "
            "Aftercare (ACP), ABIP, PCSU/KONSULTA, Laboratory/Drug-Free Workplace (DFW), and Patient Navigation."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-rule-pricelist-2026-certificates",
        title="2026 Pricelist: Certificates & Registered Mail Fees",
        entry_type="rule",
        is_pinned=True,
        question_pattern=(
            "medical certificate fee ctc certified true copy clinical abstract dde certificate "
            "certificate of treatment and rehabilitation registered mail magkano"
        ),
        wrong_answer="Medical Certificate costs ₱50.00",
        verified_answer=(
            "Official DOH-TRCLU 2026 Certificate Fees (UPDATED-PRICELIST-2026-2-NEW.pdf): "
            "Medical Certificate = ₱100.00 (NOT ₱50.00); Drug Dependency Examination (DDE) Certificate = ₱100.00; "
            "Certificate of Treatment and Rehabilitation = ₱100.00; Clinical Abstract = ₱200.00; "
            "Certified True Copy (CTC) = ₱50.00; Additional fee per document sent via registered mail = ₱50.00."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-rule-legal-mandate-eo273",
        title="DOH-TRCLU Legal Mandate (EO 273 s. 2004 & RA 9165)",
        entry_type="rule",
        is_pinned=True,
        question_pattern=(
            "mandate executive order 273 eo 273 ra 9165 republic act 9165 laws legal basis doh-trclu"
        ),
        wrong_answer="Executive Order No. 273, s. 2044",
        verified_answer=(
            "DOH-TRCLU's legal mandate is grounded in Executive Order No. 273, s. 2004 (transferring "
            "operation of government Drug Treatment and Rehabilitation Centers nationwide to DOH; note: "
            "2004, not 2044) and Article VIII, Section 76 of Republic Act No. 9165 ('Comprehensive "
            "Dangerous Drugs Act of 2002'), mandating DOH to regulate, oversee, and monitor all drug "
            "rehabilitation, intervention, aftercare, follow-up programs, and DATRC operations nationwide."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-rule-kmg-dcf-shifts",
        title="DA & KMG Guidelines: DCF Shift Windows, Submission & Escalation",
        entry_type="rule",
        is_pinned=True,
        question_pattern=(
            "dcf daily census form shift encoding window wednesday 8:30 am alter delete signed "
            "discrepancy resolution escalation working days kmg guidelines"
        ),
        verified_answer=(
            "Under the DA & KMG Guidelines (ISO 9001:2015): (1) Shifts 7AM–7PM, 7AM–3PM, and 11AM–7PM "
            "encode in the 7AM–7PM DCF window; Shifts 3PM–11PM, 7PM–7AM, and 1PM–9PM encode in the "
            "7PM–7AM window (if overlapping, time service is rendered prevails). (2) Signed hard copies "
            "of DCFs are submitted to the Office of the Center Chief every Wednesday at 8:30 AM, and no "
            "information may be altered or deleted once signed. (3) Data discrepancies must be resolved "
            "within 1 day; if unresolved, DA issues a formal escalation letter (cc: Division Chief, HIMS, "
            "Center Chief) granting 2 additional working days before recommending disciplinary action."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-rule-csm-sqd0-to-sqd8",
        title="ARTA MC 2023-05 CSM: CC1–CC3 & SQD0–SQD8",
        entry_type="rule",
        is_pinned=True,
        question_pattern=(
            "csm client satisfaction measurement cc1 cc2 cc3 sqd sqd0 sqd1 sqd8 "
            "service quality dimensions citizen charter questions mc 2023-05"
        ),
        verified_answer=(
            "Under ARTA MC 2023-05 Client Satisfaction Measurement (CSM): Citizen's Charter questions are "
            "CC1 (Awareness), CC2 (Visibility), and CC3 (Helpfulness/Usefulness). Always include all 9 "
            "Service Quality Dimensions starting with SQD0: SQD0 – Overall Satisfaction, "
            "SQD1 – Responsiveness, SQD2 – Reliability, SQD3 – Access and Facilities, "
            "SQD4 – Communication, SQD5 – Cost, SQD6 – Integrity, SQD7 – Assurance, and SQD8 – Outcome."
        ),
    ),
    # --- 7 Dynamic Reference-Verified Facts (retrieved on demand; zero pinned-slot bloat) ---
    BuiltinKnowledgeSpec(
        id="builtin-fact-pricelist-programs",
        title="2026 Pricelist: Program Fees",
        entry_type="fact",
        question_pattern=(
            "how much magkano program fees ipa inception phase formal rehabilitation outpatient "
            "livelihood aftercare abip alcohol brief intervention drug-free workplace dfw 2026 pricelist"
        ),
        verified_answer=(
            "DOH-TRCLU 2026 Program Fees: Admission to Inception Phase Area (IPA, 14 Days, incl. "
            "Psychological Test & Admission Kit) = ₱1,900.00; Formal Rehabilitation (6 months up to 1 year, "
            "incl. Psychotherapeutic Activities, Admission Kit, Utilities, Board & Lodging) = ₱17,500.00/month; "
            "Out-Patient Program (Livelihood) = ₱5,460.00; Aftercare Program (incl. Psychological Management, "
            "Vocational & Livelihood) = ₱9,750.00; Alcohol Brief Intervention Program (ABIP) = ₱2,000.00; "
            "Drug-Free Workplace Program (incl. Psychological Counselling & Drug Test) = ₱1,000.00."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-fact-pricelist-services",
        title="2026 Pricelist: Clinical & Ambulance Service Fees",
        entry_type="fact",
        question_pattern=(
            "how much magkano dde drug dependency examination drug test medical consultation generalist "
            "specialist transportation psychological counselling face to face online psychological test "
            "emergency room ambulance conduction per kilometer"
        ),
        verified_answer=(
            "DOH-TRCLU 2026 Service Fees: Drug Dependency Examination (DDE) = ₱1,000.00; Drug Test = ₱250.00; "
            "Medical Consultation (Generalist) = ₱650.00 (₱850.00 with transport); Medical Consultation "
            "(Specialist) = ₱850.00 (₱1,050.00 with transport); Psychological Counselling (Face-to-Face) = "
            "₱1,700.00; Psychological Counselling (Online) = ₱750.00; Psychological Test = ₱700.00; "
            "Emergency Room = ₱650.00; Ambulance Conduction = ₱800.00 for first 15km back and forth, "
            "plus ₱50.00 per additional km beyond 15km."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-fact-pricelist-signatories",
        title="2026 Pricelist: Official Signatories",
        entry_type="fact",
        question_pattern="who prepared approved 2026 updated pricelist signatories committee",
        verified_answer=(
            "The DOH-TRCLU 2026 Updated Pricelist was prepared by Lee Ann C. Lambogon (Secretariat) and "
            "approved by Cristine Caasi (Chairperson), Marjorie Amkinit (Vice-Chairperson), "
            "Mildred Mangaoang (Member), Jolina Hilado (Member), and Pergie Honey Austria (Member)."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-fact-14-databases",
        title="14 TRC Institutional Databases & Patients vs. Clients Mapping",
        entry_type="fact",
        question_pattern=(
            "14 institutional databases which cover patients versus clients form 1 er form 2 konsulta "
            "form 3 opd ap form 4 residential form 5 patient navigation form 6 dfw v2 used for "
            "pwuds dashboard subcart phu social classification yakap ccf pharmacy decking"
        ),
        verified_answer=(
            "Across the 14 TRC Institutional Databases (About Daily Census and Other Data Bases.docx): "
            "Patients are covered by Form 1 – ER (MedDetox cases) and Form 4 v2 – Residential (Residential Program). "
            "Clients are covered by all other TRC service databases: 1. PWUDs Dashboard, 2. SubCART Monitoring Tool, "
            "4. Form 2 – KONSULTA, 5. Form 3 – OPD/AP, 7. Form 5 – Patient Navigation, "
            "8. Form 6 – DFW v2 (tracks Laboratory and Drug-Free Workplace program drug-testing/counselling clients), "
            "9. PHU Activities, 10. Social Classification, 11. PWUDs List – Yakap Checking, "
            "12. CCF Monitoring, 13. Pharmacy Dashboard, and 14. Case Managers Decking."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-fact-opcr-beds-extendees",
        title="CY 2026 OPCR: Authorized Bed Capacity & Residential Extendees",
        entry_type="fact",
        question_pattern=(
            "authorized residential bed capacity 106 beds male female residential extendee "
            "cy 2026 opcr indicators metadata"
        ),
        verified_answer=(
            "DOH-TRCLU's authorized residential bed capacity is 106 beds (100 Male, 6 Female). "
            "Under the CY 2026 OPCR Indicators Metadata, a Residential Extendee is a PWUD enrolled in "
            "the Residential Program who exceeded 12 months (>365 days) without completing the program "
            "by the rating period."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-fact-ccf-prefixes",
        title="TRCLU Client Casefile Folder (CCF) Code Prefixes",
        entry_type="fact",
        question_pattern="ccf client casefile folder prefix prefixes 01 02 03 04 05 format code",
        verified_answer=(
            "Official TRCLU CCF number prefixes (`PP-YYYY-MM-NNN[M/F]`): 01 = Outpatient Program (OPD), "
            "02 = Aftercare Program (ACP), 03 = Residential Program (with M = Male Dorm, F = Female Dorm), "
            "04 = Medical Detoxification (MedDetox), 05 = Alcohol Brief Intervention Program (ABI/ABIP), "
            "and unprefixed `YYYY-MM-NNN` = Drug Dependency Examination (DDE) Assessment."
        ),
    ),
    BuiltinKnowledgeSpec(
        id="builtin-fact-center-profile-vmv",
        title="DOH-TRCLU Profile, Chief of Hospital, Vision, Mission & Core Values",
        entry_type="fact",
        question_pattern=(
            "chief of hospital marvin munar address contact number email vision mission core values "
            "compassion rectitude teamwork doh-trclu"
        ),
        verified_answer=(
            "DOH – San Fernando La Union Treatment and Rehabilitation Center (DOH-TRCLU), led by Chief of "
            "Hospital III Dr. Marvin F. Munar, MD, MDM, FPAFP, is located at RMC Compound, Parian, "
            "San Fernando City, La Union 2500 (Tel: (072) 619-6272 | Mobile: +63 9171143562 | Email: "
            "oh@trclu.doh.gov.ph). Vision: 'A prime TRC in Northern Luzon providing collaborative healthcare "
            "for substance dependents and vulnerable by 2029.' Mission: 'We Transform and Reach Communities, "
            "towards a sustainable and inclusive treatment and rehabilitative care.' Core Values: "
            "Compassion, Rectitude, and Teamwork."
        ),
    ),
)


def seed_builtin_verified_rules(db: Session) -> int:
    """Idempotently inserts built-in DOH-TRCLU verified rules/facts without overwriting Admin edits."""
    inserted = 0
    try:
        existing_ids = {
            str(row[0])
            for row in db.query(VerifiedKnowledge.id).all()
            if row and row[0]
        }
        existing_titles = {
            str(row[0]).strip().lower()
            for row in db.query(VerifiedKnowledge.title).all()
            if row and row[0]
        }
        for spec in BUILTIN_VERIFIED_RULES:
            if spec.id in existing_ids or spec.title.strip().lower() in existing_titles:
                continue
            db.add(
                VerifiedKnowledge(
                    id=spec.id,
                    title=spec.title,
                    entry_type=spec.entry_type,
                    question_pattern=spec.question_pattern,
                    wrong_answer=spec.wrong_answer,
                    verified_answer=spec.verified_answer,
                    workbook_scope=spec.workbook_scope,
                    access_scope=spec.access_scope,
                    is_pinned=spec.is_pinned,
                    is_active=True,
                    created_by="system:builtin",
                    updated_by="system:builtin",
                )
            )
            inserted += 1
        if inserted > 0:
            db.commit()
            logger.info("Seeded %d built-in DOH-TRCLU verified rules/facts.", inserted)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.warning("Built-in verified rules seeding skipped: %s", type(exc).__name__)
    return inserted
