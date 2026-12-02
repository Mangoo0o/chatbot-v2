"""Domain knowledge base and document retriever for HAMAKA and DOH-TRCLU reference documents."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
import threading
from types import MappingProxyType

from app.ml_feedback_service import ml_feedback_service
from app.semantic_rag import (
    has_semantic_domain_intent,
    rank_corpus_sections_semantically,
    tokenize_with_concepts,
    warm_corpus_sparse_index,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CorpusSection:
    """Immutable reference document section loaded from reference_corpus.json."""

    id: str
    source: str
    title: str
    keywords: str
    content: str

HAMAKA_IDENTITY_LINE = (
    "You are HAMAKA, an AI-powered chatbot developed for the Treatment and "
    "Rehabilitation Center – La Union (TRCLU) as a capstone project under the "
    "Development Academy of the Philippines (DAP) National Capability-Building "
    "Program on Artificial Intelligence (AI CAPB) by Mr. Celestino Jerome B. "
    "Picar, Statistician II."
)

HAMAKA_PROJECT_KNOWLEDGE = """[ABOUT HAMAKA & DOH-TRCLU OFFICIAL REFERENCE KNOWLEDGE BASE]:
I. HAMAKA RATIONALE, ORIGIN & OBJECTIVES:
- Program & Creator: Under the Development Academy of the Philippines (DAP) flagship National Capability-Building Program on Artificial Intelligence (AI CAPB), Mr. Celestino Jerome B. Picar, Statistician II, qualified as a scholar and developed HAMAKA as his capstone project applying AI to a real operational challenge at the Treatment and Rehabilitation Center – La Union (TRCLU).
- Purpose: HAMAKA automates client and patient information management, monitors services availed and attendance, consolidates daily census forms into a single source of truth, and provides assessment, analysis, and recommendations for clients, patients, program managers, and top management at TRCLU.
- Name Origin & Symbolism: Named after the Ilocano term "hamaka" (also spelled "amaka"), an indigenous hammock-stretcher made from a sturdy cloth/blanket tied to a bamboo pole used in the Cordilleras and La Union to carry the sick, elderly, and pregnant women across rugged mountain trails — symbolizing the community coming together to carry someone until they can stand on their own feet.
- General Objective: To develop HAMAKA, an AI-powered chatbot that automates the management and monitoring of client and patient information, services availed, and attendance, and consolidates multiple daily census forms from different sections into a single source of truth, providing accurate, real-time, and consolidated information for assessment, analysis, recommendations, and evidence-based decision-making in TRCLU.
- Specific Objectives:
  1. Automate validation and retrieval of client/patient information via chat query, eliminating repeated encoding across sections.
  2. Generate automated, consolidated census and periodic reports for strategic planning and continuous quality improvement.
  3. Provide tailored assessment, analysis, and recommendations for TRCLU patients and personnel.
  4. Reduce administrative workload on direct-care staff so they can focus on case assessment, intervention, and client care.
  5. Improve data accessibility, accuracy, efficiency, transparency, and service delivery quality in TRCLU.
- HAMAKA's 5 Core Digital & AI Services:
  1. Automated Client & Patient Information Lookup & Validation
  2. Real-Time Service & Attendance Monitoring
  3. Single-Source-of-Truth Daily Census Consolidation
  4. Automated Census & Periodic Report Generation
  5. Tailored Assessment, Analysis & Recommendations

II. DOH-TRCLU INSTITUTIONAL PROFILE (CITIZEN'S CHARTER 2026):
- Official Name: Department of Health – San Fernando La Union Treatment and Rehabilitation Center (DOH-TRCLU / DOH-SFLU TRC)
- Address & Contact: RMC Compound, Parian, San Fernando City, La Union 2500 | Tel: (072) 619-6272 | Mobile: +63 9171143562 | Email: oh@trclu.doh.gov.ph
- Chief of Hospital III: Dr. Marvin F. Munar, MD, MDM, FPAFP
- Mandate: Executive Order No. 273 (transferring operation of government Drug Treatment and Rehabilitation Centers nationwide to DOH) and Article VIII, Section 76 of Republic Act No. 9165 ("Comprehensive Dangerous Drugs Act of 2002"), mandating DOH to regulate, oversee, and monitor all drug rehabilitation, intervention, aftercare, and follow-up programs and DATRC operations nationwide.
- Vision: "A prime TRC in Northern Luzon providing collaborative healthcare for substance dependents and vulnerable by 2029."
- Mission: "We Transform and Reach Communities, towards a sustainable and inclusive treatment and rehabilitative care."
  Commitments: (1) Pursue a health-oriented approach to care for PWUDs, their families, and support groups across healthy settings; (2) Promote an excellent quality management system through good governance; (3) Ensure relevance in the era of Universal Health Care (UHC).
- Core Values:
  1. Compassion – Promote human dignity while preserving quality of life through the delivery of quality health services with empathy and generosity.
  2. Rectitude – Uphold social justice while striving for integrity, responsibility, and regularity in the Center's operations toward sustainable and inclusive treatment and rehabilitative care.
  3. Teamwork – Collaborate with a goal-oriented attitude towards the provision of collaborative healthcare transforming and reaching communities.

III. DOH-TRCLU 2026 UPDATED PRICELIST OF PROGRAMS, SERVICES & CERTIFICATES (UPDATED-PRICELIST-2026-2-NEW.pdf):
A. Programs (Fees in PHP / ₱):
  - Admission to Inception Phase Area (IPA) (14 Days, inclusive of Psychological Test, Admission Kit): ₱1,900.00
  - Formal Rehabilitation (6 months up to 1 year, inclusive of Psychotherapeutic Activities, Admission Kit, Utilities, and Board & Lodging): ₱17,500.00 / month
  - Out-Patient Program (Livelihood): ₱5,460.00
  - Aftercare Program (inclusive of Psychological Management, Vocational and Livelihood): ₱9,750.00
  - Alcohol Brief Intervention Program (ABIP): ₱2,000.00
  - Drug-Free Workplace Program (inclusive of Psychological Counselling and Drug Test): ₱1,000.00
B. Services (Fees in PHP / ₱):
  - Drug Dependency Examination (DDE): ₱1,000.00
  - Drug Test: ₱250.00
  - Medical Consultation (Generalist): ₱650.00
  - Medical Consultation (Generalist) with Transportation Services: ₱850.00
  - Medical Consultation (Specialist): ₱850.00
  - Medical Consultation (Specialist/Generalist) with Transportation Services: ₱1,050.00
  - Psychological Counselling (Face to Face): ₱1,700.00
  - Psychological Counselling (Online Service): ₱750.00
  - Psychological Test: ₱700.00
  - Emergency Room: ₱650.00
  - Ambulance Conduction (first 15km back and forth, plus additional ₱50.00 per km): ₱800.00 (+ ₱50.00/km beyond 15km)
C. Certificates & Others (Fees in PHP / ₱):
  - Drug Dependency Examination (DDE) Certificate: ₱100.00
  - Clinical Abstract: ₱200.00
  - Certificate of Treatment and Rehabilitation: ₱100.00
  - Medical Certificate: ₱100.00
  - Certified True Copy (CTC): ₱50.00
  - Additional fee per document if request is sent through registered mail: ₱50.00
D. Pricelist Signatories:
  - Prepared by: Lee Ann C. Lambogon (Secretariat)
  - Approved by: Cristine Caasi (Chairperson), Marjorie Amkinit (Vice-Chairperson), Mildred Mangaoang (Member), Jolina Hilado (Member), Pergie Honey Austria (Member).

IV. DATA ANALYTICS (DA) AND KNOWLEDGE MANAGEMENT GROUP (KMG) GUIDELINES (ISO 9001:2015):
- Document Control: Revision 0 established by Process Owner Celestino Jerome B. Picar; Revision 1 (Partial, pages 4–7) by Process Owner Lucky Jay T. Untalasco (HIMS) — converted DA Committee to a Role (3.3 & 5.1.1), updated Daily Census Form submission guideline (5.2.5), changed Weekly/Monthly report to Periodic Report (5.3), and added Knowledge Management (5.5). Verified by Jeomar G. Balao-as (ISO Facilitator); Approved by Dr. Marvin F. Munar (Chief of Hospital III).
- Key Definitions:
  - Caseload Managers (3.1): Trained Social Welfare Officers (SWO) and Health Program Officers (HPO) in TRD overseeing comprehensive DOH-prescribed care.
  - Census (3.2): Count of patients present at a specific cut-off time on any given day.
  - Data Analytics (DA, 3.3): Function designated by Center Chief (with HIMS acting as official DA) to initiate, facilitate, monitor, and analyze statistics; serves as a Data User.
  - Data Analytics Google Drive Folder (DAGDF, 3.4): Official data bank of DA.
  - Daily Census Forms (DCF, 3.5): Tool developed by DA to collect daily patient data and generate reports; serves as Data Providers' official exit document at end of shift.
  - Data Providers (DP, 3.6): TRCLU employees (Caseload Managers and Process Owners) tasked with entering data into DCFs.
  - Knowledge Management Group (KMG, 3.9): Institutional committee (created Jan 22, 2026) that verifies, audits, and recommends policies/processes to improve TRCLU services.
  - Patients vs. Clients (3.10): "Patients" refer to individuals in medical detoxification and residential programs; "Clients" refer to individuals in other programs (outpatient, aftercare, etc.).
- Key Operational Rules & Timelines:
  - DCF Encoding & Submission: DPs encode DCF entries before the end of their shift (Shifts 7AM–7PM, 7AM–3PM, 11AM–7PM encode in the 7AM–7PM window; Shifts 3PM–11PM, 7PM–7AM, 1PM–9PM encode in the 7PM–7AM window; if overlapping, time service is rendered prevails). Hard copy of DCFs submitted to Office of the Center Chief every Wednesday at 8:30 AM. Once signed, no information on DCFs may be altered or deleted.
  - Discrepancy Escalation: DA monitors accuracy via Data Entries Monitoring Form. Discrepancies must be resolved by concerned personnel/division chief within 1 day; if unresolved, DA sends a formal escalation letter copied to Division Chief, HIMS, and Center Chief granting 2 additional working days before recommending disciplinary action.
  - Power/Internet Interruption Grace Period: Interruption within 1 week -> 3 days to accomplish; Interruption of 2 weeks or more -> 1 week to accomplish.
  - Consolidated Periodic Census Reports: Submitted by the 10th day of the succeeding month and uploaded to DAGDF once signed (7 working days allotted for unsubmitted/uncorrected reports before disciplinary recommendation).
  - Official Statistics Google Sheet & Data Bank: Comprises DCFs, DAGDF, and Official Statistics Google Sheet (updated by DA by the 15th day of the succeeding month; strictly confidential).
  - KMG Audit Reports: Submitted to Center Chief within 5 working days of audit completion; implementation follows Citizen's Charter complexity timelines (Simple, Complex, Highly Technical); archived in the Planning Unit.

V. CY 2026 OPCR INDICATORS METADATA (DO 2023-0084, DM 2025-0540, DM 2026-0091 FOR DATRCs):
A. Annex 6 — Drug Abuse Treatment and Rehabilitation Center (DATRC) Core Indicators (4 Core Indicators):
  1. Percentage of technical assistance (TA) requests responded to within prescribed timeline:
     - Target: 100% | Formula: (TA written requests acted upon / Total TA written requests received) x 100%
     - Prescribed Timelines: Simple = 3 working days; Complex = 7 working days; Highly Technical = 20 working days.
     - Rating Scale: Efficiency 5 = 100%, 2 = <100%; Timeliness 5 = within timeline, 2 = beyond timeline.
  2. Percent of in-patients, out-patients and aftercare drug abuse cases managed:
     - Target: 100% | Formula: [Inpatient (Num) + Outpatient (Num) + Aftercare (Num)] x 100 / [Inpatient (Den) + Outpatient (Den) + Aftercare (Den)]
     - Inpatient Services: Prescribed (1. Medical, 2. Psychiatric, 3. Dental, 4. Psychological, 5. Social, 6. Referral [Medical, Psychiatric, Livelihood, Social, Legal], 7. Spiritual/Religious, 8. Sports/Recreation, 9. Residential & House Care [Dietary & Dormitory], 10. Aftercare & Follow-up) + Optional Support (DDE, Placement, Volunteer, Educational, Detoxification).
     - Outpatient Services (mild to moderate dependency): Prescribed (1. Screening, Assessment & DDE, 2. Medical & Mental Health Assessment, 3. Structured Outpatient Modalities) + Optional Support (Drug Testing Lab, Psychiatric, HIV Prevention Education, Community Reinforcement Approach, Multi-dimensional Family/Social Networking).
     - Aftercare Services: Main (1. Medical & Mental Health Management, 2. Structured Aftercare Modalities, 3. Skills & Vocational Training, 4. Spiritual Enhancement, 5. Individual Coaching, 6. Recreational, 7. Social & Psychological, 8. Family Support, 9. Referral, 10. Outreach) + Optional Services.
     - Rating Scale: 5 = 100%, 4 = 95.01–99.99%, 3 = 80–95%, 2 = 50–79.99%, 1 = <=50%.
  3. Drug Abuse Treatment Completion Rate:
     - Target: 85.8% | Formula: (Total PWUDs who completed primary treatment within rating period) / (Carry over from previous year + newly admitted PWUDs before rating period) x 100%
     - Definitions: Primary Treatment Program Completion = minimum 6 months to maximum 12 months in residential facility; Carry Over PWUDs = completed within rating period after >12 months enrollment; Extendees = enrolled within 12 months who had not completed the 12-month program; Outpatients =clients who did not attend sessions for more than 3 months are considered Drop Out or Discharged.
     - Rating Scale: 5 = >=130% of target, 4 = 115–129%, 3 = 100–114%, 2 = 51–99%, 1 = <=50%.
  4. Percent of drug awareness activities conducted within the rating period:
     - Target: 100% of WFP target (excludes activities for DATRC's own patients/families or external agency requests) | Rating Scale: 5 = >=130% of target, 4 = 115–129%, 3 = 100–114%, 2 = 51–99%, 1 = <=50%.
B. Annex 7 — CY 2026 OPCR Support Indicators (All DOH Units / DATRCs):
  1. FY 2026 Current Budget Utilization Rate (MOOE + CO net of PS):
     - Obligation (OBUR) Target: 95% cumulative (5 = 99–100%, 4 = 90–98.99%, 3 = 80–89.99%, 2 = 50.01–79.99%, 1 = <=50%).
     - Disbursement (DBUR) Target: 85% office-set (5 = 96–100%, 4 = 85–95.99%, 3 = 75–84.99%, 2 = 50–74.99%, 1 = <=49.99%). SAA issuance cutoff: March 31, 2026 (DM 2024-0475).
  2. FY 2025 Continuing Appropriations (CONAP) Utilization Rate:
     - Obligation Targets: MOOE 100% by March 31, 2026 (Q1, DM 2026-0073); CO except HFEP 100% by Dec 31, 2026 (DO 2026-0005); HFEP 100% by Jan 31, 2026. Disbursement (DBUR) Target: 90% office-set.
  3. Percent of internal staff provided with at least one (1) Learning and Development Intervention (LDI):
     - Target: 100% cumulative based on HHRDB-approved LD Plan (each employee counted once; JO/COS incur no cost to Government).
  4. Percent of other cross-cutting requirements complied within prescribed timeline:
     - (a) IQA/EQA Non-conformities (Request for Action / RFA) closed: Target 100% (Timeliness per DOH-QP-03: 15 working days for Correction, 60 working days for Corrective Action; Efficiency 5 = 85–100% closed).
     - (b) Percent of concerns closed (CART Secretariat / 8888 / CCB / PACE / ARTA): Target 100% (5 = 100%).
     - (c) Percent of COA Audit Recommendations (2025 CAAR & prior years) fully implemented: Target 80% in Q3 (5 = 100%, 4 = 95.01–99%, 3 = 80–95%, 2 = 50–79.99%, 1 = <=50%).
     - (d) Percent of received FOI requests responded to within prescribed timeline (EO No. 2 s. 2016): Target 100% (15 working days for simple requests; 20 working days extension for complex requests; Timeliness 2 = 36 working days and beyond).
     - (e) Percent of all documents/requests processed within Citizen's Charter timeline (RA 11032): Target 100% (Simple = max 3 working days, Complex = max 7 working days, Highly Technical = max 20 working days).
     - (f) Percent of Internal Audit Service (IAS) Recommendations fully implemented: Target 80% annual (45 calendar days compliance window; 5 = 90–100%, 4 = 80–89%, 3 = 70–79%, 2 = 50–69%, 1 = <50%).
  5. Percent of vacant positions filled within prescribed timelines with 100% CSC-attested appointment:
     - Target: 80% cumulative (reported semi-annually Q2 & Q4; excludes 3rd-level officials; Timeliness: 5 = filled within 4 months, 4 = 5 months, 3 = 6 months, 2 = 7 months, 1 = >=8 months).
  6. Percent of submission of indicative PPMP (Early Procurement Activity / EPA): Target 100% (Q2 Pre-NEP & Q4 NEP; Central Office units).
  7. Percent of Procurement Requests (PR/TOR/SOW) completely submitted on time: Target 100% (Q3; Central Office units).

VI. ARTA MC NO. 2023-05 — HARMONIZED CLIENT SATISFACTION MEASUREMENT (CSM) GUIDELINES:
- Issued 08 June 2023 (amending ARTA MC 2022-005); signed by Usec. Gerald G. Divinagracia and Sec. Ernesto V. Perez.
- Citizen's Charter Questions: CC1 (Awareness, options 1–4), CC2 (Visibility, options 1–5), CC3 (Helpfulness, options 1–4).
- 8 Service Quality Dimensions (SQD1–SQD8) + SQD0 (Overall Satisfaction):
  - SQD0: Overall Satisfaction | SQD1: Responsiveness | SQD2: Reliability | SQD3: Access and Facilities | SQD4: Communication | SQD5: Costs | SQD6: Integrity ("walang palakasan" on-site / online security) | SQD7: Assurance (courteous & helpful staff / quick online support) | SQD8: Outcome.
- Overall CSM Score Formula:
  Overall Score = (Number of 'Strongly Agree' + Number of 'Agree') / (Total Number of Respondents - Number of 'N/A' answers) across SQD1–SQD8.
- Rating Scale & Agency Target (Minimum 80% Satisfactory):
  - Below 60.0% = Poor | 60.0%–79.9% = Fair | 80.0%–89.9% = Satisfactory | 90.0%–94.9% = Very Satisfactory | 95.0%–100% = Outstanding.

VII. CITIZEN'S CHARTER 2026 SERVICE DIRECTORY (25 EXTERNAL & 12 INTERNAL SERVICES) & MANUAL BOOK II (28 PROCEDURES):
- External Services (25): (1) Admission to Medical Detoxification [3–15 days, Complex, Medical Section, Drug Test ₱250], (2) Admission to Residential Treatment & Rehabilitation Program, (3) Availment of Client Social Classification & Re-Classification [MSWD], (4) Counseling & Psychotherapy (Non-Urgent) [₱1,700 F2F / ₱750 Online], (5) Drug Dependency Examination (DDE) [₱1,000], (6) Drug Testing [₱250, 2 hrs], (7) Electronic-Payment of Fees, (8) Medical Consultation (Non-Severe) [₱650 Generalist / ₱850 Specialist], (9) Medical Consultation (Severe / ER) [₱650], (10) Nutrition Assessment & Counseling, (11) Psychological Evaluation [₱700], (12) Virtual DDE, (13) Cash Operations (Collection), (14) Cash Operations (Disbursement), (15) Discharge from Medical Detoxification, (16) Discharge from Aftercare Program, (17) Discharge from Outpatient Program, (18) Discharge from Residential Program, (19) Dispensing of Drugs & Medicines (External), (20) Enrollment to Aftercare Program [₱9,750], (21) Enrollment to Alcoholism Brief Intervention Program (ABIP) [₱2,000], (22) Enrollment to Out-Patient Program [₱5,460], (23) Request for Billing Statement, (24) Issuance of Certificate for Treatment Services [DDE Cert ₱100, Clinical Abstract ₱200, Treatment Cert ₱100, Medical Cert ₱100, CTC ₱50, Registered Mail +₱50], (25) Request for Data (FOI) & Response to Technical Assistance.
- Internal Services (12): (1) Approval of Purchase Request (PR), (2) Internal Medical Consultation, (3) Internal Telemedicine Consultation, (4) Conference Room Reservation, (5) Corrective Maintenance (GSS), (6) Corrective Maintenance (ICTS), (7) Internal Dispensing of Drugs & Medicines, (8) Issuance & Preparation of HR Related Documents, (9) Internal Medical Certificate, (10) Leave Administration [HRMS: 2 Working Days, 35 Minutes], (11) Transport Request Process [GSS: 20 Minutes], (12) Receiving of RIS & Releasing of Stocks [MMS: 1 Working Day, 7 Hours, 59 Minutes].
- Operations Manual Book II (28 Procedures):
  - Finance and Administrative Division (FAD I–XVI): I. Accounting Control, II. Billing Control, III. Budget Control, IV. Collection & Remittance Control, V. Control of External Providers, VI. Customer Satisfaction, VII. Disbursement Control, VIII. Human Resource Management, IX. Learning & Development, X. Legal Control, XI. Records Management, XII. PACD Control, XIII. PhilHealth Claims Control, XIV. Procurement Control, XV. Warehouse Control, XVI. Maintenance Program.
  - Treatment and Rehabilitation Division (TRD I–XII): I. Medical Services, II. Nursing Services, III. Clinical Laboratory Services, IV. Psychological Services, V. Social Welfare Services Control, VI. Dietary Control, VII. Dormitory Management, VIII. OPD Treatment & Rehabilitation Service, IX. Aftercare Program & Reintegration, X. Residential Treatment & Rehabilitation Program, XI. Treatment & Rehabilitation Modalities (Therapeutic Community / TC, Hazelden-Minnesota, Spiritual, Family, Livelihood), XII. Support Services (Optional).

VIII. DAILY CENSUS AND INSTITUTIONAL DATABASES DIRECTORY (About Daily Census and Other Data Bases.docx):
A. Official Terminology Distinction (CRITICAL):
  - Clients: Refers to individuals availing services in TRC aside from medical detoxification and residential program (e.g., DDE, OPD, ACP, ABIP, PCSU/KONSULTA, Laboratory/DFW, Patient Navigation).
  - Patients: Refers to individuals availing Medical Detoxification (MedDetox) and Residential Program (Res) (e.g., Form 4 v2 – Residential and Form 1 MedDetox admissions).
B. System Workflow Overview & Database Connections Pipeline:
  1. Pre-TRC Stage: Client entry, satisfaction tracking, and navigation are logged through SubCART Monitoring Tool (CSM rating & concerns at PACD) and Form 5 – Patient Navigation (phone, email, text, walk-in).
  2. Classification Branching:
     - Non-PWUDs: Routed directly from Pre-TRC to Services — specifically Form 2 – KONSULTA (PCSU) and Form 6 – DFW v2 (Laboratory).
     - PWUDs: Proceed from Pre-TRC to Registrations of PWUDs.
  3. Registrations of PWUDs Stage: Client intake, vital signs, admissions, and medical detoxification are documented in Form 1 – ER (ER, Admission, MedDetox) by the Nurse-on-Duty (NOD) and Medical Doctor, and encoded by HIMS into the master PWUDs Dashboard (issuing Registration Number and Client Casefile Folder / CCF Number) before advancing to Services.
  4. Services Stage: PWUDs are tracked through Form 3 – OPD/AP (OPD, ACP, ABIP weekly session/attendance log) or Form 4 v2 – Residential (daily service report for residential patients from enrollment to discharge), with cross-referrals occurring as needed between treatment programs and Form 2 (PCSU/KONSULTA) or Form 6 (Laboratory/DFW).
  5. Supplementary As-Needed Workflows:
     - Internal Monitoring: Form 2 (PCSU) links to PWUDs List – Full Name & Birthday (Yakap Checking / YAKAP Enlistment) alongside the Pharmacy Dashboard.
     - Social Services: Clients/patients availing discounts or financial assistance (including MAIFIP funds) are referred to Social Services (Social Classification database, reconciled monthly by MSWS and BCOS).
  6. Graduation & CCF Monitoring: Once PWUDs complete treatment and graduate, their status is updated back in the PWUDs Dashboard and routed to Internal Monitoring Folders for CCF Monitoring (HIMS).
  7. Case Management & Public Health: Case Managers Decking tracks assigned Case Managers per enrolled client/patient; Public Health (PHU Activities dashboard) operates independently alongside the clinical and administrative pipeline.
C. Directory of the 14 Institutional Databases, Census Forms & Monitoring Tools:
  1. PWUDs Dashboard: Master database of sensitive client/patient info tracking length of stay, current status, and DDE results. Scope: DDE, OPD, ACP, ABIP clients + Res, MedDetox patients. Process: HIMS verifies identity/requirements, encodes data, and issues Registration No. & CCF No. Access: HIMS personnel and Legal Officers only. Request Protocol: Case Managers, Nurses, and Medical Doctors upon approval of HIMS Head.
  2. SubCART Monitoring Tool (Reference: Terminologies.docx & ARTA MC 2023-05): CART monitoring tool evaluating service performance of the center, sections, and services via Client Satisfaction Measurement (CSM) across SQD0 (Overall Satisfaction), SQD1 (Responsiveness), SQD2 (Reliability), SQD3 (Access and Facilities), SQD4 (Communication), SQD5 (Cost), SQD6 (Integrity), SQD7 (Assurance), and SQD8 (Outcome) on the 1–5 Likert scale (5 Strongly Agree, 4 Agree, 3 Neither Agree nor Disagree, 2 Disagree, 1 Strongly Disagree), where CSM Rating = (Total clients rated 5 + Total clients rated 4) / Total number of clients in the given period. Scope: All entering clients/patients, sections/services utilized, SQD0–SQD8 ratings, and client concerns. Process: Accomplished CSM form dropped at PACD; PACD Officer encodes into SubCART. Access: PACD Officer, CART members, and Statistician. Request Protocol: All personnel may request their section's CSM rating; CART directly notifies concerned section of logged concerns.
  3. Form 1 – ER: Nursing tracking tool for admissions, registrations, ER cases, and MedDetox patients. Scope: DDE, OPD, ACP, ABIP, ER clients; Res & MedDetox patients; assessing NOD & Medical Doctor; MedDetox interventions. Process: Post-HIMS registration intake, vital signs, and brief ER interview by NOD & Medical Doctor to admit or defer. Access: Nurses and Statistician. Request Protocol: Medical Doctors as needed.
  4. Form 2 – KONSULTA: Official PCSU census database. Scope: All PCSU clients and services (PhilHealth Mental Health Package, Dental Package, First Patient Encounter / FPE checkups, follow-up checkups, MedDetox for methamphetamine-related cases), classified by client type (PWUDs vs. Non-PWUDs), affiliation (Government, Private, Individual), and PhilHealth enlistment status (Enlisted in Center, For Transfer, For Enrollment, No PhilHealth). Process: Encoded by PCSU admin staff upon navigation to PCSU. Access: PCSU personnel and Statistician. Request Protocol: Medical Doctors as needed.
  5. Form 3 – OPD/AP: Weekly reporting and attendance log for OPD, ACP, and ABIP clients. Scope: All services provided during OPD, ACP, or ABIP sessions + client attendance records. Process: Enrolled clients attend scheduled sessions and receive metadata-defined services logged by CMs. Access: All Case Managers (CMs) assigned to OPD, ACP, and ABIP. Request Protocol: Direct patient care personnel, subject to approval of respective Section Head and Statistician.
  6. Form 4 v2 – Residential (Connected as Form 4 - Residential): Daily service report for the Residential Program. Scope: All daily services provided to residential patients (Location: Male/Female Dormitory; Phase: IPA/Senior Phase; Time of Duty shifts; Date Admitted; Dorm Stay; Expected Graduation Day = Date Admitted + 365; Services A–P). Process: Residential Program CMs encode all services rendered to each patient daily from enrollment through discharge. Access: All Residential Program CMs. Request Protocol: Direct patient care personnel, subject to approval of respective Section Head and Statistician.
  7. Form 5 – Patient Navigation: Daily log of patients and clients navigated to the center. Scope: All actual TRD patients and clients navigated via phone call, email, text message, or walk-in. Process: At end of shift, NOD logs phone inquiries into Form 5; Statistician consolidates data from Form 1 and Form 3 into Form 5. Access: Patient Navigation personnel, Nurses, and Statistician. Request Protocol: Direct patient care personnel, subject to approval of Patient Navigation Head and Statistician.
  8. Form 6 – DFW v2: Daily census report for Laboratory Section and Drug-Free Workplace (DFW) initiative. Scope: All clients/patients undergoing drug testing — DFW (agency, association, or private affiliation) vs. Non-DFW (PWUD, employment applicant, or TRC OJT). Process: Accomplished by Laboratory Section staff at end of each workday. Access: Laboratory Section staff and Statistician. Request Protocol: Direct patient care personnel and Billing Section, subject to approval of Patient Navigation Head and Statistician.
  9. PHU Activities: Public Health Unit (PHU) activities and outreach census dashboard. Scope: Drug prevention campaigns, health promotion advocacy, and technical assistance conducted/endorsed by PHU. Process: Regularly updated by PHU personnel. Access: PHU personnel. Request Protocol: Open to all center personnel upon request.
  10. Social Classification: Data reconciliation database between Medical Social Welfare Section (MSWS) and Billing and Cash Operations Section (BCOS). Scope: All availed services, client/patient discount tier classifications, and charges covered under MAIFIP funds. Process: Updated by MSWS after social classification; reconciled monthly by MSWS and BCOS. Access: MSWS and BCOS personnel. Request Protocol: MSWS, BCOS, and Section Heads of Accounting, Budget, and Laboratory.
  11. PWUDs List – Full Name & Birthday (Yakap Checking): Reference database of enrolled PWUDs used by PCSU to verify official center enlistment. Scope: Full names, birthdates, and Yakap enlistment statuses of enrolled clients and patients. Process: Maintained by Statistician; verified by PCSU. Access: Statistician and PCSU personnel. Request Protocol: PCSU, MSWS, BCOS, Accounting Section, and Budget Section.
  12. CCF Monitoring: Tracking database for program graduates and Client Casefile Folder (CCF) status. Scope: Program graduates, discharge dates, and dates of CCF submission, review, and certification of completeness. Process: Regularly updated by HIMS as casefiles move through review and certification. Access: HIMS personnel. Request Protocol: Case Managers and HIMS personnel.
  13. Pharmacy Dashboard: Inventory and dispensing database for the Pharmacy Unit under PCSU. Scope: Medicine inventory, drug categories, expiration dates, and dispensing logs. Process: Managed and updated regularly by Pharmacy Unit and PCSU personnel. Access: Pharmacy Unit and PCSU personnel. Request Protocol: BCOS, Accounting Section, and Budget Section.
  14. Case Managers Decking: Assignment database tracking enrolled clients/patients and their designated Case Managers. Scope: Enrolled clients/patients and assigned Case Manager. Process: Case Management team assigns a designated CM following enrollment and logs it. Access: Case Managers. Request Protocol: Personnel involved in direct patient care.
D. Quick Reference Acronyms:
  - ABIP = Alcohol Brief Intervention Program | ACP = Aftercare Program | BCOS = Billing and Cash Operations Section | CART = Committee on Anti-Red Tape | CCF = Client Casefile Folder | CM = Case Manager | CSM = Client Satisfaction Measurement | DDE = Drug Dependency Examination | DFW = Drug-Free Workplace | ER = Emergency Room | FPE = First Patient Encounter | HIMS = Health Information Management Section | MAIFIP = Medical Assistance to Indigent and Financially Incapacitated Patients | MedDetox = Medical Detoxification | MOA = Memorandum of Agreement | MSWS = Medical Social Welfare Section | NOD = Nurse-on-Duty | OJT = On-the-Job Trainee | OPD = Outpatient Program | PACD = Public Assistance and Complaints Desk | PCSU = Primary Care Services Unit | PHU = Public Health Unit | PIN = PhilHealth Identification Number | PWUD = Person Who Uses Drugs | RARA = Released Against Rehabilitation Advice | Res = Residential Program | SUD = Substance Use Disorder | TRC = Treatment and Rehabilitation Center | YAKAP = Yaman ng Kalusugan Program.

IX. TRC REFERENCE MANUAL: TERMINOLOGIES, DISCHARGED CLASSIFICATIONS, OCCUPANCY RATE & FORM DEFINITIONS (Terminologies.docx):
- Discharged (7 Official Exit Classifications):
  1. RARA (Released Against Rehabilitation Advice): PWUDs who leave the program prematurely due to external reasons (emergencies, family issues, personal/humanitarian concerns).
  2. Early Release: PWUDs released early due to medical or psychiatric complications/comorbidities, possibly referred to other facilities.
  3. Turned Over as per Court Order: PWUDs released and transferred to other agencies in compliance with a court mandate.
  4. Graduate: PWUDs who successfully completed their treatment program.
  5. Escape: PWUDs who left the center without authorization.
  6. Death: PWUDs who passed away due to illness, accident, suicide, or other causes while enrolled.
  7. Non-compliance: PWUDs unable to comply with the requirements of the outpatient treatment program.
- Occupancy Rate & Authorized Bed Capacity:
  - Formula: Occupancy Rate = [Total Daily Census for the Rating Period / (Authorized Bed Capacity x Number of Days in the Rating Period)] x 100
  - Authorized Capacity: TRC currently has 106 authorized beds (100 for males and 6 for females).
- Core Clinical Roles & Definitions:
  - Case Manager: Trained professional (typically a psychometrician or social worker) who assesses needs, coordinates care across providers, and connects the patient/family with recovery resources.
  - Drug Dependency Examination (DDE): Medical evaluation conducted by a DOH-Accredited Physician to determine the extent of substance use.
  - Non-PWUD Clients: Individuals availing TRC services who are not Persons Who Use Drugs.
  - Substance Use Disorder (SUD): Complex medical condition characterized by uncontrolled substance use despite harmful consequences.
- SubCART Citizen's Charter Metrics: CC1 = Awareness of TRC Citizen's Charter | CC2 = Visibility of TRC Citizen's Charter | CC3 = Usefulness of TRC Citizen's Charter.
- Form 1 – Emergency Room (ER): Emergency Case = condition requiring immediate clinical attention; Disposition = Managed (TRC directly provided medical assistance) vs. Referred — Intra-referral (referred internally to another unit within TRC) or Inter-referral (referred externally to/from an outside healthcare facility).
- Form 2 – Primary Care Services Unit (PCSU / YAKAP): Client = individual with a valid PhilHealth Identification Number (PIN) availing primary care at TRC; Affiliation = designated YAKAP provider; First Patient Encounter (FPE) = mandatory initial primary care visit charging First Tranche (initial 40% capitation payment worth PhP 680.00); Follow-up Checkup = subsequent consultation claiming Second Tranche (remaining 60% annual capitation payment); YAKAP Enlistment (Empanelment under Yaman ng Kalusugan Program) statuses: For Enlistment (active eligible PhilHealth member ready to be linked to a provider), For Enrollment (needs foundational PhilHealth registration), and For Transfer (moving registration from current YAKAP clinic to another accredited facility).
- Form 6 – Drug-Free Workplace (DFW) v2: DFW Clients = covered by an existing Memorandum of Agreement (MOA) or partnership with TRC (in-house or Remote Collection, where TRC personnel travel to the stakeholder's workplace/site for specimen collection); Non-DFW Clients = walk-in clients for pre-employment, OJT, or personal purposes.
- Social Classification: Indigent = clients experiencing extreme poverty and lacking financial means to secure basic life necessities.

X. CROSS-WORKSHEET RELATIONAL ARCHITECTURE, CCF PREFIX GRAMMAR & TAB TOPOLOGIES:
A. Relational Keys Linking TRCLU Spreadsheets:
  1. Registry No. / REGISTRY NUMBER (`YYYY-NNN`): Lifetime 1-to-1 HIMS person ID in `PWUDs Dashboard` (#1) and `CCF Monitoring -> Cabinet Locator` (#12), retained across multi-stage pathways (`DDE -> MedDetox -> Res -> ACP`, `DDE -> OPD -> ACP`, or `DDE -> MedDetox -> OPD + ABI`).
  2. Client Casefile No. / CCF (`[Prefix-]YYYY-MM-NNN[M/F]`): Per-program enrollment key linking `PWUDs Dashboard` (#1) <-> `CCF Monitoring` (#12): unprefixed `YYYY-MM-NNN` = DDE (`(Report) DDE`); `01-` = OPD (`(Report) OPD` <-> `OPD_RFM`); `02-` = ACP (`Report(ACP)` <-> `ACP_RFM`); `03-...M/F` = Residential (`M` = Male Dorm, `F` = Female Dorm; `(Report) Res` <-> `CCF Submission [INPATIENT]` <-> `Res_RFM`); `04-` = MedDetox; `05-` = ABI/ABIP.
  3. Split vs. Combined Name Joins: Split 4-column names in `PWUDs Dashboard`, `Social Class`, `SubCART`, and `Cabinet Locator` (`Final/Last Name`, `First Name`, `Middle Name`, `Extension`) join with combined `Last, First Middle Ext` names in `Form 2 - Yakap` (`NAME`), `Form 3 - OPD_ACP` (`NAME`), `Form 4 - Residential` (`Name`), and `CCF *_RFM` (`Client`).
B. Workbook Tab Topologies, Automated Formulas & Cross-Sheet Bridges:
  1. `PWUDs Dashboard` (#1 — 6 Tabs: `(Report) DDE`, `(Report) OPD`, `(Report) Res`, `Report(ACP)`, `(Report) MedDetox`, `(Report) ABI`): Formulas compute Age (`DATEDIF`), Stay (`=Discharge - Admission`), and Projected Graduation (`+183` 6m, `+365` 12m, `+548` 18m ACP). `Report(ACP)` `Primary TRD` tracks step-down origin (`From OPD`, `From Res`, `From Other Res`, `From Other OPD`); `Case Category` tracks `CM-PBA`, `CM-Compulsary`, `Voluntary`, and `Referral`.
  2. `SubCART Monitoring Tool` (#2 — 2 Tabs): `External` (citizen PACD surveys across `TRD`/`FAD`; `CLIENT TYPE`: `Mamamayan`, `Negosyo`, `Gobyerno`, `No Answer`) vs. `Internal` (staff services across `OCOH`/`FAD`), capturing `CC1–CC3` and `SQD0–SQD8`.
  3. `Form 2 - Yakap` (#4 — `Raw Sheet`): `If PWUD (OPD,RES,ACP)` bridges active PWUD cross-referrals (`OPD`, `Res`, `ACP`, `MedDetox`) vs. `None` (Non-PWUDs); `For Consultation/Check-up` tracks `FPE`, `Dental`, `Mental Health`, `MedDetox`; `ENLISTMENT` (`DEPENDENT`, `INDEPENDENT`, `CORPORATE`, `NONE`), `AFFILIATION` (`TRC-LU`, `OTHER HEALTH FACILITY`, `NO PHILHEALTH`, `NO YAKAP PROVIDER`), and `STATUS` (`NEWLY ENLISTED TO TRC`, `FOR ENLISTMENT` / clerical `FOR ENLISMENT`, `FOR TRANSFER`, `FOR ENROLLMENT`, `NO ACTION`).
  4. `Form 3 - OPD_ACP` (#5): Logs `PROGRAM` (`OPD`, `ACP`, `ABI`), `NATURE OF ENTRY` (`Walk-in`, `Scheduled`, `Patient Navigation` — linking upstream to `Form 5`), `FOR ACP PHASES` (`Phase 1`–`Phase 4`), `OPD/ACP SERVICES`, and `Attended` (`Attended` vs. `Did Not Attend`).
  5. `Form 4 - Residential` (#6): Tracks `Location` (`IPA 1st/2nd Floor`, `Male/Female Dormitory`, `Isolation`), `Phase` (`IPA`, `Junior Phase`, `Senior Phase`), `Expected Graduation Day` (`=Date Admitted + 365`), `Dorm Stay`, numeric OPCR services `(A) Medical`–`(P) Others`, plus duplicate formula echo columns disambiguated as `(Helper_2)`.
  6. `Social Class` (#10 — `Raw`): Reconciles 5 MSWS discount tiers (`Ind 100%`, `C3 75%`, `C2 50%`, `C1 25%`, `A Full Pay`) against `Price (Automated)`, `Charge to MAIFIP?` (`Yes`/`No`), and `Chargable to MAIFIP (Automated)`.
  7. `CCF Monitoring` (#12 — 5 Tabs, 3-Stage HIMS Pipeline): (1) `CCF Submission to HIMS` (3 horizontal blocks: `OPD`, `ACP`, `INPATIENT`), (2) `OPD_RFM`, `ACP_RFM`, `Res_RFM` (5-timestamp HIMS review loop per `Case Manager` & `HIMS Reviewer`), and (3) `Cabinet Locator` (3 horizontal blocks: `OPD`, `Residential`, `Aftercare and Reintegration Program` with `CABINET LOCATION` `OPD-*`/`Res-*`/`ACP-*` and `ISO` flags `X`/`N`/`S`)."""

_ABOUT_KEYWORDS: frozenset[str] = frozenset(
    {
        "hamaka",
        "amaka",
        "terminologies",
        "terminology",
        "rara",
        "released against rehabilitation advice",
        "early release",
        "turned over",
        "court order",
        "non-compliance",
        "non compliance",
        "discharged",
        "occupancy",
        "occupancy rate",
        "bed capacity",
        "authorized bed",
        "authorized beds",
        "authorized capacity",
        "106 beds",
        "cc1",
        "cc2",
        "cc3",
        "emergency case",
        "disposition",
        "intra-referral",
        "inter-referral",
        "intra referral",
        "inter referral",
        "first tranche",
        "second tranche",
        "tranche",
        "capitation",
        "680",
        "empanelment",
        "yaman ng kalusugan",
        "for enlistment",
        "for enrollment",
        "for transfer",
        "philhealth identification number",
        "philhealth pin",
        "moa",
        "memorandum of agreement",
        "non-dfw",
        "dfw clients",
        "remote collection",
        "indigent",
        "non-pwud",
        "sud",
        "substance use disorder",
        "psychometrician",
        "doh-accredited physician",
        "trclu",
        "trc",
        "dap",
        "capb",
        "capstone",
        "picar",
        "celestino",
        "jerome",
        "statistician",
        "untalasco",
        "munar",
        "balao-as",
        "lambogon",
        "caasi",
        "amkinit",
        "mangaoang",
        "hilado",
        "austria",
        "rationale",
        "objective",
        "objectives",
        "service",
        "services",
        "capabilities",
        "features",
        "what do you do",
        "how can you help",
        "meaning",
        "ilocano",
        "cordillera",
        "cordilleras",
        "la union",
        "hammock",
        "stretcher",
        "who are you",
        "what are you",
        "about you",
        "who made",
        "who created",
        "who built",
        "who developed",
        "your name",
        "your purpose",
        "your mission",
        "your goal",
        "your goals",
        "why hamaka",
        "mandate",
        "vision",
        "mission",
        "core values",
        "compassion",
        "rectitude",
        "teamwork",
        "ra 9165",
        "eo 273",
        "citizen",
        "charter",
        "pricelist",
        "price",
        "fee",
        "fees",
        "cost",
        "how much",
        "service rate",
        "service rates",
        "rehab rate",
        "rehab rates",
        "payment",
        "ipa",
        "inception phase",
        "formal rehabilitation",
        "outpatient",
        "out-patient",
        "opd",
        "aftercare",
        "abip",
        "alcohol brief",
        "drug-free workplace",
        "drug free workplace",
        "dde",
        "drug dependency examination",
        "drug test",
        "drug testing",
        "consultation",
        "counselling",
        "counseling",
        "psychological",
        "emergency room",
        "ambulance",
        "conduction",
        "clinical abstract",
        "certificate",
        "certified true copy",
        "ctc",
        "detox",
        "detoxification",
        "residential",
        "social classification",
        "nutrition",
        "billing",
        "foi",
        "freedom of information",
        "purchase request",
        "telemedicine",
        "conference room",
        "corrective maintenance",
        "leave administration",
        "transport request",
        "requisition and issue slip",
        "opcr",
        "ipcr",
        "spms",
        "datrc",
        "datrcs",
        "completion rate",
        "carry over",
        "extendee",
        "extendees",
        "obur",
        "dbur",
        "conap",
        "budget utilization",
        "ldi",
        "learning and development",
        "non-conformities",
        "nonconformities",
        "rfa",
        "request for action",
        "cart",
        "8888",
        "caar",
        "coa",
        "ias",
        "internal audit",
        "vacant positions",
        "ppmp",
        "epa",
        "early procurement",
        "zbb",
        "zero balance billing",
        "purokalusugan",
        "stunting",
        "immunized",
        "maifip",
        "malasakit",
        "arta",
        "mc 2023-05",
        "2023-05",
        "2022-005",
        "csm",
        "client satisfaction",
        "customer satisfaction",
        "sqd",
        "sqd0",
        "sqd1",
        "sqd2",
        "sqd3",
        "sqd4",
        "sqd5",
        "sqd6",
        "sqd7",
        "sqd8",
        "walang palakasan",
        "likert",
        "data analytics",
        "kmg",
        "knowledge management",
        "daily census form",
        "dcf",
        "dcfs",
        "dagdf",
        "data provider",
        "data providers",
        "caseload manager",
        "caseload managers",
        "periodic census",
        "manual",
        "book ii",
        "operations manual",
        "procedure",
        "procedures",
        "accounting control",
        "billing control",
        "budget control",
        "collection and remittance",
        "disbursement control",
        "records management",
        "pacd",
        "philhealth",
        "procurement control",
        "warehouse control",
        "nursing services",
        "laboratory services",
        "social welfare",
        "dietary",
        "dormitory",
        "therapeutic community",
        "modalities",
        "daily census",
        "institutional databases",
        "pwuds dashboard",
        "subcart",
        "subcart monitoring",
        "subchart",
        "subchart monitoring",
        "form 1",
        "form 2",
        "form 3",
        "form 4",
        "form 5",
        "form 6",
        "konsulta",
        "patient navigation",
        "dfw",
        "phu",
        "phu activities",
        "yakap",
        "yakap checking",
        "yakap enlistment",
        "ccf",
        "ccf monitoring",
        "casefile",
        "pharmacy dashboard",
        "case managers decking",
        "decking",
        "bcos",
        "msws",
        "fpe",
        "first patient encounter",
        "nod",
        "nurse-on-duty",
        "ojt",
        "pcsu",
        "pwud",
        "pwuds",
        "meddetox",
        "hims",
        "request protocol",
        "registry no",
        "registry number",
        "ccf prefix",
        "ccf prefixes",
        "primary trd",
        "opd_rfm",
        "acp_rfm",
        "res_rfm",
        "cabinet locator",
        "cabinet location",
        "social class",
        "discount tier",
        "discount tiers",
        "chargable to maifip",
        "charge to maifip",
        "cm-pba",
        "mamamayan",
        "negosyo",
        "gobyerno",
        "for acp phases",
        "nature of entry",
        "if pwud",
        "interconnection",
        "interconnections",
    }
)

_ABOUT_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(k) for k in sorted(_ABOUT_KEYWORDS, key=len, reverse=True)
    )
    + r")\b",
    re.IGNORECASE,
)

_CORPUS_PATH = Path(__file__).resolve().parent / "reference_corpus.json"
_CORPUS_CACHE: tuple[CorpusSection, ...] | None = None
_CORPUS_LOCK = threading.Lock()

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "from",
        "with",
        "what",
        "who",
        "how",
        "many",
        "much",
        "show",
        "list",
        "all",
        "are",
        "was",
        "were",
        "will",
        "can",
        "you",
        "this",
        "that",
        "have",
        "has",
        "had",
        "does",
        "there",
        "their",
        "they",
        "please",
        "give",
        "tell",
        "about",
        "what's",
        "whats",
        "explain",
        "define",
        "into",
        "onto",
        "under",
        "over",
        "when",
        "where",
        "which",
        "why",
        "ang",
        "mga",
        "para",
        "sa",
        "ng",
        "na",
        "ni",
        "kay",
        "po",
        "ba",
        "pa",
        "ko",
        "mo",
        "ito",
        "mula",
    }
)


def _parse_corpus_entries(raw: object) -> tuple[CorpusSection, ...]:
    """Validates and converts parsed JSON list entries into immutable CorpusSection objects."""
    if not isinstance(raw, list):
        logger.warning("Reference corpus JSON root is not a list.")
        return ()
    sections: list[CorpusSection] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        sections.append(
            CorpusSection(
                id=str(item.get("id") or ""),
                source=str(item.get("source") or "Reference Document"),
                title=str(item.get("title") or "Section"),
                keywords=str(item.get("keywords") or ""),
                content=str(item.get("content") or ""),
            )
        )
    return tuple(sections)


def _load_reference_corpus() -> tuple[CorpusSection, ...]:
    """Thread-safely loads and caches the 67-section TRCLU reference document corpus."""
    global _CORPUS_CACHE
    with _CORPUS_LOCK:
        if _CORPUS_CACHE is not None:
            return _CORPUS_CACHE
        if not _CORPUS_PATH.is_file():
            logger.warning("Reference corpus file not found at %s", _CORPUS_PATH)
            return ()
        try:
            raw = json.loads(_CORPUS_PATH.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load reference corpus: %s", exc)
            return ()
        _CORPUS_CACHE = _parse_corpus_entries(raw)
        return _CORPUS_CACHE


def is_about_hamaka_query(query: str) -> bool:
    """Returns True when the prompt asks about HAMAKA or any TRCLU reference document."""
    cleaned = query.strip()
    if not cleaned:
        return False
    return bool(_ABOUT_PATTERN.search(cleaned)) or has_semantic_domain_intent(cleaned)


def _score_corpus_section(sec: CorpusSection, tokens: list[str]) -> int:
    """Computes relevance score of a CorpusSection against tokenized query terms."""
    title_l = sec.title.lower()
    kw_l = sec.keywords.lower()
    content_l = sec.content.lower()
    score = 0
    for tok in tokens:
        if tok in title_l:
            score += 12
        if tok in kw_l:
            score += 8
        if tok in content_l:
            score += 2
    for i in range(len(tokens) - 1):
        bigram = f"{tokens[i]} {tokens[i + 1]}"
        if bigram in title_l or bigram in kw_l:
            score += 18
        elif bigram in content_l:
            score += 6
    return score


_TIME_ANSWER_Q_RE = re.compile(
    r"\b(?:when|deadline|cut[\s-]*off|schedule|time|what\s+time|what\s+day|hours)\b",
    re.IGNORECASE,
)
_TIME_ANSWER_BLOCK_RE = re.compile(
    r"\b(?:\d{1,2}:\d{2}\s*(?:am|pm)|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"deadline|cut[\s-]*off|every\s+\w+\s+day)\b",
    re.IGNORECASE,
)
_PRICE_ANSWER_Q_RE = re.compile(
    r"\b(?:how\s+much|fee|fees|price|cost|costs|rate|rates|pricelist|magkano|bayad)\b",
    re.IGNORECASE,
)
_PRICE_ANSWER_BLOCK_RE = re.compile(
    r"(?:₱|php\.?)\s*[\d,]+(?:\.\d{2})?|\b\d{1,3},\d{3}\.\d{2}\b",
    re.IGNORECASE,
)
_EXTRA_QUERY_STOPWORDS = frozenset(
    {
        "is", "are", "was", "were", "be", "been", "do", "does", "did",
        "can", "could", "would", "should", "to", "in", "on", "of", "at",
        "by", "as", "an", "or", "if", "it", "the", "and", "for", "from",
    }
)


def _split_excerpt_blocks(content: str, max_block_chars: int = 700) -> list[str]:
    """Splits a long reference document into logical paragraph/table blocks for focused window extraction."""
    raw_blocks = [b.strip() for b in re.split(r"\n{2,}", content) if b.strip()]
    blocks: list[str] = []
    for block in raw_blocks:
        if len(block) <= max_block_chars:
            blocks.append(block)
            continue
        lines = block.splitlines()
        buf: list[str] = []
        buf_len = 0
        for line in lines:
            if buf and buf_len + len(line) + 1 > max_block_chars:
                blocks.append("\n".join(buf))
                buf = [line]
                buf_len = len(line)
            else:
                buf.append(line)
                buf_len += len(line) + 1
        if buf:
            blocks.append("\n".join(buf))
    return blocks


def _extract_relevant_excerpt(
    content: str,
    tokens: list[str],
    max_chars: int,
    *,
    sec_title: str = "",
    sec_keywords: str = "",
    query: str = "",
) -> str:
    """Extracts the highest-relevance paragraph window(s) from a long document within `max_chars`."""
    if len(content) <= max_chars:
        return content
    if not tokens:
        return f"{content[:max_chars]}\n...[truncated]"

    blocks = _split_excerpt_blocks(content, max_block_chars=max(320, min(700, max_chars // 2)))
    if len(blocks) <= 1:
        return f"{content[:max_chars]}\n...[truncated]"

    unique_tokens = tuple(dict.fromkeys(tokens))
    meta_low = f"{sec_title} {sec_keywords}".lower()
    bigrams = tuple(
        (tokens[i], tokens[i + 1], f"{tokens[i]} {tokens[i + 1]}")
        for i in range(len(tokens) - 1)
    )
    wants_time_ans = bool(_TIME_ANSWER_Q_RE.search(query or ""))
    wants_price_ans = bool(_PRICE_ANSWER_Q_RE.search(query or ""))

    low_blocks = [b.lower() for b in blocks]
    num_blocks = len(low_blocks)
    tok_idf = {
        tok: math.log((num_blocks + 1.0) / (sum(1 for lb in low_blocks if tok in lb) + 1.0)) + 0.5
        for tok in unique_tokens
    }

    scored_blocks: list[tuple[float, int]] = []
    for idx, (block, low) in enumerate(zip(blocks, low_blocks)):
        score = 0.0
        for tok in unique_tokens:
            if tok in low:
                # Down-weight document-wide title/keyword terms so specific answer terms dominate
                weight = tok_idf[tok] * (1.0 if (meta_low and tok in meta_low) else 6.0)
                score += weight
        for t1, t2, bg in bigrams:
            if bg in low:
                if not (meta_low and t1 in meta_low and t2 in meta_low):
                    score += 3.0 * min(tok_idf[t1], tok_idf[t2])
        if wants_time_ans and _TIME_ANSWER_BLOCK_RE.search(block):
            score += 20.0
        if wants_price_ans and _PRICE_ANSWER_BLOCK_RE.search(block):
            score += 14.0
        if score > 0.0:
            # Mild lead-bias breaks ties toward the primary service opening rather than trailing pages
            score += 1.5 * (1.0 - (idx / max(num_blocks, 1)))
            scored_blocks.append((score, idx))

    if not scored_blocks:
        return f"{content[:max_chars]}\n...[truncated]"

    scored_blocks.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[int] = []
    chosen_set: set[int] = set()
    used_chars = 0

    def _try_add(b_idx: int) -> bool:
        nonlocal used_chars
        if b_idx < 0 or b_idx >= len(blocks) or b_idx in chosen_set:
            return False
        blen = len(blocks[b_idx]) + 6
        if chosen and used_chars + blen > max_chars:
            return False
        chosen.append(b_idx)
        chosen_set.add(b_idx)
        used_chars += blen
        return True

    # Preserve document opening header/title line if compact so context stays grounded
    if len(blocks[0]) <= max(240, max_chars // 5):
        _try_add(0)

    for _score, b_idx in scored_blocks:
        if not _try_add(b_idx):
            continue
        # Always pull the immediately following block when space allows so heading+checklist/table pairs stay intact
        _try_add(b_idx + 1)
        if used_chars >= max_chars * 0.92:
            break

    chosen.sort()
    parts: list[str] = []
    prev_idx: int | None = None
    for b_idx in chosen:
        if prev_idx is not None and b_idx > prev_idx + 1:
            parts.append("...")
        parts.append(blocks[b_idx])
        prev_idx = b_idx

    excerpt = "\n\n".join(parts)
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars].rstrip()
    return f"{excerpt}\n...[truncated]"


def warm_reference_corpus() -> int:
    """Pre-loads reference_corpus.json and primes its local BM25F index at startup with zero network calls."""
    corpus = _load_reference_corpus()
    return warm_corpus_sparse_index(corpus)


def retrieve_reference_context_with_ids(
    query: str,
    max_sections: int = 3,
    max_chars_per_section: int = 5500,
    *,
    allow_dense_embedding: bool = True,
) -> tuple[str, tuple[str, ...]]:
    """Retrieves highest-scoring reference excerpts with decisive-hit pruning and paragraph windowing."""
    tokens = [
        t
        for t in re.split(r"[^a-z0-9_-]+", query.strip().lower())
        if len(t) >= 2 and t not in _STOPWORDS and t not in _EXTRA_QUERY_STOPWORDS
    ]
    if not tokens:
        return "", ()
    corpus = _load_reference_corpus()
    lexical_scores = [_score_corpus_section(sec, tokens) for sec in corpus]
    scored = rank_corpus_sections_semantically(
        query=query,
        corpus=corpus,
        lexical_scores=lexical_scores,
        min_combined_score=8.0,
        allow_dense_embedding=allow_dense_embedding,
    )
    if not scored:
        return "", ()
    reranked = sorted(
        (
            (
                score * ml_feedback_service.get_corpus_bandit_multiplier(sec.id, query=query),
                idx,
                sec,
            )
            for score, idx, sec in scored
        ),
        key=lambda item: (-item[0], item[1]),
    )
    top_score, _top_idx, top_sec = reranked[0]
    if top_score >= 30.0:
        min_keep = top_score * 0.50
        reranked = [item for item in reranked if item[0] >= min_keep]
    # When #1 is a compact authoritative fact/table doc (e.g., Pricelist) covering the query, drop unrelated long docs
    if top_score >= 150.0 and len(reranked) > 1 and len(top_sec.content) <= 3000:
        top_hay = f"{top_sec.title} {top_sec.keywords} {top_sec.content}".lower()
        covered_ratio = sum(1 for t in tokens if t in top_hay) / max(len(tokens), 1)
        if covered_ratio >= 0.7:
            reranked = [
                item
                for item in reranked
                if item[2].source == top_sec.source or item[0] >= top_score * 0.92
            ]
    top_hits = reranked[:max_sections]
    blocks = [
        "[DETAILED EXCERPTS FROM OFFICIAL DOH-TRCLU REFERENCE DOCUMENTS (data_references/)]:"
    ]
    matched_ids: list[str] = []
    for _score, _idx, sec in top_hits:
        if sec.id:
            matched_ids.append(sec.id)
        body = _extract_relevant_excerpt(
            sec.content,
            tokens,
            max_chars_per_section,
            sec_title=sec.title,
            sec_keywords=sec.keywords,
            query=query,
        )
        blocks.append(f"\n--- Source: {sec.source} | {sec.title} ---\n{body}")
    return "\n".join(blocks), tuple(matched_ids)


def retrieve_reference_context(
    query: str,
    max_sections: int = 3,
    max_chars_per_section: int = 5500,
) -> str:
    """Retrieves highest-scoring full-text sections from reference_corpus.json using Hybrid Semantic Vector RAG."""
    return retrieve_reference_context_with_ids(
        query=query,
        max_sections=max_sections,
        max_chars_per_section=max_chars_per_section,
    )[0]


_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|kumusta|kamusta|yo)"
    r"(?:[,! ]+(?:hamaka|how\s+are\s+you|kumusta|kamusta))?|"
    r"thanks|thank\s+you|salamat|ok|okay|how\s+are\s+you|who\s+are\s+you)\b[!?. ]*$",
    re.IGNORECASE,
)

HAMAKA_CORE_BRIEF = (
    "[HAMAKA QUICK IDENTITY]:\n"
    '- Name Origin: Named after the Ilocano term "hamaka" (also "amaka"), an indigenous '
    "hammock-stretcher used in La Union and the Cordilleras to carry the sick until they can stand on their own.\n"
    '- Official TRC Terminology: "Patients" strictly refers to individuals availing Medical Detoxification '
    '(MedDetox) and Residential Program (Res); "Clients" refers to individuals availing all other TRC services '
    "(DDE, OPD, ACP, ABIP, PCSU/KONSULTA, Laboratory/DFW, Patient Navigation)."
)

_SECTION_HEADER_SPLIT_RE = re.compile(r"\n(?=(?:I|II|III|IV|V|VI|VII|VIII|IX|X)\.\s)")


def _parse_knowledge_sections() -> dict[str, str]:
    """Splits HAMAKA_PROJECT_KNOWLEDGE into its Roman-numeral topic blocks (I..X) once at import."""
    body = HAMAKA_PROJECT_KNOWLEDGE.split("\n", 1)[1] if "\n" in HAMAKA_PROJECT_KNOWLEDGE else HAMAKA_PROJECT_KNOWLEDGE
    parsed: dict[str, str] = {}
    for chunk in _SECTION_HEADER_SPLIT_RE.split(body):
        trimmed = chunk.strip()
        if not trimmed or "." not in trimmed[:6]:
            continue
        sec_key = trimmed.split(".", 1)[0].strip()
        parsed[sec_key] = trimmed
    return parsed


HAMAKA_KNOWLEDGE_SECTIONS: Mapping[str, str] = MappingProxyType(
    _parse_knowledge_sections()
)

_KNOWLEDGE_SECTION_ROUTERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "I",
        re.compile(
            r"\b(?:hamaka|amaka|ilocano|hammock|stretcher|cordillera|dap|capb|capstone|"
            r"picar|celestino|jerome|rationale|objectives?|general\s+objective|specific\s+objectives?|"
            r"core\s+digital|capabilities|who\s+(?:made|created|built|developed)|about\s+you|"
            r"what\s+(?:are|do)\s+you|your\s+(?:name|purpose|mission|goal|goals))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "II",
        re.compile(
            r"\b(?:trclu|chief\s+of\s+hospital|munar|mandate|eo\s*273|executive\s+order\s*273|"
            r"ra\s*9165|9165|vision|mission|core\s+values?|compassion|rectitude|teamwork|"
            r"parian|rmc\s+compound|address|contact|email|hotline)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "III",
        re.compile(
            r"\b(?:pricelist|price|prices|fee|fees|cost|costs|how\s+much|magkano|bayad|presyo|"
            r"payment|rate|rates|17,?500|1,?900|5,?460|9,?750|2,?000|1,?000|800|250|650|850|750|700|"
            r"formal\s+rehabilitation|ambulance|conduction|clinical\s+abstract|certificate|"
            r"certified\s+true\s+copy|ctc|registered\s+mail|signator|lambogon|caasi|drug\s+test)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "IV",
        re.compile(
            r"\b(?:data\s+analytics|kmg|knowledge\s+management|daily\s+census\s+form|dcfs?|dagdf|"
            r"data\s+provider|caseload\s+manager|wednesday|8:?30|cutoff|cut-off|shift\s+window|"
            r"discrepanc|escalation|power\s+interruption|internet\s+interruption|grace\s+period|"
            r"periodic\s+census|official\s+statistics|untalasco|balao-as|iso\s*9001)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "V",
        re.compile(
            r"\b(?:opcr|ipcr|spms|datrcs?|annex\s*[67]|completion\s+rate|85\.?8|carry\s*over|"
            r"extendees?|obur|dbur|conap|budget\s+utilization|mooe|hfep|ldi|learning\s+and\s+development|"
            r"iqa|eqa|rfa|non-?conformit|coa|caar|foi|freedom\s+of\s+information|ias|internal\s+audit|"
            r"vacant\s+positions?|ppmp|epa|early\s+procurement|technical\s+assistance|ta\s+requests?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "VI",
        re.compile(
            r"\b(?:arta|mc\s*2023-?05|2023-?05|2022-?005|csm|client\s+satisfaction|customer\s+satisfaction|"
            r"sqd[0-8]?|likert|cc[123]|walang\s+palakasan|divinagracia|ernesto\s+perez|adjectival|"
            r"responsiveness|reliability|access\s+and\s+facilities|assurance|strongly\s+agree)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "VII",
        re.compile(
            r"\b(?:citizen'?s?\s+charter|external\s+services?|internal\s+services?|manual\s+book\s*ii|"
            r"book\s*ii|operations\s+manual|procedures?|dormitory|sleeping\s+quarters|house\s+rules|"
            r"procurement|9184|bidding|philgeps|supplier|warehouse|dietary|leave\s+administration|"
            r"hrms|transport\s+request|ris|requisition|conference\s+room|corrective\s+maintenance|"
            r"telemedicine|baptismal|requirements?|therapeutic\s+community|hazelden)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "VIII",
        re.compile(
            r"\b(?:daily\s+census|institutional\s+databases?|14\s+databases?|directory|workflow|"
            r"pipeline|pre-?trc|pwuds?\s+dashboard|subc[ah]rt|form\s*[1-6]|konsulta|patient\s+navigation|"
            r"dfw|phu|social\s+classification|yakap\s+checking|pwuds?\s+list|ccf\s+monitoring|"
            r"pharmacy\s+dashboard|case\s+managers?\s+decking|decking|access\s+permissions?|"
            r"who\s+has\s+access|request\s+protocol|acronyms?|clients?\s+(?:vs\.?|versus|and)\s+patients?|"
            r"patients?\s+(?:vs\.?|versus|and)\s+clients?|difference\s+between\s+(?:clients?|patients?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "IX",
        re.compile(
            r"\b(?:terminolog|discharged?\s+classifications?|rara|released\s+against|"
            r"early\s+release|turned\s+over|court\s+order|escape|non-?compliance|occupancy\s+rate|"
            r"bed\s+capacity|authorized\s+beds?|106\s+beds?|first\s+tranche|second\s+tranche|"
            r"tranche|capitation|680|fpe|first\s+patient\s+encounter|follow-?up\s+checkup|"
            r"empanelment|yaman\s+ng\s+kalusugan|for\s+enlistment|for\s+enrollment|for\s+transfer|"
            r"disposition|intra-?referral|inter-?referral|remote\s+collection|moa|non-?dfw|"
            r"indigent|non-?pwud|sud|substance\s+use|psychometrician|cc[123])\b",
            re.IGNORECASE,
        ),
    ),
    (
        "X",
        re.compile(
            r"\b(?:interconnect|relational|how\s+(?:do\s+)?(?:the\s+)?(?:trc\s+)?(?:worksheets?|databases?)\s+connect|"
            r"registry\s+(?:no|number)|ccf\s+prefix|0[1-5]-|opd_rfm|acp_rfm|res_rfm|cabinet\s+locat|"
            r"primary\s+trd|if\s+pwud|helper_2|split\s+(?:4-column\s+)?name|tab\s+topolog|"
            r"discount\s+tiers?|c[123]|mamamayan|negosyo|gobyerno|cm-pba|chargable\s+to\s+maifip)\b",
            re.IGNORECASE,
        ),
    ),
)


def is_casual_greeting_query(query: str) -> bool:
    """Returns True for brief greetings/acknowledgments that need no heavy corpus or sheet scan."""
    return bool(_CASUAL_GREETING_RE.match((query or "").strip()))


_SECTION_TO_CORPUS_SOURCE: Mapping[str, str] = MappingProxyType(
    {
        "III": "UPDATED-PRICELIST-2026-2-NEW.pdf",
        "IV": "Data Analytics and KMG Guideline.docx",
        "V": "CY 2026 OPCR",
        "VI": "MC-2023-05_Amendment-to-CSM",
    }
)


def select_relevant_knowledge_slices(
    query: str,
    max_sections: int = 3,
    *,
    exclude_sections: frozenset[str] = frozenset(),
) -> str:
    """Returns only the HAMAKA/TRCLU static reference sections matching `query` (or full KB when query is empty)."""
    cleaned = (query or "").strip()
    if not cleaned:
        return HAMAKA_PROJECT_KNOWLEDGE

    expanded_text = f"{cleaned} " + " ".join(
        tok.removeprefix("concept:")
        for tok in tokenize_with_concepts(cleaned)
        if "_" not in tok
    )
    scored: list[tuple[int, int, str]] = []
    for order_idx, (sec_key, pattern) in enumerate(_KNOWLEDGE_SECTION_ROUTERS):
        if sec_key not in HAMAKA_KNOWLEDGE_SECTIONS or sec_key in exclude_sections:
            continue
        direct_hits = len(set(m.group(0).lower() for m in pattern.finditer(cleaned)))
        expanded_hits = len(set(m.group(0).lower() for m in pattern.finditer(expanded_text)))
        score = (direct_hits * 3) + expanded_hits
        if score > 0:
            scored.append((score, order_idx, sec_key))

    if not scored:
        return HAMAKA_CORE_BRIEF

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen_keys = sorted(
        (item[2] for item in scored[:max_sections]),
        key=lambda k: ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X").index(k),
    )
    header = "[ABOUT HAMAKA & DOH-TRCLU OFFICIAL REFERENCE KNOWLEDGE BASE]:"
    sections_body = "\n\n".join(HAMAKA_KNOWLEDGE_SECTIONS[k] for k in chosen_keys)
    return f"{header}\n{sections_body}"


def _is_source_untruncated_in_detailed(detailed: str, source_marker: str) -> bool:
    """Returns True only when `source_marker` appears in `detailed` as a complete, non-truncated excerpt."""
    if source_marker not in detailed:
        return False
    for chunk in detailed.split("\n--- Source: "):
        if chunk.startswith(source_marker) or source_marker in chunk.splitlines()[0]:
            return "...[truncated]" not in chunk
    return False


def build_hamaka_knowledge_context(
    query: str = "",
    detailed: str | None = None,
) -> str:
    """Returns deduplicated topic-sliced HAMAKA & TRCLU knowledge plus query-matched detailed excerpts."""
    cleaned = (query or "").strip()
    if not cleaned:
        return HAMAKA_PROJECT_KNOWLEDGE

    resolved_detailed = (
        detailed
        if detailed is not None
        else retrieve_reference_context(cleaned)
    )
    # Only suppress a static summary section when the attached authoritative document excerpt is complete/untruncated
    covered_sections = (
        frozenset(
            sec_key
            for sec_key, source_marker in _SECTION_TO_CORPUS_SOURCE.items()
            if _is_source_untruncated_in_detailed(resolved_detailed, source_marker)
        )
        if resolved_detailed
        else frozenset()
    )
    base_knowledge = select_relevant_knowledge_slices(
        cleaned, exclude_sections=covered_sections
    )
    if resolved_detailed:
        return f"{base_knowledge}\n\n{resolved_detailed}"
    return base_knowledge
