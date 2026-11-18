---
version: 1
slug: "templates-index-html"
primary_target: "templates/index.html"
related_targets: ["static/app.js"]
---

# Surface Brief: templates/index.html

## Scope and Mode
- **Target**: 	emplates/index.html, static/app.js
- **Mode**: operate

## Audience and Job
- **Users**: Clinical staff (User patient-safe tier) and Clinical Administrators (Admin full-protocol tier).
- **Job**: Query Google Sheet clinical reference data via Gemini 3.8 Flash SSE streaming with hidden reasoning (	hinking_level), switch roles, and trigger instant Google Sheet cache syncs.

## Direction contract
THESIS: A clinical reference & triage workstation inspired by hospital rounds sheets and diagnostic monograph plates—calm, zero-leakage role boundaries visible at a glance, refusing generic AI chat bubble clutter and dark-mode neon gradients.
OWN-WORLD: Frost-and-slate clinical surface (#f7f9fa ground, #ecf0f2 rail surface, #1f3038 slate ink, #0d7480 clinical teal primary action, #b45309 amber restricted-tier badge, #047857 verified-sync emerald) with Instrument Sans UI typography and DM Mono tabular figures for dosage tables, sheet row telemetry, and sync timestamps.
STORY: The clinician or visitor immediately sees their active RBAC data boundary (User — Patient-Safe Sheet View vs. Admin — Full Clinical Protocol Access), picks or types a clinical query, watches the calm "Consulting medical knowledge base..." hidden-thinking pulse, and reads a structured, citation-backed answer with zero internal thought leakage.
FIRST VIEWPORT: Left 280px clinical thread & telemetry rail (brand header, New Consultation button, active RBAC boundary card, categorized thread list,Admin Sheet Sync trigger, and operator footer); right main canvas with top status bar (model badge gemini-3.8-flash · Hidden Thinking, live sheet sync pill, quick role switcher for demo/admin, and Admin Console button), structured clinical welcome matrix or active message stream, and bottom anchored clinical prompt composer.
FORM: Candidate 3 (Clinical Rounds Sheet & Diagnostic Monograph Plate), raised by w-lexicon-shoulder-and-plate (head guide bar naming active data boundary and sheet sync state) and ernacular-ephemera-boarding-pass-and-gate-board (tabular segment header and live-updating sheet row counters), seed:f0c2d60176d507f7.
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.
