---
version: 1
slug: "templates-index-html"
primary_target: "templates/index.html"
related_targets: ["src/App.tsx","static/app.js"]
---

# Surface Brief: templates/index.html

## Scope and Mode
- **Target**: `templates/index.html`, `src/App.tsx`, `static/`
- **Mode**: `operate`

## Audience and Job
- **Users**: Clinical staff (`User` patient-safe tier) and Clinical Administrators (`Admin` full-protocol tier).
- **Job**: Query Google Sheet clinical reference data via Gemini 3.8 Flash SSE streaming with hidden reasoning (`thinking_level`), switch modes (`Consult` | `Protocol` | `Sheet Lookup`), and manage RBAC roles & instant Google Sheet cache syncs from the selector menu and Settings modal.

## Direction contract
THESIS: A near-1:1 Google Gemini dark clinical workspace (`#0b0d11` obsidian canvas, `#13151b` collapsible navigation rail, and atmospheric deep indigo-blue radial aura behind the centered composer) tailored for MedAxis Clinical AI, keeping the main canvas ultra-minimal while tucking Python-enforced RBAC role switching and live Google Sheet sync inside the model/role selector pill and Settings modal.
OWN-WORLD: Deep obsidian ground (`#0b0d11`), elevated charcoal sidebar (`#13151b`), pill composer surface (`#1a1d24`), subtle hairline borders (`rgba(255, 255, 255, 0.08)`), deep royal-indigo ambient radial glow (`rgba(44, 72, 168, 0.28)`), crisp off-white primary ink (`#eef0f5`), muted slate secondary text (`#9aa0ac`), and electric indigo-blue interactive accents (`#7baaf7`), built with React 19 + `@astryxdesign/core` dark theme tokens and Figtree / JetBrains Mono tabular numerals.
STORY: The clinician opens a familiar Gemini-shaped dark workspace, sees `"Where should we start?"` floating over a calm indigo-blue radial glow, selects a mode pill (`Consult` | `Protocol` | `Sheet Lookup`) or clicks one of three clinical prompt suggestions, switches between `User` (Patient-Safe) and `Admin` (Full Protocol) or triggers Google Sheet sync via the pill selector or Settings modal, and streams zero-leakage clinical answers.
FIRST VIEWPORT: Left 268px collapsible sidebar (`MedAxis` header with search & collapse icons, pill `New chat` button, `Sheet Knowledge Base`, `Clinical Protocols`, `Pinned Cases` section, `Recent Consultations` thread list with filter icon, and bottom operator profile bar with role subtitle & settings gear); right main canvas with top-right `Sheet Sync` status pill and quick action icon, centered `"Where should we start?"` display greeting over a soft indigo-blue radial glow, floating pill composer (`+` attachment/context menu, prompt input, `Gemini 3.8 Flash` + RBAC role dropdown, and voice/send button), below-composer `Consult | Protocol | Sheet Lookup` segmented toggle pills, and 3 vertical clinical prompt suggestion rows with icons.
FORM: Candidate 3 (User-pinned Near-1:1 Gemini Dark Clinical Workspace), raised by `digital-design-canon-warm-consumer-app-surface` (generous pill radii, plain-language labels, and action-only accent discipline) and `notation-diagram-systems-orienteering-map` (structured tabular sheet telemetry inside the Settings/Admin modal), seed:d46f62719ca6f33c.
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.
