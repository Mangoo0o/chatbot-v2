# Medical AI Chatbot — Project Agents & Rules

This file defines the agent roster, module ownership, and architectural guardrails for the **Medical AI Chatbot** project.

## 1. Custom Project Agents (`.agents/agents/`)

| Agent Name | Role | Owned Files / Modules |
|---|---|---|
| `sheets-rbac-specialist` | Google Sheets & RBAC Data Boundary Engineer | `app/sheets_service.py` |
| `gemini-stream-specialist` | Gemini GenAI Interactions & SSE Streaming Engineer | `app/gemini_service.py`, `app/routes/chat_routes.py` |
| `fastapi-auth-backend` | FastAPI Auth, DB & Admin API Engineer | `app/main.py`, `app/config.py`, `app/database.py`, `app/models.py`, `app/auth.py`, `app/routes/auth_routes.py`, `app/routes/admin_routes.py` |
| `medical-ui-specialist` | Gemini-Style Medical Frontend Engineer | `templates/index.html`, `static/app.js` |
| `railway-deploy-verifier` | Railway Deployment & RBAC QA Specialist | `requirements.txt`, `Procfile`, `railway.json`, `.env.example`, `tests/` |

## 2. Global Specialist & Review Agents

| Agent Name | When to Invoke | Focus Area |
|---|---|---|
| `architect` | Phase 1 (Schema & RBAC Boundary) | Verifies zero-leakage Python data filtering before Gemini prompt construction |
| `tdd-guide` | Before implementing Phases 1–4 | Enforces RED → GREEN → IMPROVE `pytest` workflow and ≥80% test coverage |
| `database-reviewer` | Phase 2 (`models.py`, `database.py`) | Reviews SQLAlchemy schema, indexes, session lifecycle, and SQLite/Postgres parity |
| `python-reviewer` | After writing/modifying `.py` files | Reviews PEP 8, type hints, async/sync safety, and FastAPI patterns |
| `security-reviewer` | Phase 2, Phase 3, and pre-commit | Audits JWT/bcrypt auth, Admin route guards, XSS sanitization, and RBAC data isolation |
| `a11y-architect` | Phase 4 (`index.html`, `app.js`) | Audits WCAG 2.2 AA compliance, `aria-live` streaming regions, and modal keyboard navigation |
| `code-reviewer` | After each phase | General maintainability, immutability, and file/function size limits |
| `e2e-runner` / `browser` | Phase 5 (End-to-End Verification) | Live browser verification of Signup/Login, User vs. Admin chat, and Sheet Sync modal |

## 3. Installed Project, ECC & Astryx Skills (`.agents/skills/`)

All **48 skills** (including `astryx`, `design-taste-frontend`, and the ECC suite) are installed locally in `.agents/skills/` and registered in `.agents/skills.json`:

| Category | Installed Skills | Used By Agents |
|---|---|---|
| **ECC Orchestration & Planning** | `orch-pipeline`, `orch-add-feature`, `orch-change-feature`, `orch-fix-defect`, `orch-refine-code`, `plan-orchestrate`, `plan-canvas`, `blueprint`, `ecc-guide`, `unified-memory`, `strategic-compact` | `planner`, `architect`, `code-architect` |
| **Project-Specific AI & RBAC** | `sheets-rbac-filter`, `gemini-hidden-thinking-sse`, `gemini-api-dev` | `sheets-rbac-specialist`, `gemini-stream-specialist` |
| **Backend, API, Contracts & DB** | `python-patterns`, `api-design`, `contract-first`, `postgres-patterns`, `database-migrations`, `error-handling`, `coding-standards`, `search-first`, `documentation-lookup`, `architecture-decision-records`, `change-impact` | `fastapi-auth-backend`, `database-reviewer`, `python-reviewer`, `silent-failure-hunter` |
| **Medical UI, Astryx, Design Taste & A11y** | `astryx`, `impeccable`, `design-taste-frontend`, `design-system`, `frontend-design-direction`, `make-interfaces-feel-better`, `modern-web-guidance`, `accessibility`, `click-path-audit` | `medical-ui-specialist`, `a11y-architect` |
| **Security, TDD & Regression QA** | `security-review`, `tdd-workflow`, `ai-regression-testing`, `e2e-testing`, `verification-loop`, `browser-qa`, `safety-guard` | `security-reviewer`, `tdd-guide`, `e2e-runner`, `railway-deploy-verifier` |
| **Railway Deploy, Audit & Git** | `use-railway`, `deployment-patterns`, `production-audit`, `canary-watch`, `benchmark`, `git-workflow`, `conventional-commit-review` | `railway-deploy-verifier`, `commit-reviewer`, `performance-optimizer` |

## 4. Non-Negotiable Architectural Rules

1. **Zero Data Leakage (Python-First RBAC)**:
   - Never rely on prompt instructions alone to hide Admin-restricted Google Sheet data from `User` accounts.
   - Always strip restricted tabs, columns, and rows in Python inside `app/sheets_service.py` **before** passing the context string to Gemini.
2. **Current Gemini SDK (`google-genai`)**:
   - Always use `from google import genai` (`google-genai >= 2.30.1`) with `gemini-3.8-flash`.
   - Never use the legacy `google-generativeai` package.
3. **Hidden Thinking on SSE Streams**:
   - Enable reasoning (`thinking_level="medium"` or `"high"`), but filter out all `thought` / `thought_summary` chunks on the backend so only final answer text tokens reach the browser.
4. **No Hardcoded Secrets**:
   - Load `GEMINI_API_KEY`, `GOOGLE_SHEET_ID`, `GOOGLE_SERVICE_ACCOUNT_JSON`, `JWT_SECRET_KEY`, `ADMIN_EMAIL`, and `ADMIN_PASSWORD` strictly from environment variables.
5. **Daily Census & 14 Institutional Databases Directory (`data_references/About Daily Census and Other Data Bases.docx`)**:
   - Always consider the official **Terminology Distinction**: **Patients** strictly refers to individuals availing **Medical Detoxification (MedDetox)** and **Residential Program (Res)** (e.g., `Form 4 v2 – Residential` / `Form 4 - Residential` and `Form 1 – ER` MedDetox cases), whereas **Clients** refers to individuals availing all other TRC services (DDE, OPD, ACP, ABIP, PCSU/KONSULTA, Laboratory/DFW, Patient Navigation).
   - Always match connected Google Sheets in `app/sheet_analytics.py` (`match_institutional_database`) against the 14 TRC Institutional Databases (`1. PWUDs Dashboard`, `2. SubCART Monitoring Tool`, `3. Form 1 – ER`, `4. Form 2 – KONSULTA`, `5. Form 3 – OPD/AP`, `6. Form 4 v2 – Residential`, `7. Form 5 – Patient Navigation`, `8. Form 6 – DFW v2`, `9. PHU Activities`, `10. Social Classification`, `11. PWUDs List – Full Name & Birthday (Yakap Checking)`, `12. CCF Monitoring`, `13. Pharmacy Dashboard`, `14. Case Managers Decking`), including their workflow connections, data scope, encoding process, access permissions, and request protocols, and exclude unencoded `1899-12-30` / `12/30/1900` template formula drag-down rows from active patient/client counts.

<!-- ASTRYX:START -->
Astryx v0.7.16 · 174 components
CLI: run every command as `npx astryx <cmd>` (shown below as `astryx ...`).

SETUP (once, in app entry e.g. main.tsx) — without these, components render unstyled:
  import "@astryxdesign/core/reset.css";
  import "@astryxdesign/core/astryx.css";

WORKFLOW — start every page from a template, never from scratch:
1. `astryx build "<idea>"` — names the template to scaffold from and the parts it lacks.
2. `astryx template <name> <path>` — scaffold it; keep its frame, gap and padding; replace the content.
3. `astryx template <Block>` for parts it lacks; `astryx component <Name>` to read props before using one.
Changing an existing page? Keep it: skip step 2 and add blocks/components inside its sections.
Before you deliver a build, run `astryx doctor --built <dir>`; don't deliver it if it fails.

RULES:
- No <div> — components handle all layout and spacing.
- Read `astryx docs layout` before changing a template's frame.
- Dense data = rows (Table, List/Item), not Card-wrapped lists. Badge = counts only.
- Style with component props first, then tokens (var(--color-*|--spacing-*|--radius-*)). No raw hex/px. No StyleX/Tailwind compiler here — don't use xstyle/utility classes directly. Some templates use StyleX and need a compiler plugin; see `astryx docs styling-overview`.
- THEMES: palettes and custom colors go through the theme, never :root overrides. To make or change a theme (colors, fonts, corners, spacing, a look from a picture), prefer the experimental theme editor over hand-written theme files: `astryx experimental theme editor new <name> --like neutral`, then `editor set <name> <thing> <value>` or `editor how "<what you want>"`; wire it with `astryx theme add <name>`; after each change look at it with `astryx experimental theme editor show <name> --png` and open the PNGs it writes (changes nothing in the app); a theme change is not done until you have looked at the pictures. In code, extend an imported theme to customize it; `theme eject <slug>` only forks source. See `astryx docs theme`.
- SELF-CHECK: re-read the file; replace any raw <div>/<span>, imported .css/@apply, or hardcoded #hex/px with the component or a token.

`astryx help` lists every command. Key ones beyond the workflow:
  search "<query>"   find any component / hook / doc / template
  discover <words>   integrations you could add
  docs <topic>       getting-started, principles, tokens, theme … (`astryx docs` lists all)
  docs cli           commands and API reference
  docs authoring     build an integration package, and every field it holds
  upgrade --from <old version> --apply   run after a dependency bump
<!-- ASTRYX:END -->
