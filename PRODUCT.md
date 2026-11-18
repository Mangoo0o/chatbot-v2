# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

FastAPI (Python) backend serving a single-page application (`templates/index.html` + `static/app.js`) styled with clinical CSS custom properties, Tailwind utility layer, Marked.js, and DOMPurify.

## Users

1. **Standard Users (`User` role)**: Patients, clinic visitors, or general staff signing up with open registration to ask clinical reference and triage questions against public/patient-safe Google Sheet rows.
2. **Administrators & Clinicians (`Admin` role)**: Seeded and promoted clinical administrators who query full internal protocols, restricted worksheet tabs/columns, manage user role assignments (`User` <-> `Admin`), and trigger live Google Sheet cache synchronization.

## Product Purpose

Provide a fast, streaming clinical assistant powered by **Gemini 3.8 Flash** (`google-genai`) with hidden clinical reasoning (`thinking_level`) and a strict Python-first role-based data boundary over a live Google Sheet knowledge base.

## Positioning

Unlike generic prompt-guarded medical chatbots, **MedAxis Clinical AI** enforces zero-leakage role-based filtering in Python before any Google Sheet rows reach the model context, and suppresses internal `thought` steps over SSE so users see a calm "Consulting medical knowledge base..." state followed only by verified final clinical answers.

## Operating Context

Used in clinical desks, outpatient triage stations, and administrative workstations under bright ambient office/clinic lighting (`cool-white-slate` light clinical ground `#f7f9fa`, slate ink `#1f3038`, clinical teal accent `#0d7480`).

## Capabilities and Constraints

- Open Sign-Up (`User` by default) and JWT session authentication.
- Role-aware conversation threads with persistent history in sidebar.
- Live SSE streaming response reader with hidden-thinking pulse phase and sanitized Markdown tables/lists.
- Admin Management Modal (`<dialog>`) for instant Google Sheet sync, per-tab row telemetry, and one-click `User` <-> `Admin` role switching.
- Works both connected to the FastAPI backend (`/api/*`) and in standalone interactive preview mode when opened before the backend is started.

## Product Principles

1. **Earned Clinical Familiarity (Operate Mode)**: High scanability, tabular numerals, clear role badges (`User — Patient Safe` vs. `Admin — Full Clinical Access`), and zero decorative noise.
2. **Strict Data Boundary Visibility**: Always make the active access tier and knowledge-base sync status transparent to the operator.
3. **Accessible Native Primitives**: Native `<dialog>` modals with `commandfor`/`command` + JS fallback, `aria-live="polite"` streaming regions, and full keyboard navigation.

## Accessibility & Inclusion

WCAG 2.2 Level AA compliance, ≥4.5:1 contrast ratio, 44px minimum touch targets, `prefers-reduced-motion` support, and screen-reader announcements for thinking and streaming states.
