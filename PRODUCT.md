# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Full React 19 + Vite frontend project (`@astryxdesign/core` and `@astryxdesign/cli` 0.7.16) that compiles into `static/` and `templates/index.html` for single-service FastAPI (Python) deployment on Railway.

## Users

1. **Standard Users (`User` role)**: Patients, clinic visitors, or general staff signing up with open registration to ask clinical reference and triage questions against public/patient-safe Google Sheet rows.
2. **Administrators & Clinicians (`Admin` role)**: Seeded and promoted clinical administrators who query full internal protocols, restricted worksheet tabs/columns, manage user role assignments (`User` <-> `Admin`), and trigger live Google Sheet cache synchronization.

## Product Purpose

Provide a fast, streaming clinical assistant (**MedAxis Clinical AI**) powered by **Gemini 3.8 Flash** (`google-genai`) with hidden clinical reasoning (`thinking_level`) and a strict Python-first role-based data boundary over a live Google Sheet knowledge base.

## Positioning

Unlike generic prompt-guarded medical chatbots, **MedAxis Clinical AI** pairs a near-1:1 Google Gemini dark workspace aesthetic (deep obsidian canvas, atmospheric indigo-blue radial glow, centered floating pill composer, and collapsible clinical navigation rail) with zero-leakage Python-side role filtering before any Google Sheet rows reach the model context, suppressing internal `thought` steps over SSE so users see only verified clinical answers.

## Operating Context

Used on clinical workstations, on-call laptops, and administrative desks in dark mode: deep obsidian canvas (`#0b0d11`), elevated charcoal rail (`#13151b`), soft indigo-blue radial glow behind the centered prompt composer, and ultra-minimal chrome with RBAC role switching and Google Sheet sync accessible from the model/role selector menu and bottom settings modal.

## Capabilities and Constraints

- Left collapsible sidebar with MedAxis Gemini-style items: `New chat`, `Sheet Knowledge Base`, `Clinical Protocols`, `Pinned Cases`, `Recent Consultations` threads, and bottom operator profile bar with settings/admin trigger.
- Centered zero-state hero (`"Where should we start?"`) over a deep indigo-blue radial ambient glow, floating pill composer (`+` context menu, prompt input, `Gemini 3.8 Flash` / `User` vs `Admin` role selector dropdown, voice/send action), mode pills (`Consult` | `Protocol` | `Sheet Lookup`), and 3 contextual clinical suggestion rows.
- Live SSE streaming response reader (`/api/chat/stream` with interactive client fallback when offline) with hidden-thinking pulse phase and structured clinical tables/citations.
- Settings & Admin Governance Modal (`Dialog`) tucked cleanly in the bottom profile bar and selector menu for instant Google Sheet sync, per-tab row telemetry, and `User` <-> `Admin` role management.

## Product Principles

1. **Near-1:1 Gemini Spatial Clarity (Operate Mode)**: Ultra-minimal chrome, generous dark breathing room, centered floating pill composer, and instant visual familiarity for Gemini users—customized for MedAxis clinical workflows.
2. **Strict Data Boundary Without Visual Clutter**: Keep RBAC (`User — Patient Safe` vs `Admin — Full Protocol`) and Google Sheet sync one click away in the composer selector pill and Settings/Admin modal rather than cluttering the main canvas.
3. **Astryx Component & Token Discipline**: Built with `@astryxdesign/core` components (`AppShell`, `SideNav`, `ChatComposer`, `ToggleButtonGroup`, `DropdownMenu`, `Dialog`, `Badge`, `Button`, `VStack`, `HStack`, `Text`, `Heading`) and semantic design tokens.

## Accessibility & Inclusion

WCAG 2.2 Level AA compliance, ≥4.5:1 text contrast on dark surfaces, keyboard-navigable sidebar, menus, and dialogs, `aria-live="polite"` streaming status, and `prefers-reduced-motion` support.
