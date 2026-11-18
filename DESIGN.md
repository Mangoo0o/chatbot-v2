# Design System — MedAxis Clinical AI

## 1. Visual World & Mode

- **Surface Mode**: `operate` (Clinical Reference, Triage & RBAC Governance Workstation)
- **World Direction**: Clinical Rounds Sheet & Diagnostic Monograph Plate (`cool-white-slate` frost-and-slate palette with tabular segment telemetry and head guide range).
- **Lighting Scene**: Bright outpatient triage desks and hospital administrative workstations; light clinical ground (`#f7f9fa`) with crisp slate ink (`#17262d`) for zero-glare long-shift legibility.

## 2. Color Tokens (`:root`)

| Token | Value | Role |
|---|---|---|
| `--p-bg` | `#f7f9fa` | Primary workstation canvas |
| `--p-surface` | `#ecf0f2` | Left navigation rail & table headers |
| `--p-surface-elevated` | `#ffffff` | Data plates, conversation entries, modals |
| `--p-ink` | `#17262d` | Primary clinical body & heading ink (contrast 14.8:1) |
| `--p-ink-secondary` | `#394b53` | Supporting clinical prose & metadata (contrast 8.4:1) |
| `--p-muted` | `#52636b` | Timestamps & input placeholders (contrast 5.7:1) |
| `--p-accent` | `#0b6b76` | Primary clinical teal action & focus ring (contrast 6.1:1 on white) |
| `--status-verified-bg` / `--status-verified-ink` | `#e3f5ec` / `#0b5c36` | Public/patient-safe Google Sheet scope badge |
| `--status-admin-bg` / `--status-admin-ink` | `#fef1df` / `#7c3a03` | Admin full clinical protocol scope badge |
| `--status-danger-bg` / `--status-danger-ink` | `#fde8e8` / `#8b1c1c` | Restricted/Python-stripped data boundary badge |

## 3. Typography & Numeric Discipline

- **Primary UI & Display Face**: `Atkinson Hyperlegible` (`400`, `700`), built by the Braille Institute for high-acuity clinical reading, fixed `rem` scale (`0.75rem`, `0.8125rem`, `0.875rem`, `0.9375rem`, `1.0625rem`, `1.25rem`, `1.5rem`).
- **Monospace & Telemetry Face**: `JetBrains Mono` (`400`, `500`) with `font-variant-numeric: tabular-nums` enforced across all tables, row counts, timestamps, and protocol codes.
- **Line Measure**: `65ch–72ch` maximum on clinical response prose; full width on tabular protocol matrices.

## 4. Component & Interaction Grammar

- **Touch & Click Targets**: Minimum `2.75rem` (`44px`) height on all buttons, thread selectors, prompt triggers, and form inputs.
- **Native Modals (`<dialog>`)**: Opened declaratively via `command="show-modal"` + `commandfor` with `showModal()` fallback; scroll-contained via `dialog:modal { overscroll-behavior: contain; }` and `dialog::backdrop { overflow: hidden; overscroll-behavior: contain; }`.
- **Hidden Thinking State**: `.thinking-banner` with `.thinking-pulse-dot` (`1.4s` ease-in-out pulse, disabled under `prefers-reduced-motion: reduce`) shown while `gemini-3.8-flash` completes hidden reasoning (`thinking_level`), replaced by sanitized Markdown once text deltas arrive.
