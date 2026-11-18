---
name: MedAxis Clinical AI
description: Near-1:1 Google Gemini dark clinical AI workspace built on React 19 and Astryx Design System (@astryxdesign/core 0.7.16)
colors:
  primary: "#4c8df6"
  primary-soft: "#a6c8ff"
  primary-muted: "#10428f"
  obsidian-body: "#090b10"
  charcoal-rail: "#12141a"
  surface-elevated: "#111319"
  surface-popover: "#1b1e26"
  ink-primary: "#ffffff"
  ink-secondary: "#c4c6cb"
  ink-muted: "#9b9ea3"
  border-subtle: "#ffffff1a"
  status-verified: "#26a756"
  status-warning: "#f2c00b"
typography:
  display:
    fontFamily: "Figtree, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "2.488rem"
    fontWeight: 400
    lineHeight: 1.15
  headline:
    fontFamily: "Figtree, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "1.44rem"
    fontWeight: 400
    lineHeight: 1.25
  title:
    fontFamily: "Figtree, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "1.2rem"
    fontWeight: 500
    lineHeight: 1.3
  body:
    fontFamily: "Figtree, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "JetBrains Mono, monospace"
    fontSize: "0.8125rem"
    fontWeight: 500
    lineHeight: 1.4
rounded:
  inner: "10px"
  element: "16px"
  container: "19px"
  composer: "28px"
  pill: "9999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "16px"
  lg: "24px"
  xl: "32px"
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.obsidian-body}"
    rounded: "{rounded.pill}"
    padding: "8px 18px"
  button-secondary:
    backgroundColor: "{colors.surface-elevated}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.pill}"
    padding: "6px 14px"
  composer-pill:
    backgroundColor: "{colors.surface-popover}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.composer}"
    padding: "12px 16px"
---

# Design System: MedAxis Clinical AI

## Overview

**Creative North Star: "The Bioluminescent Clinical Observatory"**

MedAxis Clinical AI adopts a near-1:1 Google Gemini dark spatial architecture—pairing a deep obsidian canvas (`#090b10`), a slightly elevated charcoal navigation rail (`#12141a`), and an atmospheric deep royal-indigo radial glow centered behind the `"Where should we start?"` display prompt and stadium-pill composer. Rather than cluttering the primary viewport with administrative tables or multi-card dashboards, RBAC role switching (`User · Patient-Safe` vs `Admin · Full Protocol`) and live Google Sheet synchronization are tucked cleanly inside the composer's model selector menu and the Settings & Governance dialog.

Built on React 19 and `@astryxdesign/core` (`0.7.16`) via the custom `medaxis` dark theme, every surface uses semantic Astryx layout and chat primitives (`AppShell`, `SideNav`, `Layout`, `Center`, `ChatComposer`, `ToggleButtonGroup`, `List`, `Dialog`, `Table`).

**Key Characteristics:**
- **Near-1:1 Gemini Spatial Rhythm:** Left 272px collapsible navigation rail (`New chat`, `Sheet Knowledge Base`, `Clinical Protocols`, `RBAC`, `Pinned Cases`, `All` threads, and operator profile footer) beside an expansive centered zero-state canvas.
- **Atmospheric Indigo-Blue Radial Field:** A single soft radial gradient (`rgba(36, 68, 168, 0.36)`) illuminates the center of the dark canvas behind the greeting and composer without hard borders or decorative card grids.
- **Zero-Clutter RBAC & Sheet Governance:** Active role scope (`184 / 222 rows · Patient-Safe` vs `222 / 222 rows · Admin Full`) is visible at a glance in the subtle top status bar and composer selector pill, with full worksheet telemetry one click away in `<Dialog>`.

## Colors

The palette pairs deep obsidian and charcoal dark-mode surfaces with luminous Gemini indigo-blue (`#4c8df6`) for interactive controls and semantic clinical status indicators.

### Primary
- **Gemini Indigo Blue** (`#4c8df6`): Primary interactive accent, send action button, focus outlines, and active brand mark.
- **Luminous Ice Blue** (`#a6c8ff`): High-contrast accent text and icon tint on dark surfaces (contrast > 8:1 against `#090b10`).
- **Deep Cobalt Tint** (`#10428f`): Muted accent fill for `@Sheet` connector tokens and selected pill states.

### Neutral
- **Obsidian Canvas** (`#090b10`): Primary application viewport background (`--color-background-body`).
- **Charcoal Navigation Rail** (`#12141a`): Left `SideNav` background, creating a subtle tonal separation from the main canvas.
- **Elevated Slate Surface** (`#111319`): Secondary surface for cards, dialogs, and table containers (`--color-background-surface`).
- **Composer Popover Charcoal** (`#1b1e26`): Elevated stadium-pill composer and dropdown menu surface (`--color-background-popover`).
- **Pure Clinical White** (`#ffffff`): Primary heading and body copy (`--color-text-primary`).
- **Cool Silver Slate** (`#c4c6cb`): Selected item secondary text and tabular descriptions (contrast ≥ 4.88:1).
- **Muted Pewter** (`#9b9ea3`): Supporting metadata, timestamps, and input placeholders (`--color-text-secondary`).

### Named Rules
**The Quiet Chrome Rule.** Administrative controls (RBAC role switching and Google Sheet cache sync) never occupy persistent cards on the main canvas; they live inside the composer's model selector menu and the Settings dialog so the consultation canvas remains calm.

## Typography

**Display Font:** `Figtree` (with `-apple-system, BlinkMacSystemFont, sans-serif` fallback)
**Body Font:** `Figtree`
**Label/Mono Font:** `JetBrains Mono`

**Character:** Clean geometric humanist sans (`Figtree`) with regular (`400`) display headings that match Google Gemini's approachable, weightless hero greeting (`"Where should we start?"`), paired with `JetBrains Mono` for worksheet names and row telemetry.

### Hierarchy
- **Display** (`400`, `2.488rem`, `1.15`): Centered zero-state hero greeting (`"Where should we start?"`).
- **Headline** (`400`, `1.44rem`, `1.25`): Dialog headers and clinical monograph section titles.
- **Title** (`500`, `1.2rem`, `1.3`): Markdown clinical response headings (`### CURB-65 Outpatient Triage`).
- **Body** (`400`, `0.875rem`, `1.5`): Streaming consultation prose, suggestion rows, and table cells.
- **Label** (`500`, `0.8125rem`, `1.4`): `@Sheet` connector tokens, row counts, and sync timestamps.

### Named Rules
**The Weightless Greeting Rule.** Display and section headings use regular weight (`400`) rather than heavy bold (`700`), preserving Gemini's calm, conversational authority.

## Layout

The interface uses `AppShell` with a collapsible, resizable left `SideNav` (`272px` default width, `220px–360px` range) and a full-height `Layout` main region:
- **Top Header (`LayoutHeader`):** Full-width utility bar with active role/row scope on the left and the `Synced 2m ago` pill + `New chat` icon button anchored at the far top-right.
- **Zero-State Center (`Center` at `maxWidth: 680px`):** Vertically and horizontally centered stack (`gap={6}`) holding `"Where should we start?"`, the pill `ChatComposer`, the centered `Consult | Protocol | Sheet Lookup` `ToggleButtonGroup`, and 3 flush `ListItem` prompt suggestions.
- **Active Consultation (`Center` at `maxWidth: 820px`):** Full-height `ChatLayout` (`density="spacious"`) with `ChatMessageList` and optional 380px right `LayoutPanel` for referenced Google Sheet monographs.

## Elevation & Depth

Depth is achieved through **tonal surface layering** (`#090b10` body → `#12141a` sidebar → `#1b1e26` composer pill) and the **central indigo-blue radial ambient light field** (`radial-gradient(56% 50% at 50% 48%, rgba(36, 68, 168, 0.36) 0%, rgba(20, 38, 102, 0.17) 42%, rgba(9, 11, 16, 0) 76%)`) applied directly to the `layout` part in the `medaxis` theme.

## Shapes

- **Pill Controls (`9999px`):** All `Button`, `ToggleButton`, and `SideNavItem` elements use full pill corners (`corners: pill`), matching Gemini's `New chat` highlight and `Chat | Task` mode switcher.
- **Stadium Composer (`28px`):** `ChatComposer` uses a `28px` border radius for its outer shell.
- **Rounded Containers (`19px`):** `Dialog` and `ClickableCard` monograph citations use `19px` container rounding (`--radius-container`).

## Components

### Buttons & Toggle Pills
- **Shape:** Full pill (`9999px`).
- **Primary:** Gemini Indigo Blue (`#4c8df6`) fill with dark ink (`#090b10`), reserved for the single primary commit action in a view (`Instant Sync Sheet` inside the Governance Dialog).
- **Secondary / Ghost:** Tinted charcoal (`#111319`) or transparent pill with subtle hover overlay (`#ffffff0d`), used for the top-right `Synced 2m ago` button and mode pills (`Consult | Protocol | Sheet Lookup`).

### ChatComposer (Gemini Pill Composer)
- **Corner Style:** `28px` stadium pill on `#1b1e26`.
- **Slots:** Left `+` `DropdownMenu` (`footerActions`) for attaching `@Public_Triage_Guidelines`, `@Medication_Reference`, or `@Internal_Admin_Protocols`; right `sendActions` holding the `3.8 Flash · Patient-Safe` model/role `DropdownMenu`, `ChatDictationButton`, and send/stop button.

### SideNav (Collapsible Left Rail)
- **Background:** `#12141a` with pill-shaped `SideNavItem` rows (`9999px`).
- **Structure:** Brand header (`MedAxis`), primary items (`New chat`, `Sheet Knowledge Base`, `Clinical Protocols`, `RBAC`), `Pinned Cases`, `All` consultation threads with `StatusDot` and `MoreMenu`, and operator account footer.

## Do's and Don'ts

### Do:
- **Do** use `@astryxdesign/core` layout and UI components (`AppShell`, `SideNav`, `Layout`, `Center`, `VStack`, `HStack`, `ChatComposer`, `ToggleButtonGroup`, `List`, `Dialog`, `Table`) with zero raw `<div>` or `<span>` wrappers.
- **Do** keep RBAC role switching and Google Sheet cache telemetry inside the composer selector menu and the Settings `Dialog` so the main canvas stays as clean as Google Gemini.
- **Do** run `npm run build` after any UI or theme change so `dist/`, `static/app.js`, `static/app.css`, and `templates/index.html` stay synchronized.

### Don't:
- **Don't** place multi-card admin dashboards or persistent telemetry tables on the zero-state hero canvas.
- **Don't** leak internal Gemini `thought` or `thought_summary` chunks in the SSE stream reader (`src/App.tsx`).
- **Don't** hardcode hex colors or pixel styles in JSX; route all visual adjustments through the `medaxis` Astryx theme (`npx astryx experimental theme editor set medaxis ...`).
