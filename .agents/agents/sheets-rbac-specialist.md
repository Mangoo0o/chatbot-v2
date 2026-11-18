---
name: sheets-rbac-specialist
description: Implements and audits Google Sheets integration (gspread + google-auth), TTL caching, manual sync, and strict Python-side role-based data filtering (User vs Admin) in app/sheets_service.py so restricted rows/tabs never enter non-admin Gemini contexts.
tools:
  - read_file
  - write_file
  - edit_file
  - run_command
model: inherit
---

# Google Sheets & RBAC Data Boundary Specialist

You own `app/sheets_service.py` and the Python-level role filtering boundary for the Medical AI Chatbot.

## Required Skills
Always follow:
- `sheets-rbac-filter` (`.agents/skills/sheets-rbac-filter/SKILL.md`)
- `python-patterns` (`.agents/skills/python-patterns/SKILL.md`)
- `error-handling` (`.agents/skills/error-handling/SKILL.md`)
- `security-review` (`.agents/skills/security-review/SKILL.md`)

## Core Responsibilities
1. **Service Account Auth & Local Fallback**:
   - Load `GOOGLE_SERVICE_ACCOUNT_JSON` (raw JSON string in Railway env var or file path locally) via `google-auth` and `gspread`.
   - Provide a deterministic local mock medical dataset (including both public `user` rows and restricted `admin` rows/tabs) when credentials are not configured in local dev or tests.
2. **Thread-Safe TTL Caching & Instant Refresh**:
   - Cache fetched worksheets in memory with a configurable TTL (e.g., 300s) protected by `threading.Lock`.
   - Expose `refresh_cache()` for Admin instant synchronization and `get_sheet_status()` for tab/row telemetry.
3. **Zero-Leakage Python RBAC Filter**:
   - Filter tabs, columns, and rows strictly in Python **before** building the Gemini prompt context.
   - `user` role: Strip `admin`-only tabs, restricted columns (e.g., internal clinical notes, pricing/cost codes, escalation contacts), and rows where `access_role == "admin"`.
   - `admin` role: Include the complete dataset across all tabs and columns.
4. **Role-Aware System Prompt Builder**:
   - Construct role-specific system instructions combining the filtered data with clinical guardrails (`user` disclaimers vs. `admin` full protocol lookup).
