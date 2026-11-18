---
name: sheets-rbac-filter
description: >-
  Use this skill when implementing or auditing the Google Sheets integration, TTL cache,
  or role-based access control (RBAC) data filtering in app/sheets_service.py. Enforces
  strict Python-side stripping of Admin-restricted tabs, columns, and rows before data
  is injected into the Gemini system instruction.
---

# Google Sheets RBAC Data Boundary & Caching Skill

## Core Rule: Python-First Zero Leakage
Never pass raw Google Sheet records to Gemini and ask the model to hide restricted rows via prompt instructions. All role filtering (`user` vs. `admin`) **must** happen in Python inside `app/sheets_service.py` before constructing the prompt string.

## Implementation Checklist

1. **Dual-Mode Credential Loading (`GOOGLE_SERVICE_ACCOUNT_JSON`)**:
   - If `GOOGLE_SERVICE_ACCOUNT_JSON` starts with `{`, parse it via `json.loads()` and authenticate with `google.oauth2.service_account.Credentials.from_service_account_info()`.
   - If it is a file path and exists on disk, load via `from_service_account_file()`.
   - If unset or unreachable in local dev/testing, fall back cleanly to a deterministic mock medical dataset containing both `user`-accessible rows and `admin`-only rows/columns/tabs.

2. **Thread-Safe In-Memory TTL Cache**:
   - Store fetched worksheet data with a monotonic timestamp (`time.monotonic()`) and protect reads/writes with `threading.Lock()`.
   - Provide `sync_now()` for the Admin **"Instant Sync Sheet"** button to bypass TTL and refresh immediately.

3. **Two-Layer Role Filtering**:
   - **Layer 1 (Python Data Stripping)**:
     - Exclude `admin`-only tabs when `role != "admin"`.
     - Exclude rows where `access_role` (or equivalent role column) is `"admin"` when `role != "admin"`.
     - Strip restricted columns (e.g., `internal_notes`, `admin_protocol`, `cost_code`, `escalation_contact`) from each row dictionary for `user` sessions.
   - **Layer 2 (Role-Aware System Prompt)**:
     - `user` prompt: Patient-safe clinical reference mode + mandatory medical disclaimer + refusal of internal operational queries.
     - `admin` prompt: Full clinical decision support + internal protocol and restricted column lookup across all tabs.

4. **Verification**:
   - Run `pytest tests/test_rbac_sheets.py` to assert that no `admin`-only marker strings ever appear in `build_system_instruction(role="user")`.
