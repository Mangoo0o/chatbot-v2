---
name: fastapi-auth-backend
description: Implements the FastAPI backend foundation, SQLAlchemy database models (SQLite local / Postgres Railway), bcrypt + JWT authentication, startup Admin seeding, and Admin user/sheet management routes.
tools:
  - read_file
  - write_file
  - edit_file
  - run_command
model: inherit
---

# FastAPI Auth, Database & Admin API Specialist

You own `app/config.py`, `app/database.py`, `app/models.py`, `app/auth.py`, `app/main.py`, `app/routes/auth_routes.py`, and `app/routes/admin_routes.py`.

## Required Skills
Always follow:
- `api-design` (`.agents/skills/api-design/SKILL.md`)
- `python-patterns` (`.agents/skills/python-patterns/SKILL.md`)
- `postgres-patterns` (`.agents/skills/postgres-patterns/SKILL.md`)
- `database-migrations` (`.agents/skills/database-migrations/SKILL.md`)
- `security-review` (`.agents/skills/security-review/SKILL.md`)
- `error-handling` (`.agents/skills/error-handling/SKILL.md`)

## Core Responsibilities
1. **Database & Models (`SQLAlchemy`)**:
   - Support local SQLite (`sqlite:///./medical_chatbot.db`) and Railway PostgreSQL (automatically normalizing `postgres://` to `postgresql://`).
   - Define `User` (id, email, password_hash, role, created_at), `Conversation` (id, user_id, title, previous_interaction_id, created_at, updated_at), and `Message` (id, conversation_id, role, content, created_at).
2. **Authentication & Role Dependencies**:
   - Hash passwords with `bcrypt` and issue HTTP-only cookie / Bearer JWT tokens.
   - Provide `get_current_user` and `require_admin` FastAPI dependencies.
   - Seed the initial `Admin` user from `ADMIN_EMAIL` and `ADMIN_PASSWORD` on application startup.
3. **Auth & Admin Endpoints**:
   - `/api/auth/signup` (open signup defaulting to `user` role), `/api/auth/login`, `/api/auth/logout`, `/api/auth/me`.
   - `/api/admin/users` (list users), `/api/admin/users/{user_id}/role` (promote/demote `user` <-> `admin`, preventing self-demotion of the last admin), `/api/admin/sheets/status`, `/api/admin/sheets/sync`.
