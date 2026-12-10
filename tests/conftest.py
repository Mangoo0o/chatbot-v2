"""Pytest configuration keeping existing tests deterministic regardless of local .env provider settings."""

from __future__ import annotations

import os

# Isolate existing Gemini-focused test modules from a developer's local .env (e.g. LLM_PROVIDER=ollama).
# Ollama-specific tests in tests/test_ollama_provider.py explicitly test LLM_PROVIDER=ollama.
os.environ.setdefault("LLM_PROVIDER", "gemini")
