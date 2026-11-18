---
name: gemini-hidden-thinking-sse
description: >-
  Use this skill when implementing or debugging the Gemini 3.8 Flash streaming pipeline
  in app/gemini_service.py and app/routes/chat_routes.py. Covers official google-genai
  SDK usage, hidden thinking configuration (thinking_level), multi-turn conversation
  context, and Server-Sent Events (SSE) filtering so internal thought tokens never reach
  the browser.
---

# Gemini 3.8 Flash Hidden Thinking & SSE Streaming Skill

## Core Requirements

1. **Current SDK Only**:
   - Always import `from google import genai` and `from google.genai import types` (`google-genai >= 2.30.1`).
   - Model identifier: `gemini-3.8-flash`.
   - Never use the legacy `google-generativeai` library.

2. **Hidden Reasoning Configuration**:
   - Configure `thinking_level="medium"` (or `"high"` for complex clinical reasoning) alongside the role-filtered `system_instruction` from `app/sheets_service.py`.
   - Maintain multi-turn context per conversation thread (`previous_interaction_id` or structured message history stored in SQLAlchemy).

3. **Backend Thought Suppression on SSE Stream**:
   - Immediately send an initial SSE status event so the UI activates the `"Consulting medical knowledge base..."` pulse animation:
     ```text
     data: {"type": "status", "status": "thinking"}

     ```
   - Iterate over streaming chunks/events from `gemini-3.8-flash`:
     - **Skip / suppress** any part or delta where `thought == True` or `type in ("thought", "thought_summary")`.
     - **Forward** only final answer text deltas:
       ```text
       data: {"type": "text", "content": "<token>"}

       ```
   - Conclude the stream with:
     ```text
     data: {"type": "done", "conversation_id": <id>}

     ```

4. **Verification**:
   - Test with mock stream events containing interleaved `thought` parts and `text` parts; verify that the SSE response body contains zero `thought` strings.
