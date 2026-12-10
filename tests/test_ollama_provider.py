"""Tests for local/LAN Ollama provider configuration, streaming, and hidden-thinking suppression."""

from __future__ import annotations

from dataclasses import replace
import json
from typing import Any

import httpx

from app import config as config_mod
from app import gemini_service
from app import ollama_service
from app.config import settings
from app.sheets_service import sheet_service


def test_load_settings_parses_ollama_provider_and_clamps_bounds(monkeypatch) -> None:
    """Verifies LLM_PROVIDER=ollama and LOCAL_LLM_* env vars parse and validate cleanly."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://192.168.1.230:11434/")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen3:8b")
    monkeypatch.setenv("LOCAL_LLM_NUM_CTX", "8192")
    monkeypatch.setenv("LOCAL_LLM_KEEP_ALIVE", "15m")
    monkeypatch.setenv("LOCAL_LLM_TIMEOUT_SECONDS", "180")

    loaded = config_mod.load_settings()
    assert loaded.llm_provider == "ollama"
    assert loaded.is_ollama_provider is True
    assert loaded.local_llm_base_url == "http://192.168.1.230:11434"
    assert loaded.local_llm_model == "qwen3:8b"
    assert loaded.local_llm_num_ctx == 8192
    assert loaded.local_llm_keep_alive == "15m"
    assert loaded.local_llm_timeout_seconds == 180.0


def test_streaming_think_tag_stripper_handles_split_chunk_boundaries() -> None:
    """Verifies inline <think>...</think> blocks never leak even when tags split across chunks."""
    stripper = ollama_service.StreamingThinkTagStripper()
    raw_chunks = [
        "<thi",
        "nk>SECRET_INTERNAL_REASONING",
        " step 2</th",
        "ink>\n\nVisible ",
        "clinical answer.",
    ]
    visible = "".join(stripper.process_chunk(c) for c in raw_chunks) + stripper.flush()
    assert visible == "Visible clinical answer."
    assert "SECRET_INTERNAL_REASONING" not in visible


def test_ollama_sse_stream_suppresses_thinking_and_buffers_charts(monkeypatch) -> None:
    """Verifies Ollama /api/chat streaming suppresses message.thinking and inline <think> tags."""
    captured_request: dict[str, Any] = {}

    ndjson_lines = [
        json.dumps({"message": {"role": "assistant", "content": "", "thinking": "HIDDEN_STRUCTURED_THOUGHT"}, "done": False}),
        json.dumps({"message": {"role": "assistant", "content": "<thi"}, "done": False}),
        json.dumps({"message": {"role": "assistant", "content": "nk>HIDDEN_TAG_THOUGHT</think>Active census: "}, "done": False}),
        json.dumps({"message": {"role": "assistant", "content": "12 Patients (MedDetox & Residential)."}, "done": False}),
        json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}),
    ]

    class FakeResponse:
        status_code = 200

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_lines(self):
            yield from ndjson_lines

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def stream(self, method: str, url: str, json: dict[str, Any]):
            captured_request["method"] = method
            captured_request["url"] = url
            captured_request["json"] = json
            return FakeResponse()

    monkeypatch.setattr(ollama_service.httpx, "Client", FakeClient)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="",
            local_llm_base_url="http://192.168.1.230:11434",
            local_llm_model="qwen3:8b",
            local_llm_num_ctx=8192,
            local_llm_keep_alive="15m",
            local_llm_timeout_seconds=180.0,
        ),
    )
    sheet_service.set_cached_workbooks([])

    raw_frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Summarize active MedDetox and Residential Patients in Taglish",
            role="admin",
            conversation_id="conv-ollama-001",
        )
    )
    events = [
        json.loads(frame.removeprefix("data: ").strip())
        for frame in raw_frames
        if frame.startswith("data: ")
    ]

    assert captured_request["method"] == "POST"
    assert captured_request["url"] == "http://192.168.1.230:11434/api/chat"
    assert captured_request["json"]["model"] == "qwen3:8b"
    assert captured_request["json"]["options"]["num_ctx"] == 8192
    assert captured_request["json"]["keep_alive"] == "15m"
    assert captured_request["json"]["think"] is False

    assert events[0] == {"status": "thinking"}
    visible_text = "".join(e["content"] for e in events if e.get("type") == "text")
    assert "Active census: 12 Patients (MedDetox & Residential)." in visible_text
    assert "HIDDEN_STRUCTURED_THOUGHT" not in visible_text
    assert "HIDDEN_TAG_THOUGHT" not in visible_text

    done_evt = events[-1]
    assert done_evt["type"] == "done"
    assert done_evt["model_used"] == "ollama/qwen3:8b"


def test_ollama_unreachable_falls_back_gracefully_with_sanitized_notice(monkeypatch) -> None:
    """Verifies unreachable Ollama emits a clean sanitized notice and local fallback instead of crashing."""

    class FailingClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> FailingClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def stream(self, _method: str, url: str, json: dict[str, Any]):
            raise httpx.ConnectError("Connection refused", request=httpx.Request("POST", url))

    monkeypatch.setattr(ollama_service.httpx, "Client", FailingClient)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="",
            local_llm_base_url="http://192.168.1.230:11434",
            local_llm_model="qwen3:8b",
        ),
    )
    sheet_service.set_cached_workbooks([])

    raw_frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Summarize active patients across sheets",
            role="admin",
            conversation_id="conv-ollama-offline",
        )
    )
    events = [
        json.loads(frame.removeprefix("data: ").strip())
        for frame in raw_frames
        if frame.startswith("data: ")
    ]
    visible_text = "".join(e["content"] for e in events if e.get("type") == "text")
    assert "Local LLM Notice (Unreachable)" in visible_text
    assert "http://192.168.1.230:11434" in visible_text
    assert events[-1]["type"] == "done"
