"""Local/LAN Ollama streaming client for HAMAKA with strict hidden-thinking suppression."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import json
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_OPEN_THINK_TAG = "<think>"
_CLOSE_THINK_TAG = "</think>"


class StreamingThinkTagStripper:
    """Strips inline <think>...</think> blocks safely across arbitrary streaming chunk boundaries."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""
        self._saw_visible = False

    def process_chunk(self, chunk: str) -> str:
        """Consumes a raw text chunk and returns only guaranteed-visible text."""
        if not chunk:
            return ""
        self._buf += chunk
        emitted: list[str] = []

        while self._buf:
            low = self._buf.lower()
            if self._in_think:
                close_idx = low.find(_CLOSE_THINK_TAG)
                if close_idx != -1:
                    self._buf = self._buf[close_idx + len(_CLOSE_THINK_TAG) :]
                    self._in_think = False
                    if not self._saw_visible:
                        self._buf = self._buf.lstrip()
                    continue
                keep = len(_CLOSE_THINK_TAG) - 1
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]
                break

            open_idx = low.find(_OPEN_THINK_TAG)
            if open_idx != -1:
                if open_idx > 0:
                    visible = self._buf[:open_idx]
                    emitted.append(visible)
                    if visible.strip():
                        self._saw_visible = True
                self._buf = self._buf[open_idx + len(_OPEN_THINK_TAG) :]
                self._in_think = True
                continue

            # Hold a possible partial "<think>" prefix at the end of the buffer
            hold = self._partial_tag_suffix_len(low, _OPEN_THINK_TAG)
            if hold > 0:
                safe = self._buf[:-hold]
                if safe:
                    emitted.append(safe)
                    if safe.strip():
                        self._saw_visible = True
                self._buf = self._buf[-hold:]
                break

            emitted.append(self._buf)
            if self._buf.strip():
                self._saw_visible = True
            self._buf = ""

        return "".join(emitted)

    def flush(self) -> str:
        """Flushes any remaining non-thinking text at stream end."""
        if self._in_think or not self._buf:
            self._buf = ""
            return ""
        tail = self._buf
        self._buf = ""
        return tail

    @staticmethod
    def _partial_tag_suffix_len(lowered: str, tag: str) -> int:
        max_len = min(len(lowered), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if lowered.endswith(tag[:length]):
                return length
        return 0


def build_ollama_messages(
    system_instruction: str,
    alternating_turns: Sequence[tuple[str, str]],
) -> list[dict[str, str]]:
    """Builds the Ollama /api/chat messages array from system instruction and alternating turns."""
    messages: list[dict[str, str]] = []
    if system_instruction and system_instruction.strip():
        messages.append({"role": "system", "content": system_instruction})
    for role, text in alternating_turns:
        if not text:
            continue
        norm_role = "assistant" if role == "assistant" else "user"
        messages.append({"role": norm_role, "content": text})
    return messages


def sanitized_ollama_notice(
    exc: Exception,
    *,
    base_url: str,
    model_name: str,
) -> str:
    """Returns a non-sensitive diagnostic notice when the local/LAN Ollama server cannot complete a request."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code == 404:
            return (
                f"> **Local LLM Notice (HTTP 404):** Model `{model_name}` was not found on "
                f"Ollama (`{base_url}`). Run `ollama pull {model_name}` on the Ollama host, "
                "then retry. Showing live local sheet search below.\n\n"
            )
        return (
            f"> **Local LLM Notice (HTTP {code}):** Ollama server returned an error. "
            "Showing live local sheet search below.\n\n"
        )
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return (
            f"> **Local LLM Notice (Unreachable):** Could not connect to Ollama at `{base_url}`. "
            "Verify Ollama is running and port `11434` is allowed on your local network. "
            "Showing live local sheet search below.\n\n"
        )
    if isinstance(exc, httpx.TimeoutException):
        return (
            "> **Local LLM Notice (Timeout):** The local Ollama server timed out before completing "
            "the response. Showing live local sheet search below.\n\n"
        )
    return (
        "> **Local LLM Notice:** Live Ollama request could not complete. "
        "Showing live local sheet search below.\n\n"
    )


def stream_ollama_chat(
    *,
    base_url: str,
    model_name: str,
    system_instruction: str,
    alternating_turns: Sequence[tuple[str, str]],
    num_ctx: int = 8192,
    keep_alive: str = "15m",
    timeout_seconds: float = 180.0,
    max_output_tokens: int = 2048,
    enable_thinking: bool = False,
) -> Iterator[tuple[str | None, str | None]]:
    """Streams visible text chunks from Ollama /api/chat while suppressing thinking and buffering code fences."""
    url = f"{base_url.rstrip('/')}/api/chat"
    messages = build_ollama_messages(system_instruction, alternating_turns)
    payload: dict[str, Any] = {
        "model": model_name,
        "stream": True,
        "think": bool(enable_thinking),
        "keep_alive": keep_alive,
        "options": {
            "num_ctx": int(num_ctx),
            "num_predict": int(max_output_tokens),
            "temperature": 0.2 if enable_thinking else 0.1,
        },
        "messages": messages,
    }

    timeout = httpx.Timeout(
        connect=10.0,
        read=float(timeout_seconds),
        write=30.0,
        pool=10.0,
    )
    think_stripper = StreamingThinkTagStripper()
    fence_buffer: list[str] = []
    pending_ticks = ""
    in_open_fence = False

    with httpx.Client(timeout=timeout) as client:
        with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("Skipping non-JSON Ollama stream line")
                    continue

                if isinstance(event, dict) and event.get("error"):
                    raise RuntimeError(f"Ollama stream error: {event['error']}")

                msg = event.get("message") if isinstance(event, dict) else None
                raw_content = (
                    msg.get("content", "") if isinstance(msg, dict) else ""
                )
                if not isinstance(raw_content, str) or not raw_content:
                    if isinstance(event, dict) and event.get("done"):
                        break
                    continue

                visible_text = think_stripper.process_chunk(raw_content)
                if not visible_text:
                    continue

                chunk_text = pending_ticks + visible_text
                pending_ticks = ""
                if not in_open_fence and "```" not in chunk_text:
                    if chunk_text.endswith("``"):
                        pending_ticks = "``"
                        chunk_text = chunk_text[:-2]
                    elif chunk_text.endswith("`"):
                        pending_ticks = "`"
                        chunk_text = chunk_text[:-1]
                    if chunk_text:
                        yield chunk_text, None
                    continue

                fence_buffer.append(chunk_text)
                joined_fence = "".join(fence_buffer)
                if joined_fence.count("```") % 2 == 1:
                    in_open_fence = True
                    continue
                in_open_fence = False
                fence_buffer.clear()
                yield joined_fence, None

    flushed_think = think_stripper.flush()
    tail = "".join(fence_buffer) + pending_ticks + flushed_think
    if tail:
        yield tail, None
