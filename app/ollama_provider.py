"""Ollama streaming provider for HAMAKA (local dev & Railway + Cloudflare Tunnel)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import json
import logging
import queue
import threading
from typing import Any, Literal

import httpx

logger = logging.getLogger(__name__)

_OPEN_THINK_TAG = "<think>"
_CLOSE_THINK_TAG = "</think>"
_DEFAULT_KEEPALIVE_INTERVAL_SECONDS = 15.0
_TUNNEL_OFFLINE_HTTP_STATUSES = frozenset({502, 503, 504, 520, 521, 522, 523, 524, 530})
_THINK_PARAM_MODEL_PREFIXES = ("qwen3", "deepseek-r1", "qwq")


@dataclass(frozen=True)
class OllamaStreamEvent:
    """Single item emitted by stream_ollama_chat."""

    kind: Literal["text", "keepalive"]
    text: str = ""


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


def build_ollama_headers(
    *,
    api_key: str = "",
    cf_access_client_id: str = "",
    cf_access_client_secret: str = "",
) -> dict[str, str]:
    """Builds outbound HTTP headers for Ollama, attaching optional Bearer and Cloudflare Access credentials."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    clean_key = (api_key or "").strip()
    if clean_key:
        headers["Authorization"] = f"Bearer {clean_key}"

    clean_cf_id = (cf_access_client_id or "").strip()
    clean_cf_secret = (cf_access_client_secret or "").strip()
    if clean_cf_id and clean_cf_secret:
        headers["CF-Access-Client-Id"] = clean_cf_id
        headers["CF-Access-Client-Secret"] = clean_cf_secret
    return headers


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


def _supports_think_param(model_name: str) -> bool:
    low = (model_name or "").strip().lower()
    return any(low.startswith(prefix) for prefix in _THINK_PARAM_MODEL_PREFIXES)


def sanitized_ollama_notice(exc: Exception) -> str:
    """Returns a non-sensitive user notice for offline PC / tunnel / auth errors without leaking URLs or secrets."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return (
                "> **Local AI Notice (Auth):** Local AI is currently unavailable due to tunnel "
                "authentication settings. Contact an Admin if this persists. Showing live local "
                "sheet search below.\n\n"
            )
        if code == 404:
            return (
                "> **Local AI Notice (Model Unavailable):** The configured local AI model is not "
                "currently available on the host PC. Showing live local sheet search below.\n\n"
            )
        if code in _TUNNEL_OFFLINE_HTTP_STATUSES:
            return (
                "> **Local AI is currently offline:** The local AI host PC or tunnel could not be "
                "reached right now. Showing live local sheet search below.\n\n"
            )
        return (
            "> **Local AI is currently offline:** The local AI service returned an upstream error. "
            "Showing live local sheet search below.\n\n"
        )
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return (
            "> **Local AI is currently offline:** The local AI host PC appears to be turned off, "
            "asleep, or unreachable right now. Showing live local sheet search below.\n\n"
        )
    if isinstance(exc, httpx.TimeoutException):
        return (
            "> **Local AI Notice (Timeout):** The local AI host took too long to respond. "
            "Showing live local sheet search below.\n\n"
        )
    return (
        "> **Local AI is currently offline:** Could not complete the live local AI request. "
        "Showing live local sheet search below.\n\n"
    )


def _iter_ollama_visible_chunks(
    *,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    cancel_event: threading.Event,
) -> Iterator[str]:
    """Streams visible text chunks from Ollama /api/chat with thinking suppression and atomic fence buffering."""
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
        with client.stream("POST", url, headers=headers, json=payload) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines():
                if cancel_event.is_set():
                    return
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("Skipping non-JSON Ollama stream line")
                    continue

                if isinstance(event, dict) and event.get("error"):
                    raise RuntimeError("Ollama upstream stream error")

                msg = event.get("message") if isinstance(event, dict) else None
                # Explicitly ignore msg.get("thinking") so internal reasoning never leaks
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
                        yield chunk_text
                    continue

                fence_buffer.append(chunk_text)
                joined_fence = "".join(fence_buffer)
                if joined_fence.count("```") % 2 == 1:
                    in_open_fence = True
                    continue
                in_open_fence = False
                fence_buffer.clear()
                yield joined_fence

    flushed_think = think_stripper.flush()
    tail = "".join(fence_buffer) + pending_ticks + flushed_think
    if tail:
        yield tail


def stream_ollama_chat(
    *,
    base_url: str,
    model_name: str,
    system_instruction: str,
    alternating_turns: Sequence[tuple[str, str]],
    num_ctx: int = 8192,
    keep_alive: str = "5m",
    timeout_seconds: float = 120.0,
    max_output_tokens: int = 2048,
    api_key: str = "",
    cf_access_client_id: str = "",
    cf_access_client_secret: str = "",
    enable_thinking: bool = False,
    keepalive_interval_seconds: float = _DEFAULT_KEEPALIVE_INTERVAL_SECONDS,
) -> Iterator[OllamaStreamEvent]:
    """Streams Ollama /api/chat events with SSE keepalive pings during slow prompt prefill."""
    url = f"{base_url.rstrip('/')}/api/chat"
    headers = build_ollama_headers(
        api_key=api_key,
        cf_access_client_id=cf_access_client_id,
        cf_access_client_secret=cf_access_client_secret,
    )
    messages = build_ollama_messages(system_instruction, alternating_turns)
    payload: dict[str, Any] = {
        "model": model_name,
        "stream": True,
        "keep_alive": keep_alive,
        "options": {
            "num_ctx": int(num_ctx),
            "temperature": 0.0,
            "num_predict": int(max_output_tokens),
        },
        "messages": messages,
    }
    if _supports_think_param(model_name):
        payload["think"] = bool(enable_thinking)

    item_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=64)
    cancel_event = threading.Event()

    def _put_or_cancel(item: tuple[str, Any]) -> bool:
        while not cancel_event.is_set():
            try:
                item_queue.put(item, timeout=0.25)
                return True
            except queue.Full:
                continue
        return False

    def _producer() -> None:
        try:
            for chunk in _iter_ollama_visible_chunks(
                url=url,
                headers=headers,
                payload=payload,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            ):
                if not _put_or_cancel(("text", chunk)):
                    return
            _put_or_cancel(("done", None))
        except Exception as exc:
            _put_or_cancel(("error", exc))

    worker = threading.Thread(
        target=_producer,
        name="hamaka-ollama-stream",
        daemon=True,
    )
    worker.start()

    poll_interval = max(0.05, float(keepalive_interval_seconds))
    try:
        while True:
            try:
                kind, value = item_queue.get(timeout=poll_interval)
            except queue.Empty:
                yield OllamaStreamEvent(kind="keepalive")
                continue

            if kind == "text":
                yield OllamaStreamEvent(kind="text", text=value)
            elif kind == "done":
                return
            elif kind == "error":
                raise value
    finally:
        cancel_event.set()
