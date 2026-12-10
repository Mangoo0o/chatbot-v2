"""Unit and integration tests for Ollama provider (Cloudflare Tunnel + local auth proxy)."""

from __future__ import annotations

from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app import config as config_mod
from app import gemini_service
from app import ollama_provider
from app.config import settings
from app.sheets_service import sheet_service
from scripts import ollama_tunnel_proxy


def test_load_settings_parses_all_ollama_and_cloudflare_vars_and_validates_url(
    monkeypatch,
) -> None:
    """Verifies Settings defaults, URL scheme validation, keep_alive='0', and fallback flag."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "https://ollama.example.com/")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "gemma3:4b")
    monkeypatch.setenv("LOCAL_LLM_NUM_CTX", "16384")
    monkeypatch.setenv("LOCAL_LLM_KEEP_ALIVE", "0")
    monkeypatch.setenv("LOCAL_LLM_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "super-secret-bearer")
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "cf-id-123")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "cf-secret-456")
    monkeypatch.setenv("LOCAL_LLM_FALLBACK_TO_GEMINI", "true")

    loaded = config_mod.load_settings()
    assert loaded.llm_provider == "ollama"
    assert loaded.is_ollama_provider is True
    assert loaded.local_llm_base_url == "https://ollama.example.com"
    assert loaded.local_llm_model == "gemma3:4b"
    assert loaded.local_llm_num_ctx == 16384
    assert loaded.local_llm_keep_alive == "0"
    assert loaded.local_llm_timeout_seconds == 120.0
    assert loaded.local_llm_api_key == "super-secret-bearer"
    assert loaded.cf_access_client_id == "cf-id-123"
    assert loaded.cf_access_client_secret == "cf-secret-456"
    assert loaded.local_llm_fallback_to_gemini is True

    # Invalid URL schemes must fall back safely to http://localhost:11434
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "file:///etc/passwd")
    monkeypatch.setenv("LOCAL_LLM_FALLBACK_TO_GEMINI", "false")
    invalid_url_cfg = config_mod.load_settings()
    assert invalid_url_cfg.local_llm_base_url == "http://localhost:11434"
    assert invalid_url_cfg.local_llm_fallback_to_gemini is False


def test_build_ollama_headers_injects_and_omits_auth_headers() -> None:
    """Verifies Bearer and Cloudflare Access headers are attached only when configured."""
    bare = ollama_provider.build_ollama_headers()
    assert bare == {"Content-Type": "application/json"}
    assert "Authorization" not in bare
    assert "CF-Access-Client-Id" not in bare
    assert "CF-Access-Client-Secret" not in bare

    # Partial Cloudflare Access credentials must NOT emit partial headers
    partial_cf = ollama_provider.build_ollama_headers(
        api_key="tok-abc",
        cf_access_client_id="only-id-no-secret",
        cf_access_client_secret="",
    )
    assert partial_cf["Authorization"] == "Bearer tok-abc"
    assert "CF-Access-Client-Id" not in partial_cf
    assert "CF-Access-Client-Secret" not in partial_cf

    full = ollama_provider.build_ollama_headers(
        api_key="tok-abc",
        cf_access_client_id="cf-id",
        cf_access_client_secret="cf-sec",
    )
    assert full["Authorization"] == "Bearer tok-abc"
    assert full["CF-Access-Client-Id"] == "cf-id"
    assert full["CF-Access-Client-Secret"] == "cf-sec"


def test_ollama_sse_stream_forwards_ctx_keep_alive_headers_and_strips_thinking(
    monkeypatch,
) -> None:
    """Verifies SSE token streaming, headers, num_ctx, keep_alive='0', temperature=0.0, and thought suppression."""
    captured: dict[str, Any] = {}

    ndjson_lines = [
        json.dumps(
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "thinking": "HIDDEN_STRUCTURED_THOUGHT",
                },
                "done": False,
            }
        ),
        json.dumps({"message": {"role": "assistant", "content": "<thi"}, "done": False}),
        json.dumps(
            {
                "message": {
                    "role": "assistant",
                    "content": "nk>HIDDEN_TAG_THOUGHT</th",
                },
                "done": False,
            }
        ),
        json.dumps(
            {
                "message": {
                    "role": "assistant",
                    "content": "ink>\n\nActive census: ",
                },
                "done": False,
            }
        ),
        json.dumps(
            {
                "message": {
                    "role": "assistant",
                    "content": "12 Patients in Residential Program.",
                },
                "done": False,
            }
        ),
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

        def stream(
            self,
            method: str,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, Any],
        ):
            captured["method"] = method
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return FakeResponse()

    monkeypatch.setattr(ollama_provider.httpx, "Client", FakeClient)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="",
            local_llm_base_url="https://ollama.example.com",
            local_llm_model="gemma3:4b",
            local_llm_num_ctx=16384,
            local_llm_keep_alive="0",
            local_llm_timeout_seconds=120.0,
            local_llm_api_key="proxy-token-xyz",
            cf_access_client_id="cf-client-id-1",
            cf_access_client_secret="cf-client-secret-2",
        ),
    )
    sheet_service.set_cached_workbooks([])

    raw_frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Summarize active Residential Patients in Taglish",
            role="admin",
            conversation_id="conv-ollama-stream",
        )
    )
    events = [
        json.loads(frame.removeprefix("data: ").strip())
        for frame in raw_frames
        if frame.startswith("data: ")
    ]

    assert captured["method"] == "POST"
    assert captured["url"] == "https://ollama.example.com/api/chat"
    assert captured["headers"]["Authorization"] == "Bearer proxy-token-xyz"
    assert captured["headers"]["CF-Access-Client-Id"] == "cf-client-id-1"
    assert captured["headers"]["CF-Access-Client-Secret"] == "cf-client-secret-2"
    assert captured["json"]["model"] == "gemma3:4b"
    assert captured["json"]["stream"] is True
    assert captured["json"]["keep_alive"] == "0"
    assert captured["json"]["options"]["num_ctx"] == 16384
    assert captured["json"]["options"]["temperature"] == 0.0
    # Non-thinking models like gemma3:4b must not receive a "think" key that older Ollama rejects
    assert "think" not in captured["json"]

    assert events[0] == {"status": "thinking"}
    visible = "".join(e["content"] for e in events if e.get("type") == "text")
    assert visible == "Active census: 12 Patients in Residential Program."
    assert "HIDDEN_STRUCTURED_THOUGHT" not in visible
    assert "HIDDEN_TAG_THOUGHT" not in visible
    assert events[-1]["type"] == "done"
    assert events[-1]["model_used"] == "ollama/gemma3:4b"


def test_ollama_stream_emits_sse_keepalive_during_slow_prefill(monkeypatch) -> None:
    """Verifies SSE thinking keepalive pings fire while waiting for first token (Cloudflare 100s guard)."""

    class SlowFakeResponse:
        status_code = 200

        def __enter__(self) -> SlowFakeResponse:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_lines(self):
            time.sleep(0.18)
            yield json.dumps(
                {"message": {"role": "assistant", "content": "Ready after prefill."}, "done": False}
            )
            yield json.dumps({"message": {"role": "assistant", "content": ""}, "done": True})

    class SlowFakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> SlowFakeClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def stream(self, *_args: Any, **_kwargs: Any):
            return SlowFakeResponse()

    monkeypatch.setattr(ollama_provider.httpx, "Client", SlowFakeClient)
    events = list(
        ollama_provider.stream_ollama_chat(
            base_url="https://ollama.example.com",
            model_name="gemma3:4b",
            system_instruction="You are HAMAKA.",
            alternating_turns=[("user", "Hello")],
            keepalive_interval_seconds=0.05,
        )
    )
    keepalives = [e for e in events if e.kind == "keepalive"]
    texts = "".join(e.text for e in events if e.kind == "text")
    assert len(keepalives) >= 1
    assert texts == "Ready after prefill."


@pytest.mark.parametrize(
    ("exc_factory", "expected_phrase"),
    [
        (
            lambda url: httpx.ConnectError(
                "Connection refused", request=httpx.Request("POST", url)
            ),
            "Local AI is currently offline",
        ),
        (
            lambda url: httpx.HTTPStatusError(
                "Bad Gateway",
                request=httpx.Request("POST", url),
                response=httpx.Response(502, request=httpx.Request("POST", url)),
            ),
            "Local AI is currently offline",
        ),
        (
            lambda url: httpx.HTTPStatusError(
                "Cloudflare Connection Timed Out",
                request=httpx.Request("POST", url),
                response=httpx.Response(522, request=httpx.Request("POST", url)),
            ),
            "Local AI is currently offline",
        ),
        (
            lambda url: httpx.HTTPStatusError(
                "Forbidden",
                request=httpx.Request("POST", url),
                response=httpx.Response(403, request=httpx.Request("POST", url)),
            ),
            "Local AI Notice (Auth)",
        ),
        (
            lambda url: httpx.ReadTimeout(
                "Read timed out", request=httpx.Request("POST", url)
            ),
            "Local AI Notice (Timeout)",
        ),
    ],
)
def test_ollama_offline_tunnel_errors_degrade_cleanly_without_leaking_url(
    monkeypatch,
    exc_factory,
    expected_phrase: str,
) -> None:
    """Verifies 502/522/403/ConnectError/Timeout degrade cleanly and never leak the tunnel URL."""
    secret_tunnel_url = "https://private-clinic-xyz.trycloudflare.com"

    class FailingClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> FailingClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def stream(self, _method: str, url: str, **_kwargs: Any):
            raise exc_factory(url)

    monkeypatch.setattr(ollama_provider.httpx, "Client", FailingClient)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="",
            local_llm_base_url=secret_tunnel_url,
            local_llm_model="gemma3:4b",
            local_llm_fallback_to_gemini=False,
        ),
    )
    sheet_service.set_cached_workbooks([])

    frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Summarize active patients across sheets",
            role="admin",
            conversation_id="conv-ollama-err",
        )
    )
    events = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames
        if f.startswith("data: ")
    ]
    visible = "".join(e["content"] for e in events if e.get("type") == "text")
    assert expected_phrase in visible
    assert secret_tunnel_url not in visible
    assert "trycloudflare.com" not in visible
    assert events[-1]["type"] == "done"


def test_ollama_offline_falls_back_to_gemini_when_enabled(monkeypatch) -> None:
    """Verifies LOCAL_LLM_FALLBACK_TO_GEMINI=true falls back to Gemini when the PC/tunnel is offline."""

    class OfflineOllamaClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> OfflineOllamaClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def stream(self, _method: str, url: str, **_kwargs: Any):
            raise httpx.ConnectError(
                "Tunnel offline", request=httpx.Request("POST", url)
            )

    class FakeGeminiModels:
        def generate_content_stream(self, **_kwargs: Any):
            yield SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    text="Gemini cloud fallback answer.", thought=False
                                )
                            ]
                        )
                    )
                ]
            )

    class FakeGeminiClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.models = FakeGeminiModels()

    gemini_service._CLIENT_CACHE.clear()
    monkeypatch.setattr(ollama_provider.httpx, "Client", OfflineOllamaClient)
    monkeypatch.setattr(gemini_service.genai, "Client", FakeGeminiClient)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="test-fallback-gemini-key",
            local_llm_base_url="https://ollama.example.com",
            local_llm_model="gemma3:4b",
            local_llm_fallback_to_gemini=True,
        ),
    )
    sheet_service.set_cached_workbooks([])

    frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Explain the clinical difference between MedDetox and Residential care",
            role="admin",
            conversation_id="conv-ollama-gemini-fb",
        )
    )
    events = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames
        if f.startswith("data: ")
    ]
    visible = "".join(e["content"] for e in events if e.get("type") == "text")
    assert "Gemini cloud fallback answer." in visible
    assert "Local AI is currently offline" not in visible
    assert events[-1]["type"] == "done"
    assert events[-1]["model_used"].startswith("gemini-")


def test_ollama_rbac_zero_leakage_strips_restricted_rows_before_sending(
    monkeypatch,
) -> None:
    """Verifies restricted tabs, columns, and Admin Only rows never leave Railway in the Ollama payload."""
    captured_payload: dict[str, Any] = {}

    class CapturingResponse:
        status_code = 200

        def __enter__(self) -> CapturingResponse:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_lines(self):
            yield json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": "Safe public summary returned.",
                    },
                    "done": False,
                }
            )
            yield json.dumps({"message": {"role": "assistant", "content": ""}, "done": True})

    class CapturingClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> CapturingClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def stream(self, _method: str, _url: str, *, headers: dict[str, str], json: dict[str, Any]):
            captured_payload.update(json)
            return CapturingResponse()

    monkeypatch.setattr(ollama_provider.httpx, "Client", CapturingClient)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="",
            local_llm_base_url="https://ollama.example.com",
            local_llm_model="gemma3:4b",
        ),
    )

    sheet_service.set_cached_workbooks(
        [
            {
                "id": "wb-public-1",
                "workbookTitle": "Public Clinic Census",
                "mentionKey": "PublicClinic",
                "accessLevel": "Public",
                "tabsSummary": "OPD, Admin_Notes",
                "headers": [
                    "Service",
                    "Status",
                    "Internal Admin Notes",
                    "Access_Level",
                    "_Tab",
                ],
                "rows": [
                    {
                        "Service": "OPD Checkup",
                        "Status": "Active",
                        "Internal Admin Notes": "SECRET_COLUMN_LEAK_XYZ",
                        "Access_Level": "Public",
                        "_Tab": "OPD",
                    },
                    {
                        "Service": "VIP_SECRET_ROW_999",
                        "Status": "Active",
                        "Internal Admin Notes": "TOP_SECRET_ROW",
                        "Access_Level": "Admin Only",
                        "_Tab": "OPD",
                    },
                    {
                        "Service": "RESTRICTED_TAB_SECRET_777",
                        "Status": "Active",
                        "Internal Admin Notes": "HIDDEN_TAB_NOTE",
                        "Access_Level": "Public",
                        "_Tab": "Admin_Notes",
                    },
                ],
            },
            {
                "id": "wb-admin-only",
                "workbookTitle": "Confidential Payroll",
                "mentionKey": "Payroll",
                "accessLevel": "Admin Only",
                "tabsSummary": "Payroll",
                "headers": ["Staff", "Salary"],
                "rows": [{"Staff": "ADMIN_ONLY_WORKBOOK_SECRET", "Salary": "999999"}],
            },
        ]
    )

    frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Give a brief clinical overview of @PublicClinic services",
            role="user",
            conversation_id="conv-ollama-rbac",
        )
    )
    events = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames
        if f.startswith("data: ")
    ]
    assert events[-1]["type"] == "done"

    serialized_outbound = json.dumps(captured_payload)
    assert "OPD Checkup" in serialized_outbound
    assert "SECRET_COLUMN_LEAK_XYZ" not in serialized_outbound
    assert "VIP_SECRET_ROW_999" not in serialized_outbound
    assert "RESTRICTED_TAB_SECRET_777" not in serialized_outbound
    assert "ADMIN_ONLY_WORKBOOK_SECRET" not in serialized_outbound


def test_local_auth_proxy_rejects_unauthenticated_and_streams_valid_requests() -> None:
    """Verifies scripts/ollama_tunnel_proxy.py enforces Bearer auth (401), allowlist (404), and streams."""

    class MockOllamaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/tags":
                body = json.dumps({"models": [{"name": "gemma3:4b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            chunks = [
                (json.dumps({"message": {"content": "Hello "}, "done": False}) + "\n").encode("utf-8"),
                (json.dumps({"message": {"content": "clinic!"}, "done": False}) + "\n").encode("utf-8"),
                (json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode("utf-8"),
            ]
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                self.wfile.write(chunk)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockOllamaHandler)
    upstream_port = upstream.server_address[1]
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    proxy = ollama_tunnel_proxy.create_proxy_server(
        api_key="test-proxy-secret-32bytes",
        host="127.0.0.1",
        port=0,
        upstream_url=f"http://127.0.0.1:{upstream_port}",
    )
    proxy_port = proxy.server_address[1]
    proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    proxy_thread.start()

    base = f"http://127.0.0.1:{proxy_port}"
    try:
        with httpx.Client(timeout=10.0) as client:
            # 1. Missing Authorization header -> 401
            r_missing = client.get(f"{base}/api/tags")
            assert r_missing.status_code == 401

            # 2. Wrong Bearer token -> 401
            r_wrong = client.post(
                f"{base}/api/chat",
                headers={"Authorization": "Bearer wrong-token"},
                json={"model": "gemma3:4b", "messages": []},
            )
            assert r_wrong.status_code == 401

            # 3. Disallowed endpoint even with valid token -> 404
            r_blocked = client.post(
                f"{base}/api/delete",
                headers={"Authorization": "Bearer test-proxy-secret-32bytes"},
                json={"name": "gemma3:4b"},
            )
            assert r_blocked.status_code == 404

            # 4. Valid GET /api/tags -> 200
            r_tags = client.get(
                f"{base}/api/tags",
                headers={"Authorization": "Bearer test-proxy-secret-32bytes"},
            )
            assert r_tags.status_code == 200
            assert r_tags.json()["models"][0]["name"] == "gemma3:4b"

            # 5. Valid streaming POST /api/chat -> 200 with streamed NDJSON tokens
            streamed_parts: list[str] = []
            with client.stream(
                "POST",
                f"{base}/api/chat",
                headers={"Authorization": "Bearer test-proxy-secret-32bytes"},
                json={"model": "gemma3:4b", "stream": True, "messages": []},
            ) as resp:
                assert resp.status_code == 200
                for line in resp.iter_lines():
                    if not line:
                        continue
                    obj = json.loads(line)
                    content = obj.get("message", {}).get("content", "")
                    if content:
                        streamed_parts.append(content)
            assert "".join(streamed_parts) == "Hello clinic!"
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()
