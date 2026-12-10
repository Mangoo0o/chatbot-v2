"""Dependency-light local Bearer-auth reverse proxy for Ollama Quick Tunnels.

Listens on 127.0.0.1:11435 (configurable), verifies `Authorization: Bearer <LOCAL_LLM_API_KEY>`
using constant-time comparison (`hmac.compare_digest`), and proxies ONLY `POST /api/chat`
and `GET /api/tags` to local Ollama (`http://127.0.0.1:11434`) with real-time NDJSON streaming.

Usage (Windows PowerShell):
    $env:LOCAL_LLM_API_KEY = "replace-with-a-32-byte-random-secret"
    python scripts/ollama_tunnel_proxy.py
"""

from __future__ import annotations

import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import sys
from typing import Any
from urllib.parse import urlsplit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ollama_tunnel_proxy")

MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB
UPSTREAM_TIMEOUT_SECONDS = 300.0
ALLOWED_ENDPOINTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/api/chat"),
        ("POST", "/api/embed"),
        ("GET", "/api/tags"),
    }
)


def is_authorized(auth_header: str | None, expected_key: str) -> bool:
    """Verifies `Authorization: Bearer <token>` in constant time."""
    if not expected_key or not auth_header:
        return False
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    provided = parts[1].strip()
    if not provided:
        return False
    return hmac.compare_digest(
        provided.encode("utf-8"), expected_key.encode("utf-8")
    )


def _parse_upstream(upstream_url: str) -> tuple[str, str, int]:
    parsed = urlsplit((upstream_url or "http://127.0.0.1:11434").strip())
    scheme = (parsed.scheme or "http").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported upstream scheme: {scheme}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, port


class OllamaAuthProxyServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying immutable proxy configuration."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        api_key: str,
        upstream_url: str = "http://127.0.0.1:11434",
        upstream_timeout: float = UPSTREAM_TIMEOUT_SECONDS,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("LOCAL_LLM_API_KEY must be set and non-empty.")
        self.api_key = api_key.strip()
        self.upstream_scheme, self.upstream_host, self.upstream_port = (
            _parse_upstream(upstream_url)
        )
        self.upstream_timeout = float(upstream_timeout)
        super().__init__(server_address, _OllamaProxyHandler)


class _OllamaProxyHandler(BaseHTTPRequestHandler):
    """Authenticates and streams allowed Ollama endpoints without buffering NDJSON tokens."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Never log Authorization headers or tokens; log method/path/status only.
        logger.info("%s - %s", self.address_string(), format % args)

    def _drain_small_body(self) -> None:
        """Drains small unread POST bodies before returning 401/404 so Windows TCP sends FIN instead of RST."""
        raw_len = self.headers.get("Content-Length", "").strip()
        if not raw_len:
            return
        try:
            length = int(raw_len)
        except ValueError:
            return
        if 0 < length <= 65536:
            self.rfile.read(length)

    def _send_json(
        self,
        status_code: int,
        payload: dict[str, str],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.close_connection = True
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _check_auth(self) -> bool:
        server: OllamaAuthProxyServer = self.server  # type: ignore[assignment]
        if not is_authorized(self.headers.get("Authorization"), server.api_key):
            self._drain_small_body()
            self._send_json(
                401,
                {"error": "Unauthorized"},
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return False
        return True

    def _proxy_request(self, method: str) -> None:
        if not self._check_auth():
            return

        clean_path = urlsplit(self.path).path
        if (method, clean_path) not in ALLOWED_ENDPOINTS:
            self._drain_small_body()
            self._send_json(404, {"error": "Endpoint not allowed"})
            return

        body = b""
        if method == "POST":
            raw_len = self.headers.get("Content-Length", "0").strip()
            try:
                content_length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return
            if content_length < 0 or content_length > MAX_REQUEST_BODY_BYTES:
                self._send_json(413, {"error": "Payload too large"})
                return
            body = self.rfile.read(content_length) if content_length > 0 else b""

        server: OllamaAuthProxyServer = self.server  # type: ignore[assignment]
        conn_cls = (
            http.client.HTTPSConnection
            if server.upstream_scheme == "https"
            else http.client.HTTPConnection
        )
        conn = conn_cls(
            server.upstream_host,
            server.upstream_port,
            timeout=server.upstream_timeout,
        )
        try:
            fwd_headers = {
                "Content-Type": self.headers.get(
                    "Content-Type", "application/json"
                ),
                "Accept": self.headers.get("Accept", "*/*"),
            }
            if method == "POST":
                fwd_headers["Content-Length"] = str(len(body))

            conn.request(method, clean_path, body=body if method == "POST" else None, headers=fwd_headers)
            upstream_resp = conn.getresponse()

            content_type = upstream_resp.getheader(
                "Content-Type", "application/json"
            )
            upstream_length = upstream_resp.getheader("Content-Length")

            self.send_response(upstream_resp.status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")

            if upstream_length is not None:
                self.send_header("Content-Length", upstream_length)
                self.end_headers()
                remaining = int(upstream_length)
                while remaining > 0:
                    chunk = upstream_resp.read(min(8192, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    remaining -= len(chunk)
            else:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    line = upstream_resp.readline()
                    if not line:
                        break
                    self.wfile.write(f"{len(line):x}\r\n".encode("ascii"))
                    self.wfile.write(line)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (OSError, http.client.HTTPException) as exc:
            logger.error("Upstream Ollama error: %s", type(exc).__name__)
            self._send_json(502, {"error": "Local Ollama upstream unavailable"})
        finally:
            conn.close()

    def do_GET(self) -> None:  # noqa: N802
        self._proxy_request("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._proxy_request("POST")


def create_proxy_server(
    *,
    api_key: str,
    host: str = "127.0.0.1",
    port: int = 11435,
    upstream_url: str = "http://127.0.0.1:11434",
) -> OllamaAuthProxyServer:
    """Creates a configured OllamaAuthProxyServer instance."""
    return OllamaAuthProxyServer(
        (host, int(port)),
        api_key=api_key,
        upstream_url=upstream_url,
    )


def main() -> int:
    """Entrypoint reading configuration strictly from environment variables."""
    api_key = os.getenv("LOCAL_LLM_API_KEY", "").strip()
    if not api_key:
        logger.error(
            "LOCAL_LLM_API_KEY is not set. Refusing to start an unauthenticated proxy."
        )
        return 1

    host = os.getenv("OLLAMA_PROXY_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.getenv("OLLAMA_PROXY_PORT", "11435").strip() or "11435")
    upstream = (
        os.getenv("OLLAMA_UPSTREAM_URL", "http://127.0.0.1:11434").strip()
        or "http://127.0.0.1:11434"
    )

    server = create_proxy_server(
        api_key=api_key, host=host, port=port, upstream_url=upstream
    )
    logger.info(
        "Ollama auth proxy listening on http://%s:%d -> %s (allowed: POST /api/chat, GET /api/tags)",
        host,
        port,
        upstream,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down Ollama auth proxy.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
