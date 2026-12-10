"""TDD tests for full local Ollama capabilities: dense /api/embed, app/-wide tool calling, and lean prompts."""

from __future__ import annotations

from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any

import httpx

from app import config as config_mod
from app import gemini_service
from app import ollama_provider
from app import semantic_rag
from app.config import settings
from app.ollama_grounding import prepare_ollama_system_instruction
from app.ollama_tools import build_ollama_tools, execute_ollama_tool
from app.security_guard import MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN
from app.sheets_service import SheetService, UserSheetAccessPolicy, sheet_service
from scripts import ollama_tunnel_proxy


def _build_residential_sheet(row_count: int = 20) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    for idx in range(row_count):
        month = (idx % 4) + 1
        rows.append(
            {
                "_Tab": "Residential",
                "Date Admitted": f"2026-0{month}-{(idx % 20) + 1:02d}",
                "Patient Name": f"Patient{idx + 1} Cruz",
                "Sex": "Female" if idx % 2 == 1 else "Male",
                "Municipality": "San Fernando" if idx % 3 == 0 else "Bauang",
                "Phase": "Senior Phase" if idx % 2 == 0 else "IPA",
                "Age": str(24 + (idx % 15)),
                "Status": "Active",
            }
        )
    return {
        "id": "wb-res-full",
        "mentionKey": "Form_4_Residential",
        "workbookTitle": "Form 4 v2 - Residential",
        "tabsSummary": "Residential",
        "tabNames": ["Residential"],
        "rowCount": len(rows),
        "headers": [
            "_Tab", "Date Admitted", "Patient Name", "Sex",
            "Municipality", "Phase", "Age", "Status",
        ],
        "rows": rows,
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1resfull001/edit",
        "spreadsheetId": "1resfull001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "12:00 UTC",
    }


def test_config_parses_local_embed_model_and_enable_tools(monkeypatch) -> None:
    """Verifies Settings parses LOCAL_LLM_EMBED_MODEL and LOCAL_LLM_ENABLE_TOOLS cleanly."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LOCAL_LLM_EMBED_MODEL", "bge-m3")
    monkeypatch.setenv("LOCAL_LLM_ENABLE_TOOLS", "false")
    loaded = config_mod.load_settings()
    assert loaded.local_llm_embed_model == "bge-m3"
    assert loaded.local_llm_enable_tools is False

    monkeypatch.delenv("LOCAL_LLM_EMBED_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_ENABLE_TOOLS", raising=False)
    defaults = config_mod.load_settings()
    assert defaults.local_llm_embed_model == "nomic-embed-text"
    assert defaults.local_llm_enable_tools is True


def test_semantic_rag_uses_ollama_embed_endpoint_with_headers_and_cooldown(
    monkeypatch,
) -> None:
    """Verifies semantic_rag calls Ollama /api/embed with auth headers, caches vectors, and cools down on 404."""
    captured: list[dict[str, Any]] = []

    class FakeEmbedResponse:
        def __init__(self, status_code: int, body: dict[str, Any]) -> None:
            self.status_code = status_code
            self._body = body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                req = httpx.Request("POST", "https://ollama.example.com/api/embed")
                raise httpx.HTTPStatusError(
                    f"HTTP {self.status_code}",
                    request=req,
                    response=httpx.Response(self.status_code, request=req),
                )

        def json(self) -> dict[str, Any]:
            return self._body

    class FakeEmbedClient:
        status_to_return = 200

        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> FakeEmbedClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]):
            captured.append({"url": url, "headers": headers, "json": json})
            inputs = json.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            return FakeEmbedResponse(
                self.status_to_return,
                {"embeddings": [[0.25, 0.75, 0.5] for _ in inputs]},
            )

    semantic_rag.reset_ollama_embed_state()
    monkeypatch.setattr(semantic_rag.httpx, "Client", FakeEmbedClient)
    monkeypatch.setattr(
        semantic_rag,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="",
            local_llm_base_url="https://ollama.example.com",
            local_llm_embed_model="nomic-embed-text",
            local_llm_api_key="embed-secret-token",
            cf_access_client_id="cf-id",
            cf_access_client_secret="cf-sec",
        ),
    )

    vecs = semantic_rag.get_batch_dense_embeddings(
        ["Formal Rehabilitation fee", "Drug Dependency Examination"]
    )
    assert len(vecs) == 2
    assert vecs[0] == (0.25, 0.75, 0.5)
    assert len(captured) == 1
    assert captured[0]["url"] == "https://ollama.example.com/api/embed"
    assert captured[0]["headers"]["Authorization"] == "Bearer embed-secret-token"
    assert captured[0]["headers"]["CF-Access-Client-Id"] == "cf-id"
    assert captured[0]["json"]["model"] == "nomic-embed-text"

    # Second query for same text hits RAM LRU cache -> zero extra HTTP calls
    q_vec = semantic_rag.get_query_dense_embedding("Formal Rehabilitation fee")
    assert q_vec == (0.25, 0.75, 0.5)
    assert len(captured) == 1

    # 404 (embed model not pulled yet) sets cooldown and degrades cleanly without crashing
    FakeEmbedClient.status_to_return = 404
    miss_vec = semantic_rag.get_query_dense_embedding("unseen query triggering 404")
    assert miss_vec == ()
    calls_after_404 = len(captured)
    # Subsequent call during cooldown skips HTTP immediately
    miss_vec_2 = semantic_rag.get_query_dense_embedding("second query during cooldown")
    assert miss_vec_2 == ()
    assert len(captured) == calls_after_404
    semantic_rag.reset_ollama_embed_state()


def test_tunnel_proxy_allows_api_embed_with_bearer_auth() -> None:
    """Verifies scripts/ollama_tunnel_proxy.py proxies POST /api/embed cleanly."""

    class MockUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path == "/api/embed":
                body = json.dumps({"embeddings": [[0.1, 0.2, 0.3]]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    proxy = ollama_tunnel_proxy.create_proxy_server(
        api_key="embed-proxy-secret-32bytes",
        host="127.0.0.1",
        port=0,
        upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}",
    )
    proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    proxy_thread.start()

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                f"http://127.0.0.1:{proxy.server_address[1]}/api/embed",
                headers={"Authorization": "Bearer embed-proxy-secret-32bytes"},
                json={"model": "nomic-embed-text", "input": ["hello"]},
            )
            assert resp.status_code == 200
            assert resp.json()["embeddings"] == [[0.1, 0.2, 0.3]]
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_ollama_tools_access_all_app_capabilities_with_strict_rbac() -> None:
    """Verifies all 4 Ollama tools cover sheets, knowledge/docs/terminologies, ML/TRC analytics, and CCF/sheet listing."""
    tools = build_ollama_tools()
    tool_names = {t["function"]["name"] for t in tools}
    assert tool_names == {
        "query_sheet_analytics",
        "search_trc_knowledge",
        "run_clinical_ml_analytics",
        "decode_ccf_or_list_sheets",
    }

    svc = SheetService()
    svc.set_cached_workbooks([_build_residential_sheet(20)])

    # 1. query_sheet_analytics with include_matching_rows=True for Admin vs Other-Info-Only non-admin
    admin_q = execute_ollama_tool(
        tool_name="query_sheet_analytics",
        arguments={
            "workbook_key": "Form_4_Residential",
            "filters": {"Municipality": "San Fernando"},
            "numeric_column": "Age",
            "include_matching_rows": True,
        },
        svc=svc,
        role="admin",
        access_policy=None,
    )
    assert admin_q["row_count"] == 7
    assert "matching_rows" in admin_q
    assert any("Patient1 Cruz" in r for r in admin_q["matching_rows"])

    redacted_policy = UserSheetAccessPolicy(
        role="user",
        approval_status="approved",
        grants=(("wb-res-full", False, True),),
    )
    redacted_q = execute_ollama_tool(
        tool_name="query_sheet_analytics",
        arguments={
            "workbook_key": "Form_4_Residential",
            "filters": {"Municipality": "San Fernando"},
            "include_matching_rows": True,
        },
        svc=svc,
        role="user",
        access_policy=redacted_policy,
    )
    assert "matching_rows" not in redacted_q
    assert "Patient1 Cruz" not in json.dumps(redacted_q)

    # Non-admin with Names access is strictly capped at MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN (15)
    named_policy = UserSheetAccessPolicy(
        role="staff",
        approval_status="approved",
        grants=(("wb-res-full", True, True),),
    )
    staff_q = execute_ollama_tool(
        tool_name="query_sheet_analytics",
        arguments={"workbook_key": "Form_4_Residential", "include_matching_rows": True},
        svc=svc,
        role="staff",
        access_policy=named_policy,
    )
    assert len(staff_q["matching_rows"]) <= MAX_NON_ADMIN_NAMED_RECORDS_PER_TURN

    # 2. search_trc_knowledge retrieves 2026 Pricelist & TRC terminology
    kb_res = execute_ollama_tool(
        tool_name="search_trc_knowledge",
        arguments={"query": "Formal Rehabilitation fee 2026 Pricelist", "db_number": 6},
        svc=svc,
        role="user",
        access_policy=None,
    )
    serialized_kb = json.dumps(kb_res)
    assert "17,500" in serialized_kb or "UPDATED-PRICELIST" in serialized_kb
    assert "terminology_profile" in kb_res

    # 3. run_clinical_ml_analytics executes forecast, trc_database, and clinical_pulse
    fc_res = execute_ollama_tool(
        tool_name="run_clinical_ml_analytics",
        arguments={"analysis_type": "forecast", "workbook_key": "Form_4_Residential"},
        svc=svc,
        role="admin",
        access_policy=None,
    )
    assert fc_res["ok"] is True
    assert fc_res["analysis_type"] == "forecast"

    pulse_res = execute_ollama_tool(
        tool_name="run_clinical_ml_analytics",
        arguments={"analysis_type": "clinical_pulse"},
        svc=svc,
        role="admin",
        access_policy=None,
    )
    assert pulse_res["ok"] is True
    assert "alerts" in pulse_res

    # 4. decode_ccf_or_list_sheets decodes CCF code and lists permitted sheets
    ccf_res = execute_ollama_tool(
        tool_name="decode_ccf_or_list_sheets",
        arguments={"ccf_code": "03-2026-03-001M"},
        svc=svc,
        role="admin",
        access_policy=None,
    )
    assert ccf_res["decoded_ccf"] is not None
    assert "Residential" in ccf_res["decoded_ccf"]["program"]
    assert len(ccf_res["permitted_sheets"]) == 1
    assert ccf_res["permitted_sheets"][0]["mention_key"] == "Form_4_Residential"


def test_ollama_stream_executes_tool_calls_and_falls_back_cleanly_on_non_tool_models(
    monkeypatch,
) -> None:
    """Verifies multi-turn Ollama tool-calling loop AND seamless HTTP 400 fallback for models like gemma3:4b."""
    requests_seen: list[dict[str, Any]] = []

    class ToolAwareResponse:
        def __init__(self, status_code: int, lines: list[str], error_body: str = "") -> None:
            self.status_code = status_code
            self._lines = lines
            self._error_body = error_body

        def __enter__(self) -> ToolAwareResponse:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def read(self) -> bytes:
            return self._error_body.encode("utf-8")

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                req = httpx.Request("POST", "http://localhost:11434/api/chat")
                resp = httpx.Response(
                    self.status_code,
                    request=req,
                    content=self._error_body.encode("utf-8"),
                )
                raise httpx.HTTPStatusError(
                    f"HTTP {self.status_code}", request=req, response=resp
                )

        def iter_lines(self):
            yield from self._lines

    # Scenario A: qwen3:8b issues a tool call, receives Python tool output, then streams grounded answer
    class ToolCallingClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> ToolCallingClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def stream(self, _method: str, _url: str, *, headers: dict[str, str], json: dict[str, Any]):
            requests_seen.append(json)
            if len(requests_seen) == 1:
                return ToolAwareResponse(
                    200,
                    [
                        json_dumps(
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "function": {
                                                "name": "query_sheet_analytics",
                                                "arguments": {
                                                    "workbook_key": "Form_4_Residential",
                                                    "filters": {"Municipality": "San Fernando"},
                                                },
                                            }
                                        }
                                    ],
                                },
                                "done": True,
                            }
                        )
                    ],
                )
            # Round 2 receives tool result in messages and emits final answer
            return ToolAwareResponse(
                200,
                [
                    json_dumps(
                        {
                            "message": {
                                "role": "assistant",
                                "content": "There are 7 active patients from San Fernando.",
                            },
                            "done": False,
                        }
                    ),
                    json_dumps({"message": {"role": "assistant", "content": ""}, "done": True}),
                ],
            )

    json_dumps = json.dumps
    ollama_provider.clear_non_tool_models_cache()
    monkeypatch.setattr(ollama_provider.httpx, "Client", ToolCallingClient)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="",
            local_llm_base_url="http://localhost:11434",
            local_llm_model="qwen3:8b",
            local_llm_enable_tools=True,
        ),
    )
    sheet_service.set_cached_workbooks([_build_residential_sheet(20)])

    frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Analyze San Fernando patients in @Form_4_Residential by age",
            role="admin",
            conversation_id="conv-ollama-tool-loop",
        )
    )
    events = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames
        if f.startswith("data: ")
    ]
    visible = "".join(e["content"] for e in events if e.get("type") == "text")
    assert "7 active patients from San Fernando" in visible
    assert len(requests_seen) == 2
    assert "tools" in requests_seen[0]
    assert any(m.get("role") == "tool" for m in requests_seen[1]["messages"])
    assert events[-1]["type"] == "done"

    # Scenario B: gemma3:4b returns HTTP 400 "does not support tools" -> caches & retries cleanly without tools
    fallback_reqs: list[dict[str, Any]] = []

    class NonToolModelClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> NonToolModelClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def stream(self, _method: str, _url: str, *, headers: dict[str, str], json: dict[str, Any]):
            fallback_reqs.append(json)
            if "tools" in json:
                return ToolAwareResponse(
                    400,
                    [],
                    error_body='{"error":"registry.ollama.ai/library/gemma3:4b does not support tools"}',
                )
            return ToolAwareResponse(
                200,
                [
                    json_dumps(
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Fallback grounded answer without tools.",
                            },
                            "done": False,
                        }
                    ),
                    json_dumps({"message": {"role": "assistant", "content": ""}, "done": True}),
                ],
            )

    ollama_provider.clear_non_tool_models_cache()
    monkeypatch.setattr(ollama_provider.httpx, "Client", NonToolModelClient)
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(
            settings,
            llm_provider="ollama",
            gemini_api_key="",
            local_llm_base_url="http://localhost:11434",
            local_llm_model="gemma3:4b",
            local_llm_enable_tools=True,
        ),
    )
    frames_b = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Analyze San Fernando patients in @Form_4_Residential by phase",
            role="admin",
            conversation_id="conv-ollama-nontool-fallback",
        )
    )
    events_b = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames_b
        if f.startswith("data: ")
    ]
    visible_b = "".join(e["content"] for e in events_b if e.get("type") == "text")
    assert "Fallback grounded answer without tools." in visible_b
    assert len(fallback_reqs) == 2
    assert "tools" in fallback_reqs[0]
    assert "tools" not in fallback_reqs[1]
    ollama_provider.clear_non_tool_models_cache()


def test_lean_local_prompt_profile_strips_unrelated_sections_by_task_mode() -> None:
    """Verifies Upgrade #4: Sheet mode strips institutional walls; Policy mode stays crisp & tool-ready."""
    svc = SheetService()
    svc.set_cached_workbooks([_build_residential_sheet(20)])

    heavy_sheet_prompt = (
        "You are HAMAKA.\n\n"
        "[ABOUT HAMAKA & DOH-TRCLU OFFICIAL REFERENCE KNOWLEDGE BASE]:\n"
        + ("Long institutional origin story paragraph. " * 200)
        + "\n\n[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS]:\nTotal Active Rows: 20\n"
    )
    lean_sheet = prepare_ollama_system_instruction(
        system_instruction=heavy_sheet_prompt,
        prompt="Analyze San Fernando patients in @Form_4_Residential",
        role="admin",
        access_policy=None,
        active_workbook_keys=("form_4_residential",),
        svc=svc,
        num_ctx=8192,
        max_output_tokens=1024,
        recent_history=(),
        tools_enabled=True,
    )
    assert "Long institutional origin story paragraph." not in lean_sheet
    assert "[DETERMINISTIC PYTHON FULL-SHEET ANALYTICS]:" in lean_sheet
    assert "[EXACT PYTHON-VERIFIED MATCHING ROWS FOR LOCAL MODEL]" in lean_sheet
    assert "[LOCAL PYTHON TOOLS AVAILABLE]:" in lean_sheet
    assert "[STRICT VERBATIM-NAME GROUNDING — LOCAL MODEL]" in lean_sheet
    assert len(lean_sheet) < len(heavy_sheet_prompt)

    policy_prompt = (
        "You are HAMAKA.\n\n"
        "[DETAILED EXCERPTS FROM OFFICIAL DOH-TRCLU REFERENCE DOCUMENTS (data_references/)]:\n"
        "Formal Rehabilitation: ₱17,500.00 / month.\n\n"
        "CHART / VISUALIZATION CAPABILITY:\n"
        + ("Long chart JSON schema documentation. " * 80)
    )
    lean_policy = prepare_ollama_system_instruction(
        system_instruction=policy_prompt,
        prompt="How much is Formal Rehabilitation?",
        role="user",
        access_policy=None,
        active_workbook_keys=(),
        svc=svc,
        num_ctx=8192,
        max_output_tokens=1024,
        recent_history=(),
        tools_enabled=True,
    )
    assert "Formal Rehabilitation: ₱17,500.00 / month." in lean_policy
    assert "Long chart JSON schema documentation." not in lean_policy
    assert "[LOCAL PYTHON TOOLS AVAILABLE]:" in lean_policy
