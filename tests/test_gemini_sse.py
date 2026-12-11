"""Tests for Gemini 3.8 Flash SSE streaming and hidden-thinking suppression."""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace
from typing import Any

from app import gemini_service
from app.config import settings
from app.sheets_service import sheet_service


def test_sse_stream_filters_out_all_thought_and_thought_summary_chunks(
    monkeypatch,
) -> None:
    """Verifies that internal thinking chunks (including step.start/step.stop) never leak to the SSE stream."""
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-gemini-key"),
    )

    fake_events = [
        SimpleNamespace(
            event_type="interaction.start",
            interaction=SimpleNamespace(id="int_12345"),
        ),
        SimpleNamespace(
            event_type="step.start",
            step=SimpleNamespace(type="thought"),
        ),
        SimpleNamespace(
            event_type="content.delta",
            delta=SimpleNamespace(
                type="text",
                text="SECRET_STEP_THINKING_MUST_NOT_LEAK",
            ),
        ),
        SimpleNamespace(event_type="step.stop"),
        SimpleNamespace(
            event_type="content.delta",
            delta=SimpleNamespace(
                type="thought",
                text="INTERNAL_REASONING_STEP_DO_NOT_LEAK",
                thought=True,
            ),
        ),
        {
            "type": "thought_summary",
            "thought_summary": " Thinking summary that must remain hidden ",
            "text": "HIDDEN_SUMMARY_TEXT",
        },
        SimpleNamespace(
            event_type="content.delta",
            delta=SimpleNamespace(
                type="text",
                text="Verified clinical summary: ",
                thought=False,
            ),
        ),
        {
            "event_type": "content.delta",
            "delta": {
                "type": "text",
                "text": "2 active OPD records found.",
            },
        },
    ]

    captured_kwargs: dict[str, Any] = {}

    class FakeInteractions:
        def create(self, **kwargs: Any):
            captured_kwargs.update(kwargs)
            return iter(fake_events)

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.interactions = FakeInteractions()

    gemini_service._CLIENT_CACHE.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)
    sheet_service.set_cached_workbooks([])

    completed_data: dict[str, Any] = {}

    def on_done(full_text: str, int_id: str | None) -> None:
        completed_data["text"] = full_text
        completed_data["id"] = int_id

    raw_frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Summarize active OPD records",
            role="admin",
            conversation_id="conv-001",
            model_name="gemini-3.8-flash",
            previous_interaction_id="prev_999",
            on_complete=on_done,
        )
    )

    parsed_events = [
        json.loads(frame.removeprefix("data: ").strip())
        for frame in raw_frames
        if frame.startswith("data: ")
    ]

    assert captured_kwargs["model"] == "gemini-3.8-flash"
    assert captured_kwargs["stream"] is True
    assert captured_kwargs["previous_interaction_id"] == "prev_999"
    assert captured_kwargs["generation_config"]["thinking_level"] in (
        "medium",
        "high",
    )
    assert captured_kwargs["generation_config"]["thinking_summaries"] == "none"

    assert parsed_events[0] == {"status": "thinking"}

    text_events = [e for e in parsed_events if e.get("type") == "text"]
    combined_visible = "".join(e["content"] for e in text_events)
    assert (
        combined_visible
        == "Verified clinical summary: 2 active OPD records found."
    )
    assert "SECRET_STEP_THINKING_MUST_NOT_LEAK" not in combined_visible
    assert "INTERNAL_REASONING_STEP_DO_NOT_LEAK" not in combined_visible
    assert "HIDDEN_SUMMARY_TEXT" not in combined_visible

    done_evt = parsed_events[-1]
    assert done_evt["type"] == "done"
    assert done_evt["conversation_id"] == "conv-001"
    assert done_evt["interaction_id"] == "int_12345"
    assert isinstance(done_evt.get("follow_ups"), list)
    assert completed_data["text"] == combined_visible
    assert completed_data["id"] == "int_12345"


def test_sse_stream_mid_stream_error_emits_interrupted_notice(monkeypatch) -> None:
    """Verifies that if an error occurs after partial text was yielded, an interrupted notice is emitted instead of duplicate fallback."""
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-gemini-key-2"),
    )

    class MidStreamErrorInteractions:
        def create(self, **_kwargs: Any):
            yield SimpleNamespace(
                event_type="content.delta",
                delta=SimpleNamespace(type="text", text="Partial answer..."),
            )
            yield {"event_type": "error", "error": "upstream timeout"}

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.interactions = MidStreamErrorInteractions()

    gemini_service._CLIENT_CACHE.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

    frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Check status",
            role="admin",
            conversation_id="conv-err",
        )
    )
    parsed = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames
        if f.startswith("data: ")
    ]
    texts = [e["content"] for e in parsed if e.get("type") == "text"]
    assert texts[0] == "Partial answer..."
    assert "Stream interrupted" in texts[1]


def test_sse_stream_billing_402_emits_sanitized_notice(monkeypatch) -> None:
    """Verifies HTTP 402/401/429 upstream errors emit sanitized guidance instead of raw exceptions."""
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-gemini-key-402"),
    )

    class PrepayError(Exception):
        status_code = 402

    class FailingInteractions:
        def create(self, **_kwargs: Any):
            raise PrepayError("raw secret details must stay hidden")

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.interactions = FailingInteractions()

    gemini_service._CLIENT_CACHE.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

    frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Check status",
            role="admin",
            conversation_id="conv-402",
        )
    )
    parsed = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames
        if f.startswith("data: ")
    ]
    text_output = "".join(e["content"] for e in parsed if e.get("type") == "text")
    assert "HTTP 402" in text_output
    assert "raw secret details must stay hidden" not in text_output
    class AuthError(Exception):
        status_code = 401

    class QuotaError(Exception):
        status_code = 429

    class HighDemandError(Exception):
        status_code = 503

    assert "HTTP 401/403" not in gemini_service._sanitized_api_notice(RuntimeError("x"))
    assert "Auth" in gemini_service._sanitized_api_notice(AuthError("bad key"))
    assert "Quota" in gemini_service._sanitized_api_notice(QuotaError("rate limit"))
    assert "High Demand" in gemini_service._sanitized_api_notice(HighDemandError("busy"))


def test_sse_stream_failover_on_503_to_flash_lite(monkeypatch) -> None:
    """Verifies transient 503/504 overload on primary model automatically fails over to gemini-3.5-flash-lite."""
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-gemini-key-failover"),
    )

    class OverloadError(Exception):
        status_code = 503

    calls: list[dict[str, Any]] = []

    class FailoverInteractions:
        def create(self, **kwargs: Any):
            calls.append(kwargs)
            if kwargs["model"] == "gemini-3.8-flash":
                raise OverloadError("temporary 503")
            yield SimpleNamespace(
                event_type="interaction.created",
                interaction=SimpleNamespace(id="int_fallback_1"),
            )
            yield SimpleNamespace(
                event_type="step.delta",
                delta=SimpleNamespace(type="text", text="Failover answer ready."),
            )

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.interactions = FailoverInteractions()

    gemini_service._CLIENT_CACHE.clear()
    gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

    frames = list(
        gemini_service.generate_chat_sse_stream(
            prompt="Summarize OPD",
            role="admin",
            conversation_id="conv-failover",
            model_name="gemini-3.8-flash",
            previous_interaction_id="prev_38",
        )
    )
    parsed = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames
        if f.startswith("data: ")
    ]
    assert len(calls) == 2
    assert calls[0]["model"] == "gemini-3.8-flash"
    assert calls[1]["model"] == "gemini-3.5-flash-lite"
    assert "previous_interaction_id" not in calls[1]
    texts = [e["content"] for e in parsed if e.get("type") == "text"]
    assert "".join(texts) == "Failover answer ready."
    assert parsed[-1]["interaction_id"] == "int_fallback_1"
    assert gemini_service._is_model_in_cooldown("gemini-3.8-flash") is True


def test_sse_stream_failover_on_429_quota_exhausted_to_flash_lite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies that HTTP/RPC 429 ResourceExhausted automatically fails over to gemini-3.5-flash-lite."""
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-gemini-key-429"),
    )

    class QuotaError(Exception):
        code = 429
        status_code = None

    calls: list[str] = []

    class FakeModels:
        def generate_content_stream(self, model: str, contents: Any, config: Any):
            calls.append(model)
            yield SimpleNamespace(text="Flash lite fallback response.")

    class FakeInteractions:
        def create(self, **kwargs: Any):
            calls.append(kwargs["model"])
            raise QuotaError("Rate limit / Quota exceeded")

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.interactions = FakeInteractions()
            self.models = FakeModels()

    gemini_service._CLIENT_CACHE.clear()
    gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

    try:
        frames = list(
            gemini_service.generate_chat_sse_stream(
                prompt="Assess status",
                role="user",
                conversation_id="conv-429",
                model_name="gemini-3.8-flash",
            )
        )
        parsed = [
            json.loads(f.removeprefix("data: ").strip())
            for f in frames
            if f.startswith("data: ")
        ]
        assert "gemini-3.8-flash" in calls
        assert "gemini-3.5-flash-lite" in calls
        texts = [e["content"] for e in parsed if e.get("type") == "text"]
        assert "Flash lite fallback response." in "".join(texts)
    finally:
        gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()



def test_sse_instant_flash_lite_stream_filters_thoughts_and_uses_history(
    monkeypatch,
) -> None:
    """Verifies Instant (gemini-3.5-flash-lite) uses models.generate_content_stream, multi-turn history, and strips thought parts."""
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, gemini_api_key="test-gemini-key-instant"),
    )

    captured: dict[str, Any] = {}

    class FakeModels:
        def generate_content_stream(self, **kwargs: Any):
            captured.update(kwargs)
            yield SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    text="SECRET_INSTANT_THOUGHT", thought=True
                                ),
                                SimpleNamespace(
                                    text="Instant clinical answer: ", thought=False
                                ),
                            ]
                        )
                    )
                ]
            )
            yield SimpleNamespace(
                candidates=[],
                thought=False,
                text="998 rows found.",
            )

    class FakeInstantClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.models = FakeModels()

    gemini_service._CLIENT_CACHE.clear()
    gemini_service._OVERLOAD_COOLDOWN_UNTIL.clear()
    monkeypatch.setattr(gemini_service.genai, "Client", FakeInstantClient)

    ctx = gemini_service.ChatStreamRequestContext(
        prompt="How many total?",
        role="admin",
        conversation_id="conv-instant",
        model_name="gemini-3.5-flash-lite",
        recent_history=(("user", "hi"), ("assistant", "hello")),
    )
    frames = list(gemini_service.generate_chat_sse_stream(ctx))
    parsed = [
        json.loads(f.removeprefix("data: ").strip())
        for f in frames
        if f.startswith("data: ")
    ]
    assert captured["model"] == "gemini-3.5-flash-lite"
    assert len(captured["contents"]) == 3
    text_output = "".join(e["content"] for e in parsed if e.get("type") == "text")
    assert text_output == "Instant clinical answer: 998 rows found."
    assert "SECRET_INSTANT_THOUGHT" not in text_output


def test_local_fallback_and_repeat_prompt_respect_single_sentence_default() -> None:
    """Verifies offline fallback, chart takeaway, and repeat note default to one sentence."""
    workbooks = [
        {
            "mentionKey": "Form_4_Residential",
            "workbookTitle": "Form 4 - Residential",
            "tabsSummary": "Sheet1",
            "tabNames": ["Sheet1"],
            "rowCount": 10,
            "headers": ["Name", "SEX", "Location"],
            "rows": [
                {"Name": "Ambrocio, Geryme Sr.", "SEX": "Male", "Location": "Male Dormitory"},
                *[
                    {"Name": f"Patient_{i}", "SEX": "Male", "Location": "Male Dormitory"}
                    for i in range(2, 11)
                ],
            ],
            "sharedUrl": "https://docs.google.com/spreadsheets/d/1localFallbackTest00001/edit",
            "spreadsheetId": "1localFallbackTest00001",
            "connectionState": "Connected",
            "accessScope": "admin",
            "lastSyncedAt": "08:00",
        }
    ]
    sheet_service.set_cached_workbooks(workbooks)

    concise = gemini_service._build_local_sheet_answer(
        prompt="Who is in Male Dormitory in @Form_4_Residential?",
        role="admin",
    )
    assert "**Matching Records:**" not in concise
    assert "\n" not in concise
    assert not concise.endswith("..")
    assert "Ambrocio" not in concise
    assert "Patient_2" not in concise
    assert "additional matching record(s)" not in concise
    assert "RA 10173" in concise

    expanded = gemini_service._build_local_sheet_answer(
        prompt="List all patients in Male Dormitory in @Form_4_Residential",
        role="admin",
    )
    assert "**Matching Records:**" not in expanded
    assert "Ambrocio, Geryme Sr." not in expanded
    assert "Patient_2" not in expanded
    assert "RA 10173" in expanded

    expanded_no_match = gemini_service._build_local_sheet_answer(
        prompt="List all patients named NonexistentPerson in @Form_4_Residential",
        role="admin",
    )
    assert "**Matching Records:**" not in expanded_no_match
    assert "Ambrocio" not in expanded_no_match
    assert "RA 10173" in expanded_no_match

    chart_ans = gemini_service._build_local_chart_answer(
        workbooks=workbooks,
        prompt="Make a bar chart of sex",
        history_text="",
    )
    assert "```chart" in chart_ans
    after_fence = chart_ans.split("```")[-1].strip()
    assert "\n" not in after_fence
    assert not after_fence.startswith("-")

    repeat_ctx = gemini_service.ChatStreamRequestContext(
        prompt="How much is Formal Rehabilitation?",
        role="user",
        conversation_id="conv-repeat",
        recent_history=(
            ("user", "How much is Formal Rehabilitation?"),
            ("assistant", "Formal Rehabilitation costs ₱17,500.00 per month."),
        ),
    )
    contents = gemini_service._build_generate_contents(repeat_ctx)
    last_text = contents[-1]["parts"][0]["text"]
    assert "one fresh sentence" in last_text
    assert "bulleted or numbered breakdown" not in last_text


def test_offline_and_http_402_fallback_never_leaks_pwuds_row_pii(monkeypatch) -> None:
    """Regression: HTTP 402 / offline fallback must never dump PWUDs Dashboard Row 1 PII, _Tab, or match counts."""
    pwuds_workbook = {
        "mentionKey": "PWUDs_Dashboard",
        "workbookTitle": "PWUDs Dashboard",
        "tabsSummary": "(Report) DDE",
        "tabNames": ["(Report) DDE"],
        "rowCount": 28,
        "headers": [
            "_Tab",
            "No.",
            "Registry No.",
            "Client Casefile No.",
            "Final Name",
            "First Name",
            "Middle Name",
            "Extension",
            "SEX",
        ],
        "rows": [
            {
                "_Tab": "(Report) DDE",
                "No.": "1",
                "Registry No.": "2025-001",
                "Client Casefile No.": "2025-02-001",
                "Final Name": "Santiago",
                "First Name": "John Paul",
                "Middle Name": "Sison",
                "Extension": "Jr.",
                "SEX": "Male",
            },
            *[
                {
                    "_Tab": "(Report) DDE",
                    "No.": str(i),
                    "Registry No.": f"2025-{i:03d}",
                    "Client Casefile No.": f"2025-02-{i:03d}",
                    "Final Name": f"Surname{i}",
                    "First Name": f"Given{i}",
                    "Middle Name": f"Middle{i}",
                    "Extension": "",
                    "SEX": "Male" if i % 2 else "Female",
                }
                for i in range(2, 29)
            ],
        ],
        "sharedUrl": "https://docs.google.com/spreadsheets/d/1pwudsLeakRegression0001/edit",
        "spreadsheetId": "1pwudsLeakRegression0001",
        "connectionState": "Connected",
        "accessScope": "user",
        "lastSyncedAt": "08:15",
    }
    sheet_service.set_cached_workbooks([pwuds_workbook])

    class PrepayError(Exception):
        status_code = 402

    class FailingModels:
        def generate_content_stream(self, **_kwargs: Any):
            raise PrepayError("prepayment credits depleted")

    class FailingInteractions:
        def create(self, **_kwargs: Any):
            raise PrepayError("prepayment credits depleted")

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.models = FailingModels()
            self.interactions = FailingInteractions()

    gemini_service._CLIENT_CACHE.clear()
    monkeypatch.setattr(
        gemini_service,
        "settings",
        replace(settings, llm_provider="gemini", gemini_api_key="test-key-402-leak"),
    )
    monkeypatch.setattr(gemini_service.genai, "Client", FakeClient)

    forbidden_fragments = (
        "Santiago",
        "John Paul",
        "Sison",
        "2025-001",
        "2025-02-001",
        "_Tab",
        "(Row 1)",
        "Final Name",
        "First Name",
        "Middle Name",
        "Registry No.",
        "Client Casefile No.",
        "additional matching record(s)",
        "Matching Records",
        "Showing live local sheet search below",
    )

    for role in ("admin", "user"):
        for prompt in (
            "Tell me about DDE workflow",
            "List all records in @PWUDs_Dashboard",
            "Who is Santiago in @PWUDs_Dashboard?",
        ):
            frames = list(
                gemini_service.generate_chat_sse_stream(
                    prompt=prompt,
                    role=role,
                    conversation_id=f"conv-leak-{role}",
                )
            )
            parsed = [
                json.loads(f.removeprefix("data: ").strip())
                for f in frames
                if f.startswith("data: ")
            ]
            text_output = "".join(
                e["content"] for e in parsed if e.get("type") == "text"
            )
            for fragment in forbidden_fragments:
                assert fragment not in text_output, (
                    f"Leaked {fragment!r} for role={role!r}, prompt={prompt!r}: {text_output!r}"
                )
            if role == "user":
                assert "ai.studio/projects" not in text_output
                assert ".env" not in text_output

    # Direct local chart fallback must also never chart PII/identifier columns
    small_pwuds = {**pwuds_workbook, "rows": pwuds_workbook["rows"][:6]}
    chart_ans = gemini_service._build_local_chart_answer(
        workbooks=[small_pwuds],
        prompt="Make a chart of Santiago registry records",
        history_text="",
    )
    for pii_val in ("Santiago", "John Paul", "Sison", "2025-001", "2025-02-001"):
        assert pii_val not in chart_ans


