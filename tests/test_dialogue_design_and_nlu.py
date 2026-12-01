"""TDD tests for cs-chatbot-design patterns: 2-step fallback, slot-filling, polarity guard, and NLU Macro-F1 benchmark."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from typing import Any

from app import gemini_service
from app.config import settings
from app.dialogue_guard import (
    count_consecutive_fallback_turns,
    is_clearly_out_of_scope,
    is_gibberish_or_empty_signal,
    try_dialogue_guard,
)
from app.fast_responder import try_direct_fast_answer
from app.query_router import INTENT_CATALOG, SheetQueryIntent, extract_negated_terms
from app.runtime_telemetry import runtime_telemetry
from app.sheets_service import SheetService, sheet_service


def _make_wb(
    *,
    mention_key: str,
    title: str,
    access_scope: str,
    headers: list[str],
    rows: list[dict[str, str]],
) -> dict[str, Any]:
    return {
        "mentionKey": mention_key,
        "workbookTitle": title,
        "tabsSummary": "Sheet1",
        "tabNames": ["Sheet1"],
        "rowCount": len(rows),
        "headers": headers,
        "rows": rows,
        "sharedUrl": f"https://docs.google.com/spreadsheets/d/1test{mention_key}/edit",
        "spreadsheetId": f"1test{mention_key}",
        "connectionState": "Connected",
        "accessScope": access_scope,
        "lastSyncedAt": "12:00 UTC",
    }


def _build_mixed_rbac_service() -> SheetService:
    svc = SheetService()
    admin_res = _make_wb(
        mention_key="Form_4_Residential",
        title="Form 4 - Residential",
        access_scope="admin",
        headers=["_Tab", "Date", "Name", "Sex", "Age", "Phase"],
        rows=[
            {
                "_Tab": "Sheet1",
                "Date": "2026-03-01",
                "Name": "Juan Dela Cruz",
                "Sex": "Male",
                "Age": "31",
                "Phase": "Primary Phase",
            }
        ],
    )
    user_yakap = _make_wb(
        mention_key="Form_2_Yakap",
        title="Form 2 - Yakap",
        access_scope="user",
        headers=["_Tab", "DATE", "NAME", "SEX", "STATUS"],
        rows=[
            {
                "_Tab": "Sheet1",
                "DATE": "2026-03-02",
                "NAME": "Maria Santos",
                "SEX": "Female",
                "STATUS": "FOR ENLISTMENT",
            }
        ],
    )
    user_subcart = _make_wb(
        mention_key="SubCART_Monitoring",
        title="SubCART Monitoring Tool",
        access_scope="user",
        headers=["_Tab", "Date", "Client", "SQD0", "Remarks"],
        rows=[
            {
                "_Tab": "Sheet1",
                "Date": "2026-03-03",
                "Client": "Pedro Reyes",
                "SQD0": "5",
                "Remarks": "Satisfied",
            }
        ],
    )
    svc.set_cached_workbooks([admin_res, user_yakap, user_subcart])
    return svc


def test_gibberish_and_out_of_scope_detectors_are_precise() -> None:
    """Gibberish and off-topic detectors catch noise without false-triggering TRC acronyms or clinical queries."""
    # True gibberish / empty signal (incl. mash + digit & multi-word consonant noise)
    assert is_gibberish_or_empty_signal("???") is True
    assert is_gibberish_or_empty_signal("...") is True
    assert is_gibberish_or_empty_signal("asdfghjkl") is True
    assert is_gibberish_or_empty_signal("asdfghjkl 1") is True
    assert is_gibberish_or_empty_signal("aaaaaa") is True
    assert is_gibberish_or_empty_signal("zxcvbnm") is True
    assert is_gibberish_or_empty_signal("bcdfghjk lmnprstv") is True

    # Must NEVER flag valid TRC acronyms, IDs, or real English words (poverty/property/puberty)
    for safe_term in (
        "TRC", "PWUD", "DDE", "OPD", "SQD0", "MAIFIP", "2026", "Form 4",
        "ER", "CBC", "BP", "What is the poverty threshold?", "property", "puberty",
        "What are     the     symptoms     of     withdrawal?",
    ):
        assert is_gibberish_or_empty_signal(safe_term) is False, f"False gibberish on {safe_term}"

    # Clearly out-of-scope prompts (incl. weather forecast)
    assert is_clearly_out_of_scope("Who won the NBA finals last night?") is True
    assert is_clearly_out_of_scope("Give me a recipe for chicken adobo") is True
    assert is_clearly_out_of_scope("Write me a poem about cats") is True
    assert is_clearly_out_of_scope("What is the bitcoin price today?") is True
    assert is_clearly_out_of_scope("What is the weather forecast in Manila?") is True

    # Clinical, TRC, bilingual, and sheet questions must NEVER be marked out-of-scope
    for in_scope in (
        "What are the symptoms of alcohol withdrawal?",
        "How much is the drug test fee?",
        "Ilang lalaki ang pasyente sa Form 4?",
        "What does SQD0 mean in SubCART?",
        "Explain hypertension management",
        "Check expiring medicines in Pharmacy",
        "@Form_2_Yakap status breakdown",
    ):
        assert is_clearly_out_of_scope(in_scope) is False, f"False OOS on {in_scope}"


def test_two_step_fallback_escalation_and_rbac_isolation() -> None:
    """1st miss gives role-safe quick replies; 2nd consecutive miss escalates to DOH-TRCLU staff handoff."""
    svc = _build_mixed_rbac_service()

    # 1st miss as User -> must NEVER leak Admin-only Form_4_Residential
    first = try_direct_fast_answer(svc=svc, prompt="asdfghjkl???", role="user")
    assert first is not None
    assert first.source == "dialogue_fallback_1"
    assert len(first.follow_ups) >= 2
    combined_first = (first.text + " " + " ".join(first.follow_ups)).lower()
    assert "form_4_residential" not in combined_first
    assert "form 4" not in combined_first
    assert any("form_2_yakap" in chip.lower() or "subcart" in chip.lower() for chip in first.follow_ups)

    # Simulate 2nd consecutive miss in conversation history
    history = (("user", "asdfghjkl???"), ("assistant", first.text))
    assert count_consecutive_fallback_turns(history) == 1

    second = try_direct_fast_answer(
        svc=svc,
        prompt="write me a poem about dragons",
        role="user",
        recent_history=history,
    )
    assert second is not None
    assert second.source == "dialogue_fallback_2"
    assert any(
        cue in second.text.lower()
        for cue in ("pacd", "staff", "administrator", "case manager", "unit")
    )
    assert "form_4_residential" not in (" ".join(second.follow_ups)).lower()


def test_slot_filling_triggers_only_on_bare_commands_and_respects_rbac() -> None:
    """Bare underspecified commands ask for the missing sheet slot with RBAC-filtered chips; normal queries pass through."""
    svc = _build_mixed_rbac_service()

    # Bare chart command as User -> clarifies with ONLY User-permitted @Workbooks
    user_chart = try_direct_fast_answer(svc=svc, prompt="make a chart", role="user")
    assert user_chart is not None
    assert user_chart.source == "dialogue_slot_clarify"
    assert len(user_chart.follow_ups) >= 2
    assert all("Form_4_Residential" not in chip for chip in user_chart.follow_ups)
    assert any("@Form_2_Yakap" in chip or "@SubCART_Monitoring" in chip for chip in user_chart.follow_ups)

    # Bare count command as Admin -> includes Admin-permitted @Form_4_Residential using 'patients' terminology
    admin_count = try_direct_fast_answer(svc=svc, prompt="count", role="admin")
    assert admin_count is not None
    assert admin_count.source == "dialogue_slot_clarify"
    assert any("@Form_4_Residential" in chip and "patients" in chip.lower() for chip in admin_count.follow_ups)

    # Bare lookup, list, compare, and Tagalog grapo commands
    for bare_cmd in ("lookup", "list", "compare", "gawan mo ng grapo"):
        res = try_direct_fast_answer(svc=svc, prompt=bare_cmd, role="user")
        assert res is not None and res.source == "dialogue_slot_clarify", f"Missed bare cmd: {bare_cmd}"
        assert all("Form_4_Residential" not in chip for chip in res.follow_ups)

    # Normal analytical/time-scoped/filtered queries MUST NOT be intercepted (return None -> Gemini handles)
    assert try_direct_fast_answer(svc=svc, prompt="How many male patients in March 2026?", role="admin") is None
    assert try_direct_fast_answer(svc=svc, prompt="Compare male and female clients in Yakap", role="user") is None
    assert try_direct_fast_answer(svc=svc, prompt="Find Juan Dela Cruz", role="admin") is None

    # Bare command with recent_history MUST NOT hijack follow-up context (e.g., "make a chart" after discussing a sheet)
    follow_up_chart = try_dialogue_guard(
        svc=svc,
        prompt="make a chart",
        role="user",
        recent_history=(("user", "Summarize @Form_2_Yakap"), ("assistant", "Here is the summary...")),
    )
    assert follow_up_chart is None


def test_polarity_negation_extraction_and_canonical_intent_catalog() -> None:
    """Negated terms are extracted cleanly without breaking positive 'did not receive' dossier queries."""
    assert "fallback" in INTENT_CATALOG
    assert "clarify_slot" in INTENT_CATALOG
    assert "forecast" in INTENT_CATALOG

    neg1 = extract_negated_terms("Count active cases excluding MedDetox and Residential")
    assert "meddetox" in neg1
    assert "residential" in neg1

    neg_mention = extract_negated_terms("Count clients excluding @Form_4_Residential")
    assert "form_4_residential" in neg_mention
    assert "residential" in neg_mention

    neg_er = extract_negated_terms("Count active cases without ER")
    assert "er" in neg_er

    neg_tl = extract_negated_terms("Ilang kliyente na hindi lalaki sa Form 2?")
    assert "male" in neg_tl

    # Negated entity should be removed from positive query_terms so router does not pull excluded sheet
    intent_excl = SheetQueryIntent.from_query("Count active clients excluding Residential")
    assert "residential" in intent_excl.negated_terms
    assert "residential" not in intent_excl.query_terms
    assert intent_excl.primary_intent == "count"

    # Positive 'did not receive' gap query must still trigger dossiers & sex crosstab
    intent_gap = SheetQueryIntent.from_query("Who did not receive DDE service by sex?")
    assert intent_gap.wants_dossiers is True
    assert intent_gap.wants_sex_crosstab is True


def test_locked_nlu_intent_benchmark_macro_f1_and_fallback_recall() -> None:
    """Locked stratified evaluation set (with 20%+ noisy/typo/Taglish/Ilocano inputs) hits Macro F1 >= 0.85."""
    # (utterance, expected_primary_intent)
    locked_eval_set: list[tuple[str, str]] = [
        # count (incl. Tagalog/Ilocano/typos)
        ("How many active patients in @Form_4_Residential?", "count"),
        ("Ilang lalaki ang pasyente sa Form 4?", "count"),
        ("Mano ti babae nga kliyente idiay Form 2?", "count"),
        ("total count of female clients in Yakap", "count"),
        ("how mny pats in residntial?", "count"),
        # chart
        ("Make a bar chart of @Form_4_Residential by sex", "chart"),
        ("Gawan mo ng tsart ang kasarian sa Form 2", "chart"),
        ("Plot a pie chart of provinces", "chart"),
        ("show line graph of monthly admissions", "chart"),
        # dashboard
        ("Make a dashboard for @Form_4_Residential", "dashboard"),
        ("Generate an executive demographics dashboard", "dashboard"),
        ("build a dashbord for all connected sheets", "dashboard"),
        # forecast
        ("Forecast bed openings and graduations next month", "forecast"),
        ("Predict pharmacy stock-out and FEFO expiration waste", "forecast"),
        ("projected admissions trend next quarter", "forecast"),
        # risk
        ("Which clients are at-risk of dropout or disengagement?", "risk"),
        ("Show retention survival watchlist for inactive cases", "risk"),
        ("early warning for abscond risk", "risk"),
        # anomaly
        ("Audit data quality and find anomalies or duplicates", "anomaly"),
        ("check anomalys and spelling variant issues", "anomaly"),
        ("Detect KMG outliers and chronology discrepancies", "anomaly"),
        # correlation
        ("What is the Cramer V correlation between phase and province?", "correlation"),
        ("Analyze statistical associations and co-occurrence drivers", "correlation"),
        ("Check lift and Jaccard relationship across services", "correlation"),
        # cross_workbook
        ("Reconcile continuum funnel across all connected databases", "cross_workbook"),
        ("Compare sheets to find clients missing from Form 2", "cross_workbook"),
        ("cross-sheet pipeline across all workbooks", "cross_workbook"),
        # terminology
        ("What is the official definition of SQD0 and CSM?", "terminology"),
        ("Explain intra-referral vs inter-referral terminology", "terminology"),
        ("Who has access permissions and request protocol for Form 4?", "terminology"),
        # lookup
        ("Find Juan Dela Cruz in @Form_4_Residential", "lookup"),
        ("List all rows with remarks about MAIFIP", "lookup"),
        ("Search records for Maria Santos", "lookup"),
        # summary
        ("Summarize all services and metrics in @Form_2_Yakap", "summary"),
        ("Give a full report overview of Form 4", "summary"),
        ("full breakdown of every column per service", "summary"),
        # fallback / out-of-scope / gibberish
        ("???", "fallback"),
        ("asdfghjkl", "fallback"),
        ("Who won the NBA championship?", "fallback"),
        ("Give me a recipe for chicken adobo", "fallback"),
        ("Write me a poem about space pirates", "fallback"),
        ("What is the bitcoin price today?", "fallback"),
        # clarify_slot (bare commands)
        ("make a chart", "clarify_slot"),
        ("lookup", "clarify_slot"),
        ("count", "clarify_slot"),
    ]

    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    labels = sorted({expected for _, expected in locked_eval_set})

    for utterance, expected in locked_eval_set:
        pred = SheetQueryIntent.from_query(utterance).primary_intent
        if pred == expected:
            tp[expected] += 1
        else:
            fp[pred] += 1
            fn[expected] += 1

    f1_scores: dict[str, float] = {}
    for label in labels:
        prec = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) else 0.0
        rec = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) else 0.0
        f1_scores[label] = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    macro_f1 = sum(f1_scores.values()) / len(labels)
    fallback_recall = (
        tp["fallback"] / (tp["fallback"] + fn["fallback"])
        if (tp["fallback"] + fn["fallback"])
        else 0.0
    )

    assert macro_f1 >= 0.85, f"Macro F1 too low ({macro_f1:.3f}): {f1_scores}"
    assert fallback_recall >= 0.85, f"Fallback recall too low ({fallback_recall:.3f})"


def test_sse_stream_emits_dialogue_guard_chips_and_records_telemetry(monkeypatch) -> None:
    """SSE stream delivers 0-token slot-filling & fallback follow_ups directly to React UI and updates telemetry."""
    orig_wbs = list(sheet_service._cached_workbooks)
    runtime_telemetry.reset()
    try:
        svc = _build_mixed_rbac_service()
        sheet_service.set_cached_workbooks(list(svc._cached_workbooks))
        monkeypatch.setattr(
            gemini_service,
            "settings",
            replace(settings, gemini_api_key="dummy-key-never-called"),
        )

        def _forbid_gemini(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("Gemini API must not be called for dialogue_guard turns")

        monkeypatch.setattr(gemini_service, "_get_genai_client", _forbid_gemini)

        # 1. Bare slot-filling turn
        frames_slot = list(
            gemini_service.generate_chat_sse_stream(
                prompt="make a chart",
                role="user",
                conversation_id="conv-slot-1",
            )
        )
        parsed_slot = [
            json.loads(f.removeprefix("data: ").strip())
            for f in frames_slot
            if f.startswith("data: ")
        ]
        done_slot = [e for e in parsed_slot if e.get("type") == "done"][-1]
        assert done_slot.get("fast_path") == "dialogue_slot_clarify"
        assert isinstance(done_slot.get("follow_ups"), list) and len(done_slot["follow_ups"]) >= 2
        assert all("Form_4_Residential" not in chip for chip in done_slot["follow_ups"])

        # 2. Out-of-scope fallback turn (1st miss) + 2nd-miss escalation turn
        frames_fb = list(
            gemini_service.generate_chat_sse_stream(
                prompt="Write me a poem about cats",
                role="user",
                conversation_id="conv-fb-1",
            )
        )
        parsed_fb = [
            json.loads(f.removeprefix("data: ").strip())
            for f in frames_fb
            if f.startswith("data: ")
        ]
        fb_text = "".join(e.get("content", "") for e in parsed_fb if e.get("type") == "text")
        done_fb = [e for e in parsed_fb if e.get("type") == "done"][-1]
        assert done_fb.get("fast_path") == "dialogue_fallback_1"
        assert isinstance(done_fb.get("follow_ups"), list) and len(done_fb["follow_ups"]) >= 2

        frames_fb2 = list(
            gemini_service.generate_chat_sse_stream(
                gemini_service.ChatStreamRequestContext(
                    prompt="asdfghjkl",
                    role="user",
                    conversation_id="conv-fb-1",
                    recent_history=(("user", "Write me a poem about cats"), ("assistant", fb_text)),
                )
            )
        )
        parsed_fb2 = [
            json.loads(f.removeprefix("data: ").strip())
            for f in frames_fb2
            if f.startswith("data: ")
        ]
        done_fb2 = [e for e in parsed_fb2 if e.get("type") == "done"][-1]
        assert done_fb2.get("fast_path") == "dialogue_fallback_2"

        summary = runtime_telemetry.get_summary()
        assert summary["clarification_turns"] == 1
        assert summary["fallback_turns"] == 2
        assert summary["fallback_rate"] > 0.0
        assert summary["containment_rate"] < 100.0
        assert summary["zero_token_turns"] == 3
    finally:
        sheet_service.set_cached_workbooks(orig_wbs)
        runtime_telemetry.reset()


def test_runtime_telemetry_fast_avg_latency_includes_zero_token_fallbacks() -> None:
    """Verifies fast_avg_latency_ms uses matching numerator & denominator for python-0tok fallback turns."""
    runtime_telemetry.reset()
    try:
        runtime_telemetry.record_turn(
            role="user", mode="fast_path", source="dialogue_slot_clarify",
            model_used="python-0tok", latency_ms=20,
        )
        runtime_telemetry.record_turn(
            role="user", mode="fallback", source="dialogue_fallback_1",
            model_used="python-0tok", latency_ms=20,
        )
        summary = runtime_telemetry.get_summary()
        assert summary["zero_token_turns"] == 2
        assert summary["fast_avg_latency_ms"] == 20
        assert summary["containment_rate"] == 100.0
    finally:
        runtime_telemetry.reset()


def test_semantic_cache_blocks_cross_year_cross_patient_polarity_and_doc_version_bleed() -> None:
    """ExactResponseCache.get_semantic never replays mismatched years, person lookups, negations, or stale doc versions."""
    import time
    from app.fast_responder import CachedAnswerEntry, ExactResponseCache, ResponseCacheKey

    cache = ExactResponseCache()

    def _key(q: str, *, ref_ver: int = 1) -> ResponseCacheKey:
        return ResponseCacheKey(
            role="user",
            sheet_cache_version=1,
            knowledge_cache_version=1,
            ref_docs_cache_version=ref_ver,
            model_name="gemini-3.5-flash-lite",
            thinking_level="low",
            normalized_query=q.lower(),
            active_workbook_keys=("form_2_yakap",),
            wants_expanded=False,
            api_key_fingerprint="abc123",
        )

    entry = CachedAnswerEntry(
        text="Cached answer",
        matched_knowledge_ids=(),
        matched_corpus_ids=(),
        active_workbook_keys=("form_2_yakap",),
        stored_at=time.monotonic(),
    )

    # 1. Year collision blocked (2025 vs 2026)
    cache.put(_key("how many male admissions in january 2025 in form 2"), entry)
    assert cache.get_semantic(_key("how many male admissions in january 2026 in form 2")) is None

    # 2. Person/entity lookup fuzzy replay blocked (Juan Santos vs Juana Santos)
    cache.put(_key("what is the status of client juan santos in form 2 yakap"), entry)
    assert cache.get_semantic(_key("what is the status of client juana santos in form 2 yakap")) is None

    # 3. Opposite polarity blocked (excluding residential vs including residential)
    cache.put(_key("summarize active clients excluding residential in form 2"), entry)
    assert cache.get_semantic(_key("summarize active clients including residential in form 2")) is None

    # 4. Uploaded reference doc RBAC cache version bump invalidates stale cache
    cache.put(_key("explain official yakap enlistment rules for clients", ref_ver=1), entry)
    assert cache.get_semantic(_key("explain official yakap enlistment rules for clients", ref_ver=2)) is None


def test_security_hardening_cache_collision_multispace_and_redos() -> None:
    """Guards against semantic cache PHI/year/negation bleed, multi-space false gibberish, and ReDoS."""
    import time
    from app.fast_responder import CachedAnswerEntry, ExactResponseCache, ResponseCacheKey

    # 1. Multi-space pasted clinical text must NOT be flagged as gibberish
    assert is_gibberish_or_empty_signal("What are the     symptoms of alcohol withdrawal?") is False

    # 2. Semantic cache must NOT collide across different years, negated scopes, entity lookups, or ref_docs versions
    cache = ExactResponseCache()
    base_key = ResponseCacheKey(
        role="user",
        sheet_cache_version=1,
        knowledge_cache_version=1,
        ref_docs_cache_version=1,
        model_name="gemini-3.5-flash-lite",
        thinking_level="low",
        normalized_query="how many male admissions in january 2025 in form 2",
        active_workbook_keys=("form_2_yakap",),
        wants_expanded=False,
        api_key_fingerprint="abc123",
    )
    entry = CachedAnswerEntry(
        text="2025 count is 10.",
        matched_knowledge_ids=(),
        matched_corpus_ids=(),
        active_workbook_keys=("form_2_yakap",),
        stored_at=time.monotonic(),
    )
    cache.put(base_key, entry)

    # Different year -> MUST miss
    assert cache.get_semantic(
        replace(base_key, normalized_query="how many male admissions in january 2026 in form 2")
    ) is None
    # Different ref_docs_cache_version -> MUST miss
    assert cache.get_semantic(replace(base_key, ref_docs_cache_version=2)) is None

    # Entity lookup (Juan Santos vs Juana Santos) -> MUST miss semantic fuzzy match
    person_key = replace(
        base_key,
        normalized_query="what is the status of client juan santos in form 2 yakap",
    )
    cache.put(person_key, entry)
    assert cache.get_semantic(
        replace(base_key, normalized_query="what is the status of client juana santos in form 2 yakap")
    ) is None

    # Negation polarity difference -> MUST miss semantic fuzzy match
    excl_key = replace(
        base_key,
        normalized_query="summarize active clients excluding residential in trc",
    )
    cache.put(excl_key, entry)
    assert cache.get_semantic(
        replace(base_key, normalized_query="summarize active clients including residential in trc")
    ) is None

    # 3. ReDoS guard: 12KB repeated keyword prompt completes well under 150ms
    t0 = time.perf_counter()
    SheetQueryIntent.from_query("age " * 3000)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 150.0, f"Unexpectedly slow routing ({elapsed_ms:.1f}ms)"
