"""Lightweight thread-safe runtime telemetry for HAMAKA speed, cache, grounding, and smart routing."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Sequence

from app.ml_feedback_service import ml_feedback_service

_MAX_EVENTS = 500


@dataclass(frozen=True, slots=True)
class TurnTelemetryEvent:
    """Immutable telemetry record for a single completed chat turn."""

    timestamp: float
    role: str
    mode: str  # "fast_path" | "cache_hit" | "live_gemini" | "fallback"
    source: str
    model_used: str
    latency_ms: int
    grounding_checked: bool = False
    grounding_passed: bool = True
    auto_corrected: bool = False
    tool_calls: int = 0


class RuntimeTelemetry:
    """In-memory ring buffer reporting speed, 0-token efficiency, and grounding pass rates."""

    def __init__(self, *, max_events: int = _MAX_EVENTS) -> None:
        self._lock = threading.Lock()
        self._events: deque[TurnTelemetryEvent] = deque(maxlen=max_events)

    def record_turn(
        self,
        *,
        role: str,
        mode: str,
        source: str,
        model_used: str,
        latency_ms: int,
        grounding_checked: bool = False,
        grounding_passed: bool = True,
        auto_corrected: bool = False,
        tool_calls: int = 0,
    ) -> None:
        event = TurnTelemetryEvent(
            timestamp=time.time(),
            role=(role or "user").strip().lower(),
            mode=mode,
            source=source,
            model_used=model_used,
            latency_ms=max(0, int(latency_ms)),
            grounding_checked=grounding_checked,
            grounding_passed=grounding_passed,
            auto_corrected=auto_corrected,
            tool_calls=max(0, int(tool_calls)),
        )
        with self._lock:
            self._events.append(event)

    def reset(self) -> None:
        with self._lock:
            self._events.clear()

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            snapshot = list(self._events)

        total = len(snapshot)
        fast_events = [e for e in snapshot if e.mode == "fast_path"]
        cache_events = [e for e in snapshot if e.mode == "cache_hit"]
        live_events = [e for e in snapshot if e.mode == "live_gemini"]
        fallback_events = [e for e in snapshot if e.mode == "fallback"]
        clarification_turns = sum(
            1 for e in snapshot if e.source == "dialogue_slot_clarify"
        )
        escalation_turns = sum(
            1 for e in snapshot if e.source == "dialogue_fallback_2"
        )
        zero_token_events = [
            *fast_events,
            *cache_events,
            *(e for e in fallback_events if e.model_used == "python-0tok"),
        ]
        zero_token_count = len(zero_token_events)
        fallback_rate = (
            round((len(fallback_events) / total) * 100.0, 1) if total else 0.0
        )
        containment_rate = (
            round(((total - escalation_turns) / total) * 100.0, 1) if total else 100.0
        )

        avg_ms = round(sum(e.latency_ms for e in snapshot) / total) if total else 0
        fast_avg_ms = (
            round(sum(e.latency_ms for e in zero_token_events) / zero_token_count)
            if zero_token_count
            else 0
        )
        live_avg_ms = (
            round(sum(e.latency_ms for e in live_events) / len(live_events))
            if live_events
            else 0
        )

        grounded_events = [e for e in snapshot if e.grounding_checked]
        grounding_passed = sum(1 for e in grounded_events if e.grounding_passed)
        grounding_rate = (
            round((grounding_passed / len(grounded_events)) * 100.0, 1)
            if grounded_events
            else 100.0
        )
        zero_token_rate = (
            round((zero_token_count / total) * 100.0, 1) if total else 0.0
        )

        model_counts = Counter(e.model_used for e in snapshot if e.model_used)
        source_counts = Counter(e.source for e in fast_events if e.source)

        return {
            "total_turns": total,
            "zero_token_turns": zero_token_count,
            "fast_path_turns": len(fast_events),
            "cache_hit_turns": len(cache_events),
            "live_gemini_turns": len(live_events),
            "fallback_turns": len(fallback_events),
            "clarification_turns": clarification_turns,
            "fallback_rate": fallback_rate,
            "containment_rate": containment_rate,
            "zero_token_rate": zero_token_rate,
            "avg_latency_ms": avg_ms,
            "fast_avg_latency_ms": fast_avg_ms,
            "live_avg_latency_ms": live_avg_ms,
            "grounding_checked": len(grounded_events),
            "grounding_passed": grounding_passed,
            "grounding_pass_rate": grounding_rate,
            "auto_corrected_turns": sum(1 for e in snapshot if e.auto_corrected),
            "python_tool_calls": sum(e.tool_calls for e in snapshot),
            "model_breakdown": dict(model_counts.most_common(8)),
            "fast_path_breakdown": dict(source_counts.most_common(8)),
        }

    @staticmethod
    def should_escalate_for_feedback(active_workbook_keys: Sequence[str]) -> bool:
        """Escalates Auto-Smart routing to stronger reasoning when a sheet has >=2 recent negative reports."""
        if not active_workbook_keys:
            return False
        targets = {k.strip().lower().lstrip("@") for k in active_workbook_keys if k.strip()}
        if not targets:
            return False
        entries = ml_feedback_service.get_cached_feedback()
        neg_hits = 0
        for item in entries:
            if item.rating != "down" or item.review_status == "dismissed":
                continue
            wb = (item.workbook_scope or "").strip().lower().lstrip("@")
            if wb and wb in targets:
                neg_hits += 1
                if neg_hits >= 2:
                    return True
        return False


runtime_telemetry = RuntimeTelemetry()
