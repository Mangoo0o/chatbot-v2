"""TDD tests for ML Like/Dislike feedback, Implicit Trigger-Word Classifier, Online SGD learning, Bayesian Bandit RAG reranking, and Admin Triage Queue."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from typing import Any, Iterator

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app import gemini_service
from app.auth import seed_initial_admin
from app.config import settings
from app.database import Base, ensure_schema_migrations, get_db
from app.knowledge_service import knowledge_service
from app.main import app
from app.ml_feedback_service import (
    FeedbackEntrySnapshot,
    classify_implicit_dissatisfaction,
    ml_feedback_service,
)
from app.sheets_service import sheet_service

TEST_ENGINE = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(
    autocommit=False, autoflush=False, bind=TEST_ENGINE
)


def _override_get_db() -> Iterator[Session]:
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def _make_client() -> Iterator[TestClient]:
    from app.routes.auth_routes import reset_auth_rate_limits
    from app.routes.chat_routes import reset_chat_stream_rate_limits
    from app.routes.feedback_routes import reset_feedback_rate_limits

    reset_auth_rate_limits()
    reset_chat_stream_rate_limits()
    reset_feedback_rate_limits()
    Base.metadata.drop_all(bind=TEST_ENGINE)
    Base.metadata.create_all(bind=TEST_ENGINE)
    ensure_schema_migrations(TEST_ENGINE)
    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            sheet_service.set_cached_workbooks([])
            knowledge_service.set_cached_entries(())
            ml_feedback_service.reset_in_memory_state()
            with TestingSessionLocal() as db:
                seed_initial_admin(db)
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)
        sheet_service.set_cached_workbooks([])
        knowledge_service.set_cached_entries(())
        ml_feedback_service.reset_in_memory_state()


def _login_admin(client: TestClient) -> dict[str, str]:
    res = client.post(
        "/api/auth/login",
        json={
            "email": settings.admin_email,
            "password": settings.admin_password,
        },
    )
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _signup_user(
    client: TestClient,
    email: str,
    admin_headers: dict[str, str] | None = None,
    role: str = "user",
) -> dict[str, str]:
    signup = client.post(
        "/api/auth/signup",
        json={"email": email, "password": "securepassword123"},
    )
    assert signup.status_code == 201
    uid = signup.json()["user"]["id"]
    token = signup.json()["access_token"]
    if admin_headers is not None:
        patch = client.patch(
            f"/api/admin/users/{uid}/role",
            json={"role": role, "approval_status": "approved"},
            headers=admin_headers,
        )
        assert patch.status_code == 200
    return {"Authorization": f"Bearer {token}"}


def _parse_sse_frames(raw_sse: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for line in raw_sse.splitlines():
        trimmed = line.strip()
        if trimmed.startswith("data:"):
            payload = trimmed[5:].strip()
            if payload and payload != "[DONE]":
                frames.append(json.loads(payload))
    return frames


def test_implicit_trigger_classifier_and_online_sgd_learning() -> None:
    """Verifies English/Tagalog dissatisfaction triggers, clinical false-positive protection, and Online SGD updates."""
    ml_feedback_service.reset_in_memory_state()

    # 1. Explicit English & Tagalog dissatisfaction / correction triggers
    en_hit = classify_implicit_dissatisfaction(
        followup_message="No, your answer is wrong! Please recheck the count.",
        previous_question="How many patients in February 2026?",
        previous_answer="There were 12 patients.",
    )
    assert en_hit.triggered is True
    assert en_hit.confidence >= 65
    assert en_hit.trigger_phrase

    tl_hit = classify_implicit_dissatisfaction(
        followup_message="Mali yung sagot mo, bilangin mo ulit.",
        previous_question="Ilan ang FPE sa Form 2?",
        previous_answer="May 5 FPE.",
    )
    assert tl_hit.triggered is True
    assert tl_hit.confidence >= 65

    # 2. Clinical / operational domain terms MUST NOT false-trigger
    safe_clinical = classify_implicit_dissatisfaction(
        followup_message="How many clients had non-compliance or early release in 2026?",
        previous_question="What is RARA?",
        previous_answer="RARA means Released Against Rehabilitation Advice.",
    )
    assert safe_clinical.triggered is False
    assert safe_clinical.confidence < 50

    safe_sqd = classify_implicit_dissatisfaction(
        followup_message="What does zero to minimal error rate mean in SQD2?",
        previous_question="Define SQD1",
        previous_answer="SQD1 is Responsiveness.",
    )
    assert safe_sqd.triggered is False

    # 3. Online L2-regularized Logistic SGD learns custom clinic slang & down-weights dismissed false alarms
    custom_phrase = "sablay yung numero sa report"
    before = classify_implicit_dissatisfaction(custom_phrase, "Q", "A")
    for _ in range(6):
        ml_feedback_service.train_trigger_sgd_step(custom_phrase, label=1.0)
    after_pos = classify_implicit_dissatisfaction(custom_phrase, "Q", "A")
    assert after_pos.probability > before.probability
    assert after_pos.triggered is True

    # Dismissing as false alarm (label=0.0) reduces probability
    for _ in range(8):
        ml_feedback_service.train_trigger_sgd_step(custom_phrase, label=0.0)
    after_neg = classify_implicit_dissatisfaction(custom_phrase, "Q", "A")
    assert after_neg.probability < after_pos.probability


def test_bayesian_bandit_corpus_and_knowledge_reranking() -> None:
    """Verifies Beta(alpha, beta) posterior multipliers boost liked chunks, demote disliked chunks, and ignore dismissed flags."""
    ml_feedback_service.reset_in_memory_state()
    ml_feedback_service.set_cached_feedback(
        [
            FeedbackEntrySnapshot(
                id="fb-up-1",
                message_id="m1",
                conversation_id="c1",
                user_id="u1",
                user_role="admin",
                rating="up",
                signal_source="explicit",
                reason_tag="",
                comment="",
                trigger_confidence=100,
                question_text="What is TRC bed capacity?",
                answer_text="106 authorized beds (100 Male, 6 Female).",
                workbook_scope="",
                matched_corpus_ids=("sec_good",),
                matched_knowledge_ids=("kb_good",),
                review_status="resolved",
            ),
            FeedbackEntrySnapshot(
                id="fb-down-1",
                message_id="m2",
                conversation_id="c2",
                user_id="u1",
                user_role="admin",
                rating="down",
                signal_source="explicit",
                reason_tag="wrong_definition",
                comment="Wrong section",
                trigger_confidence=100,
                question_text="What is TRC bed capacity?",
                answer_text="Bad answer",
                workbook_scope="",
                matched_corpus_ids=("sec_bad",),
                matched_knowledge_ids=("kb_bad",),
                review_status="open",
            ),
            FeedbackEntrySnapshot(
                id="fb-dismissed",
                message_id="m3",
                conversation_id="c3",
                user_id="u2",
                user_role="user",
                rating="down",
                signal_source="implicit_trigger",
                reason_tag="implicit_dissatisfaction",
                comment="False alarm",
                trigger_confidence=75,
                question_text="Q",
                answer_text="A",
                workbook_scope="",
                matched_corpus_ids=("sec_dismissed",),
                matched_knowledge_ids=("kb_dismissed",),
                review_status="dismissed",
            ),
            FeedbackEntrySnapshot(
                id="fb-unreviewed-user",
                message_id="m4",
                conversation_id="c4",
                user_id="u3",
                user_role="user",
                rating="down",
                signal_source="explicit",
                reason_tag="wrong_count",
                comment="Unmoderated user dislike",
                trigger_confidence=100,
                question_text="Q",
                answer_text="A",
                workbook_scope="",
                matched_corpus_ids=("sec_unreviewed_user",),
                matched_knowledge_ids=("kb_unreviewed_user",),
                review_status="open",
            ),
        ]
    )

    assert ml_feedback_service.get_corpus_bandit_multiplier("sec_good") > 1.05
    assert ml_feedback_service.get_corpus_bandit_multiplier("sec_bad") < 0.95
    assert ml_feedback_service.get_corpus_bandit_multiplier("sec_dismissed") == 1.0
    assert ml_feedback_service.get_corpus_bandit_multiplier("sec_unreviewed_user") == 1.0
    assert ml_feedback_service.get_knowledge_bandit_bonus("kb_good") > 0.5
    assert ml_feedback_service.get_knowledge_bandit_bonus("kb_bad") < -0.5
    assert ml_feedback_service.get_knowledge_bandit_bonus("kb_dismissed") == 0.0
    assert ml_feedback_service.get_knowledge_bandit_bonus("kb_unreviewed_user") == 0.0


def test_explicit_like_dislike_api_idor_protection_and_thread_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies SSE done returns DB message_id, like/dislike upsert + delete, reason hydration, anti-poisoning, and IDOR protection."""
    monkeypatch.setattr(
        gemini_service, "settings", replace(settings, gemini_api_key="")
    )

    with _make_client() as client:
        admin_h = _login_admin(client)
        user_a_h = _signup_user(client, "user_a@trclu.gov.ph", admin_h, role="user")
        user_b_h = _signup_user(client, "user_b@trclu.gov.ph", admin_h, role="user")

        # User A streams a chat turn
        stream_res = client.post(
            "/api/chat/stream",
            json={"thread_id": "thread-fb-1", "message": "What is RARA?"},
            headers=user_a_h,
        )
        assert stream_res.status_code == 200
        frames = _parse_sse_frames(stream_res.text)
        done_frame = next(f for f in frames if f.get("type") == "done")
        msg_id = done_frame.get("message_id")
        assert isinstance(msg_id, str) and len(msg_id) >= 16

        # IDOR protection: User B CANNOT submit feedback on User A's message_id!
        idor_res = client.post(
            "/api/chat/feedback",
            json={"message_id": msg_id, "rating": "down", "reason_tag": "wrong_count"},
            headers=user_b_h,
        )
        assert idor_res.status_code in (403, 404)

        # User A likes the answer (public DTO omits internal RAG chunk IDs)
        like_res = client.post(
            "/api/chat/feedback",
            json={"message_id": msg_id, "rating": "up"},
            headers=user_a_h,
        )
        assert like_res.status_code == 200
        assert like_res.json()["feedback"]["rating"] == "up"
        assert "matched_corpus_ids" not in like_res.json()["feedback"]

        # User A switches to dislike with reason_tag + comment (does NOT poison Online SGD!)
        samples_before = ml_feedback_service.get_learned_model_summary()["sgd_training_samples"]
        dislike_res = client.post(
            "/api/chat/feedback",
            json={
                "message_id": msg_id,
                "rating": "down",
                "reason_tag": "wrong_definition",
                "comment": "Missed humanitarian reason",
            },
            headers=user_a_h,
        )
        assert dislike_res.status_code == 200
        assert dislike_res.json()["feedback"]["rating"] == "down"
        assert dislike_res.json()["feedback"]["reason_tag"] == "wrong_definition"
        assert (
            ml_feedback_service.get_learned_model_summary()["sgd_training_samples"]
            == samples_before
        )

        # Updating reason_tag without sending comment preserves saved comment!
        reason_update_res = client.post(
            "/api/chat/feedback",
            json={"message_id": msg_id, "rating": "down", "reason_tag": "incomplete"},
            headers=user_a_h,
        )
        assert reason_update_res.status_code == 200
        admin_queue = client.get("/api/admin/feedback", headers=admin_h).json()
        saved_item = next(i for i in admin_queue["items"] if i["message_id"] == msg_id)
        assert saved_item["comment"] == "Missed humanitarian reason"

        # Thread list hydrates BOTH userFeedback='down' AND userReasonTag='incomplete'
        threads_res = client.get("/api/chat/threads", headers=user_a_h)
        assert threads_res.status_code == 200
        msgs = threads_res.json()["threads"][0]["messages"]
        assistant_msg = next(m for m in msgs if m["id"] == msg_id)
        assert assistant_msg["userFeedback"] == "down"
        assert assistant_msg["userReasonTag"] == "incomplete"

        # Deleting feedback clears userFeedback and userReasonTag
        del_res = client.delete(f"/api/chat/feedback/{msg_id}", headers=user_a_h)
        assert del_res.status_code == 200
        threads_after = client.get("/api/chat/threads", headers=user_a_h).json()
        assistant_after = next(
            m for m in threads_after["threads"][0]["messages"] if m["id"] == msg_id
        )
        assert assistant_after["userFeedback"] is None
        assert assistant_after["userReasonTag"] == ""


def test_live_stream_implicit_trigger_auto_flags_previous_turn_and_self_audits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies follow-up trigger words auto-flag the prior assistant message and inject a self-audit suffix without breaking static prefix."""
    monkeypatch.setattr(
        gemini_service, "settings", replace(settings, gemini_api_key="fake-test-key")
    )
    captured_system_instructions: list[str] = []

    def _fake_failover(_client: Any, _resolved: Any, sys_inst: str):
        captured_system_instructions.append(sys_inst)
        yield ("Verified PCSU First Tranche is Php 680.00.", "int-mock-1")

    monkeypatch.setattr(gemini_service, "_get_genai_client", lambda _k: object())
    monkeypatch.setattr(gemini_service, "_run_gemini_with_failover", _fake_failover)

    with _make_client() as client:
        admin_h = _login_admin(client)
        user_h = _signup_user(client, "staff_trig@trclu.gov.ph", admin_h, role="staff")

        # Turn 1: Initial question
        r1 = client.post(
            "/api/chat/stream",
            json={"thread_id": "thread-imp-1", "message": "What is the First Tranche in PCSU?"},
            headers=user_h,
        )
        assert r1.status_code == 200
        first_done = next(f for f in _parse_sse_frames(r1.text) if f.get("type") == "done")
        first_msg_id = first_done["message_id"]
        assert not first_done.get("implicit_feedback_flagged")

        # Turn 2: User replies with dissatisfaction trigger words
        r2 = client.post(
            "/api/chat/stream",
            json={
                "thread_id": "thread-imp-1",
                "message": "Mali yung sagot mo, your answer is wrong! Recheck the amount.",
            },
            headers=user_h,
        )
        assert r2.status_code == 200
        second_done = next(f for f in _parse_sse_frames(r2.text) if f.get("type") == "done")
        assert second_done.get("implicit_feedback_flagged") is True

        # Turn 1 assistant message is now marked implicitFlagged=True in thread hydration
        threads_data = client.get("/api/chat/threads", headers=user_h).json()
        turn1_msg = next(
            m for m in threads_data["threads"][0]["messages"] if m["id"] == first_msg_id
        )
        assert turn1_msg["implicitFlagged"] is True

        # Admin Triage Queue sees the open implicit_trigger item, and can dismiss/resolve it
        client.cookies.clear()
        unauth = client.get("/api/admin/feedback")
        assert unauth.status_code == 401
        forbid = client.get("/api/admin/feedback", headers=user_h)
        assert forbid.status_code == 403

        admin_fb = client.get("/api/admin/feedback", headers=admin_h)
        assert admin_fb.status_code == 200
        fb_payload = admin_fb.json()
        assert fb_payload["summary"]["implicit_triggers"] >= 1
        assert fb_payload["summary"]["open_triage_count"] >= 1
        flagged_item = next(
            item
            for item in fb_payload["items"]
            if item["message_id"] == first_msg_id and item["signal_source"] == "implicit_trigger"
        )

        # Admin resolves or dismisses the triage item -> updates review_status and persists SGD state (idempotent on replay)
        assert "[IMPLICIT USER DISSATISFACTION DETECTED — SELF-AUDIT REQUIRED]" in captured_system_instructions[-1]
        assert "[IMPLICIT USER DISSATISFACTION DETECTED" not in captured_system_instructions[0]

        patch_res = client.patch(
            f"/api/admin/feedback/{flagged_item['id']}",
            json={"review_status": "dismissed"},
            headers=admin_h,
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["item"]["review_status"] == "dismissed"

        # Repeating identical review_status does not double-train SGD
        samples_after_first = client.get("/api/admin/feedback", headers=admin_h).json()[
            "summary"
        ]["sgd_training_samples"]
        assert samples_after_first == 1
        client.patch(
            f"/api/admin/feedback/{flagged_item['id']}",
            json={"review_status": "dismissed"},
            headers=admin_h,
        )
        ml_feedback_service.reset_in_memory_state()
        reloaded = client.get("/api/admin/feedback", headers=admin_h).json()
        assert reloaded["summary"]["sgd_training_samples"] == 1


def test_contrastive_feedback_lines_respect_rbac_zero_leakage() -> None:
    """Verifies Admin-turn golden exemplars and restricted workbook pitfalls NEVER leak into User prompts."""
    ml_feedback_service.reset_in_memory_state()
    ml_feedback_service.set_cached_feedback(
        [
            FeedbackEntrySnapshot(
                id="fb-admin-secret",
                message_id="m-adm",
                conversation_id="c-adm",
                user_id="u-adm",
                user_role="admin",
                rating="up",
                signal_source="explicit",
                reason_tag="",
                comment="",
                trigger_confidence=100,
                question_text="Show confidential payroll audit numbers",
                answer_text="ADMIN_PAYROLL_EXEMPLAR_999999",
                workbook_scope="Admin_Payroll",
                matched_corpus_ids=(),
                matched_knowledge_ids=(),
                review_status="resolved",
            ),
            FeedbackEntrySnapshot(
                id="fb-user-pitfall",
                message_id="m-usr",
                conversation_id="c-usr",
                user_id="u-usr",
                user_role="user",
                rating="down",
                signal_source="explicit",
                reason_tag="wrong_count",
                comment="Counted template rows",
                trigger_confidence=100,
                question_text="How many patients in Form 4 Residential?",
                answer_text="Old wrong answer",
                workbook_scope="Form_4_Residential",
                matched_corpus_ids=(),
                matched_knowledge_ids=(),
                review_status="open",
            ),
        ]
    )

    user_lines = "\n".join(
        ml_feedback_service.build_dynamic_feedback_learning_lines(
            query="Show confidential payroll audit numbers",
            role="user",
            active_workbook_keys=frozenset(),
        )
    )
    assert "ADMIN_PAYROLL_EXEMPLAR_999999" not in user_lines

    pitfall_lines = "\n".join(
        ml_feedback_service.build_dynamic_feedback_learning_lines(
            query="How many patients in Form 4 Residential?",
            role="user",
            active_workbook_keys=frozenset({"form_4_residential"}),
        )
    )
    assert "[ML FEEDBACK QUALITY GUARDRAILS" in pitfall_lines
    assert "wrong_count" in pitfall_lines or "Wrong Count" in pitfall_lines
    # Never injects the raw unverified wrong answer or user comment as clinical fact
    assert "Old wrong answer" not in pitfall_lines
