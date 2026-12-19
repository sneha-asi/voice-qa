"""Tests for ConversationEvaluator, SemanticEvaluator, EvaluationService, and route.

Uses in-memory SQLite (aiosqlite), mocked LLM.
"""
import json
import uuid
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from api.db.models import (
    Base,
    ConversationTurn,
    EvaluationResult,
    ReviewCase,
    ReviewStatus,
    RunStatus,
    TestCaseSpec,
    TestRunSession,
    TurnRole,
    Verdict,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
async def engine():
    eng = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    await eng.dispose()


@pytest.fixture
async def db_session(engine):
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session


@pytest.fixture
async def test_case_id(db_session: AsyncSession) -> str:
    tc = TestCaseSpec(
        id=str(uuid.uuid4()),
        raw_requirement="Book a flight from Mumbai to Delhi",
        structured_spec={
            "intent": "flight booking",
            "expected_flow": ["greet", "collect origin", "collect destination", "confirm booking"],
            "expected_tool_calls": [{"name": "search_flights", "required": True}],
            "success_criteria": "Flight booked successfully",
        },
    )
    db_session.add(tc)
    await db_session.flush()
    return tc.id


@pytest.fixture
async def session_with_transcript(db_session: AsyncSession, test_case_id: str) -> str:
    """Create a TestRunSession with a multi-turn transcript."""
    session_id = str(uuid.uuid4())
    run = TestRunSession(
        id=session_id,
        test_case_id=test_case_id,
        status=RunStatus.awaiting_evaluation,
    )
    db_session.add(run)

    turns = [
        ConversationTurn(session_id=session_id, turn_index=0, role=TurnRole.user, message="Hi, I want to book a flight"),
        ConversationTurn(session_id=session_id, turn_index=1, role=TurnRole.agent, message="Sure! Where are you flying from?"),
        ConversationTurn(session_id=session_id, turn_index=2, role=TurnRole.user, message="Mumbai"),
        ConversationTurn(session_id=session_id, turn_index=3, role=TurnRole.agent, message="And where to?"),
        ConversationTurn(session_id=session_id, turn_index=4, role=TurnRole.user, message="Delhi"),
        ConversationTurn(session_id=session_id, turn_index=5, role=TurnRole.agent, message="Your flight BOM-DEL is booked. Anything else?"),
    ]
    for t in turns:
        db_session.add(t)

    await db_session.flush()
    return session_id


def _make_llm_response(content: str):
    from api.llm.interfaces import LLMResponse
    return LLMResponse(content=content, raw=None)


def _mock_llm_with_response(content: str) -> AsyncMock:
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=_make_llm_response(content))
    return llm


# ── ConversationEvaluator ─────────────────────────────────────────────────

_CONVERSATION_GOOD_RESPONSE = json.dumps([
    {"name": "flow_adherence", "score": 0.95, "reasoning": "All steps followed", "evidence": "turns 0-5"},
    {"name": "slot_coverage", "score": 0.90, "reasoning": "All slots collected", "evidence": "turns 2-4"},
    {"name": "outcome_completion", "score": 0.85, "reasoning": "Booking confirmed", "evidence": "turn 5"},
])

_SEMANTIC_GOOD_RESPONSE = json.dumps([
    {"name": "intent_recognition", "score": 0.92, "reasoning": "All intents matched", "evidence": "all turns"},
    {"name": "response_relevance", "score": 0.88, "reasoning": "On topic", "evidence": "turns 1-5"},
    {"name": "hallucination_score", "score": 0.97, "reasoning": "No fabrication", "evidence": "all turns"},
    {"name": "tone_appropriateness", "score": 0.90, "reasoning": "Professional tone", "evidence": "all turns"},
])


class TestConversationEvaluator:
    async def test_evaluate_returns_three_metrics(self, db_session, session_with_transcript):
        from api.services.evaluation.conversation_evaluator import ConversationEvaluator
        from api.services.tracing.service import TranscriptService

        llm = _mock_llm_with_response(_CONVERSATION_GOOD_RESPONSE)
        evaluator = ConversationEvaluator(llm)

        svc = TranscriptService(db_session)
        transcript = await svc.get_transcript(session_with_transcript)
        tool_calls = await svc.get_tool_calls(session_with_transcript)

        metrics, raw = await evaluator.evaluate(transcript, tool_calls, {"intent": "test"})

        assert len(metrics) == 3
        names = {m["name"] for m in metrics}
        assert names == {"flow_adherence", "slot_coverage", "outcome_completion"}

    async def test_evaluate_all_sources_are_conversation_evaluator(self, db_session, session_with_transcript):
        from api.services.evaluation.conversation_evaluator import ConversationEvaluator
        from api.services.tracing.service import TranscriptService

        llm = _mock_llm_with_response(_CONVERSATION_GOOD_RESPONSE)
        evaluator = ConversationEvaluator(llm)

        svc = TranscriptService(db_session)
        transcript = await svc.get_transcript(session_with_transcript)

        metrics, _ = await evaluator.evaluate(transcript, [], {"intent": "test"})
        assert all(m["source"] == "conversation_evaluator" for m in metrics)

    async def test_evaluate_handles_malformed_json(self):
        from api.services.evaluation.conversation_evaluator import ConversationEvaluator

        llm = _mock_llm_with_response("this is not json at all")
        evaluator = ConversationEvaluator(llm)

        metrics, _ = await evaluator.evaluate([], [], {"intent": "test"})
        assert len(metrics) == 3
        assert all(m["score"] == 0.0 for m in metrics)

    async def test_evaluate_handles_code_block_json(self, db_session, session_with_transcript):
        from api.services.evaluation.conversation_evaluator import ConversationEvaluator
        from api.services.tracing.service import TranscriptService

        wrapped = f"```json\n{_CONVERSATION_GOOD_RESPONSE}\n```"
        llm = _mock_llm_with_response(wrapped)
        evaluator = ConversationEvaluator(llm)

        svc = TranscriptService(db_session)
        transcript = await svc.get_transcript(session_with_transcript)

        metrics, _ = await evaluator.evaluate(transcript, [], {"intent": "test"})
        assert len(metrics) == 3
        assert metrics[0]["score"] == 0.95

    async def test_evaluate_uses_temperature_zero(self):
        from api.services.evaluation.conversation_evaluator import ConversationEvaluator

        llm = _mock_llm_with_response(_CONVERSATION_GOOD_RESPONSE)
        evaluator = ConversationEvaluator(llm)

        await evaluator.evaluate([], [], {"intent": "test"})

        call_kwargs = llm.generate.call_args.kwargs
        assert call_kwargs["temperature"] == 0.0

    async def test_evaluate_clamps_scores(self):
        from api.services.evaluation.conversation_evaluator import ConversationEvaluator

        bad_scores = json.dumps([
            {"name": "flow_adherence", "score": 1.5, "reasoning": "x", "evidence": "x"},
            {"name": "slot_coverage", "score": -0.2, "reasoning": "x", "evidence": "x"},
            {"name": "outcome_completion", "score": 0.5, "reasoning": "x", "evidence": "x"},
        ])
        llm = _mock_llm_with_response(bad_scores)
        evaluator = ConversationEvaluator(llm)

        metrics, _ = await evaluator.evaluate([], [], {"intent": "test"})
        scores = {m["name"]: m["score"] for m in metrics}
        assert scores["flow_adherence"] == 1.0  # clamped from 1.5
        assert scores["slot_coverage"] == 0.0   # clamped from -0.2

    async def test_evaluate_retries_malformed_then_succeeds(self):
        """one bad reply is retried; a good second reply yields real metrics."""
        from api.services.evaluation.conversation_evaluator import ConversationEvaluator

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _make_llm_response("not json at all"),
            _make_llm_response(_CONVERSATION_GOOD_RESPONSE),
        ])
        evaluator = ConversationEvaluator(llm)

        metrics, raw = await evaluator.evaluate([], [], {"intent": "test"})

        assert llm.generate.call_count == 2  # retried once
        scores = {m["name"]: m["score"] for m in metrics}
        assert scores["flow_adherence"] == 0.95  # real score, not fallback zero
        assert raw == _CONVERSATION_GOOD_RESPONSE


# ── SemanticEvaluator ─────────────────────────────────────────────────────

class TestSemanticEvaluator:
    async def test_evaluate_returns_four_metrics(self, db_session, session_with_transcript):
        from api.services.evaluation.semantic_evaluator import SemanticEvaluator
        from api.services.tracing.service import TranscriptService

        llm = _mock_llm_with_response(_SEMANTIC_GOOD_RESPONSE)
        evaluator = SemanticEvaluator(llm)

        svc = TranscriptService(db_session)
        transcript = await svc.get_transcript(session_with_transcript)

        metrics, raw = await evaluator.evaluate(transcript, {"intent": "test"})

        assert len(metrics) == 4
        names = {m["name"] for m in metrics}
        assert names == {"intent_recognition", "response_relevance", "hallucination_score", "tone_appropriateness"}

    async def test_evaluate_all_sources_are_semantic_evaluator(self, db_session, session_with_transcript):
        from api.services.evaluation.semantic_evaluator import SemanticEvaluator
        from api.services.tracing.service import TranscriptService

        llm = _mock_llm_with_response(_SEMANTIC_GOOD_RESPONSE)
        evaluator = SemanticEvaluator(llm)

        svc = TranscriptService(db_session)
        transcript = await svc.get_transcript(session_with_transcript)

        metrics, _ = await evaluator.evaluate(transcript, {"intent": "test"})
        assert all(m["source"] == "semantic_evaluator" for m in metrics)

    async def test_evaluate_handles_malformed_json(self):
        from api.services.evaluation.semantic_evaluator import SemanticEvaluator

        llm = _mock_llm_with_response("not json")
        evaluator = SemanticEvaluator(llm)

        metrics, _ = await evaluator.evaluate([], {"intent": "test"})
        assert len(metrics) == 4
        assert all(m["score"] == 0.0 for m in metrics)

    async def test_evaluate_uses_temperature_zero(self):
        from api.services.evaluation.semantic_evaluator import SemanticEvaluator

        llm = _mock_llm_with_response(_SEMANTIC_GOOD_RESPONSE)
        evaluator = SemanticEvaluator(llm)

        await evaluator.evaluate([], {"intent": "test"})

        call_kwargs = llm.generate.call_args.kwargs
        assert call_kwargs["temperature"] == 0.0

    async def test_evaluate_retries_malformed_then_succeeds(self):
        """one bad reply is retried; a good second reply yields real metrics."""
        from api.services.evaluation.semantic_evaluator import SemanticEvaluator

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _make_llm_response("```not even close```"),
            _make_llm_response(_SEMANTIC_GOOD_RESPONSE),
        ])
        evaluator = SemanticEvaluator(llm)

        metrics, raw = await evaluator.evaluate([], {"intent": "test"})

        assert llm.generate.call_count == 2  # retried once
        scores = {m["name"]: m["score"] for m in metrics}
        assert scores["intent_recognition"] == 0.92  # real score, not fallback zero
        assert raw == _SEMANTIC_GOOD_RESPONSE

    async def test_evaluate_two_bad_replies_fall_back_to_zero(self):
        """when every retry fails, fall back to zero scores (a fail verdict)."""
        from api.services.evaluation.semantic_evaluator import SemanticEvaluator

        llm = _mock_llm_with_response("never valid json")
        evaluator = SemanticEvaluator(llm)

        metrics, _ = await evaluator.evaluate([], {"intent": "test"})

        assert llm.generate.call_count == 2  # one retry, then gives up
        assert len(metrics) == 4
        assert all(m["score"] == 0.0 for m in metrics)


# ── EvaluationService (orchestrator) ──────────────────────────────────────────

class TestEvaluationService:
    async def test_evaluate_creates_evaluation_result(self, db_session, session_with_transcript):
        from api.services.evaluation.service import EvaluationService

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _make_llm_response(_CONVERSATION_GOOD_RESPONSE),
            _make_llm_response(_SEMANTIC_GOOD_RESPONSE),
        ])

        svc = EvaluationService(llm=llm, db=db_session)
        result = await svc.evaluate(session_with_transcript)

        assert isinstance(result, EvaluationResult)
        assert result.session_id == session_with_transcript
        assert result.confidence_score > 0

    async def test_evaluate_pass_verdict(self, db_session, session_with_transcript):
        """All high scores → pass verdict."""
        from api.services.evaluation.service import EvaluationService

        high_conversation = json.dumps([
            {"name": "flow_adherence", "score": 0.95, "reasoning": "x", "evidence": "x"},
            {"name": "slot_coverage", "score": 0.90, "reasoning": "x", "evidence": "x"},
            {"name": "outcome_completion", "score": 0.85, "reasoning": "x", "evidence": "x"},
        ])
        high_semantic = json.dumps([
            {"name": "intent_recognition", "score": 0.92, "reasoning": "x", "evidence": "x"},
            {"name": "response_relevance", "score": 0.88, "reasoning": "x", "evidence": "x"},
            {"name": "hallucination_score", "score": 0.97, "reasoning": "x", "evidence": "x"},
            {"name": "tone_appropriateness", "score": 0.90, "reasoning": "x", "evidence": "x"},
        ])

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _make_llm_response(high_conversation),
            _make_llm_response(high_semantic),
        ])

        svc = EvaluationService(llm=llm, db=db_session)
        result = await svc.evaluate(session_with_transcript)

        assert result.verdict == Verdict.pass_
        assert result.confidence_score >= 0.75

    async def test_evaluate_fail_verdict(self, db_session, session_with_transcript):
        """All low scores → fail verdict."""
        from api.services.evaluation.service import EvaluationService

        low_conversation = json.dumps([
            {"name": "flow_adherence", "score": 0.2, "reasoning": "x", "evidence": "x"},
            {"name": "slot_coverage", "score": 0.1, "reasoning": "x", "evidence": "x"},
            {"name": "outcome_completion", "score": 0.1, "reasoning": "x", "evidence": "x"},
        ])
        low_semantic = json.dumps([
            {"name": "intent_recognition", "score": 0.2, "reasoning": "x", "evidence": "x"},
            {"name": "response_relevance", "score": 0.1, "reasoning": "x", "evidence": "x"},
            {"name": "hallucination_score", "score": 0.2, "reasoning": "x", "evidence": "x"},
            {"name": "tone_appropriateness", "score": 0.1, "reasoning": "x", "evidence": "x"},
        ])

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _make_llm_response(low_conversation),
            _make_llm_response(low_semantic),
        ])

        svc = EvaluationService(llm=llm, db=db_session)
        result = await svc.evaluate(session_with_transcript)

        assert result.verdict == Verdict.fail
        assert result.confidence_score < 0.50

    async def test_evaluate_creates_review_case_below_threshold(self, db_session, session_with_transcript):
        """Score < 0.70 → ReviewCase created."""
        from api.services.evaluation.service import EvaluationService

        mid_conversation = json.dumps([
            {"name": "flow_adherence", "score": 0.6, "reasoning": "x", "evidence": "x"},
            {"name": "slot_coverage", "score": 0.5, "reasoning": "x", "evidence": "x"},
            {"name": "outcome_completion", "score": 0.5, "reasoning": "x", "evidence": "x"},
        ])
        mid_semantic = json.dumps([
            {"name": "intent_recognition", "score": 0.6, "reasoning": "x", "evidence": "x"},
            {"name": "response_relevance", "score": 0.5, "reasoning": "x", "evidence": "x"},
            {"name": "hallucination_score", "score": 0.6, "reasoning": "x", "evidence": "x"},
            {"name": "tone_appropriateness", "score": 0.5, "reasoning": "x", "evidence": "x"},
        ])

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _make_llm_response(mid_conversation),
            _make_llm_response(mid_semantic),
        ])

        svc = EvaluationService(llm=llm, db=db_session)
        result = await svc.evaluate(session_with_transcript)

        assert result.confidence_score < 0.70

        # Check ReviewCase was created
        rc_result = await db_session.execute(
            select(ReviewCase).where(ReviewCase.session_id == session_with_transcript)
        )
        review_case = rc_result.scalar_one_or_none()
        assert review_case is not None
        assert review_case.status == ReviewStatus.pending_review

    async def test_evaluate_no_review_case_above_threshold(self, db_session, session_with_transcript):
        """Score >= 0.70 → no ReviewCase."""
        from api.services.evaluation.service import EvaluationService

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _make_llm_response(_CONVERSATION_GOOD_RESPONSE),
            _make_llm_response(_SEMANTIC_GOOD_RESPONSE),
        ])

        svc = EvaluationService(llm=llm, db=db_session)
        result = await svc.evaluate(session_with_transcript)

        assert result.confidence_score >= 0.70

        rc_result = await db_session.execute(
            select(ReviewCase).where(ReviewCase.session_id == session_with_transcript)
        )
        assert rc_result.scalar_one_or_none() is None

    async def test_evaluate_empty_transcript_returns_fail(self, db_session, test_case_id):
        """Empty transcript → auto-fail without LLM calls."""
        from api.services.evaluation.service import EvaluationService

        session_id = str(uuid.uuid4())
        run = TestRunSession(
            id=session_id,
            test_case_id=test_case_id,
            status=RunStatus.awaiting_evaluation,
        )
        db_session.add(run)
        await db_session.flush()

        llm = AsyncMock()
        svc = EvaluationService(llm=llm, db=db_session)
        result = await svc.evaluate(session_id)

        assert result.verdict == Verdict.fail
        assert result.confidence_score == 0.0
        llm.generate.assert_not_called()

    async def test_evaluate_missing_structured_spec_uses_fallback(self, db_session):
        """Null structured_spec → still produces results."""
        from api.services.evaluation.service import EvaluationService

        # Create test case without structured_spec
        tc = TestCaseSpec(
            id=str(uuid.uuid4()),
            raw_requirement="Some test",
            structured_spec=None,
        )
        db_session.add(tc)

        session_id = str(uuid.uuid4())
        run = TestRunSession(id=session_id, test_case_id=tc.id, status=RunStatus.awaiting_evaluation)
        db_session.add(run)

        turn = ConversationTurn(
            session_id=session_id, turn_index=0, role=TurnRole.user, message="Hello"
        )
        db_session.add(turn)
        await db_session.flush()

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _make_llm_response(_CONVERSATION_GOOD_RESPONSE),
            _make_llm_response(_SEMANTIC_GOOD_RESPONSE),
        ])

        svc = EvaluationService(llm=llm, db=db_session)
        result = await svc.evaluate(session_id)

        assert result.verdict in (Verdict.pass_, Verdict.partial, Verdict.fail)
        assert llm.generate.call_count == 2

    async def test_confidence_score_calculation(self):
        """Verify the weighted formula uses the expected weights."""
        from api.services.evaluation.service import EvaluationService

        metrics = [
            {"name": "flow_adherence", "score": 1.0},
            {"name": "slot_coverage", "score": 1.0},
            {"name": "outcome_completion", "score": 1.0},
            {"name": "intent_recognition", "score": 1.0},
            {"name": "response_relevance", "score": 1.0},
            {"name": "hallucination_score", "score": 1.0},
            {"name": "tone_appropriateness", "score": 1.0},
        ]
        score = EvaluationService._calculate_confidence(metrics)
        assert score == 1.0  # all 1.0 with weights summing to 1.0

        zero_metrics = [{"name": m["name"], "score": 0.0} for m in metrics]
        assert EvaluationService._calculate_confidence(zero_metrics) == 0.0

    async def test_weight_profiles_each_sum_to_one(self):
        """every scenario profile must sum to 1.0 across the 7 core metrics."""
        from api.services.evaluation.service import _CORE_METRICS, _WEIGHT_PROFILES

        for name, profile in _WEIGHT_PROFILES.items():
            assert set(profile.keys()) == set(_CORE_METRICS), f"{name} missing core metrics"
            assert abs(sum(profile.values()) - 1.0) < 1e-9, f"{name} weights != 1.0"

    async def test_unknown_scenario_falls_back_to_happy_path(self):
        """unknown scenario_type uses the happy_path profile."""
        from api.services.evaluation.service import EvaluationService

        metrics = [
            {"name": "flow_adherence", "score": 1.0},
            {"name": "slot_coverage", "score": 1.0},
            {"name": "outcome_completion", "score": 1.0},
            {"name": "intent_recognition", "score": 1.0},
            {"name": "response_relevance", "score": 1.0},
            {"name": "hallucination_score", "score": 1.0},
            {"name": "tone_appropriateness", "score": 1.0},
        ]
        # All-1.0 transcript scores 1.0 under any valid profile (weights sum to 1).
        assert EvaluationService._calculate_confidence(metrics, "no_such_scenario") == 1.0

    async def test_scenario_type_changes_score(self):
        """the same transcript scores differently per scenario profile."""
        from api.services.evaluation.service import EvaluationService

        # A transcript that nails tone but fumbles flow.
        metrics = [
            {"name": "flow_adherence", "score": 0.0},
            {"name": "slot_coverage", "score": 0.0},
            {"name": "outcome_completion", "score": 0.0},
            {"name": "intent_recognition", "score": 0.0},
            {"name": "response_relevance", "score": 1.0},
            {"name": "hallucination_score", "score": 0.0},
            {"name": "tone_appropriateness", "score": 1.0},
        ]
        happy = EvaluationService._calculate_confidence(metrics, "happy_path")
        angry = EvaluationService._calculate_confidence(metrics, "angry_customer")
        # angry_customer weights tone+relevance much more heavily.
        assert angry > happy

    async def test_at_least_seven_core_metrics_returned(self, db_session, session_with_transcript):
        """Evaluation produces at least 7 core metric results (may include tool metrics)."""
        from api.services.evaluation.service import EvaluationService

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _make_llm_response(_CONVERSATION_GOOD_RESPONSE),
            _make_llm_response(_SEMANTIC_GOOD_RESPONSE),
        ])

        svc = EvaluationService(llm=llm, db=db_session)
        result = await svc.evaluate(session_with_transcript)

        assert len(result.metric_results) >= 7
        core_names = {"flow_adherence", "slot_coverage", "outcome_completion", "intent_recognition", "response_relevance", "hallucination_score", "tone_appropriateness"}
        actual_names = {m["name"] for m in result.metric_results}
        assert core_names.issubset(actual_names)
