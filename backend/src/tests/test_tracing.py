"""Tests for TranscriptService — save and query conversation turns/tool calls.

Uses in-memory SQLite (aiosqlite) — no real MySQL required.
Follows the TDD pattern established in test_models.py and test_voice.py.
"""
import uuid

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from api.db.models import Base, TestCaseSpec, TestRunSession, TurnRole, ValidationStatus


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
async def db_session():
    """In-memory SQLite async session for unit tests."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session

    await engine.dispose()


@pytest.fixture
async def session_id(db_session: AsyncSession) -> str:
    """Creates a TestCaseSpec + TestRunSession and returns the session UUID."""
    tc = TestCaseSpec(
        id=str(uuid.uuid4()),
        raw_requirement="Test requirement",
    )
    db_session.add(tc)
    await db_session.flush()

    session = TestRunSession(
        id=str(uuid.uuid4()),
        test_case_id=tc.id,
    )
    db_session.add(session)
    await db_session.flush()
    return session.id


# ── TranscriptService import ──────────────────────────────────────────────────

class TestTranscriptServiceImport:
    def test_importable(self):
        from api.services.tracing.service import TranscriptService
        assert TranscriptService is not None


# ── save_turn ─────────────────────────────────────────────────────────────────

class TestSaveTurn:
    async def test_save_user_turn(self, db_session, session_id):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        turn = await svc.save_turn(session_id, 0, TurnRole.user, "Hello, I want to book a flight")

        assert turn.id is not None
        assert turn.session_id == session_id
        assert turn.turn_index == 0
        assert turn.role == TurnRole.user
        assert turn.message == "Hello, I want to book a flight"
        assert turn.latency_ms is None
        assert turn.silence_before_ms is None
        assert turn.audio_ref is None

    async def test_save_agent_turn_with_latency(self, db_session, session_id):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        turn = await svc.save_turn(
            session_id, 1, TurnRole.agent, "Sure, where are you flying from?",
            latency_ms=340, silence_before_ms=200
        )

        assert turn.role == TurnRole.agent
        assert turn.latency_ms == 340
        assert turn.silence_before_ms == 200

    async def test_save_turn_with_audio_ref(self, db_session, session_id):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        turn = await svc.save_turn(
            session_id, 0, TurnRole.user, "audio message",
            audio_ref="/app/data/audio/turn_0.wav"
        )
        assert turn.audio_ref == "/app/data/audio/turn_0.wav"

    async def test_save_multiple_turns(self, db_session, session_id):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        await svc.save_turn(session_id, 0, TurnRole.user, "Hello")
        await svc.save_turn(session_id, 1, TurnRole.agent, "Hi there!")
        await svc.save_turn(session_id, 2, TurnRole.user, "I need help")

        turns = await svc.get_transcript(session_id)
        assert len(turns) == 3
        assert turns[0].turn_index == 0
        assert turns[1].turn_index == 1
        assert turns[2].turn_index == 2


# ── save_tool_call ────────────────────────────────────────────────────────────

class TestSaveToolCall:
    async def test_save_tool_call_pass(self, db_session, session_id):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        event = await svc.save_tool_call(
            session_id=session_id,
            turn_index=3,
            tool_name="search_flights",
            arguments={"origin": "BOM", "destination": "DEL", "date": "2026-04-15"},
            output={"flights": [{"id": "6E-123"}]},
            duration_ms=820,
            validation_status=ValidationStatus.pass_,
        )

        assert event.id is not None
        assert event.tool_name == "search_flights"
        assert event.arguments["origin"] == "BOM"
        assert event.output == {"flights": [{"id": "6E-123"}]}
        assert event.duration_ms == 820
        assert event.validation_status == ValidationStatus.pass_

    async def test_save_tool_call_default_missing_status(self, db_session, session_id):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        event = await svc.save_tool_call(
            session_id=session_id,
            turn_index=2,
            tool_name="confirm_booking",
            arguments={"booking_id": "XYZ123"},
        )
        assert event.validation_status == ValidationStatus.missing
        assert event.output is None
        assert event.duration_ms is None

    async def test_save_tool_call_fail_status(self, db_session, session_id):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        event = await svc.save_tool_call(
            session_id=session_id,
            turn_index=4,
            tool_name="wrong_tool",
            arguments={},
            validation_status=ValidationStatus.fail,
        )
        assert event.validation_status == ValidationStatus.fail


# ── get_transcript ────────────────────────────────────────────────────────────

class TestGetTranscript:
    async def test_returns_empty_for_unknown_session(self, db_session):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        turns = await svc.get_transcript("nonexistent-session-id")
        assert turns == []

    async def test_returns_turns_ordered_by_index(self, db_session, session_id):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        # Insert out of order
        await svc.save_turn(session_id, 2, TurnRole.agent, "Second agent turn")
        await svc.save_turn(session_id, 0, TurnRole.user, "First user turn")
        await svc.save_turn(session_id, 1, TurnRole.agent, "First agent turn")

        turns = await svc.get_transcript(session_id)
        assert [t.turn_index for t in turns] == [0, 1, 2]

    async def test_does_not_return_other_session_turns(self, db_session, session_id):
        """Turns from another session must not bleed into results."""
        from api.services.tracing.service import TranscriptService

        # Create a second session
        tc2 = TestCaseSpec(id=str(uuid.uuid4()), raw_requirement="Another test")
        db_session.add(tc2)
        await db_session.flush()
        session2 = TestRunSession(id=str(uuid.uuid4()), test_case_id=tc2.id)
        db_session.add(session2)
        await db_session.flush()

        svc = TranscriptService(db_session)
        await svc.save_turn(session_id, 0, TurnRole.user, "Session 1 turn")
        await svc.save_turn(session2.id, 0, TurnRole.user, "Session 2 turn")

        turns = await svc.get_transcript(session_id)
        assert len(turns) == 1
        assert turns[0].message == "Session 1 turn"


# ── get_tool_calls ────────────────────────────────────────────────────────────

class TestGetToolCalls:
    async def test_returns_empty_for_unknown_session(self, db_session):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        calls = await svc.get_tool_calls("nonexistent-session-id")
        assert calls == []

    async def test_returns_tool_calls_ordered_by_turn_index(self, db_session, session_id):
        from api.services.tracing.service import TranscriptService
        svc = TranscriptService(db_session)
        await svc.save_tool_call(session_id, 4, "confirm_booking", {})
        await svc.save_tool_call(session_id, 2, "search_flights", {"origin": "BOM"})

        calls = await svc.get_tool_calls(session_id)
        assert calls[0].turn_index == 2
        assert calls[1].turn_index == 4
        assert calls[0].tool_name == "search_flights"
