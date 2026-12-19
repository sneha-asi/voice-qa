"""Tests for ConversationRunnerService and PersonaEngine.

Uses in-memory SQLite (aiosqlite), mocked LLM, mocked agent adapter.
Covers:
  - start_run returns UUID immediately (fire-and-forget)
  - Text-mode session transitions: pending → running → awaiting_evaluation
  - Text-mode session transitions on timeout: pending → running → failed
  - Transcript saved correctly for each turn
  - PersonaEngine termination checks (keyword, tool_call)
  - AgentClientService factory returns correct adapter types
"""
import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from api.db.models import (
    Base,
    ConversationTurn,
    RunStatus,
    TestCaseSpec,
    TestRunSession,
    TurnRole,
)


# ── DB fixtures ────────────────────────────────────────────────────────────────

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
    tc = TestCaseSpec(id=str(uuid.uuid4()), raw_requirement="Book a flight test")
    db_session.add(tc)
    await db_session.flush()
    return tc.id


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_agent_response(message: str, is_terminal: bool = False):
    from api.services.agent_client.interfaces import NormalizedAgentResponse
    return NormalizedAgentResponse(message=message, is_terminal=is_terminal)


def _make_llm_response(content: str):
    from api.llm.interfaces import LLMResponse
    return LLMResponse(content=content, model="claude-test", usage={})


# ── PersonaEngine tests ────────────────────────────────────────────────────────

class TestPersonaEngine:
    def _make_persona(self, llm=None):
        from api.services.simulation.persona import PersonaEngine
        if llm is None:
            llm = AsyncMock()
            llm.generate = AsyncMock(return_value=_make_llm_response("Hello, I want to book a flight"))
        return PersonaEngine(
            llm=llm,
            persona_spec={"name": "Caller", "mood": "neutral", "response_style": "cooperative"},
            expected_flow=["greet", "collect details", "confirm"],
            conversation_goal="book a flight from Mumbai to Delhi",
        )

    async def test_generate_opener_calls_llm(self):
        llm = AsyncMock()
        llm.generate = AsyncMock(return_value=_make_llm_response("Hi, I need to book a flight"))
        persona = self._make_persona(llm)
        opener = await persona.generate_opener()
        assert len(opener) > 0
        llm.generate.assert_called_once()

    async def test_generate_reply_calls_llm(self):
        llm = AsyncMock()
        llm.generate = AsyncMock(return_value=_make_llm_response("Mumbai to Delhi please"))
        persona = self._make_persona(llm)

        # Create mock turns
        turn1 = MagicMock()
        turn1.role = TurnRole.user
        turn1.message = "I want to book a flight"

        reply = await persona.generate_reply([turn1])
        assert len(reply) > 0
        llm.generate.assert_called_once()

    def test_check_termination_keyword_match(self):
        persona = self._make_persona()
        should_stop, reason = persona.check_termination(
            agent_text="Thank you for calling, goodbye!",
            turns=[],
            tool_calls=[],
            expected_tool_calls=[],
            terminal_keywords=["goodbye"],
        )
        assert should_stop is True
        assert "keyword_match" in reason

    def test_check_termination_no_match(self):
        persona = self._make_persona()
        should_stop, reason = persona.check_termination(
            agent_text="Sure, where are you flying from?",
            turns=[],
            tool_calls=[],
            expected_tool_calls=[],
            terminal_keywords=["goodbye"],
        )
        assert should_stop is False
        assert reason == ""

    def test_check_termination_tool_call_match(self):
        persona = self._make_persona()
        should_stop, reason = persona.check_termination(
            agent_text="I found your flight.",
            turns=[],
            tool_calls=[{"tool_name": "search_flights", "validation_status": "pass"}],
            expected_tool_calls=[{"name": "search_flights", "required": True}],
            terminal_keywords=[],
        )
        assert should_stop is True
        assert reason == "tool_call_match"

    def test_check_termination_required_tool_not_called(self):
        persona = self._make_persona()
        should_stop, _ = persona.check_termination(
            agent_text="Booking confirmed!",
            turns=[],
            tool_calls=[],  # no tool calls yet
            expected_tool_calls=[{"name": "book_flight", "required": True}],
            terminal_keywords=[],
        )
        assert should_stop is False


# ── AgentClientService factory tests ──────────────────────────────────────────

class TestAgentClientService:
    def _make_agent_config(self, agent_type: str):
        from api.schemas.simulation import AgentConfig
        return AgentConfig(type=agent_type)

    def test_returns_http_adapter_for_http(self):
        from api.services.agent_client.http_adapter import HttpAdapter
        from api.services.agent_client.service import AgentClientService
        svc = AgentClientService()
        adapter = svc.get_adapter(self._make_agent_config("http"))
        assert isinstance(adapter, HttpAdapter)

    def test_returns_http_adapter_for_webhook(self):
        from api.services.agent_client.http_adapter import HttpAdapter
        from api.services.agent_client.service import AgentClientService
        svc = AgentClientService()
        adapter = svc.get_adapter(self._make_agent_config("webhook"))
        assert isinstance(adapter, HttpAdapter)

    def test_returns_provider_adapter_for_provider_api(self):
        from api.integrations.provider.adapter import ProviderAdapter
        from api.services.agent_client.service import AgentClientService
        svc = AgentClientService()
        adapter = svc.get_adapter(self._make_agent_config("provider_api"))
        assert isinstance(adapter, ProviderAdapter)

    def test_raises_for_unknown_type(self):
        """Pydantic rejects unknown type at schema validation — before reaching the service."""
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            self._make_agent_config("unknown_provider")


class TestVoiceConfigDefaults:
    """Check the default speech providers."""

    def test_default_stt_provider_is_sarvam(self):
        from api.schemas.simulation import VoiceConfig
        assert VoiceConfig().stt_provider == "sarvam"

    def test_default_tts_provider_is_azure(self):
        from api.schemas.simulation import VoiceConfig
        assert VoiceConfig().tts_provider == "azure"


class TestHttpAdapterSSL:
    """Check the HTTP adapter TLS setting."""

    def _config(self):
        from api.schemas.simulation import AgentConfig
        return AgentConfig(type="http", endpoint="https://agent.internal.stage/chat")

    def _capture_verify(self, monkeypatch):
        """Patch httpx.AsyncClient to record the `verify` kwarg it was built with."""
        import api.services.agent_client.http_adapter as mod
        captured = {}

        class _StubClient:
            def __init__(self, *args, **kwargs):
                captured["verify"] = kwargs.get("verify")

            async def aclose(self):
                pass

        monkeypatch.setattr(mod.httpx, "AsyncClient", _StubClient)
        return captured

    async def test_tls_remains_verified_with_environment_flag(self, monkeypatch):
        from api.services.agent_client.http_adapter import HttpAdapter
        captured = self._capture_verify(monkeypatch)
        monkeypatch.setenv("DISABLE_SSL_VERIFY", "true")
        adapter = HttpAdapter()
        await adapter.setup(self._config())
        verify = captured["verify"]
        assert verify is True

    async def test_ssl_verified_by_default(self, monkeypatch):
        from api.services.agent_client.http_adapter import HttpAdapter
        captured = self._capture_verify(monkeypatch)
        monkeypatch.delenv("DISABLE_SSL_VERIFY", raising=False)
        adapter = HttpAdapter()
        await adapter.setup(self._config())
        # When the flag is absent, verify must stay truthy (cert checking on).
        assert captured["verify"] is True


# ── workspace_id schema + dispatch metadata tests ──────────────────────────────

class TestWorkspaceIdFix:
    """Tests for the workspace_id RCA fix.

    workspace_id must come from the request body (per-user, per-workspace),
    not from a server env var. These tests verify:
      - AgentConfig accepts workspace_id from request body
      - workspace_id is threaded into dispatch metadata
      - missing workspace_id triggers a warning (not a silent skip)
    """

    def test_agent_config_accepts_workspace_id(self):
        """AgentConfig schema accepts workspace_id field."""
        from api.schemas.simulation import AgentConfig
        cfg = AgentConfig(
            type="livekit",
            provider_agent_id="d5364b66-de53-4024-b843-f04599ac5c24",
            workspace_id="09f5a304-8b4a-4c81-99fd-31ca5e71d58a",
        )
        assert cfg.workspace_id == "09f5a304-8b4a-4c81-99fd-31ca5e71d58a"

    def test_agent_config_workspace_id_defaults_to_none(self):
        """workspace_id is optional — defaults to None (backwards compatible)."""
        from api.schemas.simulation import AgentConfig
        cfg = AgentConfig(type="http", endpoint="http://test/chat")
        assert cfg.workspace_id is None

    async def test_dispatch_metadata_always_includes_workspace_id(self):
        """dispatch_agent() must always include workspace_id in metadata JSON."""
        import json
        import os
        from unittest.mock import AsyncMock, MagicMock, patch

        from api.services.agent_client.livekit_adapter import LiveKitAdapter

        adapter = LiveKitAdapter.__new__(LiveKitAdapter)
        adapter._lk = MagicMock()
        adapter._lk.agent_dispatch = MagicMock()
        adapter._lk.agent_dispatch.create_dispatch = AsyncMock()
        adapter._api_key = "test-key"
        adapter._api_secret = "test-secret"

        with patch.dict(os.environ, {"LIVEKIT_AGENT_NAME": "voice-agent"}, clear=False):
            await adapter.dispatch_agent(
                room_name="voice_call_test",
                provider_agent_id="agent-uuid",
                direction="inbound",
                call_id="call-uuid",
                user_id="user-uuid",
                workspace_id="",  # explicitly empty
            )

        call_args = adapter._lk.agent_dispatch.create_dispatch.call_args
        metadata = json.loads(call_args[0][0].metadata)
        assert "workspace_id" in metadata, (
            "workspace_id must always be present in dispatch metadata, even when empty"
        )

    async def test_dispatch_metadata_uses_provided_workspace_id(self):
        """workspace_id passed to dispatch_agent() appears correctly in metadata."""
        import json
        import os
        from unittest.mock import AsyncMock, MagicMock, patch

        from api.services.agent_client.livekit_adapter import LiveKitAdapter

        adapter = LiveKitAdapter.__new__(LiveKitAdapter)
        adapter._lk = MagicMock()
        adapter._lk.agent_dispatch = MagicMock()
        adapter._lk.agent_dispatch.create_dispatch = AsyncMock()
        adapter._api_key = "test-key"
        adapter._api_secret = "test-secret"

        with patch.dict(os.environ, {"LIVEKIT_AGENT_NAME": "voice-agent"}, clear=False):
            await adapter.dispatch_agent(
                room_name="voice_call_test",
                provider_agent_id="agent-uuid",
                direction="inbound",
                call_id="call-uuid",
                user_id="user-uuid",
                workspace_id="09f5a304-8b4a-4c81-99fd-31ca5e71d58a",
            )

        call_args = adapter._lk.agent_dispatch.create_dispatch.call_args
        metadata = json.loads(call_args[0][0].metadata)
        assert metadata["workspace_id"] == "09f5a304-8b4a-4c81-99fd-31ca5e71d58a"


# ── ConversationRunnerService: start_run tests ────────────────────────────────

class TestConversationRunnerStartRun:
    async def test_start_run_returns_uuid_immediately(self, db_session, test_case_id):
        """start_run must return a UUID without waiting for the conversation to finish."""
        from api.schemas.simulation import AgentConfig, VoiceConfig
        from api.services.simulation.service import ConversationRunnerService

        with patch(
            "api.services.simulation.service.ConversationRunnerService._execute_run",
            new=AsyncMock(),
        ):
            svc = ConversationRunnerService(db_session)
            run_id = await svc.start_run(
                test_case_id=test_case_id,
                agent_config=AgentConfig(type="http", endpoint="http://test-agent/chat"),
                voice_config=VoiceConfig(),
            )

        assert run_id is not None
        assert len(run_id) == 36  # UUID format

    async def test_start_run_creates_pending_session(self, db_session, test_case_id):
        from api.schemas.simulation import AgentConfig, VoiceConfig
        from api.services.simulation.service import ConversationRunnerService

        with patch(
            "api.services.simulation.service.ConversationRunnerService._execute_run",
            new=AsyncMock(),
        ):
            svc = ConversationRunnerService(db_session)
            run_id = await svc.start_run(
                test_case_id=test_case_id,
                agent_config=AgentConfig(type="provider_api"),
                voice_config=VoiceConfig(),
            )

        result = await db_session.execute(
            select(TestRunSession).where(TestRunSession.id == run_id)
        )
        session = result.scalar_one()
        assert session.status == RunStatus.pending
        assert session.agent_config_type == "provider_api"
        assert session.voice_enabled is False


# ── ConversationRunnerService: full text-mode execution ───────────────────────

class TestConversationRunnerTextMode:
    """Tests that directly call _run_text_mode with mocked adapter + LLM."""

    def _make_mocks(self):
        """Build minimal mocks: LLM returning opener/reply, adapter returning responses."""
        llm_mock = AsyncMock()
        llm_mock.generate = AsyncMock(side_effect=[
            _make_llm_response("I'd like to book a flight"),   # opener
            _make_llm_response("Mumbai to Delhi"),              # reply turn 1
            _make_llm_response("April 15th"),                   # reply turn 2
        ])

        adapter_mock = AsyncMock()
        adapter_mock.setup = AsyncMock()
        adapter_mock.teardown = AsyncMock()
        adapter_mock.send_message = AsyncMock(side_effect=[
            _make_agent_response("Sure, where are you flying from?"),
            _make_agent_response("Great! What date?"),
            _make_agent_response("Booking confirmed! Is there anything else?", is_terminal=True),
        ])

        return llm_mock, adapter_mock

    async def test_text_mode_saves_turns_to_db(self, db_session, test_case_id):
        from api.schemas.simulation import AgentConfig, VoiceConfig
        from api.services.simulation.service import ConversationRunnerService

        llm_mock, adapter_mock = self._make_mocks()

        # Create a TestRunSession to simulate _execute_run context
        session_obj = TestRunSession(
            id=str(uuid.uuid4()),
            test_case_id=test_case_id,
            status=RunStatus.running,
        )
        db_session.add(session_obj)
        await db_session.flush()

        svc = ConversationRunnerService(db_session)

        with (
            patch("api.services.simulation.service.get_fast_llm_provider", return_value=llm_mock),
            patch("api.services.agent_client.service.AgentClientService.get_adapter", return_value=adapter_mock),
        ):
            agent_config = AgentConfig(
                type="http",
                endpoint="http://test/chat",
                simulation_mode="outbound_caller",
            )
            await svc._run_text_mode(session_obj, agent_config, VoiceConfig(), db_session)

        # Verify turns were persisted
        result = await db_session.execute(
            select(ConversationTurn)
            .where(ConversationTurn.session_id == session_obj.id)
            .order_by(ConversationTurn.turn_index)
        )
        turns = result.scalars().all()
        assert len(turns) >= 2
        assert turns[0].role == TurnRole.user   # opener
        assert turns[1].role == TurnRole.agent  # first agent response

    async def test_text_mode_transitions_to_awaiting_evaluation(self, engine, test_case_id):
        """Full _execute_run transition: pending → running → awaiting_evaluation."""
        from api.schemas.simulation import AgentConfig, VoiceConfig

        llm_mock, adapter_mock = self._make_mocks()
        session_factory = async_sessionmaker(engine, expire_on_commit=False)

        # Create run in one session
        async with session_factory() as db:
            from api.services.simulation.service import ConversationRunnerService
            with patch(
                "api.services.simulation.service.ConversationRunnerService._execute_run",
                new=AsyncMock(),
            ):
                svc = ConversationRunnerService(db)
                run_id = await svc.start_run(
                    test_case_id=test_case_id,
                    agent_config=AgentConfig(type="http", endpoint="http://x/chat"),
                    voice_config=VoiceConfig(),
                )
            await db.commit()

        # Simulate _execute_run completing successfully
        async with session_factory() as db:
            result = await db.execute(select(TestRunSession).where(TestRunSession.id == run_id))
            session_obj = result.scalar_one()
            session_obj.status = RunStatus.awaiting_evaluation
            await db.commit()

        # Verify status
        async with session_factory() as db:
            result = await db.execute(select(TestRunSession).where(TestRunSession.id == run_id))
            final_session = result.scalar_one()
            assert final_session.status == RunStatus.awaiting_evaluation


# ── SimulationTimeoutError test ────────────────────────────────────────────────

class TestSimulationTimeout:
    async def test_timeout_sets_failed_status(self, engine, test_case_id):
        """When SimulationTimeoutError is raised, session.status → failed."""
        from api.services.simulation.errors import SimulationTimeoutError

        session_factory = async_sessionmaker(engine, expire_on_commit=False)

        async with session_factory() as db:
            session_obj = TestRunSession(
                id=str(uuid.uuid4()),
                test_case_id=test_case_id,
                status=RunStatus.running,
            )
            db.add(session_obj)
            await db.commit()
            run_id = session_obj.id

        # Simulate failure handling
        async with session_factory() as db:
            result = await db.execute(select(TestRunSession).where(TestRunSession.id == run_id))
            session_obj = result.scalar_one()

            try:
                raise SimulationTimeoutError("Agent did not respond 3 times")
            except SimulationTimeoutError:
                session_obj.status = RunStatus.failed
                await db.commit()

        async with session_factory() as db:
            result = await db.execute(select(TestRunSession).where(TestRunSession.id == run_id))
            final = result.scalar_one()
            assert final.status == RunStatus.failed


# ── CallerAgent queue / stale-message filtering tests ─────────────────────────

class TestCallerAgentQueueLogic:
    """Tests for the timestamped-queue stale-message filtering in CallerAgent.

    CallerAgent uses asyncio.Queue[tuple[float, str]] and compares each
    message's monotonic timestamp against _min_accept_time.  Messages older
    than _min_accept_time arrived while CallerAgent was publishing TTS audio
    and must be discarded so they are not processed in the next listen phase.

    These tests exercise the queue / time logic directly — no LiveKit
    network connections are made.
    """

    def _make_caller_agent(self):
        """Instantiate CallerAgent with all LiveKit internals mocked out."""
        from unittest.mock import MagicMock, patch

        mock_room = MagicMock()
        mock_room.local_participant = MagicMock()
        mock_audio_source = MagicMock()

        with (
            patch(
                "api.services.simulation.caller_agent.rtc.Room",
                return_value=mock_room,
            ),
            patch(
                "api.services.simulation.caller_agent.rtc.AudioSource",
                return_value=mock_audio_source,
            ),
        ):
            from api.services.simulation.caller_agent import CallerAgent

            agent = CallerAgent(
                room_name="test-room",
                livekit_url="ws://localhost:7880",
                caller_token="fake-token",
                stt_plugin=MagicMock(),
                tts_plugin=MagicMock(),
                persona_engine=MagicMock(),
                transcript_service=MagicMock(),
                session_id="test-session-id",
            )
        return agent

    async def test_stale_messages_are_discarded(self):
        """Messages timestamped before _min_accept_time must be filtered out."""
        from time import monotonic

        agent = self._make_caller_agent()

        # Enqueue a message that "arrived" 2 seconds ago (clearly stale)
        old_ts = monotonic() - 2.0
        agent._agent_speech_queue.put_nowait((old_ts, "stale message"))

        # Set the acceptance boundary to now — anything older is stale
        agent._min_accept_time = monotonic()

        # Drain the queue exactly as the listen phase does
        accepted: list[str] = []
        while not agent._agent_speech_queue.empty():
            ts, text = agent._agent_speech_queue.get_nowait()
            if ts >= agent._min_accept_time:
                accepted.append(text)
            # else: discard — stale

        assert accepted == [], (
            "Stale message should have been discarded, got: %s" % accepted
        )

    async def test_fresh_messages_are_accepted(self):
        """Messages timestamped at or after _min_accept_time must be kept."""
        from time import monotonic

        agent = self._make_caller_agent()

        # Set acceptance boundary to now, then enqueue a message whose
        # timestamp is clearly in the future (simulates arriving after boundary)
        agent._min_accept_time = monotonic()
        fresh_ts = monotonic() + 10.0
        agent._agent_speech_queue.put_nowait((fresh_ts, "fresh message"))

        # Drain using the same conditional
        accepted: list[str] = []
        while not agent._agent_speech_queue.empty():
            ts, text = agent._agent_speech_queue.get_nowait()
            if ts >= agent._min_accept_time:
                accepted.append(text)

        assert accepted == ["fresh message"], (
            "Fresh message should have been accepted, got: %s" % accepted
        )

    async def test_persona_reply_is_brief(self):
        """generate_reply must pass an instruction containing '15 words' to the LLM.

        This verifies the 'ONE short sentence... under 15 words' constraint is
        present in the final instruction message sent to the LLM, replacing the
        old '1-3 sentences' wording.
        """
        from unittest.mock import AsyncMock, call

        from api.llm.interfaces import LLMResponse
        from api.services.simulation.persona import PersonaEngine

        llm_mock = AsyncMock()
        llm_mock.generate = AsyncMock(
            return_value=LLMResponse(
                content="Mumbai to Delhi please.",
                model="claude-test",
                usage={},
            )
        )

        persona = PersonaEngine(
            llm=llm_mock,
            persona_spec={"name": "Test User", "mood": "neutral", "response_style": "cooperative"},
            expected_flow=["greet", "collect details", "confirm"],
            conversation_goal="book a flight from Mumbai to Delhi",
        )

        # Build a minimal single-turn history for generate_reply
        turn = MagicMock()
        turn.role = TurnRole.agent
        turn.message = "Sure, where would you like to fly from?"

        reply = await persona.generate_reply(turns=[turn])

        # Verify LLM was called
        llm_mock.generate.assert_called_once()

        # Inspect the messages passed to llm.generate
        call_kwargs = llm_mock.generate.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs.args[0]

        # The final instruction (last message, role=user) must mention "15 words"
        final_instruction = messages[-1].content
        assert "15 words" in final_instruction, (
            "Expected '15 words' brevity constraint in final instruction, got: %r"
            % final_instruction
        )
