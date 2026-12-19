"""Tests for LiveKitAdapter.dispatch_agent — input variable forwarding.

Verifies that custom_dynamic_variables_config in the dispatch metadata
matches the input_variables dict provided by the caller.

Covers:
  - Variables forwarded correctly when provided
  - Empty dict when input_variables is None (default)
  - Empty dict when input_variables is explicitly {}
  - SimulationRunRequest schema accepts input_variables
  - start_run threads input_variables through to _execute_run
  - POST /simulation/run route passes input_variables to the service
"""
from __future__ import annotations

import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from api.db.models import Base, TestCaseSpec
from api.services.agent_client.livekit_adapter import LiveKitAdapter


# ── DB fixtures (same pattern as test_simulation.py) ──────────────────────────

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
    tc = TestCaseSpec(id=str(uuid.uuid4()), raw_requirement="Interview candidate test")
    db_session.add(tc)
    await db_session.flush()
    return tc.id


class TestDispatchAgentInputVariables:
    """dispatch_agent correctly populates custom_dynamic_variables_config."""

    async def _make_adapter(self) -> tuple[LiveKitAdapter, MagicMock]:
        """Return a LiveKitAdapter with a mocked LiveKit client."""
        adapter = LiveKitAdapter.__new__(LiveKitAdapter)
        mock_lk = MagicMock()
        mock_lk.agent_dispatch = MagicMock()
        mock_lk.agent_dispatch.create_dispatch = AsyncMock()
        adapter._lk = mock_lk  # type: ignore[attr-defined]
        return adapter, mock_lk

    async def test_dispatch_agent_forwards_input_variables(self) -> None:
        """Provided input_variables are serialized into custom_dynamic_variables_config."""
        adapter, mock_lk = await self._make_adapter()
        variables = {
            "candidate_name": "John Smith",
            "job_title": "Senior Engineer",
            "company_name": "ACME Corp",
        }

        with patch.dict("os.environ", {"LIVEKIT_AGENT_NAME": "voice-agent"}):
            await adapter.dispatch_agent(
                room_name="test-room-001",
                provider_agent_id="agent-abc",
                input_variables=variables,
            )

        call_args = mock_lk.agent_dispatch.create_dispatch.call_args
        assert call_args is not None, "create_dispatch was not called"
        request = call_args.args[0]
        metadata = json.loads(request.metadata)

        assert metadata["custom_dynamic_variables_config"] == variables

    async def test_dispatch_agent_empty_variables_by_default(self) -> None:
        """custom_dynamic_variables_config is {} when input_variables is not provided."""
        adapter, mock_lk = await self._make_adapter()

        with patch.dict("os.environ", {"LIVEKIT_AGENT_NAME": "voice-agent"}):
            await adapter.dispatch_agent(
                room_name="test-room-002",
                provider_agent_id="agent-456",
            )

        call_args = mock_lk.agent_dispatch.create_dispatch.call_args
        request = call_args.args[0]
        metadata = json.loads(request.metadata)

        assert metadata["custom_dynamic_variables_config"] == {}

    async def test_dispatch_agent_explicit_empty_dict(self) -> None:
        """custom_dynamic_variables_config is {} when input_variables={} is passed."""
        adapter, mock_lk = await self._make_adapter()

        with patch.dict("os.environ", {"LIVEKIT_AGENT_NAME": "voice-agent"}):
            await adapter.dispatch_agent(
                room_name="test-room-003",
                provider_agent_id="agent-456",
                input_variables={},
            )

        call_args = mock_lk.agent_dispatch.create_dispatch.call_args
        request = call_args.args[0]
        metadata = json.loads(request.metadata)

        assert metadata["custom_dynamic_variables_config"] == {}

    async def test_dispatch_agent_metadata_contains_required_fields(self) -> None:
        """Dispatch metadata always includes direction, agent_id, call_type."""
        adapter, mock_lk = await self._make_adapter()

        with patch.dict("os.environ", {"LIVEKIT_AGENT_NAME": "voice-agent"}):
            await adapter.dispatch_agent(
                room_name="test-room-004",
                provider_agent_id="agent-abc",
                direction="inbound",
                call_id="call-123",
                user_id="user-456",
                workspace_id="ws-789",
                input_variables={"candidate_name": "Jane Doe"},
            )

        call_args = mock_lk.agent_dispatch.create_dispatch.call_args
        request = call_args.args[0]
        metadata = json.loads(request.metadata)

        assert metadata["direction"] == "inbound"
        assert metadata["agent_id"] == "agent-abc"
        assert metadata["call_type"] == "web"
        assert metadata["call_id"] == "call-123"
        assert metadata["user_id"] == "user-456"
        assert metadata["workspace_id"] == "ws-789"
        assert metadata["custom_dynamic_variables_config"] == {"candidate_name": "Jane Doe"}


# ── Schema tests ──────────────────────────────────────────────────────────────

class TestSimulationRunRequestInputVariables:
    """SimulationRunRequest Pydantic schema accepts input_variables field."""

    def test_input_variables_defaults_to_empty_dict(self) -> None:
        from api.schemas.simulation import AgentConfig, SimulationRunRequest
        req = SimulationRunRequest(
            test_case_id="tc-001",
            agent_config=AgentConfig(type="livekit"),
        )
        assert req.input_variables == {}

    def test_input_variables_accepts_dict(self) -> None:
        from api.schemas.simulation import AgentConfig, SimulationRunRequest
        variables = {"candidate_name": "John Smith", "job_title": "Senior Engineer"}
        req = SimulationRunRequest(
            test_case_id="tc-001",
            agent_config=AgentConfig(type="livekit"),
            input_variables=variables,
        )
        assert req.input_variables == variables

    def test_input_variables_serializes_to_json(self) -> None:
        from api.schemas.simulation import AgentConfig, SimulationRunRequest
        variables = {"company_name": "ACME Corp"}
        req = SimulationRunRequest(
            test_case_id="tc-001",
            agent_config=AgentConfig(type="livekit"),
            input_variables=variables,
        )
        data = req.model_dump()
        assert data["input_variables"] == {"company_name": "ACME Corp"}


# ── Service threading test ────────────────────────────────────────────────────

class TestStartRunThreadsInputVariables:
    """start_run passes input_variables all the way to _execute_run."""

    async def test_start_run_passes_input_variables_to_execute_run(
        self, db_session, test_case_id
    ) -> None:
        import asyncio
        from api.schemas.simulation import AgentConfig, VoiceConfig
        from api.services.simulation.service import ConversationRunnerService

        captured_args: dict = {}

        async def mock_execute_run(self_inner, run_id, tc_id, agent_cfg, voice_cfg, input_vars=None):
            captured_args["input_variables"] = input_vars

        with patch(
            "api.services.simulation.service.ConversationRunnerService._execute_run",
            new=mock_execute_run,
        ):
            svc = ConversationRunnerService(db_session)
            variables = {"candidate_name": "Jane Doe", "job_title": "PM"}
            await svc.start_run(
                test_case_id=test_case_id,
                agent_config=AgentConfig(type="livekit"),
                voice_config=VoiceConfig(),
                input_variables=variables,
            )
            # start_run uses create_task — give the event loop a tick to execute it
            await asyncio.sleep(0.05)

        assert captured_args["input_variables"] == variables

    async def test_start_run_defaults_input_variables_to_empty_dict(
        self, db_session, test_case_id
    ) -> None:
        import asyncio
        from api.schemas.simulation import AgentConfig, VoiceConfig
        from api.services.simulation.service import ConversationRunnerService

        captured_args: dict = {}

        async def mock_execute_run(self_inner, run_id, tc_id, agent_cfg, voice_cfg, input_vars=None):
            captured_args["input_variables"] = input_vars

        with patch(
            "api.services.simulation.service.ConversationRunnerService._execute_run",
            new=mock_execute_run,
        ):
            svc = ConversationRunnerService(db_session)
            await svc.start_run(
                test_case_id=test_case_id,
                agent_config=AgentConfig(type="http", endpoint="http://x/chat"),
                voice_config=VoiceConfig(),
                # input_variables not passed — should default to {}
            )
            await asyncio.sleep(0.05)

        assert captured_args["input_variables"] == {}


# ── Route integration test ────────────────────────────────────────────────────

class TestSimulationRouteInputVariables:
    """POST /simulation/run passes input_variables from request body to service."""

    async def test_route_passes_input_variables(self, db_session, test_case_id) -> None:
        """Verify the route handler extracts input_variables from the request and forwards it."""
        from httpx import ASGITransport, AsyncClient
        from api.db.session import get_db_session
        from api.main import app

        captured_kwargs: dict = {}

        async def mock_start_run(self_inner, **kwargs):
            captured_kwargs.update(kwargs)
            return str(uuid.uuid4())

        async def override_db():
            yield db_session

        # Override DB dependency so the route uses our in-memory SQLite session
        app.dependency_overrides[get_db_session] = override_db
        try:
            with patch(
                "api.services.simulation.service.ConversationRunnerService.start_run",
                new=mock_start_run,
            ):
                transport = ASGITransport(app=app)
                async with AsyncClient(transport=transport, base_url="http://test") as client:
                    resp = await client.post(
                        "/simulation/run",
                        json={
                            "test_case_id": test_case_id,
                            "agent_config": {"type": "livekit", "provider_agent_id": "agent-001"},
                            "input_variables": {"candidate_name": "John", "role": "SDE"},
                        },
                    )
        finally:
            app.dependency_overrides.pop(get_db_session, None)

        assert resp.status_code == 201
        assert captured_kwargs.get("input_variables") == {"candidate_name": "John", "role": "SDE"}
