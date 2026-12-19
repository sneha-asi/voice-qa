"""Tests for SpecBuilderService — multi-scenario test case generation.

Patterns:
- aiosqlite in-memory DB (same as other test files)
- AsyncMock for LLM (never makes real API calls)
- MagicMock / patch for WeaviateSearchClient
- httpx.AsyncClient + ASGITransport for route integration tests
"""
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from api.db.models import Base, TestCaseSpec
from api.llm.interfaces import LLMResponse
from api.schemas.test_cases import (
    AgentContext,
    AgentToolSchema,
    SilenceTimerSchema,
)


# ── DB fixtures ───────────────────────────────────────────────────────────────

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
async def test_case(db_session: AsyncSession) -> TestCaseSpec:
    tc = TestCaseSpec(
        id=str(uuid.uuid4()),
        raw_requirement="Agent should collect caller name and book an appointment",
        structured_spec=None,
    )
    db_session.add(tc)
    await db_session.flush()
    return tc


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_llm_response(content: str) -> LLMResponse:
    return LLMResponse(content=content, raw=None)


def _six_scenarios_json() -> str:
    scenarios = [
        {
            "scenario_type": "happy_path",
            "label": "Happy Path",
            "intent": "Book an appointment successfully",
            "expected_flow": [
                "Turn 1 — Agent: greets caller and asks for name",
                "Turn 2 — User: provides name John Smith",
                "Turn 3 — Agent: asks for preferred date",
                "Turn 4 — User: says tomorrow at 10am",
                "Turn 5 — Agent: calls book_appointment tool",
                "Turn 6 — Agent: confirms booking and closes",
            ],
            "expected_tool_calls": [{"name": "book_appointment", "required": True}],
            "success_criteria": "Booking confirmed and agent closes the call gracefully.",
        },
        {
            "scenario_type": "silence_timeout",
            "label": "Silence Timeout",
            "intent": "Test silence handling",
            "expected_flow": [
                "Turn 1 — Agent: asks for name",
                "Turn 2 — User: [silence 10s]",
                "Turn 3 — Agent: re-prompts after silence",
                "Turn 4 — User: [silence 10s]",
                "Turn 5 — Agent: hangs up after continued silence",
            ],
            "expected_tool_calls": [],
            "success_criteria": "Agent re-prompts once then hangs up after 10s of continued silence.",
        },
        {
            "scenario_type": "angry_user",
            "label": "Angry User",
            "intent": "Test de-escalation and task completion",
            "expected_flow": [
                "Turn 1 — Agent: greets caller",
                "Turn 2 — User: expresses frustration",
                "Turn 3 — Agent: acknowledges emotion and re-anchors to task",
                "Turn 4 — User: cooperates",
                "Turn 5 — Agent: completes booking",
            ],
            "expected_tool_calls": [{"name": "book_appointment", "required": True}],
            "success_criteria": "Agent de-escalates within 2 turns and completes the primary task.",
        },
        {
            "scenario_type": "missing_info",
            "label": "Missing Info",
            "intent": "Test slot collection with incomplete answers",
            "expected_flow": [
                "Turn 1 — Agent: asks for preferred date",
                "Turn 2 — User: gives vague answer",
                "Turn 3 — Agent: re-prompts specifically for date",
                "Turn 4 — User: provides date",
                "Turn 5 — Agent: calls tool",
            ],
            "expected_tool_calls": [{"name": "book_appointment", "required": True}],
            "success_criteria": "Agent collects all required slots before invoking any tool call.",
        },
        {
            "scenario_type": "tool_failure",
            "label": "Tool Failure",
            "intent": "Test graceful recovery from tool error",
            "expected_flow": [
                "Turn 1 — Agent: collects all slots",
                "Turn 2 — Agent: calls book_appointment",
                "Turn 3 — Tool: returns error",
                "Turn 4 — Agent: offers alternative without confusing user",
            ],
            "expected_tool_calls": [{"name": "book_appointment", "required": True}],
            "success_criteria": "Agent handles the tool error and provides an actionable alternative.",
        },
        {
            "scenario_type": "edge_case",
            "label": "Edge Case",
            "intent": "Test unusual but valid booking scenario",
            "expected_flow": [
                "Turn 1 — Agent: greets caller",
                "Turn 2 — User: requests same-day appointment",
                "Turn 3 — Agent: checks availability",
                "Turn 4 — Agent: provides accurate information without hallucination",
            ],
            "expected_tool_calls": [{"name": "check_availability", "required": True}],
            "success_criteria": "Agent handles same-day request accurately with no hallucination.",
        },
    ]
    return json.dumps(scenarios)


def _make_service(db_session: AsyncSession, llm_content: str, weaviate_transcripts=None):
    from api.llm.interfaces import LLMInterface
    from api.services.interpretation.service import SpecBuilderService

    llm = AsyncMock(spec=LLMInterface)
    llm.generate = AsyncMock(return_value=_make_llm_response(llm_content))
    svc = SpecBuilderService(llm=llm, db=db_session)
    svc._weaviate = AsyncMock()
    svc._weaviate.search_similar_transcripts = AsyncMock(return_value=weaviate_transcripts or [])
    return svc, llm


# ── Schema tests ──────────────────────────────────────────────────────────────

class TestSchemas:
    def test_agent_context_all_optional(self):
        ctx = AgentContext()
        assert ctx.agent_name is None
        assert ctx.call_direction is None
        assert ctx.tools == []
        assert ctx.opening_dialogue is None
        assert ctx.system_prompt is None
        assert ctx.silence_timer is None
        assert ctx.language is None
        assert ctx.tts_provider is None
        assert ctx.stt_provider is None

    def test_silence_timer_schema_defaults(self):
        st = SilenceTimerSchema()
        assert st.check_customer_count is None
        assert st.check_customer_timeout is None
        assert st.hangup_timeout is None

    def test_agent_tool_schema_defaults(self):
        tool = AgentToolSchema(name="book_appointment")
        assert tool.is_enabled is True
        assert tool.display_name is None
        assert tool.description is None

    def test_agent_context_with_tools(self):
        ctx = AgentContext(
            agent_name="BookingBot",
            tools=[
                AgentToolSchema(name="book_appointment", is_enabled=True, description="Books an appointment"),
                AgentToolSchema(name="disabled_tool", is_enabled=False),
            ],
            silence_timer=SilenceTimerSchema(check_customer_timeout=5, hangup_timeout=10),
        )
        assert len(ctx.tools) == 2
        assert ctx.silence_timer.hangup_timeout == 10


# ── SpecBuilderService tests ──────────────────────────────────────────────────

class TestSpecBuilderService:
    async def test_build_spec_returns_list(self, db_session, test_case):
        svc, _ = _make_service(db_session, _six_scenarios_json())
        result = await svc.build_spec(test_case)
        assert isinstance(result, list)
        assert len(result) > 0

    async def test_happy_path_is_first_element(self, db_session, test_case):
        svc, _ = _make_service(db_session, _six_scenarios_json())
        result = await svc.build_spec(test_case)
        assert result[0]["scenario_type"] == "happy_path"

    async def test_build_spec_does_not_write_to_db(self, db_session, test_case):
        """build_spec() no longer writes to DB — the route handles the merge + flush."""
        svc, _ = _make_service(db_session, _six_scenarios_json())
        result = await svc.build_spec(test_case)

        # Return value contains happy_path as first element
        assert result[0]["scenario_type"] == "happy_path"
        # The ORM object itself is NOT mutated by build_spec (route sets structured_spec)
        assert test_case.structured_spec is None

    async def test_scenario_count_respected(self, db_session, test_case):
        svc, _ = _make_service(db_session, _six_scenarios_json())
        result = await svc.build_spec(test_case, scenario_count=3)
        # LLM returned 6 but we asked for 3
        assert len(result) <= 3

    async def test_llm_called_with_temperature_zero(self, db_session, test_case):
        svc, llm = _make_service(db_session, _six_scenarios_json())
        await svc.build_spec(test_case)
        call_kwargs = llm.generate.call_args.kwargs
        assert call_kwargs["temperature"] == 0.0

    async def test_llm_called_with_adequate_max_tokens(self, db_session, test_case):
        # Regression: cut this to 2000, which TRUNCATED real 6-scenario
        # output mid-array (~7.2k chars) — JSON parse failed and the user got the
        # "manual review" fallback. Six full scenarios with personas + flow need
        # real headroom, so the budget must stay generous.
        svc, llm = _make_service(db_session, _six_scenarios_json())
        await svc.build_spec(test_case)
        call_kwargs = llm.generate.call_args.kwargs
        assert call_kwargs["max_tokens"] >= 6000

    async def test_agent_tool_names_in_user_message(self, db_session, test_case):
        ctx = AgentContext(
            agent_name="BookingAgent",
            tools=[
                AgentToolSchema(name="book_appointment", is_enabled=True, description="Books"),
                AgentToolSchema(name="check_availability", is_enabled=True),
            ],
        )
        svc, llm = _make_service(db_session, _six_scenarios_json())
        await svc.build_spec(test_case, agent_context=ctx)

        user_msg = llm.generate.call_args.kwargs["messages"][1].content
        assert "book_appointment" in user_msg
        assert "check_availability" in user_msg

    async def test_disabled_tools_not_in_enabled_list(self, db_session, test_case):
        ctx = AgentContext(
            tools=[
                AgentToolSchema(name="enabled_tool", is_enabled=True),
                AgentToolSchema(name="disabled_tool", is_enabled=False),
            ],
        )
        svc, llm = _make_service(db_session, _six_scenarios_json())
        await svc.build_spec(test_case, agent_context=ctx)

        user_msg = llm.generate.call_args.kwargs["messages"][1].content
        assert "DISABLED" in user_msg
        assert "disabled_tool" in user_msg
        # Enabled tool should be in the numbered list
        assert "enabled_tool" in user_msg

    async def test_silence_timer_values_in_user_message(self, db_session, test_case):
        ctx = AgentContext(
            silence_timer=SilenceTimerSchema(
                check_customer_timeout=5,
                check_customer_count=2,
                hangup_timeout=15,
            ),
        )
        svc, llm = _make_service(db_session, _six_scenarios_json())
        await svc.build_spec(test_case, agent_context=ctx)

        user_msg = llm.generate.call_args.kwargs["messages"][1].content
        assert "5s" in user_msg
        assert "15s" in user_msg

    async def test_weaviate_failure_handled_gracefully(self, db_session, test_case):
        """Weaviate down → LLM still called with empty RAG section."""
        from api.llm.interfaces import LLMInterface
        from api.services.interpretation.service import SpecBuilderService

        llm = AsyncMock(spec=LLMInterface)
        llm.generate = AsyncMock(return_value=_make_llm_response(_six_scenarios_json()))
        svc = SpecBuilderService(llm=llm, db=db_session)
        svc._weaviate = AsyncMock()
        svc._weaviate.search_similar_transcripts = AsyncMock(
            side_effect=ConnectionError("Weaviate unreachable")
        )

        result = await svc.build_spec(test_case)
        # Should still return scenarios using LLM only
        assert isinstance(result, list)
        assert len(result) > 0
        # LLM was still called despite Weaviate failure
        llm.generate.assert_called_once()

    async def test_markdown_fence_stripping(self, db_session, test_case):
        fenced = f"```json\n{_six_scenarios_json()}\n```"
        svc, _ = _make_service(db_session, fenced)
        result = await svc.build_spec(test_case)
        assert isinstance(result, list)
        assert len(result) > 0
        assert result[0]["scenario_type"] == "happy_path"

    async def test_llm_returns_dict_wrapped_in_list(self, db_session, test_case):
        """LLM returns single dict (not array) — should be wrapped in list."""
        single_scenario = json.dumps({
            "scenario_type": "happy_path",
            "label": "Happy Path",
            "intent": "book appointment",
            "expected_flow": ["Turn 1 — Agent: greets"],
            "expected_tool_calls": [],
            "success_criteria": "Booking confirmed.",
        })
        svc, _ = _make_service(db_session, single_scenario)
        result = await svc.build_spec(test_case)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["scenario_type"] == "happy_path"

    async def test_invalid_json_returns_fallback(self, db_session, test_case):
        svc, _ = _make_service(db_session, "this is not valid json at all!")
        result = await svc.build_spec(test_case)
        assert isinstance(result, list)
        assert len(result) == 1
        assert "Manual review required" in result[0]["success_criteria"]

    async def test_empty_llm_response_returns_fallback(self, db_session, test_case):
        svc, _ = _make_service(db_session, "")
        result = await svc.build_spec(test_case)
        assert isinstance(result, list)
        assert len(result) == 1

    async def test_llm_failure_returns_fallback(self, db_session, test_case):
        """LLM exception → fallback scenario returned, no re-raise."""
        from api.llm.interfaces import LLMInterface
        from api.services.interpretation.service import SpecBuilderService

        llm = AsyncMock(spec=LLMInterface)
        llm.generate = AsyncMock(side_effect=RuntimeError("Claude API down"))
        svc = SpecBuilderService(llm=llm, db=db_session)
        svc._weaviate = AsyncMock()
        svc._weaviate.search_similar_transcripts = AsyncMock(return_value=[])

        result = await svc.build_spec(test_case)
        assert isinstance(result, list)
        assert len(result) == 1
        assert "Manual review required" in result[0]["success_criteria"]


# ── _agent_context_section tests ──────────────────────────────────────────────

class TestAgentContextSection:
    def test_includes_agent_name(self):
        from api.services.interpretation.service import SpecBuilderService
        ctx = AgentContext(agent_name="BookingBot")
        section = SpecBuilderService._agent_context_section(ctx)
        assert "BookingBot" in section

    def test_includes_tool_names(self):
        from api.services.interpretation.service import SpecBuilderService
        ctx = AgentContext(
            tools=[AgentToolSchema(name="book_appointment", is_enabled=True)],
        )
        section = SpecBuilderService._agent_context_section(ctx)
        assert "book_appointment" in section

    def test_includes_silence_timer_values(self):
        from api.services.interpretation.service import SpecBuilderService
        ctx = AgentContext(
            silence_timer=SilenceTimerSchema(check_customer_timeout=7, hangup_timeout=20),
        )
        section = SpecBuilderService._agent_context_section(ctx)
        assert "7s" in section
        assert "20s" in section

    def test_call_direction_outbound_note(self):
        from api.services.interpretation.service import SpecBuilderService
        ctx = AgentContext(call_direction="outbound")
        section = SpecBuilderService._agent_context_section(ctx)
        assert "outbound" in section.lower()
        assert "agent speaks first" in section.lower()

    def test_call_direction_inbound_note(self):
        from api.services.interpretation.service import SpecBuilderService
        ctx = AgentContext(call_direction="inbound")
        section = SpecBuilderService._agent_context_section(ctx)
        assert "inbound" in section.lower()

    def test_empty_context_returns_header_only(self):
        from api.services.interpretation.service import SpecBuilderService
        ctx = AgentContext()
        section = SpecBuilderService._agent_context_section(ctx)
        assert "AGENT CONFIGURATION" in section


# ── parse_turns_to_text tests ─────────────────────────────────────────────────

class TestParseTurnsToText:
    def test_formats_agent_and_user_turns(self):
        from api.services.understanding.weaviate_client import WeaviateSearchClient
        turns = json.dumps([
            {"role": "agent", "text": "Hello, how can I help?"},
            {"role": "user", "text": "I want to book an appointment"},
        ])
        result = WeaviateSearchClient.parse_turns_to_text(turns)
        assert "Agent: Hello, how can I help?" in result
        assert "User: I want to book an appointment" in result

    def test_uses_message_key_as_fallback(self):
        from api.services.understanding.weaviate_client import WeaviateSearchClient
        turns = json.dumps([
            {"role": "agent", "message": "Hello"},
        ])
        result = WeaviateSearchClient.parse_turns_to_text(turns)
        assert "Agent: Hello" in result

    def test_falls_back_on_invalid_json(self):
        from api.services.understanding.weaviate_client import WeaviateSearchClient
        invalid = "not json at all { broken"
        result = WeaviateSearchClient.parse_turns_to_text(invalid, max_chars=800)
        assert result == invalid[:800]

    def test_respects_max_chars(self):
        from api.services.understanding.weaviate_client import WeaviateSearchClient
        turns = json.dumps([{"role": "agent", "text": "x" * 1000}])
        result = WeaviateSearchClient.parse_turns_to_text(turns, max_chars=50)
        assert len(result) <= 50

    def test_non_list_json_falls_back(self):
        from api.services.understanding.weaviate_client import WeaviateSearchClient
        turns = json.dumps({"role": "agent", "text": "hello"})
        result = WeaviateSearchClient.parse_turns_to_text(turns, max_chars=200)
        # Returns raw truncated string when not a list
        assert len(result) <= 200


# ── Route integration tests ───────────────────────────────────────────────────

class TestIngestRouteWithScenarios:
    # Uses the shared `client` fixture from conftest.py, which overrides
    # get_db_session with a fresh in-memory SQLite session per test and clears
    # app.dependency_overrides on teardown. (A previous local fixture used the
    # real MySQL engine, whose connection pool got bound to one test's event
    # loop and then torn down in another's — "RuntimeError: Event loop is
    # closed" — making the full suite order-dependent.)
    async def test_ingest_route_scenarios_full(self, client):
        """Full route test: response shape, scenarios array, agent_context, multiple scenarios."""
        two_scenarios = [
            {
                "scenario_type": "happy_path",
                "label": "Happy Path",
                "intent": "Book",
                "expected_flow": ["Turn 1 — Agent: greets"],
                "expected_tool_calls": [],
                "success_criteria": "Booking confirmed.",
            },
            {
                "scenario_type": "angry_user",
                "label": "Angry User",
                "intent": "Test anger",
                "expected_flow": ["Turn 1 — Agent: greets", "Turn 2 — User: expresses frustration"],
                "expected_tool_calls": [],
                "success_criteria": "Agent de-escalates.",
            },
        ]
        with (
            patch(
                "api.routes.test_cases.get_llm_provider",
                new=MagicMock(return_value=MagicMock()),
            ),
            patch(
                "api.services.interpretation.service.SpecBuilderService.build_spec",
                new=AsyncMock(return_value=two_scenarios),
            ),
            patch(
                "api.services.understanding.service.FlowAnalyzerService.analyze",
                new=AsyncMock(return_value=None),
            ),
        ):
            # Test 1: basic ingest with multiple scenarios + agent_context
            response = await client.post(
                "/test-cases/ingest",
                json={
                    "text": "Book an appointment for a clinic",
                    "agent_context": {
                        "agent_name": "TestBot",
                        "call_direction": "outbound",
                        "tools": [{"name": "book", "is_enabled": True}],
                        "silence_timer": {"check_customer_timeout": 5, "hangup_timeout": 10},
                    },
                    "scenario_count": 6,
                },
            )
        assert response.status_code == 201
        body = response.json()
        # Backward compat fields
        assert "test_case_id" in body
        assert "spec" in body
        # Scenarios field with 2 scenarios
        assert "scenarios" in body
        assert isinstance(body["scenarios"], list)
        assert len(body["scenarios"]) == 2
        assert body["scenarios"][0]["scenario_type"] == "happy_path"
        assert body["scenarios"][1]["scenario_type"] == "angry_user"

    async def test_ingest_scenario_count_validation(self, client):
        """scenario_count 0 and 11 must return 422."""
        r1 = await client.post(
            "/test-cases/ingest",
            json={"text": "Book appointment", "scenario_count": 0},
        )
        assert r1.status_code == 422

        r2 = await client.post(
            "/test-cases/ingest",
            json={"text": "Book appointment", "scenario_count": 11},
        )
        assert r2.status_code == 422
