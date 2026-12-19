"""Tests for Flow Analyzer — WeaviateSearchClient and FlowAnalyzerService.

Patterns:
- aiosqlite in-memory DB (same as test_simulation.py / test_tracing.py)
- AsyncMock for LLM (same as test_llm.py)
- MagicMock / patch for WeaviateSearchClient
- httpx.AsyncClient + ASGITransport for route integration tests

NOTE: FlowAnalyzerService.analyze() no longer writes to DB (latency refactor).
      It takes a TestCaseSpec object (not an ID) and returns dict | None.
      The route is responsible for merging scenario and flow results and doing the DB flush.
"""
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from api.db.models import Base, TestCaseSpec
from api.llm.interfaces import LLMResponse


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
        raw_requirement="Agent should collect caller name and callback number",
        structured_spec={
            "intent": "collect_info",
            "expected_flow": ["greet", "collect name"],
            "expected_tool_calls": [],
            "success_criteria": "Name and number collected",
        },
    )
    db_session.add(tc)
    await db_session.flush()
    return tc


# ── Helpers ───────────────────────────────────────────────────────────────────

def _valid_flow_graph_json() -> str:
    return json.dumps({
        "nodes": [
            {"id": "node_1", "description": "Agent greets the caller", "required": True},
            {"id": "node_2", "description": "Agent asks for caller name", "required": True},
            {"id": "node_3", "description": "Agent asks for callback number", "required": True},
            {"id": "node_4", "description": "Agent confirms details and closes", "required": True},
        ],
        "edges": [
            {"from_id": "node_1", "to_id": "node_2", "condition": None},
            {"from_id": "node_2", "to_id": "node_3", "condition": None},
            {"from_id": "node_3", "to_id": "node_4", "condition": None},
        ],
    })


def _make_llm_response(content: str) -> LLMResponse:
    return LLMResponse(content=content, raw=None)


# ── WeaviateSearchClient tests ────────────────────────────────────────────────

class TestWeaviateSearchClient:
    def test_importable(self):
        from api.services.understanding.weaviate_client import WeaviateSearchClient
        assert WeaviateSearchClient is not None

    def test_transcript_result_importable(self):
        from api.services.understanding.weaviate_client import TranscriptResult
        assert TranscriptResult is not None

    async def test_search_returns_transcript_result_list(self):
        from api.services.understanding.weaviate_client import TranscriptResult, WeaviateSearchClient
        mock_results = [TranscriptResult(conversation_id="conv-123", turns='[{"role":"agent","text":"Hello"}]', content="Hello", score=0.87)]
        client = WeaviateSearchClient()
        with patch.object(client, "_search_sync", return_value=mock_results):
            results = await client.search_similar_transcripts("collect name", limit=5)
        assert len(results) == 1
        assert results[0].conversation_id == "conv-123"
        assert results[0].score == 0.87

    async def test_search_returns_empty_list_when_weaviate_unavailable(self):
        from api.services.understanding.weaviate_client import WeaviateSearchClient
        client = WeaviateSearchClient()
        with patch.object(client, "_search_sync", side_effect=ConnectionError("unreachable")):
            results = await client.search_similar_transcripts("any query", limit=5)
        assert results == []

    async def test_search_passes_query_and_limit(self):
        from api.services.understanding.weaviate_client import WeaviateSearchClient
        client = WeaviateSearchClient()
        with patch.object(client, "_search_sync", return_value=[]) as mock:
            await client.search_similar_transcripts("test query", limit=3)
        mock.assert_called_once_with("test query", 3)

    async def test_search_handles_zero_score(self):
        from api.services.understanding.weaviate_client import TranscriptResult, WeaviateSearchClient
        mock_results = [TranscriptResult(conversation_id="c1", turns="[]", content="hi", score=0.0)]
        client = WeaviateSearchClient()
        with patch.object(client, "_search_sync", return_value=mock_results):
            results = await client.search_similar_transcripts("hi", limit=1)
        assert results[0].score == 0.0


# ── FlowAnalyzerService tests ─────────────────────────────────────────────────

class TestFlowAnalyzerService:
    def _make_service(self, db_session: AsyncSession, llm_content: str):
        from api.llm.interfaces import LLMInterface
        from api.services.understanding.service import FlowAnalyzerService

        llm = AsyncMock(spec=LLMInterface)
        llm.generate = AsyncMock(return_value=_make_llm_response(llm_content))
        svc = FlowAnalyzerService(llm=llm, db=db_session)
        # Patch the weaviate client on the instance so no real network call is made
        svc._weaviate = AsyncMock()
        svc._weaviate.search_similar_transcripts = AsyncMock(return_value=[])
        return svc

    async def test_analyze_returns_flow_graph_dict(self, db_session, test_case):
        """analyze() returns a dict with nodes and edges — no DB write."""
        svc = self._make_service(db_session, _valid_flow_graph_json())
        result = await svc.analyze(test_case)

        assert isinstance(result, dict)
        assert "nodes" in result
        assert "edges" in result
        assert len(result["nodes"]) == 4

    async def test_analyze_does_not_write_to_db(self, db_session, test_case):
        """analyze() must NOT write to DB — route handles merge + flush."""
        original_spec = dict(test_case.structured_spec)
        svc = self._make_service(db_session, _valid_flow_graph_json())
        await svc.analyze(test_case)

        # DB row must be unchanged — no flush from analyze()
        refreshed = (await db_session.execute(
            select(TestCaseSpec).where(TestCaseSpec.id == test_case.id)
        )).scalar_one()
        assert refreshed.structured_spec == original_spec
        assert "flow_graph" not in refreshed.structured_spec

    async def test_analyze_return_value_contains_flow_graph_keys(self, db_session, test_case):
        """Return value has nodes and edges — route uses this to merge into structured_spec."""
        svc = self._make_service(db_session, _valid_flow_graph_json())
        result = await svc.analyze(test_case)
        assert result is not None
        assert "nodes" in result
        assert "edges" in result
        assert result["nodes"][0]["id"] == "node_1"

    async def test_analyze_returns_none_on_invalid_json(self, db_session, test_case):
        svc = self._make_service(db_session, "this is not json at all")
        result = await svc.analyze(test_case)
        assert result is None

    async def test_analyze_returns_none_on_structurally_invalid_json(self, db_session, test_case):
        """JSON parses but fails FlowGraph Pydantic validation."""
        bad = json.dumps({"nodes": "not_a_list", "edges": []})
        svc = self._make_service(db_session, bad)
        result = await svc.analyze(test_case)
        assert result is None

    async def test_analyze_works_with_zero_weaviate_results(self, db_session, test_case):
        """FlowAnalyzer must still produce a flow graph using LLM-only when Weaviate returns nothing."""
        svc = self._make_service(db_session, _valid_flow_graph_json())
        svc._weaviate.search_similar_transcripts = AsyncMock(return_value=[])
        result = await svc.analyze(test_case)
        assert result is not None
        assert "nodes" in result

    async def test_analyze_skips_weaviate_when_transcripts_provided(self, db_session, test_case):
        """If transcripts are pre-fetched (from route), Weaviate search is skipped."""
        svc = self._make_service(db_session, _valid_flow_graph_json())
        result = await svc.analyze(test_case, transcripts=[])
        # Weaviate should NOT be called since transcripts=[] was passed
        svc._weaviate.search_similar_transcripts.assert_not_called()
        assert result is not None

    async def test_analyze_uses_only_top_3_transcripts_in_prompt(self, db_session, test_case):
        """Prompt must include at most 3 transcript examples, even if 5 are returned.
        Transcript excerpts should be formatted as readable 'Agent:' / 'User:' lines,
        not raw JSON (WeaviateSearchClient.parse_turns_to_text is applied).
        """
        from api.services.understanding.weaviate_client import TranscriptResult
        from api.llm.interfaces import LLMInterface
        from api.services.understanding.service import FlowAnalyzerService
        import json as _json

        # Each transcript has valid JSON turns — parse_turns_to_text will format them
        transcripts = [
            TranscriptResult(
                conversation_id=f"c{i}",
                turns=_json.dumps([
                    {"role": "agent", "text": f"Hello from conv {i}"},
                    {"role": "user", "text": f"User reply {i}"},
                ]),
                content=f"content{i}",
                score=float(i),
            )
            for i in range(5)
        ]

        llm = AsyncMock(spec=LLMInterface)
        llm.generate = AsyncMock(return_value=_make_llm_response(_valid_flow_graph_json()))
        svc = FlowAnalyzerService(llm=llm, db=db_session)
        svc._weaviate = AsyncMock()
        svc._weaviate.search_similar_transcripts = AsyncMock(return_value=transcripts)

        await svc.analyze(test_case)

        user_msg = llm.generate.call_args.kwargs["messages"][1].content
        assert "--- Example 1 ---" in user_msg
        assert "--- Example 2 ---" in user_msg
        assert "--- Example 3 ---" in user_msg
        assert "--- Example 4 ---" not in user_msg
        assert "--- Example 5 ---" not in user_msg

        # Transcript content should be formatted as readable lines, not raw JSON
        assert "Agent:" in user_msg or "User:" in user_msg

    async def test_analyze_with_none_structured_spec_still_returns_flow_graph(self, db_session):
        """When test_case.structured_spec is None, FlowAnalyzer still returns flow_graph dict."""
        tc = TestCaseSpec(
            id=str(uuid.uuid4()),
            raw_requirement="Test with null structured_spec",
            structured_spec=None,
        )
        db_session.add(tc)
        await db_session.flush()

        svc = self._make_service(db_session, _valid_flow_graph_json())
        result = await svc.analyze(tc)
        # analyze() returns the flow_graph regardless of existing structured_spec
        assert result is not None
        assert "nodes" in result
        # DB is NOT written by analyze() — structured_spec stays None
        refreshed = (await db_session.execute(
            select(TestCaseSpec).where(TestCaseSpec.id == tc.id)
        )).scalar_one()
        assert refreshed.structured_spec is None

    async def test_analyze_passes_temperature_zero_to_llm(self, db_session, test_case):
        """temperature must be 0 on all evaluator/judge calls."""
        from api.llm.interfaces import LLMInterface
        from api.services.understanding.service import FlowAnalyzerService

        llm = AsyncMock(spec=LLMInterface)
        llm.generate = AsyncMock(return_value=_make_llm_response(_valid_flow_graph_json()))
        svc = FlowAnalyzerService(llm=llm, db=db_session)
        svc._weaviate = AsyncMock()
        svc._weaviate.search_similar_transcripts = AsyncMock(return_value=[])

        await svc.analyze(test_case)

        call_kwargs = llm.generate.call_args.kwargs
        assert call_kwargs["temperature"] == 0.0

    async def test_analyze_strips_markdown_fences_from_llm_response(self, db_session, test_case):
        """LLM sometimes wraps JSON in ```json ... ``` — must be handled."""
        fenced = f"```json\n{_valid_flow_graph_json()}\n```"
        svc = self._make_service(db_session, fenced)
        result = await svc.analyze(test_case)
        assert result is not None
        assert "nodes" in result


# ── Route integration: FlowAnalyzer failure must not break ingest ──────────────────────

class TestIngestRouteWithF3:
    # Uses the shared `client` fixture from conftest.py (in-memory SQLite +
    # get_db_session override + dependency_overrides cleanup). The old local
    # fixture used the real MySQL engine, whose connection pool got bound to one
    # test's event loop and then torn down in another's, leaking
    # "RuntimeError: Event loop is closed" into whichever route test ran next.
    async def test_ingest_succeeds_even_when_flow_analyzer_raises(self, client):
        """FlowAnalyzer failure (any exception) must not break the 201 response."""
        with (
            patch(
                "api.routes.test_cases.get_llm_provider",
                new=MagicMock(return_value=MagicMock()),
            ),
            patch(
                "api.services.interpretation.service.SpecBuilderService.build_spec",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "api.services.understanding.service.FlowAnalyzerService.analyze",
                new=AsyncMock(side_effect=RuntimeError("Weaviate exploded")),
            ),
        ):
            response = await client.post(
                "/test-cases/ingest",
                json={"text": "Agent should greet the caller and collect their name"},
            )

        assert response.status_code == 201
        body = response.json()
        assert "test_case_id" in body
