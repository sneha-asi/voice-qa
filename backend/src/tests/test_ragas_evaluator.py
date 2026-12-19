"""Tests for RagasEvaluator."""
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from api.llm.interfaces import LLMInterface


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_llm() -> AsyncMock:
    return AsyncMock(spec=LLMInterface)


def _tool_call_dict(name: str, output=None) -> dict:
    return {"tool_name": name, "arguments": {}, "output": output}


def _tool_call_obj(name: str, output=None):
    obj = MagicMock()
    obj.tool_name = name
    obj.output = output
    return obj


def _transcript_dicts(pairs: list[tuple[str, str]]) -> list[dict]:
    """Build a transcript from (user_msg, agent_msg) pairs."""
    turns = []
    for user_msg, agent_msg in pairs:
        turns.append({"role": "user", "message": user_msg})
        turns.append({"role": "agent", "message": agent_msg})
    return turns


def _build_ragas_mock():
    """Build minimal stubs for ragas + datasets packages."""
    ragas_mod = types.ModuleType("ragas")
    metrics_mod = types.ModuleType("ragas.metrics")
    datasets_mod = types.ModuleType("datasets")

    # Fake metric objects
    metrics_mod.faithfulness = MagicMock()
    metrics_mod.answer_relevancy = MagicMock()
    metrics_mod.context_precision = MagicMock()

    # Fake Dataset
    class _Dataset:
        def __init__(self, data):
            self._data = data

        @staticmethod
        def from_dict(data):
            return _Dataset(data)

    datasets_mod.Dataset = _Dataset

    # Fake ragas_evaluate — returns dict of scores
    def _fake_evaluate(dataset, metrics, raise_exceptions=False):
        return {
            "faithfulness": 0.88,
            "answer_relevancy": 0.82,
            "context_precision": 0.79,
        }

    ragas_mod.evaluate = _fake_evaluate
    ragas_mod.metrics = metrics_mod

    return ragas_mod, metrics_mod, datasets_mod


# ---------------------------------------------------------------------------
# Tests for module-level helper _extract_context_from_output
# ---------------------------------------------------------------------------

class TestExtractContextFromOutput:

    def test_extract_context_from_string(self):
        from api.services.evaluation.ragas_evaluator import _extract_context_from_output

        ctx = _extract_context_from_output("This is a long enough context string")
        assert ctx == "This is a long enough context string"

    def test_short_string_returns_none(self):
        from api.services.evaluation.ragas_evaluator import _extract_context_from_output

        # Strings with <= 10 chars return None
        assert _extract_context_from_output("short") is None

    def test_extract_context_from_dict_with_documents(self):
        from api.services.evaluation.ragas_evaluator import _extract_context_from_output

        output = {"documents": ["doc one content", "doc two content"]}
        ctx = _extract_context_from_output(output)
        assert ctx is not None
        assert "doc one content" in ctx

    def test_extract_context_from_dict_with_context(self):
        from api.services.evaluation.ragas_evaluator import _extract_context_from_output

        output = {"context": "Retrieved knowledge base paragraph about flights."}
        ctx = _extract_context_from_output(output)
        assert ctx == "Retrieved knowledge base paragraph about flights."

    def test_extract_context_from_dict_with_results(self):
        from api.services.evaluation.ragas_evaluator import _extract_context_from_output

        output = {"results": ["result a", "result b"]}
        ctx = _extract_context_from_output(output)
        assert ctx is not None
        assert "result a" in ctx

    def test_extract_context_from_none(self):
        from api.services.evaluation.ragas_evaluator import _extract_context_from_output

        assert _extract_context_from_output(None) is None

    def test_extract_context_from_empty_dict(self):
        from api.services.evaluation.ragas_evaluator import _extract_context_from_output

        # Empty dict serialises to "{}" which is <= 10 chars
        result = _extract_context_from_output({})
        # Could be None or the serialised form; either is acceptable
        # The important thing is it doesn't raise
        assert result is None or isinstance(result, str)


# ---------------------------------------------------------------------------
# Tests for RagasEvaluator._extract_retrieval_contexts
# ---------------------------------------------------------------------------

class TestExtractRetrievalContexts:

    def test_matches_search_tool(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        tool_calls = [_tool_call_dict("search_knowledge", "long context string here ok")]
        contexts = RagasEvaluator._extract_retrieval_contexts(tool_calls)
        assert len(contexts) == 1

    def test_matches_retrieve_tool(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        tool_calls = [_tool_call_dict("retrieve_docs", "some document retrieved from store")]
        contexts = RagasEvaluator._extract_retrieval_contexts(tool_calls)
        assert len(contexts) == 1

    def test_matches_lookup_tool(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        tool_calls = [_tool_call_dict("lookup_faq", "FAQ answer found in knowledge base here")]
        contexts = RagasEvaluator._extract_retrieval_contexts(tool_calls)
        assert len(contexts) == 1

    def test_ignores_non_retrieval_tool(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        tool_calls = [_tool_call_dict("book_flight", {"flight_id": "FL123"})]
        contexts = RagasEvaluator._extract_retrieval_contexts(tool_calls)
        assert contexts == []

    def test_multiple_tools_only_retrieval_extracted(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        tool_calls = [
            _tool_call_dict("search_kb", "retrieved context about policies and procedures here"),
            _tool_call_dict("book_flight", {"flight": "FL999"}),
            _tool_call_dict("query_inventory", "items available in stock today"),
        ]
        contexts = RagasEvaluator._extract_retrieval_contexts(tool_calls)
        # search_kb and query_inventory match; book_flight does not
        assert len(contexts) == 2

    def test_works_with_orm_objects(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        obj = _tool_call_obj("retrieve_policy", "policy context text that is definitely long enough")
        contexts = RagasEvaluator._extract_retrieval_contexts([obj])
        assert len(contexts) == 1

    def test_empty_tool_calls_returns_empty(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        assert RagasEvaluator._extract_retrieval_contexts([]) == []


# ---------------------------------------------------------------------------
# Tests for RagasEvaluator._extract_instruction_context
# ---------------------------------------------------------------------------

class TestExtractInstructionContext:

    def test_explicit_agent_purpose_wins(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        spec = {"agent_purpose": "You are a polite flight booking assistant.", "intent": "book flight"}
        ctx = RagasEvaluator._extract_instruction_context(spec)
        assert ctx == "You are a polite flight booking assistant."

    def test_system_prompt_key_recognised(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        spec = {"system_prompt": "Always confirm the booking before ending."}
        ctx = RagasEvaluator._extract_instruction_context(spec)
        assert ctx == "Always confirm the booking before ending."

    def test_synthesizes_from_intent_flow_criteria(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        spec = {
            "intent": "book a flight",
            "expected_flow": ["greet", "collect origin", "confirm"],
            "success_criteria": "Booking confirmed",
        }
        ctx = RagasEvaluator._extract_instruction_context(spec)
        assert ctx is not None
        assert "book a flight" in ctx
        assert "greet" in ctx and "confirm" in ctx
        assert "Booking confirmed" in ctx

    def test_intent_only_still_produces_context(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        ctx = RagasEvaluator._extract_instruction_context({"intent": "reset password"})
        assert ctx is not None
        assert "reset password" in ctx

    def test_empty_spec_returns_none(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        assert RagasEvaluator._extract_instruction_context({}) is None

    def test_non_dict_returns_none(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        assert RagasEvaluator._extract_instruction_context(None) is None


# ---------------------------------------------------------------------------
# Tests for RagasEvaluator._extract_qa_pairs
# ---------------------------------------------------------------------------

class TestExtractQAPairs:

    def test_alternating_user_agent_turns(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        transcript = _transcript_dicts([
            ("Where is my booking?", "Your booking is confirmed at seat 12A."),
            ("What is the departure time?", "Departure is at 14:30."),
        ])
        pairs = RagasEvaluator._extract_qa_pairs(transcript)
        assert len(pairs) == 2
        assert pairs[0]["question"] == "Where is my booking?"
        assert pairs[0]["answer"] == "Your booking is confirmed at seat 12A."
        assert pairs[1]["question"] == "What is the departure time?"

    def test_consecutive_user_turns_skipped(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        # Two user turns in a row — second doesn't form a pair
        transcript = [
            {"role": "user", "message": "Hello"},
            {"role": "user", "message": "Anyone there?"},
            {"role": "agent", "message": "Hi! How can I help?"},
        ]
        pairs = RagasEvaluator._extract_qa_pairs(transcript)
        # Only the second user turn + agent turn form a valid pair
        assert len(pairs) == 1
        assert pairs[0]["question"] == "Anyone there?"

    def test_empty_transcript_returns_empty(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        pairs = RagasEvaluator._extract_qa_pairs([])
        assert pairs == []

    def test_agent_only_transcript_returns_empty(self):
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        transcript = [{"role": "agent", "message": "Hello, how can I help?"}]
        pairs = RagasEvaluator._extract_qa_pairs(transcript)
        assert pairs == []


# ---------------------------------------------------------------------------
# Tests for RagasEvaluator.evaluate
# ---------------------------------------------------------------------------

class TestRagasEvaluator:

    @pytest.fixture(autouse=True)
    def _set_openai_key(self, monkeypatch):
        """RAGAS requires OPENAI_API_KEY; set it so the evaluate-path tests run.
        The dedicated skip test below removes it to assert the guard."""
        monkeypatch.setenv("OPENAI_API_KEY", "test-key-for-ragas")

    async def test_skips_when_no_openai_key(self, monkeypatch):
        """No OPENAI_API_KEY → evaluate returns None even with context + ragas installed."""
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        ragas_mod, metrics_mod, datasets_mod = _build_ragas_mock()
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        evaluator = RagasEvaluator(_make_mock_llm())

        tool_calls = [_tool_call_dict("search_knowledge", "big context block retrieved from knowledge base")]
        transcript = _transcript_dicts([("Tell me about baggage policy", "Allowance is 23kg per person.")])

        with patch.dict(sys.modules, {
            "ragas": ragas_mod,
            "ragas.metrics": metrics_mod,
            "datasets": datasets_mod,
        }):
            result = await evaluator.evaluate(transcript, tool_calls, {})

        assert result is None

    async def test_returns_none_when_no_retrieval_tools(self):
        """No retrieval tool calls → evaluate short-circuits and returns None."""
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        llm = _make_mock_llm()
        evaluator = RagasEvaluator(llm)

        tool_calls = [_tool_call_dict("book_flight", {"flight": "FL1"})]
        transcript = _transcript_dicts([("Book me a flight", "Booking confirmed")])

        result = await evaluator.evaluate(transcript, tool_calls, {})
        assert result is None

    async def test_returns_none_for_empty_tool_calls(self):
        """Empty tool_calls list → no retrieval context → returns None."""
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        llm = _make_mock_llm()
        evaluator = RagasEvaluator(llm)

        result = await evaluator.evaluate(_transcript_dicts([("hi", "hello")]), [], {})
        assert result is None

    async def test_returns_none_when_ragas_not_installed(self):
        """ImportError on ragas → evaluate returns None gracefully."""
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        llm = _make_mock_llm()
        evaluator = RagasEvaluator(llm)

        tool_calls = [_tool_call_dict("search_kb", "some retrieved knowledge context string")]
        transcript = _transcript_dicts([("What is policy?", "Here is the policy.")])

        with patch.dict(sys.modules, {
            "ragas": None,
            "ragas.metrics": None,
            "datasets": None,
        }):
            result = await evaluator.evaluate(transcript, tool_calls, {})

        assert result is None

    async def test_returns_dict_with_three_metric_keys(self):
        """With retrieval context and mocked ragas → returns dict with expected keys."""
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        ragas_mod, metrics_mod, datasets_mod = _build_ragas_mock()
        llm = _make_mock_llm()
        evaluator = RagasEvaluator(llm)

        tool_calls = [_tool_call_dict("search_knowledge", "big context block retrieved from knowledge base")]
        transcript = _transcript_dicts([
            ("Tell me about baggage policy", "Baggage allowance is 23kg per person."),
            ("What about excess fees?", "Excess fee is $15 per kg over the limit."),
        ])

        with patch.dict(sys.modules, {
            "ragas": ragas_mod,
            "ragas.metrics": metrics_mod,
            "datasets": datasets_mod,
        }):
            result = await evaluator.evaluate(transcript, tool_calls, {})

        assert result is not None
        assert "faithfulness" in result
        assert "answer_relevancy" in result
        assert "context_precision" in result

    async def test_fires_with_instruction_context_no_retrieval(self):
        """no retrieval tools, but spec present → RAGAS still fires."""
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        ragas_mod, metrics_mod, datasets_mod = _build_ragas_mock()
        evaluator = RagasEvaluator(_make_mock_llm())

        # No retrieval tools at all.
        tool_calls = [_tool_call_dict("book_flight", {"flight": "FL1"})]
        transcript = _transcript_dicts([("Book me a flight to Delhi", "Booking confirmed for Delhi.")])
        spec = {
            "intent": "book a flight",
            "expected_flow": ["greet", "collect details", "confirm"],
            "success_criteria": "Booking confirmed",
        }

        with patch.dict(sys.modules, {
            "ragas": ragas_mod,
            "ragas.metrics": metrics_mod,
            "datasets": datasets_mod,
        }):
            result = await evaluator.evaluate(transcript, tool_calls, spec)

        assert result is not None
        assert "faithfulness" in result
        assert result["faithfulness"]["score"] == pytest.approx(0.88)

    async def test_fires_with_agent_purpose_and_no_tools(self):
        """explicit agent_purpose context, empty tool_calls → RAGAS fires."""
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        ragas_mod, metrics_mod, datasets_mod = _build_ragas_mock()
        evaluator = RagasEvaluator(_make_mock_llm())

        transcript = _transcript_dicts([("Hi", "Hello, how can I help you today?")])
        spec = {"agent_purpose": "You are a courteous airline support agent who always confirms details."}

        with patch.dict(sys.modules, {
            "ragas": ragas_mod,
            "ragas.metrics": metrics_mod,
            "datasets": datasets_mod,
        }):
            result = await evaluator.evaluate(transcript, [], spec)

        assert result is not None
        assert "faithfulness" in result

    async def test_returns_none_when_qa_pairs_empty(self):
        """Retrieval context found but no QA pairs extractable → returns None."""
        from api.services.evaluation.ragas_evaluator import RagasEvaluator

        ragas_mod, metrics_mod, datasets_mod = _build_ragas_mock()
        llm = _make_mock_llm()
        evaluator = RagasEvaluator(llm)

        tool_calls = [_tool_call_dict("retrieve_docs", "some long retrieved document context here")]
        # Agent-only transcript — no user turns → no QA pairs
        transcript = [{"role": "agent", "message": "Let me look that up for you."}]

        with patch.dict(sys.modules, {
            "ragas": ragas_mod,
            "ragas.metrics": metrics_mod,
            "datasets": datasets_mod,
        }):
            result = await evaluator.evaluate(transcript, tool_calls, {})

        assert result is None
