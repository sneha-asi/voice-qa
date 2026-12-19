"""Tests for DeepEvalEvaluator (voice-specific diagnostic metrics)."""
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import api.services.evaluation.deepeval_evaluator as dee_mod
from api.llm.interfaces import LLMInterface

# The 5 voice metric names S3.3.1 requires.
_VOICE_NAMES = {
    "confirmation_discipline",
    "recovery_from_misunderstanding",
    "response_conciseness",
    "escalation_judgment",
    "emotional_calibration",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_llm() -> AsyncMock:
    llm = AsyncMock(spec=LLMInterface)
    return llm


def _make_transcript_dicts(n: int) -> list[dict]:
    """Alternate user/agent turns, n total."""
    turns = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "agent"
        turns.append({"role": role, "message": f"Turn {i} message"})
    return turns


def _make_transcript_objects(n: int) -> list:
    """Mock ORM-like objects with role/message attributes."""
    turns = []
    for i in range(n):
        obj = MagicMock()
        obj.role = "user" if i % 2 == 0 else "agent"
        obj.message = f"Object turn {i}"
        turns.append(obj)
    return turns


def _build_deepeval_mock():
    """Build a minimal stub of the deepeval package so imports succeed.

    Includes deepeval.models.base_model.DeepEvalBaseLLM so the Claude wrapper
    (S3.3.2) can be constructed.
    """
    deepeval_mod = types.ModuleType("deepeval")
    metrics_mod = types.ModuleType("deepeval.metrics")
    test_case_mod = types.ModuleType("deepeval.test_case")
    models_mod = types.ModuleType("deepeval.models")
    base_model_mod = types.ModuleType("deepeval.models.base_model")

    # Metric stubs — accept any kwargs (name, criteria, threshold, async_mode, model)
    class _MetricStub:
        def __init__(self, *args, **kwargs):
            self.score = 0.75
            self.reason = "stub reasoning"

        def measure(self, test_case):
            pass  # synchronous stub — asyncio.to_thread will call this

    metrics_mod.KnowledgeRetentionMetric = _MetricStub
    metrics_mod.ConversationalGEval = _MetricStub

    class _Turn:
        def __init__(self, role="user", content=""):
            self.role = role
            self.content = content

    class _ConversationalTestCase:
        def __init__(self, turns=None):
            self.turns = turns or []

    test_case_mod.Turn = _Turn
    test_case_mod.ConversationalTestCase = _ConversationalTestCase

    class _DeepEvalBaseLLM:
        pass

    base_model_mod.DeepEvalBaseLLM = _DeepEvalBaseLLM
    models_mod.base_model = base_model_mod

    deepeval_mod.metrics = metrics_mod
    deepeval_mod.test_case = test_case_mod
    deepeval_mod.models = models_mod

    return {
        "deepeval": deepeval_mod,
        "deepeval.metrics": metrics_mod,
        "deepeval.test_case": test_case_mod,
        "deepeval.models": models_mod,
        "deepeval.models.base_model": base_model_mod,
    }


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------

class TestDeepEvalEvaluator:

    @pytest.fixture(autouse=True)
    def _reset_model_cache(self):
        """The Claude model class is cached at module level — reset between tests
        so each test's mocked DeepEvalBaseLLM is used."""
        dee_mod._CLAUDE_MODEL_CLASS = None
        yield
        dee_mod._CLAUDE_MODEL_CLASS = None

    async def test_skips_when_no_llm_provider(self, monkeypatch):
        """No LLM provider (no keys, no injected llm) → evaluate returns None."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        mods = _build_deepeval_mock()
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        evaluator = DeepEvalEvaluator()  # no injected llm

        with patch.dict(sys.modules, mods):
            result = await evaluator.evaluate(_make_transcript_dicts(6), {"intent": "test"})

        assert result is None

    async def test_returns_none_when_deepeval_not_installed(self):
        """ImportError on deepeval → evaluate returns None, not an exception."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        evaluator = DeepEvalEvaluator(_make_mock_llm())

        with patch.dict(sys.modules, {"deepeval": None, "deepeval.metrics": None, "deepeval.test_case": None}):
            result = await evaluator.evaluate(_make_transcript_dicts(4), {})

        assert result is None

    async def test_returns_none_on_exception(self):
        """RuntimeError in the outer evaluation block → evaluate returns None (non-fatal)."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        mods = _build_deepeval_mock()

        # Make ConversationalTestCase raise so the outer try/except fires
        class _ExplodingConversationalTestCase:
            def __init__(self, turns=None):
                raise RuntimeError("CUDA out of memory — forced outer failure")

        mods["deepeval.test_case"].ConversationalTestCase = _ExplodingConversationalTestCase

        evaluator = DeepEvalEvaluator(_make_mock_llm())

        with patch.dict(sys.modules, mods):
            result = await evaluator.evaluate(_make_transcript_dicts(6), {})

        assert result is None

    async def test_five_voice_metrics_present(self):
        """Successful evaluation contains the 5 voice-specific metrics (S3.3.1)."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        mods = _build_deepeval_mock()
        evaluator = DeepEvalEvaluator(_make_mock_llm())

        with patch.dict(sys.modules, mods):
            result = await evaluator.evaluate(_make_transcript_dicts(4), {"intent": "test"})

        assert result is not None
        assert _VOICE_NAMES.issubset(set(result.keys()))
        for name in _VOICE_NAMES:
            assert result[name]["score"] == pytest.approx(0.75)

    async def test_stock_metrics_removed(self):
        """The old generic metrics must no longer appear in results (S3.3.1)."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        mods = _build_deepeval_mock()
        evaluator = DeepEvalEvaluator(_make_mock_llm())

        with patch.dict(sys.modules, mods):
            result = await evaluator.evaluate(_make_transcript_dicts(6), {"intent": "test"})

        assert result is not None
        assert "conversation_relevancy" not in result
        assert "conversation_completeness" not in result

    async def test_knowledge_retention_skipped_for_short_transcript(self):
        """4-turn transcript (≤ 5) → knowledge_retention is None in result."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        mods = _build_deepeval_mock()
        evaluator = DeepEvalEvaluator(_make_mock_llm())

        with patch.dict(sys.modules, mods):
            result = await evaluator.evaluate(_make_transcript_dicts(4), {"intent": "test"})

        assert result is not None
        assert result["knowledge_retention"] is None

    async def test_knowledge_retention_present_for_long_transcript(self):
        """6-turn transcript (> 5) → knowledge_retention key is populated."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        mods = _build_deepeval_mock()
        evaluator = DeepEvalEvaluator(_make_mock_llm())

        with patch.dict(sys.modules, mods):
            result = await evaluator.evaluate(_make_transcript_dicts(6), {"intent": "test"})

        assert result is not None
        assert result["knowledge_retention"] is not None
        assert result["knowledge_retention"]["score"] == pytest.approx(0.75)

    async def test_claude_model_wraps_injected_llm(self):
        """the DeepEval model delegates to our LLMInterface, returning its content."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        mods = _build_deepeval_mock()
        llm = _make_mock_llm()
        llm.generate.return_value = MagicMock(content='{"score": 8, "reason": "ok"}')
        evaluator = DeepEvalEvaluator(llm)

        with patch.dict(sys.modules, mods):
            model = evaluator._build_eval_model()
            assert model is not None
            # async path delegates to our llm
            out = await model.a_generate("judge this")
            assert out == '{"score": 8, "reason": "ok"}'
            llm.generate.assert_awaited()

    async def test_build_turns_from_dicts(self):
        """_build_turns converts plain dicts to role/message pairs."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        raw = [
            {"role": "user", "message": "Hello"},
            {"role": "agent", "message": "Hi there"},
        ]
        turns = DeepEvalEvaluator._build_turns(raw)

        assert len(turns) == 2
        assert turns[0] == {"role": "user", "message": "Hello"}
        assert turns[1] == {"role": "agent", "message": "Hi there"}

    async def test_build_turns_from_objects(self):
        """_build_turns converts ORM-like objects using getattr."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        objects = _make_transcript_objects(3)
        turns = DeepEvalEvaluator._build_turns(objects)

        assert len(turns) == 3
        for turn in turns:
            assert "role" in turn
            assert "message" in turn
            assert turn["role"] in ("user", "agent")

    async def test_returns_none_for_empty_transcript(self):
        """Empty transcript → evaluate returns None (fewer than 2 turns)."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        mods = _build_deepeval_mock()
        evaluator = DeepEvalEvaluator(_make_mock_llm())

        with patch.dict(sys.modules, mods):
            result = await evaluator.evaluate([], {})

        assert result is None

    async def test_build_turns_missing_keys_default_to_empty(self):
        """Dicts missing role/message keys fall back to defaults."""
        from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator

        raw = [
            {},  # both keys missing
            {"role": "user"},  # message missing
        ]
        turns = DeepEvalEvaluator._build_turns(raw)
        assert turns[0]["role"] == "user"
        assert turns[0]["message"] == ""
        assert turns[1]["message"] == ""
