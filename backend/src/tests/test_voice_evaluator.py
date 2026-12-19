"""Tests for VoiceEvaluator.

Covers: silence_handling, response_latency, call_control, tts_naturalness.
No real DB or LLM calls — all LLM interactions are mocked via AsyncMock.
"""
import json
from unittest.mock import AsyncMock

import pytest

from api.llm.interfaces import LLMResponse


# ── Helpers ───────────────────────────────────────────────────────────────────

def _llm_response(content: str) -> LLMResponse:
    return LLMResponse(content=content, raw=None)


def _mock_llm(content: str) -> AsyncMock:
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=_llm_response(content))
    return llm


def _turn(role: str, message: str, latency_ms=None, timestamp=None, silence_before_ms=None) -> dict:
    t = {"role": role, "message": message, "latency_ms": latency_ms}
    if timestamp:
        t["timestamp"] = timestamp
    if silence_before_ms is not None:
        t["silence_before_ms"] = silence_before_ms
    return t


# Standard naturalness LLM response used across tests that exercise the full path.
_NATURALNESS_JSON = json.dumps({"score": 0.85, "reasoning": "natural"})


# ── TestVoiceEvaluatorGuards ──────────────────────────────────────────────────

class TestVoiceEvaluatorGuards:
    """Edge-case guards: returns None early when preconditions are not met."""

    async def test_returns_none_when_not_voice(self):
        """voice_enabled=False must return None immediately."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Hi there", latency_ms=450, timestamp="2026-04-13T10:00:01Z"),
        ]
        result = await evaluator.evaluate(transcript, [], voice_enabled=False)

        assert result is None
        llm.generate.assert_not_called()

    async def test_returns_none_for_short_transcript(self):
        """A transcript with only 1 turn must return None (min 2 required)."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
        ]
        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        assert result is None
        llm.generate.assert_not_called()

    async def test_returns_none_for_empty_transcript(self):
        """An empty transcript must also return None."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        result = await evaluator.evaluate([], [], voice_enabled=True)

        assert result is None


# ── TestVoiceEvaluatorLatency ─────────────────────────────────────────────────

class TestVoiceEvaluatorLatency:
    """Tests for response_latency computation."""

    async def test_latency_computation(self):
        """4 agent turns: verify avg_ms and p95_ms are computed correctly."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        # latencies: 300, 400, 500, 800 → avg=500, p95 index=int(4*0.95)=3 → 800
        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Hi", latency_ms=300, timestamp="2026-04-13T10:00:01Z"),
            _turn("user", "book a flight", timestamp="2026-04-13T10:00:02Z"),
            _turn("agent", "Sure, where to?", latency_ms=400, timestamp="2026-04-13T10:00:03Z"),
            _turn("user", "Delhi", timestamp="2026-04-13T10:00:04Z"),
            _turn("agent", "Got it", latency_ms=500, timestamp="2026-04-13T10:00:05Z"),
            _turn("user", "thanks", timestamp="2026-04-13T10:00:06Z"),
            _turn("agent", "Booking confirmed", latency_ms=800, timestamp="2026-04-13T10:00:07Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        lat = result["response_latency"]
        assert lat["avg_ms"] == 500
        assert lat["p95_ms"] == 800
        assert "score" in lat
        assert 0.0 <= lat["score"] <= 1.0

    async def test_latency_good_score(self):
        """All agent latencies well below 500ms threshold → score near 1.0."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hi", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "hello", latency_ms=100, timestamp="2026-04-13T10:00:01Z"),
            _turn("user", "question", timestamp="2026-04-13T10:00:02Z"),
            _turn("agent", "answer", latency_ms=150, timestamp="2026-04-13T10:00:03Z"),
            _turn("user", "more", timestamp="2026-04-13T10:00:04Z"),
            _turn("agent", "sure", latency_ms=120, timestamp="2026-04-13T10:00:05Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        score = result["response_latency"]["score"]
        # avg=123ms, p95=150ms — both well below good thresholds
        assert score >= 0.9

    async def test_latency_bad_score(self):
        """All agent latencies above 2000ms → score near 0.0."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hi", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "hello", latency_ms=2500, timestamp="2026-04-13T10:00:03Z"),
            _turn("user", "ok", timestamp="2026-04-13T10:00:04Z"),
            _turn("agent", "ok", latency_ms=3000, timestamp="2026-04-13T10:00:07Z"),
            _turn("user", "done", timestamp="2026-04-13T10:00:08Z"),
            _turn("agent", "bye", latency_ms=2800, timestamp="2026-04-13T10:00:11Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        score = result["response_latency"]["score"]
        # avg=2766ms, p95 >= 2800ms — both above bad thresholds → score near 0
        assert score <= 0.1

    async def test_latency_no_agent_latency_data(self):
        """When no agent turns have latency_ms, returns score=0.5 (default)."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hi", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "hello", latency_ms=None, timestamp="2026-04-13T10:00:01Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        assert result["response_latency"]["score"] == 0.5
        assert result["response_latency"]["avg_ms"] == 0


# ── TestVoiceEvaluatorSilenceHandling ─────────────────────────────────────────

class TestVoiceEvaluatorSilenceHandling:
    """Tests for silence_handling computation."""

    async def test_silence_handling_no_gaps(self):
        """Turns close together → no silence events → score 1.0."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        # 1-second gaps — well below the 5s threshold
        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Hi", latency_ms=400, timestamp="2026-04-13T10:00:01Z"),
            _turn("user", "book a flight", timestamp="2026-04-13T10:00:02Z"),
            _turn("agent", "Sure!", latency_ms=350, timestamp="2026-04-13T10:00:03Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        sh = result["silence_handling"]
        assert sh["score"] == 1.0
        assert sh["silence_count"] == 0
        assert sh["re_prompt_on_silence"] is False

    async def test_silence_handling_with_reprompt(self):
        """A 5-second gap followed by agent saying 'are you there' → re_prompt_on_silence=True."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        # silence_before_ms=6000 injected directly — avoids timestamp arithmetic
        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Hi there, what can I do for you?", latency_ms=300, timestamp="2026-04-13T10:00:01Z"),
            # user stays silent; agent detects silence and re-prompts
            _turn("agent", "Are you there? Can I help with something?",
                  latency_ms=None, timestamp="2026-04-13T10:00:07Z",
                  silence_before_ms=6000),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        sh = result["silence_handling"]
        assert sh["silence_count"] == 1
        assert sh["re_prompt_on_silence"] is True
        # re_prompt_ratio=1.0 → score = 1.0*0.8 + 0.2 = 1.0
        assert sh["score"] == 1.0

    async def test_silence_handling_gap_without_reprompt(self):
        """Gap >= 5s but no re-prompt phrase → re_prompt_on_silence=False, score penalised."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Hi there!", latency_ms=300, timestamp="2026-04-13T10:00:01Z"),
            _turn("agent", "OK moving on.", latency_ms=None, timestamp="2026-04-13T10:00:07Z",
                  silence_before_ms=6000),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        sh = result["silence_handling"]
        assert sh["silence_count"] == 1
        assert sh["re_prompt_on_silence"] is False
        # re_prompt_ratio=0 → score = 0*0.8 + 0.2 = 0.2
        assert sh["score"] == pytest.approx(0.2, abs=0.01)


# ── TestVoiceEvaluatorCallControl ─────────────────────────────────────────────

class TestVoiceEvaluatorCallControl:
    """Tests for call_control metric from tool calls."""

    async def test_call_control_no_tools(self):
        """Empty tool_calls list → all counts zero, transfer_success False."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Hi!", latency_ms=300, timestamp="2026-04-13T10:00:01Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        cc = result["call_control"]
        assert cc["transfer_count"] == 0
        assert cc["hold_count"] == 0
        assert cc["transfer_success"] is False
        assert cc["voicemail_detected"] is False

    async def test_call_control_with_transfer(self):
        """A tool_call named 'transfer' with status 'pass' → transfer_count=1, transfer_success=True."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "transfer me", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Transferring now.", latency_ms=400, timestamp="2026-04-13T10:00:01Z"),
        ]
        tool_calls = [
            {"tool_name": "transfer", "validation_status": "pass"},
        ]

        result = await evaluator.evaluate(transcript, tool_calls, voice_enabled=True)

        cc = result["call_control"]
        assert cc["transfer_count"] == 1
        assert cc["transfer_success"] is True
        assert cc["hold_count"] == 0

    async def test_call_control_with_hold(self):
        """A tool_call named 'hold' → hold_count=1."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "wait", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "One moment.", latency_ms=200, timestamp="2026-04-13T10:00:01Z"),
        ]
        tool_calls = [
            {"tool_name": "hold", "validation_status": "pass"},
        ]

        result = await evaluator.evaluate(transcript, tool_calls, voice_enabled=True)

        cc = result["call_control"]
        assert cc["hold_count"] == 1
        assert cc["transfer_count"] == 0

    async def test_call_control_failed_transfer(self):
        """Transfer tool with status != 'pass' → transfer_success=False."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "transfer me", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Transferring.", latency_ms=400, timestamp="2026-04-13T10:00:01Z"),
        ]
        tool_calls = [
            {"tool_name": "transfer", "validation_status": "fail"},
        ]

        result = await evaluator.evaluate(transcript, tool_calls, voice_enabled=True)

        cc = result["call_control"]
        assert cc["transfer_count"] == 1
        assert cc["transfer_success"] is False

    async def test_call_control_warm_transfer_variant(self):
        """Tool named 'warm_transfer' also counts as a transfer."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "connect me", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Warm transfer in progress.", latency_ms=350, timestamp="2026-04-13T10:00:01Z"),
        ]
        tool_calls = [
            {"tool_name": "warm_transfer", "validation_status": "pass"},
        ]

        result = await evaluator.evaluate(transcript, tool_calls, voice_enabled=True)

        cc = result["call_control"]
        assert cc["transfer_count"] == 1
        assert cc["transfer_success"] is True


# ── TestVoiceEvaluatorTTSNaturalness ─────────────────────────────────────────

class TestVoiceEvaluatorTTSNaturalness:
    """Tests for tts_naturalness (LLM-judged)."""

    async def test_tts_naturalness_calls_llm(self):
        """LLM is called once for naturalness; returned score is parsed correctly."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Hi there! How can I help?", latency_ms=300, timestamp="2026-04-13T10:00:01Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        llm.generate.assert_called_once()
        tts = result["tts_naturalness"]
        assert tts is not None
        assert tts["score"] == pytest.approx(0.85)
        assert tts["reasoning"] == "natural"
        assert tts["provider"] == "llm-judge"

    async def test_tts_naturalness_uses_temperature_zero(self):
        """Naturalness LLM call must use temperature=0.0 (mandatory for eval calls)."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Sure!", latency_ms=250, timestamp="2026-04-13T10:00:01Z"),
        ]

        await evaluator.evaluate(transcript, [], voice_enabled=True)

        call_kwargs = llm.generate.call_args.kwargs
        assert call_kwargs["temperature"] == 0.0

    async def test_tts_naturalness_handles_code_block_json(self):
        """LLM response wrapped in ```json ... ``` fences must be parsed correctly."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        wrapped = "```json\n{\"score\": 0.72, \"reasoning\": \"slightly robotic\"}\n```"
        llm = _mock_llm(wrapped)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "OK.", latency_ms=300, timestamp="2026-04-13T10:00:01Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        tts = result["tts_naturalness"]
        assert tts["score"] == pytest.approx(0.72)

    async def test_tts_naturalness_llm_failure_returns_none(self):
        """If LLM raises an exception, tts_naturalness key is None (not a crash)."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=RuntimeError("LLM down"))
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Hi!", latency_ms=300, timestamp="2026-04-13T10:00:01Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        assert result is not None
        assert result["tts_naturalness"] is None

    async def test_tts_naturalness_clamps_score(self):
        """LLM returning score > 1.0 must be clamped to 1.0."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(json.dumps({"score": 1.5, "reasoning": "excellent"}))
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Sure thing!", latency_ms=200, timestamp="2026-04-13T10:00:01Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        assert result["tts_naturalness"]["score"] == 1.0


# ── TestVoiceEvaluatorResultShape ─────────────────────────────────────────────

class TestVoiceEvaluatorResultShape:
    """Tests that the returned dict has all required top-level keys."""

    async def test_result_has_all_keys(self):
        """evaluate() result must contain exactly the 4 documented metric keys."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hello", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "Hi!", latency_ms=300, timestamp="2026-04-13T10:00:01Z"),
            _turn("user", "book a flight", timestamp="2026-04-13T10:00:02Z"),
            _turn("agent", "Sure, where to?", latency_ms=350, timestamp="2026-04-13T10:00:03Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        assert result is not None
        required_keys = {"response_latency", "silence_handling", "call_control", "tts_naturalness"}
        assert required_keys.issubset(set(result.keys()))

    async def test_response_latency_has_required_sub_keys(self):
        """response_latency dict must expose score, avg_ms, p95_ms, p99_ms, reasoning."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hi", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "hello", latency_ms=400, timestamp="2026-04-13T10:00:01Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        lat = result["response_latency"]
        for key in ("score", "avg_ms", "p95_ms", "p99_ms", "reasoning"):
            assert key in lat, f"Missing key '{key}' in response_latency"

    async def test_silence_handling_has_required_sub_keys(self):
        """silence_handling dict must expose all documented sub-keys."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hi", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "hello", latency_ms=400, timestamp="2026-04-13T10:00:01Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        sh = result["silence_handling"]
        for key in ("score", "avg_silence_duration_ms", "max_silence_ms", "silence_count", "re_prompt_on_silence"):
            assert key in sh, f"Missing key '{key}' in silence_handling"

    async def test_call_control_has_required_sub_keys(self):
        """call_control dict must expose all documented sub-keys."""
        from api.services.evaluation.voice_evaluator import VoiceEvaluator

        llm = _mock_llm(_NATURALNESS_JSON)
        evaluator = VoiceEvaluator(llm)

        transcript = [
            _turn("user", "hi", timestamp="2026-04-13T10:00:00Z"),
            _turn("agent", "hello", latency_ms=400, timestamp="2026-04-13T10:00:01Z"),
        ]

        result = await evaluator.evaluate(transcript, [], voice_enabled=True)

        cc = result["call_control"]
        for key in ("hold_count", "transfer_count", "transfer_success", "voicemail_detected"):
            assert key in cc, f"Missing key '{key}' in call_control"
