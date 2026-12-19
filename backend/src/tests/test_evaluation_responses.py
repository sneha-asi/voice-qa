"""Tests for structured LLM output validation (api/schemas/evaluation_responses.py).

Covers the Pydantic metric model, the JSON-array parser (with its retryable
error cases), and the generate_validated retry-before-fallback helper.

Mocks the LLM via AsyncMock — never a real provider (testing rule: mock LLM calls).
"""
import json
from unittest.mock import AsyncMock

import pytest

from api.llm.interfaces import LLMResponse
from api.schemas.evaluation_responses import (
    MetricResultModel,
    SpecBuilderResponse,
    StructuredOutputError,
    VoiceNaturalnessResponse,
    generate_validated,
    parse_flow_graph,
    parse_metric_array,
    parse_scenarios,
    parse_voice_naturalness,
)

_NAMES = ["flow_adherence", "slot_coverage", "outcome_completion"]


def _good_array() -> str:
    return json.dumps([
        {"name": "flow_adherence", "score": 0.95, "reasoning": "all steps", "evidence": "turns 0-5"},
        {"name": "slot_coverage", "score": 0.90, "reasoning": "all slots", "evidence": "turns 2-4"},
        {"name": "outcome_completion", "score": 0.85, "reasoning": "confirmed", "evidence": "turn 5"},
    ])


def _resp(content: str) -> LLMResponse:
    return LLMResponse(content=content, raw=None)


# ── MetricResultModel ─────────────────────────────────────────────────────────

class TestMetricResultModel:
    def test_clamps_score_above_one(self):
        m = MetricResultModel(name="x", score=1.5)
        assert m.score == 1.0

    def test_clamps_score_below_zero(self):
        m = MetricResultModel(name="x", score=-0.3)
        assert m.score == 0.0

    def test_non_numeric_score_becomes_zero(self):
        m = MetricResultModel(name="x", score="not a number")
        assert m.score == 0.0

    def test_stringifies_none_reasoning_and_evidence(self):
        m = MetricResultModel(name="x", reasoning=None, evidence=None)
        assert m.reasoning == ""
        assert m.evidence == ""

    def test_stringifies_numeric_evidence(self):
        m = MetricResultModel(name="x", evidence=3)
        assert m.evidence == "3"


# ── parse_metric_array ────────────────────────────────────────────────────────

class TestParseMetricArray:
    def test_parses_valid_array_in_expected_order(self):
        # Provide names out of order; result must follow expected_names order.
        content = json.dumps([
            {"name": "outcome_completion", "score": 0.85},
            {"name": "flow_adherence", "score": 0.95},
            {"name": "slot_coverage", "score": 0.90},
        ])
        result = parse_metric_array(content, expected_names=_NAMES, source="conversation_evaluator")
        assert [m["name"] for m in result] == _NAMES
        assert result[0]["score"] == 0.95
        assert all(m["source"] == "conversation_evaluator" for m in result)

    def test_strips_code_fence(self):
        content = f"```json\n{_good_array()}\n```"
        result = parse_metric_array(content, expected_names=_NAMES, source="conversation_evaluator")
        assert len(result) == 3
        assert result[0]["score"] == 0.95

    def test_clamps_scores(self):
        content = json.dumps([
            {"name": "flow_adherence", "score": 1.5},
            {"name": "slot_coverage", "score": -0.2},
            {"name": "outcome_completion", "score": 0.5},
        ])
        result = parse_metric_array(content, expected_names=_NAMES, source="conversation_evaluator")
        scores = {m["name"]: m["score"] for m in result}
        assert scores["flow_adherence"] == 1.0
        assert scores["slot_coverage"] == 0.0

    def test_fills_missing_metrics_with_zero(self):
        content = json.dumps([{"name": "flow_adherence", "score": 0.9}])
        result = parse_metric_array(content, expected_names=_NAMES, source="conversation_evaluator")
        assert len(result) == 3
        scores = {m["name"]: m["score"] for m in result}
        assert scores["flow_adherence"] == 0.9
        assert scores["slot_coverage"] == 0.0
        assert scores["outcome_completion"] == 0.0

    def test_raises_on_invalid_json(self):
        with pytest.raises(StructuredOutputError) as exc:
            parse_metric_array("this is not json", expected_names=_NAMES, source="x")
        assert exc.value.raw_content == "this is not json"

    def test_raises_on_non_list(self):
        with pytest.raises(StructuredOutputError):
            parse_metric_array(json.dumps({"name": "flow_adherence"}), expected_names=_NAMES, source="x")

    def test_raises_when_no_recognized_metrics(self):
        content = json.dumps([{"name": "totally_unknown", "score": 1.0}])
        with pytest.raises(StructuredOutputError):
            parse_metric_array(content, expected_names=_NAMES, source="x")

    def test_ignores_non_dict_items(self):
        content = json.dumps([
            "garbage",
            {"name": "flow_adherence", "score": 0.9},
            42,
        ])
        result = parse_metric_array(content, expected_names=_NAMES, source="x")
        assert len(result) == 3
        assert {m["name"] for m in result} == set(_NAMES)


# ── generate_validated ────────────────────────────────────────────────────────

class TestGenerateValidated:
    async def test_happy_path_calls_generate_once(self):
        llm = AsyncMock()
        llm.generate = AsyncMock(return_value=_resp(_good_array()))

        def parser(content):
            return parse_metric_array(content, expected_names=_NAMES, source="conversation_evaluator")

        metrics, response = await generate_validated(llm, [], parser, temperature=0.0, max_tokens=600)

        assert llm.generate.call_count == 1
        assert len(metrics) == 3
        assert response.content == _good_array()

    async def test_passes_temperature_and_max_tokens_as_kwargs(self):
        llm = AsyncMock()
        llm.generate = AsyncMock(return_value=_resp(_good_array()))

        def parser(content):
            return parse_metric_array(content, expected_names=_NAMES, source="x")

        await generate_validated(llm, [], parser, temperature=0.0, max_tokens=600)

        kwargs = llm.generate.call_args.kwargs
        assert kwargs["temperature"] == 0.0
        assert kwargs["max_tokens"] == 600

    async def test_retries_once_then_succeeds(self):
        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _resp("not json at all"),
            _resp(_good_array()),
        ])

        def parser(content):
            return parse_metric_array(content, expected_names=_NAMES, source="conversation_evaluator")

        metrics, response = await generate_validated(llm, [], parser)

        assert llm.generate.call_count == 2
        assert len(metrics) == 3
        assert metrics[0]["score"] == 0.95

    async def test_retry_appends_correction_message(self):
        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _resp("not json at all"),
            _resp(_good_array()),
        ])

        def parser(content):
            return parse_metric_array(content, expected_names=_NAMES, source="x")

        await generate_validated(llm, [], parser)

        # Second call must include the bad reply + a correction hint.
        second_messages = llm.generate.call_args_list[1].kwargs["messages"]
        assert len(second_messages) == 2
        assert second_messages[0].role == "assistant"
        assert second_messages[0].content == "not json at all"
        assert second_messages[1].role == "user"
        assert "valid JSON array" in second_messages[1].content

    async def test_raises_after_all_attempts_fail(self):
        llm = AsyncMock()
        llm.generate = AsyncMock(return_value=_resp("still not json"))

        def parser(content):
            return parse_metric_array(content, expected_names=_NAMES, source="x")

        with pytest.raises(StructuredOutputError) as exc:
            await generate_validated(llm, [], parser, max_attempts=2)

        assert llm.generate.call_count == 2
        assert exc.value.raw_content == "still not json"


# ── VoiceNaturalnessResponse + parse_voice_naturalness ──────────────────────────

class TestVoiceNaturalnessResponse:
    def test_clamps_score_above_one(self):
        m = VoiceNaturalnessResponse(score=1.7)
        assert m.score == 1.0

    def test_clamps_score_below_zero(self):
        m = VoiceNaturalnessResponse(score=-0.5)
        assert m.score == 0.0

    def test_non_numeric_score_defaults(self):
        m = VoiceNaturalnessResponse(score="abc")
        assert m.score == 0.5

    def test_stringifies_none_reasoning(self):
        m = VoiceNaturalnessResponse(reasoning=None)
        assert m.reasoning == ""


class TestParseVoiceNaturalness:
    def test_parses_valid_object(self):
        result = parse_voice_naturalness(json.dumps({"score": 0.85, "reasoning": "natural"}))
        assert result["score"] == 0.85
        assert result["reasoning"] == "natural"

    def test_strips_code_fence(self):
        content = '```json\n{"score": 0.72, "reasoning": "slightly robotic"}\n```'
        result = parse_voice_naturalness(content)
        assert result["score"] == 0.72

    def test_clamps_score(self):
        result = parse_voice_naturalness(json.dumps({"score": 1.5, "reasoning": "great"}))
        assert result["score"] == 1.0

    def test_raises_on_invalid_json(self):
        with pytest.raises(StructuredOutputError) as exc:
            parse_voice_naturalness("not json")
        assert exc.value.raw_content == "not json"

    def test_raises_on_non_object(self):
        with pytest.raises(StructuredOutputError):
            parse_voice_naturalness(json.dumps([{"score": 0.9}]))


# ── SpecBuilderResponse + parse_scenarios ───────────────────────────────────────

def _scenario(name: str = "happy_path") -> dict:
    return {
        "scenario_type": name,
        "label": "Happy Path",
        "intent": "book a flight",
        "expected_flow": ["Turn 1 — Agent: greets"],
        "expected_tool_calls": [{"name": "search_flights", "required": True}],
        "success_criteria": "Booking confirmed.",
    }


class TestSpecBuilderResponse:
    def test_defaults_label_from_scenario_type(self):
        m = SpecBuilderResponse(scenario_type="silence_timeout")
        assert m.label == "Silence Timeout"

    def test_keeps_explicit_label(self):
        m = SpecBuilderResponse(scenario_type="happy_path", label="My Label")
        assert m.label == "My Label"

    def test_default_lists_are_empty(self):
        m = SpecBuilderResponse()
        assert m.expected_flow == []
        assert m.expected_tool_calls == []


class TestParseScenarios:
    def test_parses_valid_array(self):
        content = json.dumps([_scenario("happy_path"), _scenario("angry_user")])
        result = parse_scenarios(content, scenario_count=6)
        assert len(result) == 2
        assert result[0]["scenario_type"] == "happy_path"
        assert {"scenario_type", "label", "intent", "expected_flow",
                "expected_tool_calls", "success_criteria"} <= set(result[0].keys())

    def test_wraps_single_dict_in_list(self):
        result = parse_scenarios(json.dumps(_scenario()), scenario_count=6)
        assert len(result) == 1
        assert result[0]["scenario_type"] == "happy_path"

    def test_respects_scenario_count(self):
        content = json.dumps([_scenario() for _ in range(6)])
        result = parse_scenarios(content, scenario_count=3)
        assert len(result) == 3

    def test_strips_code_fence(self):
        content = f"```json\n{json.dumps([_scenario()])}\n```"
        result = parse_scenarios(content, scenario_count=6)
        assert result[0]["scenario_type"] == "happy_path"

    def test_recovers_array_with_trailing_prose(self):
        content = json.dumps([_scenario()]) + "\n\nHope this helps!"
        result = parse_scenarios(content, scenario_count=6)
        assert len(result) == 1

    def test_ignores_non_dict_items(self):
        content = json.dumps(["garbage", _scenario(), 42])
        result = parse_scenarios(content, scenario_count=6)
        assert len(result) == 1

    def test_raises_on_invalid_json(self):
        with pytest.raises(StructuredOutputError) as exc:
            parse_scenarios("totally not json", scenario_count=6)
        assert exc.value.raw_content == "totally not json"

    def test_raises_on_empty_array(self):
        with pytest.raises(StructuredOutputError):
            parse_scenarios(json.dumps([]), scenario_count=6)

    def test_raises_when_no_valid_objects(self):
        with pytest.raises(StructuredOutputError):
            parse_scenarios(json.dumps(["only", "strings"]), scenario_count=6)


# ── parse_flow_graph ────────────────────────────────────────────────────────────

def _flow_graph() -> dict:
    return {
        "nodes": [
            {"id": "n1", "description": "Agent greets caller", "required": True},
            {"id": "n2", "description": "Collect origin", "required": True},
        ],
        "edges": [{"from_id": "n1", "to_id": "n2"}],
    }


class TestParseFlowGraph:
    def test_parses_valid_graph(self):
        result = parse_flow_graph(json.dumps(_flow_graph()))
        assert len(result["nodes"]) == 2
        assert len(result["edges"]) == 1

    def test_strips_code_fence(self):
        content = f"```json\n{json.dumps(_flow_graph())}\n```"
        result = parse_flow_graph(content)
        assert len(result["nodes"]) == 2

    def test_raises_on_invalid_json(self):
        with pytest.raises(StructuredOutputError) as exc:
            parse_flow_graph("not json")
        assert exc.value.raw_content == "not json"

    def test_raises_on_structurally_invalid(self):
        # Valid JSON but missing required FlowGraph fields.
        with pytest.raises(StructuredOutputError):
            parse_flow_graph(json.dumps({"foo": "bar"}))


# ── generate_validated with object correction hint ──────────────────────────────

class TestGenerateValidatedObjectHint:
    async def test_object_parser_retries_with_object_hint(self):
        llm = AsyncMock()
        llm.generate = AsyncMock(side_effect=[
            _resp("not json"),
            _resp(json.dumps({"score": 0.8, "reasoning": "ok"})),
        ])

        result, _ = await generate_validated(
            llm, [], parse_voice_naturalness, max_tokens=200,
            correction_hint="Return ONLY a valid JSON object: {error}",
        )

        assert llm.generate.call_count == 2
        assert result["score"] == 0.8
        second_messages = llm.generate.call_args_list[1].kwargs["messages"]
        assert "valid JSON object" in second_messages[1].content
