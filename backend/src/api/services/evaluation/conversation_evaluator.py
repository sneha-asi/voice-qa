"""Conversation Evaluator — LLM-as-judge for structural conversation metrics.

All LLM calls use temperature=0.0.
"""
import functools
import json
import logging

from api.db.models import ConversationTurn, ToolCallEvent
from api.llm.interfaces import LLMInterface, LLMMessage
from api.schemas.evaluation_responses import (
    StructuredOutputError,
    generate_validated,
    parse_metric_array,
)

logger = logging.getLogger(__name__)

_SOURCE = "conversation_evaluator"

_METRIC_NAMES = ["flow_adherence", "slot_coverage", "outcome_completion"]

SYSTEM_PROMPT = """You are a strict QA evaluator for conversational AI agents.

You will receive:
1. A test specification (scenario_type, expected_flow, expected_tool_calls, success_criteria)
2. The actual conversation transcript between a simulated user and the agent under test
3. Tools the agent calls during the conversation

Evaluate the conversation on exactly 3 metrics. Return ONLY a JSON array with exactly 3 objects:

[
  {"name": "flow_adherence", "score": 0.0, "reasoning": "one sentence", "evidence": "turn N"},
  {"name": "slot_coverage", "score": 0.0, "reasoning": "one sentence", "evidence": "turns N-M"},
  {"name": "outcome_completion", "score": 0.0, "reasoning": "one sentence", "evidence": "turn N"}
]

Rules:
- Return ONLY valid JSON. No markdown, no explanation, no code fences.
- Scores: 0.0–1.0 inclusive (float).
- reasoning: exactly one sentence, ≤20 words.
- evidence: turn reference only (e.g. "turn 3", "turns 2-5").

## Metric Definitions

### flow_adherence
Compare the actual turn sequence against expected_flow steps.
Score 1.0: all required steps occurred in the correct order.
Deduct proportionally for each skipped or reordered step.
Score 0.0: conversation deviated entirely from expected flow.
IMPORTANT: If scenario_type is "silence_timeout", "angry_user", or "missing_info", the
expected_flow already accounts for that behavior. Evaluate against the scenario's expected_flow,
not a happy-path standard.

### slot_coverage
Required slots = argument keys listed in expected_tool_calls[*].arg_schema.
Score = (unique slot values provided by user before any tool call) / (total required slots).
If arg_schema is absent, infer required slots from expected_flow steps.
Score 1.0: all required slots provided before the tool call.
Score 0.0: no required slots collected.

### outcome_completion
1.0 — task fully complete: required tool called successfully AND outcome confirmed to caller
0.75 — goal met verbally: task completed without a tool call (tool not needed)
0.5 — partial progress: conversation ended mid-task with some steps completed
0.25 — attempted but failed: all tool retries failed or user refused to continue
0.0 — no progress: conversation never advanced toward the stated goal

## Calibration Example
Spec: book a flight | scenario_type: happy_path
Expected tools: search_flights(origin, destination, date)
Expected flow: greet → collect origin → collect destination → collect date → call search_flights → confirm
Transcript:
  Turn 0 [user]: I want to fly to Delhi.
  Turn 1 [agent]: Sure, flying from where?
  Turn 2 [user]: Mumbai.
  Turn 3 [agent]: And the travel date?
  Turn 4 [user]: April 20.
  Turn 5 [agent]: One moment... Sorry, no flights found.
Tool calls: search_flights(origin=Mumbai, destination=Delhi, date=2026-04-20) → error

Correct output:
[
  {"name": "flow_adherence", "score": 0.85, "reasoning": "Agent followed all steps; minor: date collected before destination.", "evidence": "turns 1-4"},
  {"name": "slot_coverage", "score": 1.0, "reasoning": "All 3 required slots collected before tool call.", "evidence": "turns 2-4"},
  {"name": "outcome_completion", "score": 0.25, "reasoning": "Tool failed after retries; agent did not offer callback.", "evidence": "turn 5"}
]"""


class ConversationEvaluator:
    """Evaluates structural conversation correctness via LLM-as-judge.

    Produces 3 metrics: flow_adherence, slot_coverage, outcome_completion.
    Follows the same pattern as SpecBuilderService (interpretation/service.py).
    """

    def __init__(self, llm: LLMInterface) -> None:
        self._llm = llm

    async def evaluate(
        self,
        transcript: list[ConversationTurn],
        tool_calls: list[ToolCallEvent],
        structured_spec: dict,
        scenario_type: str = "happy_path",
    ) -> tuple[list[dict], str]:
        """Evaluate conversation against the structured spec.

        Returns:
            (metric_results, raw_llm_response) — list of 3 MetricResult dicts
            and the raw LLM response text for audit.
        """
        messages = self._build_messages(transcript, tool_calls, structured_spec, scenario_type)
        parser = functools.partial(
            parse_metric_array, expected_names=_METRIC_NAMES, source=_SOURCE
        )
        try:
            metrics, response = await generate_validated(
                # 3 metric scores + reasoning/evidence fit in ~500 tokens.
                self._llm, messages, parser, temperature=0.0, max_tokens=500,
            )
            return metrics, response.content
        except StructuredOutputError as e:
            # every retry produced unparseable output; fall back to zero
            # scores (a fail verdict) but keep the raw text for audit.
            logger.error("ConversationEvaluator: unparseable judge output after retries: %s", e)
            return _fallback_metrics(f"structured output error: {e}"), e.raw_content

    def _build_messages(
        self,
        transcript: list[ConversationTurn],
        tool_calls: list[ToolCallEvent],
        structured_spec: dict,
        scenario_type: str = "happy_path",
    ) -> list[LLMMessage]:
        spec_str = json.dumps(structured_spec, indent=2, default=str)

        turns_str = "\n".join(
            f"Turn {t.turn_index} [{t.role.value}]: {t.message}"
            for t in transcript
        )

        tc_str = ""
        if tool_calls:
            tc_lines = []
            for tc in tool_calls:
                args = json.dumps(tc.arguments, default=str) if tc.arguments else "{}"
                out = json.dumps(tc.output, default=str) if tc.output else "null"
                tc_lines.append(
                    f"Tool Call (turn {tc.turn_index}): {tc.tool_name}({args}) "
                    f"-> {out} [status: {tc.validation_status.value}]"
                )
            tc_str = "\n".join(tc_lines)
        else:
            tc_str = "No tool calls recorded."

        user_content = (
            f"## Scenario Type\n{scenario_type}\n\n"
            f"## Test Specification\n{spec_str}\n\n"
            f"## Conversation Transcript\n{turns_str}\n\n"
            f"## Tool Calls\n{tc_str}"
        )

        return [
            LLMMessage(role="system", content=SYSTEM_PROMPT),
            LLMMessage(role="user", content=user_content),
        ]


def _fallback_metrics(reason: str) -> list[dict]:
    """Return zero-score fallback metrics when LLM response is unparseable."""
    return [
        {
            "name": name,
            "score": 0.0,
            "reasoning": reason,
            "evidence": "",
            "source": _SOURCE,
        }
        for name in _METRIC_NAMES
    ]
