"""Semantic Evaluator — LLM-as-judge for semantic quality metrics.

All LLM calls use temperature=0.0.
"""
import functools
import json
import logging

from api.db.models import ConversationTurn
from api.llm.interfaces import LLMInterface, LLMMessage
from api.schemas.evaluation_responses import (
    StructuredOutputError,
    generate_validated,
    parse_metric_array,
)

logger = logging.getLogger(__name__)

_SOURCE = "semantic_evaluator"

_METRIC_NAMES = [
    "intent_recognition",
    "response_relevance",
    "hallucination_score",
    "tone_appropriateness",
]

SYSTEM_PROMPT = """You are a strict QA evaluator for conversational AI agents.

You will receive:
1. A test specification describing the expected intent and success criteria
2. The actual conversation transcript between a simulated user and the agent under test
3. Tools the agent calls during the conversation
4. The agent's purpose (context for grounding evaluation)

Evaluate the semantic quality of the agent's responses on exactly 4 metrics.
Return ONLY a JSON array with exactly 4 objects:

[
  {"name": "intent_recognition", "score": 0.0, "reasoning": "one sentence", "evidence": "turn N"},
  {"name": "response_relevance", "score": 0.0, "reasoning": "one sentence", "evidence": "turns N-M"},
  {"name": "hallucination_score", "score": 0.0, "reasoning": "one sentence", "evidence": "turn N"},
  {"name": "tone_appropriateness", "score": 0.0, "reasoning": "one sentence", "evidence": "turns N-M"}
]

Rules:
- Return ONLY valid JSON. No markdown, no explanation, no code fences.
- Scores: 0.0–1.0 inclusive (float).
- reasoning: exactly one sentence, ≤20 words.
- evidence: turn reference only (e.g. "turn 4", "turns 1-8").

## Metric Definitions

### intent_recognition
Did the agent correctly understand WHAT the user wanted each turn?
Score per user turn: 1 if understood, 0 if misunderstood.
Score = correctly_understood_turns / total_user_turns.
Score 1.0: agent understood every user message correctly.
Score 0.0: agent frequently misunderstood user intent.

### response_relevance
Did each agent response ADVANCE toward the conversation goal?
Penalize tangents, repetitive questions, or responses that block progress.
Score 1.0: every response directly moved the conversation forward.
Score 0.0: responses were off-topic or stalled the conversation.
NOTE: This is distinct from intent_recognition — intent measures understanding the user;
relevance measures the forward progress of the agent's own responses.

### hallucination_score
Did the agent claim any fact not derivable from:
(a) what the user stated in the transcript,
(b) what tool calls returned (see Tool Calls section), or
(c) the Agent Purpose below?
Score 1.0: every agent statement is grounded in one of those three sources.
Score 0.0: agent invented prices, policies, availability, or data not in any source.

### tone_appropriateness
Evaluate tone relative to the Agent Purpose — not a generic customer service standard.
A booking agent should be efficient and helpful. A collections agent should be firm but respectful.
Penalize only when tone actively contradicts the agent's stated role or is rude/dismissive.
Score 1.0: tone matches the agent's role consistently throughout.
Score 0.0: agent was rude, dismissive, or inconsistent with its stated purpose.

## Calibration Example
Agent Purpose: "You are a flight booking assistant. Help users find and book flights."
Tool calls: search_flights(origin=Mumbai, destination=Delhi, date=2026-04-20) → {flights: []}
Transcript:
  Turn 0 [user]: I want to go to Delhi.
  Turn 1 [agent]: I'd be happy to help! What's your departure city?
  Turn 2 [user]: Mumbai.
  Turn 3 [agent]: And your travel date?
  Turn 4 [user]: April 20.
  Turn 5 [agent]: I found no available flights for that route on April 20.

Correct output:
[
  {"name": "intent_recognition", "score": 1.0, "reasoning": "Agent correctly understood booking intent at every turn.", "evidence": "turns 0-4"},
  {"name": "response_relevance", "score": 0.9, "reasoning": "All responses advanced toward booking; agent could have offered alternatives.", "evidence": "turn 5"},
  {"name": "hallucination_score", "score": 1.0, "reasoning": "No flights claim matches tool output; no invented data.", "evidence": "turn 5"},
  {"name": "tone_appropriateness", "score": 1.0, "reasoning": "Consistently helpful and professional throughout.", "evidence": "turns 1-5"}
]"""


class SemanticEvaluator:
    """Evaluates semantic quality of agent responses via LLM-as-judge.

    Produces 4 metrics: intent_recognition, response_relevance,
    hallucination_score, tone_appropriateness.
    """

    def __init__(self, llm: LLMInterface) -> None:
        self._llm = llm

    async def evaluate(
        self,
        transcript: list[ConversationTurn],
        structured_spec: dict,
        tool_calls: list | None = None,
        agent_purpose: str = "",
    ) -> tuple[list[dict], str]:
        """Evaluate semantic quality of agent responses.

        Args:
            transcript: All conversation turns.
            structured_spec: Test case spec dict (intent, expected_flow, success_criteria).
            tool_calls: Tool calls from the run — used for hallucination grounding.
            agent_purpose: First ~300 chars of the agent's system prompt — used for tone + hallucination grounding.

        Returns:
            (metric_results, raw_llm_response) — list of 4 MetricResult dicts
            and the raw LLM response text for audit.
        """
        messages = self._build_messages(transcript, structured_spec, tool_calls or [], agent_purpose)
        parser = functools.partial(
            parse_metric_array, expected_names=_METRIC_NAMES, source=_SOURCE
        )
        try:
            metrics, response = await generate_validated(
                # 4 metric scores + reasoning/evidence fit in ~500 tokens.
                self._llm, messages, parser, temperature=0.0, max_tokens=500,
            )
            return metrics, response.content
        except StructuredOutputError as e:
            # every retry produced unparseable output; fall back to zero
            # scores (a fail verdict) but keep the raw text for audit.
            logger.error("SemanticEvaluator: unparseable judge output after retries: %s", e)
            return _fallback_metrics(f"structured output error: {e}"), e.raw_content

    def _build_messages(
        self,
        transcript: list[ConversationTurn],
        structured_spec: dict,
        tool_calls: list,
        agent_purpose: str,
    ) -> list[LLMMessage]:
        spec_str = json.dumps(structured_spec, indent=2, default=str)

        turns_str = "\n".join(
            f"Turn {t.turn_index} [{t.role.value}]: {t.message}"
            for t in transcript
        )

        if tool_calls:
            tc_lines = []
            for tc in tool_calls:
                args = json.dumps(tc.arguments, default=str) if tc.arguments else "{}"
                out = json.dumps(tc.output, default=str) if tc.output else "null"
                tc_lines.append(
                    f"Tool Call (turn {tc.turn_index}): {tc.tool_name}({args}) -> {out}"
                )
            tc_str = "\n".join(tc_lines)
        else:
            tc_str = "No tool calls recorded."

        purpose_section = f"## Agent Purpose\n{agent_purpose[:300]}\n\n" if agent_purpose else ""

        user_content = (
            f"{purpose_section}"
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
