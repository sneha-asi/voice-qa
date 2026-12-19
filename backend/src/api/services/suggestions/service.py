"""PromptSuggestionService — LLM-powered prompt improvement suggestions."""
import json
import logging
import re

from api.llm.interfaces import LLMInterface, LLMMessage

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior prompt engineer for production conversational voice agents.

Given:
1. The agent's current system prompt
2. Evaluation results showing gaps vs. benchmark targets
3. Metric gap analysis (sorted by largest gap first)

Analyze the failure patterns and generate specific, copy-paste-ready prompt improvement suggestions.

## Output Format
Return ONLY a JSON array of 2-5 suggestions ordered by priority:
[
  {
    "priority": "high" | "medium" | "low",
    "failure_mode": "<one of the failure modes listed below>",
    "suggestion": "<copy-paste-ready text — see format below>",
    "expected_impact": "<metric>: <current_score> → <expected_score>",
    "affected_metrics": ["metric_name_1", "metric_name_2"]
  }
]

## Priority Rules
- high: metric is more than 0.3 below target
- medium: metric is 0.1–0.3 below target
- low: metric is less than 0.1 below target

## suggestion Field Format
Must be copy-paste-ready prompt text. Format:
'Add to [beginning / end / new section titled "<X>"]: "<exact instruction text — minimum 2 sentences>"'
NEVER write vague advice like "improve error handling" or "add silence instructions".
Every suggestion must be a verbatim instruction the agent can follow immediately.

## Known Voice Agent Failure Modes (use these exact strings for failure_mode)
- silence_no_reprompt: agent doesn't re-ask after user silence
- premature_tool_call: tool called before collecting all required slots
- generic_error_response: says "can't do that" without offering a specific alternative
- slot_drift: re-asks for a slot already collected earlier in the call
- tone_escalation_fail: fails to de-escalate a frustrated user
- abrupt_closure: ends the call without confirming outcome to the caller

## Example of a Good Suggestion
{
  "priority": "high",
  "failure_mode": "silence_no_reprompt",
  "suggestion": "Add to end of call handling instructions: \\"If the caller goes silent for more than 3 seconds, ask: 'Are you still there? I want to make sure I can help you.' If there is still no response after a second check, say: 'It seems you may have stepped away. I will try you again later. Goodbye.' and end the call.\\"",
  "expected_impact": "flow_adherence: 0.62 → 0.80",
  "affected_metrics": ["flow_adherence", "outcome_completion"]
}

Return ONLY valid JSON. No markdown, no explanation."""


class PromptSuggestionService:
    """Analyzes evaluation failures and generates prompt improvement suggestions."""

    def __init__(self, llm: LLMInterface) -> None:
        self._llm = llm

    async def generate_suggestions(
        self,
        current_prompt: str,
        metric_results: list[dict],
        target_scores: dict[str, float],
    ) -> list[dict]:
        """Generate prompt improvement suggestions based on eval vs benchmark.

        Returns list of suggestion dicts with priority, failure_mode, suggestion, etc.
        """
        # Build comparison
        gaps = []
        for m in metric_results:
            name = m.get("name", "")
            actual = m.get("score", 0.0)
            target = target_scores.get(name, 0.75)
            gap = target - actual
            if gap > 0:
                gaps.append({
                    "metric": name,
                    "actual": actual,
                    "target": target,
                    "gap": round(gap, 2),
                    "reasoning": m.get("reasoning", ""),
                })

        if not gaps:
            return []  # all benchmarks met

        gaps.sort(key=lambda g: g["gap"], reverse=True)

        user_content = (
            f"## Current System Prompt\n{current_prompt[:3000]}\n\n"
            f"## Evaluation Results vs Benchmark\n{json.dumps(gaps, indent=2)}\n\n"
            "Generate specific prompt improvement suggestions to close these gaps."
        )

        messages = [
            LLMMessage(role="system", content=SYSTEM_PROMPT),
            LLMMessage(role="user", content=user_content),
        ]

        response = await self._llm.generate(
            messages=messages,
            temperature=0.0,
            # suggestions are typically 3–5 bullet points; 800 is enough.
            max_tokens=800,
        )

        return self._parse_response(response.content)

    @staticmethod
    def _parse_response(content: str) -> list[dict]:
        code_block = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
        json_str = code_block.group(1).strip() if code_block else content.strip()

        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.error("PromptSuggestionService: JSON parse failed: %s", e)
            return []

        if not isinstance(parsed, list):
            return []

        return [
            {
                "priority": s.get("priority", "medium"),
                "failure_mode": s.get("failure_mode", ""),
                "suggestion": s.get("suggestion", ""),
                "expected_impact": s.get("expected_impact", ""),
                "affected_metrics": s.get("affected_metrics", []),
            }
            for s in parsed
            if isinstance(s, dict)
        ]
