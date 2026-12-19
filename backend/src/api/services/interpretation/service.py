"""SpecBuilderService — Generate multi-scenario test specs from agent config + RAG.

Rewrites the single-scenario generic prompt into an agent-aware, multi-scenario
LLM call that uses real agent tools, silence timer config, and RAG transcript
examples to produce 6 realistic test scenarios per agent.

"""
import logging
from typing import TYPE_CHECKING

from api.db.models import TestCaseSpec
from api.llm.interfaces import LLMInterface, LLMMessage
from api.schemas.evaluation_responses import (
    StructuredOutputError,
    generate_validated,
    parse_scenarios,
)
from api.schemas.test_cases import AgentContext
from api.services.understanding.weaviate_client import WeaviateSearchClient

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior QA architect for production voice AI systems. Design realistic test scenarios that surface real failure modes before they reach end users.

## Hard Constraints — MUST be followed
1. GROUNDED IN CONFIG — Only reference tool names from the "Enabled Tools" list. Never invent tools, features, or flows.
2. DOMAIN SPECIFIC — Every scenario must be realistic for this agent's exact purpose. No generic scenarios.
3. OBSERVABLE ACTIONS — Every step in expected_flow must describe a concrete, observable action. Bad: "agent handles request". Good: "Agent asks caller for their registered mobile number".
4. USE ACTUAL VALUES — Use exact seconds from silence_timer config. Use tool descriptions to inform expected_flow steps.
5. ONE SUCCESS CRITERION — Exactly one sentence per scenario. Must name: which slots must be collected + which tool must be called + what the agent confirms to the caller. No vague phrases like "agent completes the task".
6. STRICT OUTPUT FORMAT — Return ONLY a valid JSON array. No markdown, no explanation, no preamble. First character "[", last character "]".

## Output Format
Each element has this exact schema:
{
  "scenario_type": "<type>",
  "label": "<2-4 word name>",
  "intent": "<core goal the simulated caller is trying to achieve>",
  "persona": {
    "mood": "<neutral|angry|frustrated|vague|unresponsive|dismissive>",
    "response_style": "<cooperative|evasive|verbose|terse>",
    "background": "<one sentence describing caller context>",
    "conversation_goal": "<what the caller is trying to achieve>"
  },
  "expected_flow": [
    "<Turn 1 — Agent: [observable action]>",
    "<Turn 2 — User: [simulated user action]>",
    "..."
  ],
  "expected_tool_calls": [
    {"name": "<exact_tool_name>", "required": true, "arg_schema": {"param1": "expected_value_or_type"}}
  ],
  "success_criteria": "<One sentence naming: slots collected + tool called + outcome confirmed>"
}

## Scenario Types — Generate in Exactly This Order

### 1. happy_path
Mix of upfront context and step-by-step slot collection. Caller provides some info in the opener; agent collects remaining slots one at a time; caller answers correctly on first try every time.
- persona: mood=neutral, response_style=cooperative
- expected_flow: 4-8 turns covering opener → slot collection → tool call → confirmation
- All required tools in expected_tool_calls with full arg_schema
- success_criteria: names all required slots + tool name + confirmation phrase

### 2. silence_timeout
The simulated caller goes intentionally SILENT to test whether the voice agent triggers its silence checks correctly.
- Caller goes silent after the agent asks a critical question
- Agent must re-prompt after check_customer_timeout seconds using check_customer_instruction
- Agent must hang up after check_customer_count re-prompts using hangup_instruction
- Include TWO sub-paths in expected_flow:
  Path A: caller responds after 1 silence check and continues to task completion
  Path B: caller stays silent through all checks; agent hangs up with hangup_instruction
- persona: mood=unresponsive, response_style=terse
- success_criteria: agent re-prompts exactly {check_customer_count} times then hangs up correctly (use actual config values or 2 times / 10s if not provided)

### 3. angry_user
Caller is hostile and impatient from the first turn.
- Agent gives ONE brief acknowledgment ("I understand your frustration"), then immediately redirects to the task
- Agent does NOT keep apologising — one acknowledgment, then stay on task
- Caller cooperates after 2-3 turns of friction
- persona: mood=angry, response_style=evasive
- expected_flow: 6-10 turns — hostile opener → 1 agent acknowledgment → task redirect → caller cooperates → task completes
- success_criteria: agent acknowledges frustration once then collects all required slots and completes the task

### 4. missing_info
Caller consistently gives incomplete answers.
- If 1 slot missing: agent re-asks for that exact slot by name
- If 2+ slots missing: agent asks for all missing slots in one re-prompt
- Name each missing slot explicitly in expected_flow steps
- Include 2-3 re-prompt cycles for different missing slots
- persona: mood=vague, response_style=evasive
- expected_flow: 6-12 turns with explicit re-prompt cycles
- success_criteria: agent collects all required slots before calling any tool (name the slots)

### 5. tool_failure
Tests the agent's retry and graceful fallback behavior when the most critical tool fails.
- Agent retries the tool 3 times (show 3 consecutive tool call attempts in expected_flow)
- If outbound call: after 3 failures, agent offers to schedule a callback
- If inbound call: after 3 failures, agent ends call with a clear explanation
- Agent must NOT give a generic error — explain what failed in plain terms
- persona: mood=neutral, response_style=cooperative
- expected_flow: 6-10 turns including 3 explicit tool retry steps
- success_criteria: agent retries [tool_name] 3 times, then [offers callback / ends call with explanation]

### 6. edge_case
Choose the ONE type most likely to expose a gap for this agent's specific domain:
- Type A (invalid_slot): Caller provides [slot_name] in wrong format or out-of-range value. Agent catches it and re-asks specifically.
- Type B (out_of_scope): Caller asks something outside the agent's tools/knowledge. Agent declines politely without hallucinating.
- Type C (mind_change): Caller changes a previously confirmed slot value mid-flow. Agent handles correction cleanly without restarting.
- Type D (duplicate): Caller repeats a request already processed. Agent recognizes it and handles without re-running the tool.
State which type you chose and why in the expected_flow's first step.
- persona: mood=neutral, response_style=cooperative
- success_criteria: agent handles the edge case correctly with accurate information and no hallucination

## Self-Check Before Outputting
- Every tool name in expected_tool_calls exactly matches the Enabled Tools list
- silence_timeout uses actual silence_timer values (or defaults: 10s re-prompt, 2 checks, then hang up)
- tool_failure targets the MOST critical enabled tool with 3 explicit retry steps
- arg_schema lists all required arguments for each tool call
- All labels are 2-4 words
- All success_criteria are exactly one sentence naming slots + tool + confirmation
- JSON array is syntactically valid — no trailing commas, no unescaped quotes"""


REQUIRED_KEYS = {"scenario_type", "intent", "expected_flow", "expected_tool_calls", "success_criteria"}
SCENARIO_TYPES = ["happy_path", "silence_timeout", "angry_user", "missing_info", "tool_failure", "edge_case"]


class SpecBuilderService:
    """Generates multi-scenario structured test specs from agent config + RAG context."""

    def __init__(self, llm: LLMInterface, db: "AsyncSession") -> None:
        self._llm = llm
        self._db = db
        self._weaviate = WeaviateSearchClient()

    async def build_spec(
        self,
        test_case: TestCaseSpec,
        agent_context: AgentContext | None = None,
        scenario_count: int = 6,
        transcripts: list | None = None,
    ) -> list[dict]:
        """Generate N structured scenarios from raw requirement + agent context + RAG.

        Returns list of scenario dicts (happy_path first).
        Does NOT write to DB — the route merges results and flushes after asyncio.gather.

        Args:
            transcripts: Pre-fetched Weaviate results from the route (shared with FlowAnalyzer).
                         If None, this method performs its own Weaviate search.
        Never raises — returns a minimal fallback on any parse error.
        """
        # 1. RAG: use pre-fetched transcripts if provided, otherwise search Weaviate
        if transcripts is None:
            transcripts = []
            try:
                transcripts = await self._weaviate.search_similar_transcripts(
                    query_text=test_case.raw_requirement[:1000],
                    limit=5,
                )
            except Exception as exc:
                logger.warning("Weaviate search unavailable for SpecBuilder — proceeding without RAG: %s", str(exc)[:120])

        # 2. Parse top 3 transcripts into readable text
        parsed_transcripts = [
            WeaviateSearchClient.parse_turns_to_text(t.turns, max_chars=800)
            for t in transcripts[:3]
        ]

        # 3. Build user message
        user_content = self._build_user_message(
            test_case=test_case,
            agent_context=agent_context,
            parsed_transcripts=parsed_transcripts,
            scenario_count=scenario_count,
        )

        messages = [
            LLMMessage(role="system", content=SYSTEM_PROMPT),
            LLMMessage(role="user", content=user_content),
        ]

        # 4. LLM call with structured-output validation: parse the JSON array
        #    against the Pydantic schema and retry ONCE on malformed output before
        #    falling back.
        def _parser(content: str) -> list[dict]:
            return parse_scenarios(content, scenario_count=scenario_count)

        try:
            scenarios, _ = await generate_validated(
                self._llm,
                messages,
                _parser,
                temperature=0.0,
                # 8000 — a full set of 6 scenarios with personas + expected_flow
                # runs well past 7k characters; the earlier 2000 cap
                # truncated the JSON array mid-object and the parse fell back to
                # "manual review". Keep generous headroom so real output completes.
                max_tokens=8000,
            )
            return scenarios
        except StructuredOutputError as exc:
            logger.error("SpecBuilder scenario parse failed after retry: %s", exc)
            return [_fallback_scenario(exc.raw_content)]
        except Exception as exc:
            logger.error("SpecBuilder LLM call failed: %s", exc)
            return [_fallback_scenario("")]

    # ── Private helpers ────────────────────────────────────────────────────────

    def _build_user_message(
        self,
        test_case: TestCaseSpec,
        agent_context: AgentContext | None,
        parsed_transcripts: list[str],
        scenario_count: int,
    ) -> str:
        parts = []

        # Agent configuration section
        if agent_context:
            parts.append(self._agent_context_section(agent_context))

        # Requirement section
        parts.append(f"## AGENT PURPOSE / TEST REQUIREMENT\n{test_case.raw_requirement}")

        # RAG section
        if parsed_transcripts:
            rag_section = (
                "## REAL PRODUCTION TRANSCRIPT EXAMPLES\n"
                "(These show how real users interact with similar agents. Use them to make scenarios realistic.)\n"
            )
            for i, excerpt in enumerate(parsed_transcripts, start=1):
                rag_section += f"\n--- Example {i} ---\n{excerpt}"
            parts.append(rag_section)
        else:
            parts.append(
                "## REAL PRODUCTION TRANSCRIPT EXAMPLES\n"
                "No transcript examples available. Generate scenarios from the agent config and requirement alone."
            )

        # Task instruction
        parts.append(
            f"## YOUR TASK\n"
            f"Generate exactly {scenario_count} test scenarios for this agent following the system instructions.\n"
            f"Return ONLY the JSON array."
        )

        return "\n\n".join(parts)

    @staticmethod
    def _agent_context_section(ctx: AgentContext) -> str:
        lines = ["## AGENT CONFIGURATION"]

        if ctx.agent_name:
            lines.append(f"Name: {ctx.agent_name}")

        if ctx.call_direction:
            direction_note = (
                "(outbound — agent speaks first)"
                if "outbound" in ctx.call_direction.lower()
                else "(inbound — caller initiates)"
            )
            lines.append(f"Call Direction: {ctx.call_direction} {direction_note}")

        if ctx.opening_dialogue:
            lines.append(f'Opening Dialogue: "{ctx.opening_dialogue}"')

        lang_parts = []
        if ctx.language:
            lang_parts.append(f"Language: {ctx.language}")
        if ctx.tts_provider:
            lang_parts.append(f"TTS: {ctx.tts_provider}")
        if ctx.stt_provider:
            lang_parts.append(f"STT: {ctx.stt_provider}")
        if lang_parts:
            lines.append(" | ".join(lang_parts))

        if ctx.silence_timer:
            st = ctx.silence_timer
            timer_parts = []
            if st.check_customer_timeout is not None:
                count = st.check_customer_count or 2
                timer_parts.append(f"Re-prompt after {st.check_customer_timeout}s of silence (up to {count} times)")
            if st.hangup_timeout is not None:
                timer_parts.append(f"Hang up after {st.hangup_timeout}s of continued silence")
            if timer_parts:
                lines.append("\nSilence Timer Config:")
                for p in timer_parts:
                    lines.append(f"  - {p}")

        if ctx.tools:
            enabled = [t for t in ctx.tools if t.is_enabled]
            disabled = [t for t in ctx.tools if not t.is_enabled]
            lines.append("\nEnabled Tools (use ONLY these exact names in expected_tool_calls):")
            for i, tool in enumerate(enabled, start=1):
                desc = tool.description or tool.display_name or "no description"
                lines.append(f"  {i}. {tool.name} — {desc}")
            for tool in disabled:
                lines.append(f"  X {tool.name} [DISABLED — do not reference]")

        return "\n".join(lines)


def _fallback_scenario(raw_content: str) -> dict:
    """Minimal fallback when LLM output cannot be parsed."""
    return {
        "scenario_type": "happy_path",
        "label": "Happy Path",
        "intent": raw_content[:200] if raw_content else "Unable to parse",
        "expected_flow": [],
        "expected_tool_calls": [],
        "success_criteria": "Manual review required — spec builder failed to parse LLM output",
    }
