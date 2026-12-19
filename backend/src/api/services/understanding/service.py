"""Flow Analyzer — builds a semantic FlowGraph from a test requirement.

Pipeline:
  1. Accept TestCaseSpec object (passed from route — no DB read needed)
  2. Use pre-fetched Weaviate transcripts if provided, else search independently
  3. Build LLM prompt with requirement + top-3 transcript excerpts
  4. Parse LLM response into FlowGraph (nodes + edges)
  5. Return flow_graph dict — route handles merge + DB flush after asyncio.gather
"""
import logging

from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import TestCaseSpec
from api.llm.interfaces import LLMInterface, LLMMessage
from api.schemas.evaluation_responses import (
    _CORRECTION_HINT_OBJECT,
    StructuredOutputError,
    generate_validated,
    parse_flow_graph,
)
from api.services.understanding.weaviate_client import WeaviateSearchClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a conversation flow architect for voice AI agent quality assurance.

## How This Graph Is Used
This FlowGraph is consumed by an automated evaluation engine.
required=true nodes are what the evaluator CHECKS FOR — missing them = test failure.
required=false nodes are optional branches the agent MAY take (errors, re-prompts, fallbacks).

## Your Task
Given the test requirement, agent configuration, and production transcript examples, build a
FlowGraph mapping the expected HAPPY PATH plus key optional branches.
Every node must be directly traceable to the agent's actual configuration.

## Hard Constraints
1. OBSERVABLE NODES — Every node must describe one concrete, observable action.
   Node templates:
   - Agent question: "Agent asks caller for [specific slot name]"
   - Tool call: "Agent calls [exact_tool_name]([slot1], [slot2])"
   - Confirmation: "Agent confirms [outcome] to caller"
   - Bad: "Agent collects information" (too vague)
2. TOOL-GROUNDED — Use EXACT tool names from the Enabled Tools list. No invented tools.
3. SILENCE NODES — If silence_timer is configured, add one optional node:
   "Agent re-prompts after [check_customer_timeout]s silence" (required: false)
4. CALL DIRECTION — outbound: node_1 = agent speaks first. inbound: node_1 = caller initiates.
5. REQUIRED vs OPTIONAL:
   - required: true  → skipping this node = evaluation FAIL
   - required: false → conditional branch (error, re-prompt, fallback)
6. MINIMUM NODES — Minimum = max(4, enabled_tool_count + 3).
   Must include at least 1 node per enabled tool.
7. EDGES — Every non-terminal node must have at least one outgoing edge.
   Terminal nodes (call end, task confirmed) have no outgoing edges.
8. GROUNDED — Do not invent flows, tools, or behaviors not in the agent config.
9. STRICT OUTPUT — Return ONLY valid JSON. No markdown. No explanation.
   First character "{", last character "}".

## Output Format
{
  "nodes": [
    {"id": "node_1", "description": "<concrete agent/user action>", "required": true},
    ...
  ],
  "edges": [
    {"from_id": "node_1", "to_id": "node_2", "condition": null},
    {"from_id": "node_3", "to_id": "node_4", "condition": "if caller confirms"},
    ...
  ]
}

## Graph Requirements
- Minimum max(4, enabled_tool_count + 3) nodes
- All required=true nodes form a complete connected path: open → collect slots → tool call → confirm → close
- No orphaned nodes
- Include 1 node per enabled tool
- Include at least 1 optional fallback or re-prompt branch (required=false)"""


class FlowAnalyzerService:
    """Builds a FlowGraph for a TestCaseSpec using Weaviate RAG + LLM.

    Called after SpecBuilderService in the ingest pipeline.
    """

    def __init__(self, llm: LLMInterface, db: AsyncSession) -> None:
        self._llm = llm
        self._db = db
        self._weaviate = WeaviateSearchClient()

    async def analyze(
        self,
        test_case: TestCaseSpec,
        agent_context=None,
        transcripts: list | None = None,
    ) -> dict | None:
        """Build a FlowGraph for the given test case and return it.

        Does NOT write to DB — the route merges scenario and flow results and flushes once
        after asyncio.gather completes.

        Args:
            test_case: TestCaseSpec ORM object (passed from route, no DB read needed).
            transcripts: Pre-fetched Weaviate results shared with SpecBuilder. If None, this
                         method performs its own Weaviate search.

        Returns:
            FlowGraph dict on success ({"nodes": [...], "edges": [...]}), or None on parse failure.
        """
        requirement_text = test_case.raw_requirement

        # 1. Use pre-fetched transcripts if provided, else search Weaviate independently
        if transcripts is None:
            try:
                transcripts = await self._weaviate.search_similar_transcripts(
                    query_text=requirement_text,
                    limit=5,
                )
            except KeyError as exc:
                logger.warning(
                    "FlowAnalyzerService: Weaviate not configured (%s) — proceeding with LLM only",
                    exc,
                )
                transcripts = []

        # 2. Build LLM messages (top 3 transcripts only)
        messages = self._build_messages(requirement_text, transcripts[:3], agent_context=agent_context)

        # 3. Call LLM with structured-output validation: parse the JSON
        #    object into a FlowGraph and retry ONCE on malformed output before
        #    returning None (temperature=0 — deterministic).
        try:
            flow_graph_dict, _ = await generate_validated(
                self._llm,
                messages,
                parse_flow_graph,
                temperature=0.0,
                # flow graphs are compact JSON; 800 tokens is ample.
                max_tokens=800,
                correction_hint=_CORRECTION_HINT_OBJECT,
            )
        except StructuredOutputError as exc:
            logger.error(
                "FlowAnalyzerService: failed to parse LLM response for test_case_id=%s after retry: %s",
                test_case.id, exc,
            )
            return None
        except Exception as exc:
            logger.error(
                "FlowAnalyzerService: LLM call failed for test_case_id=%s: %s",
                test_case.id, exc,
            )
            return None

        logger.info(
            "FlowAnalyzerService: built flow_graph for test_case_id=%s nodes=%d edges=%d",
            test_case.id,
            len(flow_graph_dict.get("nodes", [])),
            len(flow_graph_dict.get("edges", [])),
        )
        return flow_graph_dict

    def _build_messages(
        self,
        requirement_text: str,
        transcripts: list,
        agent_context=None,
    ) -> list[LLMMessage]:
        """Build LLM message list with requirement and up to 3 transcript excerpts."""
        parts = []

        # Agent configuration section (if provided)
        if agent_context is not None:
            agent_section = self._agent_context_section(agent_context)
            if agent_section:
                parts.append(agent_section)

        # Requirement section
        parts.append(f"## TEST REQUIREMENT\n{requirement_text}")

        # Transcript section
        if transcripts:
            excerpt_parts = []
            for i, t in enumerate(transcripts, start=1):
                excerpt = WeaviateSearchClient.parse_turns_to_text(t.turns, max_chars=800)
                excerpt_parts.append(f"--- Example {i} ---\n{excerpt}")
            transcript_section = (
                "## REAL PRODUCTION TRANSCRIPT EXAMPLES\n"
                "(Use these to understand the real conversation rhythm and slot collection order.)\n\n"
                + "\n\n".join(excerpt_parts)
            )
        else:
            transcript_section = (
                "## REAL PRODUCTION TRANSCRIPT EXAMPLES\n"
                "No transcript examples available. "
                "Build the FlowGraph from the requirement alone."
            )
        parts.append(transcript_section)

        parts.append("## YOUR TASK\nBuild the FlowGraph for the HAPPY PATH of this test requirement.\nReturn ONLY the JSON object.")

        user_content = "\n\n".join(parts)

        return [
            LLMMessage(role="system", content=SYSTEM_PROMPT),
            LLMMessage(role="user", content=user_content),
        ]

    @staticmethod
    def _agent_context_section(ctx) -> str:
        """Format agent context into a structured block for the flow prompt."""
        if ctx is None:
            return ""
        lines = ["## AGENT CONFIGURATION"]

        if getattr(ctx, "agent_name", None):
            lines.append(f"Name: {ctx.agent_name}")
        if getattr(ctx, "call_direction", None):
            lines.append(f"Call Direction: {ctx.call_direction}")
        if getattr(ctx, "opening_dialogue", None):
            lines.append(f'Opening Dialogue: "{ctx.opening_dialogue}"')

        silence_timer = getattr(ctx, "silence_timer", None)
        if silence_timer is not None:
            timer_parts = []
            if getattr(silence_timer, "check_customer_timeout", None) is not None:
                timer_parts.append(f"re-prompt after {silence_timer.check_customer_timeout}s")
            if getattr(silence_timer, "hangup_timeout", None) is not None:
                timer_parts.append(f"hang up after {silence_timer.hangup_timeout}s")
            if timer_parts:
                lines.append(f"Silence Timer: {', '.join(timer_parts)}")

        tools = getattr(ctx, "tools", None) or []
        enabled_tools = [t for t in tools if getattr(t, "is_enabled", True)]
        if enabled_tools:
            lines.append("\nEnabled Tools (reference these EXACTLY in tool-call nodes):")
            for i, tool in enumerate(enabled_tools, start=1):
                desc = getattr(tool, "description", None) or getattr(tool, "display_name", None) or "no description"
                lines.append(f"  {i}. {tool.name} — {desc}")

        return "\n".join(lines)
