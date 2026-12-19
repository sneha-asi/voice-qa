"""PersonaEngine — LLM-driven simulated caller persona.

Generates realistic opener and reply messages for the simulated user.
All LLM calls go through LLMInterface (never direct SDK imports).
temperature=0.7 — persona needs natural variability (not 0, unlike evaluator).
"""
from __future__ import annotations

import logging
import re
from typing import Any

from api.db.models import ConversationTurn, TurnRole
from api.llm.interfaces import LLMInterface, LLMMessage

logger = logging.getLogger(__name__)

# Mood-specific behaviour instructions injected into the system prompt.
# These override the generic "neutral mood" description to produce distinct,
# realistic caller behaviour for each scenario type.
_MOOD_INSTRUCTIONS: dict[str, str] = {
    "angry": (
        "You are visibly irritated from the very first word. "
        "Use short, clipped sentences. Express frustration naturally — "
        "real angry callers are dismissive and impatient, not melodramatic. "
        "You may eventually cooperate IF the agent handles you well, "
        "but START hostile and stay that way for at least 2-3 turns."
    ),
    "dismissive": (
        "You've done this a hundred times and find it tedious. "
        "Brief, bored, slightly patronizing — as if staying on this call is doing them a favour. "
        "Answers are accurate but minimal. You're not hostile, just thoroughly disengaged."
    ),
    "unresponsive": (
        # Resolved at runtime in _system_prompt() based on simulation_mode
        "__mode_specific__"
    ),
    "vague": (
        "You struggle to give complete answers. Always leave out at least one "
        "key detail. When re-asked, provide a partial answer but still miss something. "
        "Never give a complete, direct answer on the first try."
    ),
    "neutral": "You are calm and direct. Answer questions without unnecessary elaboration.",
    "frustrated": (
        "Something already went wrong before this call. "
        "You want to fix it, but your patience is running out if the agent wastes time. "
        "Mildly impatient — clipped sentences, no small talk, eager to resolve and hang up."
    ),
}


class PersonaEngine:
    """LLM-driven persona that simulates a realistic human caller.

    Consumes a persona_spec dict (from ConversationSpec.persona) and
    generates context-aware responses for each turn of the conversation.

    When agent_system_prompt and voice_silence_timer are provided, the persona
    understands how the agent under test is configured — allowing it to generate
    more intelligent responses that properly test edge cases.
    """

    def __init__(
        self,
        llm: LLMInterface,
        persona_spec: dict[str, Any],
        expected_flow: list[str],
        conversation_goal: str,
        agent_system_prompt: str = "",
        voice_silence_timer: dict | None = None,
        agent_tools: list[dict] | None = None,
        simulation_mode: str = "text",
    ) -> None:
        self._llm = llm
        self._persona = persona_spec
        self._expected_flow = expected_flow
        self._goal = conversation_goal
        self._agent_system_prompt = agent_system_prompt
        self._voice_silence_timer = voice_silence_timer or {}
        self._agent_tools = agent_tools or []
        self._simulation_mode = simulation_mode  # "text" or "voice"

    def _system_prompt(self) -> str:
        name = self._persona.get("name", "a customer")
        mood = self._persona.get("mood", "neutral")
        style = self._persona.get("response_style", "cooperative")
        background = self._persona.get("background", "")
        traits = self._persona.get("traits", [])
        knowledge = self._persona.get("knowledge_base", {})

        traits_str = ", ".join(traits) if traits else "helpful"
        knowledge_str = ""
        if knowledge:
            items = [f"  - {k}: {v}" for k, v in knowledge.items()]
            knowledge_str = "\nFacts you know (only share when directly asked — never volunteer unprompted):\n" + "\n".join(items)

        # Build agent context section from the fetched agent config
        agent_context = ""
        if self._agent_system_prompt:
            # Strip unresolved Mustache template variables ({{var}}) before passing to LLM.
            # Raw {{variable}} tokens in the agent's prompt would otherwise propagate into
            # the CallerAgent's generated messages (e.g. "interview for {{job_title}}").
            prompt_preview = re.sub(r'\{\{[^}]+\}\}', '[variable]', self._agent_system_prompt[:800]).strip()
            agent_context += f"\n\n## Agent you are speaking with\nThe agent's instructions:\n{prompt_preview}"

        if self._voice_silence_timer:
            check_timeout = self._voice_silence_timer.get("check_customer_timeout", 10)
            check_msg = self._voice_silence_timer.get("check_customer_instruction", "Hello? Are you still there?")
            hangup_msg = self._voice_silence_timer.get("hangup_instruction", "")
            agent_context += (
                f"\n\n## Agent silence behaviour (important)\n"
                f"If you go silent for {check_timeout} seconds, the agent will ask: \"{check_msg}\"\n"
                f"After {self._voice_silence_timer.get('check_customer_count', 2)} checks with no response, "
                f"it will say: \"{hangup_msg}\" and hang up.\n"
                f"Always respond promptly — do NOT go silent."
            )

        if self._agent_tools:
            tool_names = [t.get("tool_name", t.get("name", "")) for t in self._agent_tools if t.get("tool_name") or t.get("name")]
            if tool_names:
                agent_context += f"\n\nThe agent has access to these tools: {', '.join(tool_names[:8])}"

        base_prompt = (
            f"You are {name}, a human caller with a {mood} mood and {style} communication style.\n"
            f"Traits: {traits_str}.\n"
            f"Background: {background}\n"
            f"{knowledge_str}\n"
            f"Your goal: {self._goal}\n"
            f"{agent_context}\n\n"
            "Rules:\n"
            "- Stay completely in character — never mention you are an AI or simulation.\n"
            "- IMPORTANT: You are on a PHONE CALL. Keep responses under 15 words UNLESS providing\n"
            "  specific requested data (name, address, date, ID, number) — then up to 25 words.\n"
            "- Real phone callers speak in short bursts — one thought at a time.\n"
            "- Only share facts from your knowledge base when directly asked. Never volunteer them.\n"
            "- Once your goal is fully confirmed by the agent, say a brief farewell ('Okay, thanks. Bye.')\n"
            "  and end naturally. Do not ask more questions after your goal is met.\n"
            "- If you're confused, ask naturally in one short sentence.\n"
            "- Express your mood subtly through word choice, not by narrating it.\n"
            "- NEVER say 'As an AI' or break the fourth wall."
        )

        # Resolve mode-specific unresponsive instruction
        mood_instruction = _MOOD_INSTRUCTIONS.get(mood, "")
        if mood == "unresponsive":
            if self._simulation_mode == "voice":
                mood_instruction = (
                    "You are distracted or unavailable. Do NOT respond when prompted — "
                    "go silent. If you must produce output, say only 'mm' or 'uh'."
                )
            else:
                mood_instruction = (
                    "You are distracted or unavailable. Reply with only '...' or 'mm' or a single "
                    "non-answer syllable. Never provide useful information or answer the question asked."
                )

        if mood_instruction and mood_instruction != "__mode_specific__":
            base_prompt += f"\n\nCritical behaviour — you MUST follow this: {mood_instruction}"

        return base_prompt

    async def generate_opener(self) -> str:
        """Generate the first message for outbound_caller mode.

        The simulated caller speaks first to initiate the conversation.
        """
        system = self._system_prompt()
        instruction = (
            f"Start the conversation. Your goal is: {self._goal}\n"
            "Begin naturally — a brief greeting and your reason for calling. "
            "ONE sentence, under 20 words. Phone call openers are short."
        )
        messages = [LLMMessage(role="system", content=system), LLMMessage(role="user", content=instruction)]
        response = await self._llm.generate(
            messages=messages,
            temperature=0.7,
            max_tokens=50,
        )
        opener = response.content.strip()
        logger.debug("Persona opener generated")
        return opener

    async def generate_reply(self, turns: list[ConversationTurn]) -> str:
        """Generate the caller's next reply based on conversation history.

        Args:
            turns: All turns so far (both user and agent), ordered by turn_index.

        Returns:
            The caller's next message.
        """
        system = self._system_prompt()

        messages: list[LLMMessage] = [LLMMessage(role="system", content=system)]
        for turn in turns:
            role = "assistant" if turn.role == TurnRole.user else "user"
            messages.append(LLMMessage(role=role, content=turn.message))

        # Count user turns so far to find the matching expected_flow step
        user_turn_number = sum(1 for t in turns if t.role == TurnRole.user) + 1

        # Extract user-side steps from expected_flow (e.g. "Turn 2 — User: Says 'I'm busy!'")
        flow_hint = ""
        if self._expected_flow:
            user_steps = [
                step for step in self._expected_flow
                if "user:" in step.lower() or (
                    "user" in step.lower() and "—" in step
                )
            ]
            if 0 < user_turn_number <= len(user_steps):
                flow_hint = (
                    f"\n\nYour behaviour guide for THIS turn "
                    f"(do NOT copy word-for-word — respond naturally to what the agent just "
                    f"said, but match this intent and emotional tone):\n"
                    f"→ {user_steps[user_turn_number - 1]}"
                )

        # Final instruction to generate the next caller response
        messages.append(
            LLMMessage(
                role="user",
                content=(
                    f"What do you say next?{flow_hint}\n\n"
                    "Respond to what the agent JUST SAID above. "
                    "ONE short sentence only, under 15 words. "
                    "Stay in character — match your mood and the behaviour guide above. "
                    "Do NOT copy the guide verbatim — rephrase naturally to fit the agent's actual words. "
                    "Phone calls are brief."
                ),
            )
        )

        response = await self._llm.generate(
            messages=messages,
            temperature=0.7,
            max_tokens=60,
        )
        reply = response.content.strip()
        logger.debug("Persona reply generated at turn %d", len(turns))
        return reply

    def check_termination(
        self,
        agent_text: str,
        turns: list[ConversationTurn],
        tool_calls: list[dict],
        expected_tool_calls: list[dict],
        terminal_keywords: list[str],
    ) -> tuple[bool, str]:
        """Check if the conversation should terminate.

        Returns:
            (should_terminate, reason_str)

        Checks in order:
            1. keyword_match — agent text contains a terminal keyword
            2. tool_call_match — all required tool calls completed
        max_turns and timeout are handled by CallerAgent directly.
        """
        # 1. Keyword match
        lower_text = agent_text.lower()
        for kw in terminal_keywords:
            if kw.lower() in lower_text:
                logger.info("Termination: keyword_match ('%s')", kw)
                return True, f"keyword_match:{kw}"

        # 2. Tool call match — all required expected_tool_calls present with pass status
        if expected_tool_calls:
            required_names = {
                tc["name"] for tc in expected_tool_calls if tc.get("required", True)
            }
            completed_names = {
                tc["tool_name"] for tc in tool_calls
                if tc.get("validation_status") == "pass"
            }
            if required_names and required_names.issubset(completed_names):
                logger.info("Termination: tool_call_match (all required tools called)")
                return True, "tool_call_match"

        return False, ""
