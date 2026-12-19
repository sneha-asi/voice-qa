"""Pydantic v2 schemas for voice agent config.

GET /agents/provider/{agent_id} → ProviderVoiceAgentConfig
Fetches agent prompt, tools, and voice pipeline config from provider API + tools service.
"""

from __future__ import annotations

from pydantic import BaseModel


class ToolDetail(BaseModel):
    """Tool attached to the voice agent — enriched from tools service for external tools."""

    tool_id: str
    tool_type: str  # "external" | "lib"
    name: str | None = None  # e.g. "googlecalendar_list_all_calendar_event"
    display_name: str | None = None  # e.g. "List All Calendar Events"
    description: str | None = None  # e.g. "Returns a collection of all events..."
    is_enabled: bool = True
    is_interruptable: bool = True


class AgentVariable(BaseModel):
    """Dynamic variable configured on the agent — system or input type."""

    key: str
    label: str
    value: str | None = None
    data_type: str
    type: str  # "system" | "input"
    is_pii: bool = False


class VoiceAgentPrompt(BaseModel):
    """System prompt fetched from /voice/prompt/{prompt_id}."""

    prompt_id: str
    prompt: str  # the actual system prompt text
    prompt_type: str  # "base_prompt" | "followup_prompt" | etc.
    opening_dialogue: str | None = None
    opening_type: str | None = None  # "static_message" | etc.


class ProviderVoiceAgentConfig(BaseModel):
    """Full voice agent config assembled from provider API + tools service."""

    agent_id: str
    agent_name: str
    runtime: str = "remote"
    agent_description: str | None = None
    call_direction: str | None = None  # "inbound" | "outbound"
    voice_agent_type: str  # "VOICE_PIPELINE" | etc.
    revision_id: str | None = None
    revision: int | None = None
    prompt_schema_version: str | None = None  # "v1" | "v2"

    # System prompt (fetched via /voice/prompt/{prompt_id})
    system_prompt: VoiceAgentPrompt | None = None

    # Tools (enriched from tools service for external tools)
    tools: list[ToolDetail] = []

    # Voice pipeline config
    llm_config: dict | None = None
    tts_config: dict | None = None
    stt_config: dict | None = None
    vad_config: dict | None = None
    eou_config: dict | None = None

    # Agent behavior
    allow_interruptions: bool = True
    interrupt_speech_duration: float | None = None
    interrupt_min_words: int | None = None
    min_endpointing_delay: float | None = None
    max_endpointing_delay: float | None = None

    # Variables & KB
    agent_variables: list[AgentVariable] = []
    has_knowledge_base: bool = False  # derived from len(kb_config) > 0
    kb_count: int = 0  # number of KBs attached

    # Personality
    personality_config: dict | None = None


class AgentSummary(BaseModel):
    """Minimal agent info for list endpoint"""

    id: str
    name: str
    runtime: str = "remote"
    endpoint: str | None = None
    status: str | None = None
    call_direction: str | None = None
    voice_enabled: bool = False


class AgentListResponse(BaseModel):
    """GET /agents/provider response"""

    agents: list[AgentSummary]
