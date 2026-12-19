"""Pydantic v2 schemas for simulation API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentConfig(BaseModel):
    """Agent connection config."""

    type: Literal["local", "provider_api", "http", "webhook", "livekit", "web_ui"]
    task_name: str = Field(default="", max_length=100)
    build: str = Field(default="v1", min_length=1, max_length=64, pattern=r".*\S.*")
    failure_impact: Literal["auto", "none", "handoff", "callback", "lost_booking", "other_failure"] = "auto"
    telephony: bool = False
    revision_id: str | None = Field(default=None, max_length=36)
    required_tool: str | None = Field(default=None, max_length=120)
    local_prompt: str | None = Field(default=None, max_length=8000)
    endpoint: str | None = None
    provider_agent_id: str | None = None
    workspace_id: str | None = None  # Provider workspace UUID — required for livekit voice runs
    livekit_room: str | None = None
    # inbound_receiver: voice-agent speaks first (default — agent always says opening dialogue)
    # outbound_caller: The simulated caller speaks first (only if agent is configured to wait for user)
    call_direction: Literal["outbound_caller", "inbound_receiver"] = "inbound_receiver"
    # auth_headers: in-memory only, never persisted or logged
    auth_headers: dict[str, str] | None = None

    def safe_dump(self) -> dict:
        """Serialize without auth_headers — safe for DB persistence and logging."""
        return self.model_dump(exclude={"auth_headers"})


class VoiceConfig(BaseModel):
    """Voice simulation config."""

    enabled: bool = False
    stt_provider: str = "sarvam"  # "sarvam" (default — keyed in env) | "azure" | "deepgram" | "openai"
    tts_provider: str = (
        "azure"  # "azure" (default — AZURE_SPEECH_KEY+REGION keyed in env) | "sarvam" | "deepgram" | "openai"
    )
    language: str = "en-IN"
    voice: str = (
        "alloy"  # OpenAI TTS voice (tts_provider="openai"); Azure picks an Indian neural voice by locale; Sarvam uses its own speaker
    )


class SimulationRunRequest(BaseModel):
    """POST /simulation/run"""

    test_case_id: str
    agent_config: AgentConfig
    voice_config: VoiceConfig = Field(default_factory=VoiceConfig)
    input_variables: dict[str, str] = Field(
        default_factory=dict,
        description="Per-run values for voice agent input variables (type='input'). "
        "Forwarded as custom_dynamic_variables_config in LiveKit dispatch metadata.",
    )


class SimulationRunResponse(BaseModel):
    """POST /simulation/run response — returns run_id immediately (async execution)."""

    run_id: str


class TurnResponse(BaseModel):
    """Single conversation turn in the transcript."""

    turn_index: int
    role: str
    message: str
    timestamp: datetime
    latency_ms: int | None = None
    silence_before_ms: int | None = None

    model_config = ConfigDict(from_attributes=True)


class ToolCallResponse(BaseModel):
    """Tool call event recorded during a run."""

    turn_index: int
    tool_name: str
    arguments: dict[str, Any]
    output: dict[str, Any] | None = None
    duration_ms: int | None = None
    validation_status: str

    model_config = ConfigDict(from_attributes=True)


class RunSummary(BaseModel):
    """Summary of a single run for the list endpoint."""

    run_id: str
    test_case_id: str
    status: str
    agent_config_type: str | None = None
    voice_enabled: bool = False
    has_recording: bool = False
    started_at: datetime | None = None
    completed_at: datetime | None = None
    provider_agent_id: str | None = None
    created_by: str | None = None
    # aggregated token usage + estimated USD cost for this run
    cost_summary: dict[str, Any] | None = None

    model_config = ConfigDict(from_attributes=True)


class SimulationRunStatus(BaseModel):
    """GET /simulation/runs/{run_id}"""

    run_id: str
    status: str
    agent_config_type: str | None = None
    voice_enabled: bool = False
    has_recording: bool = False
    started_at: datetime | None = None
    completed_at: datetime | None = None
    test_case_id: str | None = None
    batch_run_id: str | None = None
    provider_agent_id: str | None = None
    transcript: list[TurnResponse] = Field(default_factory=list)
    tool_calls: list[ToolCallResponse] = Field(default_factory=list)
    # aggregated token usage + estimated USD cost for this run
    cost_summary: dict[str, Any] | None = None

    model_config = ConfigDict(from_attributes=True)


class RunListItem(BaseModel):
    """Lightweight run summary for GET /simulation/runs list."""

    run_id: str
    status: str
    test_case_id: str
    agent_config_type: str | None = None
    voice_enabled: bool = False
    started_at: datetime | None = None
    completed_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)
