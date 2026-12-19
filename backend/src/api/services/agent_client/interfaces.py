"""Abstract interfaces for agent adapters.

All agent types (HTTP, Provider API, LiveKit) implement AgentAdapter.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from api.schemas.simulation import AgentConfig


class NormalizedAgentResponse(BaseModel):
    """Canonical response from any agent type

    auth_headers are never included here.
    audio_data is in-memory only, never persisted or logged.
    """

    message: str
    tool_calls: list[dict[str, Any]] = []
    is_terminal: bool = False
    raw_response: Any = None
    # Voice mode only — never persisted
    audio_data: bytes | None = None


class AgentAdapter(ABC):
    """Abstract adapter — one implementation per agent type."""

    @abstractmethod
    async def setup(self, agent_config: AgentConfig) -> None:
        """Initialise connection/resources for this agent."""

    @abstractmethod
    async def send_message(
        self, message: str, session_id: str
    ) -> NormalizedAgentResponse:
        """Send a message to the agent and return a normalised response."""

    @abstractmethod
    async def teardown(self) -> None:
        """Release any resources (HTTP sessions, rooms, etc.)."""
