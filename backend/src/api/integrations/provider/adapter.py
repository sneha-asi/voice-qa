"""Provider API adapter for text-mode agent interaction.

Supports agent_config.type = "provider_api".
Calls POST /conversations/{provider_agent_id}/message on the provider API.
Uses {text, conversation_id} payload — conversation_id tracks multi-turn context.
10s timeout per turn, 3 retries with 1s→2s→4s exponential backoff.
"""
from __future__ import annotations

import asyncio
import logging
import os

import httpx

from api.schemas.simulation import AgentConfig
from api.services.agent_client.interfaces import AgentAdapter, NormalizedAgentResponse

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_TURN_TIMEOUT = 10.0


class ProviderAdapter(AgentAdapter):
    """Provider API adapter — calls POST /conversations/{agent_id}/message."""

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None
        self._config: AgentConfig | None = None
        self._base_url: str = ""
        self._conversation_id: str | None = None

    async def setup(self, agent_config: AgentConfig) -> None:
        self._config = agent_config
        self._base_url = os.getenv("PROVIDER_API_BASE_URL", "").rstrip("/")

        headers: dict[str, str] = {
            "Content-Type": "application/json",
        }
        api_key = os.getenv("PROVIDER_API_KEY", "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        # workspace-id is required for the provider to associate the conversation
        # with the correct workspace — without it, conversations are invisible
        workspace_id = agent_config.workspace_id or os.getenv("PROVIDER_WORKSPACE_ID", "")
        if workspace_id:
            headers["workspace-id"] = workspace_id
        else:
            logger.warning("ProviderAdapter: no workspace-id — conversations may be missing from the workspace")

        if agent_config.auth_headers:
            headers.update(agent_config.auth_headers)

        self._client = httpx.AsyncClient(headers=headers, timeout=_TURN_TIMEOUT, verify=True)

    async def send_message(
        self, message: str, session_id: str
    ) -> NormalizedAgentResponse:
        if not self._client or not self._config:
            raise RuntimeError("ProviderAdapter.setup() must be called before send_message()")
        if not self._config.provider_agent_id:
            raise RuntimeError("agent_config.provider_agent_id is required for type=provider_api")
        if not self._base_url:
            raise RuntimeError("PROVIDER_API_BASE_URL environment variable is not set")

        url = f"{self._base_url}/conversations/{self._config.provider_agent_id}/message"
        payload: dict = {"text": message}
        if self._conversation_id:
            payload["conversation_id"] = self._conversation_id

        last_exc: Exception | None = None

        for attempt in range(_MAX_RETRIES):
            backoff = 2 ** attempt  # 1s, 2s, 4s
            try:
                resp = await self._client.post(url, json=payload, timeout=_TURN_TIMEOUT)
                resp.raise_for_status()
                data = resp.json()

                # Track conversation_id for multi-turn context
                if data.get("conversation_id"):
                    self._conversation_id = str(data["conversation_id"])

                # provider API response: {"message": {"text": "..."}, "conversation_id": "...", "message_id": ...}
                msg = data.get("message", {})
                text = msg.get("text", "") if isinstance(msg, dict) else str(msg)

                return NormalizedAgentResponse(
                    message=text,
                    tool_calls=data.get("tool_calls", []),
                    is_terminal=data.get("is_terminal", data.get("end_of_conversation", False)),
                    raw_response=data,
                )
            except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.RequestError) as exc:
                last_exc = exc
                logger.warning(
                    "Provider API attempt %d/%d failed for agent %s: %s",
                    attempt + 1, _MAX_RETRIES, self._config.provider_agent_id, exc,
                )
                if attempt < _MAX_RETRIES - 1:
                    await asyncio.sleep(backoff)

        raise RuntimeError(
            f"voice agent {self._config.provider_agent_id} failed after {_MAX_RETRIES} retries: {last_exc}"
        )

    async def teardown(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
        self._conversation_id = None
