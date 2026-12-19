"""HTTP/webhook adapter for text-mode agents.

Supports agent_config.type = "http" or "webhook".
10s timeout per turn, 3 retries with 1s→2s→4s exponential backoff.
"""
from __future__ import annotations

import asyncio
import logging

import httpx

from api.schemas.simulation import AgentConfig
from api.services.agent_client.interfaces import AgentAdapter, NormalizedAgentResponse

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_TURN_TIMEOUT = 10.0


class HttpAdapter(AgentAdapter):
    """Generic HTTP/webhook adapter — POSTs messages to agent endpoint."""

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None
        self._config: AgentConfig | None = None

    async def setup(self, agent_config: AgentConfig) -> None:
        self._config = agent_config
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if agent_config.auth_headers:
            headers.update(agent_config.auth_headers)

        self._client = httpx.AsyncClient(headers=headers, timeout=_TURN_TIMEOUT, verify=True)

    async def send_message(
        self, message: str, session_id: str
    ) -> NormalizedAgentResponse:
        if not self._client or not self._config or not self._config.endpoint:
            raise RuntimeError("HttpAdapter.setup() must be called before send_message()")

        payload = {"message": message, "session_id": session_id}
        last_exc: Exception | None = None

        for attempt in range(_MAX_RETRIES):
            backoff = 2 ** attempt  # 1s, 2s, 4s
            try:
                resp = await self._client.post(
                    self._config.endpoint,
                    json=payload,
                    timeout=_TURN_TIMEOUT,
                )
                resp.raise_for_status()
                data = resp.json()
                return NormalizedAgentResponse(
                    message=data.get("message", data.get("text", "")),
                    tool_calls=data.get("tool_calls", []),
                    is_terminal=data.get("is_terminal", False),
                    raw_response=data,
                )
            except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.RequestError) as exc:
                last_exc = exc
                logger.warning(
                    "HTTP agent attempt %d/%d failed: %s", attempt + 1, _MAX_RETRIES, exc
                )
                if attempt < _MAX_RETRIES - 1:
                    await asyncio.sleep(backoff)

        raise RuntimeError(
            f"Agent at {self._config.endpoint} failed after {_MAX_RETRIES} retries: {last_exc}"
        )

    async def teardown(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
