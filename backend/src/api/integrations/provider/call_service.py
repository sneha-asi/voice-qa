"""Register a web call before dispatching a voice worker."""
from __future__ import annotations

import logging
import os

import aiohttp

logger = logging.getLogger(__name__)


class ProviderCallService:
    """Creates web call records through the provider API before LiveKit dispatch."""

    def __init__(self) -> None:
        self._call_url = os.getenv("PROVIDER_CALL_URL", "").strip()

    def _make_session(self) -> aiohttp.ClientSession:
        return aiohttp.ClientSession()

    async def create_call(
        self, agent_id: str, workspace_id: str
    ) -> dict:
        """Create a web call through the configured endpoint.

        Returns dict with keys: call_id, room_id, user_id, workspace_id.
        Raises RuntimeError if the provider API call fails.
        """
        if not self._call_url:
            raise RuntimeError("PROVIDER_CALL_URL is not set")

        payload = {"agent_id": agent_id, "workspace_id": workspace_id}

        async with self._make_session() as session:
            try:
                async with session.post(
                    self._call_url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        logger.error("provider API call creation returned %d", resp.status)
                        raise RuntimeError(f"provider API returned {resp.status} for call creation")
                    data = await resp.json()
                    logger.info(
                        "Call record created: call_id=%s, room_id=%s",
                        data.get("call_id"), data.get("room_id"),
                    )
                    return data
            except aiohttp.ClientError as exc:
                raise RuntimeError(f"Call registration failed: {exc}") from exc
