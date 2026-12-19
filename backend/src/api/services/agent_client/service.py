"""AgentClientService — factory for agent adapters.

Returns the correct AgentAdapter implementation based on agent_config.type.
"""
from __future__ import annotations

from api.schemas.simulation import AgentConfig
from api.services.agent_client.interfaces import AgentAdapter


class AgentClientService:
    """Factory: given AgentConfig.type, return the appropriate adapter.

    Usage:
        svc = AgentClientService()
        adapter = svc.get_adapter(agent_config)
        await adapter.setup(agent_config)
        response = await adapter.send_message(message, session_id)
        await adapter.teardown()
    """

    def get_adapter(self, agent_config: AgentConfig) -> AgentAdapter:
        """Instantiate and return the correct adapter for agent_config.type."""
        if agent_config.type in ("http", "webhook"):
            from api.services.agent_client.http_adapter import HttpAdapter
            return HttpAdapter()

        if agent_config.type == "provider_api":
            from api.integrations.provider.adapter import ProviderAdapter
            return ProviderAdapter()

        if agent_config.type == "livekit":
            # LiveKit voice simulation uses CallerAgent + LiveKitAdapter directly.
            # This path is not reached during voice runs — ConversationRunnerService
            # wires CallerAgent directly. Returning ProviderAdapter as text fallback.
            from api.integrations.provider.adapter import ProviderAdapter
            return ProviderAdapter()

        if agent_config.type == "web_ui":
            # Web UI adapter uses headless browser automation.
            # Not yet implemented — fall back to HTTP adapter as a best-effort.
            from api.services.agent_client.http_adapter import HttpAdapter
            return HttpAdapter()

        raise ValueError(
            f"Unsupported agent_config.type: '{agent_config.type}'. "
            "Must be one of: provider_api, http, webhook, livekit, web_ui."
        )
