"""ProviderAgentService — fetches voice agent config, prompt, and tools from the provider.

API chain:
  1. GET /voice/agent-config/{agent_id}    (provider API)  → voice config, tool IDs, system_prompt_id
  2. GET /voice/prompt/{prompt_id}          (provider API)  → actual system prompt text
  3. GET /tool/id/{tool_id}                (tools API) → tool name, displayName, description

Rule: agent_id ending in '-draft' is rejected — only published agents can be tested.
"""
from __future__ import annotations

import asyncio
import logging
import os

import httpx

from api.schemas.agent import (
    AgentVariable,
    ProviderVoiceAgentConfig,
    ToolDetail,
    VoiceAgentPrompt,
)

logger = logging.getLogger(__name__)


def _ssl_verify() -> bool:
    return True


class ProviderAgentService:
    """Fetches and assembles a voice agent's full configuration."""

    def __init__(self) -> None:
        self._api_base = os.getenv("PROVIDER_API_BASE_URL", "").rstrip("/")
        self._tools_base = os.getenv(
            "PROVIDER_TOOLS_BASE_URL", ""
        ).rstrip("/")

    # ------------------------------------------------------------------
    # List agents
    # ------------------------------------------------------------------

    async def list_agents(self, workspace_id: str | None = None) -> list[dict]:
        """List VOICE agents from the provider platform filtered by workspace.

        Calls GET /agent/list?agent_type=VOICE with workspace-id header on provider API.
        Returns a normalized list: [{ id, name, call_direction, status, voice_enabled }]

        workspace_id is required to scope results to a specific workspace.
        Falls back to the PROVIDER_WORKSPACE_ID env var if not provided.

        Raises RuntimeError on API failure.
        """
        if not self._api_base:
            from api.integrations.local.runtime import catalog
            return catalog()

        # Resolve workspace: caller-provided takes priority over env default
        ws_id = workspace_id or os.getenv("PROVIDER_WORKSPACE_ID", "")
        api_key = os.getenv("PROVIDER_API_KEY", "")

        headers: dict[str, str] = {"accept": "application/json"}
        if api_key:
            headers["X-API-Key"] = api_key
        if ws_id:
            headers["workspace-id"] = ws_id

        url = f"{self._api_base}/agent/list"
        params = {"limit": "100", "offset": "0", "sort_field": "created_at", "sort_order": "desc"}

        try:
            async with httpx.AsyncClient(verify=_ssl_verify(), timeout=15) as client:
                resp = await client.get(url, headers=headers, params=params)
                if resp.status_code >= 400:
                    logger.error("provider API list_agents returned %d", resp.status_code)
                    raise RuntimeError(f"provider API returned {resp.status_code} for agent listing")
                data = resp.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Provider API unreachable: {exc}") from exc

        # /agent/list wraps results in {"data": [...]} or {"agents": [...]}
        if isinstance(data, list):
            agents_raw = data
        else:
            agents_raw = data.get("data", data.get("agents", [])) or []

        # Normalize and filter — all results from /agent/list?agent_type=VOICE are voice agents
        return [
            {
                "id": a.get("agent_id", a.get("id", "")),
                "name": a.get("agent_name", a.get("name", "")),
                # Normalize call_direction to lowercase (provider API returns OUTBOUND/INBOUND)
                "call_direction": (a.get("call_direction") or "outbound").lower(),
                "status": (a.get("status") or "ACTIVE").upper(),
                "voice_enabled": True,  # all results are voice agents
            }
            for a in agents_raw
            if isinstance(a, dict)
            and not str(a.get("agent_id", a.get("id", ""))).endswith("-draft")
        ]

    async def fetch_silence_timer(self, agent_id: str) -> dict:
        """Fetch the agent's silence timer config from provider API.

        Returns dict with: check_customer_count, check_customer_timeout,
        check_customer_instruction, hangup_timeout, hangup_instruction.
        Returns empty dict on failure (non-fatal — caller falls back to defaults).
        """
        if not self._api_base:
            return {}
        url = f"{self._api_base}/voice/silence-timer/agent/{agent_id}"
        try:
            async with httpx.AsyncClient(verify=_ssl_verify(), timeout=10) as client:
                resp = await client.get(url, headers={"accept": "application/json"})
                if resp.status_code >= 400:
                    logger.warning("Silence timer fetch returned %d for agent %s", resp.status_code, agent_id)
                    return {}
                return resp.json()
        except httpx.HTTPError as exc:
            logger.warning("Silence timer fetch failed for agent %s: %s", agent_id, exc)
            return {}

    async def fetch_voice_config(self, agent_id: str) -> dict:
        """Fetch voice agent config from provider API.

        Raises ValueError for draft agent_id, RuntimeError on API failure.
        """
        if agent_id.endswith("-draft"):
            raise ValueError(
                f"Draft agents cannot be tested — remove '-draft' suffix from '{agent_id}'"
            )

        if not self._api_base:
            raise RuntimeError("PROVIDER_API_BASE_URL is not set")

        url = (
            f"{self._api_base}/voice/agent-config/{agent_id}"
            "?fetch_workflow=false&include_tool_metadata=false"
        )

        async with httpx.AsyncClient(verify=_ssl_verify(), timeout=15) as client:
            resp = await client.get(url, headers={"accept": "application/json"})
            if resp.status_code == 404:
                raise LookupError(f"Voice agent '{agent_id}' not found on provider API")
            if resp.status_code >= 400:
                logger.error("provider API voice config returned %d", resp.status_code)
                raise RuntimeError(f"provider API returned {resp.status_code} for agent '{agent_id}'")
            return resp.json()

    async def fetch_prompt(self, prompt_id: str) -> dict | None:
        """Fetch system prompt text from provider API. Returns None on failure."""
        if not prompt_id:
            return None

        url = f"{self._api_base}/voice/prompt/{prompt_id}"

        try:
            async with httpx.AsyncClient(verify=_ssl_verify(), timeout=10) as client:
                resp = await client.get(url, headers={"accept": "application/json"})
                if resp.status_code >= 400:
                    logger.warning("Failed to fetch prompt %s: %s", prompt_id, resp.status_code)
                    return None
                return resp.json()
        except httpx.HTTPError as exc:
            logger.warning("Prompt fetch failed for %s: %s", prompt_id, exc)
            return None

    async def fetch_tool_detail(self, tool_id: str) -> dict | None:
        """Fetch tool name/description from tools service. Returns None on failure."""
        if not self._tools_base:
            return None
        url = f"{self._tools_base}/tool/id/{tool_id}"

        try:
            async with httpx.AsyncClient(verify=_ssl_verify(), timeout=10) as client:
                resp = await client.get(url, headers={"accept": "application/json"})
                if resp.status_code >= 400:
                    logger.warning("Failed to fetch tool %s: %s", tool_id, resp.status_code)
                    return None
                return resp.json()
        except httpx.HTTPError as exc:
            logger.warning("Tool detail fetch failed for %s: %s", tool_id, exc)
            return None

    # ------------------------------------------------------------------
    # Assembler
    # ------------------------------------------------------------------

    async def get_full_agent_config(self, agent_id: str) -> ProviderVoiceAgentConfig:
        """Fetch and assemble the full voice agent config.

        1. Fetch voice config from provider API
        2. Fetch system prompt by system_prompt_id
        3. Fetch tool details concurrently for external tools
        4. Assemble into ProviderVoiceAgentConfig
        """
        if not self._api_base:
            from api.integrations.local.runtime import settings
            return ProviderVoiceAgentConfig(**settings(agent_id))

        # Step 1: voice config
        raw = await self.fetch_voice_config(agent_id)

        # Step 2: system prompt
        prompt_id = raw.get("system_prompt_id")
        prompt_data = await self.fetch_prompt(prompt_id) if prompt_id else None

        system_prompt = None
        if prompt_data:
            system_prompt = VoiceAgentPrompt(
                prompt_id=prompt_data["prompt_id"],
                prompt=prompt_data["prompt"],
                prompt_type=prompt_data.get("prompt_type", "base_prompt"),
                opening_dialogue=prompt_data.get("opening_dialogue"),
                opening_type=prompt_data.get("opening_type"),
            )

        # Step 3: enrich tools
        raw_tools = raw.get("tools") or []
        tools = await self._enrich_tools(raw_tools)

        # Step 4: map agent variables
        raw_vars = raw.get("agent_variables") or []
        agent_variables = [
            AgentVariable(
                key=v["key"],
                label=v["label"],
                value=v.get("value"),
                data_type=v.get("data_type", "STRING"),
                type=v.get("type", "system"),
                is_pii=v.get("is_pii", False),
            )
            for v in raw_vars
        ]

        # Step 5: assemble
        kb_config = raw.get("kb_config") or []

        return ProviderVoiceAgentConfig(
            agent_id=raw["agent_id"],
            agent_name=raw.get("agent_name", ""),
            agent_description=raw.get("agent_description"),
            call_direction=raw.get("call_direction"),
            voice_agent_type=raw.get("voice_agent_type", "VOICE_PIPELINE"),
            prompt_schema_version=raw.get("prompt_schema_version"),
            system_prompt=system_prompt,
            tools=tools,
            llm_config=raw.get("llm_config"),
            tts_config=raw.get("tts_config"),
            stt_config=raw.get("stt_config"),
            vad_config=raw.get("vad_config"),
            eou_config=raw.get("eou_config"),
            allow_interruptions=raw.get("allow_interruptions", True),
            interrupt_speech_duration=raw.get("interrupt_speech_duration"),
            interrupt_min_words=raw.get("interrupt_min_words"),
            min_endpointing_delay=raw.get("min_endpointing_delay"),
            max_endpointing_delay=raw.get("max_endpointing_delay"),
            agent_variables=agent_variables,
            has_knowledge_base=len(kb_config) > 0,
            kb_count=len(kb_config),
            personality_config=raw.get("personality_config"),
        )

    async def _enrich_tools(self, raw_tools: list[dict]) -> list[ToolDetail]:
        """Fetch details for external tools concurrently; lib tools use name directly."""
        external_tools = [t for t in raw_tools if t.get("tool_type") == "external"]
        lib_tools = [t for t in raw_tools if t.get("tool_type") != "external"]

        # Fetch external tool details concurrently
        detail_results: list[dict | None] = []
        if external_tools:
            detail_results = await asyncio.gather(
                *[self.fetch_tool_detail(t["tool_id"]) for t in external_tools]
            )

        tools: list[ToolDetail] = []

        # External tools — enriched from tools service
        for raw_tool, detail in zip(external_tools, detail_results):
            tools.append(
                ToolDetail(
                    tool_id=raw_tool["tool_id"],
                    tool_type="external",
                    name=detail.get("name") if detail else None,
                    display_name=detail.get("displayName") if detail else None,
                    description=detail.get("description") if detail else None,
                    is_enabled=raw_tool.get("is_enabled", True),
                    is_interruptable=raw_tool.get("is_interruptable", True),
                )
            )

        # Lib tools — use tool_name as the name directly
        for raw_tool in lib_tools:
            tool_name = raw_tool.get("tool_name", raw_tool.get("tool_id", ""))
            tools.append(
                ToolDetail(
                    tool_id=raw_tool["tool_id"],
                    tool_type="lib",
                    name=tool_name,
                    display_name=tool_name.rsplit(".", 1)[-1] if "." in tool_name else tool_name,
                    description=None,
                    is_enabled=raw_tool.get("is_enabled", True),
                    is_interruptable=raw_tool.get("is_interruptable", True),
                )
            )

        return tools
