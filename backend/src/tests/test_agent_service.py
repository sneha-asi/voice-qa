"""Tests for ProviderAgentService and GET /agents/provider/{agent_id}.

Mocks httpx responses for provider API and tools service.
Covers:
  - Full config assembly with prompt + tools
  - Draft agent_id rejected
  - Agent not found → 404
  - Tool fetch failure degrades gracefully
  - Prompt fetch failure → system_prompt is None
  - Lib tools use tool_name directly
"""
from unittest.mock import AsyncMock, patch

import pytest
import httpx

from api.integrations.provider.agent_service import ProviderAgentService

# ── Test data ─────────────────────────────────────────────────────────────────

AGENT_ID = "d5364b66-de53-4024-b843-f04599ac5c24"

VOICE_CONFIG_RESPONSE = {
    "agent_id": AGENT_ID,
    "agent_name": "Inbound test",
    "agent_description": "A test agent",
    "voice_agent_type": "VOICE_PIPELINE",
    "call_direction": "inbound",
    "prompt_schema_version": "v1",
    "system_prompt_id": "prompt-001",
    "tools": [
        {"tool_id": "tool-ext-1", "tool_name": "tool-ext-1", "tool_type": "external", "is_enabled": True, "is_interruptable": True},
        {"tool_id": "tools_lib.scheduler.call_tools.reschedule_tool", "tool_name": "tools_lib.scheduler.call_tools.reschedule_tool", "tool_type": "lib", "is_enabled": True, "is_interruptable": True},
    ],
    "llm_config": {"model": "gpt-4.1-mini", "provider": "openai"},
    "tts_config": {"provider": "elevenlabs", "voice_id": "abc"},
    "stt_config": {"provider": "deepgram", "model": "nova-3"},
    "vad_config": {"provider": "silero"},
    "eou_config": {"provider": "livekit_dm"},
    "allow_interruptions": True,
    "interrupt_speech_duration": 0.5,
    "interrupt_min_words": 2,
    "min_endpointing_delay": 0.5,
    "max_endpointing_delay": 2.0,
    "agent_variables": [
        {"key": "timezone", "label": "Timezone", "value": "Asia/Kolkata", "data_type": "STRING", "type": "system", "is_pii": False},
        {"key": "name", "label": "name", "value": None, "data_type": "STRING", "type": "input", "is_pii": True},
    ],
    "kb_config": [{"knowledge_base_id": "kb-1"}, {"knowledge_base_id": "kb-2"}],
    "personality_config": {"tonality": "neutral"},
}

PROMPT_RESPONSE = {
    "prompt_id": "prompt-001",
    "prompt": "You are a test agent.",
    "prompt_type": "base_prompt",
    "opening_dialogue": "Hello",
    "opening_type": "static_message",
}

TOOL_DETAIL_RESPONSE = {
    "id": "tool-ext-1",
    "name": "googlecalendar_list_all_calendar_event",
    "displayName": "List All Calendar Events",
    "description": "Returns a collection of all events stored in the calendar",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mock_response(status_code: int, json_data: dict | None = None, text: str = "") -> httpx.Response:
    """Build a mock httpx.Response."""
    resp = httpx.Response(
        status_code=status_code,
        json=json_data,
        request=httpx.Request("GET", "https://mock"),
    )
    return resp


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestProviderAgentService:

    @pytest.fixture
    def svc(self):
        svc = ProviderAgentService()
        svc._api_base = "https://agent.example.com"
        svc._tools_base = "https://tools.example.com"
        return svc

    async def test_draft_agent_id_rejected(self, svc):
        with pytest.raises(ValueError, match="Draft agents cannot be tested"):
            await svc.fetch_voice_config(f"{AGENT_ID}-draft")

    async def test_agent_not_found(self, svc):
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(404)
            with pytest.raises(LookupError, match="not found"):
                await svc.fetch_voice_config("nonexistent-id")

    async def test_provider_error(self, svc):
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(500, text="internal error")
            with pytest.raises(RuntimeError, match="provider API returned 500"):
                await svc.fetch_voice_config(AGENT_ID)

    async def test_fetch_voice_config_success(self, svc):
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200, VOICE_CONFIG_RESPONSE)
            result = await svc.fetch_voice_config(AGENT_ID)
            assert result["agent_id"] == AGENT_ID
            assert result["agent_name"] == "Inbound test"

    async def test_fetch_prompt_success(self, svc):
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200, PROMPT_RESPONSE)
            result = await svc.fetch_prompt("prompt-001")
            assert result["prompt"] == "You are a test agent."

    async def test_fetch_prompt_failure_returns_none(self, svc):
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(500)
            result = await svc.fetch_prompt("prompt-001")
            assert result is None

    async def test_fetch_prompt_empty_id_returns_none(self, svc):
        result = await svc.fetch_prompt("")
        assert result is None

    async def test_fetch_tool_detail_success(self, svc):
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200, TOOL_DETAIL_RESPONSE)
            result = await svc.fetch_tool_detail("tool-ext-1")
            assert result["name"] == "googlecalendar_list_all_calendar_event"
            assert result["displayName"] == "List All Calendar Events"

    async def test_fetch_tool_detail_failure_returns_none(self, svc):
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(404)
            result = await svc.fetch_tool_detail("nonexistent")
            assert result is None

    async def test_full_config_assembly(self, svc):
        """Test get_full_agent_config assembles all pieces correctly."""
        async def mock_get(url, **kwargs):
            if "/voice/agent-config/" in str(url):
                return _mock_response(200, VOICE_CONFIG_RESPONSE)
            elif "/voice/prompt/" in str(url):
                return _mock_response(200, PROMPT_RESPONSE)
            elif "/tool/id/" in str(url):
                return _mock_response(200, TOOL_DETAIL_RESPONSE)
            return _mock_response(404)

        with patch("httpx.AsyncClient.get", new_callable=AsyncMock, side_effect=mock_get):
            config = await svc.get_full_agent_config(AGENT_ID)

        # Agent metadata
        assert config.agent_id == AGENT_ID
        assert config.agent_name == "Inbound test"
        assert config.call_direction == "inbound"
        assert config.voice_agent_type == "VOICE_PIPELINE"

        # System prompt
        assert config.system_prompt is not None
        assert config.system_prompt.prompt == "You are a test agent."
        assert config.system_prompt.opening_dialogue == "Hello"

        # Tools
        assert len(config.tools) == 2
        ext_tool = next(t for t in config.tools if t.tool_type == "external")
        assert ext_tool.name == "googlecalendar_list_all_calendar_event"
        assert ext_tool.display_name == "List All Calendar Events"
        assert ext_tool.description == "Returns a collection of all events stored in the calendar"

        lib_tool = next(t for t in config.tools if t.tool_type == "lib")
        assert lib_tool.name == "tools_lib.scheduler.call_tools.reschedule_tool"
        assert lib_tool.display_name == "reschedule_tool"

        # Voice config
        assert config.llm_config["provider"] == "openai"
        assert config.tts_config["provider"] == "elevenlabs"
        assert config.stt_config["provider"] == "deepgram"

        # Behavior
        assert config.allow_interruptions is True
        assert config.interrupt_speech_duration == 0.5

        # Variables
        assert len(config.agent_variables) == 2
        assert config.agent_variables[0].key == "timezone"
        assert config.agent_variables[1].is_pii is True

        # KB
        assert config.has_knowledge_base is True
        assert config.kb_count == 2

        # Personality
        assert config.personality_config == {"tonality": "neutral"}

    async def test_full_config_with_prompt_failure(self, svc):
        """Prompt fetch failure should not fail the whole request."""
        async def mock_get(url, **kwargs):
            if "/voice/agent-config/" in str(url):
                return _mock_response(200, VOICE_CONFIG_RESPONSE)
            elif "/voice/prompt/" in str(url):
                return _mock_response(500)
            elif "/tool/id/" in str(url):
                return _mock_response(200, TOOL_DETAIL_RESPONSE)
            return _mock_response(404)

        with patch("httpx.AsyncClient.get", new_callable=AsyncMock, side_effect=mock_get):
            config = await svc.get_full_agent_config(AGENT_ID)

        assert config.system_prompt is None
        assert config.agent_name == "Inbound test"

    async def test_full_config_with_tool_failure(self, svc):
        """Tool fetch failure should degrade gracefully — tool listed but no name/description."""
        async def mock_get(url, **kwargs):
            if "/voice/agent-config/" in str(url):
                return _mock_response(200, VOICE_CONFIG_RESPONSE)
            elif "/voice/prompt/" in str(url):
                return _mock_response(200, PROMPT_RESPONSE)
            elif "/tool/id/" in str(url):
                return _mock_response(404)
            return _mock_response(404)

        with patch("httpx.AsyncClient.get", new_callable=AsyncMock, side_effect=mock_get):
            config = await svc.get_full_agent_config(AGENT_ID)

        ext_tool = next(t for t in config.tools if t.tool_type == "external")
        assert ext_tool.name is None
        assert ext_tool.display_name is None
        assert ext_tool.tool_id == "tool-ext-1"

    async def test_no_tools_no_kb(self, svc):
        """Agent with no tools and no KB should return empty lists."""
        minimal = {**VOICE_CONFIG_RESPONSE, "tools": [], "kb_config": [], "agent_variables": []}

        async def mock_get(url, **kwargs):
            if "/voice/agent-config/" in str(url):
                return _mock_response(200, minimal)
            elif "/voice/prompt/" in str(url):
                return _mock_response(200, PROMPT_RESPONSE)
            return _mock_response(404)

        with patch("httpx.AsyncClient.get", new_callable=AsyncMock, side_effect=mock_get):
            config = await svc.get_full_agent_config(AGENT_ID)

        assert config.tools == []
        assert config.has_knowledge_base is False
        assert config.kb_count == 0
        assert config.agent_variables == []
