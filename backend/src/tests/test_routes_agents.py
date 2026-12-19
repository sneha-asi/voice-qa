"""Integration tests for voice agent discovery routes.

GET /agents/provider, GET /agents/provider/{agent_id}.
ProviderAgentService is patched at the route module level — no real Provider API call.
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

import api.routes.agents as mod
from api.schemas.agent import ProviderVoiceAgentConfig


def _patch_service(monkeypatch):
    instance = MagicMock()
    monkeypatch.setattr(mod, "ProviderAgentService", MagicMock(return_value=instance))
    return instance


class TestListProviderAgents:
    async def test_returns_agent_list(self, client, monkeypatch):
        svc = _patch_service(monkeypatch)
        svc.list_agents = AsyncMock(return_value=[
            {"id": "a1", "name": "flight-agent", "status": "active", "call_direction": "outbound", "voice_enabled": True},
            {"id": "a2", "name": "support-agent", "status": "active"},
        ])

        resp = await client.get("/agents/provider", params={"workspace_id": "ws-1"})

        assert resp.status_code == 200
        agents = resp.json()["agents"]
        assert len(agents) == 2
        assert agents[0]["id"] == "a1"
        assert agents[0]["voice_enabled"] is True
        assert agents[1]["voice_enabled"] is False  # default applied

    async def test_runtime_error_returns_502(self, client, monkeypatch):
        svc = _patch_service(monkeypatch)
        svc.list_agents = AsyncMock(side_effect=RuntimeError("Provider unreachable"))

        resp = await client.get("/agents/provider")

        assert resp.status_code == 502
        assert resp.json()["error"]["code"] == "PROVIDER_API_ERROR"


def _full_config() -> ProviderVoiceAgentConfig:
    return ProviderVoiceAgentConfig(
        agent_id="agent-123",
        agent_name="Flight Booking Agent",
        voice_agent_type="VOICE_PIPELINE",
        call_direction="outbound",
    )


class TestGetProviderAgentConfig:
    async def test_returns_config(self, client, monkeypatch):
        svc = _patch_service(monkeypatch)
        svc.get_full_agent_config = AsyncMock(return_value=_full_config())

        resp = await client.get("/agents/provider/agent-123")

        assert resp.status_code == 200
        body = resp.json()
        assert body["agent_id"] == "agent-123"
        assert body["voice_agent_type"] == "VOICE_PIPELINE"

    async def test_invalid_agent_id_returns_400(self, client, monkeypatch):
        # Regex guard rejects non [A-Za-z0-9_-] before any service call.
        _patch_service(monkeypatch)
        resp = await client.get("/agents/provider/bad@id")
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_value_error_returns_400(self, client, monkeypatch):
        svc = _patch_service(monkeypatch)
        svc.get_full_agent_config = AsyncMock(side_effect=ValueError("draft agent not supported"))
        resp = await client.get("/agents/provider/draftAgent")
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_lookup_error_returns_404(self, client, monkeypatch):
        svc = _patch_service(monkeypatch)
        svc.get_full_agent_config = AsyncMock(side_effect=LookupError("agent not found"))
        resp = await client.get("/agents/provider/ghost")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_runtime_error_returns_502(self, client, monkeypatch):
        svc = _patch_service(monkeypatch)
        svc.get_full_agent_config = AsyncMock(side_effect=RuntimeError("provider API down"))
        resp = await client.get("/agents/provider/agent-123")
        assert resp.status_code == 502
        assert resp.json()["error"]["code"] == "PROVIDER_API_ERROR"
