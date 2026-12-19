"""Integration tests for simulation routes.

GET  /simulation/runs            — list runs (with optional filters)
POST /simulation/run             — start a run (fire-and-forget)
GET  /simulation/runs/{run_id}   — status + transcript + tool_calls

The actual ConversationRunnerService is patched at the route module level so
no real agent/LLM/voice work happens — POST only needs to return a run_id.
List/status read straight from the in-memory DB.
"""
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

import api.routes.simulation as mod
from api.db.models import (
    ConversationTurn,
    RunStatus,
    ToolCallEvent,
    TurnRole,
    ValidationStatus,
)


def _patch_runner(monkeypatch, run_id="run-new"):
    """Patch ConversationRunnerService so start_run returns a fixed run_id."""
    instance = MagicMock()
    instance.start_run = AsyncMock(return_value=run_id)
    monkeypatch.setattr(mod, "ConversationRunnerService", MagicMock(return_value=instance))
    return instance


_AGENT_CONFIG = {"type": "provider_api", "provider_agent_id": "agent-1"}


class TestListRuns:
    async def test_lists_runs(self, client, make_run):
        await make_run(test_case_id="tc-a")
        await make_run(test_case_id="tc-b")

        resp = await client.get("/simulation/runs")

        assert resp.status_code == 200
        runs = resp.json()
        assert len(runs) == 2
        assert {r["test_case_id"] for r in runs} == {"tc-a", "tc-b"}
        assert all("run_id" in r and "status" in r for r in runs)

    async def test_empty_returns_empty_list(self, client):
        resp = await client.get("/simulation/runs")
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_filters_by_created_by(self, client, make_run):
        await make_run(test_case_id="tc-mine", created_by="tester@example.com")
        await make_run(test_case_id="tc-theirs", created_by="other@example.com")

        resp = await client.get("/simulation/runs", params={"created_by": "tester@example.com"})

        assert resp.status_code == 200
        runs = resp.json()
        assert len(runs) == 1
        assert runs[0]["test_case_id"] == "tc-mine"

    async def test_filters_by_agent_id(self, client, make_run):
        await make_run(test_case_id="tc-x", provider_agent_id="agent-7")
        await make_run(test_case_id="tc-y", provider_agent_id="agent-9")

        resp = await client.get("/simulation/runs", params={"agent_id": "agent-7"})

        assert resp.status_code == 200
        runs = resp.json()
        assert len(runs) == 1
        assert runs[0]["provider_agent_id"] == "agent-7"


class TestStartRun:
    async def test_start_returns_201_with_run_id(self, client, monkeypatch, make_test_case):
        _patch_runner(monkeypatch, run_id="run-123")
        tc = await make_test_case(raw_requirement="Book a flight")

        resp = await client.post(
            "/simulation/run",
            json={"test_case_id": tc.id, "agent_config": _AGENT_CONFIG},
        )

        assert resp.status_code == 201
        assert resp.json()["run_id"] == "run-123"

    async def test_unknown_test_case_returns_404(self, client, monkeypatch):
        _patch_runner(monkeypatch)
        resp = await client.post(
            "/simulation/run",
            json={"test_case_id": "ghost-tc", "agent_config": _AGENT_CONFIG},
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_user_email_header_forwarded_to_service(self, client, monkeypatch, make_test_case):
        svc = _patch_runner(monkeypatch)
        tc = await make_test_case()

        await client.post(
            "/simulation/run",
            json={"test_case_id": tc.id, "agent_config": _AGENT_CONFIG},
            headers={"X-User-Email": "tester@example.com"},
        )

        # The caller identity from the header must reach the runner.
        assert svc.start_run.await_args.kwargs["created_by"] == "tester@example.com"

    async def test_missing_agent_config_returns_422(self, client, monkeypatch):
        _patch_runner(monkeypatch)
        resp = await client.post("/simulation/run", json={"test_case_id": "tc-1"})
        assert resp.status_code == 422


class TestGetRun:
    async def test_returns_status_with_transcript_and_tool_calls(self, client, db_session, make_run):
        run = await make_run(test_case_id="tc-detail", status=RunStatus.completed)
        ts = datetime.now(timezone.utc)
        db_session.add_all([
            ConversationTurn(session_id=run.id, turn_index=0, role=TurnRole.user, message="I want to book a flight", timestamp=ts),
            ConversationTurn(session_id=run.id, turn_index=1, role=TurnRole.agent, message="Sure, from where?", timestamp=ts, latency_ms=340),
            ToolCallEvent(
                session_id=run.id, turn_index=2, tool_name="search_flights",
                arguments={"origin": "BOM"}, output={"flights": []},
                duration_ms=820, validation_status=ValidationStatus.pass_,
            ),
        ])
        await db_session.flush()

        resp = await client.get(f"/simulation/runs/{run.id}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["run_id"] == run.id
        assert body["status"] == "completed"
        assert len(body["transcript"]) == 2
        assert body["transcript"][0]["role"] == "user"
        assert body["transcript"][1]["latency_ms"] == 340
        assert len(body["tool_calls"]) == 1
        assert body["tool_calls"][0]["tool_name"] == "search_flights"
        assert body["tool_calls"][0]["validation_status"] == "pass"

    async def test_run_with_no_turns_returns_empty_transcript(self, client, make_run):
        run = await make_run(status=RunStatus.running)
        resp = await client.get(f"/simulation/runs/{run.id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["transcript"] == []
        assert body["tool_calls"] == []

    async def test_unknown_run_returns_404(self, client):
        resp = await client.get("/simulation/runs/ghost-run")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"


class TestGetRecording:
    async def test_unknown_run_returns_404(self, client):
        resp = await client.get("/simulation/runs/ghost/recording")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_non_voice_run_returns_400(self, client, make_run):
        run = await make_run(voice_enabled=False)
        resp = await client.get(f"/simulation/runs/{run.id}/recording")
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_voice_run_with_no_file_returns_404(self, client, make_run):
        # Voice run but no recording captured yet → file absent → 404.
        run = await make_run(voice_enabled=True)
        resp = await client.get(f"/simulation/runs/{run.id}/recording")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"


class TestObserveToken:
    async def test_unknown_run_returns_404(self, client):
        resp = await client.get("/simulation/runs/ghost/observe")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_non_voice_run_returns_404(self, client, make_run):
        run = await make_run(voice_enabled=False, status=RunStatus.running)
        resp = await client.get(f"/simulation/runs/{run.id}/observe")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_inactive_run_returns_409(self, client, make_run):
        # Voice run, but already completed → not observable.
        run = await make_run(voice_enabled=True, status=RunStatus.completed)
        resp = await client.get(f"/simulation/runs/{run.id}/observe")
        assert resp.status_code == 409
        assert resp.json()["error"]["code"] == "INVALID_STATE"

    async def test_livekit_not_configured_returns_503(self, client, monkeypatch, make_run):
        # Active voice run, but LiveKit env not set → 503 (deterministic via delenv).
        for var in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
            monkeypatch.delenv(var, raising=False)
        run = await make_run(voice_enabled=True, status=RunStatus.running)
        resp = await client.get(f"/simulation/runs/{run.id}/observe")
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "LIVEKIT_NOT_CONFIGURED"
