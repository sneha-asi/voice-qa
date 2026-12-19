"""Tests for batch simulation runs.

Two layers:
  * BatchRunnerService — start_batch (creates BatchRun + N child runs, dispatches
    each once) and get_batch_status (live bucket counts derived from child runs).
  * Routes — POST /simulation/batch-run and GET /simulation/batch/{id}.

ConversationRunnerService.dispatch_run is patched out in service tests so no real
asyncio task / agent / LLM work happens — start_batch only needs to wire rows and
call dispatch. Route POST tests patch the whole BatchRunnerService (mirrors the
_patch_runner pattern in test_routes_simulation.py); the GET test runs the real
service against the shared in-memory session.
"""
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select

import api.routes.batch as rt
import api.services.simulation.batch as batch_mod
from api.db.models import BatchRun, BatchRunStatus, RunStatus, TestRunSession
from api.schemas.simulation import AgentConfig, VoiceConfig
from api.services.simulation.batch import BatchRunnerService

_AGENT_CONFIG = {"type": "provider_api", "provider_agent_id": "agent-1"}


def _agent_config(provider_agent_id: str = "agent-1") -> AgentConfig:
    return AgentConfig(type="provider_api", provider_agent_id=provider_agent_id)


def _patch_dispatch(monkeypatch):
    """Stub ConversationRunnerService so dispatch_run is a no-op (no real tasks)."""
    instance = MagicMock()
    instance.dispatch_run = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(batch_mod, "ConversationRunnerService", MagicMock(return_value=instance))
    return instance


def _patch_batch_service(monkeypatch, batch_run_id="batch-1", total_queued=2):
    """Patch BatchRunnerService at the route module so start_batch is inert."""
    instance = MagicMock()
    instance.start_batch = AsyncMock(return_value=(batch_run_id, total_queued))
    monkeypatch.setattr(rt, "BatchRunnerService", MagicMock(return_value=instance))
    return instance


# ── Service: start_batch ─────────────────────────────────────────────────────


class TestStartBatch:
    async def test_creates_batch_and_child_runs(self, db_session, make_test_case, monkeypatch):
        runner = _patch_dispatch(monkeypatch)
        tc1 = await make_test_case()
        tc2 = await make_test_case()

        svc = BatchRunnerService(db_session)
        batch_id, total = await svc.start_batch(
            test_case_ids=[tc1.id, tc2.id],
            agent_config=_agent_config(),
            voice_config=VoiceConfig(),
        )

        assert total == 2
        batch = (await db_session.execute(select(BatchRun).where(BatchRun.id == batch_id))).scalar_one()
        assert batch.total_runs == 2
        assert batch.status == BatchRunStatus.running

        runs = (
            await db_session.execute(select(TestRunSession).where(TestRunSession.batch_run_id == batch_id))
        ).scalars().all()
        assert len(runs) == 2
        assert {r.test_case_id for r in runs} == {tc1.id, tc2.id}
        assert all(r.status == RunStatus.pending for r in runs)

        # One dispatch per test case — the single-run engine is reused, not duplicated.
        assert runner.dispatch_run.call_count == 2

    async def test_empty_test_case_ids_raises(self, db_session, monkeypatch):
        _patch_dispatch(monkeypatch)
        svc = BatchRunnerService(db_session)
        with pytest.raises(ValueError, match="must not be empty"):
            await svc.start_batch(
                test_case_ids=[],
                agent_config=_agent_config(),
                voice_config=VoiceConfig(),
            )

    async def test_forwards_created_by_and_agent_id(self, db_session, make_test_case, monkeypatch):
        _patch_dispatch(monkeypatch)
        tc = await make_test_case()

        svc = BatchRunnerService(db_session)
        batch_id, _ = await svc.start_batch(
            test_case_ids=[tc.id],
            agent_config=_agent_config(provider_agent_id="agent-9"),
            voice_config=VoiceConfig(),
            created_by="tester@example.com",
        )

        run = (
            await db_session.execute(select(TestRunSession).where(TestRunSession.batch_run_id == batch_id))
        ).scalar_one()
        assert run.created_by == "tester@example.com"
        assert run.provider_agent_id == "agent-9"
        batch = (await db_session.execute(select(BatchRun).where(BatchRun.id == batch_id))).scalar_one()
        assert batch.agent_id == "agent-9"


# ── Service: get_batch_status ────────────────────────────────────────────────


class TestGetBatchStatus:
    async def test_counts_each_bucket(self, db_session, make_batch, make_run):
        batch = await make_batch(total_runs=4)
        await make_run(batch_run_id=batch.id, status=RunStatus.pending)
        await make_run(batch_run_id=batch.id, status=RunStatus.running)
        await make_run(batch_run_id=batch.id, status=RunStatus.completed)
        await make_run(batch_run_id=batch.id, status=RunStatus.failed)

        svc = BatchRunnerService(db_session)
        status = await svc.get_batch_status(batch.id)

        assert status["queued"] == 1
        assert status["running"] == 1
        assert status["completed"] == 1
        assert status["failed"] == 1
        assert status["total_runs"] == 4
        assert len(status["run_ids"]) == 4
        # Some terminal but not all → still running.
        assert status["status"] == "running"

    async def test_all_terminal_marks_completed(self, db_session, make_batch, make_run):
        batch = await make_batch(total_runs=2)
        await make_run(batch_run_id=batch.id, status=RunStatus.completed)
        await make_run(batch_run_id=batch.id, status=RunStatus.failed)

        svc = BatchRunnerService(db_session)
        status = await svc.get_batch_status(batch.id)

        assert status["status"] == "completed"
        assert status["completed"] == 1
        assert status["failed"] == 1

        refreshed = (await db_session.execute(select(BatchRun).where(BatchRun.id == batch.id))).scalar_one()
        assert refreshed.status == BatchRunStatus.completed
        assert refreshed.completed_runs == 2
        assert refreshed.completed_at is not None

    async def test_all_pending_stays_pending(self, db_session, make_batch, make_run):
        batch = await make_batch(total_runs=2)
        await make_run(batch_run_id=batch.id, status=RunStatus.pending)
        await make_run(batch_run_id=batch.id, status=RunStatus.pending)

        svc = BatchRunnerService(db_session)
        status = await svc.get_batch_status(batch.id)

        assert status["status"] == "pending"
        assert status["queued"] == 2

    async def test_evaluated_run_counts_as_running(self, db_session, make_batch, make_run):
        """awaiting_evaluation / evaluated are mid-flight, not terminal."""
        batch = await make_batch(total_runs=2)
        await make_run(batch_run_id=batch.id, status=RunStatus.awaiting_evaluation)
        await make_run(batch_run_id=batch.id, status=RunStatus.evaluated)

        svc = BatchRunnerService(db_session)
        status = await svc.get_batch_status(batch.id)

        assert status["running"] == 2
        assert status["completed"] == 0
        assert status["status"] == "running"

    async def test_unknown_batch_raises(self, db_session):
        svc = BatchRunnerService(db_session)
        with pytest.raises(ValueError, match="BatchRun not found"):
            await svc.get_batch_status("ghost-batch")


# ── Route: POST /simulation/batch-run ────────────────────────────────────────


class TestPostBatchRun:
    async def test_returns_201_with_batch_id(self, client, monkeypatch, make_test_case):
        _patch_batch_service(monkeypatch, batch_run_id="batch-xyz", total_queued=2)
        tc1 = await make_test_case()
        tc2 = await make_test_case()

        resp = await client.post(
            "/simulation/batch-run",
            json={"test_case_ids": [tc1.id, tc2.id], "agent_config": _AGENT_CONFIG},
        )

        assert resp.status_code == 201
        body = resp.json()
        assert body["batch_run_id"] == "batch-xyz"
        assert body["total_queued"] == 2

    async def test_missing_test_case_returns_404(self, client, monkeypatch, make_test_case):
        _patch_batch_service(monkeypatch)
        tc = await make_test_case()

        resp = await client.post(
            "/simulation/batch-run",
            json={"test_case_ids": [tc.id, "ghost-tc"], "agent_config": _AGENT_CONFIG},
        )

        assert resp.status_code == 404
        body = resp.json()
        assert body["error"]["code"] == "NOT_FOUND"
        assert body["error"]["details"]["missing"] == ["ghost-tc"]

    async def test_user_email_forwarded_to_service(self, client, monkeypatch, make_test_case):
        svc = _patch_batch_service(monkeypatch)
        tc = await make_test_case()

        await client.post(
            "/simulation/batch-run",
            json={"test_case_ids": [tc.id], "agent_config": _AGENT_CONFIG},
            headers={"X-User-Email": "tester@example.com"},
        )

        assert svc.start_batch.await_args.kwargs["created_by"] == "tester@example.com"

    async def test_empty_test_case_ids_returns_422(self, client, monkeypatch):
        _patch_batch_service(monkeypatch)
        resp = await client.post(
            "/simulation/batch-run",
            json={"test_case_ids": [], "agent_config": _AGENT_CONFIG},
        )
        assert resp.status_code == 422

    async def test_missing_agent_config_returns_422(self, client, monkeypatch):
        _patch_batch_service(monkeypatch)
        resp = await client.post("/simulation/batch-run", json={"test_case_ids": ["tc-1"]})
        assert resp.status_code == 422


# ── Route: GET /simulation/batch/{id} ────────────────────────────────────────


class TestGetBatchStatusRoute:
    async def test_returns_live_counts(self, client, make_batch, make_run):
        batch = await make_batch(total_runs=2)
        await make_run(batch_run_id=batch.id, status=RunStatus.completed)
        await make_run(batch_run_id=batch.id, status=RunStatus.running)

        resp = await client.get(f"/simulation/batch/{batch.id}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["batch_run_id"] == batch.id
        assert body["total_runs"] == 2
        assert body["completed"] == 1
        assert body["running"] == 1
        assert len(body["run_ids"]) == 2

    async def test_unknown_batch_returns_404(self, client):
        resp = await client.get("/simulation/batch/ghost-batch")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"
