"""BatchRunnerService — dispatch many test runs as one batch.

POST /simulation/batch-run.

Pattern (mirrors ConversationRunnerService.start_run):
  - Create a BatchRun row + one pending TestRunSession per test_case_id.
  - Commit so the background tasks (each opens its own DB session) can read them.
  - Dispatch every run via ConversationRunnerService.dispatch_run — the single-run
    simulation + evaluation engine is reused verbatim, no duplication.
  - Return (batch_run_id, total_queued) immediately.

Progress is NOT incremented by the background tasks (that would race when many
runs finish in the same event loop). Instead get_batch_status derives live counts
from the child sessions and refreshes BatchRun.status / completed_runs on read.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import BatchRun, BatchRunStatus, RunStatus, TestRunSession
from api.schemas.simulation import AgentConfig, VoiceConfig
from api.services.simulation.service import ConversationRunnerService

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


# Maps a child run's RunStatus → the progress bucket reported to the frontend.
_QUEUED = {RunStatus.pending}
_RUNNING = {RunStatus.running, RunStatus.awaiting_evaluation, RunStatus.evaluated}
_COMPLETED = {RunStatus.completed, RunStatus.queued_for_review, RunStatus.reviewed}
_FAILED = {RunStatus.failed}


def _bucket(status: RunStatus) -> str:
    if status in _COMPLETED:
        return "completed"
    if status in _FAILED:
        return "failed"
    if status in _RUNNING:
        return "running"
    return "queued"


class BatchRunnerService:
    """Creates a BatchRun and dispatches one simulation run per test case."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def start_batch(
        self,
        test_case_ids: list[str],
        agent_config: AgentConfig,
        voice_config: VoiceConfig,
        created_by: str | None = None,
        input_variables: dict[str, str] | None = None,
    ) -> tuple[str, int]:
        """Create the batch + child runs, dispatch them, return (batch_run_id, total_queued)."""
        if not test_case_ids:
            raise ValueError("test_case_ids must not be empty")

        batch = BatchRun(
            agent_id=agent_config.provider_agent_id,
            status=BatchRunStatus.pending,
            total_runs=len(test_case_ids),
            completed_runs=0,
            started_at=_now(),
        )
        self._db.add(batch)
        await self._db.flush()
        batch_id = batch.id

        run_ids: list[str] = []
        for tc_id in test_case_ids:
            run = TestRunSession(
                test_case_id=tc_id,
                status=RunStatus.pending,
                agent_config_type=agent_config.type,
                voice_enabled=voice_config.enabled,
                provider_agent_id=agent_config.provider_agent_id,
                created_by=created_by,
                batch_run_id=batch_id,
            )
            self._db.add(run)
            await self._db.flush()
            run_ids.append(run.id)

        batch.status = BatchRunStatus.running

        # Commit so each background task can read its row from a fresh session.
        # Same reasoning as ConversationRunnerService.start_run: create_task() may
        # start before the route's session-dependency commit runs.
        await self._db.commit()

        runner = ConversationRunnerService(self._db)
        for tc_id, run_id in zip(test_case_ids, run_ids):
            runner.dispatch_run(run_id, tc_id, agent_config, voice_config, input_variables or {})

        logger.info(
            "Batch %s started: %d runs queued (agent=%s)",
            batch_id, len(run_ids), agent_config.provider_agent_id,
        )
        return batch_id, len(run_ids)

    async def get_batch_status(self, batch_run_id: str) -> dict:
        """Return live progress for a batch, refreshing the stored status/counts.

        Raises ValueError if the batch does not exist.
        """
        batch = await self._load_batch(batch_run_id)

        result = await self._db.execute(
            select(TestRunSession).where(TestRunSession.batch_run_id == batch_run_id)
        )
        sessions = list(result.scalars().all())

        counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0}
        run_ids: list[str] = []
        for s in sessions:
            run_ids.append(s.id)
            if s.status == RunStatus.awaiting_evaluation and (s.cost_summary or {}).get("agent", {}).get("evaluation_error"):
                counts["failed"] += 1
            else:
                counts[_bucket(s.status)] += 1

        total = len(sessions)
        terminal = counts["completed"] + counts["failed"]

        if total == 0 or terminal >= total:
            batch_status = BatchRunStatus.completed
        elif counts["running"] or terminal:
            batch_status = BatchRunStatus.running
        else:
            batch_status = BatchRunStatus.pending

        # Refresh the stored fields so the row reflects the latest known state.
        batch.status = batch_status
        batch.completed_runs = terminal
        if batch_status == BatchRunStatus.completed and batch.completed_at is None:
            batch.completed_at = _now()
        await self._db.flush()

        return {
            "batch_run_id": batch_run_id,
            "status": batch_status.value,
            "total_runs": batch.total_runs,
            "queued": counts["queued"],
            "running": counts["running"],
            "completed": counts["completed"],
            "failed": counts["failed"],
            "run_ids": run_ids,
        }

    async def _load_batch(self, batch_run_id: str) -> BatchRun:
        result = await self._db.execute(
            select(BatchRun).where(BatchRun.id == batch_run_id)
        )
        batch = result.scalar_one_or_none()
        if batch is None:
            raise ValueError(f"BatchRun not found: {batch_run_id}")
        return batch
