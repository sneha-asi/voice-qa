"""ReportGeneratorService — structured per-run report aggregation.

Aggregates run data (transcript, tool calls, evaluation results) into a
single structured response for the frontend dashboard and export.
"""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from api.db.models import EvaluationResult, TestRunSession
from api.services.reporting.billing import adjusted
from api.schemas.reporting import (
    ChartsData,
    MetricScore,
    ReportResponse,
    ReportSummary,
    ToolCallSummary,
)

logger = logging.getLogger(__name__)


class ReportGeneratorService:
    """Generates structured reports for completed simulation runs."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def generate_report(self, run_id: str) -> ReportResponse:
        """Build a full report for a single run.

        Args:
            run_id: TestRunSession UUID.

        Returns:
            ReportResponse with summary, metrics, charts, and optional
            DeepEval/RAGAS/voice metric sections.

        Raises:
            ValueError: If run_id not found.
        """
        result = await self._db.execute(
            select(TestRunSession)
            .where(TestRunSession.id == run_id)
            .options(
                selectinload(TestRunSession.turns),
                selectinload(TestRunSession.tool_calls),
            )
        )
        run = result.scalar_one_or_none()
        if run is None:
            raise ValueError(f"Run {run_id} not found")

        evaluation = await self._fetch_evaluation(run_id)

        summary = ReportSummary(
            total_turns=len(run.turns),
            verdict=evaluation.verdict.value if evaluation else "pending",
            confidence_score=evaluation.confidence_score if evaluation else 0.0,
            voice_enabled=run.voice_enabled,
            agent_config_type=run.agent_config_type,
            started_at=run.started_at,
            completed_at=run.completed_at,
        )

        metrics, metric_scores_map = self._extract_metrics(evaluation)
        tool_timeline = self._extract_tool_timeline(run)

        return ReportResponse(
            economics=((await adjusted(self._db, run)) or {}).get("economics"),
            run_id=run_id,
            summary=summary,
            metrics=metrics,
            deepeval_summary=evaluation.deepeval_results if evaluation else None,
            ragas_summary=evaluation.ragas_results if evaluation else None,
            voice_metrics=evaluation.voice_metrics if evaluation else None,
            charts_data=ChartsData(
                metric_scores=metric_scores_map,
                tool_call_timeline=tool_timeline,
            ),
        )

    async def _fetch_evaluation(self, run_id: str) -> EvaluationResult | None:
        result = await self._db.execute(select(EvaluationResult).where(EvaluationResult.session_id == run_id))
        return result.scalar_one_or_none()

    @staticmethod
    def _extract_metrics(
        evaluation: EvaluationResult | None,
    ) -> tuple[list[MetricScore], dict[str, float]]:
        metrics: list[MetricScore] = []
        scores_map: dict[str, float] = {}
        if evaluation and evaluation.metric_results:
            for m in evaluation.metric_results:
                name = m.get("name", "")
                score = float(m.get("score", 0.0))
                metrics.append(MetricScore(name=name, score=score))
                scores_map[name] = score
        return metrics, scores_map

    @staticmethod
    def _extract_tool_timeline(run: TestRunSession) -> list[ToolCallSummary]:
        return [
            ToolCallSummary(
                turn=tc.turn_index,
                tool=tc.tool_name,
                status=tc.validation_status.value if tc.validation_status else "missing",
            )
            for tc in sorted(run.tool_calls, key=lambda t: t.turn_index)
        ]
