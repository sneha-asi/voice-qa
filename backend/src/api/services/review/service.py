"""F13: ReviewQueueService — manages low-confidence case review workflow."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from api.db.models import (
    EvaluationResult,
    ReviewCase,
    ReviewStatus,
    TestRunSession,
    RunStatus,
)

logger = logging.getLogger(__name__)

REVIEW_THRESHOLD = 0.70


class ReviewQueueService:
    """Manages the human review queue for uncertain evaluation outcomes."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def list_cases(
        self,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict]:
        """Return review cases sorted by confidence ascending (most uncertain first).

        Args:
            status: Filter by ReviewStatus value. Defaults to 'pending_review'.
            limit: Max results (1-100).
            offset: Pagination offset.

        Returns:
            List of dicts with case + evaluation data.
        """
        stmt = select(ReviewCase).options(selectinload(ReviewCase.session))

        if status:
            status_enum = ReviewStatus(status)
            stmt = stmt.where(ReviewCase.status == status_enum)
        else:
            stmt = stmt.where(ReviewCase.status == ReviewStatus.pending_review)

        stmt = stmt.offset(offset).limit(limit)
        result = await self._db.execute(stmt)
        cases = result.scalars().all()

        response = []
        for case in cases:
            eval_result = await self._db.execute(
                select(EvaluationResult).where(
                    EvaluationResult.session_id == case.session_id
                )
            )
            evaluation = eval_result.scalar_one_or_none()
            response.append({
                "id": case.id,
                "session_id": case.session_id,
                "status": case.status.value,
                "confidence_score": evaluation.confidence_score if evaluation else None,
                "verdict": evaluation.verdict.value if evaluation else None,
                "reviewed_by": case.reviewed_by,
                "reviewed_at": case.reviewed_at.isoformat() if case.reviewed_at else None,
                "override_note": case.override_note,
            })

        response.sort(key=lambda c: c.get("confidence_score") or 0.0)
        return response

    async def submit_decision(
        self,
        case_id: str,
        decision: str,
        note: str | None = None,
        reviewed_by: str | None = None,
    ) -> dict:
        """Record a reviewer's decision on a case.

        Args:
            case_id: ReviewCase UUID.
            decision: 'approved' or 'overridden'.
            note: Optional override explanation.
            reviewed_by: Reviewer identifier.

        Returns:
            Dict with updated status.

        Raises:
            ValueError: If case not found or invalid decision.
        """
        if decision not in ("approved", "overridden"):
            raise ValueError("decision must be 'approved' or 'overridden'")

        result = await self._db.execute(
            select(ReviewCase).where(ReviewCase.id == case_id)
        )
        case = result.scalar_one_or_none()
        if case is None:
            raise ValueError(f"Review case {case_id} not found")

        case.status = (
            ReviewStatus.approved if decision == "approved" else ReviewStatus.overridden
        )
        case.decision = decision
        case.override_note = note
        case.reviewed_by = reviewed_by
        case.reviewed_at = datetime.now(timezone.utc)

        # Transition the parent run to completed (terminal state)
        run_result = await self._db.execute(
            select(TestRunSession).where(TestRunSession.id == case.session_id)
        )
        run = run_result.scalar_one_or_none()
        if run and run.status == RunStatus.queued_for_review:
            run.status = RunStatus.completed

        await self._db.flush()

        logger.info(
            "Review case %s: %s", case_id, decision
        )
        return {"status": case.status.value}

    async def create_review_case(self, session_id: str) -> ReviewCase | None:
        """Auto-create a review case for a run with low confidence.

        Called by EvaluationService when confidence_score < REVIEW_THRESHOLD.
        Idempotent — returns existing case if one already exists.
        """
        existing = await self._db.execute(
            select(ReviewCase).where(ReviewCase.session_id == session_id)
        )
        if existing.scalar_one_or_none():
            return None  # Already queued

        case = ReviewCase(session_id=session_id, status=ReviewStatus.pending_review)
        self._db.add(case)
        await self._db.flush()
        logger.info("Created review case for session %s", session_id)
        return case
