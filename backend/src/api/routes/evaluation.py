"""API routes for evaluation results."""
import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import EvaluationResult
from api.db.session import get_db_session
from api.schemas.evaluation import EvaluationResponse, MetricResultSchema

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


def _error(status: int, code: str, message: str, request_id: str, details: dict | None = None) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


@router.get("/{run_id}", response_model=EvaluationResponse)
async def get_evaluation(
    run_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Get evaluation result for a completed run"""
    request_id = getattr(request.state, "request_id", "unknown")

    result = await db.execute(
        select(EvaluationResult).where(EvaluationResult.session_id == run_id)
    )
    eval_result = result.scalar_one_or_none()

    if eval_result is None:
        return _error(404, "NOT_FOUND", f"No evaluation found for run_id '{run_id}'", request_id)

    metric_schemas = [
        MetricResultSchema(**m) for m in (eval_result.metric_results or [])
    ]

    return EvaluationResponse(
        verdict=eval_result.verdict.value,
        confidence_score=eval_result.confidence_score,
        metric_results=metric_schemas,
        deepeval_results=eval_result.deepeval_results,
        ragas_results=eval_result.ragas_results,
        voice_metrics=eval_result.voice_metrics,
        raw_judge_response=eval_result.raw_judge_response,
    )
