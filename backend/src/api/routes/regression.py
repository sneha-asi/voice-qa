"""Regression & Drift Detection API routes.

POST /regression/run      — run regression comparison
GET  /regression/runs/{run_id}/diff — get drift summary
"""
import logging

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.session import get_db_session
from api.schemas.regression import (
    RunRegressionRequest,
    RegressionRunResponse,
    RegressionDiffResponse,
    SuiteRegressionResponse,
)
from api.services.regression.service import RegressionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/regression", tags=["regression"])
limiter = Limiter(key_func=get_remote_address)


def _error(status: int, code: str, message: str, request_id: str, details: dict | None = None) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


@router.post("/run", response_model=RegressionRunResponse, status_code=201)
@limiter.limit("5/minute")
async def run_regression(
    body: RunRegressionRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Run a regression comparison between a current run and a baseline."""
    request_id = getattr(request.state, "request_id", "")
    svc = RegressionService(db)
    try:
        result = await svc.run_regression(
            current_run_id=body.run_id,
            baseline_run_id=body.baseline_run_id,
        )
        return result
    except ValueError as exc:
        logger.info("Regression not found: %s", exc)
        return _error(404, "NOT_FOUND", "Run not found or no baseline available for comparison.", request_id)
    except Exception as exc:
        logger.exception("Regression run failed: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Regression run failed. Check logs with request_id.", request_id)


@router.get("/runs/{run_id}/diff", response_model=RegressionDiffResponse)
async def get_regression_diff(
    run_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Get the drift summary for a run that has been regression-tested."""
    request_id = getattr(request.state, "request_id", "")
    svc = RegressionService(db)
    try:
        result = await svc.get_diff(run_id)
        return result
    except ValueError as exc:
        logger.info("Regression diff not found: %s", exc)
        return _error(404, "NOT_FOUND", "No regression analysis found for this run.", request_id)
    except Exception as exc:
        logger.exception("Regression diff failed: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Regression diff failed. Check logs with request_id.", request_id)


@router.get("/batch/{batch_run_id}/diff", response_model=SuiteRegressionResponse)
async def get_suite_regression_diff(
    batch_run_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
    baseline_batch_id: str | None = Query(
        None, description="Batch to compare against. Auto-selected (latest prior batch for the agent) if omitted."
    ),
):
    """suite-level drift: every test case in this batch vs a baseline batch."""
    request_id = getattr(request.state, "request_id", "")
    svc = RegressionService(db)
    try:
        result = await svc.run_suite_regression(
            current_batch_id=batch_run_id,
            baseline_batch_id=baseline_batch_id,
        )
        return result
    except ValueError as exc:
        logger.info("Suite regression not found: %s", exc)
        return _error(404, "NOT_FOUND", "Batch not found or no baseline batch available for comparison.", request_id)
    except Exception as exc:
        logger.exception("Suite regression failed: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Suite regression failed. Check logs with request_id.", request_id)
