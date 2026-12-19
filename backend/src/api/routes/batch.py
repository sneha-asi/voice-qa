"""API routes for batch simulation runs.

POST /simulation/batch-run        → BatchRunRequest → BatchRunResponse {batch_run_id, total_queued}
GET  /simulation/batch/{batch_id} → BatchStatusResponse {status + per-bucket counts}

Shares the /simulation prefix with routes/simulation.py (FastAPI allows multiple
routers on the same prefix). The batch endpoint dispatches the very same single-run
engine, once per test case.
"""

import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import TestCaseSpec
from api.db.session import get_db_session
from api.schemas.batch import BatchRunRequest, BatchRunResponse, BatchStatusResponse
from api.services.simulation.batch import BatchRunnerService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/simulation", tags=["batch"])
limiter = Limiter(key_func=get_remote_address)


def _error(
    status: int, code: str, message: str, request_id: str, details: dict | None = None
) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


@router.post("/batch-run", response_model=BatchRunResponse, status_code=201)
@limiter.limit("5/minute")
async def start_batch_run(
    body: BatchRunRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> BatchRunResponse:
    """Run one agent config against many test cases (fire-and-forget).

    Returns batch_run_id immediately. Poll GET /simulation/batch/{batch_run_id}.
    """
    request_id = getattr(request.state, "request_id", "unknown")

    from api.routes.simulation import check_local

    invalid = await check_local(body, request_id, db)
    if invalid is not None:
        return invalid
    # Validate every test_case_id exists — fail fast before dispatching anything.
    result = await db.execute(select(TestCaseSpec.id).where(TestCaseSpec.id.in_(body.test_case_ids)))
    found = set(result.scalars().all())
    missing = [tc for tc in body.test_case_ids if tc not in found]
    if missing:
        return _error(  # type: ignore[return-value]
            404,
            "NOT_FOUND",
            "One or more test_case_ids not found",
            request_id,
            details={"missing": missing},
        )

    # Caller identity from X-User-Email header (set by frontend from Google OAuth).
    user_email = request.headers.get("X-User-Email")

    svc = BatchRunnerService(db)
    batch_run_id, total_queued = await svc.start_batch(
        test_case_ids=body.test_case_ids,
        agent_config=body.agent_config,
        voice_config=body.voice_config,
        created_by=user_email,
        input_variables=body.input_variables,
    )

    logger.info(
        "POST /simulation/batch-run → batch_run_id=%s total_queued=%d created_by=%s (request_id=%s)",
        batch_run_id,
        total_queued,
        user_email,
        request_id,
    )
    return BatchRunResponse(batch_run_id=batch_run_id, total_queued=total_queued)


@router.get("/batch/{batch_run_id}", response_model=BatchStatusResponse)
async def get_batch_status(
    batch_run_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> BatchStatusResponse:
    """Live progress for a batch: queued / running / completed / failed counts."""
    request_id = getattr(request.state, "request_id", "unknown")

    svc = BatchRunnerService(db)
    try:
        status = await svc.get_batch_status(batch_run_id)
        return status  # type: ignore[return-value]
    except ValueError as exc:
        logger.info("Batch not found: %s", exc)
        return _error(404, "NOT_FOUND", "Batch run not found.", request_id)  # type: ignore[return-value]
