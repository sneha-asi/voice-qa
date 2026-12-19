"""Reports API — GET /reports/{run_id}.

tool calls, and evaluation results into a single response for the frontend.
"""
import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.session import get_db_session
from api.schemas.reporting import ReportResponse
from api.services.reporting.service import ReportGeneratorService

router = APIRouter(prefix="/reports", tags=["reports"])


def _error(status: int, code: str, message: str, request_id: str, details: dict | None = None) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


@router.get("/{run_id}", response_model=ReportResponse)
async def get_report(
    run_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Generate a structured report for a completed run."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

    svc = ReportGeneratorService(db)
    try:
        return await svc.generate_report(run_id)
    except ValueError as exc:
        return _error(404, "NOT_FOUND", str(exc), request_id)
