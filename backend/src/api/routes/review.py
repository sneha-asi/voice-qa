"""F13: Review Queue API."""

import uuid
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.session import get_db_session
from api.services.review.service import ReviewQueueService

router = APIRouter(prefix="/review", tags=["review"])
limiter = Limiter(key_func=get_remote_address)


def _error(
    status: int, code: str, message: str, request_id: str, details: dict | None = None
) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


class ReviewCaseResponse(BaseModel):
    id: str
    session_id: str
    status: str
    confidence_score: Optional[float] = None
    verdict: Optional[str] = None
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None
    override_note: Optional[str] = None


class DecisionRequest(BaseModel):
    decision: Literal["approved", "overridden"]
    note: Optional[str] = None


@router.get("/queue", response_model=list[ReviewCaseResponse])
async def get_review_queue(
    request: Request,
    db: AsyncSession = Depends(get_db_session),
    limit: int = Query(default=20, le=100),
    offset: int = Query(default=0),
    status: Optional[str] = Query(default=None),
):
    """List review queue — lowest confidence first."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

    svc = ReviewQueueService(db)
    try:
        cases = await svc.list_cases(status=status, limit=limit, offset=offset)
    except ValueError as exc:
        return _error(400, "INVALID_INPUT", str(exc), request_id)

    return [ReviewCaseResponse(**c) for c in cases]


@router.post("/{case_id}/decision")
@limiter.limit("20/minute")
async def submit_decision(
    case_id: str,
    body: DecisionRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Approve or override a review case."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

    svc = ReviewQueueService(db)
    try:
        result = await svc.submit_decision(
            case_id=case_id,
            decision=body.decision,
            note=body.note,
            reviewed_by=request.headers.get("X-User-Email"),
        )
        return result
    except ValueError as exc:
        msg = str(exc)
        if "not found" in msg:
            return _error(404, "NOT_FOUND", msg, request_id)
        return _error(400, "INVALID_INPUT", msg, request_id)


@router.get("/transcripts")
async def search_turns(
    query: str = Query(min_length=1, max_length=500),
    created_by: str | None = None,
    db: AsyncSession = Depends(get_db_session),
):
    from sqlalchemy import select
    from api.db.models import ConversationTurn as Turn, TestRunSession as Run

    if not query.strip():
        return []
    stmt = (
        select(Turn)
        .join(Run, Turn.session_id == Run.id)
        .where(Turn.message.icontains(query.strip(), autoescape=True))
    )
    if created_by:
        stmt = stmt.where(Run.created_by == created_by)
    rows = await db.execute(stmt.order_by(Run.started_at.desc(), Turn.turn_index).limit(50))
    return [
        dict(run_id=t.session_id, turn=t.turn_index, role=t.role.value, message=t.message)
        for t in rows.scalars()
    ]
