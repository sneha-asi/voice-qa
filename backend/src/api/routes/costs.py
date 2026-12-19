"""Task cost reporting. A run's saved rates never change when the shared card changes."""

from fastapi import APIRouter, Depends, HTTPException, Request
from api.db.models import CostAdjustment
from api.services.reporting.billing import adjustments, overlay, ImportRequest, reconcile, Policy, gate
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.costing import read_rates, save_rates, summarize
from api.db.models import TestRunSession
from api.db.session import get_db_session

router = APIRouter(prefix="/costs", tags=["costs"])


@router.get("/rates")
def get_rates():
    return read_rates()


@router.post("/rates")
def update_rates(values: dict):
    try:
        return save_rates(values)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@router.get("/summary")
async def summary(
    created_by: str | None = None,
    agent_id: str | None = None,
    batch_id: str | None = None,
    db: AsyncSession = Depends(get_db_session),
):
    run = TestRunSession
    query = select(run.id, run.test_case_id, run.batch_run_id, run.started_at, run.cost_summary).where(
        run.completed_at.is_not(None)
    )
    if created_by:
        query = query.where(run.created_by == created_by)
    if agent_id:
        query = query.where(run.provider_agent_id == agent_id)
    if batch_id:
        query = query.where(run.batch_run_id == batch_id)
    rows = (await db.execute(query.order_by(run.started_at.desc(), run.id.desc()))).all()
    changes = await adjustments(db, [r[0] for r in rows])
    records = []
    unpriced = 0
    for key, case, batch, started, data in rows:
        econ = (overlay(data, changes.get(key)) or {}).get("economics")
        if econ:
            records.append(dict(**econ, run_id=key, test_case_id=case, batch_id=batch, started_at=started))
        else:
            unpriced += 1
    return dict(**summarize(records), records=records, unpriced=unpriced)


@router.post("/reconcile")
async def import_charges(body: ImportRequest, request: Request, db: AsyncSession = Depends(get_db_session)):
    return await reconcile(db, body, request.headers.get("X-User-Email"))


@router.get("/history/{run_id}")
async def history(run_id: str, db: AsyncSession = Depends(get_db_session)):
    rows = await db.scalars(
        select(CostAdjustment).where(CostAdjustment.run_id == run_id).order_by(CostAdjustment.version.desc())
    )
    return [
        dict(
            version=r.version,
            source=r.source,
            amounts=r.amounts,
            created_at=r.created_at,
            created_by=r.created_by,
        )
        for r in rows
    ]


@router.post("/gate")
async def check_budget(body: Policy, db: AsyncSession = Depends(get_db_session)):
    return await gate(db, body)
