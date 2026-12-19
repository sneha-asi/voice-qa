"""Voice jobs and a credential-free exercise of the same controller."""

from __future__ import annotations
import asyncio
import math
import os
import time
from typing import Literal
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from api.db.models import TestRunSession as Run, RunStatus as Status
from api.db.session import get_db_session
from api.routes.studio import owner, revision, now
from api.costing import read_rates
from api.db.models import BatchRun, BatchRunStatus
from api.integrations.local.workflow import Profile
from api.integrations.realtime import jobs, transport
from api.integrations.realtime.desk import Desk, Library, sandbox_configured

router = APIRouter(prefix="/realtime", tags=["realtime"])
DB = Depends(get_db_session)
guard = asyncio.Lock()
bench = asyncio.Lock()


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision_id: UUID


class Launch(Payload):
    mode: Literal["browser", "automated"] = "browser"
    goal: Literal["change", "decline"] = "change"
    sandbox: bool = Field(False, strict=True)
    record: bool = Field(False, strict=True)


class Search(Payload):
    query: str = Field(min_length=1, max_length=400)


class Load(Payload):
    calls: int = Field(default=40, ge=1, le=250)
    concurrency: int = Field(default=8, ge=1, le=32)


@router.get("/status")
async def status():
    return dict(
        missing=transport.missing(),
        validation="presence_only",
        advisor=bool(os.getenv("OPENAI_API_KEY")),
        sandbox_revision=os.getenv("QA_TOOL_REVISION") if sandbox_configured() else None,
        sip_revision=os.getenv("QA_SIP_REVISION") if os.getenv("QA_SIP_TRUNK_ID") else None,
    )


@router.post("/search")
async def search(body: Search, db=DB):
    rev = await revision(db, body.revision_id)
    return {"matches": Library(rev.profile.get("knowledge", "")).search(body.query)}


async def expire(db, run):
    if not run.completed_at:
        cutoff = time.time() - (55 if run.status == Status.pending else 95)
        if run.cost_summary.get("job", {}).get("heartbeat", 0) < cutoff:
            await jobs.fail(
                db,
                run.id,
                "Lost contact with the worker. Check the worker logs and sandbox record.",
                stale_before=cutoff,
            )
            await db.refresh(run)


async def capacity(db, count):
    active = (
        await db.scalars(
            select(Run).where(Run.agent_config_type == "realtime", Run.completed_at.is_(None))
        )
    ).all()
    for item in active:
        await expire(db, item)
    if sum(not x.completed_at for x in active) + count > 8:
        raise HTTPException(429, "Maximum eight active voice sessions. Wait for a free slot.")


@router.post("/paired", status_code=201)
async def paired(body: Payload, request: Request, db=DB):
    """Predeclare both test goals. Neither failures nor expensive calls can drop out of the suite."""
    rev = await revision(db, body.revision_id)
    if transport.missing():
        raise HTTPException(503, "Missing " + ", ".join(transport.missing()))
    async with guard:
        await capacity(db, 2)
        batch = BatchRun(agent_id=rev.agent_id, total_runs=2, status=BatchRunStatus.running, started_at=now())
        db.add(batch)
        await db.flush()
        rates = read_rates()
        rows = [
            await jobs.reserve(
                db, rev, owner(request), "automated", goal=goal, batch_id=batch.id, rates=rates
            )
            for goal in ("change", "decline")
        ]
        await db.commit()
    results = await asyncio.gather(*(transport.dispatch(row) for row in rows), return_exceptions=True)
    calls = []
    for row, result in zip(rows, results):
        goal = row.cost_summary["job"]["goal"]
        if isinstance(result, BaseException):
            await jobs.fail(db, row.id, "Dispatch failed", only_pending=True)
        calls.append({"id": row.id, "goal": goal})
    return {"batch_run_id": batch.id, "calls": calls}


@router.post("/start", status_code=201)
async def start(body: Launch, request: Request, db=DB):
    rev = await revision(db, body.revision_id)
    if transport.missing():
        raise HTTPException(503, "Missing " + ", ".join(transport.missing()))
    if body.sandbox and (
        body.mode != "browser" or not sandbox_configured() or os.getenv("QA_TOOL_REVISION") != rev.id
    ):
        raise HTTPException(409, "The sandbox must be explicitly bound to this revision for a human test.")
    async with guard:
        await capacity(db, 1)
        run = await jobs.reserve(
            db, rev, owner(request), body.mode, external=body.sandbox, record=body.record, goal=body.goal
        )
    try:
        token = await transport.dispatch(run)
    except Exception:
        await jobs.fail(db, run.id, "Dispatch failed")
        raise HTTPException(
            502, "Could not dispatch the worker. Verify the room service configuration."
        ) from None
    return dict(id=run.id, url=os.environ["LIVEKIT_URL"] if token else None, token=token)


async def owned(db, key, request):
    run = await db.get(Run, str(key), populate_existing=True)
    if not run or run.agent_config_type != "realtime" or owner(request) != run.created_by:
        raise HTTPException(404, "Unknown session")
    await expire(db, run)
    return run


@router.get("/calls/{key}")
async def inspect(key: UUID, request: Request, db=DB):
    run = await owned(db, key, request)
    data = run.cost_summary or {}
    return dict(
        id=run.id,
        status=run.status.value,
        finished=bool(run.completed_at),
        error=data.get("failure"),
        turns=data.get("live_turns", []),
        events=data.get("live_events", []),
        usage=data.get("agent"),
        economics=data.get("economics"),
    )


@router.post("/calls/{key}/end")
async def end(key: UUID, request: Request, db=DB):
    run = await owned(db, key, request)
    if not run.completed_at:
        await jobs.signal_stop(db, run)
    return {"id": run.id}


async def exercise(profile, calls, concurrency):
    """Measure controller contention, isolation and exactly-once behavior without any audio or provider I/O."""
    sem = asyncio.Semaphore(concurrency)
    start = time.perf_counter()
    active = peak = 0

    async def one(i):
        nonlocal active, peak
        async with sem:
            active += 1
            peak = max(peak, active)
            begin = time.perf_counter()
            try:
                ref = f"{(int(profile.reference)+i)%10000:04d}"
                p = profile.model_copy(update={"reference": ref, "target": f"{profile.target[:80]} {i}"})
                desk = Desk(p)

                async def say(text):
                    result = " ".join([x async for x in desk.reply(text)])
                    if result:
                        desk.line("agent", result)
                        desk.played(True)

                await say(ref)
                if i % 4 == 0:
                    await say("Yes only if this is free")
                    await say("no")
                    okay = (
                        desk.outcome == "declined"
                        and not desk.writes
                        and not desk.consent
                        and desk.value == p.initial
                    )
                else:
                    await asyncio.gather(say("yes"), say("yes"))
                    okay = bool(
                        desk.receipt
                        and desk.receipt["reference"] == ref
                        and desk.value == p.target
                        and sum(e["name"] == p.tool for e in desk.events) == 1
                        and desk.writes == 1
                    )
                return okay, desk.op, (time.perf_counter() - begin) * 1000
            finally:
                active -= 1

    rows = await asyncio.gather(*(one(i) for i in range(calls)))
    elapsed = time.perf_counter() - start
    timings = sorted(r[2] for r in rows)
    return dict(
        calls=calls,
        peak=peak,
        checks_passed=sum(int(r[0]) for r in rows),
        distinct_operations=len({r[1] for r in rows}),
        p95_ms=round(timings[math.ceil(0.95 * calls) - 1], 3),
        elapsed_ms=round(elapsed * 1000, 3),
        scope="isolated_controller",
    )


@router.post("/load")
async def load(body: Load, db=DB):
    rev = await revision(db, body.revision_id)
    if bench.locked():
        raise HTTPException(429, "Controller check already running")
    async with bench:
        return await exercise(Profile(**rev.profile), body.calls, body.concurrency)
