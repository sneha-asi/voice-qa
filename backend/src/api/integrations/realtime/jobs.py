"""A saved run is also a single-claim job. API and worker use the same DB and rate snapshot."""

from __future__ import annotations
import time
from uuid import uuid4
from copy import deepcopy

from sqlalchemy import update

from api.db.models import TestRunSession as Run, RunStatus as Status
from api.costing import price, read_rates
from api.routes.studio import now, revision, ensure_case, store_run
from api.integrations.local.workflow import Profile


async def reserve(
    db, rev, who, transport, room=None, identity=None, external=False, record=False,
    *, goal="change", batch_id=None, rates=None,
):
    key = str(uuid4())
    meta = dict(
        revision_id=rev.id,
        transport=transport,
        identity=identity or "caller-" + key,
        external=external,
        record=record and transport != "sip",
        rates=read_rates() if rates is None else rates,
        goal=goal,
        heartbeat=time.time(),
    )
    case = await ensure_case(
        db, rev, dict(
            scenario="decline" if goal == "decline" else "manual",
            economics={"task": rev.profile["task"], "passed": None},
        ), who
    )
    row = Run(
        id=key,
        batch_run_id=batch_id,
        test_case_id=case,
        status=Status.pending,
        agent_config_type="realtime",
        voice_enabled=True,
        provider_agent_id=rev.agent_id,
        created_by=who,
        livekit_room_name=room or "qa-" + key,
        started_at=now(),
        cost_summary=dict(job=meta),
    )
    db.add(row)
    if batch_id is None:
        await db.commit()
    return row


async def claim(db, key, room):
    result = await db.execute(
        update(Run)
        .where(
            Run.id == key,
            Run.livekit_room_name == room,
            Run.agent_config_type == "realtime",
            Run.status == Status.pending,
        )
        .values(status=Status.running, started_at=now())
    )
    if result.rowcount != 1:
        raise LookupError("Invalid or already claimed voice job")
    row = await db.get(Run, key, populate_existing=True)
    meta = row.cost_summary["job"]
    rev = await revision(db, meta["revision_id"])
    await db.commit()
    return meta, Profile(**rev.profile), rev.agent_id, "v" + str(rev.version)


def compute(desk, meta, agent, build, elapsed, final):
    view = desk.snapshot()
    meter = view["meter"]
    meter.update(
        session_seconds=round(elapsed, 4), transport=meta["transport"], revision_id=meta["revision_id"]
    )
    for values in meter["audio"].values():
        values["seconds"] = round(values["seconds"], 5)
    verdict = "pass" if view["proof"]["passed"] else "fail"
    view["economics"] = price(
        turns=view["turns"],
        events=view["events"],
        verdict=verdict if final else None,
        rates=meta["rates"],
        agent=agent,
        task=("Decline · " if desk.goal == "decline" else "") + desk.profile.task,
        build=build,
        mode=meta["transport"],
        telephony=meta["transport"] == "sip",
        impact=desk.profile.impact,
        elapsed=elapsed,
        usage=meter,
        required_tool=view["proof"]["required_tool"],
    )
    return view


async def heartbeat(db, key, meta, view):
    data = dict(
        job={**meta, "heartbeat": time.time()},
        agent=view["meter"],
        live_turns=view["turns"],
        live_events=view["events"],
        economics=view["economics"],
    )
    res = await db.execute(
        update(Run).where(Run.id == key, Run.status == Status.running).values(cost_summary=data)
    )
    await db.commit()
    return res.rowcount != 1


async def finish(db, key, view):
    run = await db.get(Run, key, populate_existing=True)
    if run.completed_at:
        return
    rev = await revision(db, run.cost_summary["job"]["revision_id"])
    run.recording_path = view.get("recording_path")
    await store_run(db, rev, view, run.created_by, existing=run)
    await db.commit()


async def fail(db, key, reason, only_pending=False, stale_before=None):
    row = await db.get(Run, key, populate_existing=True)
    if not row or row.completed_at or (only_pending and row.status != Status.pending):
        return
    data = deepcopy(row.cost_summary or {})
    if stale_before and data.get("job", {}).get("heartbeat", 0) > stale_before:
        return
    data["failure"] = reason
    await db.execute(
        update(Run)
        .where(Run.id == key, Run.status == row.status, Run.completed_at.is_(None))
        .values(status=Status.failed, completed_at=now(), cost_summary=data)
    )
    await db.commit()


async def signal_stop(db, run):
    if run.status == Status.pending:
        await fail(db, run.id, "Stopped before the worker connected", only_pending=True)
    await db.execute(
        update(Run)
        .where(Run.id == run.id, Run.status == Status.running)
        .values(status=Status.awaiting_evaluation)
    )
    await db.commit()
