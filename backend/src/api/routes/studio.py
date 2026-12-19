"""API for persistent agent versions, interactive calls and repeatable regression suites."""

from copy import deepcopy
from datetime import datetime, timezone
from uuid import UUID, uuid4, uuid5, NAMESPACE_URL

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from api.costing import read_rates, summarize
from api.db.models import (
    AgentRevision,
    StudioCall,
    BatchRun,
    BatchRunStatus,
    EvaluationResult,
    ReviewCase,
    RunStatus,
    TestCaseSpec,
    TestRunSession,
    TurnRole,
    ValidationStatus,
    Verdict,
)
from api.db.session import get_db_session
from api.integrations.local.workflow import Profile, Scenario, SCENARIOS, TEMPLATES, Workflow, run_script
from api.services.tracing.service import TranscriptService

router = APIRouter(prefix="/studio", tags=["studio"])
DB = Depends(get_db_session)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Save(Input):
    agent_id: str | None = Field(default=None, pattern=r"^studio-[a-f0-9]{32}$")
    base: int = Field(default=0, ge=0)
    profile: Profile


class Open(Input):
    revision_id: UUID
    id: UUID
    scenario: Scenario = "manual"


class Step(Input):
    nonce: UUID
    version: int = Field(ge=0)
    message: str = Field(default="", max_length=600)
    end: bool = False

    @model_validator(mode="after")
    def check(self):
        if self.end == bool(self.message.strip()):
            raise ValueError("Send a reply or end the call")
        return self


class Suite(Input):
    revision_id: UUID
    scenarios: list[Scenario] = Field(
        default_factory=lambda: [k for k in SCENARIOS if k != "manual"], min_length=1, max_length=10
    )

    @model_validator(mode="after")
    def check(self):
        if "manual" in self.scenarios or len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("Select unique scripted scenarios")
        return self


def owner(request):
    return (request.headers.get("X-User-Email") or "")[:255] or None


def now():
    return datetime.now(timezone.utc)


def public(row):
    return dict(
        id=row.id,
        agent_id=row.agent_id,
        version=row.version,
        profile=row.profile,
        created_at=row.created_at,
    )


async def revisions(db):
    return (
        await db.scalars(
            select(AgentRevision).order_by(AgentRevision.created_at.desc(), AgentRevision.version.desc())
        )
    ).all()


async def latest(db, key):
    return await db.scalar(
        select(AgentRevision)
        .where(AgentRevision.agent_id == key)
        .order_by(AgentRevision.version.desc())
        .limit(1)
    )


async def revision(db, key):
    row = await db.get(AgentRevision, str(key))
    if not row:
        raise HTTPException(404, "Agent version not found")
    return row


@router.get("/agents")
async def catalog(db: AsyncSession = DB):
    return dict(
        templates=TEMPLATES, scenarios=SCENARIOS, revisions=[public(r) for r in await revisions(db)]
    )


@router.post("/agents", status_code=201)
async def save_agent(body: Save, request: Request, db: AsyncSession = DB):
    current = await latest(db, body.agent_id) if body.agent_id else None
    if body.agent_id and current is None:
        raise HTTPException(404, "Agent not found")
    if body.base != (current.version if current else 0):
        raise HTTPException(409, "A newer revision exists. Reload before editing.")
    row = AgentRevision(
        agent_id=body.agent_id or "studio-" + uuid4().hex,
        version=body.base + 1,
        profile=body.profile.model_dump(),
        created_by=owner(request),
    )
    db.add(row)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(409, "Concurrent revision. Reload before editing.") from exc
    return public(row)


async def ensure_case(db, row, view, who):
    scenario = view["scenario"]
    economics = view["economics"]
    passed = economics["passed"]
    case_id = str(uuid5(NAMESPACE_URL, f"studio/{who}/{row.agent_id}/{scenario}"))
    if not await db.get(TestCaseSpec, case_id):
        # Two first-time calls can finish together. Preserve the surrounding transaction.
        try:
            async with db.begin_nested():
                db.add(
                    TestCaseSpec(
                        id=case_id,
                        raw_requirement=SCENARIOS[scenario],
                        created_by=who,
                        structured_spec={"intent": economics["task"], "scenario_type": scenario},
                    )
                )
                await db.flush()
        except IntegrityError:
            if not await db.get(TestCaseSpec, case_id):
                raise
    return case_id


async def store_run(db, row, view, who, *, batch=None, started=None, existing=None):
    scenario = view["scenario"]
    economics = view["economics"]
    passed = economics["passed"]
    evidence = view["proof"]
    run = existing
    if run is None:
        case_id = await ensure_case(db, row, view, who)
        run = TestRunSession(
            test_case_id=case_id,
            agent_config_type="studio",
            voice_enabled=False,
            provider_agent_id=row.agent_id,
            created_by=who,
            batch_run_id=batch,
            started_at=started or now(),
        )
        db.add(run)
    run.status = RunStatus.completed if passed else RunStatus.queued_for_review
    run.completed_at = now()
    run.cost_summary = dict(
        economics=economics,
        qa_model_usd=view.get("qa_model_usd", 0),
        revision_id=row.id,
        agent=view.get("meter")
        or dict(
            outcome=view["outcome"],
            tool_attempts=len(view["events"]),
            tool_failures=sum(not e["output"]["ok"] for e in view["events"]),
        ),
    )
    await db.flush()
    store = TranscriptService(db)
    for t in view["turns"]:
        await store.save_turn(
            run.id,
            t["turn_index"],
            TurnRole(t["role"]),
            t["message"],
            latency_ms=t.get("latency_ms"),
            silence_before_ms=t.get("silence_before_ms"),
        )
    for e in view["events"]:
        await store.save_tool_call(
            run.id,
            e["turn_index"],
            e["name"],
            e["arguments"],
            e["output"],
            round(e["duration_ms"]),
            ValidationStatus.pass_ if e["output"]["ok"] else ValidationStatus.fail,
        )
    metrics = []
    for key, ok, reason in [
        ("outcome_completion", passed, "Expected final state and terminal response"),
        (
            "confirmation_discipline",
            not evidence["write_count"] or evidence["consent"],
            "Consent before mutation",
        ),
        ("no_duplicate_writes", evidence["write_count"] <= 1, "One logical change per call"),
        (
            "truthful_confirmation",
            not evidence["false_confirmation"],
            "Verified final state before claiming success",
        ),
    ]:
        metrics.append(
            dict(
                name=key,
                source="state_check",
                score=float(ok),
                reasoning=reason,
                evidence=f'{scenario} · {evidence["actual"]} · {evidence["write_count"]} writes',
            )
        )
    db.add(
        EvaluationResult(
            session_id=run.id,
            verdict=Verdict.pass_ if passed else Verdict.fail,
            confidence_score=float(passed),
            metric_results=metrics,
        )
    )
    if not passed:
        db.add(ReviewCase(session_id=run.id))
    await db.flush()
    return run.id


def view(row, call):
    flow = Workflow(Profile(**row.profile), state=call.state)
    snap = flow.snapshot(row.agent_id, "v" + str(row.version), call.rates, "interactive")
    snap["version"] = call.version
    return dict(**snap, id=call.id, revision_id=row.id, run_id=call.run_id)


async def get_call(db, key, request):
    call = await db.get(StudioCall, str(key))
    if call is None or call.owner != owner(request):
        raise HTTPException(404, "Call not found")
    return call, await revision(db, call.revision_id)


@router.post("/calls", status_code=201)
async def open_call(body: Open, request: Request, db: AsyncSession = DB):
    row = await revision(db, body.revision_id)
    key = str(body.id)
    call = await db.get(StudioCall, key)
    if call:
        if (
            call.revision_id != row.id
            or call.owner != owner(request)
            or call.state["scenario"] != body.scenario
        ):
            raise HTTPException(409, "Call ID already used")
    else:
        flow = Workflow(Profile(**row.profile), body.scenario)
        call = StudioCall(
            id=key, revision_id=row.id, state=flow.state, rates=read_rates(), owner=owner(request)
        )
        db.add(call)
        try:
            await db.flush()
        except IntegrityError as exc:
            await db.rollback()
            raise HTTPException(409, "Call already started. Reload it.") from exc
    return view(row, call)


@router.get("/calls/{call_id}")
async def read_call(call_id: UUID, request: Request, db: AsyncSession = DB):
    call, row = await get_call(db, call_id, request)
    return view(row, call)


@router.post("/calls/{call_id}/turn")
async def step(call_id: UUID, body: Step, request: Request, db: AsyncSession = DB):
    call, row = await get_call(db, call_id, request)
    nonce = str(body.nonce)
    payload = body.model_dump(mode="json")
    if nonce in call.requests:
        if call.requests[nonce] != payload:
            raise HTTPException(409, "Turn ID already used")
        return view(row, call)
    if call.run_id or call.version != body.version:
        raise HTTPException(409, "Call state changed. Reload it.")
    flow = Workflow(Profile(**row.profile), state=deepcopy(call.state))
    if body.end:
        flow.state.update(outcome="stopped", phase="closed")
    else:
        flow.respond(body.message)
    change = await db.execute(
        update(StudioCall)
        .where(StudioCall.id == call.id, StudioCall.version == body.version, StudioCall.run_id.is_(None))
        .values(state=flow.state, version=body.version + 1, requests={**call.requests, nonce: payload})
        .execution_options(synchronize_session=False)
    )
    if change.rowcount != 1:
        raise HTTPException(409, "A concurrent turn was accepted. Reload the call.")
    await db.refresh(call)
    if flow.outcome:
        call.run_id = await store_run(db, row, view(row, call), call.owner, started=call.started_at)
        await db.flush()
    return view(row, call)


@router.post("/suite", status_code=201)
async def execute_suite(body: Suite, request: Request, db: AsyncSession = DB):
    row = await revision(db, body.revision_id)
    profile = Profile(**row.profile)
    rates = read_rates()
    batch = BatchRun(
        agent_id=row.agent_id,
        status=BatchRunStatus.completed,
        total_runs=len(body.scenarios),
        completed_runs=len(body.scenarios),
        started_at=now(),
    )
    db.add(batch)
    await db.flush()
    records = []
    for scenario in body.scenarios:
        started = now()
        flow = run_script(profile, scenario)
        snap = flow.snapshot(row.agent_id, "v" + str(row.version), rates)
        key = await store_run(db, row, snap, owner(request), batch=batch.id, started=started)
        records.append(dict(**snap["economics"], scenario=scenario, run_id=key))
    batch.completed_at = now()
    return dict(batch_run_id=batch.id, records=records, **summarize(records))
