"""Run reproducible simulations against isolated local records, without provider calls."""

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid5, NAMESPACE_URL

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field, StrictBool
from sqlalchemy.ext.asyncio import AsyncSession

from api.costing import read_rates
from api.db.models import (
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
from api.integrations.local.engine import SCENARIOS, Call, suggestions
from api.services.tracing.service import TranscriptService

router = APIRouter(prefix="/simulation", tags=["simulation"])


class ReferenceSuite(BaseModel):
    agent_id: Literal["local-service", "local-delivery"]
    build: str = Field(min_length=1, max_length=64, pattern=r".*\S.*")
    retry_once: StrictBool = False


@router.post("/reference-suite", status_code=201)
async def reference_suite(body: ReferenceSuite, request: Request, db: AsyncSession = Depends(get_db_session)):
    owner = request.headers.get("X-User-Email")
    rates = read_rates()
    scenarios = [k for k in SCENARIOS if k != "manual"]
    batch = BatchRun(
        agent_id=body.agent_id,
        status=BatchRunStatus.completed,
        total_runs=len(scenarios),
        completed_runs=len(scenarios),
        started_at=datetime.now(timezone.utc),
    )
    db.add(batch)
    await db.flush()
    store = TranscriptService(db)
    for scenario in scenarios:
        call = Call(
            body.agent_id, scenario, build=body.build.strip(), rates=rates, retry_once=body.retry_once
        )
        # Stable case IDs let suite regression compare like-for-like scenarios.
        case_id = str(uuid5(NAMESPACE_URL, f"voice-qa/{owner}/{body.agent_id}/{scenario}"))
        if not await db.get(TestCaseSpec, case_id):
            db.add(
                TestCaseSpec(
                    id=case_id,
                    raw_requirement=SCENARIOS[scenario],
                    created_by=owner,
                    structured_spec={"intent": SCENARIOS[scenario], "scenario_type": scenario},
                )
            )
            await db.flush()
        run = TestRunSession(
            test_case_id=case_id,
            status=RunStatus.running,
            agent_config_type="simulation",
            voice_enabled=False,
            provider_agent_id=body.agent_id,
            created_by=owner,
            batch_run_id=batch.id,
            started_at=datetime.now(timezone.utc),
        )
        db.add(run)
        await db.flush()
        for line in suggestions(body.agent_id, scenario):
            call.respond(line)
            if call.outcome:
                break
        for turn in call.turns:
            await store.save_turn(
                run.id,
                turn["turn_index"],
                TurnRole(turn["role"]),
                turn["message"],
                latency_ms=round(turn.get("latency_ms", 0)),
            )
        for event in call.events:
            await store.save_tool_call(
                run.id,
                event["turn_index"],
                event["name"],
                event["arguments"],
                event["output"],
                round(event["duration_ms"]),
                ValidationStatus.pass_ if event["output"]["ok"] else ValidationStatus.fail,
            )
        snapshot = call.snapshot()
        passed = snapshot["checked"]
        run.cost_summary = {
            "economics": snapshot["economics"],
            "qa_model_usd": 0,
            "agent": dict(
                outcome=call.outcome,
                retry_once=body.retry_once,
                tool_attempts=len(call.events),
                tool_failures=sum(not x["output"]["ok"] for x in call.events),
            ),
        }
        run.completed_at = datetime.now(timezone.utc)
        run.status = RunStatus.completed if passed else RunStatus.queued_for_review
        if not passed:
            db.add(ReviewCase(session_id=run.id))
        db.add(
            EvaluationResult(
                session_id=run.id,
                verdict=Verdict.pass_ if passed else Verdict.fail,
                confidence_score=float(passed),
                metric_results=[
                    dict(
                        name="outcome_completion",
                        source="state_check",
                        score=float(passed),
                        reasoning="Final test record checked against the expected slot and scenario.",
                        evidence=f"{call.outcome} · {call.slot}",
                    )
                ],
            )
        )
    batch.completed_at = datetime.now(timezone.utc)
    await db.flush()
    return {"batch_run_id": batch.id, "total_queued": len(scenarios)}
