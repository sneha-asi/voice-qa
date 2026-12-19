"""API routes for simulation runs.

POST /simulation/run          → SimulationRunRequest  → SimulationRunResponse {run_id}
GET  /simulation/runs/{run_id} → SimulationRunStatus  {status, transcript, tool_calls}
"""

import logging
import os
import re

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import ConversationTurn, RunStatus, TestRunSession, ToolCallEvent
from api.db.session import get_db_session
from api.schemas.simulation import (
    RunSummary,
    SimulationRunRequest,
    SimulationRunResponse,
    SimulationRunStatus,
    ToolCallResponse,
    TurnResponse,
)
from api.services.reporting.billing import adjusted, adjustments, overlay
from api.services.simulation.service import ConversationRunnerService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/simulation", tags=["simulation"])
limiter = Limiter(key_func=get_remote_address)


def _error(
    status: int, code: str, message: str, request_id: str, details: dict | None = None
) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


@router.get("/runs", response_model=list[RunSummary])
async def list_simulation_runs(
    db: AsyncSession = Depends(get_db_session),
    created_by: str | None = Query(None, description="Filter by creator email (Google OAuth)"),
    agent_id: str | None = Query(None, description="Filter by voice agent ID"),
) -> list[RunSummary]:
    """List simulation runs, ordered by started_at DESC.

    Optional filters:
    - created_by: return only runs created by this user (Google email)
    - agent_id: return only runs against this voice agent
    """
    stmt = select(TestRunSession).order_by(TestRunSession.started_at.desc())
    if created_by:
        stmt = stmt.where(TestRunSession.created_by == created_by)
    if agent_id:
        stmt = stmt.where(TestRunSession.provider_agent_id == agent_id)
    result = await db.execute(stmt)
    sessions = result.scalars().all()
    changes = await adjustments(db, [s.id for s in sessions])
    return [
        RunSummary(
            run_id=s.id,
            test_case_id=s.test_case_id,
            status=s.status.value,
            agent_config_type=s.agent_config_type,
            voice_enabled=s.voice_enabled,
            has_recording=bool(s.recording_path),
            started_at=s.started_at,
            completed_at=s.completed_at,
            provider_agent_id=s.provider_agent_id,
            created_by=s.created_by,
            cost_summary=overlay(s.cost_summary, changes.get(s.id)),
        )
        for s in sessions
    ]


@router.post("/run", response_model=SimulationRunResponse, status_code=201)
@limiter.limit("5/minute")
async def start_simulation_run(
    body: SimulationRunRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> SimulationRunResponse:
    """Start a new simulation run (fire-and-forget).

    Returns run_id immediately. Poll GET /simulation/runs/{run_id} for status.
    """
    request_id = getattr(request.state, "request_id", "unknown")

    # Validate test_case_id exists
    from api.db.models import TestCaseSpec

    result = await db.execute(select(TestCaseSpec).where(TestCaseSpec.id == body.test_case_id))
    if result.scalar_one_or_none() is None:
        return _error(404, "NOT_FOUND", f"test_case_id '{body.test_case_id}' not found", request_id)  # type: ignore[return-value]

    invalid = await check_local(body, request_id, db)
    if invalid is not None:
        return invalid

    # Extract caller identity from X-User-Email header (set by frontend from Google OAuth)
    user_email = request.headers.get("X-User-Email")

    svc = ConversationRunnerService(db)
    run_id = await svc.start_run(
        test_case_id=body.test_case_id,
        agent_config=body.agent_config,
        voice_config=body.voice_config,
        created_by=user_email,
        input_variables=body.input_variables,
    )

    logger.info(
        "POST /simulation/run → run_id=%s created_by=%s (request_id=%s)", run_id, user_email, request_id
    )
    return SimulationRunResponse(run_id=run_id)


@router.get("/runs/{run_id}", response_model=SimulationRunStatus)
async def get_simulation_run(
    run_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> SimulationRunStatus:
    """Get the current status and transcript for a simulation run."""
    request_id = getattr(request.state, "request_id", "unknown")

    result = await db.execute(select(TestRunSession).where(TestRunSession.id == run_id))
    session = result.scalar_one_or_none()

    if session is None:
        return _error(404, "NOT_FOUND", f"run_id '{run_id}' not found", request_id)  # type: ignore[return-value]

    # Fetch transcript
    turns_result = await db.execute(
        select(ConversationTurn)
        .where(ConversationTurn.session_id == run_id)
        .order_by(ConversationTurn.turn_index)
    )
    turns = turns_result.scalars().all()

    # Fetch tool calls
    tc_result = await db.execute(
        select(ToolCallEvent)
        .where(ToolCallEvent.session_id == run_id)
        .order_by(ToolCallEvent.turn_index, ToolCallEvent.called_at)
    )
    tool_calls = tc_result.scalars().all()

    transcript = [
        TurnResponse(
            turn_index=t.turn_index,
            role=t.role.value,
            message=t.message,
            timestamp=t.timestamp,
            latency_ms=t.latency_ms,
            silence_before_ms=t.silence_before_ms,
        )
        for t in turns
    ]

    tool_call_responses = [
        ToolCallResponse(
            turn_index=tc.turn_index,
            tool_name=tc.tool_name,
            arguments=tc.arguments or {},
            output=tc.output,
            duration_ms=tc.duration_ms,
            validation_status=tc.validation_status.value,
        )
        for tc in tool_calls
    ]

    return SimulationRunStatus(
        run_id=run_id,
        status=session.status.value,
        test_case_id=session.test_case_id,
        batch_run_id=session.batch_run_id,
        provider_agent_id=session.provider_agent_id,
        agent_config_type=session.agent_config_type,
        voice_enabled=session.voice_enabled,
        has_recording=bool(session.recording_path),
        started_at=session.started_at,
        completed_at=session.completed_at,
        transcript=transcript,
        tool_calls=tool_call_responses,
        cost_summary=await adjusted(db, session),
    )


@router.get("/runs/{run_id}/recording")
async def get_recording(
    run_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Stream the OGG audio recording for a completed voice simulation run.

    The recording is written by LiveKit Egress to RECORDING_OUTPUT_DIR/{run_id}.ogg
    during the simulation. Returns 404 if not a voice run or file not yet available.
    """
    request_id = getattr(request.state, "request_id", "unknown")

    result = await db.execute(select(TestRunSession).where(TestRunSession.id == run_id))
    session = result.scalar_one_or_none()
    if session is None:
        return _error(404, "NOT_FOUND", f"Run '{run_id}' not found", request_id)
    if not session.voice_enabled:
        return _error(400, "INVALID_INPUT", "This run has no audio (not a voice run)", request_id)

    # Primary: use the path stored in DB when recording was captured
    output_dir = os.getenv("RECORDING_OUTPUT_DIR", "data/audio")
    recording_path = session.recording_path
    # Fallback: try mp3, wav, ogg in order (handles format changes across versions)
    if not recording_path:
        for ext in (".mp3", ".wav", ".ogg"):
            candidate = os.path.join(output_dir, f"{run_id}{ext}")
            if os.path.isfile(candidate):
                recording_path = candidate
                break
        if not recording_path:
            recording_path = os.path.join(output_dir, f"{run_id}.mp3")

    # Path traversal protection
    safe_base = os.path.realpath(output_dir)
    resolved = os.path.realpath(recording_path)
    if not resolved.startswith(safe_base + os.sep):
        return _error(403, "FORBIDDEN", "Invalid recording path", request_id)

    if not os.path.isfile(resolved):
        return _error(404, "NOT_FOUND", "Recording not yet available for this run.", request_id)

    # Detect media type from extension
    media_types = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg"}
    ext = os.path.splitext(resolved)[1].lower()
    media_type = media_types.get(ext, "audio/mpeg")

    return FileResponse(
        resolved,
        media_type=media_type,
        headers={"Content-Disposition": "inline"},
    )


@router.get("/runs/{run_id}/observe")
async def get_observe_token(
    run_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Generate an observer JWT token for watching a live voice simulation.

    Validates run_id exists and is a voice run, then finds the matching LiveKit room.
    """
    request_id = getattr(request.state, "request_id", "unknown")

    # Validate run exists and is a voice run
    result = await db.execute(select(TestRunSession).where(TestRunSession.id == run_id))
    session = result.scalar_one_or_none()
    if session is None:
        return _error(404, "NOT_FOUND", f"Run '{run_id}' not found", request_id)
    if not session.voice_enabled:
        return _error(404, "NOT_FOUND", "This run is not voice-enabled", request_id)
    if session.status not in (RunStatus.running, RunStatus.awaiting_evaluation):
        return _error(
            409, "INVALID_STATE", "Run is not active — must be running or awaiting_evaluation", request_id
        )

    livekit_url = os.getenv("LIVEKIT_URL", "")
    livekit_key = os.getenv("LIVEKIT_API_KEY", "")
    livekit_secret = os.getenv("LIVEKIT_API_SECRET", "")

    if not all([livekit_url, livekit_key, livekit_secret]):
        return _error(503, "LIVEKIT_NOT_CONFIGURED", "LiveKit credentials not set", request_id)

    try:
        from livekit.api.access_token import AccessToken, VideoGrants

        # Use the room name stored on the session — unique per run, no cross-talk
        active_room = session.livekit_room_name
        if not active_room:
            return _error(404, "NO_ACTIVE_ROOM", "No LiveKit room associated with this run", request_id)

        token = (
            AccessToken(livekit_key, livekit_secret)
            .with_identity(f"observer-{run_id[:8]}")
            .with_name("Observer")
            .with_grants(
                VideoGrants(
                    room_join=True,
                    room=active_room,
                    can_publish=False,
                    can_subscribe=True,
                )
            )
            .to_jwt()
        )

        return {"livekit_url": livekit_url, "token": token, "room_name": active_room}
    except Exception as exc:
        logger.error("Failed to generate observe token for run %s: %s", run_id, exc)
        return _error(500, "INTERNAL_ERROR", "Failed to connect to LiveKit", request_id)


async def check_local(body, request_id, db):
    if body.agent_config.type == "local":
        from api.integrations.local.runtime import settings

        try:
            cfg = body.agent_config
            key = cfg.provider_agent_id or ""
            if key.startswith("studio-"):
                from api.routes.studio import latest, revision

                row = await revision(db, cfg.revision_id) if cfg.revision_id else await latest(db, key)
                if not row or row.agent_id != key:
                    raise LookupError("Invalid agent version")
                cfg.revision_id = row.id
                cfg.build = "v" + str(row.version)
                if not cfg.task_name.strip():
                    cfg.task_name = row.profile["task"]
                if cfg.failure_impact == "auto":
                    cfg.failure_impact = row.profile["impact"]
            else:
                if cfg.revision_id:
                    raise LookupError("Invalid agent version")
                settings(key)
        except LookupError:
            return _error(404, "NOT_FOUND", "Unknown local agent", request_id)
        if body.voice_config.enabled and not os.getenv("SARVAM_API_KEY"):
            return _error(
                400, "SPEECH_CONFIG", "Set SARVAM_API_KEY or select Text in the test controls.", request_id
            )
        if not (os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
            return _error(
                400, "MODEL_CONFIG", "Configure a model key for the QA caller and evaluation.", request_id
            )
        reference = body.input_variables.get("reference")
        if reference and not re.fullmatch("[0-9]{4}", reference):
            return _error(400, "INVALID_INPUT", "Use a four-digit test reference.", request_id)
    return None
