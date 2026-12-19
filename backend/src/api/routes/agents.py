"""API routes for voice agent discovery."""

import logging
import re

from fastapi import APIRouter, Request, Depends
from api.db.session import get_db_session
from api.routes.studio import latest, revisions
from api.integrations.local.workflow import Profile
from fastapi.responses import JSONResponse

from api.schemas.agent import AgentListResponse, AgentSummary, ProviderVoiceAgentConfig
from api.integrations.provider.agent_service import ProviderAgentService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agents", tags=["agents"])


def _error(
    status: int, code: str, message: str, request_id: str, details: dict | None = None
) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


@router.get("/provider", response_model=AgentListResponse)
async def list_provider_agents(request: Request, workspace_id: str | None = None, db=Depends(get_db_session)):
    """List the local catalog or query the configured workspace."""
    request_id = getattr(request.state, "request_id", "")

    svc = ProviderAgentService()
    try:
        raw_agents = await svc.list_agents(workspace_id=workspace_id)
        agents = [
            AgentSummary(
                id=a["id"],
                name=a["name"],
                endpoint=None,
                runtime=a.get("runtime", "remote"),
                status=a["status"],
                call_direction=a.get("call_direction"),
                voice_enabled=a.get("voice_enabled", False),
            )
            for a in raw_agents
        ]
        included = set()
        for row in await revisions(db):
            if row.agent_id in included:
                continue
            included.add(row.agent_id)
            agents.append(
                AgentSummary(
                    id=row.agent_id,
                    name=row.profile["name"] + " · v" + str(row.version),
                    endpoint=None,
                    runtime="local",
                    status="active",
                    voice_enabled=True,
                    call_direction="inbound",
                )
            )
        return AgentListResponse(agents=agents)
    except RuntimeError as exc:
        return _error(502, "PROVIDER_API_ERROR", str(exc), request_id)


@router.get("/provider/{agent_id}", response_model=ProviderVoiceAgentConfig)
async def get_provider_agent_config(agent_id: str, request: Request, db=Depends(get_db_session)):
    """Fetch a voice agent's full config: prompt, tools, and voice settings."""
    request_id = getattr(request.state, "request_id", "")

    # Security: validate agent_id format to prevent URL injection
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", agent_id):
        return _error(400, "INVALID_INPUT", "Invalid agent_id format", request_id)

    svc = ProviderAgentService()
    try:
        if re.fullmatch(r"studio-[a-f0-9]{32}", agent_id):
            row = await latest(db, agent_id)
            if not row:
                raise LookupError("Unknown agent")
            return {
                **Profile(**row.profile).definition(agent_id),
                "revision_id": row.id,
                "revision": row.version,
            }
        config = await svc.get_full_agent_config(agent_id)
        return config
    except ValueError as exc:
        # Draft agent_id rejected
        return _error(400, "INVALID_INPUT", str(exc), request_id)
    except LookupError as exc:
        # Agent not found on provider API
        return _error(404, "NOT_FOUND", str(exc), request_id)
    except RuntimeError as exc:
        # provider API unreachable or returned error
        return _error(502, "PROVIDER_API_ERROR", str(exc), request_id)
