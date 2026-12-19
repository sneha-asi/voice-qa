"""LiveKit control-plane adapter.

Owns LiveKit room lifecycle: create, dispatch voice agent, generate caller JWT, delete.
Audio handling is NOT here — CallerAgent (caller_agent.py) owns livekit-rtc directly.

Requires: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET env vars.
"""
from __future__ import annotations

import json
import logging
import os

import aiohttp
from livekit import api as lk_api
from livekit.api import CreateAgentDispatchRequest, CreateRoomRequest
from livekit.api.access_token import AccessToken, VideoGrants



logger = logging.getLogger(__name__)


def _make_livekit_client(url: str, api_key: str, api_secret: str) -> lk_api.LiveKitAPI:
    session = aiohttp.ClientSession()
    return lk_api.LiveKitAPI(url=url, api_key=api_key, api_secret=api_secret, session=session)


class LiveKitAdapter:
    """Control-plane adapter for LiveKit room management and agent dispatch."""

    def __init__(self) -> None:
        self._url: str = os.getenv("LIVEKIT_URL", "")
        self._api_key: str = os.getenv("LIVEKIT_API_KEY", "")
        self._api_secret: str = os.getenv("LIVEKIT_API_SECRET", "")

        if not all([self._url, self._api_key, self._api_secret]):
            logger.warning(
                "LiveKit credentials incomplete — LIVEKIT_URL, LIVEKIT_API_KEY, "
                "LIVEKIT_API_SECRET must be set for voice simulation"
            )

        self._lk = _make_livekit_client(self._url, self._api_key, self._api_secret)

    async def create_room(self, room_name: str) -> None:
        """Create a LiveKit room with a 5-minute empty timeout."""
        await self._lk.room.create_room(
            CreateRoomRequest(
                name=room_name,
                empty_timeout=300,   # 5 min — room auto-deletes if empty
                departure_timeout=5,  # seconds after last participant leaves
            )
        )
        logger.info("LiveKit room created: %s", room_name)

    async def dispatch_agent(
        self,
        room_name: str,
        provider_agent_id: str,
        direction: str = "inbound",
        call_id: str | None = None,
        user_id: str | None = None,
        workspace_id: str = "",
        input_variables: dict[str, str] | None = None,
    ) -> None:
        """Dispatch a named worker with the registered call and caller identities."""
        agent_worker_name = os.getenv("LIVEKIT_AGENT_NAME", "voice-agent")
        metadata_dict: dict = {
            "direction": direction,
            "call_type": "web",
            "agent_id": provider_agent_id,  # Provider platform UUID — voice-agent reads this
            "call_id": call_id,
            "user_id": user_id,
            "custom_dynamic_variables_config": input_variables or {},
            "overide_previous_context": False,
        }
        metadata_dict["workspace_id"] = workspace_id  # always include; voice-agent requires this
        if not workspace_id:
            logger.warning(
                "workspace_id is empty — voice-agent will not have workspace context; "
                "The call may be missing from the workspace. Pass workspace_id in agent_config."
            )
        metadata = json.dumps(metadata_dict)
        await self._lk.agent_dispatch.create_dispatch(
            CreateAgentDispatchRequest(
                agent_name=agent_worker_name,  # LiveKit worker name, NOT the provider UUID
                room=room_name,
                metadata=metadata,
            )
        )
        logger.info(
            "Dispatched agent worker '%s' (provider_agent_id=%s) into room '%s' "
            "(direction=%s, call_type=web)",
            agent_worker_name, provider_agent_id, room_name, direction,
        )

    def generate_caller_token(self, room_name: str, user_id: str = "simulated-caller") -> str:
        """Generate a JWT token for the simulated caller to join the room.

        Grants: room_join=True, can_publish=True (microphone), can_subscribe=True (agent audio).

        user_id MUST match the user_id sent in dispatch_agent() metadata — voice-agent
        subscribes to audio from the participant whose LiveKit identity equals user_id.
        Using a mismatched identity causes voice-agent to treat the caller as silent.
        """
        token = (
            AccessToken(self._api_key, self._api_secret)
            .with_identity(user_id)
            .with_name("Simulated Caller")
            .with_grants(
                VideoGrants(
                    room_join=True,
                    room=room_name,
                    can_publish=True,
                    can_subscribe=True,
                )
            )
            .to_jwt()
        )
        logger.debug("Generated caller JWT for room '%s' identity='%s'", room_name, user_id)
        return token

    async def delete_room(self, room_name: str) -> None:
        """Delete the LiveKit room and disconnect all participants.

        Always called in a finally block to ensure cleanup even on failure.
        """
        try:
            await self._lk.room.delete_room(
                lk_api.DeleteRoomRequest(room=room_name)
            )
            logger.info("LiveKit room deleted: %s", room_name)
        except Exception as exc:
            # Log but don't raise — cleanup must not mask the original error
            logger.warning("Failed to delete LiveKit room '%s': %s", room_name, exc)

    async def start_egress(self, room_name: str, run_id: str) -> str | None:
        """Start a room composite audio recording via LiveKit Egress.

        Writes audio-only OGG to RECORDING_OUTPUT_DIR/{run_id}.ogg on the egress server.
        Returns the egress_id on success, None if egress is not configured or fails.
        """
        import os as _os
        output_dir = _os.getenv("RECORDING_OUTPUT_DIR", "data/audio")
        filepath = f"{output_dir}/{run_id}.ogg"
        try:
            from livekit import api as lk_api
            request = lk_api.RoomCompositeEgressRequest(
                room_name=room_name,
                audio_only=True,
                file=lk_api.EncodedFileOutput(
                    file_type=lk_api.EncodedFileType.OGG,
                    filepath=filepath,
                ),
            )
            info = await self._lk.egress.start_room_composite_egress(request)
            logger.info(
                "Egress started: egress_id=%s room=%s path=%s",
                info.egress_id, room_name, filepath,
            )
            return info.egress_id
        except Exception as exc:
            logger.warning("Egress start failed (recording skipped): %s", exc)
            return None

    async def stop_egress(self, egress_id: str) -> None:
        """Stop an active egress recording. Silently ignores errors."""
        try:
            from livekit import api as lk_api
            await self._lk.egress.stop_egress(lk_api.StopEgressRequest(egress_id=egress_id))
            logger.info("Egress stopped: egress_id=%s", egress_id)
        except Exception as exc:
            logger.warning("Egress stop failed: %s", exc)

    async def aclose(self) -> None:
        """Release underlying HTTP connections."""
        await self._lk.aclose()
