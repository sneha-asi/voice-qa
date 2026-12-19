"""Transcript Store — persist every conversation turn and tool call to MySQL."""
from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import ConversationTurn, ToolCallEvent, TurnRole, ValidationStatus

logger = logging.getLogger(__name__)


class TranscriptService:
    """Persist ConversationTurns and ToolCallEvents, query by session_id.

    Follows the single-responsibility pattern of services/ingestion/service.py.
    Uses flush() not commit() — session dependency handles transactions.
    """

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def save_turn(
        self,
        session_id: str,
        turn_index: int,
        role: TurnRole,
        message: str,
        latency_ms: int | None = None,
        silence_before_ms: int | None = None,
        audio_ref: str | None = None,
    ) -> ConversationTurn:
        """Persist a single conversation turn. Returns the saved ORM object."""
        turn = ConversationTurn(
            session_id=session_id,
            turn_index=turn_index,
            role=role,
            message=message,
            latency_ms=latency_ms,
            silence_before_ms=silence_before_ms,
            audio_ref=audio_ref,
        )
        self._db.add(turn)
        await self._db.flush()
        logger.debug(
            "Saved turn %d (role=%s, session=%s, latency=%sms)",
            turn_index, role.value, session_id, latency_ms,
        )
        return turn

    async def save_tool_call(
        self,
        session_id: str,
        turn_index: int,
        tool_name: str,
        arguments: dict,
        output: dict | None = None,
        duration_ms: int | None = None,
        validation_status: ValidationStatus = ValidationStatus.missing,
    ) -> ToolCallEvent:
        """Persist a tool call event. Returns the saved ORM object."""
        event = ToolCallEvent(
            session_id=session_id,
            turn_index=turn_index,
            tool_name=tool_name,
            arguments=arguments,
            output=output,
            duration_ms=duration_ms,
            validation_status=validation_status,
        )
        self._db.add(event)
        await self._db.flush()
        logger.debug(
            "Saved tool call %s (turn=%d, session=%s, status=%s)",
            tool_name, turn_index, session_id, validation_status.value,
        )
        return event

    async def get_transcript(self, session_id: str) -> list[ConversationTurn]:
        """Fetch all turns for a session, ordered by turn_index ASC."""
        result = await self._db.execute(
            select(ConversationTurn)
            .where(ConversationTurn.session_id == session_id)
            .order_by(ConversationTurn.turn_index)
        )
        return list(result.scalars().all())

    async def get_tool_calls(self, session_id: str) -> list[ToolCallEvent]:
        """Fetch all tool call events for a session, ordered by turn_index ASC."""
        result = await self._db.execute(
            select(ToolCallEvent)
            .where(ToolCallEvent.session_id == session_id)
            .order_by(ToolCallEvent.turn_index, ToolCallEvent.called_at)
        )
        return list(result.scalars().all())
