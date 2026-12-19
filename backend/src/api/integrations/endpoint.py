"""Optional, server-configured turn endpoint. Send synthetic QA traffic to a sandbox only."""

from __future__ import annotations

import asyncio
import json
import os
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictBool

ENDPOINT = "local-endpoint"


def address():
    value = os.getenv("QA_AGENT_URL", "").strip()
    if not value:
        return None
    try:
        url = urlsplit(value)
        local = url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1")
        if (
            (url.scheme != "https" and not local)
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or url.port == 0
        ):
            return None
        return value
    except ValueError:
        return None


def definition():
    if not address():
        raise LookupError("Configure a valid QA_AGENT_URL")
    return dict(
        agent_id=ENDPOINT,
        agent_name=os.getenv("QA_AGENT_NAME") or "Connected test agent",
        runtime="local",
        voice_agent_type="VOICE_PIPELINE",
        call_direction="inbound",
        system_prompt=dict(
            prompt_id=ENDPOINT,
            prompt_type="base_prompt",
            prompt=os.getenv("QA_AGENT_PROMPT") or "Help the caller with their support request.",
            opening_dialogue=os.getenv("QA_AGENT_OPENING") or "Hello, how can I help?",
        ),
        llm_config={"provider": "endpoint"},
        stt_config={"provider": "sarvam"},
        tts_config={"provider": "sarvam"},
        allow_interruptions=False,
    )


class Output(BaseModel):
    model_config = ConfigDict(extra="allow")
    ok: StrictBool


class ToolCall(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_.:-]{1,96}$")
    arguments: dict = Field(default_factory=dict)
    output: Output
    duration_ms: float = Field(default=0, ge=0, le=3600000, allow_inf_nan=False)


class Reply(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=3000)
    is_terminal: StrictBool
    tool_calls: list[ToolCall] = Field(default_factory=list, max_length=32)
    usage: dict | None = None
    model: str | None = Field(None, max_length=120)


def _client():
    return httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=20)


async def send_turn(session_id, turn_index, message):
    url = address()
    if not url or not session_id:
        raise ValueError("Missing test endpoint or session")
    headers = {"Idempotency-Key": f"{session_id}:{turn_index}", "Accept-Encoding": "identity"}
    if token := os.getenv("QA_AGENT_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    data = {"session_id": str(session_id), "turn_index": turn_index, "message": message}
    # A timeout may follow a committed action. Never replay a request on our own.
    try:
        async with asyncio.timeout(30), _client() as client:
            async with client.stream("POST", url, headers=headers, json=data) as response:
                response.raise_for_status()
                content = bytearray()
                async for part in response.aiter_bytes():
                    if len(content) + len(part) > 131072:
                        raise ValueError("Response too large")
                    content.extend(part)
        obj = json.loads(content)
        json.dumps(obj, allow_nan=False)
        return Reply.model_validate(obj)
    except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
        raise RuntimeError(
            "Agent turn failed or returned invalid data. Check the sandbox before retrying."
        ) from None
