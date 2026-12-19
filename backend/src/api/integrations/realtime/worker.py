"""Start with python -m api.integrations.realtime.worker start. No external agent server required."""

from __future__ import annotations
import asyncio
import json
import logging
import os
import time
from uuid import UUID

import aiohttp

from api.db.session import AsyncSessionLocal
from api.routes.studio import revision
from .desk import Advisor, Desk, Gateway
from .speech import Speech, VoiceLoop
from .transport import Channel, WORKER, automated_caller
from . import jobs

log = logging.getLogger(__name__)


async def inbound(ctx):
    from livekit import rtc

    participant = await asyncio.wait_for(ctx.wait_for_participant(), 20)
    revision_id = os.getenv("QA_SIP_REVISION")
    trunk = os.getenv("QA_SIP_TRUNK_ID")
    if not (
        revision_id
        and trunk
        and participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
        and participant.attributes.get("sip.trunkID") == trunk
    ):
        raise ValueError("Unconfigured inbound route")
    async with AsyncSessionLocal() as db:
        rev = await revision(db, str(UUID(revision_id)))
        row = await jobs.reserve(db, rev, "tester@localhost", "sip", ctx.room.name, participant.identity)
        return row.id


async def serve(ctx, key):
    async with AsyncSessionLocal() as db:
        meta, profile, agent, build = await jobs.claim(db, key, ctx.room.name)
    client = bot = channel = desk = loop = None
    stop = asyncio.Event()
    started = time.monotonic()

    @ctx.room.on("participant_disconnected")
    def left(person):
        if person.identity == meta["identity"]:
            stop.set()

    @ctx.room.on("disconnected")
    def disconnected(*_):
        stop.set()

    try:
        if os.getenv("OPENAI_API_KEY"):
            from openai import AsyncOpenAI

            client = AsyncOpenAI(timeout=10, max_retries=0)
        desk = Desk(
            profile,
            operation_id=key,
            goal=meta.get("goal", "change"),
            gateway=Gateway(meta["revision_id"]) if meta["external"] else None,
            advisor=Advisor(client, os.getenv("QA_CHAT_MODEL") or "gpt-4o-mini") if client else None,
        )
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=10), trust_env=False
        ) as http:
            if meta["transport"] == "automated":
                stats = {"seconds": 0, "characters": 0}
                desk.meter["qa_caller_audio"] = stats
                bot = asyncio.create_task(
                    automated_caller(
                        ctx.room.name,
                        meta["identity"],
                        profile,
                        Speech(http, os.getenv("QA_CALLER_VOICE") or "aura-2-orion-en"),
                        stats,
                        goal=desk.goal,
                    )
                )
                bot.add_done_callback(lambda _: stop.set())
            participant = await asyncio.wait_for(ctx.wait_for_participant(identity=meta["identity"]), 32)
            started = time.monotonic()
            channel = Channel(ctx.room, participant)
            if meta.get("record"):
                from .recording import Capture

                channel.capture = Capture()
            await channel.open()

            async def checkpoint():
                snap = jobs.compute(desk, meta, agent, build, time.monotonic() - started, False)
                async with AsyncSessionLocal() as db:
                    return await jobs.heartbeat(db, key, meta, snap)

            if await checkpoint():
                return
            loop = VoiceLoop(desk, Speech(http), channel)
            await loop.run(checkpoint, stop)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if desk:
            desk.meter["transport_error"] = type(exc).__name__
        log.error("Voice session %s failed (%s)", key, type(exc).__name__)
    finally:
        if bot:
            bot.cancel()
            await asyncio.gather(bot, return_exceptions=True)
        try:
            async with AsyncSessionLocal() as db:
                if loop:
                    await loop.close()
                    view = jobs.compute(desk, meta, agent, build, time.monotonic() - started, True)
                    if meta.get("record"):
                        try:
                            view["recording_path"] = await asyncio.to_thread(channel.capture.write, key)
                        except OSError:
                            view["meter"]["recording_error"] = True
                    await jobs.finish(db, key, view)
                else:
                    await jobs.fail(
                        db, key, "Could not establish audio. Check the worker and caller connection."
                    )
        finally:
            if client:
                await client.close()
            if channel:
                await channel.close()
            from livekit import api

            try:
                await asyncio.wait_for(
                    ctx.api.room.delete_room(api.DeleteRoomRequest(room=ctx.room.name)), 6
                )
            except Exception:
                pass


async def entrypoint(ctx):
    from livekit.agents import AutoSubscribe

    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
    try:
        job = json.loads(ctx.job.metadata or "{}")
        key = str(UUID(job["run_id"])) if "run_id" in job else await inbound(ctx)
        await serve(ctx, key)
    finally:
        ctx.shutdown()


def main():
    from livekit.agents import AgentServer, cli

    server = AgentServer()
    server.rtc_session(agent_name=WORKER)(entrypoint)
    cli.run_app(server)


if __name__ == "__main__":
    main()
