"""Named LiveKit dispatch, restricted caller grants and a bidirectional 16 kHz audio channel."""

from __future__ import annotations
import asyncio
from datetime import timedelta
import json
import os
from .speech import RATE

WORKER = "qa-realtime"


def missing():
    return [
        name
        for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "DEEPGRAM_API_KEY")
        if not os.getenv(name, "").strip()
    ]


def ticket(room, identity):
    from livekit import api

    return (
        api.AccessToken()
        .with_identity(identity)
        .with_ttl(timedelta(minutes=5))
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=False,
                can_publish_sources=["microphone"],
            )
        )
        .to_jwt()
    )


async def dispatch(run):
    from livekit import api

    room = run.livekit_room_name
    meta = run.cost_summary["job"]
    token = ticket(room, meta["identity"]) if meta["transport"] == "browser" else None
    client = api.LiveKitAPI()
    try:
        async with asyncio.timeout(14):
            await client.room.create_room(
                api.CreateRoomRequest(name=room, empty_timeout=60, departure_timeout=10)
            )
            await client.agent_dispatch.create_dispatch(
                api.CreateAgentDispatchRequest(
                    room=room, agent_name=WORKER, metadata=json.dumps({"run_id": run.id})
                )
            )
        return token
    except Exception:
        try:
            await asyncio.wait_for(client.room.delete_room(api.DeleteRoomRequest(room=room)), 5)
        except Exception:
            pass
        raise
    finally:
        await client.aclose()


class Channel:
    def __init__(self, room, participant=None):
        self.room, self.participant = room, participant
        self.capture = None
        self.source = None
        self.stream = None

    async def open(self):
        from livekit import rtc

        self.source = rtc.AudioSource(RATE, 1, queue_size_ms=100)
        self.track = rtc.LocalAudioTrack.create_audio_track("voice", self.source)
        await self.room.local_participant.publish_track(
            self.track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        )
        if self.participant:
            self.stream = rtc.AudioStream.from_participant(
                participant=self.participant,
                track_source=rtc.TrackSource.SOURCE_MICROPHONE,
                sample_rate=RATE,
                num_channels=1,
            )

    async def frames(self):
        async for event in self.stream:
            data = bytes(event.frame.data)
            if self.capture:
                self.capture.add(0, data)
            yield data

    async def write(self, pcm):
        from livekit import rtc

        await self.source.capture_frame(
            rtc.AudioFrame(data=pcm, sample_rate=RATE, num_channels=1, samples_per_channel=len(pcm) // 2)
        )
        if self.capture:
            self.capture.add(1, pcm)

    async def drain(self):
        await self.source.wait_for_playout()

    def clear(self):
        self.source.clear_queue()

    async def transcript(self, text, terminal):
        if self.participant and self.participant.attributes.get("sip.trunkID"):
            return
        await self.room.local_participant.send_text(
            text,
            topic="lk.transcription",
            attributes={"lk.transcription_final": "true", "qa.terminal": "yes" if terminal else "no"},
        )

    async def close(self):
        if self.stream:
            await self.stream.aclose()
        if self.source:
            await self.source.aclose()


async def automated_caller(room_name, identity, profile, speech, harness, goal="change"):
    """Second room participant. Its speech travels over the microphone track, never to the controller directly."""
    from livekit import rtc

    room = rtc.Room()
    channel = Channel(room)
    queue = asyncio.Queue(maxsize=20)
    readers = set()

    def read(reader, sender):
        async def consume():
            await reader.read_all()
            if not queue.full():
                queue.put_nowait(reader.info.attributes.get("qa.terminal") == "yes")

        task = asyncio.create_task(consume())
        readers.add(task)
        task.add_done_callback(readers.discard)

    room.register_text_stream_handler("lk.transcription", read)
    try:
        await room.connect(os.environ["LIVEKIT_URL"], ticket(room_name, identity))
        await channel.open()
        for text in (
            "My reference is " + " ".join(profile.reference) + ".",
            "No, keep it." if goal == "decline" else "Yes, please confirm.",
            "Please transfer me to a specialist.",
        ):
            if await asyncio.wait_for(queue.get(), 60):
                await asyncio.sleep(1)
                return
            await asyncio.sleep(0.4)
            harness["characters"] += len(text)
            async for pcm in speech.synthesize(text):
                await channel.write(pcm)
                harness["seconds"] += len(pcm) / (2 * RATE)
            await channel.drain()
        await asyncio.wait_for(queue.get(), 40)
        await asyncio.sleep(1)
    finally:
        for task in list(readers):
            task.cancel()
        await channel.close()
        await room.disconnect()
