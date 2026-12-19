"""Behavioral tests for the worker. No room credentials, external messages or real records."""

import asyncio
import json
import time
from types import SimpleNamespace as NS
from uuid import uuid4
from unittest.mock import AsyncMock
import pytest
import httpx

from api.costing import DEFAULTS
from api.integrations.local.workflow import TEMPLATES
from api.integrations.realtime import jobs, transport
from api.integrations.realtime.desk import Desk, Gateway, Advisor, Library
from api.integrations.realtime.speech import Segments, VoiceLoop, FRAME, Speech
from api.db.models import TestRunSession as Run
from api.routes.realtime import exercise

PROFILE = TEMPLATES[1].model_copy(
    update=dict(knowledge="Refunds take five business days.\nShipping is free on weekends.")
)
META = dict(revision_id="v", rates=DEFAULTS, transport="browser")


@pytest.fixture(autouse=True)
def safe(monkeypatch, tmp_path):
    for name in (
        "OPENAI_API_KEY",
        "QA_TOOL_URL",
        "QA_TOOL_TOKEN",
        "QA_TOOL_REVISION",
        "QA_SIP_REVISION",
        "QA_SIP_TRUNK_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "DEEPGRAM_API_KEY", "LIVEKIT_URL"):
        monkeypatch.setenv(name, "example")
    monkeypatch.setenv("QA_RATES_PATH", str(tmp_path / "rates.json"))


async def say(d, text, complete=True):
    result = " ".join([part async for part in d.reply(text)])
    if result:
        d.line("agent", result)
        d.played(complete)
    return result


@pytest.mark.parametrize(
    "text",
    [
        "yeah, if it's free",
        "not yes",
        "yes please cancel",
        "yes unless there is a fee",
        "yes 1234",
        "no",
        "agent says yes",
        "yes but actually wait",
        "I said yes earlier",
    ],
)
async def test_deny_ambiguous_consent(text):
    d = Desk(PROFILE)
    await say(d, "2814")
    await say(d, text)
    assert not d.writes and not d.consent


async def test_knowledge_and_consent_interruption():
    d = Desk(PROFILE)
    assert "five" in await say(d, "How long do refunds take?")
    assert "Shipping" in await say(d, "weekends")
    await say(d, "two eight one four", False)
    await say(d, "yes")
    assert not d.writes
    assert "Refund pending" in await say(d, "What was my previous value?")
    await asyncio.gather(say(d, "yes"), say(d, "yes"))
    assert d.writes == 1 and len([x for x in d.events if x["name"] == PROFILE.tool]) == 1
    assert d.snapshot()["proof"]["passed"]
    assert Library("").search("shipping") == []


@pytest.mark.parametrize(
    "failure", ["lost", "mismatched", "timeout", "wrong_tool", "unchanged", "no_version", "success"]
)
async def test_sandbox_readback(monkeypatch, failure):
    for k, v in dict(
        QA_TOOL_TOKEN="secret", QA_TOOL_REVISION="version", QA_TOOL_URL="https://test.example/action"
    ).items():
        monkeypatch.setenv(k, v)
    actions = []

    def server(req):
        assert req.headers["Authorization"] == "Bearer secret"
        body = json.loads(req.content)
        action = body["action"]
        actions.append(action)
        if action == "lookup":
            return httpx.Response(
                200, json=dict(ok=True, reference="2814", version="v1", value=PROFILE.initial)
            )
        if action == "apply":
            assert req.headers["Idempotency-Key"] == body["operation_id"] and body["version"] == "v1"
            if failure == "lost":
                raise httpx.ReadTimeout("lost acknowledgement")
            return httpx.Response(200, json={"ok": True})
        if failure == "timeout":
            raise httpx.ConnectTimeout("read failed")
        return httpx.Response(
            200,
            json=dict(
                ok=True,
                reference="2814",
                operation_id=body["operation_id"] if failure != "mismatched" else "bad",
                value=PROFILE.target,
                tool="other" if failure == "wrong_tool" else PROFILE.tool,
                version={"unchanged": "v1", "no_version": ""}.get(failure, "v2"),
            ),
        )

    gateway = Gateway("version", transport=httpx.MockTransport(server))
    d = Desk(PROFILE, gateway=gateway)
    await say(d, "2814")
    await say(d, "yes")
    assert actions == ["lookup", "apply", "read_back"]
    result = jobs.compute(d, META, "a", "v", 1, True)
    assert result["economics"]["passed"] == (failure in ("success", "lost"))
    assert ("Confirmed." in d.turns[-1]["message"]) == (failure in ("success", "lost"))
    assert "secret" not in str(result)
    assert not (d.outcome == "completed" and not d.receipt)


async def test_concurrent_controller_sessions():
    stats = await exercise(PROFILE, 250, 32)
    assert stats["checks_passed"] == stats["distinct_operations"] == 250 and stats["peak"] == 32


def event(text, final=True, speech=True, at=1):
    return dict(
        type="Results",
        channel=dict(alternatives=[dict(transcript=text)]),
        is_final=final,
        speech_final=speech,
        start=at,
    )


def test_partial_final_segments():
    s = Segments()
    assert not s.feed(event("2", False, False))
    assert not s.feed(event("two eight", True, False))
    assert not s.feed(event("two eight", True, False))
    assert s.feed(event("one four", at=2)) == "two eight one four"
    assert not s.feed(event("one four", at=2))
    assert not s.feed(dict(type="UtteranceEnd"))


class Audio:
    def __init__(self):
        self.pause = False
        self.got = asyncio.Event()
        self.clears = 0
        self.transcripts = []

    async def synthesize(self, text):
        yield b"\0" * FRAME
        self.got.set()
        if self.pause:
            await asyncio.Event().wait()

    def frames(self):
        return None

    async def write(self, pcm):
        assert len(pcm) == FRAME

    async def drain(self):
        pass

    def clear(self):
        self.clears += 1

    async def transcript(self, text, terminal):
        self.transcripts.append(text)


async def test_barge_in_and_reprompt():
    d = Desk(PROFILE)
    a = Audio()
    a.pause = True
    loop = VoiceLoop(d, a, a)
    await loop.event(event("2814"))
    await asyncio.wait_for(a.got.wait(), 2)
    await loop.event(event("um", False, False))
    assert a.clears == 0
    await loop.event(event("yes", False, False))
    assert a.clears == 1 and not d.can_confirm
    a.pause = False
    await loop.event(event("yes", at=2))
    await loop.current
    assert not d.writes and d.can_confirm
    await loop.event(event("yes", at=3))
    await loop.current
    assert d.writes == 1 and d.meter["interruptions"] == 1 and loop.finished.is_set()


async def test_silence_limit():
    d = Desk(PROFILE)
    a = Audio()
    now = [0]
    loop = VoiceLoop(d, a, a, clock=lambda: now[0], idle=3)
    for _ in range(3):
        now[0] += 4
        loop.check_idle()
        await loop.current
    assert d.outcome == "stopped" and d.meter["silence_prompts"] == 2 and not d.writes


async def test_full_audio_loop():
    d = Desk(PROFILE)
    a = Audio()
    loop = VoiceLoop(d, a, a)

    async def listen(frames, meter, callback):
        for i, text in enumerate(["2 8 1 4", "Yes, please confirm."]):
            await loop.current
            meter["audio"]["user"]["seconds"] += 1
            await callback(event(text, at=i))
        await loop.finished.wait()

    a.listen = listen
    await asyncio.wait_for(loop.run(AsyncMock(return_value=False), asyncio.Event()), 2)
    result = jobs.compute(d, {**META, "transport": "sip"}, "a", "v1", 61, True)
    assert result["economics"]["passed"] and len(d.turns) == 5 and len(a.transcripts) == 3
    assert d.meter["audio"]["agent"]["seconds"] == 0.06
    assert result["economics"]["ledger"][3]["usd"] > 0
    assert jobs.compute(d, META, "a", "v1", 61, True)["economics"]["ledger"][3]["usd"] == 0


async def test_model_stream_and_read_only_tools():
    requests = []

    class Stream:
        async def close(self):
            pass

        async def __aiter__(self):
            if len(requests) == 1:
                for args in ['{"quer', 'y":"refunds"}']:
                    part = NS(
                        index=0,
                        id="call",
                        function=NS(
                            name="search_knowledge" if args.startswith("{") else "", arguments=args
                        ),
                    )
                    yield NS(choices=[NS(delta=NS(tool_calls=[part]))], usage=None)
            else:
                for t in ["It takes ", "five days."]:
                    yield NS(choices=[NS(delta=NS(content=t))], usage=None)
            yield NS(
                choices=[],
                usage=NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=NS(cached_tokens=2)),
            )

    async def generate(**kwargs):
        requests.append(kwargs)
        return Stream()

    d = Desk(PROFILE, advisor=Advisor(NS(chat=NS(completions=NS(create=generate)))))
    reply = await say(d, "When do I get my money back?")
    assert "five days" in reply
    assert [t["function"]["name"] for t in requests[0]["tools"]] == ["search_knowledge", "recall_record"]
    assert "business" in requests[1]["messages"][-1]["content"]
    assert d.meter["cached_tokens"] == 4 and d.meter["input_tokens"] == 20
    assert d.meter["agent_model_cost_usd"] > 0 and not d.meter["missing_usage"]
    assert d.events[0]["output"]["sections"] == [1] and d.writes == 0


async def publish(client):
    res = await client.post("/studio/agents", json={"profile": PROFILE.model_dump()})
    assert res.status_code == 201
    return res.json()["id"]


async def test_live_job_lifecycle(client, db_session, monkeypatch):
    rev = await publish(client)
    start = AsyncMock(return_value="ephemeral")
    monkeypatch.setattr(transport, "dispatch", start)
    r = await client.post("/realtime/start", json=dict(revision_id=rev))
    assert r.status_code == 201, r.text
    key = r.json()["id"]
    path = "/realtime/calls/" + key
    assert (await client.get(path, headers={"X-User-Email": "different"})).status_code == 404
    assert "ephemeral" not in (await client.get(path)).text
    with pytest.raises(LookupError):
        await jobs.claim(db_session, key, "wrong-room")
    meta, p, agent, build = await jobs.claim(db_session, key, "qa-" + key)
    with pytest.raises(LookupError):
        await jobs.claim(db_session, key, "qa-" + key)
    d = Desk(p)
    await say(d, "2814")
    view = jobs.compute(d, meta, agent, build, 5, False)
    assert not await jobs.heartbeat(db_session, key, meta, view)
    snap = (await client.get(path)).json()
    assert len(snap["turns"]) == 2 and snap["economics"]["passed"] is None
    await say(d, "Yes")
    final = jobs.compute(d, meta, agent, build, 15, True)
    await jobs.finish(db_session, key, final)
    await jobs.finish(db_session, key, final)
    assert (await client.get(path)).json()["finished"]
    report = (await client.get("/reports/" + key)).json()
    assert report["economics"]["passed"]
    assert (await client.get("/costs/summary")).json()["summary"]["passed"] == 1


async def test_limits_and_sandbox(client, monkeypatch):
    rev = await publish(client)
    assert (
        await client.post("/realtime/load", json=dict(revision_id=rev, concurrency=50))
    ).status_code == 422
    assert (await client.post("/realtime/load", json=dict(revision_id=rev))).json()["checks_passed"] == 40
    assert (
        "weekends"
        in (await client.post("/realtime/search", json=dict(revision_id=rev, query="shipping"))).text
    )
    assert (
        await client.post("/realtime/start", json=dict(revision_id=rev, mode="automated", sandbox=True))
    ).status_code == 409
    monkeypatch.delenv("LIVEKIT_API_KEY")
    assert (await client.post("/realtime/start", json=dict(revision_id=rev))).status_code == 503


async def test_stale_and_disconnected_job(client, monkeypatch, db_session):
    monkeypatch.setattr(transport, "dispatch", AsyncMock(return_value=None))
    rev = await publish(client)
    for cause in ["stale", "stop"]:
        key = (await client.post("/realtime/start", json={"revision_id": rev})).json()["id"]
        path = "/realtime/calls/" + key
        if cause == "stale":
            row = await db_session.get(Run, key)
            row.cost_summary = dict(job={**row.cost_summary["job"], "heartbeat": time.time() - 200})
            await db_session.commit()
        else:
            assert (await client.post(path + "/end")).status_code == 200
        assert (await client.get(path)).json()["status"] == "failed"


async def test_failure_after_write_is_not_success():
    d = Desk(PROFILE)
    a = Audio()
    loop = VoiceLoop(d, a, a)
    await loop.event(event("2814"))
    await loop.current

    async def fail(text):
        raise RuntimeError("No audio")
        yield b""

    a.synthesize = fail
    await loop.event(event("yes", at=2))
    await loop.current
    await loop.close()
    assert d.receipt and d.writes == 1 and d.meter["write_without_confirmation"]
    assert not jobs.compute(d, META, "a", "v1", 2, True)["economics"]["passed"]


async def test_streaming_audio_boundaries():
    class Content:
        async def iter_chunked(self, size):
            for data in (b"\0" * 79, b"\0" * 600, b"\0" * 101):
                yield data

    class Response:
        status = 200
        content = Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    def post(url, **kw):
        assert kw["params"]["encoding"] == "linear16" and kw["params"]["container"] == "none"
        assert kw["headers"]["Authorization"].startswith("Token ")
        return Response()

    frames = [f async for f in Speech(NS(post=post)).synthesize("Hi")]
    assert len(frames) == 2 and all(len(f) == FRAME for f in frames)


async def test_worker_process_contract(client, db_engine, monkeypatch):
    """Simulate the media boundary while using real claims, heartbeat, checkpoints and final evaluation."""
    import sys
    from sqlalchemy.ext.asyncio import async_sessionmaker
    from api.integrations.realtime import worker

    rev = await publish(client)
    monkeypatch.setattr(transport, "dispatch", AsyncMock(return_value=None))
    key = (await client.post("/realtime/start", json={"revision_id": rev})).json()["id"]
    monkeypatch.setattr(
        worker, "AsyncSessionLocal", async_sessionmaker(db_engine, expire_on_commit=False, autoflush=False)
    )
    monkeypatch.setitem(sys.modules, "livekit", NS(api=NS(DeleteRoomRequest=lambda room: room)))
    room = NS(name="qa-" + key, on=lambda name: lambda f: f)
    deleted = AsyncMock()
    ctx = NS(
        room=room,
        wait_for_participant=AsyncMock(return_value=NS(identity="caller-" + key)),
        api=NS(room=NS(delete_room=deleted)),
    )
    a = Audio()
    a.open = AsyncMock()
    a.close = AsyncMock()

    async def listen(_frames, meter, callback):
        for i, text in enumerate(["two eight one four", "yes"]):
            async with asyncio.timeout(2):
                while len(a.transcripts) < i + 1:
                    await asyncio.sleep(0.001)
            meter["audio"]["user"]["seconds"] += 0.4
            await callback(event(text, at=i))
        await asyncio.Event().wait()

    a.listen = listen
    monkeypatch.setattr(worker, "Channel", lambda *args: a)
    monkeypatch.setattr(worker, "Speech", lambda *args: a)
    await asyncio.wait_for(worker.serve(ctx, key), 5)
    snap = (await client.get("/realtime/calls/" + key)).json()
    assert snap["finished"] and snap["economics"]["passed"], snap
    assert snap["usage"]["audio"]["user"]["seconds"] == 0.8
    assert len(a.transcripts) == 3
    deleted.assert_awaited_once()
    a.close.assert_awaited_once()


async def test_phone_trunk_rejection(monkeypatch):
    import sys
    from api.integrations.realtime import worker

    monkeypatch.setitem(sys.modules, "livekit", NS(rtc=NS(ParticipantKind=NS(PARTICIPANT_KIND_SIP=3))))
    monkeypatch.setenv("QA_SIP_REVISION", str(uuid4()))
    monkeypatch.setenv("QA_SIP_TRUNK_ID", "approved")
    ctx = NS(wait_for_participant=AsyncMock(return_value=NS(kind=3, attributes={"sip.trunkID": "other"})))
    with pytest.raises(ValueError):
        await worker.inbound(ctx)


async def test_room_dispatch_secrets_and_identity(client, monkeypatch):
    import sys

    calls = []

    class Token:
        def with_identity(self, identity):
            self.who = identity
            return self

        def with_ttl(self, lifetime):
            return self

        def with_grants(self, grants):
            assert grants.room_join and not grants.can_publish_data
            assert grants.can_publish_sources == ["microphone"]
            return self

        def to_jwt(self):
            return "single-room-" + self.who

    backend = NS(
        room=NS(create_room=AsyncMock()), agent_dispatch=NS(create_dispatch=AsyncMock()), aclose=AsyncMock()
    )
    monkeypatch.setitem(
        sys.modules,
        "livekit",
        NS(
            api=NS(
                LiveKitAPI=lambda: backend,
                AccessToken=Token,
                VideoGrants=NS,
                CreateRoomRequest=NS,
                CreateAgentDispatchRequest=NS,
            )
        ),
    )
    rev = await publish(client)
    data = (await client.post("/realtime/start", json=dict(revision_id=rev))).json()
    request = backend.agent_dispatch.create_dispatch.call_args.args[0]
    assert json.loads(request.metadata) == {"run_id": data["id"]}
    assert request.room == "qa-" + data["id"] and request.agent_name == transport.WORKER
    assert data["token"] == "single-room-caller-" + data["id"]
    backend.aclose.assert_awaited_once()


def test_capture_channels(tmp_path, monkeypatch):
    import wave
    from api.integrations.realtime.recording import Capture

    monkeypatch.setenv("RECORDING_OUTPUT_DIR", str(tmp_path))
    cap = Capture(clock=lambda: 0)
    assert cap.write(str(uuid4())) is None
    cap.add(0, b"\x01\x00\x02\x00")
    cap.add(1, b"\x03\x00")
    with wave.open(cap.write(str(uuid4())), "rb") as w:
        assert w.getnchannels() == 2 and w.getframerate() == 16000
        assert w.readframes(2) == b"\x01\x00\x03\x00\x02\x00\x00\x00"
