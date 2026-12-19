"""Full-duplex PCM transport. Recognition stays active while the answer plays."""

from __future__ import annotations
import asyncio
from contextlib import aclosing
import json
import os
import time

import aiohttp

RATE = 16000
FRAME = 640  # 20 ms of little-endian mono PCM16


class Segments:
    def __init__(self):
        self.parts = []
        self.last = None

    def feed(self, event):
        if event.get("type") == "UtteranceEnd":
            return self.flush()
        if event.get("type") != "Results" or not event.get("is_final"):
            return ""
        alternative = event["channel"]["alternatives"][0]
        text = alternative["transcript"].strip()
        key = (event.get("start"), event.get("duration"), text)
        if key == self.last and key[0] is not None:
            return ""
        self.last = key
        if text:
            self.parts.append(text)
        return self.flush() if event.get("speech_final") else ""

    def flush(self):
        text = " ".join(self.parts)
        self.parts = []
        return text


class Speech:
    def __init__(self, http, voice=None):
        self.http = http
        self.voice = voice or os.getenv("QA_VOICE") or "aura-2-thalia-en"
        self.headers = {"Authorization": "Token " + os.environ["DEEPGRAM_API_KEY"]}

    async def synthesize(self, text):
        params = {
            "model": self.voice,
            "encoding": "linear16",
            "sample_rate": str(RATE),
            "container": "none",
        }
        async with self.http.post(
            "https://api.deepgram.com/v1/speak",
            params=params,
            json={"text": text},
            headers=self.headers,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=60, sock_read=12),
        ) as resp:
            if resp.status != 200:
                raise RuntimeError("Speech synthesis unavailable")
            buf = bytearray()
            async for part in resp.content.iter_chunked(FRAME * 4):
                buf.extend(part)
                while len(buf) >= FRAME:
                    yield bytes(buf[:FRAME])
                    del buf[:FRAME]
            if len(buf) % 2:
                raise ValueError("Truncated audio sample")
            if buf:
                yield bytes(buf).ljust(FRAME, b"\0")

    async def listen(self, incoming, meter, on_event):
        params = dict(
            model="nova-3",
            encoding="linear16",
            sample_rate=str(RATE),
            channels="1",
            language="en",
            interim_results="true",
            endpointing="650",
            utterance_end_ms="1300",
            vad_events="true",
            smart_format="true",
            punctuate="true",
        )
        async with self.http.ws_connect(
            "wss://api.deepgram.com/v1/listen",
            params=params,
            headers=self.headers,
            heartbeat=10,
            max_msg_size=262144,
        ) as socket:
            stats = meter["audio"]["user"]
            stats["stt_calls"] += 1
            last_sent = time.monotonic()

            async def publish():
                nonlocal last_sent
                async for chunk in incoming:
                    if not chunk:
                        continue
                    await socket.send_bytes(chunk)
                    stats["seconds"] += len(chunk) / (2 * RATE)
                    last_sent = time.monotonic()

            async def receive():
                async for msg in socket:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        event = json.loads(msg.data)
                        if event.get("type") == "Error":
                            raise RuntimeError("Recognition error")
                        await on_event(event)
                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        break
                raise RuntimeError("Speech recognition disconnected")

            async def keepalive():
                while True:
                    await asyncio.sleep(3)
                    if time.monotonic() - last_sent >= 2:
                        await socket.send_json({"type": "KeepAlive"})

            tasks = [asyncio.create_task(fn()) for fn in (publish, receive, keepalive)]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


async def single(text):
    yield text


class VoiceLoop:
    def __init__(self, desk, speech, channel, *, clock=time.monotonic, idle=10):
        self.desk, self.speech, self.channel = desk, speech, channel
        self.clock, self.idle = clock, idle
        self.segments = Segments()
        self.current = None
        self.finished = asyncio.Event()
        self.error = None
        self.last = self.clock()
        self.idle_since = self.last
        self.nudges = 0
        self.interruptible = True
        self.stopped = False

    async def play(self, replies):
        started = self.clock()
        first = None
        said = []
        try:
            async with aclosing(replies):
                async for text in replies:
                    if not text.strip():
                        continue
                    if self.desk.consent or self.desk.outcome:
                        self.interruptible = False
                    stats = self.desk.meter["audio"]["agent"]
                    stats["characters"] += len(text)
                    stats["tts_calls"] += 1
                    samples = 0
                    async with aclosing(self.speech.synthesize(text)) as audio:
                        async for pcm in audio:
                            await self.channel.write(pcm)
                            if first is None:
                                first = round((self.clock() - started) * 1000)
                            samples += len(pcm)
                            stats["seconds"] += len(pcm) / (2 * RATE)
                    if not samples:
                        raise RuntimeError("Empty speech")
                    await self.channel.drain()
                    said.append(text)
            if not said:
                raise RuntimeError("Empty reply")
            reply = " ".join(said)
            self.desk.line("agent", reply, latency_ms=first)
            self.desk.played(True)
            if self.desk.outcome:
                self.desk.meter["terminal_playout"] = True
            if first is not None:
                self.desk.meter.setdefault("first_audio_ms", []).append(first)
            await self.channel.transcript(reply, bool(self.desk.outcome))
            if self.desk.outcome:
                self.finished.set()
        except asyncio.CancelledError:
            self.desk.played(False)
            self.channel.clear()
            if not self.stopped:
                self.desk.meter["interruptions"] += 1
                self.desk.line("agent", " ".join(said + ["[interrupted]"]), latency_ms=first)
            raise
        except Exception as exc:
            self.desk.played(False)
            self.error = exc
            self.finished.set()
        finally:
            self.last = self.clock()
            self.idle_since = self.last

    def begin(self, stream):
        self.interruptible = True
        self.current = asyncio.create_task(self.play(stream))

    async def interrupt(self):
        if self.current and not self.current.done():
            if not self.interruptible or self.desk.consent or self.desk.outcome:
                return False
            self.current.cancel()
            await asyncio.gather(self.current, return_exceptions=True)
        return True

    async def event(self, event):
        if self.stopped or self.finished.is_set() or self.desk.outcome:
            return
        kind = event.get("type")
        if kind == "SpeechStarted":
            self.speech_start = self.clock()
            return
        partial = ""
        if kind == "Results":
            partial = event["channel"]["alternatives"][0]["transcript"].strip()
        text = self.segments.feed(event)
        if not (partial or text):
            return
        # Ignore brief acknowledgements during playout. Never decide from interim text.
        if (
            self.current
            and not self.current.done()
            and (text or partial).lower().strip(".,!? ") in {"uh", "um", "mhm", "mm", "uh huh"}
        ):
            return
        before = self.idle_since
        if not await self.interrupt():
            return
        self.last = self.clock()
        if not text:
            return
        self.nudges = 0
        pause = max(0, round((getattr(self, "speech_start", before) - before) * 1000))
        if (
            len(text) > 600
            or sum(t["role"] == "user" for t in self.desk.turns) >= self.desk.profile.max_turns
        ):
            self.begin(single(self.desk.handoff("turn_limit")))
        else:
            self.begin(self.desk.reply(text, pause))

    def check_idle(self):
        if self.finished.is_set() or self.desk.outcome or (self.current and not self.current.done()):
            return
        if self.clock() - self.last < self.idle:
            return
        self.last = self.clock()
        self.nudges += 1
        self.desk.can_confirm = False
        if self.nudges >= 3:
            self.desk.outcome = "stopped"
            self.begin(single("I haven't heard back. I'll end the test call."))
        else:
            self.desk.meter["silence_prompts"] += 1
            self.begin(single("Are you still there? " + self.desk.prompt()))

    async def close(self):
        self.stopped = True
        if self.current and not self.current.done():
            # A disconnect during a write cannot cancel its verification.
            if self.desk.consent and not self.desk.outcome:
                try:
                    await asyncio.wait_for(asyncio.shield(self.current), 16)
                except TimeoutError:
                    pass
            if not self.current.done():
                self.current.cancel()
            await asyncio.gather(self.current, return_exceptions=True)
        if not self.desk.outcome:
            self.desk.outcome = "interrupted"
        if self.desk.outcome == "completed" and not self.desk.meter.get("terminal_playout"):
            self.desk.meter["write_without_confirmation"] = True
            self.desk.outcome = "interrupted"

    async def run(self, checkpoint, stop, limit=240):
        self.begin(single(self.desk.screen(self.desk.profile.opening)))
        end = self.clock() + limit

        async def watch():
            while self.clock() < end:
                self.check_idle()
                if await checkpoint():
                    return
                await asyncio.sleep(1)

        tasks = [
            asyncio.create_task(c)
            for c in (
                self.speech.listen(self.channel.frames(), self.desk.meter, self.event),
                self.finished.wait(),
                stop.wait(),
                watch(),
            )
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if self.error:
                raise self.error
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.close()
