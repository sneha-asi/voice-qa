"""Sarvam.ai streaming STT + TTS plugins for LiveKit agent-to-agent simulation.

Implements the livekit-agents plugin interface (stt.STT / tts.TTS).

Both SarvamStreamingSTT and SarvamStreamingTTS are first-class streaming providers:
  - STT: WebSocket wss://api.sarvam.ai/speech-to-text/ws — 50ms PCM chunks
  - TTS: WebSocket wss://api.sarvam.ai/text-to-speech/ws — streaming audio frames

Used by voice_plugin_factory.py when voice_config.stt_provider = "sarvam" (default).
Existing batch-mode sarvam.py (SarvamSTT/SarvamTTS via STTInterface/TTSInterface) is
preserved for non-voice runs and STT/TTS Recommender.
"""
from __future__ import annotations

import asyncio
import base64
import enum
import json
import logging
import os
import weakref
from dataclasses import dataclass, replace
from typing import Literal
from urllib.parse import urlencode

import aiohttp
import numpy as np
from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    stt,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer
from livekit.agents.utils.misc import is_given

logger = logging.getLogger(__name__)

# ── STT constants ──────────────────────────────────────────────────────────────

SARVAM_STT_BASE_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_STT_STREAMING_URL = "wss://api.sarvam.ai/speech-to-text/ws"
SARVAM_STT_TRANSLATE_BASE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_STT_TRANSLATE_STREAMING_URL = "wss://api.sarvam.ai/speech-to-text-translate/ws"

SarvamSTTModels = Literal["saarika:v2.5", "saaras:v2.5", "saaras:v3"]
SarvamSTTModes = Literal["transcribe", "translate", "verbatim", "translit", "codemix"]

ALLOWED_MODES: set[str] = {"transcribe", "translate", "verbatim", "translit", "codemix"}

# ── TTS constants ──────────────────────────────────────────────────────────────

SARVAM_TTS_BASE_URL = "https://api.sarvam.ai/text-to-speech"
SARVAM_TTS_WS_URL = "wss://api.sarvam.ai/text-to-speech/ws"

SarvamTTSModels = Literal["bulbul:v2", "bulbul:v3-beta"]

MODEL_SPEAKER_COMPATIBILITY = {
    "bulbul:v2": {
        "all": ["anushka", "manisha", "vidya", "arya", "abhilash", "karun", "hitesh"],
    },
    "bulbul:v3-beta": {
        "all": [
            "shubh", "ritu", "rahul", "pooja", "simran", "kavya", "amit",
            "rohan", "dev", "ishita", "shreya", "manan", "sumit", "priya", "aditya",
            "kabir", "neha", "varun", "roopa", "aayan", "ashutosh", "advait",
            "amelia", "sophia",
        ],
    },
}


# ── STT helper structs ─────────────────────────────────────────────────────────

class _ConnState(enum.Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    FAILED = "failed"


@dataclass
class _STTOptions:
    language: str
    api_key: str
    model: str = "saaras:v3"
    mode: str = "transcribe"
    streaming_url: str = SARVAM_STT_STREAMING_URL
    prompt: str | None = None
    sample_rate: int = 16000
    high_vad_sensitivity: bool | None = None


def _build_stt_ws_url(opts: _STTOptions) -> str:
    params: dict[str, str] = {
        "language-code": opts.language,
        "model": opts.model,
        "vad_signals": "true",
        "sample_rate": str(opts.sample_rate),
    }
    if opts.high_vad_sensitivity is not None:
        params["high_vad_sensitivity"] = str(opts.high_vad_sensitivity).lower()
    if opts.model == "saaras:v3":
        params["mode"] = opts.mode
    return f"{opts.streaming_url}?{urlencode(params)}"


# ── SarvamStreamingSTT ─────────────────────────────────────────────────────────

class SarvamStreamingSTT(stt.STT):
    """Sarvam.ai WebSocket streaming STT — livekit-agents plugin interface.

    Sends 50ms base64-encoded PCM chunks via WebSocket.
    Default: saaras:v3 model, 16kHz mono.
    Emits FINAL_TRANSCRIPT events (same interface as deepgram.STT).
    """

    def __init__(
        self,
        *,
        language: str = "en-IN",
        model: SarvamSTTModels | str = "saaras:v3",
        mode: SarvamSTTModes | str = "transcribe",
        api_key: str | None = None,
        sample_rate: int = 16000,
        prompt: str | None = None,
        high_vad_sensitivity: bool | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=True, interim_results=True)
        )
        self._api_key = api_key or os.environ.get("SARVAM_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Sarvam API key required. Set SARVAM_API_KEY or pass api_key="
            )
        self._opts = _STTOptions(
            language=language,
            api_key=self._api_key,
            model=model,
            mode=mode,
            sample_rate=sample_rate,
            prompt=prompt,
            high_vad_sensitivity=high_vad_sensitivity,
        )
        self._session = http_session
        self._streams: weakref.WeakSet[_SarvamSpeechStream] = weakref.WeakSet()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Sarvam"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs: object,
    ) -> stt.SpeechEvent:
        """Batch (non-streaming) recognition — send WAV file via REST."""
        lang = language if is_given(language) else self._opts.language
        mdl = model if is_given(model) else self._opts.model

        wav_bytes = rtc.combine_audio_frames(buffer).to_wav_bytes()
        form_data = aiohttp.FormData()
        form_data.add_field("file", wav_bytes, filename="audio.wav", content_type="audio/wav")
        form_data.add_field("language_code", str(lang))
        form_data.add_field("model", str(mdl))

        headers = {"api-subscription-key": self._api_key}
        try:
            async with self._ensure_session().post(
                SARVAM_STT_BASE_URL,
                data=form_data,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=conn_options.timeout),
            ) as res:
                if res.status != 200:
                    body = await res.text()
                    raise APIStatusError(
                        message="Sarvam STT error", status_code=res.status, body=body
                    )
                data = await res.json()
                text = data.get("transcript", "")
                return stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    alternatives=[stt.SpeechData(language=str(lang), text=text, confidence=1.0)],
                )
        except asyncio.TimeoutError as exc:
            raise APITimeoutError("Sarvam STT timed out") from exc
        except aiohttp.ClientError as exc:
            raise APIConnectionError(f"Sarvam STT connection error: {exc}") from exc

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs: object,
    ) -> _SarvamSpeechStream:
        lang = language if is_given(language) else self._opts.language
        stream_opts = _STTOptions(
            language=str(lang),
            api_key=self._api_key or "",
            model=self._opts.model,
            mode=self._opts.mode,
            sample_rate=self._opts.sample_rate,
            prompt=self._opts.prompt,
            high_vad_sensitivity=self._opts.high_vad_sensitivity,
        )
        # Use parent's session if available (preserves SSL config); otherwise create a plain one
        session = self._session if self._session else aiohttp.ClientSession()
        stream = _SarvamSpeechStream(
            stt=self,
            opts=stream_opts,
            conn_options=conn_options,
            http_session=session,
        )
        self._streams.add(stream)
        return stream


class _SarvamSpeechStream(stt.SpeechStream):
    """Streaming speech recognition over Sarvam WebSocket."""

    _CHUNK_DURATION_MS = 50

    def __init__(
        self,
        *,
        stt: SarvamStreamingSTT,
        opts: _STTOptions,
        conn_options: APIConnectOptions,
        http_session: aiohttp.ClientSession,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate)
        self._opts = opts
        self._session = http_session
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._connection_state = _ConnState.DISCONNECTED
        self._connection_lock = asyncio.Lock()
        self._reconnect_event = asyncio.Event()
        self._speaking = False
        self._chunk_size = max(
            int(opts.sample_rate * self._CHUNK_DURATION_MS / 1000), 1
        )

    async def aclose(self) -> None:
        async with self._connection_lock:
            self._connection_state = _ConnState.DISCONNECTED
        try:
            if self._ws and not self._ws.closed:
                await self._ws.close()
        except Exception as exc:
            logger.warning("Error closing Sarvam STT WebSocket: %s", exc)
        finally:
            self._ws = None
        try:
            await super().aclose()
        except Exception:
            pass
        try:
            if self._session and not self._session.closed:
                await self._session.close()
        except Exception:
            pass

    async def _run(self) -> None:
        max_retries = getattr(self._conn_options, "max_retry_count", 3)
        for attempt in range(max_retries + 1):
            try:
                await self._run_connection()
                return
            except (aiohttp.ClientConnectorError, asyncio.TimeoutError) as exc:
                if attempt == max_retries:
                    async with self._connection_lock:
                        self._connection_state = _ConnState.FAILED
                    raise APIConnectionError(
                        f"Sarvam STT WebSocket failed after {max_retries} retries"
                    ) from exc
                wait = min(2 ** attempt, 30)
                async with self._connection_lock:
                    self._connection_state = _ConnState.RECONNECTING
                logger.warning(
                    "Sarvam STT reconnecting in %ss (attempt %d/%d)",
                    wait, attempt + 1, max_retries + 1,
                )
                await asyncio.sleep(wait)
            except Exception as exc:
                async with self._connection_lock:
                    self._connection_state = _ConnState.FAILED
                raise APIConnectionError(f"Sarvam STT failed: {exc}") from exc

    async def _run_connection(self) -> None:
        async with self._connection_lock:
            self._connection_state = _ConnState.CONNECTING

        ws_url = _build_stt_ws_url(self._opts)
        headers = {"api-subscription-key": self._opts.api_key}

        ws = await asyncio.wait_for(
            self._session.ws_connect(ws_url, headers=headers),
            self._conn_options.timeout,
        )
        self._ws = ws

        async with self._connection_lock:
            self._connection_state = _ConnState.CONNECTED
        logger.info("Sarvam STT WebSocket connected (model=%s)", self._opts.model)

        if self._opts.model.startswith("saaras") and self._opts.prompt:
            await ws.send_str(json.dumps({"prompt": self._opts.prompt, "type": "config"}))

        audio_task = asyncio.create_task(self._process_audio(ws))
        message_task = asyncio.create_task(self._process_messages(ws))
        reconnect_task = asyncio.create_task(self._reconnect_event.wait())

        try:
            done, pending = await asyncio.wait(
                [audio_task, message_task, reconnect_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            if reconnect_task in done:
                self._reconnect_event.clear()
                return
            for task in done:
                if task != reconnect_task:
                    exc = task.exception()
                    if exc:
                        raise exc
        finally:
            for task in [audio_task, message_task, reconnect_task]:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
            try:
                if ws and not ws.closed:
                    await ws.close()
            except Exception:
                pass

    async def _process_audio(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        audio_buffer: list[int] = []
        chunk_size = self._chunk_size
        end_of_stream = json.dumps(
            {"type": "end_of_stream", "audio": {
                "data": "", "encoding": "audio/wav",
                "sample_rate": self._opts.sample_rate,
            }}
        )
        try:
            async for frame in self._input_ch:
                if isinstance(frame, rtc.AudioFrame):
                    arr = np.frombuffer(frame.data.tobytes(), dtype=np.int16)
                    audio_buffer.extend(arr.tolist())
                    while len(audio_buffer) >= chunk_size:
                        chunk = np.array(audio_buffer[:chunk_size], dtype=np.int16)
                        b64 = base64.b64encode(chunk.tobytes()).decode("utf-8")
                        msg = {"audio": {
                            "data": b64,
                            "encoding": "audio/wav",
                            "sample_rate": self._opts.sample_rate,
                        }}
                        await ws.send_str(json.dumps(msg))
                        audio_buffer = audio_buffer[chunk_size:]
                elif isinstance(frame, self._FlushSentinel):
                    await ws.send_str(end_of_stream)
        except Exception as exc:
            logger.error("Sarvam STT audio processing error: %s", exc)
            raise

    async def _process_messages(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    await self._handle_server_message(data)
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
        except Exception as exc:
            logger.error("Sarvam STT message processing error: %s", exc)
            raise

    async def _handle_server_message(self, data: dict) -> None:
        msg_type = data.get("type", "")

        if msg_type == "speech_started" or data.get("speech_final") is False:
            if not self._speaking:
                self._speaking = True
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH)
                )

        elif msg_type in ("transcript", "final") or data.get("speech_final") is True:
            transcript = (
                data.get("transcript")
                or data.get("text")
                or (data.get("channel", {}) or {}).get("alternatives", [{}])[0].get("transcript", "")
                or ""
            )
            if transcript:
                self._speaking = False
                self._event_ch.send_nowait(
                    stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                        alternatives=[
                            stt.SpeechData(
                                language=self._opts.language,
                                text=transcript,
                                confidence=data.get("confidence", 1.0),
                            )
                        ],
                    )
                )
                self._event_ch.send_nowait(
                    stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH)
                )


# ── TTS helper structs ─────────────────────────────────────────────────────────

@dataclass
class _TTSOptions:
    target_language_code: str
    api_key: str
    model: str = "bulbul:v2"
    speaker: str = "anushka"
    speech_sample_rate: int = 22050
    pitch: float = 0.0
    pace: float = 1.0
    loudness: float = 1.0
    enable_preprocessing: bool = False
    send_completion_event: bool = True


# ── SarvamStreamingTTS ─────────────────────────────────────────────────────────

class SarvamStreamingTTS(tts.TTS):
    """Sarvam.ai streaming TTS — livekit-agents plugin interface.

    Default: bulbul:v2, speaker="anushka", 22050Hz.
    Emits audio frames via WebSocket.
    """

    def __init__(
        self,
        *,
        target_language_code: str = "en-IN",
        model: SarvamTTSModels | str = "bulbul:v2",
        speaker: str | None = None,
        speech_sample_rate: int = 22050,
        num_channels: int = 1,
        pitch: float = 0.0,
        pace: float = 1.0,
        loudness: float = 1.0,
        enable_preprocessing: bool = False,
        api_key: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True),
            sample_rate=speech_sample_rate,
            num_channels=num_channels,
        )
        self._api_key = api_key or os.environ.get("SARVAM_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Sarvam API key required. Set SARVAM_API_KEY or pass api_key="
            )
        if speaker is None:
            speaker = "shubh" if model in ("bulbul:v3-beta", "bulbul:v3") else "anushka"

        self._opts = _TTSOptions(
            target_language_code=target_language_code,
            api_key=self._api_key,
            model=model,
            speaker=speaker,
            speech_sample_rate=speech_sample_rate,
            pitch=pitch,
            pace=pace,
            loudness=loudness,
            enable_preprocessing=enable_preprocessing,
        )
        self._session = http_session
        self._streams: weakref.WeakSet[_SarvamSynthesizeStream] = weakref.WeakSet()

        self._pool: utils.ConnectionPool[aiohttp.ClientWebSocketResponse] = (
            utils.ConnectionPool(
                connect_cb=self._connect_ws,
                close_cb=self._close_ws,
                max_session_duration=3600,
                mark_refreshed_on_get=False,
            )
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Sarvam"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _connect_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        session = self._ensure_session()
        headers = {
            "api-subscription-key": self._opts.api_key,
            "User-Agent": "Voice-TTS/1.0",
        }
        ws_url = (
            f"{SARVAM_TTS_WS_URL}?model={self._opts.model}"
            f"&send_completion_event={str(self._opts.send_completion_event).lower()}"
        )
        try:
            return await asyncio.wait_for(
                session.ws_connect(ws_url, headers=headers), timeout
            )
        except Exception as exc:
            raise APIConnectionError(f"Sarvam TTS WebSocket connection failed: {exc}") from exc

    async def _close_ws(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        await ws.close()

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions | None = None,
    ) -> _SarvamChunkedStream:
        if conn_options is None:
            conn_options = DEFAULT_API_CONNECT_OPTIONS
        return _SarvamChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(
        self,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> _SarvamSynthesizeStream:
        stream = _SarvamSynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()
        await self._pool.aclose()


class _SarvamChunkedStream(tts.ChunkedStream):
    """Non-streaming (REST) TTS — fallback when WebSocket not needed."""

    def __init__(
        self, *, tts: SarvamStreamingTTS, input_text: str, conn_options: APIConnectOptions
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        payload: dict = {
            "target_language_code": self._opts.target_language_code,
            "text": self._input_text,
            "speaker": self._opts.speaker,
            "pace": self._opts.pace,
            "speech_sample_rate": self._opts.speech_sample_rate,
            "enable_preprocessing": self._opts.enable_preprocessing,
            "model": self._opts.model,
        }
        if self._opts.model == "bulbul:v2":
            payload["pitch"] = self._opts.pitch
            payload["loudness"] = self._opts.loudness

        headers = {
            "api-subscription-key": self._opts.api_key,
            "Content-Type": "application/json",
        }
        try:
            async with self._tts._ensure_session().post(
                SARVAM_TTS_BASE_URL, json=payload, headers=headers,
                timeout=aiohttp.ClientTimeout(total=self._conn_options.timeout),
            ) as res:
                if res.status != 200:
                    body = await res.text()
                    raise APIStatusError(
                        message="Sarvam TTS error", status_code=res.status, body=body
                    )
                data = await res.json()
                audios = data.get("audios", [])
                if audios:
                    raw = base64.b64decode(audios[0])
                    # AudioEmitter.initialize() must be called before push().
                    # Sarvam returns raw 16-bit signed PCM; mime_type="audio/pcm"
                    # tells livekit-agents to decode it via AudioByteStream.
                    output_emitter.initialize(
                        request_id=data.get("request_id", ""),
                        sample_rate=self._opts.speech_sample_rate,
                        num_channels=1,
                        mime_type="audio/pcm",
                    )
                    output_emitter.push(raw)
                    output_emitter.flush()
        except asyncio.TimeoutError as exc:
            raise APITimeoutError("Sarvam TTS timed out") from exc
        except aiohttp.ClientError as exc:
            raise APIConnectionError(f"Sarvam TTS connection error: {exc}") from exc


class _SarvamSynthesizeStream(tts.SynthesizeStream):
    """Streaming TTS via Sarvam WebSocket."""

    def __init__(self, *, tts: SarvamStreamingTTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts = tts
        self._opts = replace(tts._opts)
        self._word_tokenizer = tokenize.basic.SentenceTokenizer()

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        async with self._tts._pool.connection(timeout=self._conn_options.timeout) as ws:
            await self._stream_ws(ws, output_emitter)

    async def _stream_ws(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        output_emitter: tts.AudioEmitter,
    ) -> None:
        async def send_text() -> None:
            async for segment in self._input_ch:
                if isinstance(segment, str):
                    payload = {
                        "text": segment,
                        "speaker": self._opts.speaker,
                        "target_language_code": self._opts.target_language_code,
                        "pace": self._opts.pace,
                        "speech_sample_rate": self._opts.speech_sample_rate,
                        "enable_preprocessing": self._opts.enable_preprocessing,
                    }
                    if self._opts.model == "bulbul:v2":
                        payload["pitch"] = self._opts.pitch
                        payload["loudness"] = self._opts.loudness
                    await ws.send_str(json.dumps(payload))
            # Signal end of input
            await ws.send_str(json.dumps({"type": "end"}))

        async def recv_audio() -> None:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    if data.get("type") == "completion":
                        break
                    audio_b64 = data.get("audio")
                    if audio_b64:
                        raw = base64.b64decode(audio_b64)
                        frame = rtc.AudioFrame(
                            data=raw,
                            sample_rate=self._opts.speech_sample_rate,
                            num_channels=1,
                            samples_per_channel=len(raw) // 2,
                        )
                        output_emitter.push(frame)
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
            output_emitter.flush()

        send_task = asyncio.create_task(send_text())
        recv_task = asyncio.create_task(recv_audio())
        try:
            await asyncio.gather(send_task, recv_task)
        except Exception as exc:
            for t in [send_task, recv_task]:
                if not t.done():
                    t.cancel()
            raise APIConnectionError(f"Sarvam TTS streaming error: {exc}") from exc
