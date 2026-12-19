"""Edge-TTS wrapper as a LiveKit-agents compatible TTS plugin.

Free TTS using Microsoft Edge's online service — no API key required.
Indian English voices: en-IN-NeerjaNeural (female), en-IN-PrabhatNeural (male).

Used as fallback when Sarvam/Deepgram are unavailable or out of credits.
"""
import asyncio
import io
import logging
import uuid
from typing import AsyncIterator

import edge_tts
from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, tts

logger = logging.getLogger(__name__)

# Voice mapping by language
_VOICES = {
    "en-IN": "en-IN-NeerjaNeural",
    "en-US": "en-US-JennyNeural",
    "hi-IN": "hi-IN-SwaraNeural",
}
_DEFAULT_VOICE = "en-IN-NeerjaNeural"
_SAMPLE_RATE = 16000
_NUM_CHANNELS = 1


class EdgeStreamingTTS(tts.TTS):
    """LiveKit-agents compatible TTS using edge-tts (free, no API key)."""

    def __init__(
        self,
        *,
        language: str = "en-IN",
        voice: str | None = None,
        sample_rate: int = _SAMPLE_RATE,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=_NUM_CHANNELS,
        )
        self._voice = voice or _VOICES.get(language, _DEFAULT_VOICE)
        self._sample_rate = sample_rate
        logger.info("EdgeStreamingTTS initialized (voice=%s)", self._voice)

    def synthesize(self, text: str, *, conn_options=None) -> "tts.ChunkedStream":
        return _EdgeChunkedStream(
            tts_instance=self,
            input_text=text,
            voice=self._voice,
            sample_rate=self._sample_rate,
            conn_options=conn_options or DEFAULT_API_CONNECT_OPTIONS,
        )

    def stream(self, *, conn_options=None) -> "tts.SynthesizeStream":
        return _EdgeSynthesizeStream(
            tts_instance=self,
            voice=self._voice,
            sample_rate=self._sample_rate,
            conn_options=conn_options or DEFAULT_API_CONNECT_OPTIONS,
        )


class _EdgeChunkedStream(tts.ChunkedStream):
    """Single-shot synthesis: text → audio frames."""

    def __init__(self, *, tts_instance, input_text: str, voice: str, sample_rate: int, conn_options=None):
        super().__init__(
            tts=tts_instance,
            input_text=input_text,
            conn_options=conn_options or DEFAULT_API_CONNECT_OPTIONS,
        )
        self._voice = voice
        self._sample_rate = sample_rate

    async def _run(self, output_emitter: "tts.AudioEmitter") -> None:
        # livekit-agents ≥1.x: push audio through the AudioEmitter rather than the
        # old _event_ch.send_nowait(SynthesizedAudio(...)) API.
        request_id = str(uuid.uuid4())[:8]
        communicate = edge_tts.Communicate(self._input_text, self._voice)
        audio_data = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data.extend(chunk["data"])

        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._sample_rate,
            num_channels=_NUM_CHANNELS,
            mime_type="audio/pcm",
        )
        if audio_data:
            # edge-tts returns MP3 — decode to raw 16-bit PCM and push it.
            pcm_data = await _decode_mp3_to_pcm(bytes(audio_data), self._sample_rate)
            if pcm_data:
                output_emitter.push(pcm_data)
        output_emitter.flush()


class _EdgeSynthesizeStream(tts.SynthesizeStream):
    """Streaming synthesis: push_text() → audio frames."""

    def __init__(self, *, tts_instance, voice: str, sample_rate: int, conn_options=None):
        super().__init__(tts=tts_instance, conn_options=conn_options or DEFAULT_API_CONNECT_OPTIONS)
        self._voice = voice
        self._sample_rate = sample_rate

    async def _run(self, output_emitter: "tts.AudioEmitter") -> None:
        # Note: EdgeStreamingTTS advertises streaming=False, so livekit uses the
        # chunked path above; this streaming path is kept correct for safety.
        request_id = str(uuid.uuid4())[:8]
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._sample_rate,
            num_channels=_NUM_CHANNELS,
            mime_type="audio/pcm",
            stream=True,
        )
        async for ev in self._input_ch:
            if isinstance(ev, self._FlushSentinel):
                text = self._buf.strip()
                self._buf = ""
                if not text:
                    continue
                communicate = edge_tts.Communicate(text, self._voice)
                audio_data = bytearray()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_data.extend(chunk["data"])
                if audio_data:
                    pcm_data = await _decode_mp3_to_pcm(bytes(audio_data), self._sample_rate)
                    if pcm_data:
                        output_emitter.push(pcm_data)
                output_emitter.flush()


async def _decode_mp3_to_pcm(mp3_bytes: bytes, target_sr: int) -> bytes | None:
    """Decode MP3 to raw 16-bit PCM using soundfile + io."""
    try:
        import soundfile as sf
        import numpy as np

        buf = io.BytesIO(mp3_bytes)
        data, sr = await asyncio.to_thread(sf.read, buf, dtype="int16")

        # Resample if needed
        if sr != target_sr:
            ratio = target_sr / sr
            n_samples = int(len(data) * ratio)
            indices = np.linspace(0, len(data) - 1, n_samples).astype(int)
            data = data[indices]

        # Ensure mono
        if data.ndim > 1:
            data = data[:, 0]

        return data.astype(np.int16).tobytes()
    except Exception as exc:
        logger.warning("MP3 decode failed: %s", exc)
        return None
