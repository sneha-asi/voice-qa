"""Open source STT + TTS providers (no API key required).

This is the ONLY file that imports faster-whisper and edge-tts SDKs.
Service code must never import these directly — use interfaces.py instead.

STT: faster-whisper large-v3-turbo
  — MIT license, 216× real-time, strong Indian English support
  — Model downloaded on first use (~800MB), cached in ~/.cache/huggingface/

TTS: edge-tts
  — Free, uses Microsoft Edge's online service (no API key)
  — Indian English voices: en-IN-NeerjaNeural (female), en-IN-PrabhatNeural (male)
  — Works on any Python version, no model download required

Both are loaded lazily. Used automatically when SARVAM_API_KEY is not set (see factory.py).
"""
import asyncio
import io
import os
import tempfile
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

from api.services.voice.interfaces import STTInterface, STTResponse, TTSInterface, TTSResponse


@lru_cache(maxsize=1)
def _load_whisper() -> "WhisperModel":
    """Load Whisper model once and cache it."""
    from faster_whisper import WhisperModel  # isolated SDK import

    device = "cuda" if _cuda_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    return WhisperModel("large-v3-turbo", device=device, compute_type=compute_type)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


class LocalSTT(STTInterface):
    """faster-whisper large-v3-turbo speech-to-text provider (offline, no API key)."""

    async def transcribe(self, audio_bytes: bytes, language: str = "en-IN") -> STTResponse:
        model = _load_whisper()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            segments, info = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: model.transcribe(tmp_path, language=language[:2]),  # "en-IN" → "en"
            )
            text = " ".join(seg.text.strip() for seg in segments)
        finally:
            os.unlink(tmp_path)

        return STTResponse(
            text=text.strip(),
            language=info.language,
            confidence=info.language_probability,
        )


class LocalTTS(TTSInterface):
    """edge-tts text-to-speech provider (free, no API key, Indian English voice).

    Uses Microsoft Edge's online TTS service via the edge-tts library.
    Voice: en-IN-NeerjaNeural (Indian English female, natural quality).
    """

    _VOICE = "en-IN-NeerjaNeural"

    async def synthesize(self, text: str, language: str = "en-IN") -> TTSResponse:
        import edge_tts  # isolated SDK import

        communicate = edge_tts.Communicate(text, self._VOICE)

        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])

        buf.seek(0)
        return TTSResponse(
            audio_bytes=buf.read(),
            sample_rate=24000,
            format="mp3",
        )
