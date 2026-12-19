"""Abstract STT/TTS interfaces — all voice service code must use these, never SDK imports directly.

Mirrors the pattern in api/llm/interfaces.py — no SDK imported here.
"""
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class STTResponse(BaseModel):
    """Normalised response from any STT provider."""
    text: str
    language: str | None = None
    confidence: float | None = None
    raw: Any = None


class TTSResponse(BaseModel):
    """Normalised response from any TTS provider."""
    audio_bytes: bytes
    sample_rate: int
    format: str  # "wav" | "mp3"
    raw: Any = None

    model_config = {"arbitrary_types_allowed": True}


class STTInterface(ABC):
    """Abstract base class every STT provider must implement.

    Usage in service code:
        provider: STTInterface = get_stt_provider()
        result = await provider.transcribe(audio_bytes, language="en-IN")
    """

    @abstractmethod
    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str = "en-IN",
    ) -> STTResponse:
        """Transcribe audio bytes to text.

        Args:
            audio_bytes: Raw audio data (wav or mp3).
            language: BCP-47 language code, e.g. "en-IN", "hi-IN".

        Returns:
            STTResponse with normalised text and optional confidence score.
        """


class TTSInterface(ABC):
    """Abstract base class every TTS provider must implement.

    Usage in service code:
        provider: TTSInterface = get_tts_provider()
        result = await provider.synthesize("Hello", language="en-IN")
    """

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        language: str = "en-IN",
    ) -> TTSResponse:
        """Synthesize text to audio bytes.

        Args:
            text: Text to speak (max 2500 chars for Sarvam Bulbul v3).
            language: BCP-47 language code, e.g. "en-IN", "hi-IN".

        Returns:
            TTSResponse with audio bytes, sample rate, and format.
        """
