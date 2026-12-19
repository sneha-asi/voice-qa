"""Speech recognition and synthesis adapters."""
import asyncio
import io
import os

from api.services.voice.interfaces import STTInterface, STTResponse, TTSInterface, TTSResponse


class SarvamSTT(STTInterface):
    """Sarvam Saaras v3 speech-to-text provider."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.environ["SARVAM_API_KEY"]

    async def transcribe(self, audio_bytes: bytes, language: str = "en-IN") -> STTResponse:
        from sarvamai import SarvamAI  # isolated SDK import

        client = SarvamAI(api_subscription_key=self._api_key)
        audio_file = io.BytesIO(audio_bytes)
        audio_file.name = "audio.wav"

        response = await asyncio.to_thread(
            client.speech_to_text.transcribe,
            file=audio_file,
            model="saaras:v3",
            language_code=language,
        )

        return STTResponse(
            text=response.transcript,
            language=language,
            raw=response,
        )


class SarvamTTS(TTSInterface):
    """Sarvam Bulbul v3 text-to-speech provider."""

    def __init__(self, api_key: str | None = None, speaker: str = "meera") -> None:
        self._api_key = api_key or os.environ["SARVAM_API_KEY"]
        self._speaker = speaker

    async def synthesize(self, text: str, language: str = "en-IN") -> TTSResponse:
        from sarvamai import SarvamAI  # isolated SDK import
        from sarvamai.play import get_audio_bytes

        client = SarvamAI(api_subscription_key=self._api_key)

        response = await asyncio.to_thread(
            client.text_to_speech.convert,
            text=text,
            model="bulbul:v3",
            target_language_code=language,
            speaker=self._speaker,
        )

        audio_bytes = get_audio_bytes(response)

        return TTSResponse(
            audio_bytes=audio_bytes,
            sample_rate=22050,
            format="wav",
            raw=response,
        )
