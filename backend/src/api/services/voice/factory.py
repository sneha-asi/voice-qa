"""Prefer configured speech services. The optional local recognizer needs model weights.
The Edge synthesis fallback requires network access.
"""
import os

from api.services.voice.interfaces import STTInterface, TTSInterface


def get_stt_provider() -> STTInterface:
    """Return the configured STT provider.

    Returns Sarvam SaarasV3 if SARVAM_API_KEY is set, otherwise falls back
    to local faster-whisper (large-v3-turbo).
    """
    if os.getenv("SARVAM_API_KEY"):
        from api.services.voice.providers.sarvam import SarvamSTT
        return SarvamSTT()

    from api.services.voice.providers.local import LocalSTT
    return LocalSTT()


def get_tts_provider() -> TTSInterface:
    """Return the configured TTS provider.

    Returns Sarvam BulbulV3 if SARVAM_API_KEY is set, otherwise falls back
    to Edge speech synthesis.
    """
    if os.getenv("SARVAM_API_KEY"):
        from api.services.voice.providers.sarvam import SarvamTTS
        return SarvamTTS()

    from api.services.voice.providers.local import LocalTTS
    return LocalTTS()
