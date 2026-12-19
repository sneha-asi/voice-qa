"""Voice plugin factory for LiveKit voice simulation."""
from __future__ import annotations

import logging
import os


import aiohttp
from livekit.agents import stt, tts

from api.schemas.simulation import VoiceConfig

logger = logging.getLogger(__name__)

# Azure Speech neural voices keyed by locale — used when tts_provider="azure".
# Azure rejects non-Azure voice names (e.g. OpenAI's "alloy"), so we map per language.
_AZURE_DEFAULT_VOICES = {
    "en-IN": "en-IN-NeerjaNeural",
    "hi-IN": "hi-IN-SwaraNeural",
    "en-US": "en-US-JennyNeural",
    "en-GB": "en-GB-SoniaNeural",
}


def build_streaming_stt(voice_config: VoiceConfig) -> stt.STT:
    """Return a livekit-agents compatible streaming STT plugin.

    Default order: OpenAI → Deepgram → Sarvam.
    If voice_config.stt_provider is set explicitly, that provider is tried first.
    """
    provider = voice_config.stt_provider.lower()

    # Explicit provider request — try that first
    if provider == "sarvam":
        result = _try_sarvam_stt(voice_config)
        if result:
            return result
    elif provider == "deepgram":
        result = _try_deepgram_stt(voice_config)
        if result:
            return result
    elif provider == "azure":
        result = _try_azure_stt(voice_config)
        if result:
            return result

    # Default fallback chain: OpenAI → Deepgram → Sarvam → Azure
    for attempt in [_try_openai_stt, _try_deepgram_stt, _try_sarvam_stt, _try_azure_stt]:
        result = attempt(voice_config)
        if result:
            return result

    raise RuntimeError("No STT provider available — set OPENAI_API_KEY, DEEPGRAM_API_KEY, SARVAM_API_KEY, or AZURE_SPEECH_KEY+AZURE_SPEECH_REGION")


def build_streaming_tts(voice_config: VoiceConfig) -> tts.TTS:
    """Return a livekit-agents compatible streaming TTS plugin.

    A provider is chosen by KEY PRESENCE (explicit request first, then the
    default chain Azure → OpenAI → Deepgram → Sarvam). But a key can be present
    yet invalid (e.g. revoked), which only surfaces as a 401 at synthesis time —
    and a dead key must NOT kill the whole call. So the chosen primary is wrapped
    with the free, keyless **edge-tts** via livekit's ``FallbackAdapter``: if the
    primary fails mid-synthesis, the caller's speech transparently falls through
    to edge-tts and the simulation continues.

    When no paid provider key is set, edge-tts is returned directly. Only when
    edge-tts itself is unavailable (package missing) does this raise.
    """
    primary = _select_primary_tts(voice_config)
    edge = _try_edge_tts(voice_config)

    # Primary + free fallback → wrap so a synthesis-time failure degrades, not dies.
    if primary is not None and edge is not None:
        return tts.FallbackAdapter([primary, edge])

    chosen = primary or edge
    if chosen is None:
        raise RuntimeError(
            "No TTS provider available — set AZURE_SPEECH_KEY+AZURE_SPEECH_REGION, "
            "OPENAI_API_KEY, DEEPGRAM_API_KEY, or SARVAM_API_KEY (or install edge-tts)"
        )
    return chosen


def _select_primary_tts(voice_config: VoiceConfig) -> tts.TTS | None:
    """Pick the primary (paid) TTS provider by request + key presence.

    edge-tts is intentionally NOT part of this chain — it is the guaranteed
    fallback wrapped around whatever this returns (see build_streaming_tts).
    """
    provider = voice_config.tts_provider.lower()

    explicit = {
        "sarvam": _try_sarvam_tts,
        "deepgram": _try_deepgram_tts,
        "azure": _try_azure_tts,
        "openai": _try_openai_tts,
    }.get(provider)
    if explicit:
        result = explicit(voice_config)
        if result:
            return result

    # Default chain: Azure → OpenAI → Deepgram → Sarvam
    for attempt in [_try_azure_tts, _try_openai_tts, _try_deepgram_tts, _try_sarvam_tts]:
        result = attempt(voice_config)
        if result:
            return result
    return None


# ── Provider helpers ──────────────────────────────────────

def _try_openai_stt(vc: VoiceConfig) -> stt.STT | None:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        from livekit.plugins import openai as oai
        import openai as openai_sdk
        client = openai_sdk.AsyncClient(api_key=key)
        logger.info("Using OpenAI STT (gpt-4o-mini-transcribe)")
        return oai.STT(language=vc.language[:2], client=client)
    except ImportError:
        return None


def _try_deepgram_stt(vc: VoiceConfig) -> stt.STT | None:
    key = os.getenv("DEEPGRAM_API_KEY")
    if not key:
        return None
    try:
        from livekit.plugins import deepgram as dg
        logger.info("Using Deepgram STT (nova-3)")
        return dg.STT(model="nova-3", language=vc.language, api_key=key, interim_results=True, endpointing_ms=400)
    except ImportError:
        return None


def _try_sarvam_stt(vc: VoiceConfig) -> stt.STT | None:
    key = os.getenv("SARVAM_API_KEY")
    if not key:
        return None
    try:
        from api.services.voice.providers.livekit_sarvam import SarvamStreamingSTT
        logger.info("Using Sarvam STT (saaras:v3)")
        return SarvamStreamingSTT(language=vc.language, model="saaras:v3", api_key=key, http_session=aiohttp.ClientSession())
    except Exception as exc:
        logger.warning("Sarvam STT init failed: %s", exc)
        return None


def _try_openai_tts(vc: VoiceConfig) -> tts.TTS | None:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        from livekit.plugins import openai as oai
        import openai as openai_sdk
        client = openai_sdk.AsyncClient(api_key=key)
        voice = getattr(vc, "voice", "alloy") or "alloy"
        logger.info("Using OpenAI TTS (gpt-4o-mini-tts, voice=%s)", voice)
        return oai.TTS(model="gpt-4o-mini-tts", voice=voice, client=client)
    except ImportError:
        return None


def _try_deepgram_tts(vc: VoiceConfig) -> tts.TTS | None:
    key = os.getenv("DEEPGRAM_API_KEY")
    if not key:
        return None
    try:
        from livekit.plugins import deepgram as dg
        logger.info("Using Deepgram TTS (aura-2-andromeda-en)")
        return dg.TTS(model="aura-2-andromeda-en", sample_rate=24000, api_key=key)
    except ImportError:
        return None


def _try_sarvam_tts(vc: VoiceConfig) -> tts.TTS | None:
    key = os.getenv("SARVAM_API_KEY")
    if not key:
        return None
    try:
        from api.services.voice.providers.livekit_sarvam import SarvamStreamingTTS
        logger.info("Using Sarvam TTS (bulbul:v2)")
        return SarvamStreamingTTS(
            target_language_code=vc.language, model="bulbul:v2", speaker="anushka",
            speech_sample_rate=16000, api_key=key, http_session=aiohttp.ClientSession(),
        )
    except Exception as exc:
        logger.warning("Sarvam TTS init failed: %s", exc)
        return None


def _try_edge_tts(vc: VoiceConfig) -> tts.TTS | None:
    try:
        from api.services.voice.providers.livekit_edge_tts import EdgeStreamingTTS
        logger.info("Using edge-tts (free fallback)")
        return EdgeStreamingTTS(language=vc.language, sample_rate=16000)
    except ImportError:
        return None


def _azure_voice(vc: VoiceConfig) -> str:
    """Resolve an Azure-valid neural voice name.

    vc.voice is an OpenAI voice name by default (e.g. "alloy") which Azure rejects,
    so only honor it if it looks like an Azure neural voice; otherwise pick by locale.
    """
    if vc.voice and "Neural" in vc.voice:
        return vc.voice
    return _AZURE_DEFAULT_VOICES.get(vc.language, "en-IN-NeerjaNeural")


def _try_azure_stt(vc: VoiceConfig) -> stt.STT | None:
    key = os.getenv("AZURE_SPEECH_KEY")
    region = os.getenv("AZURE_SPEECH_REGION")
    if not (key and region):
        return None
    try:
        from livekit.plugins import azure as azure_plugin
        logger.info("Using Azure STT (region=%s, language=%s)", region, vc.language)
        return azure_plugin.STT(speech_key=key, speech_region=region, language=vc.language)
    except ImportError:
        logger.warning("livekit-plugins-azure not installed — skipping Azure STT")
        return None
    except Exception as exc:
        logger.warning("Azure STT init failed: %s", exc)
        return None


def _try_azure_tts(vc: VoiceConfig) -> tts.TTS | None:
    key = os.getenv("AZURE_SPEECH_KEY")
    region = os.getenv("AZURE_SPEECH_REGION")
    if not (key and region):
        return None
    try:
        from livekit.plugins import azure as azure_plugin
        voice = _azure_voice(vc)
        logger.info("Using Azure TTS (voice=%s, region=%s)", voice, region)
        return azure_plugin.TTS(speech_key=key, speech_region=region, language=vc.language, voice=voice)
    except ImportError:
        logger.warning("livekit-plugins-azure not installed — skipping Azure TTS")
        return None
    except Exception as exc:
        logger.warning("Azure TTS init failed: %s", exc)
        return None
