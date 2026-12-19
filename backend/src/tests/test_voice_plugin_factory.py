"""Test streaming speech provider selection and Azure voice configuration."""
import pytest

from livekit.agents import tts as lk_tts
from livekit.plugins import azure as azure_plugin

from api.schemas.simulation import VoiceConfig
from api.services.simulation import voice_plugin_factory as factory
from api.services.voice.providers.livekit_edge_tts import EdgeStreamingTTS


# ── env helpers ───────────────────────────────────────────────────────────────

def _set_azure_keys(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "test-azure-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")


def _clear_voice_keys(monkeypatch):
    """Remove every provider key so only the explicitly-set ones are seen."""
    for var in (
        "AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION",
        "OPENAI_API_KEY", "DEEPGRAM_API_KEY", "SARVAM_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


# ── _azure_voice (pure) ───────────────────────────────────────────────────────

class TestAzureVoiceResolution:
    def test_picks_indian_voice_by_default_locale(self):
        vc = VoiceConfig(language="en-IN", voice="alloy")  # alloy is an OpenAI voice
        assert factory._azure_voice(vc) == "en-IN-NeerjaNeural"

    def test_picks_hindi_voice_for_hi_in(self):
        vc = VoiceConfig(language="hi-IN", voice="alloy")
        assert factory._azure_voice(vc) == "hi-IN-SwaraNeural"

    def test_honors_explicit_azure_neural_voice(self):
        vc = VoiceConfig(language="en-IN", voice="en-IN-PrabhatNeural")
        assert factory._azure_voice(vc) == "en-IN-PrabhatNeural"

    def test_falls_back_for_unknown_locale(self):
        vc = VoiceConfig(language="fr-FR", voice="alloy")
        assert factory._azure_voice(vc) == "en-IN-NeerjaNeural"


# ── Azure TTS helper ──────────────────────────────────────────────────────────

class TestAzureTTS:
    def test_returns_none_when_keys_unset(self, monkeypatch):
        _clear_voice_keys(monkeypatch)
        assert factory._try_azure_tts(VoiceConfig()) is None

    def test_returns_none_when_only_key_set(self, monkeypatch):
        _clear_voice_keys(monkeypatch)
        monkeypatch.setenv("AZURE_SPEECH_KEY", "test-azure-key")  # region missing
        assert factory._try_azure_tts(VoiceConfig()) is None

    def test_returns_azure_plugin_when_keys_set(self, monkeypatch):
        _set_azure_keys(monkeypatch)
        result = factory._try_azure_tts(VoiceConfig(tts_provider="azure", language="en-IN"))
        assert isinstance(result, azure_plugin.TTS)


# ── Azure STT helper ──────────────────────────────────────────────────────────

class TestAzureSTT:
    def test_returns_none_when_keys_unset(self, monkeypatch):
        _clear_voice_keys(monkeypatch)
        assert factory._try_azure_stt(VoiceConfig()) is None

    def test_returns_azure_plugin_when_keys_set(self, monkeypatch):
        _set_azure_keys(monkeypatch)
        result = factory._try_azure_stt(VoiceConfig(stt_provider="azure", language="en-IN"))
        assert isinstance(result, azure_plugin.STT)


# ── factory routing ───────────────────────────────────────────────────────────

class TestBuildStreamingRouting:
    def test_tts_routes_to_azure_when_default(self, monkeypatch):
        """Default tts_provider='azure' + keys set → Azure is the primary, wrapped
        with edge-tts as a fallback so a synthesis failure can't kill the call."""
        _clear_voice_keys(monkeypatch)
        _set_azure_keys(monkeypatch)
        result = factory.build_streaming_tts(VoiceConfig())  # tts_provider defaults to azure
        assert isinstance(result, lk_tts.FallbackAdapter)
        assert isinstance(result._tts_instances[0], azure_plugin.TTS)   # azure primary
        assert isinstance(result._tts_instances[-1], EdgeStreamingTTS)  # free fallback last

    def test_stt_routes_to_azure_when_requested(self, monkeypatch):
        """Explicit stt_provider='azure' + keys set → Azure STT (tried first)."""
        _clear_voice_keys(monkeypatch)
        _set_azure_keys(monkeypatch)
        result = factory.build_streaming_stt(VoiceConfig(stt_provider="azure"))
        assert isinstance(result, azure_plugin.STT)


class TestTTSFallbackResilience:
    """A present-but-dead provider key must NOT kill the whole simulation —
    every keyed primary is wrapped with the free edge-tts as a fallback."""

    def test_present_provider_key_is_wrapped_with_edge_fallback(self, monkeypatch):
        # Simulates the real failure: an OpenAI key is present (so it's chosen)
        # but would 401 at synthesis. The result must wrap it with edge-tts so
        # synthesis falls through to the free voice instead of failing.
        _clear_voice_keys(monkeypatch)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-present-but-dead")
        result = factory.build_streaming_tts(VoiceConfig(tts_provider="openai"))
        assert isinstance(result, lk_tts.FallbackAdapter)
        assert isinstance(result._tts_instances[-1], EdgeStreamingTTS)
        assert len(result._tts_instances) >= 2  # primary + edge fallback

    def test_returns_edge_directly_when_no_keyed_provider(self, monkeypatch):
        # No paid provider keys → the free edge-tts is used directly (no raise).
        _clear_voice_keys(monkeypatch)
        result = factory.build_streaming_tts(VoiceConfig())
        assert isinstance(result, EdgeStreamingTTS)

    def test_tts_raises_when_no_provider_available(self, monkeypatch):
        """No provider keys at all AND edge unavailable → RuntimeError, not silent None."""
        _clear_voice_keys(monkeypatch)
        monkeypatch.setattr(factory, "_try_edge_tts", lambda vc: None)
        with pytest.raises(RuntimeError, match="No TTS provider available"):
            factory.build_streaming_tts(VoiceConfig())
