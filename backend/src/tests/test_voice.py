"""Tests for voice STT/TTS interfaces, providers, and factory.

No real API calls are made — all SDK calls are mocked.
Mirrors the pattern in tests/test_llm.py.
"""
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from api.services.voice.interfaces import STTInterface, STTResponse, TTSInterface, TTSResponse


# ── Interface contract tests ──────────────────────────────────────────────────

def test_stt_interface_is_abstract():
    """STTInterface cannot be instantiated directly."""
    with pytest.raises(TypeError):
        STTInterface()  # type: ignore[abstract]


def test_tts_interface_is_abstract():
    """TTSInterface cannot be instantiated directly."""
    with pytest.raises(TypeError):
        TTSInterface()  # type: ignore[abstract]


def test_stt_response_model():
    r = STTResponse(text="hello", language="en-IN", confidence=0.95)
    assert r.text == "hello"
    assert r.language == "en-IN"
    assert r.confidence == 0.95


def test_tts_response_model():
    r = TTSResponse(audio_bytes=b"\x00\x01", sample_rate=22050, format="wav")
    assert r.audio_bytes == b"\x00\x01"
    assert r.sample_rate == 22050
    assert r.format == "wav"


# ── Sarvam provider tests ─────────────────────────────────────────────────────

class TestSarvamSTT:
    def test_implements_interface(self):
        with patch.dict(os.environ, {"SARVAM_API_KEY": "test-key"}):
            with patch("api.services.voice.providers.sarvam.SarvamSTT.__init__", return_value=None):
                from api.services.voice.providers.sarvam import SarvamSTT
                provider = SarvamSTT.__new__(SarvamSTT)
                assert isinstance(provider, STTInterface)

    @pytest.mark.asyncio
    async def test_transcribe_returns_stt_response(self):
        import sys

        mock_response = MagicMock()
        mock_response.transcript = "book a flight to Delhi"

        mock_client = MagicMock()
        mock_client.speech_to_text.transcribe.return_value = mock_response

        mock_sarvamai = MagicMock()
        mock_sarvamai.SarvamAI = MagicMock(return_value=mock_client)

        with patch.dict(os.environ, {"SARVAM_API_KEY": "test-key"}):
            with patch.dict(sys.modules, {"sarvamai": mock_sarvamai}):
                from api.services.voice.providers.sarvam import SarvamSTT
                provider = SarvamSTT(api_key="test-key")
                result = await provider.transcribe(b"\x00\x01\x02", language="en-IN")

        assert isinstance(result, STTResponse)
        assert result.text == "book a flight to Delhi"
        assert result.language == "en-IN"
        mock_client.speech_to_text.transcribe.assert_called_once()


class TestSarvamTTS:
    def test_implements_interface(self):
        with patch.dict(os.environ, {"SARVAM_API_KEY": "test-key"}):
            with patch("api.services.voice.providers.sarvam.SarvamTTS.__init__", return_value=None):
                from api.services.voice.providers.sarvam import SarvamTTS
                provider = SarvamTTS.__new__(SarvamTTS)
                assert isinstance(provider, TTSInterface)

    @pytest.mark.asyncio
    async def test_synthesize_returns_tts_response(self):
        import sys

        mock_audio = b"\xff\xfe" * 100
        mock_response = MagicMock()
        mock_client = MagicMock()
        mock_client.text_to_speech.convert.return_value = mock_response

        mock_sarvamai = MagicMock()
        mock_sarvamai.SarvamAI = MagicMock(return_value=mock_client)
        mock_sarvamai_play = MagicMock()
        mock_sarvamai_play.get_audio_bytes = MagicMock(return_value=mock_audio)

        with patch.dict(os.environ, {"SARVAM_API_KEY": "test-key"}):
            with patch.dict(sys.modules, {"sarvamai": mock_sarvamai, "sarvamai.play": mock_sarvamai_play}):
                from api.services.voice.providers.sarvam import SarvamTTS
                provider = SarvamTTS(api_key="test-key")
                result = await provider.synthesize("Hello", language="en-IN")

        assert isinstance(result, TTSResponse)
        assert result.audio_bytes == mock_audio
        assert result.format == "wav"
        mock_client.text_to_speech.convert.assert_called_once_with(
            text="Hello",
            model="bulbul:v3",
            target_language_code="en-IN",
            speaker="meera",
        )


# ── Local provider tests ──────────────────────────────────────────────────────

class TestLocalSTT:
    def test_implements_interface(self):
        from api.services.voice.providers.local import LocalSTT
        provider = LocalSTT.__new__(LocalSTT)
        assert isinstance(provider, STTInterface)

    @pytest.mark.asyncio
    async def test_transcribe_returns_stt_response(self):
        mock_segment = MagicMock()
        mock_segment.text = " book a flight"
        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.language_probability = 0.99

        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([mock_segment], mock_info)

        with patch("api.services.voice.providers.local._load_whisper", return_value=mock_model):
            from api.services.voice.providers.local import LocalSTT
            provider = LocalSTT()
            result = await provider.transcribe(b"\x00" * 100, language="en-IN")

        assert isinstance(result, STTResponse)
        assert result.text == "book a flight"
        assert result.confidence == 0.99


class TestLocalTTS:
    def test_implements_interface(self):
        from api.services.voice.providers.local import LocalTTS
        provider = LocalTTS.__new__(LocalTTS)
        assert isinstance(provider, TTSInterface)

    @pytest.mark.asyncio
    async def test_synthesize_returns_tts_response(self):
        import sys

        fake_audio_chunk = {"type": "audio", "data": b"\xff\xfb\x90\x00" * 100}

        async def fake_stream():
            yield fake_audio_chunk

        mock_communicate = MagicMock()
        mock_communicate.stream = fake_stream

        mock_edge_tts = MagicMock()
        mock_edge_tts.Communicate = MagicMock(return_value=mock_communicate)

        with patch.dict(sys.modules, {"edge_tts": mock_edge_tts}):
            from api.services.voice.providers.local import LocalTTS
            provider = LocalTTS()
            result = await provider.synthesize("Hello", language="en-IN")

        assert isinstance(result, TTSResponse)
        assert result.sample_rate == 24000
        assert result.format == "mp3"
        assert len(result.audio_bytes) > 0


# ── Factory tests ─────────────────────────────────────────────────────────────

class TestFactory:
    def test_returns_sarvam_when_api_key_set(self):
        from api.services.voice.providers.sarvam import SarvamSTT, SarvamTTS
        from api.services.voice.factory import get_stt_provider, get_tts_provider

        with patch.dict(os.environ, {"SARVAM_API_KEY": "test-key"}):
            assert isinstance(get_stt_provider(), SarvamSTT)
            assert isinstance(get_tts_provider(), SarvamTTS)

    def test_returns_local_when_no_api_key(self):
        from api.services.voice.providers.local import LocalSTT, LocalTTS
        from api.services.voice.factory import get_stt_provider, get_tts_provider

        env = {k: v for k, v in os.environ.items() if k != "SARVAM_API_KEY"}
        with patch.dict(os.environ, env, clear=True):
            assert isinstance(get_stt_provider(), LocalSTT)
            assert isinstance(get_tts_provider(), LocalTTS)

    def test_stt_provider_is_stt_interface(self):
        from api.services.voice.factory import get_stt_provider

        with patch.dict(os.environ, {"SARVAM_API_KEY": "test-key"}):
            assert isinstance(get_stt_provider(), STTInterface)

    def test_tts_provider_is_tts_interface(self):
        from api.services.voice.factory import get_tts_provider

        with patch.dict(os.environ, {"SARVAM_API_KEY": "test-key"}):
            assert isinstance(get_tts_provider(), TTSInterface)
