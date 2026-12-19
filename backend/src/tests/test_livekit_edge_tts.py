"""Edge-TTS plugin must construct against the installed livekit-agents API."""
import inspect
from unittest.mock import AsyncMock, MagicMock

import pytest

from livekit.agents import DEFAULT_API_CONNECT_OPTIONS

from api.services.voice.providers import livekit_edge_tts as edge_mod
from api.services.voice.providers.livekit_edge_tts import EdgeStreamingTTS


class TestEdgeTTSConstruction:
    async def test_synthesize_builds_without_conn_options(self):
        tts = EdgeStreamingTTS(language="en-IN", sample_rate=16000)
        stream = tts.synthesize("hello there")
        assert stream is not None
        await stream.aclose()

    async def test_synthesize_builds_with_explicit_conn_options(self):
        # The FallbackAdapter passes conn_options explicitly — must not raise.
        tts = EdgeStreamingTTS(language="en-IN", sample_rate=16000)
        stream = tts.synthesize("hello", conn_options=DEFAULT_API_CONNECT_OPTIONS)
        assert stream is not None
        await stream.aclose()

    async def test_stream_builds(self):
        tts = EdgeStreamingTTS(language="en-IN", sample_rate=16000)
        s = tts.stream()
        assert s is not None
        await s.aclose()


class TestEdgeTTSEmission:
    """The chunked _run must use the current AudioEmitter API
    (_run(self, output_emitter) → initialize/push/flush), not the old
    _event_ch.send_nowait(SynthesizedAudio(...))."""

    def test_chunked_run_accepts_output_emitter(self):
        from api.services.voice.providers.livekit_edge_tts import _EdgeChunkedStream
        params = list(inspect.signature(_EdgeChunkedStream._run).parameters)
        assert "output_emitter" in params  # new livekit-agents API

    async def test_chunked_run_pushes_decoded_pcm(self, monkeypatch):
        tts = EdgeStreamingTTS(language="en-IN", sample_rate=16000)
        stream = tts.synthesize("hello there")

        class _FakeCommunicate:
            def __init__(self, *a, **k):
                pass

            async def stream(self):
                yield {"type": "audio", "data": b"\x00\x01"}

        monkeypatch.setattr(edge_mod.edge_tts, "Communicate", _FakeCommunicate)
        monkeypatch.setattr(edge_mod, "_decode_mp3_to_pcm", AsyncMock(return_value=b"\x00" * 320))

        emitter = MagicMock()
        await stream._run(emitter)

        emitter.initialize.assert_called_once()
        assert emitter.initialize.call_args.kwargs["mime_type"] == "audio/pcm"
        assert emitter.initialize.call_args.kwargs["sample_rate"] == 16000
        emitter.push.assert_called_once_with(b"\x00" * 320)
        emitter.flush.assert_called_once()
        await stream.aclose()
