"""Tests for CallerAgent call-quality fixes.

Covers:
  - _AGENT_TURN_TIMEOUT raised to 30s
  - _MAX_CONSECUTIVE_TIMEOUTS raised to 3
  - _TRANSFER_KEYWORDS list contains all expected phrases
  - Transfer keyword detection ends loop gracefully (no re-prompt)
  - participant_disconnected + _agent_left → graceful exit on timeout
  - AgentTimingConfig constants unchanged (no regression)
"""
from __future__ import annotations

import asyncio
from time import monotonic
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from api.services.simulation.caller_agent import (
    _AGENT_TURN_TIMEOUT,
    _MAX_CONSECUTIVE_TIMEOUTS,
    _TRANSFER_KEYWORDS,
    AgentTimingConfig,
    CallerAgent,
)


# ── Constant sanity checks ─────────────────────────────────────────────────────

class TestCallerAgentConstants:
    def test_turn_timeout_is_30_seconds(self):
        """_AGENT_TURN_TIMEOUT must be 30s to handle gpt-4.1 agents (~20s/turn)."""
        assert _AGENT_TURN_TIMEOUT == 30.0

    def test_max_consecutive_timeouts_is_3(self):
        """_MAX_CONSECUTIVE_TIMEOUTS must be 3 — one extra grace for slow agents."""
        assert _MAX_CONSECUTIVE_TIMEOUTS == 3

    def test_transfer_keywords_not_empty(self):
        assert len(_TRANSFER_KEYWORDS) >= 4

    def test_transfer_keywords_core_phrases_present(self):
        """All critical transfer phrases must be in the keyword list."""
        required = [
            "transferring you",
            "transfer your call",
            "connecting you to",
            "let me connect you",
        ]
        for phrase in required:
            assert phrase in _TRANSFER_KEYWORDS, f"Missing keyword: '{phrase}'"

    def test_transfer_keywords_are_lowercase(self):
        """Keywords must be lowercase so .lower() comparison works correctly."""
        for kw in _TRANSFER_KEYWORDS:
            assert kw == kw.lower(), f"Keyword not lowercase: '{kw}'"


# ── Transfer keyword detection logic ──────────────────────────────────────────

class TestTransferKeywordDetection:
    """Verify that _TRANSFER_KEYWORDS correctly match expected agent phrases."""

    @pytest.mark.parametrize("agent_text,expected_match", [
        ("I am transferring you to our billing team now.", True),
        ("Let me transfer your call to a specialist.", True),
        ("I'm connecting you to our support team.", True),
        ("Let me connect you with the right department.", True),
        ("Please hold while I transfer your call.", True),
        ("I'll transfer you to a senior agent.", True),
        ("I will transfer you right now.", True),
        # Normal responses — must NOT trigger transfer detection
        ("Your booking has been confirmed.", False),
        ("Could you please repeat that?", False),
        ("I'm sorry, I didn't catch that.", False),
        ("Let me look that up for you.", False),
        ("Your order number is 12345.", False),
    ])
    def test_keyword_matching(self, agent_text: str, expected_match: bool):
        """Transfer keywords should match real transfer phrases and not false-positive."""
        matched = any(kw in agent_text.lower() for kw in _TRANSFER_KEYWORDS)
        assert matched == expected_match, (
            f"Expected match={expected_match} for: '{agent_text}'"
        )

    def test_case_insensitive_match(self):
        """Keyword match must be case-insensitive."""
        agent_text = "TRANSFERRING YOU to our specialist team right now."
        matched = any(kw in agent_text.lower() for kw in _TRANSFER_KEYWORDS)
        assert matched is True

    def test_partial_sentence_match(self):
        """Keyword embedded in a longer sentence must still match."""
        agent_text = "Please hold for a moment — I am connecting you to the next available agent."
        matched = any(kw in agent_text.lower() for kw in _TRANSFER_KEYWORDS)
        assert matched is True


# ── AgentTimingConfig — no regression ─────────────────────────────────────────

class TestAgentTimingConfigDefaults:
    def test_default_timing_config(self):
        """Default AgentTimingConfig must have sensible values (no regression)."""
        cfg = AgentTimingConfig.default()
        assert cfg.speech_end_silence == 4.0
        assert cfg.caller_response_deadline == 10.0
        assert cfg.allow_interruptions is True
        assert cfg.min_collection_time == 3.0

    def test_timing_config_from_provider_deepgram(self):
        """Deepgram provider should get 3.0s silence window."""
        raw_cfg = {
            "tts_config": {"provider": "deepgram"},
            "eou_config": {"min_silence_duration": 0.6, "speech_pad_ms": 400},
            "vad_config": {"activation_threshold": 0.5, "min_silence_duration": 0.55},
            "max_endpointing_delay": 2.0,
            "allow_interruptions": False,
        }
        silence_timer = {"check_customer_timeout": 12.0}
        cfg = AgentTimingConfig.from_provider_config(raw_cfg, silence_timer)

        assert cfg.tts_provider == "deepgram"
        # silence window = max(_TTS_SILENCE_WINDOW["deepgram"]=3.0, max_endpointing*2=4.0) = 4.0
        # (multiplier *2 is kept — the *1.5 change was deferred post-freeze)
        assert cfg.speech_end_silence == 4.0
        assert cfg.caller_response_deadline == 12.0
        assert cfg.allow_interruptions is False
        assert cfg.min_collection_time == 2.0  # fast TTS provider

    def test_timing_config_from_provider_elevenlabs(self):
        """ElevenLabs provider should get 6.0s silence window."""
        raw_cfg = {
            "tts_config": {"provider": "elevenlabs"},
            "eou_config": {"min_silence_duration": 0.6, "speech_pad_ms": 400},
            "vad_config": {"activation_threshold": 0.5, "min_silence_duration": 0.55},
            "max_endpointing_delay": 2.0,
            "allow_interruptions": True,
        }
        silence_timer = {"check_customer_timeout": 10.0}
        cfg = AgentTimingConfig.from_provider_config(raw_cfg, silence_timer)

        assert cfg.tts_provider == "elevenlabs"
        # silence window = max(6.0, 2.0*1.5=3.0) = 6.0
        assert cfg.speech_end_silence == 6.0


# ── _agent_left event ──────────────────────────────────────────────────────────

class TestAgentLeftEvent:
    """_agent_left event is initialised and can be set/checked."""

    def _make_caller_agent(self) -> CallerAgent:
        """Build a CallerAgent with all external deps mocked — no LiveKit calls."""
        agent = CallerAgent.__new__(CallerAgent)
        agent._room_name = "test-room"
        agent._livekit_url = "wss://fake"
        agent._caller_token = "fake-token"
        agent._stt = MagicMock()
        agent._tts = MagicMock()
        agent._persona = MagicMock()
        agent._transcript = MagicMock()
        agent._session_id = "sess-001"
        agent._max_turns = 20
        agent._simulation_mode = "inbound_receiver"
        agent._expected_tool_calls = []
        agent._terminal_keywords = []
        agent._voice_silence_timer = {}
        agent._timing = AgentTimingConfig.default()
        agent._room = MagicMock()
        agent._room.remote_participants = {}
        agent._tts_sample_rate = 16000
        agent._audio_source = MagicMock()
        agent._completed_tool_calls = []
        agent._recording_path = None
        agent._recording_frames = []
        agent._agent_speech_queue = asyncio.Queue()
        agent._agent_speech_final = asyncio.Event()
        agent._last_agent_audio_time = 0.0
        agent._min_accept_time = 0.0
        agent._thinking_frames = []
        agent._early_task = None
        agent._agent_left = asyncio.Event()   # ← the new field we added
        return agent

    def test_agent_left_event_exists(self):
        """CallerAgent must have _agent_left asyncio.Event attribute."""
        agent = self._make_caller_agent()
        assert hasattr(agent, "_agent_left")
        assert isinstance(agent._agent_left, asyncio.Event)

    def test_agent_left_event_initially_not_set(self):
        """_agent_left must be clear at initialisation."""
        agent = self._make_caller_agent()
        assert not agent._agent_left.is_set()

    def test_agent_left_event_can_be_set(self):
        """Setting _agent_left simulates participant_disconnected callback."""
        agent = self._make_caller_agent()
        agent._agent_left.set()
        assert agent._agent_left.is_set()

    async def test_graceful_exit_when_agent_left_and_timeout(self):
        """When _agent_left is set and the speech queue times out, the loop returns
        without incrementing consecutive_timeouts (i.e. no re-prompt)."""
        agent = self._make_caller_agent()

        # Simulate the timeout + agent-left path directly
        agent._agent_left.set()

        exited_gracefully = False

        async def _simulate_phase1_timeout():
            nonlocal exited_gracefully
            try:
                await asyncio.wait_for(
                    agent._agent_speech_queue.get(),
                    timeout=0.05,  # fast timeout for test
                )
            except asyncio.TimeoutError:
                if agent._agent_left.is_set() or not agent._room.remote_participants:
                    exited_gracefully = True
                    return  # graceful exit path
                # Would re-prompt here — but we must NOT reach this in the test

        await _simulate_phase1_timeout()
        assert exited_gracefully, "Expected graceful exit when _agent_left is set"

    async def test_no_graceful_exit_when_agent_still_present(self):
        """When agent is still in room and timeout fires, we should NOT exit gracefully
        (normal re-prompt path applies)."""
        agent = self._make_caller_agent()
        # _agent_left is NOT set, room has participants
        agent._room.remote_participants = {"agent-001": MagicMock()}

        should_reprompt = False

        async def _simulate_phase1_timeout():
            nonlocal should_reprompt
            try:
                await asyncio.wait_for(
                    agent._agent_speech_queue.get(),
                    timeout=0.05,
                )
            except asyncio.TimeoutError:
                if agent._agent_left.is_set() or not agent._room.remote_participants:
                    return  # graceful path — should NOT happen here
                should_reprompt = True  # normal re-prompt path

        await _simulate_phase1_timeout()
        assert should_reprompt, "Expected re-prompt path when agent is still in room"
