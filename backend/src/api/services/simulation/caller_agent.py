"""CallerAgent — LiveKit voice simulation loop.

Connects to a LiveKit room as a simulated human caller, exchanges real audio
with a voice agent, and persists every turn to the TranscriptStore.

Turn-taking design (real phone call behaviour):
  1. LISTEN   — collect lk.transcription fragments from the voice agent.
                Track audio energy on the remote track to detect end-of-speech.
                If the fragment is marked final=true → stop collecting immediately.
                Otherwise → wait until audio silent for _AGENT_SPEECH_END_SILENCE.
  2. THINK    — start LLM speculatively on the FIRST fragment so it runs in
                parallel with the audio silence window.
                Play a brief cached "Uh" sound immediately after agent-done is
                detected. This resets voice worker's caller-silence timer while TTS
                is still synthesising, without derailing the conversation.
  3. SPEAK    — await LLM (usually already done), TTS, publish audio.

Silence handling:
  If no agent audio arrives within _AGENT_TURN_TIMEOUT the caller says
  "Hello? Are you still there?" and continues.  After _MAX_CONSECUTIVE_TIMEOUTS
  the simulation ends with SimulationTimeoutError.

Simulation modes:
  - outbound_caller: The simulated caller speaks first
  - inbound_receiver: voice agent speaks first (CallerAgent listens first)
"""
from __future__ import annotations

import array as _array
import asyncio
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import monotonic
from typing import Literal

from livekit import rtc
from livekit.agents import stt, tts
from livekit.rtc.data_stream import TextStreamReader

from api.services.simulation.errors import SimulationTimeoutError
from api.db.models import ConversationTurn, TurnRole
from api.services.simulation.persona import PersonaEngine
from api.services.tracing.service import TranscriptService

logger = logging.getLogger(__name__)

# ── Fallback timing defaults (used when no voice agent config available) ──────
_AGENT_TURN_TIMEOUT = 30.0          # max wait for ANY agent speech per turn (gpt-4.1 takes ~20s)
_AGENT_SPEECH_END_SILENCE = 4.0     # seconds of audio silence → agent done (default)
_MIN_AGENT_SPEECH_COLLECTION = 3.0  # min collect time before silence can end turn
_AUDIO_ENERGY_THRESHOLD = 150       # RMS above this = agent is producing audio
_MAX_CONSECUTIVE_TIMEOUTS = 3       # silent turns before ending simulation (extra grace for slow agents)
_FINAL_MARKER_BUFFER = 0.3          # extra wait after lk.transcription_final=true
_POST_SPEAK_DRAIN_WINDOW = 0.5      # sleep + drain stale queue after CallerAgent speaks


# ── AgentTimingConfig — derived from voice agent config at runtime ────────────

# TTS pipeline latency by provider:
#   elevenlabs: streams in chunks with 2-4s inter-sentence pauses → needs large silence window
#   sarvam/deepgram/cartesia: more continuous streaming → smaller window is fine
_TTS_SILENCE_WINDOW: dict[str, float] = {
    "elevenlabs": 6.0,
    "sarvam": 3.0,
    "deepgram": 3.0,
    "cartesia": 4.0,
    "openai": 3.5,
    "azure": 3.5,
}

# TTS pipeline buffer after final=true fires (pipeline latency before last audio frame arrives)
_TTS_FINAL_BUFFER: dict[str, float] = {
    "elevenlabs": 1.5,   # ElevenLabs final=true fires before last audio chunk reaches room
    "sarvam": 0.5,
    "deepgram": 0.5,
    "cartesia": 0.8,
    "openai": 0.5,
    "azure": 0.5,
}


@dataclass
class AgentTimingConfig:
    """Timing config for CallerAgent derived from the voice agent's actual config.

    All values are computed from real agent API responses so CallerAgent
    adapts its turn-taking behaviour to match the specific voice agent it's testing.
    """

    # How long after last audio energy to declare agent done speaking.
    # Derived from tts_config.provider — different TTS engines have different
    # chunk streaming patterns and inter-sentence pause durations.
    speech_end_silence: float = _AGENT_SPEECH_END_SILENCE

    # Extra buffer after lk.transcription_final=true arrives before consuming turn.
    # Accounts for TTS pipeline latency — some providers send final=true before
    # the last audio chunk has arrived at the LiveKit room.
    final_marker_buffer: float = _FINAL_MARKER_BUFFER

    # How long to sleep + drain stale messages after CallerAgent finishes speaking.
    # Derived from eou_config.min_silence_duration — must be >= agent's EOU window
    # so the agent has time to register our speech ended before we start listening again.
    post_speak_drain: float = _POST_SPEAK_DRAIN_WINDOW

    # How quickly CallerAgent MUST respond after agent speaks.
    # Derived from voice_silence_timer.check_customer_timeout.
    # CallerAgent plays thinking hum within 55% of this window to prevent
    # the voice agent from firing its silence detection.
    caller_response_deadline: float = 10.0

    # Whether the voice agent supports barge-in (user speaking over agent).
    # When True, we can interrupt with thinking hum immediately.
    # When False, we wait for agent to fully finish before playing audio.
    allow_interruptions: bool = True

    # Minimum words before agent considers end-of-utterance.
    # Used to decide if speculative LLM reply is worth starting early.
    interrupt_min_words: int = 2

    # Endpointing delays from voice agent config.
    # These tell us how the agent processes end-of-speech on its side —
    # helps us match our response timing to avoid double-speaking.
    min_endpointing_delay: float = 0.5
    max_endpointing_delay: float = 2.0

    # Audio energy threshold for silence detection.
    # Derived from vad_config.activation_threshold (scaled to RMS units).
    audio_energy_threshold: float = _AUDIO_ENERGY_THRESHOLD

    # Minimum collection time before silence can declare agent done.
    # Derived from tts_config — faster TTS needs less minimum collection time.
    min_collection_time: float = _MIN_AGENT_SPEECH_COLLECTION

    # Name of TTS provider (for logging)
    tts_provider: str = "unknown"

    @classmethod
    def from_provider_config(
        cls,
        raw_cfg: dict,
        silence_timer: dict,
    ) -> "AgentTimingConfig":
        """Build timing config from voice agent API response.

        raw_cfg  = response from GET /voice/agent-config/{agent_id}
        silence_timer = response from GET /voice/silence-timer/agent/{agent_id}
        """
        tts_cfg = raw_cfg.get("tts_config") or {}
        eou_cfg = raw_cfg.get("eou_config") or {}
        vad_cfg = raw_cfg.get("vad_config") or {}

        tts_provider = tts_cfg.get("provider", "unknown").lower()

        # ── Speech end silence ─────────────────────────────────────────────────
        # Primary: look up provider-specific silence window
        speech_end_silence = _TTS_SILENCE_WINDOW.get(tts_provider, _AGENT_SPEECH_END_SILENCE)

        # Cross-check with agent's VAD min_silence_duration × 4 as a floor.
        # The agent itself won't speak until VAD silence duration has passed —
        # so we should wait at least that long before assuming it's done.
        vad_min_silence = float(vad_cfg.get("min_silence_duration", 0.55))
        speech_end_silence = max(speech_end_silence, vad_min_silence * 4)

        # Also respect max_endpointing_delay as an upper guide —
        # if the agent uses a short endpointing window, we can too.
        max_endpointing = float(raw_cfg.get("max_endpointing_delay", 2.0))
        # Don't go below max_endpointing_delay × 2 (agent needs time to finish)
        speech_end_silence = max(speech_end_silence, max_endpointing * 2)

        # ── Final marker buffer ────────────────────────────────────────────────
        final_marker_buffer = _TTS_FINAL_BUFFER.get(tts_provider, 0.5)
        # Add speech_pad_ms from eou_config as extra buffer
        speech_pad_ms = float(eou_cfg.get("speech_pad_ms", 400))
        final_marker_buffer += speech_pad_ms / 1000.0

        # ── Post-speak drain window ────────────────────────────────────────────
        # Must be >= agent's EOU min_silence_duration so agent registers our turn end.
        eou_min_silence = float(eou_cfg.get("min_silence_duration", 0.6))
        post_speak_drain = max(_POST_SPEAK_DRAIN_WINDOW, eou_min_silence)

        # ── Caller response deadline ───────────────────────────────────────────
        # From voice_silence_timer — how long before agent fires silence detection.
        caller_response_deadline = float(
            silence_timer.get("check_customer_timeout", 10.0)
        )

        # ── Interruptions ──────────────────────────────────────────────────────
        allow_interruptions = bool(raw_cfg.get("allow_interruptions", True))
        interrupt_min_words = int(raw_cfg.get("interrupt_min_words", 2))

        # ── Endpointing delays ─────────────────────────────────────────────────
        min_endpointing = float(raw_cfg.get("min_endpointing_delay", 0.5))

        # ── Audio energy threshold ─────────────────────────────────────────────
        # vad_config.activation_threshold is 0.0-1.0 (silero score).
        # Scale to RMS units: 0.5 threshold ≈ 150 RMS (calibrated empirically).
        vad_threshold = float(vad_cfg.get("activation_threshold", 0.5))
        audio_energy_threshold = max(50.0, vad_threshold * 300)

        # ── Minimum collection time ────────────────────────────────────────────
        # For faster TTS (sarvam, deepgram) we can reduce min collection time.
        min_collection = 2.0 if tts_provider in ("sarvam", "deepgram") else 3.0

        cfg = cls(
            speech_end_silence=speech_end_silence,
            final_marker_buffer=final_marker_buffer,
            post_speak_drain=post_speak_drain,
            caller_response_deadline=caller_response_deadline,
            allow_interruptions=allow_interruptions,
            interrupt_min_words=interrupt_min_words,
            min_endpointing_delay=min_endpointing,
            max_endpointing_delay=max_endpointing,
            audio_energy_threshold=audio_energy_threshold,
            min_collection_time=min_collection,
            tts_provider=tts_provider,
        )

        logger.info(
            "AgentTimingConfig built from provider config: tts=%s "
            "speech_end_silence=%.1fs final_buffer=%.2fs post_drain=%.2fs "
            "response_deadline=%.1fs allow_interruptions=%s energy_threshold=%.0f",
            tts_provider,
            cfg.speech_end_silence,
            cfg.final_marker_buffer,
            cfg.post_speak_drain,
            cfg.caller_response_deadline,
            cfg.allow_interruptions,
            cfg.audio_energy_threshold,
        )
        return cfg

    @classmethod
    def default(cls) -> "AgentTimingConfig":
        """Safe defaults when voice agent config is unavailable."""
        logger.info("AgentTimingConfig: using defaults (no provider config available)")
        return cls()

_AGENT_JOIN_TIMEOUT = 60.0        # wait for voice agent to join room
_AGENT_TRACK_TIMEOUT = 90.0       # wait for agent audio track

# Re-prompt played when agent goes unexpectedly silent
_CALLER_REPROMPT = "Hello? Are you still there?"

# Phrases that indicate the agent is transferring the call.
# When detected, CallerAgent ends the simulation gracefully instead of waiting
# for a response that will never come (transferred agent leaves the LiveKit room).
_TRANSFER_KEYWORDS = [
    "transferring you",
    "transfer your call",
    "connecting you to",
    "let me connect you",
    "please hold while i transfer",
    "i'll transfer you",
    "i will transfer you",
]


class CallerAgent:
    """Simulated human caller that runs a bounded multi-turn voice conversation."""

    def __init__(
        self,
        room_name: str,
        livekit_url: str,
        caller_token: str,
        stt_plugin: stt.STT,
        tts_plugin: tts.TTS,
        persona_engine: PersonaEngine,
        transcript_service: TranscriptService,
        session_id: str,
        max_turns: int = 20,
        simulation_mode: Literal["outbound_caller", "inbound_receiver"] = "outbound_caller",
        expected_tool_calls: list[dict] | None = None,
        terminal_keywords: list[str] | None = None,
        voice_silence_timer: dict | None = None,
        timing: AgentTimingConfig | None = None,
        recording_path: str | None = None,
    ) -> None:
        self._room_name = room_name
        self._livekit_url = livekit_url
        self._caller_token = caller_token
        self._stt = stt_plugin
        self._tts = tts_plugin
        self._persona = persona_engine
        self._transcript = transcript_service
        self._session_id = session_id
        self._max_turns = max_turns
        self._simulation_mode = simulation_mode
        self._expected_tool_calls: list[dict] = expected_tool_calls or []
        self._terminal_keywords: list[str] = terminal_keywords or []
        # Legacy: kept for backwards compatibility — timing config supersedes this.
        self._voice_silence_timer: dict = voice_silence_timer or {}
        # Adaptive timing config derived from voice agent's actual configuration.
        # Falls back to safe defaults if not provided.
        self._timing: AgentTimingConfig = timing or AgentTimingConfig.default()

        self._room = rtc.Room()
        self._tts_sample_rate = getattr(tts_plugin, "sample_rate", 16000) if tts_plugin else 16000
        self._audio_source = rtc.AudioSource(sample_rate=self._tts_sample_rate, num_channels=1)
        self._completed_tool_calls: list[dict] = []

        # Local recording — collects all audio frames (agent + caller) in order
        self._recording_path = recording_path
        self._recording_frames: list[bytes] = []   # raw int16 PCM @ 16kHz mono

        # Populated by lk.transcription handler; non-local sender only.
        # Each entry is (received_monotonic_time, text) so stale messages
        # that arrive while CallerAgent is speaking can be discarded.
        self._agent_speech_queue: asyncio.Queue[tuple[float, str]] = asyncio.Queue()
        # Set by lk.transcription handler when final=true arrives from agent.
        self._agent_speech_final: asyncio.Event = asyncio.Event()

        # Monotonic time of last non-silent audio frame from the agent track.
        # Updated by _pump_audio() for audio-energy end-of-speech detection.
        self._last_agent_audio_time: float = 0.0

        # Messages received before this time are stale (arrived while CallerAgent
        # was publishing TTS audio) and must be discarded at the top of each listen phase.
        self._min_accept_time: float = 0.0

        # Pre-synthesised "Uh" thinking sound (no TTS round-trip at turn time).
        # Synthesised once during setup, played immediately after agent done.
        self._thinking_frames: list[rtc.AudioFrame] = []

        # Handle to the early presence monitor task (started in _setup).
        # Cancelled at the start of _conversation_loop so it never plays audio
        # DURING the agent's first speech turn (which would trigger barge-in).
        self._early_task: asyncio.Task | None = None

        # Set when the voice agent participant leaves the LiveKit room.
        # Used to detect call-transfer scenarios and end the simulation gracefully
        # instead of re-prompting "Are you still there?" on a dead line.
        self._agent_left: asyncio.Event = asyncio.Event()

    async def run(self) -> None:
        """Main entry point — connect, converse, disconnect."""
        try:
            await self._setup()
            await self._conversation_loop()
        finally:
            await self._cleanup()

    # ── Setup ─────────────────────────────────────────────────────────────────

    async def _setup(self) -> None:
        """Connect to LiveKit, publish microphone, wait for voice agent."""
        logger.info("CallerAgent connecting to room '%s'", self._room_name)

        local_track = rtc.LocalAudioTrack.create_audio_track(
            "caller-mic", self._audio_source
        )
        agent_joined = asyncio.Event()

        @self._room.on("participant_connected")
        def on_participant(participant: rtc.RemoteParticipant) -> None:
            logger.info(
                "Participant joined: %s (%s)", participant.identity, participant.kind
            )
            agent_joined.set()

        @self._room.on("participant_disconnected")
        def on_participant_left(participant: rtc.RemoteParticipant) -> None:
            logger.info(
                "Participant left room: %s — possible call transfer or end",
                participant.identity,
            )
            self._agent_left.set()

        # ── lk.transcription — primary agent speech source ─────────────────
        # voice worker publishes lk.transcription for both:
        #   - Agent TTS output (sender = agent identity) → enqueue
        #   - Caller STT echo  (sender = local identity) → skip
        # When final=true arrives from the agent → set _agent_speech_final so
        # the collect loop can exit immediately without waiting for silence.
        def _on_lk_transcription(
            reader: TextStreamReader, participant_identity: str
        ) -> None:
            async def _read() -> None:
                try:
                    local_identity = self._room.local_participant.identity
                    attrs = reader.info.attributes if hasattr(reader, "info") else {}
                    is_final = attrs.get("lk.transcription_final", "false").lower() == "true"
                    text = (await reader.read_all()).strip()

                    logger.info(
                        "Transcription received (final=%s, characters=%d)", is_final, len(text),
                    )
                    if not text:
                        return
                    if participant_identity == local_identity:
                        return  # skip caller echo

                    self._agent_speech_queue.put_nowait((monotonic(), text))
                    logger.info("Agent speech enqueued (final=%s)", is_final)

                    if is_final:
                        self._agent_speech_final.set()

                except Exception as exc:
                    logger.warning("lk.transcription read error: %s", exc)

            asyncio.create_task(_read())

        self._room.register_text_stream_handler("lk.transcription", _on_lk_transcription)

        # ── Custom "transcript" data channel (newer voice worker) ────────────────
        @self._room.on("data_received")
        def on_data_received(data: rtc.DataPacket) -> None:
            if data.topic != "transcript":
                return
            try:
                payload = json.loads(data.data.decode("utf-8"))
                if "data" in payload and isinstance(payload["data"], dict):
                    payload = payload["data"]
                speaker = payload.get("speaker", "")
                content = (
                    payload.get("content") or payload.get("normalized_content") or ""
                ).strip()
                if speaker == "assistant" and content:
                    self._agent_speech_queue.put_nowait((monotonic(), content))
                    logger.info("Agent speech received on data channel")
            except Exception as exc:
                logger.warning("transcript data_received parse error: %s", exc)

        await self._room.connect(self._livekit_url, self._caller_token)
        pub_options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        await self._room.local_participant.publish_track(local_track, pub_options)
        logger.info("CallerAgent connected and microphone published")

        # Check if agent already in room (joined before us)
        for p in self._room.remote_participants.values():
            logger.info("Agent already in room: %s", p.identity)
            agent_joined.set()
            break

        # Wait for voice agent to join (if not already)
        if not agent_joined.is_set():
            try:
                await asyncio.wait_for(agent_joined.wait(), timeout=_AGENT_JOIN_TIMEOUT)
                logger.info("voice agent joined — starting conversation")
            except asyncio.TimeoutError:
                raise SimulationTimeoutError(
                    f"voice agent did not join room '{self._room_name}' "
                    f"within {_AGENT_JOIN_TIMEOUT}s"
                )
        else:
            logger.info("voice agent was already in room — starting conversation")

        # ── Settle delay + pre-synthesis (run in parallel) ──────────────────
        # Pre-synthesise a short "Uh" thinking sound during the settle wait so
        # it can be played in 0ms at turn time without a TTS network round-trip.
        async def _pre_synth_thinking() -> None:
            try:
                frames: list[rtc.AudioFrame] = []
                stream = self._tts.synthesize("Uh")
                async for evt in stream:
                    frames.append(evt.frame)
                await stream.aclose()
                self._thinking_frames = frames
                logger.info("Thinking sound pre-synthesised (%d frames)", len(frames))
            except Exception as exc:
                logger.warning("Thinking sound pre-synthesis failed: %s — using hum fallback", exc)
                self._thinking_frames = self._generate_voiced_hum(duration_ms=300)

        # Calculate settle delay from the agent's response deadline.
        # Provider fires silence detection after caller_response_deadline seconds.
        # We must produce audio before that — settle for at most 30% of the window.
        caller_deadline = self._timing.caller_response_deadline
        settle_delay = min(1.0, caller_deadline * 0.3)
        logger.info(
            "AgentTiming: tts=%s speech_end_silence=%.1fs final_buffer=%.2fs "
            "post_drain=%.2fs response_deadline=%.1fs settle=%.1fs allow_interruptions=%s",
            self._timing.tts_provider,
            self._timing.speech_end_silence,
            self._timing.final_marker_buffer,
            self._timing.post_speak_drain,
            caller_deadline,
            settle_delay,
            self._timing.allow_interruptions,
        )

        # Start early presence monitor BEFORE settling — outbound_caller mode only.
        # In inbound_receiver mode the agent fires its static opening immediately on
        # join. The early monitor would play "Uh" as a barge-in ON that opening,
        # and it cannot be reliably cancelled before it fires because the task
        # completes (plays audio, exits) faster than _conversation_loop can cancel it.
        # Per-turn Phase 3 (_play_thinking_sound) handles silence resets once the
        # loop is running, so the early monitor is only needed when CallerAgent speaks
        # first (outbound_caller) and must hold presence during its opener generation.
        if self._simulation_mode != "inbound_receiver":
            self._early_task = asyncio.create_task(
                self._early_presence_monitor(respond_by=caller_deadline * 0.55)
            )

        await asyncio.gather(asyncio.sleep(settle_delay), _pre_synth_thinking())

    async def _early_presence_monitor(self, respond_by: float) -> None:
        """Play audio immediately when the agent first speaks to prevent silence timer firing.

        The agent's voice_silence_timer fires after check_customer_timeout seconds of
        no caller audio. During room settle + TTS pre-synthesis the CallerAgent plays
        nothing — enough time for the silence timer to fire and send "Are you still there?"

        This task runs right after the agent joins. As soon as ANY agent transcription
        arrives, we play the pre-synthesised thinking hum (or a programmatic fallback
        if TTS isn't ready yet) to signal caller presence, then put the message back
        so the conversation loop can process it normally.
        """
        try:
            ts, text = await asyncio.wait_for(
                self._agent_speech_queue.get(),
                timeout=respond_by,
            )
            # Put the message back for the conversation loop
            self._agent_speech_queue.put_nowait((ts, text))

            # Use pre-synthesised frames if ready, otherwise programmatic hum
            frames = self._thinking_frames if self._thinking_frames else self._generate_voiced_hum(600)
            for frame in frames:
                await self._audio_source.capture_frame(frame)

            logger.info(
                "Early presence: played %d audio frames after agent opening (window=%.1fs)",
                len(frames), respond_by,
            )
        except asyncio.TimeoutError:
            logger.debug(
                "Early presence: no agent speech within %.1fs — conversation loop will handle",
                respond_by,
            )

    # ── Conversation loop ──────────────────────────────────────────────────────

    async def _conversation_loop(self) -> None:
        """Multi-turn async conversation loop.

        Each agent turn:
          1. Wait for first fragment; kick off speculative LLM immediately.
          2. Collect remaining fragments until audio silent (or final=true).
          3. Play brief "Uh" thinking sound to reset voice worker silence timer.
          4. Await speculative LLM (usually already done), TTS, speak.
        """
        # Cancel the early presence monitor before entering the loop.
        # In inbound_receiver mode the agent speaks immediately on join — if the
        # early presence monitor fires DURING that first turn it plays audio that
        # the voice agent interprets as barge-in, truncating its opening sentence.
        # Phase 3 (_play_thinking_sound) already covers silence-timer resets after
        # each agent turn, so the early monitor is redundant once the loop starts.
        if self._early_task and not self._early_task.done():
            self._early_task.cancel()
            try:
                await self._early_task
            except asyncio.CancelledError:
                pass
            logger.debug("Early presence monitor cancelled — conversation loop taking over")

        turns_from_db: list = []
        turn_index = 0
        consecutive_timeouts = 0
        # Running task that periodically emits soft presence audio while CallerAgent
        # is in the LISTEN phase. Prevents the agent's silence timer from firing during
        # the agent's LLM processing window (which can be 15–20 s for slow models).
        # Started after CallerAgent speaks; cancelled when agent's first fragment arrives.
        _presence_task: asyncio.Task | None = None

        remote_audio_stream = await self._get_remote_audio_stream()
        stt_stream = self._stt.stream()
        audio_pump = asyncio.create_task(
            self._pump_audio(remote_audio_stream, stt_stream)
        )
        self._last_agent_audio_time = monotonic()

        try:
            # outbound_caller: CallerAgent speaks first
            if self._simulation_mode == "outbound_caller":
                opener = await self._persona.generate_opener()
                t0 = monotonic()
                await self._publish_speech(opener)
                tts_ms = int((monotonic() - t0) * 1000)
                turn = await self._transcript.save_turn(
                    self._session_id, turn_index, TurnRole.user, opener, latency_ms=tts_ms
                )
                turns_from_db.append(turn)
                turn_index += 1

                # Start presence audio immediately after the opener so the agent's
                # first response window is covered. Without this, the gap between
                # the opener and the first agent reply (5–20 s on slow models) has
                # no presence audio and the agent's silence timer fires.
                # SKIP when allow_interruptions=True — hum causes barge-in.
                if not self._timing.allow_interruptions:
                    if _presence_task is None or _presence_task.done():
                        _presence_task = asyncio.create_task(self._emit_presence_audio())

            while turn_index < self._max_turns:
                # ── Phase 1: LISTEN — wait for first agent fragment ───────────
                # Drain any stale messages that arrived while CallerAgent was
                # speaking TTS (timestamped before _min_accept_time).
                while not self._agent_speech_queue.empty():
                    ts, _ = self._agent_speech_queue.get_nowait()
                    if ts >= self._min_accept_time:
                        # Not stale — put it back and stop draining.
                        # We can't really put it back, so just break and handle below.
                        # Instead re-enqueue it at the front; use a flag.
                        self._agent_speech_queue.put_nowait((ts, _))
                        break
                    logger.debug("Discarding stale agent message (age=%.2fs)", monotonic() - ts)

                self._agent_speech_final.clear()
                t_start = monotonic()

                # Pull first non-stale fragment
                first_ts: float = 0.0
                first_fragment: str = ""
                while True:
                    try:
                        first_ts, first_text = await asyncio.wait_for(
                            self._agent_speech_queue.get(),
                            timeout=_AGENT_TURN_TIMEOUT,
                        )
                    except asyncio.TimeoutError:
                        # Agent left the room (call transfer / end) → end gracefully
                        if self._agent_left.is_set() or not self._room.remote_participants:
                            logger.info(
                                "Agent left room during listen phase — ending simulation gracefully"
                            )
                            return
                        break
                    if first_ts >= self._min_accept_time:
                        first_fragment = first_text
                        break
                    logger.debug("Discarding stale fragment")

                # First fragment received — stop presence audio so it doesn't
                # overlap with the agent's real speech
                if _presence_task and not _presence_task.done():
                    _presence_task.cancel()
                    try:
                        await _presence_task
                    except asyncio.CancelledError:
                        pass
                    _presence_task = None

                if not first_fragment:
                    # True timeout — no valid fragment received
                    consecutive_timeouts += 1
                    logger.warning(
                        "Agent silent — re-prompt %d/%d",
                        consecutive_timeouts, _MAX_CONSECUTIVE_TIMEOUTS,
                    )
                    if consecutive_timeouts >= _MAX_CONSECUTIVE_TIMEOUTS:
                        raise SimulationTimeoutError(
                            f"Agent unresponsive after {_MAX_CONSECUTIVE_TIMEOUTS} re-prompts"
                        )
                    await self._publish_speech(_CALLER_REPROMPT)
                    self._min_accept_time = monotonic() + _POST_SPEAK_DRAIN_WINDOW
                    continue

                consecutive_timeouts = 0

                # ── Start speculative LLM immediately on first fragment ────────
                # Build a temporary agent turn so PersonaEngine has the agent's
                # latest message as context. LLM runs while we collect more fragments.
                mock_agent_turn = ConversationTurn(
                    session_id=self._session_id,
                    turn_index=turn_index,
                    role=TurnRole.agent,
                    message=first_fragment.strip(),
                    timestamp=datetime.now(timezone.utc),
                )
                spec_llm = asyncio.create_task(
                    self._persona.generate_reply(turns_from_db + [mock_agent_turn])
                )

                # ── Phase 2: COLLECT — gather fragments until agent done ───────
                self._last_agent_audio_time = monotonic()
                fragments = [first_fragment.strip()]
                deadline = t_start + _AGENT_TURN_TIMEOUT

                while monotonic() < deadline:
                    # final=true from agent → add buffer then stop.
                    # Buffer accounts for TTS pipeline latency — some providers
                    # (e.g. ElevenLabs) send final=true before last audio chunk
                    # has arrived at the LiveKit room.
                    if self._agent_speech_final.is_set():
                        await asyncio.sleep(self._timing.final_marker_buffer)
                        # Drain any remaining fragments that arrived during the buffer
                        while not self._agent_speech_queue.empty():
                            try:
                                fts, ftxt = self._agent_speech_queue.get_nowait()
                                if fts >= self._min_accept_time and ftxt.strip():
                                    fragments.append(ftxt.strip())
                            except asyncio.QueueEmpty:
                                break
                        logger.info("Agent done (final=true) — %d fragment(s)", len(fragments))
                        break

                    try:
                        more_ts, more = await asyncio.wait_for(
                            self._agent_speech_queue.get(), timeout=0.1
                        )
                        if more_ts >= self._min_accept_time and more.strip():
                            fragments.append(more.strip())
                            logger.debug("Agent fragment #%d", len(fragments))
                    except asyncio.TimeoutError:
                        pass

                    # Audio silence fallback — only declare done if we've collected
                    # for at least min_collection_time seconds. This prevents
                    # false end-of-speech on TTS inter-chunk pauses which vary
                    # by provider (ElevenLabs: 3-4s, Sarvam: 1-2s).
                    elapsed = monotonic() - t_start
                    if (
                        elapsed >= self._timing.min_collection_time
                        and monotonic() - self._last_agent_audio_time >= self._timing.speech_end_silence
                    ):
                        logger.info(
                            "Agent done (audio silent %.1fs, elapsed %.1fs) — %d fragment(s)",
                            monotonic() - self._last_agent_audio_time, elapsed, len(fragments),
                        )
                        break

                full_agent_text = " ".join(fragments)
                latency_ms = int((monotonic() - t_start) * 1000)
                logger.info("Agent response length=%d", len(full_agent_text))

                # ── Persist agent turn ────────────────────────────────────────
                agent_turn = await self._transcript.save_turn(
                    self._session_id,
                    turn_index,
                    TurnRole.agent,
                    full_agent_text,
                    latency_ms=latency_ms,
                    silence_before_ms=max(0, round((first_ts - t_start) * 1000)),
                )
                turns_from_db.append(agent_turn)
                turn_index += 1
                # Commit so polling endpoint can see turns in real-time
                await self._transcript._db.commit()

                # Check for call-transfer phrases — end gracefully before re-prompting
                # on a line where the agent has already left the room.
                for kw in _TRANSFER_KEYWORDS:
                    if kw in full_agent_text.lower():
                        logger.info(
                            "Call transfer detected ('%s') — ending simulation gracefully", kw
                        )
                        spec_llm.cancel()
                        return

                # Check termination
                should_stop, reason = self._persona.check_termination(
                    agent_text=full_agent_text,
                    turns=turns_from_db,
                    tool_calls=self._completed_tool_calls,
                    expected_tool_calls=self._expected_tool_calls,
                    terminal_keywords=self._terminal_keywords,
                )
                if should_stop:
                    logger.info("Conversation ended: %s", reason)
                    spec_llm.cancel()
                    break

                if turn_index >= self._max_turns:
                    spec_llm.cancel()
                    break

                # ── Phase 3: THINK + SPEAK ────────────────────────────────────
                # Schedule a DELAYED thinking sound that only fires if CallerAgent
                # hasn't spoken within 60% of the silence timer threshold. This avoids
                # playing "Uh" every turn (unnecessary when response is fast) while
                # still resetting the timer when the LLM+TTS pipeline is slow.
                #
                # SKIP entirely when allow_interruptions=True — hum triggers
                # barge-in on the agent side, far worse than a silence timer fire.
                _thinking_task: asyncio.Task | None = None
                if not self._timing.allow_interruptions and self._thinking_frames:
                    delay = self._timing.caller_response_deadline * 0.6
                    async def _delayed_thinking() -> None:
                        await asyncio.sleep(delay)
                        await self._play_thinking_sound()
                        logger.debug("Delayed thinking sound played (after %.1fs)", delay)
                    _thinking_task = asyncio.create_task(_delayed_thinking())

                # If multiple fragments arrived: speculative context was partial.
                # Re-run LLM with the full agent response.
                if len(fragments) > 1:
                    spec_llm.cancel()
                    full_mock = ConversationTurn(
                        session_id=self._session_id,
                        turn_index=turn_index - 1,
                        role=TurnRole.agent,
                        message=full_agent_text,
                        timestamp=datetime.now(timezone.utc),
                    )
                    reply = await self._persona.generate_reply(
                        turns_from_db[:-1] + [full_mock]
                    )
                else:
                    # Single fragment (most common) — speculative result is correct
                    reply = await spec_llm

                # Cancel delayed thinking if we're about to speak — no longer needed
                if _thinking_task and not _thinking_task.done():
                    _thinking_task.cancel()
                    try:
                        await _thinking_task
                    except asyncio.CancelledError:
                        pass

                logger.info("Caller reply length=%d", len(reply))
                t0 = monotonic()
                await self._publish_speech(reply)
                tts_ms = int((monotonic() - t0) * 1000)

                # ── Post-speak: mark stale boundary and drain queue ───────────
                # Discard messages that arrived WHILE CallerAgent was speaking.
                # Set fence to NOW — messages arriving AFTER we stop are accepted.
                # post_speak_drain is derived from eou_config.min_silence_duration
                # so the agent has time to register our speech ended before we listen.
                self._min_accept_time = monotonic()
                await asyncio.sleep(self._timing.post_speak_drain)
                drained = 0
                while not self._agent_speech_queue.empty():
                    try:
                        dts, dtxt = self._agent_speech_queue.get_nowait()
                        if dts < self._min_accept_time:
                            drained += 1
                        else:
                            self._agent_speech_queue.put_nowait((dts, dtxt))
                            break
                    except asyncio.QueueEmpty:
                        break
                if drained:
                    logger.debug("Drained %d stale agent message(s) after speaking", drained)

                caller_turn = await self._transcript.save_turn(
                    self._session_id,
                    turn_index,
                    TurnRole.user,
                    reply,
                    latency_ms=tts_ms,
                )
                turns_from_db.append(caller_turn)
                # Commit so polling endpoint can see turns in real-time
                await self._transcript._db.commit()
                turn_index += 1

                # Start presence audio loop while we wait for the agent's next turn.
                # The agent's silence timer fires if the caller produces no audio for
                # check_customer_timeout seconds. Agent LLM can take 15–20 s for
                # slow models (e.g. gpt-4.1 with a long prompt) — well above the
                # typical ~8–10 s threshold. Emitting a brief hum every
                # (deadline * 0.4) seconds keeps the timer reset with minimal impact.
                #
                # SKIP when agent has allow_interruptions=True — the hum audio
                # triggers barge-in on the agent side, which is far worse than
                # an occasional silence timer fire. Accept the silence timer trade-off.
                if not self._timing.allow_interruptions:
                    if _presence_task is None or _presence_task.done():
                        _presence_task = asyncio.create_task(self._emit_presence_audio())

        finally:
            if _presence_task and not _presence_task.done():
                _presence_task.cancel()
                try:
                    await _presence_task
                except asyncio.CancelledError:
                    pass
            audio_pump.cancel()
            try:
                await audio_pump
            except asyncio.CancelledError:
                pass
            await stt_stream.aclose()

    # ── Audio helpers ──────────────────────────────────────────────────────────

    async def _get_remote_audio_stream(self) -> rtc.AudioStream:
        """Subscribe to the agent's audio track."""
        track_event = asyncio.Event()
        received_track: list[rtc.Track] = []

        @self._room.on("track_subscribed")
        def on_track(
            track: rtc.Track,
            pub: rtc.RemoteTrackPublication,
            participant: rtc.RemoteParticipant,
        ) -> None:
            if track.kind == rtc.TrackKind.KIND_AUDIO:
                received_track.append(track)
                track_event.set()

        for participant in self._room.remote_participants.values():
            for pub in participant.track_publications.values():
                if pub.track and pub.kind == rtc.TrackKind.KIND_AUDIO:
                    logger.info("Agent audio track already subscribed")
                    return rtc.AudioStream(
                        track=pub.track, sample_rate=16000, num_channels=1
                    )

        logger.info("Waiting for agent audio track (up to %.0fs)...", _AGENT_TRACK_TIMEOUT)
        try:
            await asyncio.wait_for(track_event.wait(), timeout=_AGENT_TRACK_TIMEOUT)
        except (asyncio.TimeoutError, TimeoutError) as exc:
            raise SimulationTimeoutError(
                f"Agent audio track not published within {_AGENT_TRACK_TIMEOUT}s"
            ) from exc
        return rtc.AudioStream(
            track=received_track[0], sample_rate=16000, num_channels=1
        )

    async def _pump_audio(
        self,
        audio_stream: rtc.AudioStream,
        stt_stream: stt.SpeechStream,
    ) -> None:
        """Background: push agent audio into STT and track energy for silence detection."""
        try:
            async for frame_event in audio_stream:
                frame = frame_event.frame
                stt_stream.push_frame(frame)

                # Capture agent audio for local recording
                if self._recording_path:
                    self._recording_frames.append(bytes(frame.data))

                # Update silence clock when agent is producing non-silent audio.
                # Threshold derived from vad_config.activation_threshold (provider config).
                samples = _array.array("h", frame.data)
                if samples:
                    rms = sum(abs(s) for s in samples) // len(samples)
                    if rms > self._timing.audio_energy_threshold:
                        self._last_agent_audio_time = monotonic()

        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error("Audio pump error: %s", exc)
        finally:
            try:
                stt_stream.flush()
            except Exception:
                pass

    async def _play_thinking_sound(self) -> None:
        """Play the pre-synthesised thinking sound instantly (no TTS round-trip).

        Resets voice worker's caller-silence timer while the real LLM+TTS pipeline
        is still running. Uses the cached frames from setup.
        """
        for frame in self._thinking_frames:
            await self._audio_source.capture_frame(frame)

    async def _emit_presence_audio(self) -> None:
        """Periodically emit soft presence audio while waiting for the agent's next turn.

        Runs as a background task after CallerAgent finishes speaking. Emits a
        brief hum every (caller_response_deadline * 0.4) seconds so the Provider
        agent's silence timer never fires during the agent's LLM processing window
        (which can be 15–20 s for slow models like gpt-4.1 with long prompts).

        Cancelled as soon as the first agent speech fragment arrives.
        """
        interval = max(2.0, self._timing.caller_response_deadline * 0.4)
        try:
            while True:
                await asyncio.sleep(interval)
                frames = self._thinking_frames if self._thinking_frames else self._generate_voiced_hum(200)
                try:
                    for frame in frames:
                        await self._audio_source.capture_frame(frame)
                except Exception:
                    # Room has been torn down — exit cleanly rather than raising
                    return
                logger.debug("Presence audio emitted (interval=%.1fs)", interval)
        except asyncio.CancelledError:
            pass

    def _generate_voiced_hum(self, duration_ms: int = 300) -> list[rtc.AudioFrame]:
        """Programmatic fallback: generate a voiced hum (speech-like tone).

        Used if TTS pre-synthesis fails during setup. Produces a 150 Hz
        fundamental + harmonics with an ADSR envelope to approximate a voiced
        vowel sound that Silero VAD should detect as speech.

        Uses self._tts_sample_rate so the frames match the AudioSource rate
        (OpenAI TTS = 24000 Hz, Deepgram = 24000 Hz, Sarvam = 16000 Hz).
        """
        sample_rate = self._tts_sample_rate
        freq = 150  # Hz — fundamental frequency of a voiced sound
        amplitude = 8000
        total_samples = int(sample_rate * duration_ms / 1000)
        # 10 ms frames at the configured sample rate (16000→160, 24000→240)
        samples_per_frame = sample_rate // 100

        frames: list[rtc.AudioFrame] = []
        for frame_idx in range(total_samples // samples_per_frame):
            frame_data = _array.array("h")
            for i in range(samples_per_frame):
                idx = frame_idx * samples_per_frame + i
                t = idx / sample_rate
                # Fundamental + harmonics (more speech-like than pure sine)
                value = (
                    math.sin(2 * math.pi * freq * t) * 0.7
                    + math.sin(2 * math.pi * freq * 2 * t) * 0.2
                    + math.sin(2 * math.pi * freq * 3 * t) * 0.1
                )
                # ADSR envelope
                progress = idx / total_samples
                if progress < 0.1:
                    env = progress / 0.1
                elif progress < 0.8:
                    env = 1.0
                else:
                    env = (1.0 - progress) / 0.2
                frame_data.append(int(amplitude * value * env))

            frames.append(
                rtc.AudioFrame(
                    data=frame_data.tobytes(),
                    sample_rate=sample_rate,
                    num_channels=1,
                    samples_per_channel=samples_per_frame,
                )
            )
        return frames

    async def _publish_speech(self, text: str) -> None:
        """Convert text to speech and publish audio frames to the room."""
        tts_stream = self._tts.synthesize(text)
        try:
            async for audio_event in tts_stream:
                await self._audio_source.capture_frame(audio_event.frame)
                # Capture caller TTS audio for local recording
                if self._recording_path:
                    self._recording_frames.append(bytes(audio_event.frame.data))
        finally:
            await tts_stream.aclose()

    # ── Cleanup ────────────────────────────────────────────────────────────────

    async def _cleanup(self) -> None:
        """Disconnect from the LiveKit room and save recording if configured."""
        try:
            await self._room.disconnect()
            logger.info("CallerAgent disconnected from room '%s'", self._room_name)
        except Exception as exc:
            logger.warning(
                "Error disconnecting from room '%s': %s", self._room_name, exc
            )

        if self._recording_path and self._recording_frames:
            try:
                await asyncio.to_thread(self._save_recording)
            except Exception as exc:
                logger.warning("Recording save failed: %s", exc)

    def _save_recording(self) -> None:
        """Write all captured PCM frames to an MP3 file."""
        import os
        import wave
        import io
        import numpy as np

        raw = b"".join(self._recording_frames)
        samples_int16 = np.frombuffer(raw, dtype=np.int16)
        os.makedirs(os.path.dirname(os.path.abspath(self._recording_path)), exist_ok=True)

        # Try MP3 via pydub/ffmpeg, fall back to WAV
        try:
            from pydub import AudioSegment
            wav_buf = io.BytesIO()
            with wave.open(wav_buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self._tts_sample_rate)
                wf.writeframes(samples_int16.tobytes())
            wav_buf.seek(0)
            audio = AudioSegment.from_wav(wav_buf)
            audio.export(self._recording_path, format="mp3", bitrate="128k")
        except Exception:
            # Fallback: save as WAV (rename path to .wav)
            self._recording_path = self._recording_path.replace(".mp3", ".wav")
            import soundfile as sf
            samples_f32 = samples_int16.astype(np.float32) / 32768.0
            sf.write(self._recording_path, samples_f32, self._tts_sample_rate, format="WAV")
        logger.info(
            "Recording saved: %s (%.1fs, %d frames)",
            self._recording_path,
            len(samples_int16) / self._tts_sample_rate,
            len(self._recording_frames),
        )
