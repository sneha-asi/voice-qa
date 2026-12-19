"""ConversationRunnerService — async multi-turn simulation engine.

Supports:
  - text mode: http / provider_api adapters (AgentClientService)
  - local mode: turn-based speech or text with task tools or an editable model prompt
  - voice mode: livekit + CallerAgent with real audio (Sarvam default / Deepgram)

Pattern:
  POST /simulation/run returns run_id immediately (fire-and-forget).
  Actual conversation runs in asyncio.create_task() in the background.
  Background task opens its own DB session (different from request session).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

from api.costing import price, read_rates, DEFAULTS
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import ConversationSpec, RunStatus, TestCaseSpec, TestRunSession
from api.db.session import AsyncSessionLocal
from api.llm.cost import current_cost_summary, start_cost_tracking
from api.services.simulation.usage import record_reply
from api.llm.factory import get_fast_llm_provider
from api.schemas.simulation import AgentConfig, VoiceConfig
from api.services.agent_client.service import AgentClientService
from api.services.simulation.errors import SimulationTimeoutError
from api.services.simulation.persona import PersonaEngine
from api.services.tracing.service import TranscriptService
from api.services.tracing.langfuse_tracer import LangfuseTracer
from api.db.models import TurnRole, ValidationStatus

logger = logging.getLogger(__name__)

# Maps scenario_type → persona dict consumed by PersonaEngine.
# Loaded from TestCaseSpec.structured_spec.scenario_type at simulation start.
# This is the canonical source of truth for caller mood/style — NOT ConversationSpec.
_SCENARIO_PERSONA_MAP: dict[str, dict] = {
    "happy_path": {
        "mood": "neutral",
        "response_style": "cooperative",
        "traits": ["helpful", "direct", "patient"],
    },
    "angry_user": {
        "mood": "angry",
        "response_style": "dismissive",
        "traits": ["impatient", "skeptical", "frustrated", "abrasive"],
    },
    "silence_timeout": {
        "mood": "neutral",
        "response_style": "unresponsive",
        "traits": ["distracted", "unavailable", "does not respond"],
    },
    "missing_info": {
        "mood": "neutral",
        "response_style": "vague",
        "traits": ["confused", "uncertain", "gives incomplete answers"],
    },
    "tool_failure": {
        "mood": "neutral",
        "response_style": "cooperative",
        "traits": ["polite", "expects resolution"],
    },
    "edge_case": {
        "mood": "neutral",
        "response_style": "cooperative",
        "traits": ["unusual request", "specific need"],
    },
}


class ConversationRunnerService:
    """Orchestrates the full simulation lifecycle for a single test run.

    Responsibilities:
      - Create TestRunSession (pending) and return run_id immediately
      - Spawn background asyncio task to execute the conversation
      - Manage status transitions: pending → running → awaiting_evaluation / failed
    """

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def start_run(
        self,
        test_case_id: str,
        agent_config: AgentConfig,
        voice_config: VoiceConfig,
        created_by: str | None = None,
        input_variables: dict[str, str] | None = None,
    ) -> str:
        """Create a pending run and start it asynchronously.

        Returns the run_id immediately — caller polls GET /simulation/runs/{run_id}.
        """
        session = TestRunSession(
            test_case_id=test_case_id,
            status=RunStatus.pending,
            agent_config_type=agent_config.type,
            voice_enabled=voice_config.enabled,
            provider_agent_id=agent_config.provider_agent_id,
            created_by=created_by,
        )
        self._db.add(session)
        await self._db.flush()
        run_id = session.id

        # Commit immediately so the background task can read the row from MySQL.
        # We must commit here (not rely on the session-dependency commit that runs
        # after the route returns) because create_task() may start before that commit.
        await self._db.commit()

        # Fire-and-forget: run in background, open its own DB session
        self.dispatch_run(run_id, test_case_id, agent_config, voice_config, input_variables)
        logger.info("Simulation run %s started (agent_type=%s)", run_id, agent_config.type)
        return run_id

    def dispatch_run(
        self,
        run_id: str,
        test_case_id: str,
        agent_config: AgentConfig,
        voice_config: VoiceConfig,
        input_variables: dict[str, str] | None = None,
    ) -> asyncio.Task:
        """Spawn the fire-and-forget background task for an already-created run.

        The TestRunSession row must already exist and be committed: ``_execute_run``
        opens its own DB session and loads the row by id. Reused by both single
        runs (start_run) and batch runs (BatchRunnerService) so the simulation +
        evaluation pipeline lives in exactly one place.
        """
        task = asyncio.create_task(
            self._execute_run(run_id, test_case_id, agent_config, voice_config, input_variables or {}),
            name=f"simulation-run-{run_id}",
        )
        task.add_done_callback(self._task_done_callback)
        return task

    @staticmethod
    def _task_done_callback(task: asyncio.Task) -> None:
        """Log unhandled exceptions from fire-and-forget simulation tasks."""
        if task.cancelled():
            logger.warning("Simulation task %s was cancelled", task.get_name())
            return
        exc = task.exception()
        if exc:
            logger.error(
                "Simulation task %s failed with unhandled error: %s: %s",
                task.get_name(),
                type(exc).__name__,
                exc,
            )

    # ── Background execution ───────────────────────────────────────────────────

    async def _execute_run(
        self,
        run_id: str,
        test_case_id: str,
        agent_config: AgentConfig,
        voice_config: VoiceConfig,
        input_variables: dict[str, str] | None = None,
    ) -> None:
        """Full simulation loop — runs in its own DB session (background task)."""
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(TestRunSession).where(TestRunSession.id == run_id))
            session = result.scalar_one()

            # begin per-run cost tracking. This runs inside the
            # background task's context, so every LLM call below (persona turns +
            # all evaluator calls) folds into this one accumulator via
            # LLMInterface.generate() → record_usage().
            start_cost_tracking()
            agent_usage = {}
            verdict = None
            try:
                rates = read_rates()
            except (OSError, ValueError):
                logger.exception("Rate card unreadable. Using illustrative rates")
                rates = DEFAULTS.copy()
                agent_usage["fallback_rates"] = True

            # Start Langfuse root trace
            tracer = LangfuseTracer(run_id=run_id, test_case_id=test_case_id)
            tracer.start_run(agent_config.type)

            # Transition: pending → running — commit so polling endpoint can see it
            session.status = RunStatus.running
            session.started_at = datetime.now(timezone.utc)
            await db.commit()

            try:
                if agent_config.type == "local":
                    async with asyncio.timeout(240):
                        await self._run_local(
                            session,
                            agent_config,
                            voice_config,
                            db,
                            tracer,
                            input_variables or {},
                            agent_usage,
                        )
                elif voice_config.enabled and agent_config.type == "livekit":
                    await self._run_livekit_voice(
                        session, agent_config, voice_config, db, input_variables or {}, agent_usage
                    )
                else:
                    await self._run_text_mode(session, agent_config, voice_config, db, tracer, agent_usage)

                session.status = RunStatus.awaiting_evaluation
                await db.commit()  # commit so polling can see awaiting_evaluation

                # Run evaluation pipeline
                try:
                    from api.services.evaluation.service import EvaluationService

                    eval_llm = get_fast_llm_provider()
                    eval_svc = EvaluationService(llm=eval_llm, db=db)
                    eval_result = await eval_svc.evaluate(session.id, tracer=tracer)

                    verdict = eval_result.verdict.value
                    # State machine: awaiting_evaluation → evaluated → completed/queued_for_review
                    session.status = RunStatus.evaluated
                    await db.commit()

                    if eval_result.confidence_score < 0.70:
                        session.status = RunStatus.queued_for_review
                    else:
                        session.status = RunStatus.completed
                except Exception as eval_exc:
                    logger.error("Evaluation failed for run %s: %s", run_id, eval_exc)
                    agent_usage["evaluation_error"] = True

            except SimulationTimeoutError as exc:
                logger.error("Simulation timeout for run %s: %s", run_id, exc)
                session.status = RunStatus.failed

            except Exception as exc:
                logger.exception("Unexpected error in run %s: %s", run_id, exc)
                session.status = RunStatus.failed

            finally:
                session.completed_at = datetime.now(timezone.utc)
                # Persist aggregated token usage + estimated cost so the
                # run's API response and Langfuse trace both show it.
                try:
                    cost_summary = current_cost_summary()
                    if cost_summary is not None:
                        session.cost_summary = dict(cost_summary)
                        if agent_usage:
                            cost_summary["agent"] = agent_usage
                        store = TranscriptService(db)
                        task = agent_config.task_name.strip()
                        if not task:
                            spec = await self._load_test_case_spec(test_case_id, db)
                            details = (spec.structured_spec or {}) if spec else {}
                            task = str(details.get("intent") or details.get("name") or test_case_id)[:100]
                        cost_summary["qa_model_usd"] = round(
                            max(
                                0,
                                cost_summary.get("estimated_cost_usd", 0)
                                - agent_usage.get("agent_model_cost_usd", 0),
                            ),
                            8,
                        )
                        cost_summary["economics"] = price(
                            turns=await store.get_transcript(run_id),
                            events=await store.get_tool_calls(run_id),
                            verdict="fail" if session.status == RunStatus.failed else verdict,
                            rates=rates,
                            agent=agent_config.provider_agent_id or agent_config.type,
                            task=task,
                            build=agent_config.build.strip(),
                            mode="voice" if voice_config.enabled else "text",
                            impact=agent_config.failure_impact,
                            telephony=agent_config.telephony,
                            usage=agent_usage,
                            remote=agent_config.type != "local" or bool(agent_usage.get("external")),
                            elapsed=agent_usage.get("session_seconds"),
                            required_tool=(agent_config.required_tool or "").strip() or None,
                        )
                        economics = cost_summary["economics"]
                        if verdict == "pass" and economics["passed"] is False:
                            from api.db.models import Verdict, ReviewCase

                            cost_summary["initial_judge_confidence"] = eval_result.confidence_score
                            eval_result.confidence_score = 0.0
                            eval_result.verdict = Verdict.fail
                            eval_result.metric_results = list(eval_result.metric_results or []) + [
                                {
                                    "name": "verified_outcome",
                                    "score": 0.0,
                                    "source": "state_check",
                                    "reasoning": "The initial pass was contradicted by the tool or record evidence.",
                                    "evidence": str(economics["evidence"])[:1200],
                                }
                            ]
                            session.status = RunStatus.queued_for_review
                            if not await db.scalar(select(ReviewCase).where(ReviewCase.session_id == run_id)):
                                db.add(ReviewCase(session_id=run_id))
                        session.cost_summary = cost_summary
                        tracer.add_cost(cost_summary)
                        logger.info(
                            "Run %s cost: $%.6f over %d LLM calls (%d tokens)",
                            run_id,
                            cost_summary.get("estimated_cost_usd", 0.0),
                            cost_summary.get("calls", 0),
                            cost_summary.get("total_tokens", 0),
                        )
                except Exception as cost_exc:
                    logger.warning("Cost summary persist failed for run %s: %s", run_id, cost_exc)
                await db.commit()
                tracer.end_run(session.status.value)
                logger.info("Run %s completed with status=%s", run_id, session.status.value)

    async def _run_local(self, session, agent_config, voice_config, db, tracer, variables, meter):
        from api.integrations.local.runtime import AudioBridge, CUSTOM, run_dialogue, settings

        key = agent_config.provider_agent_id or ""
        profile = None
        if agent_config.revision_id:
            from api.db.models import AgentRevision
            from api.integrations.local.workflow import Profile

            row = await db.get(AgentRevision, agent_config.revision_id)
            if not row or key != row.agent_id:
                raise ValueError("Unknown local revision")
            profile = Profile(**row.profile)
            if variables.get("reference"):
                profile = Profile(**{**row.profile, "reference": variables["reference"]})
            agent = profile.definition(key)
            meter["revision_id"] = row.id
        else:
            agent = settings(key)
        prompt = agent["system_prompt"]["prompt"]
        if key == CUSTOM and agent_config.local_prompt:
            prompt = agent_config.local_prompt
        reference = variables.get("reference") or ""
        if reference and agent.get("agent_variables"):
            prompt = prompt.replace(agent["agent_variables"][0]["value"], reference)
        spec = await self._load_test_case_spec(session.test_case_id, db)
        scenario = (spec.structured_spec or {}).get("scenario_type") if spec else None
        persona = self._build_persona_engine(spec, agent_system_prompt=prompt, agent_tools=agent.get("tools"))
        audio = AudioBridge.configured(voice_config.language) if voice_config.enabled else None
        store, turns = TranscriptService(db), []

        async def caller():
            return await persona.generate_reply(turns)

        async def write(role, message, events, latency_ms):
            index = len(turns)
            turn = await store.save_turn(session.id, index, TurnRole(role), message, latency_ms=latency_ms)
            turns.append(turn)
            tracer.add_turn(index, role, message, latency_ms)
            for event in events:
                args = (
                    index,
                    event["name"],
                    event["arguments"],
                    event["output"],
                    round(event["duration_ms"]),
                )
                await store.save_tool_call(
                    session.id,
                    *args,
                    validation_status=(
                        ValidationStatus.pass_ if event["output"]["ok"] else ValidationStatus.fail
                    ),
                )
                tracer.add_tool_call(*args)
            await db.commit()

        try:
            await run_dialogue(
                agent_id=key,
                prompt=prompt,
                caller=caller,
                write=write,
                model=get_fast_llm_provider() if key == CUSTOM else None,
                audio=audio,
                scenario="retry" if scenario == "tool_failure" else "standard",
                reference=reference,
                meter=meter,
                profile=profile,
                session_id=session.id,
            )
        finally:
            if audio and audio.parts:
                session.recording_path = await asyncio.to_thread(
                    audio.save, os.getenv("RECORDING_OUTPUT_DIR", "data/audio"), session.id
                )

    # ── Voice mode (LiveKit + CallerAgent) ─────────────────────────────────────

    async def _run_livekit_voice(
        self,
        session: TestRunSession,
        agent_config: AgentConfig,
        voice_config: VoiceConfig,
        db: AsyncSession,
        input_variables: dict[str, str] | None = None,
        usage: dict | None = None,
    ) -> None:
        """Execute a voice simulation using LiveKit + Sarvam/Deepgram STT+TTS."""
        from api.services.agent_client.livekit_adapter import LiveKitAdapter
        from api.services.simulation.caller_agent import AgentTimingConfig, CallerAgent
        from api.services.simulation.voice_plugin_factory import build_streaming_stt, build_streaming_tts

        room_name: str = ""  # set from provider API call record; used in finally for cleanup
        lk = LiveKitAdapter()

        try:
            from api.integrations.provider.call_service import ProviderCallService

            provider_svc = ProviderCallService()
            # workspace_id comes from request body (per-user, per-workspace).
            # Falls back to env var for local dev (.env file) only.
            workspace_id = agent_config.workspace_id or os.getenv("PROVIDER_WORKSPACE_ID", "")

            # Step 1: Pre-create call record through the provider API so voice-agent can update it
            call_info = await provider_svc.create_call(
                agent_id=agent_config.provider_agent_id or "",
                workspace_id=workspace_id,
            )
            call_id = call_info["call_id"]
            room_name = call_info["room_id"]  # Use the room returned by the API.
            call_user_id = call_info["user_id"]

            # Step 2: Create LiveKit room with the provider API room name
            await lk.create_room(room_name)

            # Persist room name so the observe endpoint can look it up per run.
            # Must commit (not flush) — observe endpoint runs in a separate DB session.
            session.livekit_room_name = room_name
            await db.commit()

            # Step 3: Dispatch with full metadata matching what voice-agent expects
            direction = "inbound" if agent_config.call_direction == "inbound_receiver" else "outbound"
            await lk.dispatch_agent(
                room_name,
                agent_config.provider_agent_id or "",
                direction=direction,
                call_id=call_id,
                user_id=call_user_id,
                workspace_id=workspace_id,
                input_variables=input_variables or {},
            )
            caller_token = lk.generate_caller_token(room_name, user_id=call_user_id)

            # Fetch agent config + silence timer in parallel (best-effort).
            # Used to build AgentTimingConfig (adaptive turn-taking) and to
            # give PersonaEngine context for intelligent responses.
            voice_silence_timer: dict = {}
            agent_system_prompt: str = ""
            agent_tools: list[dict] = []
            raw_cfg_dict: dict = {}
            agent_timing = AgentTimingConfig.default()
            try:
                from api.integrations.provider.agent_service import ProviderAgentService

                cfg_svc = ProviderAgentService()
                agent_id = agent_config.provider_agent_id or ""

                # Fetch voice config and silence timer concurrently
                raw_cfg, silence_timer = await asyncio.gather(
                    cfg_svc.fetch_voice_config(agent_id),
                    cfg_svc.fetch_silence_timer(agent_id),
                    return_exceptions=True,
                )

                if isinstance(raw_cfg, dict):
                    raw_cfg_dict = raw_cfg
                    prompt_id = raw_cfg.get("system_prompt_id", "")
                    if prompt_id:
                        prompt_data = await cfg_svc.fetch_prompt(prompt_id)
                        if prompt_data:
                            agent_system_prompt = prompt_data.get("prompt", "")
                    agent_tools = raw_cfg.get("tools") or []
                else:
                    logger.warning("Voice config fetch failed: %s", raw_cfg)

                if isinstance(silence_timer, dict) and silence_timer:
                    voice_silence_timer = silence_timer
                else:
                    logger.warning("Silence timer fetch failed: %s", silence_timer)

                # Build adaptive timing config from both responses.
                # AgentTimingConfig derives speech_end_silence, final_marker_buffer,
                # post_speak_drain, audio_energy_threshold etc. from the agent's
                # actual tts_config, eou_config, vad_config, and silence_timer.
                if raw_cfg_dict:
                    agent_timing = AgentTimingConfig.from_provider_config(
                        raw_cfg=raw_cfg_dict,
                        silence_timer=voice_silence_timer,
                    )

                logger.info(
                    "Agent config fetched: tts_provider=%s silence_timer=%s " "prompt_len=%d tools=%d",
                    agent_timing.tts_provider,
                    voice_silence_timer,
                    len(agent_system_prompt),
                    len(agent_tools),
                )
            except Exception as cfg_exc:
                logger.warning("Could not fetch agent config — using default timing: %s", cfg_exc)

            test_case_spec = await self._load_test_case_spec(session.test_case_id, db)
            persona_engine = self._build_persona_engine(
                test_case_spec,
                agent_system_prompt=agent_system_prompt,
                voice_silence_timer=voice_silence_timer,
                agent_tools=agent_tools,
            )

            stt_plugin = build_streaming_stt(voice_config)
            tts_plugin = build_streaming_tts(voice_config)

            livekit_url = os.getenv("LIVEKIT_URL", "")
            transcript_service = TranscriptService(db)

            output_dir = os.getenv("RECORDING_OUTPUT_DIR", "data/audio")
            recording_path = os.path.join(output_dir, f"{session.id}.mp3")

            caller = CallerAgent(
                room_name=room_name,
                livekit_url=livekit_url,
                caller_token=caller_token,
                stt_plugin=stt_plugin,
                tts_plugin=tts_plugin,
                persona_engine=persona_engine,
                transcript_service=transcript_service,
                session_id=session.id,
                max_turns=20,
                simulation_mode=agent_config.call_direction,
                expected_tool_calls=self._get_expected_tool_calls_from_spec(test_case_spec),
                terminal_keywords=self._get_terminal_keywords_from_spec(test_case_spec),
                voice_silence_timer=voice_silence_timer,  # kept for legacy compat
                timing=agent_timing,  # adaptive timing from provider config
                recording_path=recording_path,
            )

            started = time.monotonic()
            try:
                await caller.run()
            finally:
                if usage is not None:
                    usage["session_seconds"] = round(time.monotonic() - started, 4)

            # Persist recording path so frontend can discover the file via DB
            if os.path.isfile(recording_path):
                session.recording_path = recording_path
                await db.commit()
                logger.info("Recording saved: %s", recording_path)

        finally:
            await lk.delete_room(room_name)
            await lk.aclose()

    # ── Text mode (HTTP / Provider API) ──────────────────────────────────────────

    async def _run_text_mode(
        self,
        session: TestRunSession,
        agent_config: AgentConfig,
        voice_config: VoiceConfig,
        db: AsyncSession,
        tracer: "LangfuseTracer | None" = None,
        usage: dict | None = None,
    ) -> None:
        """Execute a text-mode simulation using HTTP / Provider API adapter."""
        usage = usage if usage is not None else {}
        test_case_spec = await self._load_test_case_spec(session.test_case_id, db)
        persona_engine = self._build_persona_engine(test_case_spec)
        transcript_service = TranscriptService(db)

        adapter_svc = AgentClientService()
        adapter = adapter_svc.get_adapter(agent_config)
        await adapter.setup(agent_config)

        max_turns = 20
        expected_tool_calls = self._get_expected_tool_calls_from_spec(test_case_spec)
        terminal_keywords = self._get_terminal_keywords_from_spec(test_case_spec)

        turns: list = []
        completed_tool_calls: list[dict] = []
        turn_index = 0
        consecutive_timeouts = 0

        try:
            # outbound_caller: The simulated caller initiates
            if agent_config.call_direction == "outbound_caller":
                opener = await persona_engine.generate_opener()
                response = await adapter.send_message(opener, session.id)
                record_reply(usage, response.raw_response)

                opener_turn = await transcript_service.save_turn(
                    session.id, turn_index, TurnRole.user, opener
                )
                turns.append(opener_turn)
                if tracer:
                    tracer.add_turn(turn_index, "user", opener)
                turn_index += 1

                agent_turn = await transcript_service.save_turn(
                    session.id, turn_index, TurnRole.agent, response.message
                )
                turns.append(agent_turn)
                if tracer:
                    tracer.add_turn(turn_index, "agent", response.message)
                turn_index += 1

                # Handle tool calls from initial agent response
                for tc in response.tool_calls:
                    completed_tool_calls.append(tc)
                    await transcript_service.save_tool_call(
                        session.id,
                        turn_index - 1,
                        tc.get("name", "unknown"),
                        tc.get("arguments", {}),
                        tc.get("output"),
                    )
                    if tracer:
                        tracer.add_tool_call(
                            turn_index - 1,
                            tc.get("name", "unknown"),
                            tc.get("arguments", {}),
                            tc.get("output"),
                        )

                if response.is_terminal:
                    return

            while turn_index < max_turns:
                # Caller turn
                reply = await persona_engine.generate_reply(turns)
                caller_turn = await transcript_service.save_turn(session.id, turn_index, TurnRole.user, reply)
                turns.append(caller_turn)
                if tracer:
                    tracer.add_turn(turn_index, "user", reply)
                turn_index += 1

                # Agent turn
                try:
                    response = await asyncio.wait_for(
                        adapter.send_message(reply, session.id),
                        timeout=10.0,
                    )
                    record_reply(usage, response.raw_response)
                    consecutive_timeouts = 0
                except asyncio.TimeoutError:
                    consecutive_timeouts += 1
                    if consecutive_timeouts >= 3:
                        raise SimulationTimeoutError("Agent failed to respond 3 times consecutively")
                    continue

                agent_turn = await transcript_service.save_turn(
                    session.id, turn_index, TurnRole.agent, response.message
                )
                turns.append(agent_turn)
                if tracer:
                    tracer.add_turn(turn_index, "agent", response.message)
                turn_index += 1

                for tc in response.tool_calls:
                    completed_tool_calls.append(tc)
                    await transcript_service.save_tool_call(
                        session.id,
                        turn_index - 1,
                        tc.get("name", "unknown"),
                        tc.get("arguments", {}),
                        tc.get("output"),
                    )
                    if tracer:
                        tracer.add_tool_call(
                            turn_index - 1,
                            tc.get("name", "unknown"),
                            tc.get("arguments", {}),
                            tc.get("output"),
                        )

                if response.is_terminal:
                    break

                # Check termination
                should_stop, reason = persona_engine.check_termination(
                    agent_text=response.message,
                    turns=turns,
                    tool_calls=completed_tool_calls,
                    expected_tool_calls=expected_tool_calls,
                    terminal_keywords=terminal_keywords,
                )
                if should_stop:
                    logger.info("Text-mode run %s terminated: %s", session.id, reason)
                    break

        finally:
            await adapter.teardown()

    # ── Helpers ────────────────────────────────────────────────────────────────

    async def _load_test_case_spec(self, test_case_id: str, db: AsyncSession) -> TestCaseSpec | None:
        """Load TestCaseSpec (contains structured_spec with scenario_type + persona data).

        Replaces _load_conversation_spec() — ConversationSpec rows are never populated
        for extra scenarios (angry_user, silence_timeout, etc.), so we read directly
        from TestCaseSpec.structured_spec which always has scenario_type, intent,
        expected_flow, expected_tool_calls, and success_criteria set by SpecBuilder.
        """
        result = await db.execute(select(TestCaseSpec).where(TestCaseSpec.id == test_case_id))
        return result.scalar_one_or_none()

    def _build_persona_engine(
        self,
        test_case: TestCaseSpec | None,
        agent_system_prompt: str = "",
        voice_silence_timer: dict | None = None,
        agent_tools: list[dict] | None = None,
    ) -> PersonaEngine:
        """Build PersonaEngine from TestCaseSpec.structured_spec (scenario-aware).

        Reads scenario_type from structured_spec and maps it to the correct persona
        dict via _SCENARIO_PERSONA_MAP so angry_user → angry/dismissive caller,
        happy_path → cooperative caller, etc.
        """
        llm = get_fast_llm_provider()
        persona_spec: dict = _SCENARIO_PERSONA_MAP["happy_path"]  # safe default
        expected_flow: list[str] = []
        goal = "complete the conversation"

        if test_case and test_case.structured_spec:
            spec = test_case.structured_spec
            scenario_type = spec.get("scenario_type", "happy_path")
            persona_spec = _SCENARIO_PERSONA_MAP.get(scenario_type, _SCENARIO_PERSONA_MAP["happy_path"])

            # intent is the primary goal — more specific than success_criteria
            goal = spec.get("intent") or spec.get("success_criteria") or goal

            # expected_flow is a list of "Turn N — Role: description" strings
            flow = spec.get("expected_flow", [])
            if isinstance(flow, list):
                expected_flow = [str(step) for step in flow]

        return PersonaEngine(
            llm=llm,
            persona_spec=persona_spec,
            expected_flow=expected_flow,
            conversation_goal=goal,
            agent_system_prompt=agent_system_prompt,
            voice_silence_timer=voice_silence_timer or {},
            agent_tools=agent_tools or [],
        )

    def _get_expected_tool_calls_from_spec(self, test_case: TestCaseSpec | None) -> list[dict]:
        """Extract expected_tool_calls from TestCaseSpec.structured_spec."""
        if not test_case or not test_case.structured_spec:
            return []
        tc = test_case.structured_spec.get("expected_tool_calls", [])
        if isinstance(tc, list):
            return tc
        return []

    def _get_terminal_keywords_from_spec(self, test_case: TestCaseSpec | None) -> list[str]:
        """Build terminal keyword list from TestCaseSpec.structured_spec.

        Always includes the default set. Adds extra cues derived from the last
        expected_flow step and success_criteria when present.
        """
        default = ["goodbye", "thank you for calling", "is there anything else", "<eoc/>"]
        if not test_case or not test_case.structured_spec:
            return default

        spec = test_case.structured_spec
        keywords = list(default)

        # Inspect last expected_flow step for terminal signals
        flow = spec.get("expected_flow", [])
        if isinstance(flow, list) and flow:
            last_step = str(flow[-1]).lower()
            if any(kw in last_step for kw in ("close", "goodbye", "eoc", "end", "terminat", "hang up")):
                keywords.append("eoc")

        return keywords

    # ── Deprecated stubs (kept to avoid breaking any external callers) ─────────

    async def _load_conversation_spec(self, test_case_id: str, db: AsyncSession) -> ConversationSpec | None:
        """Deprecated: ConversationSpec rows are never populated for extra scenarios.

        Use _load_test_case_spec() instead. Kept here to avoid import errors if
        any external code references this method directly.
        """
        result = await db.execute(
            select(ConversationSpec).where(ConversationSpec.test_case_id == test_case_id)
        )
        return result.scalars().first()
