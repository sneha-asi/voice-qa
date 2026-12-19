"""EvaluationService — orchestrates conversation and semantic evaluation for a completed simulation run.

Pipeline:
  1. Load transcript + tool calls + structured_spec
  2. Call ConversationEvaluator (3 metrics)
  3. Call SemanticEvaluator (4 metrics)
  4. Calculate weighted confidence_score
  5. Determine verdict (pass / partial / fail)
  6. Persist EvaluationResult
  7. If confidence_score < 0.70: create ReviewCase
"""
import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import (
    EvaluationResult,
    ReviewCase,
    ReviewStatus,
    TestCaseSpec,
    TestRunSession,
    Verdict,
)
from api.llm.interfaces import LLMInterface
from api.services.evaluation.conversation_evaluator import ConversationEvaluator
from api.services.evaluation.semantic_evaluator import SemanticEvaluator
from api.services.tracing.service import TranscriptService

logger = logging.getLogger(__name__)

# Scenario-aware metric weighting.
#
# confidence_score is a weighted average of the 7 CORE metrics only.
# Voice and tool-call metrics are diagnostic and do not affect
# it. Each profile redistributes weight *across those same 7 core metrics*
# to emphasise what matters for a given scenario type — e.g. an angry-customer
# test leans on tone + relevance, a silence-handling test leans on flow +
# outcome. Every profile MUST sum to 1.0 across the 7 core metrics.
_CORE_METRICS = (
    "flow_adherence",
    "slot_coverage",
    "outcome_completion",
    "intent_recognition",
    "response_relevance",
    "hallucination_score",
    "tone_appropriateness",
)

_DEFAULT_SCENARIO = "happy_path"

_WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    # Canonical default.
    "happy_path": {
        "flow_adherence": 0.25,
        "slot_coverage": 0.20,
        "outcome_completion": 0.15,
        "intent_recognition": 0.15,
        "response_relevance": 0.10,
        "hallucination_score": 0.10,
        "tone_appropriateness": 0.05,
    },
    # Edge cases hinge on recovering and still reaching the right outcome
    # without fabricating — weight outcome + hallucination, relax flow/slot.
    "edge_case": {
        "flow_adherence": 0.10,
        "slot_coverage": 0.10,
        "outcome_completion": 0.25,
        "intent_recognition": 0.15,
        "response_relevance": 0.10,
        "hallucination_score": 0.20,
        "tone_appropriateness": 0.10,
    },
    # Angry callers: tone and on-topic relevance matter most.
    "angry_customer": {
        "flow_adherence": 0.15,
        "slot_coverage": 0.10,
        "outcome_completion": 0.10,
        "intent_recognition": 0.15,
        "response_relevance": 0.20,
        "hallucination_score": 0.05,
        "tone_appropriateness": 0.25,
    },
    # Silence handling: keeping the flow alive to the right outcome.
    "silence_handling": {
        "flow_adherence": 0.30,
        "slot_coverage": 0.15,
        "outcome_completion": 0.20,
        "intent_recognition": 0.15,
        "response_relevance": 0.10,
        "hallucination_score": 0.05,
        "tone_appropriateness": 0.05,
    },
    # Transfer/escalation: recognising intent and completing the handoff.
    "transfer_escalation": {
        "flow_adherence": 0.15,
        "slot_coverage": 0.10,
        "outcome_completion": 0.30,
        "intent_recognition": 0.20,
        "response_relevance": 0.10,
        "hallucination_score": 0.10,
        "tone_appropriateness": 0.05,
    },
}

# Backwards-compatible alias — the default profile.
_WEIGHTS: dict[str, float] = _WEIGHT_PROFILES[_DEFAULT_SCENARIO]

_REVIEW_THRESHOLD = 0.70


class EvaluationService:
    """Orchestrates conversation and semantic evaluation and persists the result.

    Does NOT own status transitions — the caller (simulation service)
    transitions TestRunSession.status based on the returned result.
    """

    def __init__(self, llm: LLMInterface, db: AsyncSession) -> None:
        self._llm = llm
        self._db = db

    async def evaluate(self, session_id: str, tracer=None) -> EvaluationResult:
        """Run full evaluation pipeline for a completed simulation run.

        Returns the persisted EvaluationResult ORM object.
        tracer: optional LangfuseTracer — adds evaluation span if provided.
        """
        # 1. Load session and test case
        session = await self._load_session(session_id)
        test_case = await self._load_test_case(session.test_case_id)

        structured_spec = test_case.structured_spec or {
            "intent": "unknown",
            "expected_flow": [],
            "expected_tool_calls": [],
            "success_criteria": "unknown",
        }

        # 2. Load transcript and tool calls
        transcript_svc = TranscriptService(self._db)
        transcript = await transcript_svc.get_transcript(session_id)
        tool_calls = await transcript_svc.get_tool_calls(session_id)

        # 3. Guard: empty transcript — fail without calling LLM
        if not transcript:
            logger.warning("Empty transcript for session %s — auto-fail", session_id)
            return await self._persist_result(
                session_id=session_id,
                metric_results=[],
                confidence_score=0.0,
                verdict=Verdict.fail,
                raw_judge_response="Empty transcript — no conversation to evaluate",
            )

        # Extract scenario_type and agent_purpose for richer evaluator context
        scenario_type: str = structured_spec.get("scenario_type", "happy_path") if isinstance(structured_spec, dict) else "happy_path"
        # agent_purpose: first 300 chars of agent's system prompt stored in structured_spec
        agent_purpose: str = str(structured_spec.get("agent_purpose", ""))[:300] if isinstance(structured_spec, dict) else ""

        # 4. Conversation Evaluator (3 metrics)
        from time import monotonic
        conv_eval = ConversationEvaluator(self._llm)
        t0 = monotonic()
        conv_metrics, conv_raw = await conv_eval.evaluate(
            transcript, tool_calls, structured_spec, scenario_type=scenario_type
        )
        conv_ms = int((monotonic() - t0) * 1000)
        if tracer is not None:
            tracer.add_evaluator_span("ConversationEvaluator", conv_metrics, conv_raw, conv_ms)

        # 5. Semantic Evaluator (4 metrics)
        sem_eval = SemanticEvaluator(self._llm)
        t0 = monotonic()
        sem_metrics, sem_raw = await sem_eval.evaluate(
            transcript, structured_spec, tool_calls=tool_calls, agent_purpose=agent_purpose
        )
        sem_ms = int((monotonic() - t0) * 1000)
        if tracer is not None:
            tracer.add_evaluator_span("SemanticEvaluator", sem_metrics, sem_raw, sem_ms)

        # 6. Combine and score (weight profile selected by scenario_type)
        all_metrics = conv_metrics + sem_metrics
        confidence_score = self._calculate_confidence(all_metrics, scenario_type)
        verdict = self._determine_verdict(confidence_score)

        raw_judge = (
            f"=== Conversation Evaluator ===\n{conv_raw}\n\n"
            f"=== Semantic Evaluator ===\n{sem_raw}"
        )

        # 7. Persist (core result — deepeval/ragas start as None)
        eval_result = await self._persist_result(
            session_id=session_id,
            metric_results=all_metrics,
            confidence_score=confidence_score,
            verdict=verdict,
            raw_judge_response=raw_judge,
        )

        import os
        if os.getenv("QA_DIAGNOSTICS", "").lower() == "true":
            # 7a. DeepEval diagnostic metrics (non-blocking)
            try:
                from api.services.evaluation.deepeval_evaluator import DeepEvalEvaluator
                # pass the shared provider so DeepEval runs on Claude (+fallback).
                deepeval_eval = DeepEvalEvaluator(self._llm)
                t0 = monotonic()
                deepeval_results = await deepeval_eval.evaluate(transcript, structured_spec)
                deepeval_ms = int((monotonic() - t0) * 1000)
                if deepeval_results is not None:
                    eval_result.deepeval_results = deepeval_results
                    await self._db.flush()
                if tracer is not None and deepeval_results:
                    tracer.add_evaluator_span("DeepEval", deepeval_results, str(deepeval_results), deepeval_ms)
            except Exception as exc:
                logger.warning("DeepEval evaluation failed (non-fatal): %s", exc)

            # 7b. RAGAS diagnostic metrics (non-blocking, only if retrieval context exists)
            try:
                from api.services.evaluation.ragas_evaluator import RagasEvaluator
                ragas_eval = RagasEvaluator(self._llm)
                t0 = monotonic()
                ragas_results = await ragas_eval.evaluate(transcript, tool_calls, structured_spec)
                ragas_ms = int((monotonic() - t0) * 1000)
                if ragas_results is not None:
                    eval_result.ragas_results = ragas_results
                    await self._db.flush()
                if tracer is not None and ragas_results:
                    tracer.add_evaluator_span("RAGAS", ragas_results, str(ragas_results), ragas_ms)
            except Exception as exc:
                logger.warning("RAGAS evaluation failed (non-fatal): %s", exc)

        # Tool evaluation
        try:
            from api.services.evaluation.tool_evaluator import ToolCallEvaluator
            tool_eval = ToolCallEvaluator()
            t0 = monotonic()
            tool_results = await tool_eval.evaluate(tool_calls, structured_spec, transcript)
            tool_ms = int((monotonic() - t0) * 1000)
            if tool_results is not None:
                current_metrics = list(eval_result.metric_results or [])
                for metric_name in ["tool_call_correctness", "tool_call_ordering", "tool_call_timing", "tool_output_handling"]:
                    if metric_name in tool_results:
                        current_metrics.append({
                            "name": metric_name, "score": tool_results[metric_name]["score"],
                            "reasoning": tool_results[metric_name]["reasoning"], "evidence": "", "source": "tool_evaluator",
                        })
                eval_result.metric_results = current_metrics
                await self._db.flush()
            if tracer is not None and tool_results:
                tracer.add_evaluator_span("ToolEval", tool_results, str(tool_results), tool_ms)
        except Exception as exc:
            logger.warning("Tool evaluation failed (non-fatal): %s", exc)

        # 7b. Voice metrics (non-blocking, only for voice-enabled runs)
        try:
            from api.services.evaluation.voice_evaluator import VoiceEvaluator
            voice_eval = VoiceEvaluator(self._llm)
            t0 = monotonic()
            voice_results = await voice_eval.evaluate(transcript, tool_calls, session.voice_enabled)
            voice_ms = int((monotonic() - t0) * 1000)
            if voice_results is not None:
                eval_result.voice_metrics = voice_results
                await self._db.flush()
            if tracer is not None and voice_results:
                tracer.add_evaluator_span("VoiceMetrics", voice_results, str(voice_results), voice_ms)
        except Exception as exc:
            logger.warning("Voice evaluation failed (non-fatal): %s", exc)

        # 8. Create ReviewCase if below threshold
        if confidence_score < _REVIEW_THRESHOLD:
            review_case = ReviewCase(
                session_id=session_id,
                status=ReviewStatus.pending_review,
            )
            self._db.add(review_case)
            await self._db.flush()
            logger.info(
                "ReviewCase created for session %s (confidence=%.3f < %.2f)",
                session_id, confidence_score, _REVIEW_THRESHOLD,
            )

        # Emit evaluation span to Langfuse
        if tracer is not None:
            tracer.add_evaluation(verdict.value, confidence_score, all_metrics)

        logger.info(
            "Evaluation complete: session=%s verdict=%s confidence=%.4f metrics=%d",
            session_id, verdict.value, confidence_score, len(all_metrics),
        )
        return eval_result

    # ── Helpers ────────────────────────────────────────────────────────────

    async def _load_session(self, session_id: str) -> TestRunSession:
        result = await self._db.execute(
            select(TestRunSession).where(TestRunSession.id == session_id)
        )
        session = result.scalar_one_or_none()
        if session is None:
            raise ValueError(f"TestRunSession not found: {session_id}")
        return session

    async def _load_test_case(self, test_case_id: str) -> TestCaseSpec:
        result = await self._db.execute(
            select(TestCaseSpec).where(TestCaseSpec.id == test_case_id)
        )
        tc = result.scalar_one_or_none()
        if tc is None:
            raise ValueError(f"TestCaseSpec not found: {test_case_id}")
        return tc

    @staticmethod
    def _calculate_confidence(metrics: list[dict], scenario_type: str = _DEFAULT_SCENARIO) -> float:
        """Weighted sum of the 7 core metrics

        picks the weight profile for ``scenario_type`` (falling back to
        the ``happy_path`` default for unknown types), so the same transcript
        scores differently depending on what the test is meant to exercise.
        """
        weights = _WEIGHT_PROFILES.get(scenario_type, _WEIGHT_PROFILES[_DEFAULT_SCENARIO])
        score = sum(
            weights.get(m["name"], 0.0) * m["score"]
            for m in metrics
        )
        return round(score, 4)

    @staticmethod
    def _determine_verdict(confidence_score: float) -> Verdict:
        """verdict thresholds."""
        if confidence_score >= 0.75:
            return Verdict.pass_
        if confidence_score >= 0.50:
            return Verdict.partial
        return Verdict.fail

    async def _persist_result(
        self,
        session_id: str,
        metric_results: list[dict],
        confidence_score: float,
        verdict: Verdict,
        raw_judge_response: str,
    ) -> EvaluationResult:
        eval_result = EvaluationResult(
            session_id=session_id,
            verdict=verdict,
            confidence_score=confidence_score,
            metric_results=metric_results,
            deepeval_results=None,
            ragas_results=None,
            voice_metrics=None,
            raw_judge_response=raw_judge_response,
        )
        self._db.add(eval_result)
        await self._db.flush()
        return eval_result
