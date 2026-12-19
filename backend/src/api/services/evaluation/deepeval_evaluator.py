"""DeepEval diagnostic evaluator — voice-specific conversation quality metrics."""
import asyncio
import logging
from typing import Any

from api.llm.interfaces import LLMInterface, LLMMessage

logger = logging.getLogger(__name__)

# 5 voice-specific GEval metrics. Each is (name, criteria); the criteria
# string is the rubric handed to the judge LLM.
_VOICE_METRICS: list[tuple[str, str]] = [
    (
        "confirmation_discipline",
        "Evaluate whether the agent explicitly confirms critical data (phone "
        "numbers, dates, amounts, names) by reading them back before acting. "
        "STT errors are common in voice, so good agents always confirm.",
    ),
    (
        "recovery_from_misunderstanding",
        "Evaluate how well the agent recovers when it appears to misunderstand "
        "the user — does it ask for clarification gracefully, or proceed with "
        "wrong assumptions? This is the #1 voice UX failure mode.",
    ),
    (
        "response_conciseness",
        "Evaluate whether agent responses are appropriately brief for a spoken "
        "conversation. Penalize long-winded responses that would be tedious to "
        "listen to out loud.",
    ),
    (
        "escalation_judgment",
        "Evaluate whether the agent correctly identifies when to transfer to a "
        "human versus when to keep trying to resolve the issue itself. Both "
        "over-escalation and under-escalation have high cost.",
    ),
    (
        "emotional_calibration",
        "Evaluate whether the agent's tone and approach matches the user's "
        "emotional state — empathetic with frustrated users, efficient with "
        "rushed users, patient with confused users.",
    ),
]


class DeepEvalEvaluator:
    """Runs voice-specific DeepEval quality metrics on a completed transcript."""

    def __init__(self, llm: LLMInterface | None = None) -> None:
        # the orchestrator passes its shared provider (Claude + fallback).
        # When None we resolve one lazily so the evaluator still works standalone.
        self._llm = llm

    async def evaluate(self, transcript: list[Any], structured_spec: dict) -> dict | None:
        try:
            from deepeval.metrics import ConversationalGEval, KnowledgeRetentionMetric
            from deepeval.test_case import ConversationalTestCase, Turn
        except ImportError:
            logger.warning("deepeval not installed — skipping voice quality metrics")
            return None

        # DeepEval now runs on Claude via our LLMInterface, so the old
        # "skip without OPENAI_API_KEY" guard is gone. Skip only when no LLM
        # provider is configured at all (otherwise every metric would fail).
        model = self._build_eval_model()
        if model is None:
            logger.info("No LLM provider configured — skipping DeepEval voice metrics")
            return None

        try:
            turns = self._build_turns(transcript)
            if len(turns) < 2:
                return None

            deepeval_turns = []
            for t in turns:
                role = "assistant" if t["role"] == "agent" else "user"
                deepeval_turns.append(Turn(role=role, content=t["message"]))

            conv_test_case = ConversationalTestCase(turns=deepeval_turns)
            results: dict[str, Any] = {}

            # 5 voice-specific GEvals.
            for name, criteria in _VOICE_METRICS:
                try:
                    m = ConversationalGEval(
                        name=name,
                        criteria=criteria,
                        threshold=0.5,
                        async_mode=False,
                        model=model,
                    )
                    await asyncio.to_thread(m.measure, conv_test_case)
                    results[name] = {
                        "score": round(float(m.score or 0), 4),
                        "reasoning": str(m.reason or ""),
                    }
                except Exception as e:
                    logger.warning("DeepEval %s failed: %s", name, e)
                    results[name] = None

            # Keep knowledge_retention for conversations > 5 turns (still valuable
            # for voice — checks the agent didn't forget context mid-call).
            if len(turns) > 5:
                try:
                    m = KnowledgeRetentionMetric(threshold=0.5, async_mode=False, model=model)
                    await asyncio.to_thread(m.measure, conv_test_case)
                    results["knowledge_retention"] = {
                        "score": round(float(m.score or 0), 4),
                        "reasoning": str(m.reason or ""),
                    }
                except Exception as e:
                    logger.warning("DeepEval KnowledgeRetention failed: %s", e)
                    results["knowledge_retention"] = None
            else:
                results["knowledge_retention"] = None

            logger.info(
                "DeepEval voice metrics: %s",
                {k: v.get("score") if v else None for k, v in results.items()},
            )
            return results
        except Exception as exc:
            logger.warning("DeepEval evaluation failed (non-fatal): %s", exc)
            return None

    # ── Helpers ────────────────────────────────────────────────

    def _build_eval_model(self) -> Any | None:
        """wrap our LLMInterface as a DeepEval custom model (Claude-backed).

        Returns None when no LLM provider can be resolved, so ``evaluate`` skips
        cleanly instead of letting every metric fail.
        """
        llm = self._llm
        if llm is None:
            try:
                from api.llm.factory import get_llm_provider
                llm = get_llm_provider()
            except Exception as exc:  # no key configured
                logger.info("Could not resolve LLM provider for DeepEval: %s", exc)
                return None
        try:
            model_cls = _claude_deepeval_model_class()
            return model_cls(llm)
        except Exception as exc:
            logger.warning("Could not build Claude-backed DeepEval model: %s", exc)
            return None

    @staticmethod
    def _build_turns(transcript: list[Any]) -> list[dict]:
        turns = []
        for t in transcript:
            if isinstance(t, dict):
                turns.append({"role": t.get("role", "user"), "message": t.get("message", "")})
            else:
                role = getattr(t, "role", "user")
                if hasattr(role, "value"):
                    role = role.value
                turns.append({"role": str(role), "message": getattr(t, "message", "")})
        return turns


_CLAUDE_MODEL_CLASS: Any | None = None


def _claude_deepeval_model_class() -> Any:
    """Lazily build (and cache) the ``DeepEvalBaseLLM`` subclass.

    Defined lazily because ``DeepEvalBaseLLM`` only exists when deepeval is
    installed — importing it at module load would break the graceful
    "deepeval not installed" path.
    """
    global _CLAUDE_MODEL_CLASS
    if _CLAUDE_MODEL_CLASS is not None:
        return _CLAUDE_MODEL_CLASS

    from deepeval.models.base_model import DeepEvalBaseLLM

    class _ClaudeDeepEvalModel(DeepEvalBaseLLM):
        """Bridges DeepEval's model interface to our async ``LLMInterface``.

        DeepEval drives metrics with a synchronous ``generate`` (and async
        ``a_generate``). The GEval prompt already instructs the judge to emit
        JSON, and DeepEval parses that JSON itself, so we just return the raw
        model text. temperature=0 is enforced (mandatory for eval calls).
        """

        def __init__(self, llm: LLMInterface) -> None:
            self._llm = llm

        def load_model(self, *args, **kwargs) -> "DeepEvalBaseLLM":
            return self

        def get_model_name(self, *args, **kwargs) -> str:
            return "qa-llm (Claude-backed)"

        async def _acall(self, prompt: Any) -> str:
            resp = await self._llm.generate(
                [LLMMessage(role="user", content=str(prompt))],
                temperature=0.0,
            )
            return resp.content

        def generate(self, prompt: Any, *args, **kwargs) -> str:
            # Called from within asyncio.to_thread — no running loop in this
            # worker thread, so asyncio.run is safe. The defensive branch covers
            # the (unexpected) case of being called inside a live loop.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self._acall(prompt))
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(self._acall(prompt))
            finally:
                loop.close()

        async def a_generate(self, prompt: Any, *args, **kwargs) -> str:
            return await self._acall(prompt)

    _CLAUDE_MODEL_CLASS = _ClaudeDeepEvalModel
    return _CLAUDE_MODEL_CLASS
