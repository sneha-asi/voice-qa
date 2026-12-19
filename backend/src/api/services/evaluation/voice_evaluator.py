"""Voice metrics evaluator — computes voice-specific quality scores.

These are DIAGNOSTIC — they do NOT affect the core confidence_score.

Computed from transcript data (latency_ms, timestamps, tool calls).
No audio diarization required — uses turn-level metadata only.
"""
import logging
import statistics
from typing import Any

from api.llm.interfaces import LLMInterface

logger = logging.getLogger(__name__)

# Latency thresholds
_LATENCY_GOOD_AVG = 500    # ms — score 1.0
_LATENCY_BAD_AVG = 2000    # ms — score 0.0
_LATENCY_GOOD_P95 = 1000   # ms
_LATENCY_BAD_P95 = 3000    # ms

# Silence thresholds
_SILENCE_GAP_THRESHOLD_MS = 5000  # 5s gap between turns = potential silence issue

# Call control tool patterns
_TRANSFER_TOOLS = {"transfer", "warm_transfer", "cold_transfer", "transfer_call"}
_HOLD_TOOLS = {"hold", "put_on_hold", "resume"}


class VoiceEvaluator:
    """Computes voice-specific metrics from transcript and tool call data."""

    def __init__(self, llm: LLMInterface) -> None:
        self._llm = llm

    async def evaluate(
        self,
        transcript: list[Any],
        tool_calls: list[Any],
        voice_enabled: bool,
    ) -> dict | None:
        """Run voice metrics. Returns None if not a voice run."""
        if not voice_enabled:
            return None

        turns = self._build_turns(transcript)
        if len(turns) < 2:
            return None

        results = {}

        # 1. Response Latency
        results["response_latency"] = self._compute_latency(turns)

        # 2. Silence Handling
        results["silence_handling"] = self._compute_silence_handling(turns)

        # 3. Call Control
        results["call_control"] = self._compute_call_control(tool_calls)

        # 4. TTS Naturalness (LLM-judged)
        try:
            results["tts_naturalness"] = await self._evaluate_naturalness(turns)
        except Exception as e:
            logger.warning("TTS naturalness evaluation failed: %s", e)
            results["tts_naturalness"] = None

        logger.info("Voice metrics: latency=%.2f silence=%.2f",
                     results["response_latency"].get("score", 0) if results["response_latency"] else 0,
                     results["silence_handling"].get("score", 0) if results["silence_handling"] else 0)
        return results

    def _compute_latency(self, turns: list[dict]) -> dict:
        """Compute response latency stats from agent turns."""
        agent_latencies = [
            t["latency_ms"] for t in turns
            if t["role"] == "agent" and t.get("latency_ms") is not None and t["latency_ms"] > 0
        ]

        if not agent_latencies:
            return {"score": 0.5, "avg_ms": 0, "p95_ms": 0, "p99_ms": 0, "reasoning": "No latency data available"}

        avg = statistics.mean(agent_latencies)
        sorted_lat = sorted(agent_latencies)
        p95_idx = min(int(len(sorted_lat) * 0.95), len(sorted_lat) - 1)
        p99_idx = min(int(len(sorted_lat) * 0.99), len(sorted_lat) - 1)
        p95 = sorted_lat[p95_idx]
        p99 = sorted_lat[p99_idx]

        # Score: linear interpolation between good and bad thresholds
        avg_score = max(0, min(1, 1 - (avg - _LATENCY_GOOD_AVG) / (_LATENCY_BAD_AVG - _LATENCY_GOOD_AVG)))
        p95_score = max(0, min(1, 1 - (p95 - _LATENCY_GOOD_P95) / (_LATENCY_BAD_P95 - _LATENCY_GOOD_P95)))
        score = round((avg_score * 0.6 + p95_score * 0.4), 4)

        reasoning = f"Avg {int(avg)}ms, P95 {int(p95)}ms across {len(agent_latencies)} agent responses"

        return {
            "score": score,
            "avg_ms": int(avg),
            "p95_ms": int(p95),
            "p99_ms": int(p99),
            "reasoning": reasoning,
        }

    def _compute_silence_handling(self, turns: list[dict]) -> dict:
        """Detect silence gaps and check if agent re-prompted."""
        silence_events = []
        re_prompts = 0

        for i in range(1, len(turns)):
            prev = turns[i - 1]
            curr = turns[i]

            # Check silence_before_ms if available
            silence_ms = curr.get("silence_before_ms") or 0

            # Fallback: estimate from timestamps
            if silence_ms == 0 and prev.get("timestamp") and curr.get("timestamp"):
                try:
                    from datetime import datetime
                    t1 = prev["timestamp"] if isinstance(prev["timestamp"], datetime) else datetime.fromisoformat(str(prev["timestamp"]).replace("Z", "+00:00"))
                    t2 = curr["timestamp"] if isinstance(curr["timestamp"], datetime) else datetime.fromisoformat(str(curr["timestamp"]).replace("Z", "+00:00"))
                    silence_ms = int((t2 - t1).total_seconds() * 1000)
                    # Subtract latency of current turn
                    if curr.get("latency_ms"):
                        silence_ms = max(0, silence_ms - curr["latency_ms"])
                except Exception:
                    silence_ms = 0

            if silence_ms >= _SILENCE_GAP_THRESHOLD_MS:
                silence_events.append(silence_ms)
                # Check if the next turn is an agent re-prompt
                if curr["role"] == "agent":
                    msg_lower = curr.get("message", "").lower()
                    if any(phrase in msg_lower for phrase in ["are you there", "still there", "hello?", "can you hear", "are you still", "hi?"]):
                        re_prompts += 1

        silence_count = len(silence_events)
        avg_silence = int(statistics.mean(silence_events)) if silence_events else 0
        max_silence = max(silence_events) if silence_events else 0

        if silence_count == 0:
            score = 1.0
            reasoning = "No significant silence gaps detected"
        else:
            re_prompt_ratio = re_prompts / silence_count if silence_count > 0 else 0
            score = round(min(1.0, re_prompt_ratio * 0.8 + 0.2), 4)
            reasoning = f"{silence_count} silence events, agent re-prompted {re_prompts} times"

        return {
            "score": score,
            "avg_silence_duration_ms": avg_silence,
            "max_silence_ms": max_silence,
            "silence_count": silence_count,
            "re_prompt_on_silence": re_prompts > 0,
            "reasoning": reasoning,
        }

    def _compute_call_control(self, tool_calls: list[Any]) -> dict:
        """Check transfer/hold tool calls."""
        transfers = 0
        transfer_success = 0
        holds = 0

        for tc in tool_calls:
            name = (getattr(tc, "tool_name", "") if not isinstance(tc, dict) else tc.get("tool_name", "")).lower()
            status = (getattr(tc, "validation_status", "") if not isinstance(tc, dict) else tc.get("validation_status", ""))
            if hasattr(status, "value"):
                status = status.value

            if any(t in name for t in _TRANSFER_TOOLS):
                transfers += 1
                if status == "pass":
                    transfer_success += 1
            elif any(h in name for h in _HOLD_TOOLS):
                holds += 1

        return {
            "hold_count": holds,
            "transfer_count": transfers,
            "transfer_success": transfers > 0 and transfer_success == transfers,
            "voicemail_detected": False,
            "reasoning": f"{transfers} transfers, {holds} holds" if transfers + holds > 0 else "No call control actions",
        }

    async def _evaluate_naturalness(self, turns: list[dict]) -> dict:
        """LLM judges if agent responses sound natural for a voice conversation.

        validates the judge's JSON object against a Pydantic schema and
        retries once on a parse failure before falling back to the neutral 0.5.
        """
        from api.llm.interfaces import LLMMessage
        from api.schemas.evaluation_responses import (
            StructuredOutputError,
            _CORRECTION_HINT_OBJECT,
            generate_validated,
            parse_voice_naturalness,
        )

        agent_messages = [t["message"] for t in turns if t["role"] == "agent" and t.get("message")]
        if not agent_messages:
            return {"score": 0.5, "provider": "unknown", "reasoning": "No agent messages to evaluate"}

        sample = "\n".join(f"Agent: {m}" for m in agent_messages[:8])

        messages = [
            LLMMessage(role="system", content=(
                "You evaluate whether an AI voice agent's responses sound natural when spoken aloud. "
                "Score from 0.0 (robotic, awkward) to 1.0 (natural, conversational). "
                "Consider: sentence length (short is better for voice), filler words, "
                "conversational flow, avoiding text-only patterns (bullet points, URLs, long lists). "
                "Respond with ONLY a JSON object: {\"score\": 0.XX, \"reasoning\": \"...\"}"
            )),
            LLMMessage(role="user", content=f"Rate the naturalness of these voice agent responses:\n\n{sample}"),
        ]

        try:
            result, _ = await generate_validated(
                self._llm,
                messages,
                parse_voice_naturalness,
                temperature=0.0,
                max_tokens=200,
                correction_hint=_CORRECTION_HINT_OBJECT,
            )
        except StructuredOutputError:
            return {"score": 0.5, "provider": "llm-judge", "reasoning": "Could not parse LLM response"}

        return {
            "score": round(result["score"], 4),
            "provider": "llm-judge",
            "reasoning": result["reasoning"],
        }

    @staticmethod
    def _build_turns(transcript: list[Any]) -> list[dict]:
        turns = []
        for t in transcript:
            if isinstance(t, dict):
                turns.append(t)
            else:
                d = {
                    "role": getattr(t, "role", "user"),
                    "message": getattr(t, "message", ""),
                    "latency_ms": getattr(t, "latency_ms", None),
                    "silence_before_ms": getattr(t, "silence_before_ms", None),
                    "timestamp": getattr(t, "timestamp", None),
                }
                if hasattr(d["role"], "value"):
                    d["role"] = d["role"].value
                turns.append(d)
        return turns
