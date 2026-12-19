"""Langfuse tracing integration.

    TestRun (root trace) → ConversationTurn (span) → ToolCall (event)
    TestRun → Evaluation (span)

All calls are wrapped in try/except — app runs without tracing configured.
Env vars required: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST (optional).
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

# Module-level Langfuse client (lazy init, shared across all requests)
_client = None
_client_initialized = False


def _get_client():
    """Lazy-init Langfuse client. Returns None if env vars not set."""
    global _client, _client_initialized
    if _client_initialized:
        return _client
    _client_initialized = True
    try:
        public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "")
        if not public_key or not secret_key:
            logger.info(
                "Langfuse: LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY not set — tracing disabled"
            )
            return None
        host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
        from langfuse import Langfuse
        _client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
        logger.info("Langfuse: tracing enabled (host=%s)", host)
    except Exception as exc:
        logger.warning("Langfuse: failed to initialize client: %s", exc)
    return _client


class LangfuseTracer:
    """Manages a single TestRun trace lifecycle.

    Calling `client.trace(id=run_id)` in both the simulation and evaluation
    services attaches spans to the same root trace — Langfuse deduplicates by ID.

    Usage:
        tracer = LangfuseTracer(run_id, test_case_id)
        tracer.start_run(agent_config_type)
        tracer.add_turn(turn_index, "user", message)
        tracer.add_tool_call(turn_index, "search_flights", args, output)
        tracer.add_evaluation("pass", 0.91, metric_results)
        tracer.end_run("completed")
    """

    def __init__(self, run_id: str, test_case_id: str) -> None:
        self._run_id = run_id
        self._test_case_id = test_case_id
        self._trace = None

    def _ensure_trace(self) -> bool:
        """Get or attach to the root trace. Returns True if tracing is active."""
        if self._trace is not None:
            return True
        try:
            client = _get_client()
            if client is None:
                return False
            self._trace = client.trace(
                id=self._run_id,
                name="TestRun",
                metadata={"test_case_id": self._test_case_id},
                tags=["voice_qa"],
            )
            return True
        except Exception as exc:
            logger.warning("Langfuse: _ensure_trace failed: %s", exc)
            return False

    def start_run(self, agent_config_type: str) -> None:
        """Create the root TestRun trace with run metadata."""
        try:
            client = _get_client()
            if client is None:
                return
            self._trace = client.trace(
                id=self._run_id,
                name="TestRun",
                metadata={
                    "test_case_id": self._test_case_id,
                    "agent_config_type": agent_config_type,
                },
                tags=["voice_qa", "simulation"],
            )
        except Exception as exc:
            logger.warning("Langfuse: start_run failed: %s", exc)

    def add_turn(
        self,
        turn_index: int,
        role: str,
        message: str,
        latency_ms: int | None = None,
    ) -> None:
        """Add a conversation turn as a span on the root trace."""
        try:
            if not self._ensure_trace():
                return
            kwargs: dict = {
                "name": f"Turn-{turn_index}",
                "metadata": {"turn_index": turn_index, "role": role, "latency_ms": latency_ms},
            }
            if role == "user":
                kwargs["input"] = {"message": message}
            else:
                kwargs["output"] = {"message": message}
            self._trace.span(**kwargs)
        except Exception as exc:
            logger.warning("Langfuse: add_turn failed: %s", exc)

    def add_tool_call(
        self,
        turn_index: int,
        tool_name: str,
        arguments: dict,
        output: dict | None = None,
        duration_ms: int | None = None,
        validation_status: str = "missing",
    ) -> None:
        """Add a tool call as an event on the root trace."""
        try:
            if not self._ensure_trace():
                return
            self._trace.event(
                name=f"ToolCall-{tool_name}",
                metadata={
                    "turn_index": turn_index,
                    "tool_name": tool_name,
                    "duration_ms": duration_ms,
                    "validation_status": validation_status,
                },
                input=arguments,
                output=output,
            )
        except Exception as exc:
            logger.warning("Langfuse: add_tool_call failed: %s", exc)

    def add_evaluator_span(
        self,
        evaluator_name: str,
        metrics: list[dict],
        raw_response: str,
        duration_ms: int | None = None,
    ) -> None:
        """Add an individual evaluator span with per-metric scores."""
        try:
            if not self._ensure_trace():
                return
            metric_scores = {m["name"]: round(m["score"], 4) for m in metrics}
            self._trace.span(
                name=evaluator_name,
                metadata={
                    "metric_count": len(metrics),
                    "duration_ms": duration_ms,
                },
                input={"metrics_evaluated": list(metric_scores.keys())},
                output={"scores": metric_scores, "raw_response_length": len(raw_response)},
            )
        except Exception as exc:
            logger.warning("Langfuse: add_evaluator_span failed: %s", exc)

    def add_evaluation(
        self,
        verdict: str,
        confidence_score: float,
        metric_results: list[dict],
    ) -> None:
        """Add final Evaluation summary span and update the root trace output."""
        try:
            if not self._ensure_trace():
                return
            metric_scores = {m["name"]: round(m["score"], 4) for m in metric_results}
            self._trace.span(
                name="Evaluation",
                metadata={"verdict": verdict, "confidence_score": confidence_score},
                input={"metric_count": len(metric_results)},
                output={"verdict": verdict, "confidence_score": confidence_score, "metrics": metric_scores},
            )
            self._trace.update(
                output={"verdict": verdict, "confidence_score": confidence_score},
                metadata={"verdict": verdict, "confidence_score": confidence_score},
            )
        except Exception as exc:
            logger.warning("Langfuse: add_evaluation failed: %s", exc)

    def add_cost(self, cost_summary: dict) -> None:
        """Attach per-run token usage + estimated cost to the trace.

        Adds a CostSummary span and surfaces the headline numbers on the root
        trace so cost is visible alongside the run's verdict in Langfuse.
        """
        try:
            if not self._ensure_trace():
                return
            self._trace.span(
                name="CostSummary",
                metadata=cost_summary,
                output={
                    "estimated_cost_usd": cost_summary.get("estimated_cost_usd"),
                    "total_tokens": cost_summary.get("total_tokens"),
                    "calls": cost_summary.get("calls"),
                },
            )
            self._trace.update(metadata={"cost": cost_summary})
        except Exception as exc:
            logger.warning("Langfuse: add_cost failed: %s", exc)

    def end_run(self, status: str) -> None:
        """Finalize the trace and flush pending events to Langfuse."""
        try:
            if self._trace is not None:
                self._trace.update(metadata={"final_status": status})
            client = _get_client()
            if client is not None:
                client.flush()
        except Exception as exc:
            logger.warning("Langfuse: end_run failed: %s", exc)
