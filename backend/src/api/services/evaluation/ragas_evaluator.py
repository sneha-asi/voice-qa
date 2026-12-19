"""RAGAS diagnostic evaluator — grounding / faithfulness metrics."""
import asyncio
import json
import logging
import os
from typing import Any

from api.llm.interfaces import LLMInterface

logger = logging.getLogger(__name__)

# Tool names that indicate retrieval operations
_RETRIEVAL_TOOL_PATTERNS = {"search", "retrieve", "lookup", "query", "knowledge", "rag", "fetch_doc", "get_context"}


class RagasEvaluator:
    """Runs RAGAS grounding metrics when retrieval context is available.

    Results are stored in EvaluationResult.ragas_results (JSON nullable).
    """

    def __init__(self, llm: LLMInterface) -> None:
        self._llm = llm

    async def evaluate(
        self,
        transcript: list[Any],
        tool_calls: list[Any],
        structured_spec: dict,
    ) -> dict | None:
        """Run RAGAS metrics. Returns None only if no context at all or ragas unavailable.

        Metrics:
          - faithfulness: Agent response is faithful to its instructions / context
          - answer_relevancy: Response is relevant to the question given context
          - context_precision: Context is relevant to the question
        """
        # 1. Build the grounding context: retrieval tool outputs (if any) PLUS
        #    the agent's own instructions (S3.1.1) so RAGAS fires on every run.
        contexts = self._extract_retrieval_contexts(tool_calls)
        instruction_context = self._extract_instruction_context(structured_spec)
        if instruction_context:
            contexts = [*contexts, instruction_context]

        if not contexts:
            logger.info("No retrieval or instruction context available — skipping RAGAS metrics")
            return None

        try:
            from ragas import evaluate as ragas_evaluate
            from ragas.metrics import faithfulness, answer_relevancy, context_precision
            from datasets import Dataset
        except ImportError:
            logger.warning("ragas or datasets not installed — skipping RAGAS metrics")
            return None

        # RAGAS uses OpenAI (LLM + embeddings) under the hood — it ignores the
        # LLMInterface this class is constructed with. Without an OPENAI_API_KEY
        # every metric returns NaN, so skip cleanly instead of burning failed calls.
        if not os.getenv("OPENAI_API_KEY"):
            logger.info("OPENAI_API_KEY not set — skipping RAGAS metrics (RAGAS requires OpenAI)")
            return None

        try:
            # 2. Build question/answer pairs from transcript
            qa_pairs = self._extract_qa_pairs(transcript)
            if not qa_pairs:
                return None

            # 3. Build RAGAS dataset
            data = {
                "question": [qa["question"] for qa in qa_pairs],
                "answer": [qa["answer"] for qa in qa_pairs],
                "contexts": [contexts for _ in qa_pairs],  # same context pool for all
            }

            dataset = await asyncio.to_thread(Dataset.from_dict, data)

            # 4. Run RAGAS evaluation
            ragas_result = await asyncio.to_thread(
                ragas_evaluate,
                dataset=dataset,
                metrics=[faithfulness, answer_relevancy, context_precision],
                raise_exceptions=False,
            )

            # 5. Extract scores
            results = {}
            score_dict = ragas_result if isinstance(ragas_result, dict) else getattr(ragas_result, "scores", {})
            if not isinstance(score_dict, dict) and hasattr(ragas_result, "__getitem__"):
                score_dict = dict(ragas_result)

            for metric_name in ["faithfulness", "answer_relevancy", "context_precision"]:
                score = score_dict.get(metric_name)
                if score is not None:
                    results[metric_name] = {
                        "score": round(float(score), 4),
                        "reasoning": f"RAGAS {metric_name} computed over {len(qa_pairs)} QA pairs with {len(contexts)} context chunks",
                    }
                else:
                    results[metric_name] = None

            logger.info("RAGAS metrics completed: %s", list(results.keys()))
            return results

        except Exception as exc:
            logger.warning("RAGAS evaluation failed (non-fatal): %s", exc)
            return None

    @staticmethod
    def _extract_retrieval_contexts(tool_calls: list[Any]) -> list[str]:
        """Extract context strings from tool calls that look like retrieval operations."""
        contexts = []
        for tc in tool_calls:
            name = getattr(tc, "tool_name", "") if not isinstance(tc, dict) else tc.get("tool_name", "")
            name_lower = name.lower()

            if any(pattern in name_lower for pattern in _RETRIEVAL_TOOL_PATTERNS):
                output = getattr(tc, "output", None) if not isinstance(tc, dict) else tc.get("output")
                ctx = _extract_context_from_output(output)
                if ctx:
                    contexts.append(ctx)

        return contexts

    @staticmethod
    def _extract_instruction_context(structured_spec: dict) -> str | None:
        """build grounding context from the agent's own instructions.

        Prefers an explicit system prompt / purpose if the spec carries one
        (e.g. `agent_purpose`, fetched live from the agent provider during ingestion).
        Otherwise synthesizes one from the structured spec's intent, expected
        flow, and success criteria so `faithfulness` always has something to
        ground the agent's responses against — even for non-retrieval agents.
        """
        if not isinstance(structured_spec, dict):
            return None

        # Explicit prompt / purpose wins when available.
        for key in ("agent_purpose", "system_prompt", "agent_prompt"):
            val = structured_spec.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

        parts: list[str] = []
        intent = structured_spec.get("intent")
        if isinstance(intent, str) and intent.strip():
            parts.append(f"The agent's purpose: {intent.strip()}.")

        flow = structured_spec.get("expected_flow")
        if isinstance(flow, list) and flow:
            steps = ", ".join(str(s) for s in flow if str(s).strip())
            if steps:
                parts.append(f"Expected conversation flow: {steps}.")

        criteria = structured_spec.get("success_criteria")
        if isinstance(criteria, str) and criteria.strip():
            parts.append(f"Success criteria: {criteria.strip()}.")

        if not parts:
            return None
        return " ".join(parts)

    @staticmethod
    def _extract_qa_pairs(transcript: list[Any]) -> list[dict]:
        """Extract question/answer pairs from transcript turns."""
        pairs = []
        turns = []
        for t in transcript:
            if isinstance(t, dict):
                turns.append({"role": t.get("role", "user"), "message": t.get("message", "")})
            else:
                turns.append({"role": getattr(t, "role", "user"), "message": getattr(t, "message", "")})

        for i, turn in enumerate(turns):
            if turn["role"] == "user" and i + 1 < len(turns) and turns[i + 1]["role"] == "agent":
                pairs.append({
                    "question": turn["message"],
                    "answer": turns[i + 1]["message"],
                })

        return pairs


def _extract_context_from_output(output: Any) -> str | None:
    """Extract context string from various tool output shapes."""
    if output is None:
        return None

    if isinstance(output, str):
        return output if len(output) > 10 else None

    if isinstance(output, dict):
        # Common shapes: {"documents": [...]}, {"context": "..."}, {"results": [...]}
        for key in ("documents", "context", "results", "content", "text", "data"):
            val = output.get(key)
            if val:
                if isinstance(val, list):
                    return " ".join(str(item) for item in val[:5])  # cap at 5 items
                return str(val)

        # Fallback: JSON-serialize the whole output
        try:
            serialized = json.dumps(output)
            return serialized if len(serialized) > 10 else None
        except (TypeError, ValueError):
            return None

    return str(output) if output else None
