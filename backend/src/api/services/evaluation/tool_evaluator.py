"""Tool call evaluator — validates tool usage correctness.

These are DIAGNOSTIC — they do NOT affect the core confidence_score.

Computed from ToolCallEvent records + structured_spec expected_tool_calls.
"""
import logging
from typing import Any

logger = logging.getLogger(__name__)


class ToolCallEvaluator:
    """Evaluates tool call correctness against expected tool calls from the test spec."""

    async def evaluate(
        self,
        tool_calls: list[Any],
        structured_spec: dict,
        transcript: list[Any],
    ) -> dict | None:
        """Evaluate tool calls. Returns None if no tool calls and none expected."""
        expected = self._get_expected_tools(structured_spec)
        actual = self._build_actual_tools(tool_calls)

        if not expected and not actual:
            return None

        results = {}
        results["tool_call_correctness"] = self._evaluate_correctness(expected, actual)
        results["tool_call_ordering"] = self._evaluate_ordering(expected, actual)
        results["tool_call_timing"] = self._evaluate_timing(actual, transcript)
        results["tool_output_handling"] = self._evaluate_output_handling(actual, transcript)
        results["summary"] = {
            "expected_count": len(expected),
            "actual_count": len(actual),
            "matched": sum(1 for a in actual if any(e["name"] == a["name"] for e in expected)),
            "unexpected": sum(1 for a in actual if not any(e["name"] == a["name"] for e in expected)),
            "missing": sum(1 for e in expected if e.get("required") and not any(a["name"] == e["name"] for a in actual)),
        }

        logger.info("Tool eval: %d expected, %d actual, correctness=%.2f",
                     len(expected), len(actual), results["tool_call_correctness"]["score"])
        return results

    def _evaluate_correctness(self, expected: list[dict], actual: list[dict]) -> dict:
        """Were the correct tools called with correct arguments?"""
        if not expected:
            return {"score": 1.0 if not actual else 0.5, "reasoning": "No tools expected" if not actual else f"{len(actual)} unexpected tool calls"}

        matched = 0
        details = []
        for exp in expected:
            found = [a for a in actual if a["name"] == exp["name"]]
            if found:
                matched += 1
                details.append(f"{exp['name']}: called")
            elif exp.get("required"):
                details.append(f"{exp['name']}: MISSING (required)")
            else:
                details.append(f"{exp['name']}: not called (optional)")

        score = matched / len(expected) if expected else 1.0
        return {
            "score": round(score, 4),
            "reasoning": "; ".join(details),
        }

    def _evaluate_ordering(self, expected: list[dict], actual: list[dict]) -> dict:
        """Were tools called in the expected sequence?"""
        if len(expected) <= 1 or len(actual) <= 1:
            return {"score": 1.0, "reasoning": "Single or no tools — ordering not applicable"}

        # Check if actual order matches expected order (by name)
        expected_names = [e["name"] for e in expected if any(a["name"] == e["name"] for a in actual)]
        actual_names = [a["name"] for a in actual if any(e["name"] == a["name"] for e in expected)]

        if not expected_names:
            return {"score": 1.0, "reasoning": "No matching tools to compare order"}

        # Count in-order pairs
        in_order = 0
        total_pairs = 0
        for i, name in enumerate(expected_names):
            if name in actual_names:
                expected_pos = expected_names.index(name)
                actual_pos = actual_names.index(name)
                if i > 0:
                    total_pairs += 1
                    if actual_pos >= actual_names.index(expected_names[i - 1]) if expected_names[i - 1] in actual_names else True:
                        in_order += 1

        score = in_order / total_pairs if total_pairs > 0 else 1.0
        return {
            "score": round(score, 4),
            "reasoning": f"{in_order}/{total_pairs} tool pairs in correct order" if total_pairs > 0 else "Order check not applicable",
        }

    def _evaluate_timing(self, actual: list[dict], transcript: list[Any]) -> dict:
        """Were tools called at the right point in conversation?"""
        if not actual:
            return {"score": 1.0, "reasoning": "No tool calls to evaluate timing"}

        total_turns = len(transcript) if transcript else 1
        early_calls = 0
        details = []

        for tc in actual:
            turn_idx = tc.get("turn_index", 0)
            # Tool called in first 20% of conversation might be premature
            if turn_idx < total_turns * 0.2 and total_turns > 3:
                early_calls += 1
                details.append(f"{tc['name']} at turn {turn_idx} (early)")
            else:
                details.append(f"{tc['name']} at turn {turn_idx}")

        score = max(0, 1.0 - (early_calls / len(actual)) * 0.5) if actual else 1.0
        return {
            "score": round(score, 4),
            "reasoning": "; ".join(details) if details else "No timing issues",
        }

    def _evaluate_output_handling(self, actual: list[dict], transcript: list[Any]) -> dict:
        """Did the agent correctly use tool output in responses?"""
        if not actual:
            return {"score": 1.0, "reasoning": "No tool calls to evaluate output handling"}

        tools_with_output = [tc for tc in actual if tc.get("output")]
        if not tools_with_output:
            return {"score": 0.5, "reasoning": "Tool calls had no output to handle"}

        # Check validation status
        passed = sum(1 for tc in actual if tc.get("validation_status") == "pass")
        failed = sum(1 for tc in actual if tc.get("validation_status") == "fail")
        total = len(actual)

        score = passed / total if total > 0 else 0.5
        return {
            "score": round(score, 4),
            "reasoning": f"{passed}/{total} tool calls passed validation" + (f", {failed} failed" if failed else ""),
        }

    @staticmethod
    def _get_expected_tools(structured_spec: dict) -> list[dict]:
        if not isinstance(structured_spec, dict):
            return []
        tools = structured_spec.get("expected_tool_calls", [])
        return [t for t in tools if isinstance(t, dict)]

    @staticmethod
    def _build_actual_tools(tool_calls: list[Any]) -> list[dict]:
        results = []
        for tc in tool_calls:
            if isinstance(tc, dict):
                results.append(tc)
            else:
                status = getattr(tc, "validation_status", "missing")
                if hasattr(status, "value"):
                    status = status.value
                results.append({
                    "name": getattr(tc, "tool_name", ""),
                    "turn_index": getattr(tc, "turn_index", 0),
                    "arguments": getattr(tc, "arguments", {}),
                    "output": getattr(tc, "output", None),
                    "duration_ms": getattr(tc, "duration_ms", None),
                    "validation_status": status,
                })
        return results
