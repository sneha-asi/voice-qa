"""Structured LLM output validation for the LLM-as-judge evaluators."""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator, model_validator

from api.llm.interfaces import LLMInterface, LLMMessage, LLMResponse

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```")

_CORRECTION_HINT = (
    "Your previous response could not be parsed: {error}. "
    "Return ONLY a valid JSON array exactly as specified in the system prompt — "
    "no markdown, no code fences, no prose, no trailing commentary."
)

# Object-shaped variant — for evaluators/services whose schema is a single JSON
# object (voice naturalness, flow graph) rather than a metric array.
_CORRECTION_HINT_OBJECT = (
    "Your previous response could not be parsed: {error}. "
    "Return ONLY a valid JSON object exactly as specified in the system prompt — "
    "no markdown, no code fences, no prose, no trailing commentary."
)


class StructuredOutputError(ValueError):
    """Raised when an LLM response cannot be parsed into the expected structure.

    Carries ``raw_content`` (the last attempt's text) so callers can still
    persist it for audit
    be stored on every run, even when parsing ultimately fails.
    """

    def __init__(self, message: str, raw_content: str = "") -> None:
        super().__init__(message)
        self.raw_content = raw_content


class MetricResultModel(BaseModel):
    """One LLM-as-judge metric result.

    ``score`` is clamped to [0.0, 1.0]; ``reasoning``/``evidence`` are coerced to
    strings so a stray ``null`` or number from the model never breaks downstream
    consumers.
    """

    name: str
    score: float = 0.0
    reasoning: str = ""
    evidence: str = ""

    @field_validator("score", mode="before")
    @classmethod
    def _clamp_score(cls, v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, f))

    @field_validator("reasoning", "evidence", mode="before")
    @classmethod
    def _stringify(cls, v: Any) -> str:
        return "" if v is None else str(v)


def _strip_code_fence(content: str) -> str:
    """Return JSON inside a ```json ...``` fence if present, else the trimmed text."""
    match = _CODE_FENCE_RE.search(content)
    return match.group(1).strip() if match else content.strip()


def parse_metric_array(content: str, *, expected_names: list[str], source: str) -> list[dict]:
    """Parse an LLM JSON array into ordered ``MetricResult`` dicts.

    Raises ``StructuredOutputError`` (signalling a retry is worthwhile) when the
    content is not valid JSON, is not a list, or contains none of the expected
    metric names. When SOME expected metrics are present, missing ones are filled
    with zero-score entries — a partial answer is salvageable and not worth a
    retry. Returned list is ordered to match ``expected_names``.
    """
    json_str = _strip_code_fence(content)
    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise StructuredOutputError(f"invalid JSON ({e})", raw_content=content) from e

    if not isinstance(parsed, list):
        raise StructuredOutputError(
            f"expected a JSON array, got {type(parsed).__name__}", raw_content=content
        )

    by_name: dict[str, dict] = {}
    for item in parsed:
        if not isinstance(item, dict):
            continue
        name = item.get("name", "")
        if name in expected_names and name not in by_name:
            model = MetricResultModel.model_validate(item)
            by_name[name] = {**model.model_dump(), "source": source}

    if not by_name:
        raise StructuredOutputError("no recognized metrics in response", raw_content=content)

    result: list[dict] = []
    for name in expected_names:
        if name in by_name:
            result.append(by_name[name])
        else:
            result.append({
                "name": name,
                "score": 0.0,
                "reasoning": "Metric not returned by evaluator",
                "evidence": "",
                "source": source,
            })
    return result


# ── Voice naturalness — single JSON object {score, reasoning} ────────

class VoiceNaturalnessResponse(BaseModel):
    """TTS-naturalness judge result.

    ``score`` clamped to [0.0, 1.0] (defaults to 0.5 — the neutral fallback used
    when the judge cannot decide); ``reasoning`` coerced to a string.
    """

    score: float = 0.5
    reasoning: str = ""

    @field_validator("score", mode="before")
    @classmethod
    def _clamp_score(cls, v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.5
        return max(0.0, min(1.0, f))

    @field_validator("reasoning", mode="before")
    @classmethod
    def _stringify(cls, v: Any) -> str:
        return "" if v is None else str(v)


def _parse_json_object(content: str) -> dict:
    """Parse content (fence-stripped) into a JSON object, else raise (retryable)."""
    json_str = _strip_code_fence(content)
    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise StructuredOutputError(f"invalid JSON ({e})", raw_content=content) from e
    if not isinstance(parsed, dict):
        raise StructuredOutputError(
            f"expected a JSON object, got {type(parsed).__name__}", raw_content=content
        )
    return parsed


def parse_voice_naturalness(content: str) -> dict:
    """Parse the naturalness judge's JSON object into a validated dict.

    Raises ``StructuredOutputError`` on invalid JSON / non-object (signals retry).
    """
    parsed = _parse_json_object(content)
    return VoiceNaturalnessResponse.model_validate(parsed).model_dump()


# ── Spec builder scenarios — JSON array of scenario objects ────────────────

class SpecBuilderResponse(BaseModel):
    """One generated test scenario

    Loose by design: the LLM may omit fields, so all carry safe defaults. ``label``
    falls back to a title-cased ``scenario_type`` when missing.
    """

    scenario_type: str = "happy_path"
    label: str = ""
    intent: str = ""
    expected_flow: list = Field(default_factory=list)
    expected_tool_calls: list = Field(default_factory=list)
    success_criteria: str = ""

    @model_validator(mode="after")
    def _default_label(self) -> "SpecBuilderResponse":
        if not self.label:
            self.label = (self.scenario_type or "Test Scenario").replace("_", " ").title()
        return self


def parse_scenarios(content: str, *, scenario_count: int) -> list[dict]:
    """Parse the spec-builder JSON array into a list of validated scenario dicts.

    Mirrors the previous best-effort recovery (strip fences, then extract the
    outermost ``[...]`` when the model appends prose) but RAISES
    ``StructuredOutputError`` when nothing usable is found — so ``generate_validated``
    can retry before the caller falls back. A single object is wrapped in a list;
    results are capped at ``scenario_count``.
    """
    json_str = _strip_code_fence(content)
    try:
        parsed = json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        array_match = re.search(r"\[[\s\S]*\]", json_str)
        if not array_match:
            raise StructuredOutputError("no JSON array found in response", raw_content=content)
        try:
            parsed = json.loads(array_match.group(0))
        except (json.JSONDecodeError, ValueError) as e2:
            raise StructuredOutputError(
                f"invalid JSON array ({e2})", raw_content=content
            ) from e2

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list) or len(parsed) == 0:
        raise StructuredOutputError(
            "expected a non-empty JSON array of scenarios", raw_content=content
        )

    result: list[dict] = []
    for item in parsed[:scenario_count]:
        if not isinstance(item, dict):
            continue
        result.append(SpecBuilderResponse.model_validate(item).model_dump())

    if not result:
        raise StructuredOutputError("no valid scenario objects in response", raw_content=content)
    return result


# ── Flow graph — single JSON object {nodes, edges} ─────────────────────────

def parse_flow_graph(content: str) -> dict:
    """Parse the flow-analyzer JSON object into a validated FlowGraph dict.

    Raises ``StructuredOutputError`` on invalid JSON or FlowGraph validation
    failure (signals retry). Reuses the canonical ``FlowGraph`` schema as the
    ``FlowAnalyzerResponse`` model (imported locally to avoid any import cycle).
    """
    from api.schemas.understanding import FlowGraph

    parsed = _parse_json_object(content)
    try:
        graph = FlowGraph.model_validate(parsed)
    except Exception as e:  # pydantic ValidationError or shape mismatch
        raise StructuredOutputError(
            f"flow graph validation failed ({e})", raw_content=content
        ) from e
    return graph.model_dump()


async def generate_validated(
    llm: LLMInterface,
    messages: list[LLMMessage],
    parser: Callable[[str], Any],
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    max_attempts: int = 2,
    correction_hint: str = _CORRECTION_HINT,
) -> tuple[Any, LLMResponse]:
    """Generate, validate, and retry once on a parse failure.

    Calls ``llm.generate(messages=..., temperature=..., max_tokens=...)``. If
    ``parser`` raises ``StructuredOutputError``, the bad reply plus a correction
    hint are appended to the conversation and the model is asked again (up to
    ``max_attempts`` total). If every attempt fails, re-raises
    ``StructuredOutputError`` carrying the last raw content.

    ``correction_hint`` is a ``{error}``-format string appended on retry; defaults
    to the JSON-array hint. Object-shaped callers pass ``_CORRECTION_HINT_OBJECT``.

    Returns ``(parsed_value, last_LLMResponse)``.
    """
    conversation = list(messages)
    last_response: LLMResponse | None = None
    last_error: StructuredOutputError | None = None

    for attempt in range(1, max_attempts + 1):
        response = await llm.generate(
            messages=conversation,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        last_response = response
        try:
            return parser(response.content), response
        except StructuredOutputError as e:
            last_error = e
            logger.warning(
                "Structured output parse failed (attempt %d/%d): %s",
                attempt, max_attempts, e,
            )
            if attempt < max_attempts:
                conversation = conversation + [
                    LLMMessage(role="assistant", content=response.content),
                    LLMMessage(role="user", content=correction_hint.format(error=e)),
                ]

    raise StructuredOutputError(
        str(last_error) if last_error else "structured output validation failed",
        raw_content=last_response.content if last_response else "",
    )
