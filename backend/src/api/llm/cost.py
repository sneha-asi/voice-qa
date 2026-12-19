"""LLM cost estimation + per-run cost aggregation.

Two responsibilities, kept in one small module:

1. ``estimate_cost_usd(...)`` — turn a single call's token counts into an
   estimated USD cost using a tiny, easily-updated price table.

2. A ``contextvars``-based per-run accumulator so every LLM call made during a
   simulation run (persona turns + all evaluator calls) rolls up into one
   ``cost_summary`` — without threading an accumulator object through every
   service constructor.

Why contextvars: a simulation runs inside a single ``asyncio`` task
(``ConversationRunnerService._execute_run``). ``start_cost_tracking()`` stores a
mutable accumulator in that task's context; every awaited call below it — and
any child task spawned from it — sees the *same* accumulator object, so
``record_usage()`` (called from ``LLMInterface.generate()``) aggregates
correctly. Concurrent runs each get their own accumulator, so their costs never
pool together.

Model prices are illustrative inputs for cost estimation.
"""
from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Price table — USD per 1,000,000 tokens, as (input, output, cache_write,
# cache_read). Keyed by model-family prefix; a versioned id like
# "claude-sonnet-4-6-20260101" matches the "claude-sonnet" prefix.
#
#   - Anthropic bills cache *writes* at a premium over input and cache *reads*
#     at a deep discount; input_tokens already EXCLUDE cached/created tokens.
#   - OpenAI has no separate cache-write charge (cache_write irrelevant — our
#     provider never reports created-cache tokens for OpenAI) and bills cached
#     input at ~50%.
# ---------------------------------------------------------------------------
_PRICE_PER_1M: dict[str, tuple[float, float, float, float]] = {
    # model-family prefix : (input, output, cache_write, cache_read)
    "claude-opus":   (15.0, 75.0, 18.75, 1.50),
    "claude-sonnet": (3.0, 15.0, 3.75, 0.30),
    "claude-haiku":  (1.0, 5.0, 1.25, 0.10),
    "gpt-4o-mini":   (0.15, 0.60, 0.15, 0.075),
    "gpt-4o":        (2.5, 10.0, 2.5, 1.25),
    "gpt-4.1-mini":  (0.40, 1.60, 0.40, 0.10),
    "gpt-4.1":       (2.0, 8.0, 2.0, 0.50),
}

# Conservative default for unrecognised models — Sonnet-class so we never
# *under*-report cost for an unknown premium model.
_DEFAULT_PRICE: tuple[float, float, float, float] = (3.0, 15.0, 3.75, 0.30)

_PER_MILLION = 1_000_000.0


def _price_for(model: str) -> tuple[float, float, float, float]:
    """Resolve a model id to its price tuple via longest-prefix match."""
    name = (model or "").lower()
    # Longest key first so "gpt-4o-mini" wins over "gpt-4o".
    for prefix in sorted(_PRICE_PER_1M, key=len, reverse=True):
        if name.startswith(prefix):
            return _PRICE_PER_1M[prefix]
    return _DEFAULT_PRICE


def estimate_cost_usd(
    *,
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
) -> float:
    """Estimate the USD cost of a single LLM call from its token counts.

    ``input_tokens`` are the fresh (non-cached) input tokens. Cache-created and
    cache-read tokens are billed at their own rates and passed separately.
    """
    in_price, out_price, cache_write_price, cache_read_price = _price_for(model)
    cost = (
        input_tokens * in_price
        + output_tokens * out_price
        + cache_creation_input_tokens * cache_write_price
        + cache_read_input_tokens * cache_read_price
    ) / _PER_MILLION
    return round(cost, 8)


# ---------------------------------------------------------------------------
# Per-run accumulation
# ---------------------------------------------------------------------------

@dataclass
class CostAccumulator:
    """Running totals for all LLM calls in a single test run."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cached_tokens: int = 0
    estimated_cost_usd: float = 0.0
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add(self, response: Any) -> None:
        """Fold one LLMResponse-like object into the totals."""
        in_tok = int(getattr(response, "input_tokens", 0) or 0)
        out_tok = int(getattr(response, "output_tokens", 0) or 0)
        cc_tok = int(getattr(response, "cache_creation_input_tokens", 0) or 0)
        cr_tok = int(getattr(response, "cache_read_input_tokens", 0) or 0)
        cost = float(getattr(response, "estimated_cost_usd", 0.0) or 0.0)
        model = getattr(response, "model", "") or "unknown"

        self.calls += 1
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.cache_creation_input_tokens += cc_tok
        self.cache_read_input_tokens += cr_tok
        self.cached_tokens += cr_tok
        self.estimated_cost_usd += cost

        bucket = self.by_model.setdefault(
            model,
            {"calls": 0, "input_tokens": 0, "output_tokens": 0,
             "cached_tokens": 0, "estimated_cost_usd": 0.0},
        )
        bucket["calls"] += 1
        bucket["input_tokens"] += in_tok
        bucket["output_tokens"] += out_tok
        bucket["cached_tokens"] += cr_tok
        bucket["estimated_cost_usd"] = round(bucket["estimated_cost_usd"] + cost, 6)

    def summary(self) -> dict[str, Any]:
        """A JSON-serialisable snapshot for storage / API / Langfuse."""
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cached_tokens": self.cached_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "by_model": self.by_model,
        }


# The per-run accumulator. Default None → "no run in progress, don't track".
_run_cost: contextvars.ContextVar[CostAccumulator | None] = contextvars.ContextVar(
    "voice_qa_run_cost", default=None
)


def start_cost_tracking() -> CostAccumulator:
    """Begin a fresh per-run accumulator in the current async context.

    Call this once at the start of a run (inside its asyncio task). Returns the
    accumulator so the caller can also read it directly if convenient.
    """
    acc = CostAccumulator()
    _run_cost.set(acc)
    return acc


def record_usage(response: Any) -> None:
    """Record one LLM call's usage into the active run accumulator (if any).

    Safe no-op when no run tracking is active (e.g. ad-hoc LLM calls outside a
    simulation, or unit tests that never started tracking).
    """
    acc = _run_cost.get()
    if acc is not None:
        acc.add(response)


def current_cost_summary() -> dict[str, Any] | None:
    """Return the active run's cost summary, or None if tracking isn't active."""
    acc = _run_cost.get()
    return acc.summary() if acc is not None else None


def reset_cost_tracking() -> None:
    """Clear any active accumulator from the current context (mainly for tests)."""
    _run_cost.set(None)
