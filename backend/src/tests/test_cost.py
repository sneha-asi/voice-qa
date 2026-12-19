"""tests for LLM cost estimation + per-run cost aggregation.

Covers:
  * estimate_cost_usd() — per-model price math, cache discounts, unknown-model
    fallback, zero-token short-circuit.
  * CostAccumulator + the contextvars-based per-run tracker — start, record,
    aggregate, per-model breakdown, isolation between runs, and the no-op
    behaviour when tracking was never started.

No real LLM calls and no secrets — everything is pure arithmetic.
"""
from __future__ import annotations

import asyncio

from api.llm import cost as cost_mod
from api.llm.cost import (
    CostAccumulator,
    current_cost_summary,
    estimate_cost_usd,
    record_usage,
    start_cost_tracking,
)


class _Resp:
    """Minimal duck-typed stand-in for LLMResponse (record_usage reads attrs)."""

    def __init__(
        self,
        *,
        model="claude-sonnet-4-6",
        input_tokens=0,
        output_tokens=0,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
        estimated_cost_usd=0.0,
    ):
        self.model = model
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_creation_input_tokens = cache_creation_input_tokens
        self.cache_read_input_tokens = cache_read_input_tokens
        self.cached_tokens = cache_read_input_tokens
        self.estimated_cost_usd = estimated_cost_usd


class TestEstimateCost:
    def test_zero_tokens_is_zero(self):
        assert estimate_cost_usd(model="claude-sonnet-4-6", input_tokens=0, output_tokens=0) == 0.0

    def test_sonnet_input_output_math(self):
        # 1M input @ $3 + 1M output @ $15 = $18 exactly.
        cost = estimate_cost_usd(
            model="claude-sonnet-4-6",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
        )
        assert cost == 18.0

    def test_cache_read_is_cheaper_than_fresh_input(self):
        fresh = estimate_cost_usd(model="claude-sonnet-4-6", input_tokens=1_000_000)
        cached = estimate_cost_usd(
            model="claude-sonnet-4-6",
            input_tokens=0,
            cache_read_input_tokens=1_000_000,
        )
        assert cached < fresh
        assert cached > 0.0

    def test_cache_creation_costs_a_premium(self):
        fresh = estimate_cost_usd(model="claude-sonnet-4-6", input_tokens=1_000_000)
        created = estimate_cost_usd(
            model="claude-sonnet-4-6",
            input_tokens=0,
            cache_creation_input_tokens=1_000_000,
        )
        assert created > fresh  # writing the cache is pricier than plain input

    def test_haiku_cheaper_than_sonnet(self):
        sonnet = estimate_cost_usd(model="claude-sonnet-4-6", input_tokens=1_000_000, output_tokens=1_000_000)
        haiku = estimate_cost_usd(model="claude-haiku-4-5-20251001", input_tokens=1_000_000, output_tokens=1_000_000)
        assert haiku < sonnet

    def test_model_matched_by_family_prefix(self):
        # A dated/versioned id still resolves to the sonnet family price.
        versioned = estimate_cost_usd(model="claude-sonnet-4-6-20260101", input_tokens=1_000_000)
        plain = estimate_cost_usd(model="claude-sonnet-4-6", input_tokens=1_000_000)
        assert versioned == plain

    def test_unknown_model_uses_default_and_is_nonzero(self):
        cost = estimate_cost_usd(model="some-future-model-x", input_tokens=1_000_000)
        assert cost > 0.0

    def test_gpt4o_supported(self):
        cost = estimate_cost_usd(model="gpt-4o", input_tokens=1_000_000, output_tokens=1_000_000)
        assert cost > 0.0


class TestCostAccumulator:
    def test_add_sums_tokens_and_cost(self):
        acc = CostAccumulator()
        acc.add(_Resp(model="claude-sonnet-4-6", input_tokens=100, output_tokens=50, estimated_cost_usd=0.01))
        acc.add(_Resp(model="claude-sonnet-4-6", input_tokens=200, output_tokens=10, estimated_cost_usd=0.02))
        s = acc.summary()
        assert s["calls"] == 2
        assert s["input_tokens"] == 300
        assert s["output_tokens"] == 60
        assert s["total_tokens"] == 360
        assert round(s["estimated_cost_usd"], 6) == 0.03

    def test_per_model_breakdown(self):
        acc = CostAccumulator()
        acc.add(_Resp(model="claude-haiku-4-5-20251001", input_tokens=10, output_tokens=5, estimated_cost_usd=0.001))
        acc.add(_Resp(model="claude-sonnet-4-6", input_tokens=20, output_tokens=8, estimated_cost_usd=0.004))
        s = acc.summary()
        assert set(s["by_model"]) == {"claude-haiku-4-5-20251001", "claude-sonnet-4-6"}
        assert s["by_model"]["claude-sonnet-4-6"]["input_tokens"] == 20
        assert s["by_model"]["claude-haiku-4-5-20251001"]["calls"] == 1

    def test_cached_tokens_tracked(self):
        acc = CostAccumulator()
        acc.add(_Resp(input_tokens=5, cache_read_input_tokens=95, estimated_cost_usd=0.0))
        assert acc.summary()["cached_tokens"] == 95


class TestRunTracker:
    def test_no_tracking_started_is_noop(self):
        # No start_cost_tracking() in this context → record/summary are safe no-ops.
        record_usage(_Resp(input_tokens=10, output_tokens=10, estimated_cost_usd=0.01))
        assert current_cost_summary() is None

    async def test_records_within_run_context(self):
        async def run():
            start_cost_tracking()
            # Simulate two LLM calls happening deeper in the call stack.
            await self._fake_llm_call(0.01)
            await self._fake_llm_call(0.02)
            return current_cost_summary()

        summary = await run()
        assert summary is not None
        assert summary["calls"] == 2
        assert round(summary["estimated_cost_usd"], 6) == 0.03

    async def test_runs_are_isolated(self):
        # Two concurrent runs must not pool each other's costs.
        async def run(cost_each, n):
            start_cost_tracking()
            for _ in range(n):
                await self._fake_llm_call(cost_each)
            return current_cost_summary()

        a, b = await asyncio.gather(run(0.01, 3), run(0.05, 2))
        assert a["calls"] == 3
        assert round(a["estimated_cost_usd"], 6) == 0.03
        assert b["calls"] == 2
        assert round(b["estimated_cost_usd"], 6) == 0.10

    async def test_child_task_costs_roll_up_to_parent(self):
        # Costs recorded inside a child task created after start_cost_tracking()
        # still aggregate into the parent run's accumulator (shared mutable obj).
        async def run():
            start_cost_tracking()
            await self._fake_llm_call(0.01)
            child = asyncio.create_task(self._fake_llm_call(0.04))
            await child
            return current_cost_summary()

        summary = await run()
        assert summary["calls"] == 2
        assert round(summary["estimated_cost_usd"], 6) == 0.05

    @staticmethod
    async def _fake_llm_call(cost):
        await asyncio.sleep(0)
        record_usage(_Resp(input_tokens=10, output_tokens=10, estimated_cost_usd=cost))
