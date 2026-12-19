"""Pydantic schemas for regression/drift detection endpoints."""
from pydantic import BaseModel


class RunRegressionRequest(BaseModel):
    run_id: str
    baseline_run_id: str | None = None


class MetricDelta(BaseModel):
    metric: str
    current: float
    baseline: float
    delta: float
    status: str  # "regression" | "improvement" | "stable"
    # which evaluator the metric came from (core/voice/deepeval/...),
    # so the frontend can group drift by evaluator.
    source: str = "core"


class RunStatDelta(BaseModel):
    """run-level (non-0..1) drift: latency, completion, turns."""

    metric: str           # avg_latency_ms | p95_latency_ms | completion_rate | total_turns
    current: float
    baseline: float
    delta: float
    status: str           # "regression" | "improvement" | "stable" | "changed"
    unit: str = ""
    lower_is_better: bool = False
    source: str = "run_stats"


class NPlus1Status(BaseModel):
    total_cases: int
    passed: int
    regressed: int
    new_failures: int


class RegressionRunResponse(BaseModel):
    regression_run_id: str
    baseline_run_id: str | None
    drift_summary: dict | None
    n_plus_1_status: NPlus1Status


class RegressionDiffResponse(BaseModel):
    drift_summary: str | None  # Human-readable string
    changed_metrics: list[MetricDelta]
    n_plus_1_status: NPlus1Status
    # voice/latency/completion drift alongside the core metrics.
    run_stats_drift: list[RunStatDelta] = []


# ── suite-level (batch vs batch) regression ────────────────────────


class TestCaseDrift(BaseModel):
    """Drift for one test case: its run in the current batch vs the baseline batch."""

    test_case_id: str
    current_run_id: str
    baseline_run_id: str
    status: str  # "regression" | "improvement" | "pass"
    confidence_delta: float
    current_confidence: float
    baseline_confidence: float
    metrics: list[MetricDelta] = []
    run_stats_drift: list[RunStatDelta] = []


class SuiteAggregate(BaseModel):
    """Roll-up across every test case compared in the suite."""

    total_test_cases: int
    regressed: int
    improved: int
    stable: int
    avg_confidence_delta: float
    aggregate_status: str  # "regression" | "improvement" | "pass"


class SuiteRegressionResponse(BaseModel):
    """GET /regression/batch/{batch_run_id}/diff — per-test-case + aggregate drift."""

    current_batch_id: str
    baseline_batch_id: str
    per_test_case: list[TestCaseDrift] = []
    aggregate: SuiteAggregate
