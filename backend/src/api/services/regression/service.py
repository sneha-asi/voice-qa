"""Regression & Drift Detection Service.

Populates TestRunSession.baseline_run_id and drift_summary.

Endpoints:
  POST /regression/run   — run regression comparison
  GET  /regression/runs/{id}/diff — get drift summary
"""
import logging
import statistics
from typing import Any

from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import (
    BatchRun,
    ConversationTurn,
    EvaluationResult,
    TestRunSession,
    RunStatus,
    TurnRole,
)

logger = logging.getLogger(__name__)

# Drift thresholds — |delta| below this is considered stable (within noise)
_STABILITY_THRESHOLD = 0.02
# latency drift below this many ms is noise.
_LATENCY_STABILITY_MS = 50
# Run statuses that count as "reached a terminal/evaluated state".
_COMPLETED_STATUSES = (
    RunStatus.completed,
    RunStatus.evaluated,
    RunStatus.queued_for_review,
    RunStatus.reviewed,
)


class RegressionService:
    """Compares evaluation scores between a current run and a baseline run."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def run_regression(
        self,
        current_run_id: str,
        baseline_run_id: str | None = None,
    ) -> dict:
        """Execute a regression comparison between current and baseline run.

        If baseline_run_id is None, auto-selects the most recent completed run
        for the same test case as the baseline.

        Returns the drift analysis dict.
        """
        # Load current run + its evaluation
        current_session = await self._load_session(current_run_id)
        current_eval = await self._load_evaluation(current_run_id)

        if current_eval is None:
            raise ValueError(f"No evaluation found for run {current_run_id}")

        # Auto-select baseline if not provided
        if baseline_run_id is None:
            baseline_run_id = await self._find_latest_baseline(
                test_case_id=current_session.test_case_id,
                exclude_run_id=current_run_id,
            )

        if baseline_run_id is None:
            raise ValueError("No baseline run found for comparison")

        # Load baseline evaluation
        baseline_eval = await self._load_evaluation(baseline_run_id)
        if baseline_eval is None:
            raise ValueError(f"No evaluation found for baseline run {baseline_run_id}")

        # flatten core + voice + deepeval scores into one comparison set,
        # and gather run-level stats (latency, completion, turns) for both runs.
        current_stats = await self._compute_run_stats(current_run_id)
        baseline_stats = await self._compute_run_stats(baseline_run_id)

        # Compute drift
        drift = _compute_drift(
            current_metrics=_flatten_scored_metrics(current_eval),
            baseline_metrics=_flatten_scored_metrics(baseline_eval),
            current_confidence=current_eval.confidence_score,
            baseline_confidence=baseline_eval.confidence_score,
            current_stats=current_stats,
            baseline_stats=baseline_stats,
        )

        # Persist on the current session
        current_session.baseline_run_id = baseline_run_id
        current_session.drift_summary = drift
        await self._db.flush()

        logger.info(
            "Regression complete: current=%s baseline=%s status=%s",
            current_run_id, baseline_run_id, drift["n_plus_1_status"],
        )

        n_plus_1 = _build_n_plus_1(drift["metrics"])

        return {
            "regression_run_id": current_run_id,
            "baseline_run_id": baseline_run_id,
            "drift_summary": drift,
            "n_plus_1_status": n_plus_1,
        }

    async def get_diff(self, run_id: str) -> dict:
        """Get the regression diff for a run that has already been compared."""
        session = await self._load_session(run_id)

        if session.drift_summary is None:
            raise ValueError(f"No regression analysis found for run {run_id}")

        metrics = session.drift_summary.get("metrics", [])
        n_plus_1 = _build_n_plus_1(metrics)

        # Build human-readable drift summary string
        regressions = [m for m in metrics if m.get("status") == "regression"]
        if regressions:
            drift_str = "; ".join(f"{m['metric']} dropped by {abs(m['delta']):.2f} vs baseline" for m in regressions)
        else:
            drift_str = "No regressions detected"

        return {
            "drift_summary": drift_str,
            "changed_metrics": metrics,
            "n_plus_1_status": n_plus_1,
            "run_stats_drift": session.drift_summary.get("run_stats_drift", []),
        }

    # ── suite-level (batch vs batch) regression ─────────

    async def run_suite_regression(
        self,
        current_batch_id: str,
        baseline_batch_id: str | None = None,
    ) -> dict:
        """Compare all runs in a current batch against a baseline batch.

        Groups runs by test case (one run per test case per batch), computes the
        same per-metric + run-stats drift used for single runs, and rolls the
        per-test-case verdicts into an aggregate suite summary.

        If baseline_batch_id is None, auto-selects the most recent earlier batch
        for the same agent. Raises ValueError if the current batch is missing or
        no baseline can be found.
        """
        current_batch = await self._load_batch(current_batch_id)

        if baseline_batch_id is None:
            baseline_batch_id = await self._find_latest_baseline_batch(
                agent_id=current_batch.agent_id,
                exclude_batch_id=current_batch_id,
            )
        if baseline_batch_id is None:
            raise ValueError("No baseline batch found for comparison")

        # Ensure the baseline batch exists too.
        await self._load_batch(baseline_batch_id)

        current_runs = await self._batch_runs_by_test_case(current_batch_id)
        baseline_runs = await self._batch_runs_by_test_case(baseline_batch_id)

        per_test_case: list[dict] = []
        confidence_deltas: list[float] = []
        regressed = improved = stable = 0

        for tc_id, cur_run in current_runs.items():
            base_run = baseline_runs.get(tc_id)
            if base_run is None:
                continue  # test case not present in baseline batch — nothing to compare

            cur_eval = await self._load_evaluation(cur_run.id)
            base_eval = await self._load_evaluation(base_run.id)
            if cur_eval is None or base_eval is None:
                continue  # one side never evaluated — skip rather than fabricate drift

            cur_stats = await self._compute_run_stats(cur_run.id)
            base_stats = await self._compute_run_stats(base_run.id)

            drift = _compute_drift(
                current_metrics=_flatten_scored_metrics(cur_eval),
                baseline_metrics=_flatten_scored_metrics(base_eval),
                current_confidence=cur_eval.confidence_score,
                baseline_confidence=base_eval.confidence_score,
                current_stats=cur_stats,
                baseline_stats=base_stats,
            )

            status = drift["n_plus_1_status"]
            if status == "regression":
                regressed += 1
            elif status == "improvement":
                improved += 1
            else:
                stable += 1
            confidence_deltas.append(drift["overall_confidence_delta"])

            per_test_case.append({
                "test_case_id": tc_id,
                "current_run_id": cur_run.id,
                "baseline_run_id": base_run.id,
                "status": status,
                "confidence_delta": drift["overall_confidence_delta"],
                "current_confidence": drift["current_confidence"],
                "baseline_confidence": drift["baseline_confidence"],
                "metrics": drift["metrics"],
                "run_stats_drift": drift.get("run_stats_drift", []),
            })

        total = len(per_test_case)
        avg_conf_delta = round(statistics.mean(confidence_deltas), 4) if confidence_deltas else 0.0
        if regressed:
            aggregate_status = "regression"
        elif improved:
            aggregate_status = "improvement"
        else:
            aggregate_status = "pass"

        logger.info(
            "Suite regression: current_batch=%s baseline_batch=%s compared=%d status=%s",
            current_batch_id, baseline_batch_id, total, aggregate_status,
        )

        return {
            "current_batch_id": current_batch_id,
            "baseline_batch_id": baseline_batch_id,
            "per_test_case": per_test_case,
            "aggregate": {
                "total_test_cases": total,
                "regressed": regressed,
                "improved": improved,
                "stable": stable,
                "avg_confidence_delta": avg_conf_delta,
                "aggregate_status": aggregate_status,
            },
        }

    # ── Helpers ────────────────────────────────────────────────

    async def _compute_run_stats(self, session_id: str) -> dict:
        """run-level stats from ConversationTurn records.

        Returns avg/p95 agent-response latency (ms), a binary completion_rate
        (1.0 if the run reached a terminal/evaluated state, else 0.0), and the
        total turn count.
        """
        session = await self._load_session(session_id)
        result = await self._db.execute(
            select(ConversationTurn).where(ConversationTurn.session_id == session_id)
        )
        turns = list(result.scalars().all())

        agent_latencies = [
            t.latency_ms for t in turns
            if t.role == TurnRole.agent and t.latency_ms and t.latency_ms > 0
        ]
        if agent_latencies:
            avg_latency = float(statistics.mean(agent_latencies))
            sorted_lat = sorted(agent_latencies)
            p95 = float(sorted_lat[min(int(len(sorted_lat) * 0.95), len(sorted_lat) - 1)])
        else:
            avg_latency = 0.0
            p95 = 0.0

        return {
            "avg_latency_ms": round(avg_latency, 2),
            "p95_latency_ms": p95,
            "completion_rate": 1.0 if session.status in _COMPLETED_STATUSES else 0.0,
            "total_turns": float(len(turns)),
        }

    async def _load_session(self, session_id: str) -> TestRunSession:
        result = await self._db.execute(
            select(TestRunSession).where(TestRunSession.id == session_id)
        )
        session = result.scalar_one_or_none()
        if session is None:
            raise ValueError(f"TestRunSession not found: {session_id}")
        return session

    async def _load_evaluation(self, session_id: str) -> EvaluationResult | None:
        result = await self._db.execute(
            select(EvaluationResult).where(EvaluationResult.session_id == session_id)
        )
        return result.scalar_one_or_none()

    async def _load_batch(self, batch_id: str) -> BatchRun:
        result = await self._db.execute(
            select(BatchRun).where(BatchRun.id == batch_id)
        )
        batch = result.scalar_one_or_none()
        if batch is None:
            raise ValueError(f"BatchRun not found: {batch_id}")
        return batch

    async def _find_latest_baseline_batch(
        self, agent_id: str | None, exclude_batch_id: str
    ) -> str | None:
        """Most recent earlier batch for the same agent (excluding the current one)."""
        result = await self._db.execute(
            select(BatchRun.id)
            .where(
                BatchRun.agent_id == agent_id,
                BatchRun.id != exclude_batch_id,
            )
            .order_by(desc(BatchRun.created_at))
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def _batch_runs_by_test_case(self, batch_id: str) -> dict[str, TestRunSession]:
        """Map test_case_id → its run in this batch (one run per test case per batch)."""
        result = await self._db.execute(
            select(TestRunSession).where(TestRunSession.batch_run_id == batch_id)
        )
        runs = result.scalars().all()
        return {run.test_case_id: run for run in runs}

    async def _find_latest_baseline(
        self, test_case_id: str, exclude_run_id: str
    ) -> str | None:
        """Find the most recent completed run for the same test case (excluding current)."""
        result = await self._db.execute(
            select(TestRunSession.id)
            .join(EvaluationResult, EvaluationResult.session_id == TestRunSession.id)
            .where(
                TestRunSession.test_case_id == test_case_id,
                TestRunSession.id != exclude_run_id,
                TestRunSession.status.in_([
                    RunStatus.completed,
                    RunStatus.evaluated,
                    RunStatus.queued_for_review,
                    RunStatus.reviewed,
                ]),
            )
            .order_by(desc(TestRunSession.completed_at))
            .limit(1)
        )
        row = result.scalar_one_or_none()
        return row


def _flatten_scored_metrics(eval_result: EvaluationResult) -> list[dict]:
    """unify all 0..1 scored metrics into one list tagged by source.

    Pulls the 7 core metrics from ``metric_results`` plus any scored entries
    from ``voice_metrics`` and ``deepeval_results``. Diagnostic-only fields with
    no numeric ``score`` (e.g. voice ``call_control`` counts) are skipped.
    """
    flat: list[dict] = []

    for m in (eval_result.metric_results or []):
        if isinstance(m, dict) and "name" in m and "score" in m:
            flat.append({
                "name": m["name"],
                "score": m["score"],
                "source": m.get("source", "core"),
            })

    for attr, source in (("voice_metrics", "voice"), ("deepeval_results", "deepeval")):
        block = getattr(eval_result, attr, None)
        if not isinstance(block, dict):
            continue
        for name, val in block.items():
            score = None
            if isinstance(val, dict) and isinstance(val.get("score"), (int, float)):
                score = val["score"]
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                score = val
            if score is not None:
                flat.append({"name": name, "score": float(score), "source": source})

    return flat


def _stat_status(delta: float, *, lower_is_better: bool, threshold: float) -> str:
    """Direction-aware drift status for run-level stats."""
    if abs(delta) < threshold:
        return "stable"
    if lower_is_better:
        return "regression" if delta > 0 else "improvement"
    return "improvement" if delta > 0 else "regression"


def _compute_run_stats_drift(current_stats: dict, baseline_stats: dict) -> list[dict]:
    """build direction-aware drift for latency/completion/turns."""
    specs = [
        ("avg_latency_ms", "ms", True, _LATENCY_STABILITY_MS),
        ("p95_latency_ms", "ms", True, _LATENCY_STABILITY_MS),
        ("completion_rate", "ratio", False, 0.01),
        ("total_turns", "turns", False, 1.0),
    ]
    out: list[dict] = []
    for name, unit, lower_is_better, threshold in specs:
        cur = float(current_stats.get(name, 0.0))
        base = float(baseline_stats.get(name, 0.0))
        delta = round(cur - base, 4)
        # total_turns is informational — never a pass/fail signal.
        if name == "total_turns":
            status = "stable" if abs(delta) < threshold else "changed"
        else:
            status = _stat_status(delta, lower_is_better=lower_is_better, threshold=threshold)
        out.append({
            "metric": name,
            "current": round(cur, 4),
            "baseline": round(base, 4),
            "delta": delta,
            "status": status,
            "unit": unit,
            "lower_is_better": lower_is_better,
            "source": "run_stats",
        })
    return out


def _compute_drift(
    current_metrics: list[dict],
    baseline_metrics: list[dict],
    current_confidence: float,
    baseline_confidence: float,
    current_stats: dict | None = None,
    baseline_stats: dict | None = None,
) -> dict:
    """Compare per-metric scores between current and baseline runs.

    Returns drift analysis with per-metric deltas and overall status. When
    run-level stats are supplied, latency/completion/turns drift is
    included too.
    """
    # Index baseline metrics by name
    baseline_by_name = {m["name"]: m["score"] for m in baseline_metrics if isinstance(m, dict)}

    metrics_drift = []
    has_regression = False
    has_improvement = False

    for m in current_metrics:
        if not isinstance(m, dict):
            continue
        name = m["name"]
        current_score = m["score"]
        baseline_score = baseline_by_name.get(name)

        if baseline_score is None:
            continue

        delta = round(current_score - baseline_score, 4)

        if delta <= -_STABILITY_THRESHOLD:
            status = "regression"
            has_regression = True
        elif delta >= _STABILITY_THRESHOLD:
            status = "improvement"
            has_improvement = True
        else:
            status = "stable"

        metrics_drift.append({
            "metric": name,
            "current": round(current_score, 4),
            "baseline": round(baseline_score, 4),
            "delta": delta,
            "status": status,
            "source": m.get("source", "core"),
        })

    # Overall status
    if has_regression:
        n_plus_1_status = "regression"
    elif has_improvement:
        n_plus_1_status = "improvement"
    else:
        n_plus_1_status = "pass"

    confidence_delta = round(current_confidence - baseline_confidence, 4)

    drift: dict[str, Any] = {
        "metrics": metrics_drift,
        "overall_confidence_delta": confidence_delta,
        "current_confidence": round(current_confidence, 4),
        "baseline_confidence": round(baseline_confidence, 4),
        "n_plus_1_status": n_plus_1_status,
    }

    # run-level latency/completion/turns drift.
    if current_stats is not None and baseline_stats is not None:
        run_stats_drift = _compute_run_stats_drift(current_stats, baseline_stats)
        drift["run_stats_drift"] = run_stats_drift
        by_metric = {d["metric"]: d["delta"] for d in run_stats_drift}
        drift["avg_latency_drift"] = by_metric.get("avg_latency_ms", 0.0)
        drift["p95_latency_drift"] = by_metric.get("p95_latency_ms", 0.0)
        drift["completion_rate_drift"] = by_metric.get("completion_rate", 0.0)
    else:
        drift["run_stats_drift"] = []

    return drift


def _build_n_plus_1(metrics: list[dict]) -> dict:
    """Build structured n_plus_1_status."""
    total = len(metrics)
    regressed = sum(1 for m in metrics if m.get("status") == "regression")
    new_failures = sum(1 for m in metrics if m.get("status") == "regression" and m.get("baseline", 0) >= 0.50 and m.get("current", 0) < 0.50)
    passed = total - regressed
    return {
        "total_cases": total,
        "passed": passed,
        "regressed": regressed,
        "new_failures": new_failures,
    }
