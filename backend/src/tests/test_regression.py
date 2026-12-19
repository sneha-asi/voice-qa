"""Tests for RegressionService and _compute_drift.

Uses in-memory SQLite (aiosqlite), no real MySQL.
"""
import uuid
from datetime import datetime, timezone

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from api.db.models import (
    Base,
    BatchRun,
    BatchRunStatus,
    ConversationTurn,
    EvaluationResult,
    RunStatus,
    TestCaseSpec,
    TestRunSession,
    TurnRole,
    Verdict,
)
from api.services.regression.service import (
    RegressionService,
    _compute_drift,
    _compute_run_stats_drift,
    _flatten_scored_metrics,
    _stat_status,
)


# ---------------------------------------------------------------------------
# Fixtures (same pattern as test_evaluation.py)
# ---------------------------------------------------------------------------

@pytest.fixture
async def engine():
    eng = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    await eng.dispose()


@pytest.fixture
async def db_session(engine):
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session


@pytest.fixture
async def test_case_id(db_session: AsyncSession) -> str:
    tc = TestCaseSpec(
        id=str(uuid.uuid4()),
        raw_requirement="Flight booking regression test",
        structured_spec={
            "intent": "book flight",
            "expected_flow": ["greet", "collect details", "confirm"],
            "expected_tool_calls": [{"name": "search_flights", "required": True}],
            "success_criteria": "Booking confirmed",
        },
    )
    db_session.add(tc)
    await db_session.flush()
    return tc.id


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

_METRIC_NAMES = [
    "flow_adherence",
    "slot_coverage",
    "outcome_completion",
    "intent_recognition",
    "response_relevance",
    "hallucination_score",
    "tone_appropriateness",
]


def _metric_results(score: float) -> list[dict]:
    """All 7 metrics at a uniform score."""
    return [
        {
            "name": name,
            "score": score,
            "reasoning": "test",
            "evidence": "all turns",
            "source": "conversation_evaluator",
        }
        for name in _METRIC_NAMES
    ]


def _mixed_metric_results(high_score: float, low_score: float) -> list[dict]:
    """First 4 metrics high, last 3 low."""
    results = []
    for i, name in enumerate(_METRIC_NAMES):
        score = high_score if i < 4 else low_score
        results.append({"name": name, "score": score, "reasoning": "x", "evidence": "x", "source": "test"})
    return results


async def _create_run_with_eval(
    db: AsyncSession,
    test_case_id: str,
    confidence_score: float,
    status: RunStatus = RunStatus.completed,
    completed_at: datetime | None = None,
    batch_run_id: str | None = None,
) -> tuple[str, str]:
    """Create a TestRunSession + EvaluationResult and return (session_id, eval_id)."""
    session_id = str(uuid.uuid4())
    run = TestRunSession(
        id=session_id,
        test_case_id=test_case_id,
        status=status,
        completed_at=completed_at or datetime.now(timezone.utc),
        batch_run_id=batch_run_id,
    )
    db.add(run)

    eval_id = str(uuid.uuid4())
    ev = EvaluationResult(
        id=eval_id,
        session_id=session_id,
        verdict=Verdict.pass_ if confidence_score >= 0.75 else (Verdict.partial if confidence_score >= 0.50 else Verdict.fail),
        confidence_score=confidence_score,
        metric_results=_metric_results(confidence_score),
        raw_judge_response="{}",
    )
    db.add(ev)
    await db.flush()
    return session_id, eval_id


async def _create_batch(
    db: AsyncSession,
    agent_id: str = "agent-1",
    created_at: datetime | None = None,
    status: BatchRunStatus = BatchRunStatus.completed,
) -> str:
    """Create a BatchRun row and return its id."""
    batch_id = str(uuid.uuid4())
    db.add(
        BatchRun(
            id=batch_id,
            agent_id=agent_id,
            status=status,
            total_runs=0,
            completed_runs=0,
            created_at=created_at or datetime.now(timezone.utc),
        )
    )
    await db.flush()
    return batch_id


async def _create_run_no_eval(
    db: AsyncSession,
    test_case_id: str,
    batch_run_id: str,
    status: RunStatus = RunStatus.failed,
) -> str:
    """Create a TestRunSession with no EvaluationResult (one side never evaluated)."""
    session_id = str(uuid.uuid4())
    db.add(
        TestRunSession(
            id=session_id,
            test_case_id=test_case_id,
            status=status,
            batch_run_id=batch_run_id,
            completed_at=datetime.now(timezone.utc),
        )
    )
    await db.flush()
    return session_id


# ---------------------------------------------------------------------------
# Unit tests for _compute_drift
# ---------------------------------------------------------------------------

class TestComputeDrift:

    def test_detects_regression(self):
        """Metric drop of 0.10 (> _STABILITY_THRESHOLD 0.02) → regression."""
        baseline = _metric_results(0.90)
        current = _metric_results(0.80)

        drift = _compute_drift(current, baseline, 0.80, 0.90)

        assert drift["n_plus_1_status"] == "regression"
        for m in drift["metrics"]:
            assert m["status"] == "regression"
            assert m["delta"] == pytest.approx(-0.10, abs=1e-4)

    def test_detects_improvement(self):
        """Metric gain of 0.12 → improvement."""
        baseline = _metric_results(0.80)
        current = _metric_results(0.92)

        drift = _compute_drift(current, baseline, 0.92, 0.80)

        assert drift["n_plus_1_status"] == "improvement"
        for m in drift["metrics"]:
            assert m["status"] == "improvement"

    def test_stable_within_threshold(self):
        """Delta of 0.01 (< 0.02 threshold) → stable."""
        baseline = _metric_results(0.90)
        current = _metric_results(0.91)

        drift = _compute_drift(current, baseline, 0.91, 0.90)

        assert drift["n_plus_1_status"] == "pass"
        for m in drift["metrics"]:
            assert m["status"] == "stable"

    def test_mixed_metrics(self):
        """Some metrics regress, some improve → n_plus_1_status is regression (regression takes priority)."""
        # baseline: all 0.85
        baseline = _metric_results(0.85)
        # current: first 4 improve to 0.92, last 3 drop to 0.70
        current = _mixed_metric_results(0.92, 0.70)

        drift = _compute_drift(current, baseline, 0.82, 0.85)

        assert drift["n_plus_1_status"] == "regression"
        statuses = {m["metric"]: m["status"] for m in drift["metrics"]}
        # First 4 should be improvements (0.92 - 0.85 = +0.07 > 0.02)
        assert statuses["flow_adherence"] == "improvement"
        # Last 3 should be regressions (0.70 - 0.85 = -0.15 < -0.02)
        assert statuses["tone_appropriateness"] == "regression"

    def test_confidence_delta_computed(self):
        """Overall confidence delta is correctly computed."""
        baseline = _metric_results(0.80)
        current = _metric_results(0.90)

        drift = _compute_drift(current, baseline, 0.90, 0.80)

        assert drift["overall_confidence_delta"] == pytest.approx(0.10, abs=1e-4)
        assert drift["current_confidence"] == pytest.approx(0.90, abs=1e-4)
        assert drift["baseline_confidence"] == pytest.approx(0.80, abs=1e-4)

    def test_unknown_metric_skipped(self):
        """Metrics in current but not in baseline are silently skipped."""
        baseline = [{"name": "flow_adherence", "score": 0.85}]
        current = [
            {"name": "flow_adherence", "score": 0.90},
            {"name": "new_metric_not_in_baseline", "score": 0.70},
        ]

        drift = _compute_drift(current, baseline, 0.90, 0.85)

        names = [m["metric"] for m in drift["metrics"]]
        assert "flow_adherence" in names
        assert "new_metric_not_in_baseline" not in names

    def test_empty_metrics_returns_pass(self):
        """No comparable metrics → n_plus_1_status defaults to pass."""
        drift = _compute_drift([], [], 0.80, 0.80)
        assert drift["n_plus_1_status"] == "pass"
        assert drift["metrics"] == []


# ---------------------------------------------------------------------------
# Integration tests for RegressionService (against in-memory SQLite)
# ---------------------------------------------------------------------------

class TestRegressionService:

    async def test_run_regression_with_explicit_baseline(self, db_session, test_case_id):
        """Providing baseline_run_id → drift_summary persisted on current session."""
        baseline_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.90)
        current_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.75)

        svc = RegressionService(db_session)
        result = await svc.run_regression(current_id, baseline_run_id=baseline_id)

        assert result["regression_run_id"] == current_id
        assert result["baseline_run_id"] == baseline_id
        assert "drift_summary" in result
        assert result["n_plus_1_status"]["regressed"] >= 0

    async def test_run_regression_detects_regression(self, db_session, test_case_id):
        """Confidence drop of 0.10 → regressed > 0."""
        baseline_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.90)
        current_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.75)

        svc = RegressionService(db_session)
        result = await svc.run_regression(current_id, baseline_run_id=baseline_id)

        assert result["n_plus_1_status"]["regressed"] > 0

    async def test_run_regression_auto_selects_baseline(self, db_session, test_case_id):
        """baseline_run_id=None → service finds the most recent completed run."""
        import asyncio

        # Create baseline first (older)
        older_id, _ = await _create_run_with_eval(
            db_session, test_case_id, confidence_score=0.88,
            status=RunStatus.completed,
            completed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        # Create current run (newer, no evaluation yet to prevent it being auto-selected)
        newer_current_id, _ = await _create_run_with_eval(
            db_session, test_case_id, confidence_score=0.80,
            status=RunStatus.awaiting_evaluation,
            completed_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        )

        svc = RegressionService(db_session)
        result = await svc.run_regression(newer_current_id, baseline_run_id=None)

        assert result["regression_run_id"] == newer_current_id
        assert result["baseline_run_id"] == older_id

    async def test_run_regression_raises_when_no_evaluation(self, db_session, test_case_id):
        """Current run has no EvaluationResult → ValueError raised."""
        session_id = str(uuid.uuid4())
        run = TestRunSession(
            id=session_id,
            test_case_id=test_case_id,
            status=RunStatus.awaiting_evaluation,
        )
        db_session.add(run)
        await db_session.flush()

        svc = RegressionService(db_session)
        with pytest.raises(ValueError, match="No evaluation found"):
            await svc.run_regression(session_id)

    async def test_run_regression_raises_when_no_baseline_found(self, db_session, test_case_id):
        """No prior runs exist → ValueError when auto-selecting baseline."""
        current_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.80)

        svc = RegressionService(db_session)
        with pytest.raises(ValueError, match="No baseline run found"):
            await svc.run_regression(current_id, baseline_run_id=None)

    async def test_run_regression_raises_for_missing_session(self, db_session):
        """Non-existent run_id → ValueError from _load_session."""
        svc = RegressionService(db_session)
        with pytest.raises(ValueError, match="TestRunSession not found"):
            await svc.run_regression(str(uuid.uuid4()))

    async def test_get_diff_returns_drift_summary(self, db_session, test_case_id):
        """After run_regression, get_diff returns the persisted drift data."""
        baseline_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.90)
        current_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.70)

        svc = RegressionService(db_session)
        run_result = await svc.run_regression(current_id, baseline_run_id=baseline_id)

        diff = await svc.get_diff(current_id)

        assert "drift_summary" in diff
        assert "changed_metrics" in diff
        assert diff["n_plus_1_status"]["regressed"] >= 0

    async def test_get_diff_raises_when_no_drift(self, db_session, test_case_id):
        """Run exists but run_regression was never called → ValueError."""
        current_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.80)

        svc = RegressionService(db_session)
        with pytest.raises(ValueError, match="No regression analysis found"):
            await svc.get_diff(current_id)

    async def test_drift_summary_persisted_on_session(self, db_session, test_case_id):
        """After run_regression, TestRunSession.drift_summary and baseline_run_id are set."""
        from sqlalchemy import select

        baseline_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.85)
        current_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.72)

        svc = RegressionService(db_session)
        await svc.run_regression(current_id, baseline_run_id=baseline_id)

        result = await db_session.execute(
            select(TestRunSession).where(TestRunSession.id == current_id)
        )
        session = result.scalar_one()

        assert session.baseline_run_id == baseline_id
        assert session.drift_summary is not None
        assert "n_plus_1_status" in session.drift_summary

    async def test_changed_metrics_list_matches_metric_count(self, db_session, test_case_id):
        """changed_metrics in get_diff output has one entry per comparable metric."""
        baseline_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.90)
        current_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.80)

        svc = RegressionService(db_session)
        await svc.run_regression(current_id, baseline_run_id=baseline_id)

        diff = await svc.get_diff(current_id)

        # 7 metrics in both runs → 7 entries
        assert len(diff["changed_metrics"]) == len(_METRIC_NAMES)


# ---------------------------------------------------------------------------
# Voice-aware drift: _flatten_scored_metrics
# ---------------------------------------------------------------------------

class _FakeEval:
    """Stand-in for EvaluationResult — only the attributes _flatten reads."""

    def __init__(self, metric_results=None, voice_metrics=None, deepeval_results=None):
        self.metric_results = metric_results
        self.voice_metrics = voice_metrics
        self.deepeval_results = deepeval_results


class TestFlattenScoredMetrics:

    def test_core_metrics_tagged_with_their_source(self):
        ev = _FakeEval(metric_results=[
            {"name": "flow_adherence", "score": 0.9, "source": "conversation_evaluator"},
            {"name": "tone_appropriateness", "score": 0.8, "source": "semantic_evaluator"},
        ])
        flat = _flatten_scored_metrics(ev)
        by_name = {m["name"]: m for m in flat}
        assert by_name["flow_adherence"]["source"] == "conversation_evaluator"
        assert by_name["tone_appropriateness"]["score"] == 0.8

    def test_core_metric_defaults_source_to_core(self):
        ev = _FakeEval(metric_results=[{"name": "flow_adherence", "score": 0.9}])
        flat = _flatten_scored_metrics(ev)
        assert flat[0]["source"] == "core"

    def test_voice_metrics_with_nested_score_included(self):
        ev = _FakeEval(voice_metrics={
            "silence_handling": {"score": 0.82, "avg_silence_duration_ms": 1200},
            "response_latency": {"score": 0.9, "avg_ms": 420},
        })
        flat = _flatten_scored_metrics(ev)
        by_name = {m["name"]: m for m in flat}
        assert by_name["silence_handling"]["score"] == pytest.approx(0.82)
        assert by_name["silence_handling"]["source"] == "voice"
        assert by_name["response_latency"]["source"] == "voice"

    def test_voice_non_scored_diagnostic_skipped(self):
        """call_control is counts only (no 'score') → must be skipped."""
        ev = _FakeEval(voice_metrics={
            "silence_handling": {"score": 0.82},
            "call_control": {"hold_count": 0, "transfer_count": 1, "transfer_success": True},
        })
        flat = _flatten_scored_metrics(ev)
        names = [m["name"] for m in flat]
        assert "silence_handling" in names
        assert "call_control" not in names

    def test_deepeval_numeric_values_included(self):
        ev = _FakeEval(deepeval_results={
            "conversational_relevancy": 0.89,
            "knowledge_retention": 0.87,
        })
        flat = _flatten_scored_metrics(ev)
        by_name = {m["name"]: m for m in flat}
        assert by_name["conversational_relevancy"]["score"] == pytest.approx(0.89)
        assert by_name["conversational_relevancy"]["source"] == "deepeval"

    def test_bool_values_not_treated_as_scores(self):
        """A bare bool must not be coerced into a 0/1 score."""
        ev = _FakeEval(deepeval_results={"some_flag": True, "real_metric": 0.5})
        flat = _flatten_scored_metrics(ev)
        names = [m["name"] for m in flat]
        assert "some_flag" not in names
        assert "real_metric" in names

    def test_all_sources_combined(self):
        ev = _FakeEval(
            metric_results=[{"name": "flow_adherence", "score": 0.9, "source": "conversation_evaluator"}],
            voice_metrics={"silence_handling": {"score": 0.8}},
            deepeval_results={"knowledge_retention": 0.7},
        )
        flat = _flatten_scored_metrics(ev)
        sources = {m["source"] for m in flat}
        assert sources == {"conversation_evaluator", "voice", "deepeval"}

    def test_none_blocks_handled_gracefully(self):
        ev = _FakeEval(metric_results=None, voice_metrics=None, deepeval_results=None)
        assert _flatten_scored_metrics(ev) == []


# ---------------------------------------------------------------------------
# direction-aware _stat_status
# ---------------------------------------------------------------------------

class TestStatStatus:

    def test_latency_increase_is_regression(self):
        # lower_is_better → positive delta (slower) is a regression
        assert _stat_status(120.0, lower_is_better=True, threshold=50) == "regression"

    def test_latency_decrease_is_improvement(self):
        assert _stat_status(-120.0, lower_is_better=True, threshold=50) == "improvement"

    def test_latency_within_threshold_is_stable(self):
        assert _stat_status(30.0, lower_is_better=True, threshold=50) == "stable"

    def test_completion_increase_is_improvement(self):
        # higher_is_better → positive delta is an improvement
        assert _stat_status(0.5, lower_is_better=False, threshold=0.01) == "improvement"

    def test_completion_decrease_is_regression(self):
        assert _stat_status(-0.5, lower_is_better=False, threshold=0.01) == "regression"


# ---------------------------------------------------------------------------
# _compute_run_stats_drift
# ---------------------------------------------------------------------------

class TestComputeRunStatsDrift:

    def test_latency_regression_flagged(self):
        current = {"avg_latency_ms": 600, "p95_latency_ms": 900, "completion_rate": 1.0, "total_turns": 8}
        baseline = {"avg_latency_ms": 400, "p95_latency_ms": 700, "completion_rate": 1.0, "total_turns": 8}
        drift = _compute_run_stats_drift(current, baseline)
        by_metric = {d["metric"]: d for d in drift}
        assert by_metric["avg_latency_ms"]["status"] == "regression"
        assert by_metric["avg_latency_ms"]["lower_is_better"] is True
        assert by_metric["avg_latency_ms"]["delta"] == pytest.approx(200.0)
        assert by_metric["avg_latency_ms"]["source"] == "run_stats"

    def test_latency_improvement_flagged(self):
        current = {"avg_latency_ms": 300, "p95_latency_ms": 500, "completion_rate": 1.0, "total_turns": 8}
        baseline = {"avg_latency_ms": 500, "p95_latency_ms": 800, "completion_rate": 1.0, "total_turns": 8}
        drift = _compute_run_stats_drift(current, baseline)
        by_metric = {d["metric"]: d for d in drift}
        assert by_metric["avg_latency_ms"]["status"] == "improvement"

    def test_completion_drop_is_regression(self):
        current = {"avg_latency_ms": 400, "p95_latency_ms": 700, "completion_rate": 0.0, "total_turns": 8}
        baseline = {"avg_latency_ms": 400, "p95_latency_ms": 700, "completion_rate": 1.0, "total_turns": 8}
        drift = _compute_run_stats_drift(current, baseline)
        by_metric = {d["metric"]: d for d in drift}
        assert by_metric["completion_rate"]["status"] == "regression"

    def test_total_turns_is_informational_only(self):
        """total_turns never reports regression/improvement — only stable/changed."""
        current = {"avg_latency_ms": 400, "p95_latency_ms": 700, "completion_rate": 1.0, "total_turns": 14}
        baseline = {"avg_latency_ms": 400, "p95_latency_ms": 700, "completion_rate": 1.0, "total_turns": 8}
        drift = _compute_run_stats_drift(current, baseline)
        by_metric = {d["metric"]: d for d in drift}
        assert by_metric["total_turns"]["status"] == "changed"
        # equal turns → stable
        same = _compute_run_stats_drift(baseline, baseline)
        assert {d["metric"]: d for d in same}["total_turns"]["status"] == "stable"

    def test_all_four_stats_present(self):
        stats = {"avg_latency_ms": 400, "p95_latency_ms": 700, "completion_rate": 1.0, "total_turns": 8}
        drift = _compute_run_stats_drift(stats, stats)
        metrics = {d["metric"] for d in drift}
        assert metrics == {"avg_latency_ms", "p95_latency_ms", "completion_rate", "total_turns"}


# ---------------------------------------------------------------------------
# _compute_drift with run stats + source tagging
# ---------------------------------------------------------------------------

class TestComputeDriftWithStats:

    def test_metric_entries_carry_source(self):
        baseline = [{"name": "silence_handling", "score": 0.8, "source": "voice"}]
        current = [{"name": "silence_handling", "score": 0.6, "source": "voice"}]
        drift = _compute_drift(current, baseline, 0.6, 0.8)
        assert drift["metrics"][0]["source"] == "voice"

    def test_run_stats_drift_empty_when_no_stats(self):
        drift = _compute_drift(_metric_results(0.9), _metric_results(0.9), 0.9, 0.9)
        assert drift["run_stats_drift"] == []

    def test_run_stats_drift_populated_when_stats_given(self):
        current_stats = {"avg_latency_ms": 600, "p95_latency_ms": 900, "completion_rate": 1.0, "total_turns": 8}
        baseline_stats = {"avg_latency_ms": 400, "p95_latency_ms": 700, "completion_rate": 1.0, "total_turns": 8}
        drift = _compute_drift(
            _metric_results(0.9), _metric_results(0.9), 0.9, 0.9,
            current_stats=current_stats, baseline_stats=baseline_stats,
        )
        assert len(drift["run_stats_drift"]) == 4
        assert drift["avg_latency_drift"] == pytest.approx(200.0)
        assert drift["p95_latency_drift"] == pytest.approx(200.0)
        assert drift["completion_rate_drift"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# _compute_run_stats + run_stats_drift in service output
# ---------------------------------------------------------------------------

async def _add_turn(db, session_id, turn_index, role, latency_ms=None):
    db.add(ConversationTurn(
        id=str(uuid.uuid4()),
        session_id=session_id,
        turn_index=turn_index,
        role=role,
        message="hi",
        latency_ms=latency_ms,
    ))


class TestRunStatsService:

    async def test_compute_run_stats_avg_and_p95(self, db_session, test_case_id):
        session_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.9)
        # 3 agent turns with latency + 1 user turn (ignored), 1 zero-latency agent (ignored)
        await _add_turn(db_session, session_id, 0, TurnRole.user)
        await _add_turn(db_session, session_id, 1, TurnRole.agent, latency_ms=400)
        await _add_turn(db_session, session_id, 2, TurnRole.agent, latency_ms=500)
        await _add_turn(db_session, session_id, 3, TurnRole.agent, latency_ms=600)
        await db_session.flush()

        svc = RegressionService(db_session)
        stats = await svc._compute_run_stats(session_id)

        assert stats["avg_latency_ms"] == pytest.approx(500.0)
        assert stats["p95_latency_ms"] == pytest.approx(600.0)
        assert stats["total_turns"] == 4.0
        assert stats["completion_rate"] == 1.0

    async def test_compute_run_stats_no_agent_latency(self, db_session, test_case_id):
        session_id, _ = await _create_run_with_eval(
            db_session, test_case_id, confidence_score=0.4, status=RunStatus.failed,
        )
        await _add_turn(db_session, session_id, 0, TurnRole.user)
        await db_session.flush()

        svc = RegressionService(db_session)
        stats = await svc._compute_run_stats(session_id)

        assert stats["avg_latency_ms"] == 0.0
        assert stats["p95_latency_ms"] == 0.0
        assert stats["completion_rate"] == 0.0  # failed run

    async def test_get_diff_includes_run_stats_drift(self, db_session, test_case_id):
        baseline_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.9)
        current_id, _ = await _create_run_with_eval(db_session, test_case_id, confidence_score=0.8)
        # baseline fast, current slow → latency regression
        await _add_turn(db_session, baseline_id, 0, TurnRole.agent, latency_ms=300)
        await _add_turn(db_session, current_id, 0, TurnRole.agent, latency_ms=900)
        await db_session.flush()

        svc = RegressionService(db_session)
        await svc.run_regression(current_id, baseline_run_id=baseline_id)
        diff = await svc.get_diff(current_id)

        assert "run_stats_drift" in diff
        by_metric = {d["metric"]: d for d in diff["run_stats_drift"]}
        assert by_metric["avg_latency_ms"]["status"] == "regression"


# ---------------------------------------------------------------------------
# suite-level (batch vs batch) regression
# ---------------------------------------------------------------------------

class TestSuiteRegression:

    async def test_explicit_baseline_rolls_up_per_test_case(self, db_session):
        """Two test cases per batch: one regresses, one stays stable → aggregate regression."""
        baseline_batch = await _create_batch(db_session, agent_id="agent-1")
        current_batch = await _create_batch(db_session, agent_id="agent-1")

        # Baseline: tc-1 strong, tc-2 strong.
        await _create_run_with_eval(db_session, "tc-1", 0.90, batch_run_id=baseline_batch)
        await _create_run_with_eval(db_session, "tc-2", 0.85, batch_run_id=baseline_batch)
        # Current: tc-1 drops 0.10 (regression), tc-2 unchanged (stable).
        await _create_run_with_eval(db_session, "tc-1", 0.80, batch_run_id=current_batch)
        await _create_run_with_eval(db_session, "tc-2", 0.85, batch_run_id=current_batch)

        svc = RegressionService(db_session)
        result = await svc.run_suite_regression(current_batch, baseline_batch_id=baseline_batch)

        assert result["current_batch_id"] == current_batch
        assert result["baseline_batch_id"] == baseline_batch
        assert len(result["per_test_case"]) == 2

        agg = result["aggregate"]
        assert agg["total_test_cases"] == 2
        assert agg["regressed"] == 1
        assert agg["stable"] == 1
        assert agg["aggregate_status"] == "regression"

        by_tc = {p["test_case_id"]: p for p in result["per_test_case"]}
        assert by_tc["tc-1"]["status"] == "regression"
        assert by_tc["tc-2"]["status"] == "pass"

    async def test_auto_selects_latest_prior_batch(self, db_session):
        """baseline_batch_id=None → newest earlier batch for the same agent is picked."""
        baseline_batch = await _create_batch(
            db_session, agent_id="agent-1", created_at=datetime(2026, 1, 1, tzinfo=timezone.utc)
        )
        current_batch = await _create_batch(
            db_session, agent_id="agent-1", created_at=datetime(2026, 2, 1, tzinfo=timezone.utc)
        )
        await _create_run_with_eval(db_session, "tc-1", 0.90, batch_run_id=baseline_batch)
        await _create_run_with_eval(db_session, "tc-1", 0.88, batch_run_id=current_batch)

        svc = RegressionService(db_session)
        result = await svc.run_suite_regression(current_batch, baseline_batch_id=None)

        assert result["baseline_batch_id"] == baseline_batch
        assert len(result["per_test_case"]) == 1

    async def test_raises_when_no_baseline_batch(self, db_session):
        """Only the current batch exists for the agent → ValueError."""
        current_batch = await _create_batch(db_session, agent_id="agent-solo")
        await _create_run_with_eval(db_session, "tc-1", 0.90, batch_run_id=current_batch)

        svc = RegressionService(db_session)
        with pytest.raises(ValueError, match="No baseline batch found"):
            await svc.run_suite_regression(current_batch, baseline_batch_id=None)

    async def test_raises_when_current_batch_missing(self, db_session):
        """Unknown current_batch_id → ValueError from _load_batch."""
        svc = RegressionService(db_session)
        with pytest.raises(ValueError, match="BatchRun not found"):
            await svc.run_suite_regression("ghost-batch", baseline_batch_id="also-ghost")

    async def test_skips_test_case_absent_from_baseline(self, db_session):
        """A test case present only in the current batch has nothing to compare → skipped."""
        baseline_batch = await _create_batch(db_session, agent_id="agent-1")
        current_batch = await _create_batch(db_session, agent_id="agent-1")
        await _create_run_with_eval(db_session, "tc-1", 0.90, batch_run_id=baseline_batch)
        await _create_run_with_eval(db_session, "tc-1", 0.88, batch_run_id=current_batch)
        await _create_run_with_eval(db_session, "tc-2", 0.80, batch_run_id=current_batch)

        svc = RegressionService(db_session)
        result = await svc.run_suite_regression(current_batch, baseline_batch_id=baseline_batch)

        tc_ids = {p["test_case_id"] for p in result["per_test_case"]}
        assert tc_ids == {"tc-1"}
        assert result["aggregate"]["total_test_cases"] == 1

    async def test_skips_unevaluated_run(self, db_session):
        """If either side of a test case was never evaluated, it is skipped, not fabricated."""
        baseline_batch = await _create_batch(db_session, agent_id="agent-1")
        current_batch = await _create_batch(db_session, agent_id="agent-1")
        await _create_run_with_eval(db_session, "tc-1", 0.90, batch_run_id=baseline_batch)
        # Current tc-1 run has no EvaluationResult.
        await _create_run_no_eval(db_session, "tc-1", batch_run_id=current_batch)

        svc = RegressionService(db_session)
        result = await svc.run_suite_regression(current_batch, baseline_batch_id=baseline_batch)

        assert result["per_test_case"] == []
        assert result["aggregate"]["total_test_cases"] == 0
        assert result["aggregate"]["aggregate_status"] == "pass"
