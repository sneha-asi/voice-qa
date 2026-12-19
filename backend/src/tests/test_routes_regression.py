"""Integration tests for regression / drift-detection routes.

POST /regression/run, GET /regression/runs/{run_id}/diff.
Runs against the in-memory DB via the real RegressionService — no LLM or
external calls are involved (drift is a pure score comparison).
"""
import pytest

from api.db.models import RunStatus


# A baseline scored higher than the current run on flow_adherence → regression.
def _metrics(flow=0.95, slot=0.88):
    return [
        {"name": "flow_adherence", "score": flow, "reasoning": "r", "evidence": "turn 3", "source": "conversation_evaluator"},
        {"name": "slot_coverage", "score": slot, "reasoning": "r", "evidence": "turns 2-5", "source": "conversation_evaluator"},
    ]


class TestRunRegression:
    async def test_explicit_baseline_returns_201(self, client, make_run, make_evaluation):
        current = await make_run(test_case_id="tc-reg", status=RunStatus.completed)
        await make_evaluation(session_id=current.id, confidence_score=0.80, metric_results=_metrics(flow=0.83))
        baseline = await make_run(test_case_id="tc-reg", status=RunStatus.completed)
        await make_evaluation(session_id=baseline.id, confidence_score=0.90, metric_results=_metrics(flow=0.95))

        resp = await client.post(
            "/regression/run",
            json={"run_id": current.id, "baseline_run_id": baseline.id},
        )

        assert resp.status_code == 201
        body = resp.json()
        assert body["regression_run_id"] == current.id
        assert body["baseline_run_id"] == baseline.id
        assert isinstance(body["drift_summary"], dict)
        # flow_adherence dropped 0.95 → 0.83 → flagged as a regression.
        flow = next(m for m in body["drift_summary"]["metrics"] if m["metric"] == "flow_adherence")
        assert flow["status"] == "regression"
        assert body["n_plus_1_status"]["regressed"] == 1

    async def test_auto_selects_latest_baseline(self, client, make_run, make_evaluation):
        baseline = await make_run(test_case_id="tc-auto", status=RunStatus.completed)
        await make_evaluation(session_id=baseline.id, confidence_score=0.90, metric_results=_metrics())
        current = await make_run(test_case_id="tc-auto", status=RunStatus.completed)
        await make_evaluation(session_id=current.id, confidence_score=0.88, metric_results=_metrics())

        resp = await client.post("/regression/run", json={"run_id": current.id})

        assert resp.status_code == 201
        assert resp.json()["baseline_run_id"] == baseline.id

    async def test_unknown_run_returns_404(self, client):
        resp = await client.post("/regression/run", json={"run_id": "ghost-run"})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_no_evaluation_returns_404(self, client, make_run):
        run = await make_run(test_case_id="tc-noeval", status=RunStatus.completed)
        resp = await client.post("/regression/run", json={"run_id": run.id})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_no_baseline_available_returns_404(self, client, make_run, make_evaluation):
        # Current run has an eval, but there is no other run for the same test case.
        run = await make_run(test_case_id="tc-lonely", status=RunStatus.completed)
        await make_evaluation(session_id=run.id, confidence_score=0.80, metric_results=_metrics())
        resp = await client.post("/regression/run", json={"run_id": run.id})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_missing_run_id_returns_422(self, client):
        # run_id is a required field — Pydantic rejects the empty body.
        resp = await client.post("/regression/run", json={})
        assert resp.status_code == 422


_DRIFT_SUMMARY = {
    "metrics": [
        {"metric": "flow_adherence", "current": 0.83, "baseline": 0.95, "delta": -0.12, "status": "regression"},
        {"metric": "slot_coverage", "current": 0.90, "baseline": 0.88, "delta": 0.02, "status": "improvement"},
    ],
    "overall_confidence_delta": -0.10,
    "current_confidence": 0.80,
    "baseline_confidence": 0.90,
    "n_plus_1_status": "regression",
}


class TestRegressionDiff:
    async def test_diff_returns_200_with_changed_metrics(self, client, make_run):
        run = await make_run(status=RunStatus.completed, drift_summary=_DRIFT_SUMMARY)

        resp = await client.get(f"/regression/runs/{run.id}/diff")

        assert resp.status_code == 200
        body = resp.json()
        assert "flow_adherence dropped by 0.12" in body["drift_summary"]
        assert len(body["changed_metrics"]) == 2
        assert body["n_plus_1_status"]["regressed"] == 1

    async def test_diff_no_analysis_returns_404(self, client, make_run):
        # Run exists but was never regression-tested (drift_summary is NULL).
        run = await make_run(status=RunStatus.completed, drift_summary=None)
        resp = await client.get(f"/regression/runs/{run.id}/diff")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_diff_unknown_run_returns_404(self, client):
        resp = await client.get("/regression/runs/ghost/diff")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"


class TestSuiteRegressionDiff:
    """GET /regression/batch/{batch_run_id}/diff (batch vs batch)."""

    async def test_explicit_baseline_returns_200(self, client, make_batch, make_run, make_evaluation):
        baseline_batch = await make_batch(agent_id="agent-1")
        current_batch = await make_batch(agent_id="agent-1")

        b_run = await make_run(test_case_id="tc-1", status=RunStatus.completed, batch_run_id=baseline_batch.id)
        await make_evaluation(session_id=b_run.id, confidence_score=0.90, metric_results=_metrics(flow=0.95))
        c_run = await make_run(test_case_id="tc-1", status=RunStatus.completed, batch_run_id=current_batch.id)
        await make_evaluation(session_id=c_run.id, confidence_score=0.80, metric_results=_metrics(flow=0.83))

        resp = await client.get(
            f"/regression/batch/{current_batch.id}/diff",
            params={"baseline_batch_id": baseline_batch.id},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["current_batch_id"] == current_batch.id
        assert body["baseline_batch_id"] == baseline_batch.id
        assert len(body["per_test_case"]) == 1
        assert body["per_test_case"][0]["test_case_id"] == "tc-1"
        # flow_adherence dropped 0.95 → 0.83 → this test case regressed.
        assert body["per_test_case"][0]["status"] == "regression"
        assert body["aggregate"]["regressed"] == 1
        assert body["aggregate"]["aggregate_status"] == "regression"

    async def test_unknown_batch_returns_404(self, client):
        resp = await client.get("/regression/batch/ghost-batch/diff")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_no_baseline_available_returns_404(self, client, make_batch, make_run, make_evaluation):
        # Only the current batch exists for this agent → no baseline to auto-select.
        current_batch = await make_batch(agent_id="agent-solo")
        run = await make_run(test_case_id="tc-1", status=RunStatus.completed, batch_run_id=current_batch.id)
        await make_evaluation(session_id=run.id, confidence_score=0.80, metric_results=_metrics())

        resp = await client.get(f"/regression/batch/{current_batch.id}/diff")

        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"
