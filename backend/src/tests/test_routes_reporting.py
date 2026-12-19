"""Integration tests for the reporting route.

GET /reports/{run_id}.
Runs against the in-memory DB via the real ReportGeneratorService — report
generation is pure aggregation (transcript + tool calls + evaluation), no LLM.
"""
from datetime import datetime, timezone

import pytest

from api.db.models import RunStatus, ToolCallEvent, ValidationStatus, Verdict


class TestGetReport:
    async def test_returns_full_report(self, client, db_session, make_run, make_evaluation):
        run = await make_run(test_case_id="tc-report", status=RunStatus.completed)
        await make_evaluation(session_id=run.id, verdict=Verdict.pass_, confidence_score=0.91)
        db_session.add(
            ToolCallEvent(
                session_id=run.id, turn_index=3, tool_name="search_flights",
                arguments={"origin": "BOM"}, validation_status=ValidationStatus.pass_,
            )
        )
        await db_session.flush()

        resp = await client.get(f"/reports/{run.id}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["run_id"] == run.id
        assert body["summary"]["verdict"] == "pass"
        assert body["summary"]["confidence_score"] == 0.91
        # 7 default metrics seeded by make_evaluation.
        assert len(body["metrics"]) == 7
        assert body["charts_data"]["metric_scores"]["flow_adherence"] == 0.95
        timeline = body["charts_data"]["tool_call_timeline"]
        assert len(timeline) == 1
        assert timeline[0]["tool"] == "search_flights"
        assert timeline[0]["status"] == "pass"

    async def test_run_without_evaluation_is_pending(self, client, make_run):
        run = await make_run(status=RunStatus.running)
        resp = await client.get(f"/reports/{run.id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["summary"]["verdict"] == "pending"
        assert body["summary"]["confidence_score"] == 0.0
        assert body["metrics"] == []

    async def test_unknown_run_returns_404(self, client):
        resp = await client.get("/reports/ghost-run")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"
