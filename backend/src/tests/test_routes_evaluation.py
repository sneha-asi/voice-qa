"""Integration tests for the evaluation route (GET /evaluation/{run_id})."""
import pytest

from api.db.models import Verdict


class TestGetEvaluation:
    async def test_returns_200_with_full_shape(self, client, make_run, make_evaluation):
        run = await make_run()
        await make_evaluation(session_id=run.id, confidence_score=0.91, verdict=Verdict.pass_)

        resp = await client.get(f"/evaluation/{run.id}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["verdict"] == "pass"
        assert body["confidence_score"] == 0.91
        assert len(body["metric_results"]) == 7
        assert body["raw_judge_response"] == "raw judge text"

    async def test_metric_results_carry_source(self, client, make_run, make_evaluation):
        run = await make_run()
        await make_evaluation(session_id=run.id)

        resp = await client.get(f"/evaluation/{run.id}")

        sources = {m["source"] for m in resp.json()["metric_results"]}
        assert sources == {"conversation_evaluator", "semantic_evaluator"}

    async def test_includes_deepeval_and_ragas_when_present(self, client, make_run, make_evaluation):
        run = await make_run()
        await make_evaluation(
            session_id=run.id,
            deepeval_results={"conversational_relevancy": 0.89},
            ragas_results={"faithfulness": 0.93},
        )

        body = (await client.get(f"/evaluation/{run.id}")).json()
        assert body["deepeval_results"]["conversational_relevancy"] == 0.89
        assert body["ragas_results"]["faithfulness"] == 0.93

    async def test_unknown_run_returns_404_not_found(self, client):
        resp = await client.get("/evaluation/does-not-exist")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_response_includes_request_id_header(self, client):
        resp = await client.get("/evaluation/does-not-exist")
        assert "x-request-id" in resp.headers
