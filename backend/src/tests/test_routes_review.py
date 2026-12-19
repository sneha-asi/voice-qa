"""Integration tests for the human-review queue routes (F13)."""
import pytest

from api.db.models import RunStatus, ReviewStatus, Verdict


class TestReviewQueue:
    async def test_lists_pending_cases_with_scores(self, client, make_run, make_evaluation, make_review_case):
        run = await make_run(status=RunStatus.queued_for_review)
        await make_evaluation(session_id=run.id, confidence_score=0.58, verdict=Verdict.partial)
        await make_review_case(session_id=run.id)

        resp = await client.get("/review/queue")

        assert resp.status_code == 200
        cases = resp.json()
        assert len(cases) == 1
        assert cases[0]["session_id"] == run.id
        assert cases[0]["confidence_score"] == 0.58
        assert cases[0]["verdict"] == "partial"
        assert cases[0]["status"] == "pending_review"

    async def test_empty_queue_returns_empty_list(self, client):
        resp = await client.get("/review/queue")
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_sorted_lowest_confidence_first(self, client, make_run, make_evaluation, make_review_case):
        r1 = await make_run(status=RunStatus.queued_for_review)
        await make_evaluation(session_id=r1.id, confidence_score=0.65)
        await make_review_case(session_id=r1.id)
        r2 = await make_run(status=RunStatus.queued_for_review)
        await make_evaluation(session_id=r2.id, confidence_score=0.40)
        await make_review_case(session_id=r2.id)

        cases = (await client.get("/review/queue")).json()
        assert [c["confidence_score"] for c in cases] == [0.40, 0.65]

    async def test_invalid_status_filter_returns_400(self, client):
        resp = await client.get("/review/queue", params={"status": "not_a_status"})
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_limit_over_100_rejected_as_422(self, client):
        # limit has le=100 — FastAPI validates the query param.
        resp = await client.get("/review/queue", params={"limit": 500})
        assert resp.status_code == 422


class TestSubmitDecision:
    async def test_approve_transitions_run_to_completed(self, client, db_session, make_run, make_review_case):
        run = await make_run(status=RunStatus.queued_for_review)
        case = await make_review_case(session_id=run.id)

        resp = await client.post(f"/review/{case.id}/decision", json={"decision": "approved"})

        assert resp.status_code == 200
        assert resp.json()["status"] == "approved"
        await db_session.refresh(run)
        assert run.status == RunStatus.completed

    async def test_override_with_note(self, client, db_session, make_run, make_review_case):
        run = await make_run(status=RunStatus.queued_for_review)
        case = await make_review_case(session_id=run.id)

        resp = await client.post(
            f"/review/{case.id}/decision",
            json={"decision": "overridden", "note": "eval too strict"},
        )

        assert resp.status_code == 200
        assert resp.json()["status"] == "overridden"
        await db_session.refresh(case)
        assert case.override_note == "eval too strict"

    async def test_unknown_case_returns_404(self, client):
        resp = await client.post("/review/ghost-case/decision", json={"decision": "approved"})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_invalid_decision_value_returns_422(self, client, make_run, make_review_case):
        run = await make_run(status=RunStatus.queued_for_review)
        case = await make_review_case(session_id=run.id)
        resp = await client.post(f"/review/{case.id}/decision", json={"decision": "maybe"})
        assert resp.status_code == 422
