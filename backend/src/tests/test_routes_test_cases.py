"""Integration tests for test-case routes.

POST /test-cases/ingest, GET /test-cases/{id}, GET /test-cases.

The ingest route fans out to SpecBuilder and FlowAnalyzer LLM calls
plus a Weaviate search. Per the testing rules we never hit real services: the
real IngestionService runs against the in-memory DB (so the row gets a proper
id/created_at), while SpecBuilder, FlowAnalyzer, Weaviate and the LLM factory
are patched at the route module level.
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

import api.routes.test_cases as mod


def _patch_ingest_deps(monkeypatch, *, scenarios=None, flow_graph=None):
    """Patch Weaviate + LLM factory + scenario and flow services used by the ingest route."""
    # Weaviate: one shared search, returns no transcripts (non-fatal path).
    weaviate_instance = MagicMock()
    weaviate_instance.search_similar_transcripts = AsyncMock(return_value=[])
    weaviate_instance.close = MagicMock()
    monkeypatch.setattr(mod, "WeaviateSearchClient", MagicMock(return_value=weaviate_instance))

    # LLM factory — returns a dummy; not exercised because services are stubbed.
    monkeypatch.setattr(mod, "get_llm_provider", lambda: MagicMock())

    spec_instance = MagicMock()
    spec_instance.build_spec = AsyncMock(return_value=scenarios if scenarios is not None else [])
    monkeypatch.setattr(mod, "SpecBuilderService", MagicMock(return_value=spec_instance))

    flow_instance = MagicMock()
    flow_instance.analyze = AsyncMock(return_value=flow_graph)
    monkeypatch.setattr(mod, "FlowAnalyzerService", MagicMock(return_value=flow_instance))


_HAPPY_SCENARIO = {
    "scenario_type": "happy_path",
    "label": "Happy Path",
    "intent": "book a flight",
    "expected_flow": ["greet", "collect slots", "confirm"],
    "expected_tool_calls": [{"name": "search_flights", "required": True}],
    "success_criteria": "booking confirmed",
}

_EDGE_SCENARIO = {
    "scenario_type": "edge_case",
    "label": "No Availability",
    "intent": "book a flight",
    "expected_flow": ["greet", "search", "apologize"],
    "expected_tool_calls": [{"name": "search_flights", "required": True}],
    "success_criteria": "agent handles no availability gracefully",
}


class TestIngestTestCase:
    async def test_ingest_text_returns_201(self, client, monkeypatch):
        _patch_ingest_deps(monkeypatch, scenarios=[_HAPPY_SCENARIO], flow_graph={"nodes": [], "edges": []})

        resp = await client.post("/test-cases/ingest", json={"text": "Book a flight from BOM to DEL"})

        assert resp.status_code == 201
        body = resp.json()
        assert body["test_case_id"]
        assert body["spec"]["raw_requirement"] == "Book a flight from BOM to DEL"
        assert body["spec"]["source"] == "text"
        assert len(body["scenarios"]) >= 1
        assert body["scenarios"][0]["scenario_type"] == "happy_path"

    async def test_ingest_persists_row_retrievable_via_get(self, client, monkeypatch):
        _patch_ingest_deps(monkeypatch, scenarios=[_HAPPY_SCENARIO], flow_graph=None)

        created = (await client.post("/test-cases/ingest", json={"text": "Reset my password"})).json()
        tc_id = created["test_case_id"]

        fetched = await client.get(f"/test-cases/{tc_id}")
        assert fetched.status_code == 200
        assert fetched.json()["id"] == tc_id

    async def test_ingest_survives_generation_failure(self, client, monkeypatch):
        # asyncio.gather(return_exceptions=True) → service errors are swallowed,
        # test case still saved (without structured_spec / flow_graph).
        _patch_ingest_deps(monkeypatch)
        mod.SpecBuilderService.return_value.build_spec = AsyncMock(side_effect=RuntimeError("LLM down"))
        mod.FlowAnalyzerService.return_value.analyze = AsyncMock(side_effect=RuntimeError("LLM down"))

        resp = await client.post("/test-cases/ingest", json={"text": "Handle a refund"})

        assert resp.status_code == 201
        assert resp.json()["scenarios"] == []

    async def test_ingest_with_no_source_returns_422(self, client):
        # Pydantic model_validator rejects an empty payload before the handler runs.
        resp = await client.post("/test-cases/ingest", json={})
        assert resp.status_code == 422

    async def test_ingest_invalid_openapi_returns_422_invalid_spec(self, client, monkeypatch):
        # Old OpenAPI version → IngestionService.ingest_openapi raises ValueError.
        _patch_ingest_deps(monkeypatch)
        resp = await client.post(
            "/test-cases/ingest",
            json={"openapi_spec": {"openapi": "2.0", "info": {"title": "Legacy"}}},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "INVALID_SPEC"

    async def test_ingest_multiple_scenarios_persists_extra_test_cases(self, client, monkeypatch):
        # SpecBuilder returns 2 scenarios → the route persists the happy path on the primary
        # row plus one extra TestCaseSpec, and returns both in the scenarios list.
        _patch_ingest_deps(
            monkeypatch,
            scenarios=[_HAPPY_SCENARIO, _EDGE_SCENARIO],
            flow_graph={"nodes": [], "edges": []},
        )

        resp = await client.post("/test-cases/ingest", json={"text": "Book a flight"})

        assert resp.status_code == 201
        body = resp.json()
        assert len(body["scenarios"]) == 2
        types = {s["scenario_type"] for s in body["scenarios"]}
        assert types == {"happy_path", "edge_case"}
        # The extra scenario is a distinct persisted row.
        extra = next(s for s in body["scenarios"] if s["scenario_type"] == "edge_case")
        assert extra["test_case_id"] != body["test_case_id"]
        fetched = await client.get(f"/test-cases/{extra['test_case_id']}")
        assert fetched.status_code == 200

    async def test_ingest_tags_creator_from_user_email_header(self, client, monkeypatch):
        _patch_ingest_deps(monkeypatch, scenarios=[_HAPPY_SCENARIO])

        created = (await client.post(
            "/test-cases/ingest",
            json={"text": "Reset my password"},
            headers={"X-User-Email": "tester@example.com"},
        )).json()

        # created_by isn't echoed in the response, but it's persisted — the
        # created_by filter on the list endpoint proves the row was tagged.
        rows = (await client.get("/test-cases", params={"created_by": "tester@example.com"})).json()
        assert [r["id"] for r in rows] == [created["test_case_id"]]

    async def test_ingest_oversized_text_returns_422(self, client, monkeypatch):
        # size guard: text is capped at 50 KB (max_length=51200)
        # on the Pydantic model, so an over-limit string is rejected as 422.
        _patch_ingest_deps(monkeypatch)
        resp = await client.post("/test-cases/ingest", json={"text": "x" * 51201})
        assert resp.status_code == 422


class TestGetTestCase:
    async def test_get_existing_returns_200(self, client, make_test_case):
        tc = await make_test_case(raw_requirement="Cancel a booking")
        resp = await client.get(f"/test-cases/{tc.id}")
        assert resp.status_code == 200
        assert resp.json()["raw_requirement"] == "Cancel a booking"

    async def test_get_unknown_returns_404(self, client):
        resp = await client.get("/test-cases/nope")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"


class TestUploadTestCases:
    """POST /test-cases/upload — bulk import from CSV / JSON / XLSX.

    No LLM/Weaviate here: the upload route is pure parse + DB insert, so these
    tests just POST a multipart file via the in-memory DB client and assert on
    the response report and the persisted rows.
    """

    async def test_upload_csv_creates_test_cases(self, client):
        csv_bytes = (
            "intent,success_criteria,expected_tool_calls\n"
            "Book a flight,Booking confirmed,search_flights\n"
            "Cancel booking,Cancellation confirmed,cancel_booking\n"
        ).encode()

        resp = await client.post(
            "/test-cases/upload",
            files={"file": ("cases.csv", csv_bytes, "text/csv")},
        )

        assert resp.status_code == 201
        body = resp.json()
        assert body["imported"] == 2
        assert body["failed"] == 0
        assert body["errors"] == []
        assert len(body["test_case_ids"]) == 2

        # Each created row is retrievable and carries the parsed structured_spec.
        fetched = await client.get(f"/test-cases/{body['test_case_ids'][0]}")
        assert fetched.status_code == 200
        spec = fetched.json()
        assert spec["source"] == "text"
        assert spec["raw_requirement"] == "Book a flight"
        assert spec["structured_spec"]["intent"] == "Book a flight"
        assert spec["structured_spec"]["expected_tool_calls"] == [
            {"name": "search_flights", "required": True}
        ]

    async def test_upload_reports_per_row_errors(self, client):
        # Row 2 (filled optional cell, missing intent) fails; row 3 succeeds.
        csv_bytes = (
            "intent,scenario_type,success_criteria\n"
            ",edge_case,Has criteria but no intent\n"
            "Good intent,happy_path,Done\n"
        ).encode()

        resp = await client.post(
            "/test-cases/upload",
            files={"file": ("cases.csv", csv_bytes, "text/csv")},
        )

        assert resp.status_code == 201
        body = resp.json()
        assert body["imported"] == 1
        assert body["failed"] == 1
        assert body["errors"] == [{"row": 2, "field": "intent", "message": "intent is required"}]
        assert len(body["test_case_ids"]) == 1

    async def test_upload_json_format(self, client):
        import json as _json

        payload = _json.dumps(
            [{"intent": "X", "success_criteria": "Y"}]
        ).encode()

        resp = await client.post(
            "/test-cases/upload",
            files={"file": ("cases.json", payload, "application/json")},
        )

        assert resp.status_code == 201
        assert resp.json()["imported"] == 1

    async def test_upload_agent_id_is_stored_in_structured_spec(self, client):
        csv_bytes = b"intent,success_criteria\nBook a flight,Done\n"

        resp = await client.post(
            "/test-cases/upload",
            files={"file": ("cases.csv", csv_bytes, "text/csv")},
            data={"agent_id": "agent-42"},
        )

        assert resp.status_code == 201
        tc_id = resp.json()["test_case_ids"][0]
        spec = (await client.get(f"/test-cases/{tc_id}")).json()
        assert spec["structured_spec"]["agent_id"] == "agent-42"

    async def test_upload_tags_creator_from_user_email_header(self, client):
        csv_bytes = b"intent,success_criteria\nBook,Done\n"

        await client.post(
            "/test-cases/upload",
            files={"file": ("cases.csv", csv_bytes, "text/csv")},
            headers={"X-User-Email": "tester@example.com"},
        )

        rows = (await client.get("/test-cases", params={"created_by": "tester@example.com"})).json()
        assert len(rows) == 1
        assert rows[0]["raw_requirement"] == "Book"

    async def test_upload_unsupported_format_returns_400(self, client):
        resp = await client.post(
            "/test-cases/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_upload_missing_required_column_returns_400(self, client):
        csv_bytes = b"scenario_type,success_criteria\nhappy_path,Done\n"
        resp = await client.post(
            "/test-cases/upload",
            files={"file": ("cases.csv", csv_bytes, "text/csv")},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_upload_header_only_file_returns_400(self, client):
        csv_bytes = b"intent,success_criteria\n"
        resp = await client.post(
            "/test-cases/upload",
            files={"file": ("cases.csv", csv_bytes, "text/csv")},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_upload_oversized_file_returns_400(self, client):
        big = b"x" * (5 * 1024 * 1024 + 1)  # 5 MB + 1 byte
        resp = await client.post(
            "/test-cases/upload",
            files={"file": ("cases.csv", big, "text/csv")},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"


class TestListTestCases:
    async def test_list_returns_all(self, client, make_test_case):
        await make_test_case(raw_requirement="one")
        await make_test_case(raw_requirement="two")
        resp = await client.get("/test-cases")
        assert resp.status_code == 200
        assert len(resp.json()) == 2

    async def test_list_filters_by_created_by(self, client, make_test_case):
        await make_test_case(raw_requirement="mine", created_by="tester@example.com")
        await make_test_case(raw_requirement="theirs", created_by="other@example.com")
        resp = await client.get("/test-cases", params={"created_by": "tester@example.com"})
        assert resp.status_code == 200
        rows = resp.json()
        assert len(rows) == 1
        assert rows[0]["raw_requirement"] == "mine"
