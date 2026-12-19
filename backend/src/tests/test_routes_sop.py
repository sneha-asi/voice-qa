"""SOP route integration tests."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import api.routes.sop as sop_routes
from api.llm.interfaces import LLMResponse


def _patch_llm(monkeypatch, content: str) -> None:
    """Make the route's get_llm_provider() return an LLM that emits ``content``."""
    mock = AsyncMock()
    mock.generate = AsyncMock(return_value=LLMResponse(content=content, raw=None))
    monkeypatch.setattr(sop_routes, "get_llm_provider", lambda: mock)


def _sections_json() -> str:
    return json.dumps([
        {
            "id": "s1",
            "title": "Call Opening",
            "content": "Greet and verify.",
            "requirements": [
                "Agent must greet the caller by name.",
                "Agent must verify the order number.",
            ],
        },
        {
            "id": "s2",
            "title": "Resolution",
            "content": "Resolve the issue.",
            "requirements": ["Agent must fetch order status before a refund."],
        },
    ])


def _gap_json() -> str:
    return json.dumps({
        "sections": [
            {
                "section_title": "Call Opening",
                "requirements": [
                    {"requirement": "Agent must greet the caller by name.",
                     "status": "covered", "prompt_evidence": "greets by name", "recommendation": None},
                    {"requirement": "Agent must verify the order number.",
                     "status": "gap", "prompt_evidence": None, "recommendation": "Ask for the order number."},
                ],
            },
            {
                "section_title": "Resolution",
                "requirements": [
                    {"requirement": "Agent must fetch order status before a refund.",
                     "status": "partial", "prompt_evidence": "mentions refunds", "recommendation": "Check status first."},
                ],
            },
        ],
    })


class TestUploadRoute:
    async def test_upload_returns_201_with_sections_count(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        resp = await client.post("/sop/upload", json={
            "agent_id": "agent-1",
            "title": "Late Delivery",
            "content": "Greet the caller, verify the order, fetch status before refund.",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["agent_id"] == "agent-1"
        assert data["title"] == "Late Delivery"
        assert data["sections_count"] == 2
        assert data["sop_id"]

    async def test_upload_rejects_blank_content(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        resp = await client.post("/sop/upload", json={
            "agent_id": "agent-1", "title": "T", "content": "",
        })
        # Pydantic min_length=1 -> 422 validation error
        assert resp.status_code == 422


class TestUploadFileRoute:
    async def test_upload_txt_file(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        resp = await client.post(
            "/sop/upload-file",
            data={"agent_id": "agent-2", "title": "From File"},
            files={"file": ("sop.txt", b"Greet the caller and verify the order.", "text/plain")},
        )
        assert resp.status_code == 201
        assert resp.json()["sections_count"] == 2

    async def test_malformed_docx_returns_clean_400(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        resp = await client.post(
            "/sop/upload-file",
            data={"agent_id": "agent-2", "title": "Word Doc"},
            files={"file": ("sop.docx", b"PK\x03\x04 fake docx bytes", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert resp.status_code == 400
        body = resp.json()["error"]
        assert body["code"] == "INVALID_INPUT"
        assert "paste" in body["message"].lower()


class TestGenerateRoute:
    async def test_generate_returns_201_and_stores_sop(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        resp = await client.post("/sop/generate", json={
            "agent_id": "agent-gen", "agent_prompt": "You help with late deliveries.",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["agent_id"] == "agent-gen"
        assert data["sections_count"] == 2
        assert data["sop_id"]

        # The generated SOP is now fetchable like any uploaded one.
        got = await client.get("/sop/agent-gen")
        assert got.status_code == 200
        assert len(got.json()["sections"]) == 2

    async def test_generate_requires_prompt(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        resp = await client.post("/sop/generate", json={"agent_id": "a1", "agent_prompt": ""})
        assert resp.status_code == 422  # min_length=1


class TestGetSopRoute:
    async def test_get_returns_null_when_absent(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        resp = await client.get("/sop/nobody")
        assert resp.status_code == 200
        assert resp.json() is None

    async def test_get_returns_stored_sop(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        await client.post("/sop/upload", json={
            "agent_id": "agent-3", "title": "Stored", "content": "some sop body",
        })
        resp = await client.get("/sop/agent-3")
        assert resp.status_code == 200
        data = resp.json()
        assert data["title"] == "Stored"
        assert len(data["sections"]) == 2
        assert data["sections"][0]["title"] == "Call Opening"


class TestAnalyzeRoute:
    async def test_analyze_400_when_prompt_missing(self, client, monkeypatch):
        _patch_llm(monkeypatch, _gap_json())
        resp = await client.post("/sop/analyze", json={"agent_id": "agent-4", "agent_prompt": "  "})
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_analyze_404_when_no_sop(self, client, monkeypatch):
        _patch_llm(monkeypatch, _gap_json())
        resp = await client.post("/sop/analyze", json={
            "agent_id": "ghost", "agent_prompt": "You are helpful.",
        })
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_analyze_happy_path(self, client, monkeypatch):
        # 1) Upload with the parse mock.
        _patch_llm(monkeypatch, _sections_json())
        await client.post("/sop/upload", json={
            "agent_id": "agent-5", "title": "Late Delivery",
            "content": "Greet, verify order, fetch status before refund.",
        })
        # 2) Swap to the gap mock, then analyze.
        _patch_llm(monkeypatch, _gap_json())
        resp = await client.post("/sop/analyze", json={
            "agent_id": "agent-5", "agent_prompt": "You greet by name and handle refunds.",
        })
        assert resp.status_code == 200
        report = resp.json()
        assert report["agent_id"] == "agent-5"
        assert report["sop_title"] == "Late Delivery"
        assert report["total_requirements"] == 3
        assert report["covered"] == 1
        assert report["partial"] == 1
        assert report["gaps"] == 1
        assert 0.0 <= report["coverage_percentage"] <= 1.0
        assert len(report["sections"]) == 2


def _call_json() -> str:
    return json.dumps({
        "sections": [
            {
                "section_title": "Call Opening",
                "requirements": [
                    {"requirement": "Agent must greet the caller by name.",
                     "status": "followed", "evidence": "turn 0", "reasoning": "Greeted by name."},
                    {"requirement": "Agent must verify the order number.",
                     "status": "violated", "evidence": "turn 2", "reasoning": "Credited without verifying."},
                ],
            },
            {
                "section_title": "Resolution",
                "requirements": [
                    {"requirement": "Agent must fetch order status before a refund.",
                     "status": "not_applicable", "evidence": None, "reasoning": "No refund on this call."},
                ],
            },
        ],
    })


async def _seed_turns(db_session, run_id: str) -> None:
    from api.db.models import ConversationTurn, TurnRole

    for i, (role, msg) in enumerate([
        (TurnRole.agent, "Hi Sarah, how can I help?"),
        (TurnRole.user, "My package is late."),
        (TurnRole.agent, "I've credited your shipping."),
    ]):
        db_session.add(ConversationTurn(session_id=run_id, turn_index=i, role=role, message=msg))
    await db_session.flush()


class TestAnalyzeCallRoute:
    async def test_404_when_no_sop(self, client, monkeypatch):
        _patch_llm(monkeypatch, _call_json())
        resp = await client.post("/sop/analyze-call", json={"agent_id": "ghost", "run_id": "run-x"})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_404_when_no_transcript(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        await client.post("/sop/upload", json={
            "agent_id": "agent-c1", "title": "Late Delivery", "content": "greet, verify, fetch status",
        })
        _patch_llm(monkeypatch, _call_json())
        resp = await client.post("/sop/analyze-call", json={"agent_id": "agent-c1", "run_id": "no-turns"})
        assert resp.status_code == 404
        assert "transcript" in resp.json()["error"]["message"].lower()

    async def test_happy_path_scores_adherence(self, client, db_session, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        await client.post("/sop/upload", json={
            "agent_id": "agent-c2", "title": "Late Delivery", "content": "greet, verify, fetch status",
        })
        await _seed_turns(db_session, run_id="run-c2")

        _patch_llm(monkeypatch, _call_json())
        resp = await client.post("/sop/analyze-call", json={"agent_id": "agent-c2", "run_id": "run-c2"})
        assert resp.status_code == 200
        report = resp.json()
        assert report["run_id"] == "run-c2"
        assert report["followed"] == 1
        assert report["violated"] == 1
        assert report["not_applicable"] == 1
        assert report["total_applicable"] == 2
        assert report["adherence_percentage"] == 0.5


def _apply_json() -> str:
    return json.dumps({
        "revised_prompt": "You are a support agent.\n\n## Procedures\n- Verify the order number before any credit.",
        "changes": ["Added order verification before credit"],
    })


class TestApplyRoute:
    async def test_404_when_no_sop(self, client, monkeypatch):
        _patch_llm(monkeypatch, _apply_json())
        resp = await client.post("/sop/apply", json={"agent_id": "ghost", "current_prompt": "hi"})
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_happy_path_returns_revised_prompt(self, client, monkeypatch):
        _patch_llm(monkeypatch, _sections_json())
        await client.post("/sop/upload", json={
            "agent_id": "agent-ap", "title": "Late Delivery", "content": "greet, verify, fetch status",
        })
        _patch_llm(monkeypatch, _apply_json())
        resp = await client.post("/sop/apply", json={
            "agent_id": "agent-ap", "current_prompt": "You are a support agent.",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["agent_id"] == "agent-ap"
        assert data["sop_title"] == "Late Delivery"
        assert "Verify the order number" in data["revised_prompt"]
        assert len(data["changes"]) == 1
