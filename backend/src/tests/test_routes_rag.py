"""Integration tests for RAG search routes (F3)."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import api.routes.rag as mod


def _patch_client(monkeypatch):
    instance = MagicMock()
    instance.close = MagicMock()
    monkeypatch.setattr(mod, "WeaviateSearchClient", MagicMock(return_value=instance))
    return instance


def _hit(conversation_id="c1", content="angry customer wanted a refund", score=0.9123, turns="user: ... agent: ..."):
    return SimpleNamespace(conversation_id=conversation_id, content=content, score=score, turns=turns)


class TestRagSearch:
    async def test_returns_results(self, client, monkeypatch):
        c = _patch_client(monkeypatch)
        c.search_similar_transcripts = AsyncMock(return_value=[_hit(), _hit(conversation_id="c2")])

        resp = await client.get("/rag/search", params={"query": "refund angry"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["query"] == "refund angry"
        assert body["total"] == 2
        assert body["results"][0]["conversation_id"] == "c1"
        assert body["results"][0]["relevance_score"] == 0.9123

    async def test_empty_query_returns_400(self, client, monkeypatch):
        _patch_client(monkeypatch)
        resp = await client.get("/rag/search", params={"query": "   "})
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_overlong_query_returns_400(self, client, monkeypatch):
        _patch_client(monkeypatch)
        resp = await client.get("/rag/search", params={"query": "x" * 2001})
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_INPUT"

    async def test_missing_query_param_returns_422(self, client):
        # query is a required parameter — FastAPI returns 422 when absent.
        resp = await client.get("/rag/search")
        assert resp.status_code == 422

    async def test_keyerror_returns_503_not_configured(self, client, monkeypatch):
        c = _patch_client(monkeypatch)
        c.search_similar_transcripts = AsyncMock(side_effect=KeyError("WEAVIATE_URL"))
        resp = await client.get("/rag/search", params={"query": "hello"})
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "WEAVIATE_NOT_CONFIGURED"
        # Security: the missing env var name must not leak in the message.
        assert "WEAVIATE_URL" not in resp.json()["error"]["message"]


class TestRagStatus:
    async def test_connected(self, client, monkeypatch):
        c = _patch_client(monkeypatch)
        c.count_objects = AsyncMock(return_value=42)
        resp = await client.get("/rag/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "connected"
        assert body["sample_count"] == 42

    async def test_not_configured_on_keyerror(self, client, monkeypatch):
        c = _patch_client(monkeypatch)
        c.count_objects = AsyncMock(side_effect=KeyError("WEAVIATE_API_KEY"))
        resp = await client.get("/rag/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "not_configured"

    async def test_unavailable_on_generic_error(self, client, monkeypatch):
        c = _patch_client(monkeypatch)
        c.count_objects = AsyncMock(side_effect=Exception("connection refused"))
        resp = await client.get("/rag/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "unavailable"
