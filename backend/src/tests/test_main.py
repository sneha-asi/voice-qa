"""Tests for FastAPI app entry point and /health endpoint."""
import pytest
from httpx import AsyncClient, ASGITransport


@pytest.fixture
async def client():
    from api.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


class TestHealth:
    async def test_health_returns_200(self, client):
        response = await client.get("/health")
        assert response.status_code == 200

    async def test_health_returns_ok_status(self, client):
        response = await client.get("/health")
        assert response.json() == {"status": "ok"}

    async def test_health_returns_request_id_header(self, client):
        response = await client.get("/health")
        assert "x-request-id" in response.headers

    async def test_health_request_id_is_valid_uuid(self, client):
        import uuid
        response = await client.get("/health")
        request_id = response.headers.get("x-request-id")
        uuid.UUID(request_id)  # raises ValueError if not a valid UUID


class TestAppStructure:
    async def test_unknown_route_returns_404(self, client):
        response = await client.get("/nonexistent")
        assert response.status_code == 404

    async def test_error_response_shape(self, client):
        response = await client.get("/nonexistent")
        body = response.json()
        assert "detail" in body or "error" in body
