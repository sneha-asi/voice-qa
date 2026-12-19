"""Tests for (security fixes) and (prompt caching + token tracking).

Covers:
- Weaviate connections verify TLS
- /debug/env is unavailable
- API auth enforced in non-dev environments
- CORS origins from env var
- ClaudeProvider sends cache_control on system messages
- LLMResponse includes token tracking fields
"""
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from api.llm.interfaces import LLMMessage, LLMResponse


# ── Weaviate TLS verification ──────────────────────────────────────────────


class TestWeaviateSSLVerify:
    """Verify certificates regardless of local flags."""

    def test_ssl_verify_default_is_true(self):
        """By default (no env var), SSL verification should be enabled."""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("DISABLE_SSL_VERIFY", None)
            from api.services.understanding.weaviate_client import _ssl_verify
            assert _ssl_verify() is True

    def test_tls_stays_enabled_with_environment_flag(self):
        """The environment cannot turn off verification."""
        with patch.dict(os.environ, {"DISABLE_SSL_VERIFY": "true"}):
            from api.services.understanding.weaviate_client import _ssl_verify
            assert _ssl_verify() is True

    def test_ssl_verify_enabled_when_env_false(self):
        """When DISABLE_SSL_VERIFY=false, SSL verification should be enabled."""
        with patch.dict(os.environ, {"DISABLE_SSL_VERIFY": "false"}):
            from api.services.understanding.weaviate_client import _ssl_verify
            assert _ssl_verify() is True

    def test_ssl_verify_enabled_when_env_empty(self):
        """When DISABLE_SSL_VERIFY is empty, SSL verification should be enabled."""
        with patch.dict(os.environ, {"DISABLE_SSL_VERIFY": ""}):
            from api.services.understanding.weaviate_client import _ssl_verify
            assert _ssl_verify() is True


# ── /debug/env is unavailable ───────────────────────────────────────────────


class TestDebugEndpointUnavailable:
    """/debug/env must not exist."""

    @pytest.mark.asyncio
    async def test_debug_env_returns_404(self):
        """The /debug/env endpoint should return 404 (not found)."""
        from httpx import ASGITransport, AsyncClient
        from api.main import app

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/debug/env")
            # Should be 404 (not found) or 405 (method not allowed)
            assert resp.status_code in (404, 405), f"Expected 404/405, got {resp.status_code}"

    @pytest.mark.asyncio
    async def test_health_still_works(self):
        """Health endpoint must still be accessible."""
        from httpx import ASGITransport, AsyncClient
        from api.main import app

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            assert resp.json()["status"] == "ok"


# ── API auth enforcement ─────────────────────────────────────────────


class TestAPIAuthEnforcement:
    """API authentication must be enforced in non-dev environments."""

    @pytest.mark.asyncio
    async def test_production_rejects_without_api_key(self):
        """In staging/prod, requests without API key get 503 if QA_API_KEY not set."""
        from httpx import ASGITransport, AsyncClient
        import api.main as main_mod
        from api.main import app

        # Temporarily patch the module-level _app_env so middleware thinks we're in staging.
        # The middleware reads QA_API_KEY from os.getenv at request time.
        orig_env = main_mod._app_env
        try:
            main_mod._app_env = "staging"
            with patch.dict(os.environ, {"QA_API_KEY": ""}, clear=False):
                async with AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://test"
                ) as client:
                    # Middleware should return 503 before route handler (no DB hit)
                    resp = await client.get("/test-cases")
                    assert resp.status_code == 503
                    body = resp.json()
                    assert body["error"]["code"] == "MISCONFIGURED"
        finally:
            main_mod._app_env = orig_env

    @pytest.mark.asyncio
    async def test_health_bypasses_auth(self):
        """Health endpoint is always accessible regardless of auth config."""
        with patch.dict(os.environ, {"QA_API_KEY": "secret-key"}, clear=False):
            from httpx import ASGITransport, AsyncClient
            from api.main import app

            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                # No API key header — should still work for /health
                resp = await client.get("/health")
                assert resp.status_code == 200


# ── Prompt caching in ClaudeProvider ─────────────────────────────────


class TestClaudePromptCaching:
    """ClaudeProvider must send cache_control on large system prompts."""

    @pytest.mark.asyncio
    async def test_large_system_prompt_gets_cache_control(self):
        """System prompts >= 1024 chars should be sent with cache_control."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            from api.llm.providers.claude import ClaudeProvider

            provider = ClaudeProvider(api_key="test-key")

            # Mock the Anthropic client
            mock_response = MagicMock()
            mock_response.content = [MagicMock(text='{"result": "ok"}')]
            mock_response.usage = MagicMock(
                input_tokens=100,
                output_tokens=50,
                cache_creation_input_tokens=80,
                cache_read_input_tokens=0,
            )
            provider._client.messages.create = AsyncMock(return_value=mock_response)

            # System prompt > 1024 chars
            big_system = "You are an evaluator. " * 100  # ~2200 chars

            messages = [
                LLMMessage(role="system", content=big_system),
                LLMMessage(role="user", content="Evaluate this."),
            ]

            await provider._generate(messages, temperature=0.0, max_tokens=500)

            # Check that messages.create was called with structured system block
            call_kwargs = provider._client.messages.create.call_args[1]
            system_arg = call_kwargs["system"]

            # Should be a list (structured format) with cache_control
            assert isinstance(system_arg, list), "Large system prompt should use structured format"
            assert system_arg[0]["type"] == "text"
            assert system_arg[0]["cache_control"] == {"type": "ephemeral"}

    @pytest.mark.asyncio
    async def test_small_system_prompt_no_cache(self):
        """System prompts < 1024 chars should be sent as plain string (no caching overhead)."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            from api.llm.providers.claude import ClaudeProvider

            provider = ClaudeProvider(api_key="test-key")

            mock_response = MagicMock()
            mock_response.content = [MagicMock(text="ok")]
            mock_response.usage = MagicMock(
                input_tokens=20, output_tokens=5,
                cache_creation_input_tokens=0, cache_read_input_tokens=0,
            )
            provider._client.messages.create = AsyncMock(return_value=mock_response)

            messages = [
                LLMMessage(role="system", content="Be helpful."),
                LLMMessage(role="user", content="Hi"),
            ]

            await provider._generate(messages, temperature=0.0, max_tokens=100)

            call_kwargs = provider._client.messages.create.call_args[1]
            system_arg = call_kwargs["system"]

            # Should be a plain string, not a list
            assert isinstance(system_arg, str), "Small system prompt should be plain string"


# ── Token tracking in LLMResponse ────────────────────────────────────


class TestLLMResponseTokenTracking:
    """LLMResponse must include token usage fields."""

    def test_default_token_values(self):
        """New LLMResponse has zero tokens by default."""
        resp = LLMResponse(content="hello")
        assert resp.input_tokens == 0
        assert resp.output_tokens == 0
        assert resp.cache_creation_input_tokens == 0
        assert resp.cache_read_input_tokens == 0
        assert resp.model == ""

    def test_token_values_populated(self):
        """LLMResponse correctly stores token counts."""
        resp = LLMResponse(
            content="result",
            input_tokens=150,
            output_tokens=50,
            cache_creation_input_tokens=100,
            cache_read_input_tokens=0,
            model="claude-sonnet-4-6",
        )
        assert resp.input_tokens == 150
        assert resp.output_tokens == 50
        assert resp.cache_creation_input_tokens == 100
        assert resp.model == "claude-sonnet-4-6"

    @pytest.mark.asyncio
    async def test_claude_populates_token_fields(self):
        """ClaudeProvider._generate populates token fields from Anthropic response."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            from api.llm.providers.claude import ClaudeProvider

            provider = ClaudeProvider(api_key="test-key")

            mock_response = MagicMock()
            mock_response.content = [MagicMock(text="evaluated")]
            mock_response.usage = MagicMock(
                input_tokens=200,
                output_tokens=80,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=150,
            )
            provider._client.messages.create = AsyncMock(return_value=mock_response)

            messages = [LLMMessage(role="user", content="test")]
            result = await provider._generate(messages)

            assert result.input_tokens == 200
            assert result.output_tokens == 80
            assert result.cache_read_input_tokens == 150
            assert result.model == "claude-sonnet-4-6"
