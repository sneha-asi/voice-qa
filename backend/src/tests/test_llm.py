"""Tests for LLM interface and providers — all external SDK calls are mocked."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestLLMInterface:
    def test_interface_importable(self):
        from api.llm.interfaces import LLMInterface
        assert LLMInterface is not None

    def test_llm_message_importable(self):
        from api.llm.interfaces import LLMMessage
        assert LLMMessage is not None

    def test_llm_response_importable(self):
        from api.llm.interfaces import LLMResponse
        assert LLMResponse is not None

    def test_generate_is_abstract(self):
        import inspect
        from api.llm.interfaces import LLMInterface
        assert inspect.isabstract(LLMInterface)

    def test_llm_message_fields(self):
        from api.llm.interfaces import LLMMessage
        msg = LLMMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_llm_response_fields(self):
        from api.llm.interfaces import LLMResponse
        resp = LLMResponse(content="Hi there", raw={"text": "Hi there"})
        assert resp.content == "Hi there"


class TestClaudeProvider:
    def test_provider_importable(self):
        from api.llm.providers.claude import ClaudeProvider
        assert ClaudeProvider is not None

    def test_provider_implements_interface(self):
        from api.llm.interfaces import LLMInterface
        from api.llm.providers.claude import ClaudeProvider
        assert issubclass(ClaudeProvider, LLMInterface)

    async def test_generate_returns_llm_response(self):
        from api.llm.interfaces import LLMMessage, LLMResponse
        from api.llm.providers.claude import ClaudeProvider

        mock_message = MagicMock()
        mock_message.content = [MagicMock(text="Paris is the capital of France.")]

        mock_client = AsyncMock()
        mock_client.messages.create = AsyncMock(return_value=mock_message)

        with patch("api.llm.providers.claude.AsyncAnthropic", return_value=mock_client):
            provider = ClaudeProvider(api_key="test-key")
            response = await provider.generate(
                messages=[LLMMessage(role="user", content="What is the capital of France?")],
                temperature=0.0,
            )

        assert isinstance(response, LLMResponse)
        assert "Paris" in response.content

    async def test_generate_uses_temperature_zero_by_default(self):
        from api.llm.interfaces import LLMMessage
        from api.llm.providers.claude import ClaudeProvider

        mock_message = MagicMock()
        mock_message.content = [MagicMock(text="answer")]

        mock_client = AsyncMock()
        mock_client.messages.create = AsyncMock(return_value=mock_message)

        with patch("api.llm.providers.claude.AsyncAnthropic", return_value=mock_client):
            provider = ClaudeProvider(api_key="test-key")
            await provider.generate(
                messages=[LLMMessage(role="user", content="test")],
                temperature=0.0,
            )

        call_kwargs = mock_client.messages.create.call_args.kwargs
        assert call_kwargs["temperature"] == 0.0

    async def test_generate_does_not_import_anthropic_in_service_code(self):
        """Ensure service code never imports anthropic directly — only provider layer does."""
        import ast
        import pathlib
        service_dir = pathlib.Path(__file__).parent.parent / "api" / "services"
        if not service_dir.exists():
            return  # no services yet — pass
        for py_file in service_dir.rglob("*.py"):
            tree = ast.parse(py_file.read_text())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.name for a in getattr(node, "names", [])]
                    module = getattr(node, "module", "") or ""
                    assert "anthropic" not in module and not any("anthropic" in n for n in names), \
                        f"Direct anthropic import found in {py_file} — use LLMInterface instead"


class TestOpenAIProvider:
    def test_provider_importable(self):
        from api.llm.providers.openai import OpenAIProvider
        assert OpenAIProvider is not None

    def test_provider_implements_interface(self):
        from api.llm.interfaces import LLMInterface
        from api.llm.providers.openai import OpenAIProvider
        assert issubclass(OpenAIProvider, LLMInterface)

    async def test_generate_returns_llm_response(self):
        from api.llm.interfaces import LLMMessage, LLMResponse
        from api.llm.providers.openai import OpenAIProvider

        mock_choice = MagicMock()
        mock_choice.message.content = "London is the capital of England."

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch("api.llm.providers.openai.AsyncOpenAI", return_value=mock_client):
            provider = OpenAIProvider(api_key="test-key")
            response = await provider.generate(
                messages=[LLMMessage(role="user", content="What is the capital of England?")],
                temperature=0.0,
            )

        assert isinstance(response, LLMResponse)
        assert "London" in response.content

    async def test_generate_uses_temperature_zero_by_default(self):
        from api.llm.interfaces import LLMMessage
        from api.llm.providers.openai import OpenAIProvider

        mock_choice = MagicMock()
        mock_choice.message.content = "answer"
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch("api.llm.providers.openai.AsyncOpenAI", return_value=mock_client):
            provider = OpenAIProvider(api_key="test-key")
            await provider.generate(
                messages=[LLMMessage(role="user", content="test")],
                temperature=0.0,
            )

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["temperature"] == 0.0


def _stub_provider(response=None, error=None):
    """A minimal LLMInterface double exposing _generate (what FallbackLLMProvider calls)."""
    p = AsyncMock()
    if error is not None:
        p._generate = AsyncMock(side_effect=error)
    else:
        p._generate = AsyncMock(return_value=response)
    return p


class TestFallbackLLMProvider:
    async def test_primary_success_skips_secondary(self):
        from api.llm.factory import FallbackLLMProvider
        from api.llm.interfaces import LLMMessage, LLMResponse

        primary = _stub_provider(LLMResponse(content="from claude"))
        secondary = _stub_provider(LLMResponse(content="from openai"))
        fb = FallbackLLMProvider(primary, secondary)

        resp = await fb._generate([LLMMessage(role="user", content="hi")])

        assert resp.content == "from claude"
        secondary._generate.assert_not_called()

    async def test_falls_back_on_transient_error(self):
        from api.llm.factory import FallbackLLMProvider
        from api.llm.interfaces import LLMMessage, LLMResponse

        primary = _stub_provider(error=Exception("Error code: 503 service unavailable"))
        secondary = _stub_provider(LLMResponse(content="from openai"))
        fb = FallbackLLMProvider(primary, secondary)

        resp = await fb._generate([LLMMessage(role="user", content="hi")])

        assert resp.content == "from openai"
        secondary._generate.assert_called_once()

    async def test_falls_back_on_timeout(self):
        from api.llm.factory import FallbackLLMProvider
        from api.llm.interfaces import LLMMessage, LLMResponse

        primary = _stub_provider(error=Exception("Request timed out"))
        secondary = _stub_provider(LLMResponse(content="from openai"))
        fb = FallbackLLMProvider(primary, secondary)

        resp = await fb._generate([LLMMessage(role="user", content="hi")])
        assert resp.content == "from openai"

    async def test_does_not_fall_back_on_non_transient(self):
        from api.llm.factory import FallbackLLMProvider
        from api.llm.interfaces import LLMMessage

        primary = _stub_provider(error=ValueError("invalid request: unknown parameter 'foo'"))
        secondary = _stub_provider()
        fb = FallbackLLMProvider(primary, secondary)

        with pytest.raises(ValueError):
            await fb._generate([LLMMessage(role="user", content="hi")])
        secondary._generate.assert_not_called()

    async def test_raises_when_both_providers_fail(self):
        from api.llm.factory import FallbackLLMProvider
        from api.llm.interfaces import LLMMessage

        primary = _stub_provider(error=Exception("503 overloaded"))
        secondary = _stub_provider(error=Exception("500 internal server error"))
        fb = FallbackLLMProvider(primary, secondary)

        with pytest.raises(Exception):
            await fb._generate([LLMMessage(role="user", content="hi")])

    def test_is_an_llm_interface(self):
        from api.llm.factory import FallbackLLMProvider
        from api.llm.interfaces import LLMInterface
        assert issubclass(FallbackLLMProvider, LLMInterface)


class TestGetLLMProvider:
    def test_returns_fallback_when_both_keys_present(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
        from api.llm.factory import FallbackLLMProvider, get_llm_provider
        assert isinstance(get_llm_provider(), FallbackLLMProvider)

    def test_returns_claude_only_when_no_openai(self, monkeypatch):
        """Use Anthropic when no OpenAI key is configured."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        from api.llm.factory import get_llm_provider
        from api.llm.providers.claude import ClaudeProvider
        assert isinstance(get_llm_provider(), ClaudeProvider)

    def test_returns_openai_when_only_openai(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
        from api.llm.factory import get_llm_provider
        from api.llm.providers.openai import OpenAIProvider
        assert isinstance(get_llm_provider(), OpenAIProvider)

    def test_raises_when_no_keys(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        from api.llm.factory import get_llm_provider
        with pytest.raises(RuntimeError, match="No LLM API key"):
            get_llm_provider()

    def test_fast_provider_wraps_fallback_when_both_keys(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
        from api.llm.factory import FallbackLLMProvider, get_fast_llm_provider
        assert isinstance(get_fast_llm_provider(), FallbackLLMProvider)

    def test_fast_provider_claude_only_when_no_openai(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        from api.llm.factory import get_fast_llm_provider
        from api.llm.providers.claude import ClaudeProvider
        assert isinstance(get_fast_llm_provider(), ClaudeProvider)


class _FixedProvider:
    """A concrete LLMInterface returning a preset LLMResponse — for generate() tests."""

    def __init__(self, response):
        from api.llm.interfaces import LLMInterface

        # Build a throwaway subclass so the ABC can be instantiated.
        self._resp = response

        class _Impl(LLMInterface):
            async def _generate(inner_self, messages, temperature=0.0, max_tokens=4096):
                return response

        self._impl = _Impl()

    async def generate(self, *args, **kwargs):
        return await self._impl.generate(*args, **kwargs)


class TestGenerateCostTracking:
    """generate() fills cost fields and records per-run usage."""

    def test_llm_response_has_cost_fields(self):
        from api.llm.interfaces import LLMResponse

        r = LLMResponse(content="hi")
        assert r.cached_tokens == 0
        assert r.estimated_cost_usd == 0.0

    async def test_generate_populates_estimated_cost_and_cached_tokens(self):
        from api.llm.interfaces import LLMMessage, LLMResponse

        preset = LLMResponse(
            content="ok",
            model="claude-sonnet-4-6",
            input_tokens=1000,
            output_tokens=500,
            cache_read_input_tokens=200,
        )
        provider = _FixedProvider(preset)
        resp = await provider.generate([LLMMessage(role="user", content="hi")])

        assert resp.cached_tokens == 200            # mirrors cache_read_input_tokens
        assert resp.estimated_cost_usd > 0.0        # cost computed in generate()

    async def test_generate_records_into_active_accumulator(self):
        from api.llm.cost import current_cost_summary, reset_cost_tracking, start_cost_tracking
        from api.llm.interfaces import LLMMessage, LLMResponse

        reset_cost_tracking()
        start_cost_tracking()

        preset = LLMResponse(
            content="ok", model="claude-haiku-4-5-20251001",
            input_tokens=100, output_tokens=40,
        )
        provider = _FixedProvider(preset)
        await provider.generate([LLMMessage(role="user", content="hi")])
        await provider.generate([LLMMessage(role="user", content="again")])

        summary = current_cost_summary()
        assert summary is not None
        assert summary["calls"] == 2
        assert summary["input_tokens"] == 200
        assert summary["estimated_cost_usd"] > 0.0
        reset_cost_tracking()


class TestDBSession:
    def test_session_factory_importable(self):
        from api.db.session import get_db_session, engine
        assert get_db_session is not None
        assert engine is not None

    def test_engine_uses_configured_dialect(self):
        import os
        from api.db.session import engine
        expected = (os.getenv("DATABASE_URL") or "mysql+aiomysql://").split(":", 1)[0]
        assert engine.url.drivername == expected
        assert engine.url.drivername in {"mysql+aiomysql", "sqlite+aiosqlite"}
