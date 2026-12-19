"""LLM provider factory — returns the configured provider based on available API keys.

Runtime fallback chain. When BOTH provider keys are configured,
get_llm_provider() returns a FallbackLLMProvider that tries Claude first and
transparently fails over to OpenAI on a transient error (429 / 503 / timeout).
When only one key is set, the bare provider is returned (no fallback possible).
"""
import logging
import os

from api.llm.interfaces import LLMInterface, LLMMessage, LLMResponse
from api.llm.providers.claude import ClaudeProvider
from api.llm.providers.openai import OpenAIProvider

logger = logging.getLogger(__name__)

# Extra keywords (beyond LLMInterface._is_retryable) that justify failing over
# to the secondary provider — connection drops and timeouts mean the primary is
# unreachable, exactly when the fallback earns its keep.
_FALLBACK_KEYWORDS = ("timeout", "timed out", "connection", "unavailable")


class FallbackLLMProvider(LLMInterface):
    """Wraps a primary + secondary provider with transparent failover.

    The primary is tried first. If it fails with a transient error (rate limit,
    5xx, timeout, connection drop), the secondary handles the call instead and a
    warning is logged so traces show which provider answered. Non-transient
    errors (e.g. a malformed request) propagate without wasting a fallback call.

    This subclasses LLMInterface and implements _generate(), so the inherited
    generate() still provides the 3-attempt exponential backoff AND the
    token logging around the whole chain — the wrapped providers' _generate() is
    called directly to avoid nesting a second layer of retries.
    """

    def __init__(
        self,
        primary: LLMInterface,
        secondary: LLMInterface,
        *,
        primary_name: str = "claude",
        secondary_name: str = "openai",
    ) -> None:
        self._primary = primary
        self._secondary = secondary
        self._primary_name = primary_name
        self._secondary_name = secondary_name

    def _should_fallback(self, exc: Exception) -> bool:
        if self._is_retryable(exc):
            return True
        exc_str = str(exc).lower()
        return any(kw in exc_str for kw in _FALLBACK_KEYWORDS)

    async def _generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        try:
            return await self._primary._generate(messages, temperature, max_tokens)
        except Exception as exc:
            if not self._should_fallback(exc):
                raise
            logger.warning(
                "Primary LLM (%s) failed transiently — falling back to %s: %s",
                self._primary_name, self._secondary_name, exc,
            )
            response = await self._secondary._generate(messages, temperature, max_tokens)
            logger.info("LLM call handled by fallback provider (%s)", self._secondary_name)
            return response


def _build_provider(anthropic_key: str | None, openai_key: str | None, *, model: str | None = None) -> LLMInterface | None:
    """Return the best provider for the given keys, or None if neither is set.

    With both keys → FallbackLLMProvider(Claude → OpenAI). With one key → that
    provider only. The optional `model` overrides the Claude model (used for the
    fast/low-latency path).
    """
    if anthropic_key:
        primary = (
            ClaudeProvider(api_key=anthropic_key, model=model)
            if model
            else ClaudeProvider(api_key=anthropic_key)
        )
        if openai_key:
            return FallbackLLMProvider(primary, OpenAIProvider(api_key=openai_key))
        return primary
    if openai_key:
        return OpenAIProvider(api_key=openai_key)
    return None


def get_llm_provider() -> LLMInterface:
    """Return the configured LLM provider.

    Priority: Claude (primary) -> OpenAI (fallback). When both keys are present
    the result is a FallbackLLMProvider that fails over on transient errors.
    Raises RuntimeError if no API key is configured.
    """
    provider = _build_provider(os.getenv("ANTHROPIC_API_KEY"), os.getenv("OPENAI_API_KEY"))
    if provider is None:
        raise RuntimeError(
            "No LLM API key configured. Set ANTHROPIC_API_KEY or OPENAI_API_KEY."
        )
    return provider


def get_fast_llm_provider() -> LLMInterface:
    """Return a fast LLM provider optimised for low-latency persona simulation.

    Uses claude-haiku-4-5 which is ~5x faster than Sonnet for short turns.
    Voice simulation (CallerAgent) needs sub-3s LLM latency to reply before
    the voice agent's silence timer fires. When OpenAI is also configured it is
    wrapped as a transparent fallback. Falls back to the standard
    provider if Haiku is unavailable.
    """
    provider = _build_provider(
        os.getenv("ANTHROPIC_API_KEY"),
        os.getenv("OPENAI_API_KEY"),
        model="claude-haiku-4-5-20251001",
    )
    if provider is None:
        return get_llm_provider()
    return provider
