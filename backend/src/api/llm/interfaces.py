"""Abstract LLM interface — all service code must use this, never SDK imports directly.

Retry policy: 3 attempts with exponential backoff (1s → 2s → 4s)
on transient 429 / 503 errors.
"""
import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from api.llm.cost import estimate_cost_usd, record_usage

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_BACKOFF_SECONDS = [1, 2, 4]


class LLMMessage(BaseModel):
    """A single message in a conversation with an LLM."""
    role: str  # "system" | "user" | "assistant"
    content: str


class LLMResponse(BaseModel):
    """Normalised response from any LLM provider.

    Token tracking fields added for cost monitoring.
    `cached_tokens` + `estimated_cost_usd` added; both are populated by
    `LLMInterface.generate()` (not the providers) so the math is uniform across
    Claude, OpenAI, and the fallback wrapper.
    """
    content: str
    raw: Any = None
    # Token usage tracking
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0  # tokens written to cache (Anthropic)
    cache_read_input_tokens: int = 0       # tokens read from cache (Anthropic)
    model: str = ""
    # Cost tracking — filled in by generate(), not the providers
    cached_tokens: int = 0                 # tokens served from cache (= cache_read)
    estimated_cost_usd: float = 0.0        # estimated USD cost of this single call


class LLMInterface(ABC):
    """Abstract base class every LLM provider must implement.

    Usage in service code:
        provider: LLMInterface = ClaudeProvider(api_key=os.getenv("ANTHROPIC_API_KEY"))
        response = await provider.generate(messages, temperature=0.0)
    """

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Generate with automatic retry on transient errors.

        Retries up to 3 times with exponential backoff: 1s → 2s → 4s.
        """
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                response = await self._generate(messages, temperature, max_tokens)
                # derive cached-token count + estimated cost here (once,
                # uniformly for every provider), then fold into the per-run total.
                response.cached_tokens = response.cache_read_input_tokens
                response.estimated_cost_usd = estimate_cost_usd(
                    model=response.model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    cache_creation_input_tokens=response.cache_creation_input_tokens,
                    cache_read_input_tokens=response.cache_read_input_tokens,
                )
                record_usage(response)
                # Log token usage for cost tracking
                if response.input_tokens or response.output_tokens:
                    cache_info = ""
                    if response.cache_read_input_tokens:
                        cache_info = f" cache_read={response.cache_read_input_tokens}"
                    elif response.cache_creation_input_tokens:
                        cache_info = f" cache_created={response.cache_creation_input_tokens}"
                    logger.info(
                        "LLM tokens: model=%s in=%d out=%d%s cost=$%.6f",
                        response.model, response.input_tokens,
                        response.output_tokens, cache_info,
                        response.estimated_cost_usd,
                    )
                return response
            except Exception as exc:
                last_exc = exc
                if attempt < _MAX_RETRIES - 1 and self._is_retryable(exc):
                    delay = _BACKOFF_SECONDS[attempt]
                    logger.warning(
                        "LLM call failed (attempt %d/%d), retrying in %ds: %s",
                        attempt + 1, _MAX_RETRIES, delay, exc,
                    )
                    await asyncio.sleep(delay)
                else:
                    raise
        raise last_exc  # unreachable but satisfies type checker

    @abstractmethod
    async def _generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Provider-specific generation — implemented by each provider."""

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        """Check if an exception is transient (429 rate limit, 5xx server error)."""
        exc_str = str(exc).lower()
        # Check for common transient HTTP status codes in exception messages
        if any(code in exc_str for code in ("429", "500", "502", "503", "529")):
            return True
        # Check for common transient error keywords
        if any(kw in exc_str for kw in ("rate limit", "overloaded", "temporarily")):
            return True
        return False
