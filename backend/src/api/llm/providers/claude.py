"""Anthropic Claude LLM provider — primary evaluator.

This is the ONLY file in the codebase that may import `anthropic`.
All service code must use LLMInterface, never this module directly.

Prompt caching enabled via cache_control on system messages.
Anthropic caches the system prompt prefix for 5 minutes. Subsequent calls
with the same prefix are ~90% cheaper and ~2x faster. This dramatically
reduces cost for evaluation runs (6+ LLM calls with identical system prompts)
and persona simulation (20+ calls per conversation with identical system prompt).
"""
import logging
import os

from anthropic import AsyncAnthropic

from api.llm.interfaces import LLMInterface, LLMMessage, LLMResponse

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "claude-sonnet-4-6"

# Minimum system prompt length (in chars) to bother caching.
# Anthropic requires at least 1024 tokens for caching to activate —
# ~4000 chars is a safe approximation.
_MIN_CACHE_CHARS = 1024


class ClaudeProvider(LLMInterface):
    """Anthropic Claude provider via the async Anthropic SDK.

    Prompt caching via cache_control on system messages.

    How caching works:
    - System prompt is sent as a structured content block with cache_control
    - First call creates the cache (cache_creation_input_tokens > 0)
    - Subsequent calls within 5 min read from cache (cache_read_input_tokens > 0)
    - Token tracking fields populated on every response for cost monitoring
    """

    def __init__(self, api_key: str | None = None, model: str = _DEFAULT_MODEL) -> None:
        _key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not _key:
            raise ValueError("ANTHROPIC_API_KEY is required — set it as an environment variable")
        self._client = AsyncAnthropic(api_key=_key)
        self._model = model

    async def _generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Call Claude and return a normalised LLMResponse.

        System messages are extracted and passed via the Anthropic `system` parameter.
        System prompt gets cache_control for prompt caching when long enough.
        """
        system_parts = [m.content for m in messages if m.role == "system"]
        chat_messages = [
            {"role": m.role, "content": m.content}
            for m in messages if m.role != "system"
        ]

        kwargs: dict = dict(
            model=self._model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=chat_messages,
        )

        if system_parts:
            system_text = "\n\n".join(system_parts)

            if len(system_text) >= _MIN_CACHE_CHARS:
                # Enable prompt caching for large system prompts.
                # The cache_control block tells Anthropic to cache this prefix.
                kwargs["system"] = [
                    {
                        "type": "text",
                        "text": system_text,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                kwargs["system"] = system_text

        logger.debug(
            "ClaudeProvider.generate model=%s temperature=%s cached=%s",
            self._model, temperature,
            len(system_parts[0]) >= _MIN_CACHE_CHARS if system_parts else False,
        )
        response = await self._client.messages.create(**kwargs)
        content = response.content[0].text

        # Extract token usage from response for cost tracking
        usage = response.usage
        return LLMResponse(
            content=content,
            raw=response,
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
            cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0),
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0),
            model=self._model,
        )
