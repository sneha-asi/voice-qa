"""OpenAI LLM provider — fallback evaluator.

This is the ONLY file in the codebase that may import `openai`.
All service code must use LLMInterface, never this module directly.
"""
import logging
import os

from openai import AsyncOpenAI

from api.llm.interfaces import LLMInterface, LLMMessage, LLMResponse

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gpt-4o"


class OpenAIProvider(LLMInterface):
    """OpenAI GPT-4o provider — used as fallback when Claude is unavailable.

    """

    def __init__(self, api_key: str | None = None, model: str = _DEFAULT_MODEL) -> None:
        _key = api_key or os.getenv("OPENAI_API_KEY")
        if not _key:
            raise ValueError("OPENAI_API_KEY is required — set it as an environment variable")
        self._client = AsyncOpenAI(api_key=_key)
        self._model_name = model

    async def _generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Call OpenAI and return a normalised LLMResponse.

        System messages are passed as role=system in the messages list.
        """
        formatted = [{"role": m.role, "content": m.content} for m in messages]

        logger.debug("OpenAIProvider.generate model=%s temperature=%s", self._model_name, temperature)

        response = await self._client.chat.completions.create(
            model=self._model_name,
            messages=formatted,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = response.choices[0].message.content or ""

        # Extract token usage for cost tracking
        usage = response.usage
        return LLMResponse(
            content=content,
            raw=response,
            input_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
            output_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
            model=self._model_name,
        )
