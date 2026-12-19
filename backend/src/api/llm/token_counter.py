"""Lightweight token estimation for LLM input budgeting.

Estimates the number of input tokens in a list of ``LLMMessage`` objects
*before* the provider is called, so services can right-size ``max_tokens`` and
predict cost without a network round-trip.

Why a heuristic (not ``anthropic.count_tokens``)
-------------------------------------------------
The newer Anthropic/OpenAI SDKs expose token counting only as a network API
call — which defeats the purpose of a *cheap pre-call check* and would need a
live API key (and mocking) everywhere it's used. English text averages roughly
4 characters per token across both Anthropic and OpenAI BPE tokenizers, so a
``chars / 4`` heuristic plus a small per-message structural overhead is accurate
enough for budgeting and right-sizing. This is deliberately an *estimate*; the
exact, authoritative counts come back on the ``LLMResponse`` after the call
(``input_tokens`` / ``output_tokens``, logged in ``interfaces.py``).
"""
from __future__ import annotations

from api.llm.interfaces import LLMMessage

# Average characters per token for English BPE tokenizers (~3.5–4.5).
_CHARS_PER_TOKEN = 4
# Per-message overhead: role tag + message framing tokens the provider adds.
_PER_MESSAGE_OVERHEAD = 4


def estimate_tokens(messages: list[LLMMessage]) -> int:
    """Estimate the input token count for a list of messages.

    Heuristic: ``(len(role) + len(content)) / 4`` per message, plus a small
    per-message structural overhead. Never makes a network call. Returns a
    non-negative integer (0 for an empty list).
    """
    total = 0
    for m in messages:
        chars = len(m.content or "") + len(m.role or "")
        total += (chars // _CHARS_PER_TOKEN) + _PER_MESSAGE_OVERHEAD
    return total
