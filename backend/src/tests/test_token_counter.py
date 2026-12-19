"""tests for the lightweight token-estimation utility.

estimate_tokens() predicts the input token count for a list of LLMMessages
BEFORE the provider is called, so services can right-size max_tokens and
predict cost without a network round-trip. It is a heuristic (~4 chars/token),
so tests assert ranges and monotonic behaviour rather than exact provider
counts. No real LLM calls, no secrets — pure arithmetic.
"""
from __future__ import annotations

from api.llm.interfaces import LLMMessage
from api.llm.token_counter import estimate_tokens


class TestEstimateTokens:
    def test_empty_list_is_zero(self):
        assert estimate_tokens([]) == 0

    def test_single_message_positive(self):
        msgs = [LLMMessage(role="user", content="Hello there, how are you?")]
        assert estimate_tokens(msgs) > 0

    def test_longer_content_more_tokens(self):
        short = [LLMMessage(role="user", content="hi")]
        long = [LLMMessage(role="user", content="hello " * 200)]
        assert estimate_tokens(long) > estimate_tokens(short)

    def test_multiple_messages_sum(self):
        one = [LLMMessage(role="user", content="hello " * 50)]
        two = [
            LLMMessage(role="user", content="hello " * 50),
            LLMMessage(role="assistant", content="hello " * 50),
        ]
        # Two similar messages should estimate to roughly double the one.
        assert estimate_tokens(two) > estimate_tokens(one)

    def test_roughly_four_chars_per_token(self):
        # 400 chars of content → ~100 tokens, plus small per-message overhead.
        content = "a" * 400
        est = estimate_tokens([LLMMessage(role="user", content=content)])
        assert 90 <= est <= 120

    def test_empty_content_returns_overhead_only(self):
        # An empty message still has structural framing, so > 0 but small.
        est = estimate_tokens([LLMMessage(role="user", content="")])
        assert 0 < est <= 10

    def test_returns_int(self):
        est = estimate_tokens([LLMMessage(role="system", content="You are a judge.")])
        assert isinstance(est, int)
