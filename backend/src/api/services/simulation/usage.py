"""Read optional per-response model usage from HTTP agents without storing raw payloads."""

import math

from api.llm.cost import estimate_cost_usd


def record_reply(meter: dict, raw) -> None:
    meter["agent_responses"] = meter.get("agent_responses", 0) + 1
    if not isinstance(raw, dict) or not isinstance(raw.get("usage"), dict):
        return
    usage = raw["usage"]
    amount = usage.get("model_cost_usd")
    if amount is not None:
        if type(amount) not in (int, float) or not 0 <= amount <= 1e6 or not math.isfinite(amount):
            return
    else:
        model = raw.get("model") or usage.get("model")
        prompt = usage.get("input_tokens", usage.get("prompt_tokens"))
        completion = usage.get("output_tokens", usage.get("completion_tokens"))
        cached = usage.get("cache_read_input_tokens", 0)
        write = usage.get("cache_creation_input_tokens", 0)
        if (
            not isinstance(model, str)
            or not model
            or any(
                type(n) is not int or not 0 <= n <= 1_000_000_000 for n in (prompt, completion, cached, write)
            )
        ):
            return
        details = usage.get("prompt_tokens_details")
        if "input_tokens" not in usage and isinstance(details, dict):
            cached = details.get("cached_tokens", 0)
            if type(cached) is not int or not 0 <= cached <= prompt:
                return
            prompt -= cached
        amount = estimate_cost_usd(
            model=model,
            input_tokens=prompt,
            output_tokens=completion,
            cache_read_input_tokens=cached,
            cache_creation_input_tokens=write,
        )
        meter.setdefault("token_usage", []).append(
            dict(
                model=model[:120],
                input_tokens=prompt,
                output_tokens=completion,
                cached_tokens=cached,
                cache_write_tokens=write,
                usd=amount,
            )
        )
    meter["reported_model_calls"] = meter.get("reported_model_calls", 0) + 1
    meter["reported_model_usd"] = round(meter.get("reported_model_usd", 0) + amount, 8)
