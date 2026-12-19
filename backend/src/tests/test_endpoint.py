"""Contract tests for the configured agent. All traffic stays in process."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from api.integrations import endpoint
from api.integrations.local.runtime import catalog, run_dialogue, settings
from api.costing import price, DEFAULTS


@pytest.fixture
def sandbox(monkeypatch):
    monkeypatch.setenv("QA_AGENT_URL", "https://sandbox.example/qa")
    monkeypatch.setenv("QA_AGENT_TOKEN", "private-token")

    def setup(handler):
        monkeypatch.setattr(
            endpoint, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )

    return setup


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://remote.example",
        "https://api:pass@test.example",
        "https://test.example/?key=secret",
        "file:///tmp",
        "ftp://localhost",
    ],
)
def test_invalid_url_hidden(monkeypatch, url):
    monkeypatch.setenv("QA_AGENT_URL", url)
    assert endpoint.ENDPOINT not in {x["id"] for x in catalog()}
    with pytest.raises(LookupError):
        settings(endpoint.ENDPOINT)


async def test_external_usage_and_receipt(sandbox):
    calls = []

    def agent(req):
        assert req.headers["authorization"] == "Bearer private-token"
        i = len(calls)
        assert req.headers["idempotency-key"] == f"abc:{i}"
        body = json.loads(req.content)
        assert body == dict(session_id="abc", turn_index=i, message=["Book a bike", "Yes"][i])
        calls.append(body)
        resp = [
            dict(message="Confirm?", is_terminal=False, usage={"model_cost_usd": 0.03}),
            dict(
                message="Booked.",
                is_terminal=True,
                tool_calls=[dict(name="book", output={"ok": True, "receipt": "test-1"}, duration_ms=40)],
            ),
        ][i]
        return httpx.Response(200, json=resp)

    sandbox(agent)
    assert endpoint.ENDPOINT in {x["id"] for x in catalog()}
    assert "private-token" not in str(settings(endpoint.ENDPOINT))
    turns, events = [], []

    async def write(role, text, tools, latency):
        turns.append(dict(role=role, message=text, turn_index=len(turns)))
        events.extend(tools)

    usage = await run_dialogue(
        agent_id=endpoint.ENDPOINT,
        session_id="abc",
        prompt="",
        caller=AsyncMock(side_effect=["Book a bike", "Yes"]),
        model=None,
        write=write,
    )
    assert len(calls) == 2 and len(turns) == 5 and usage["tool_attempts"] == 1
    assert usage["outcome"] == "conversation_ended" and events[0]["output"]["receipt"] == "test-1"
    assert usage["reported_model_calls"] == 1 and usage["agent_responses"] == 2
    priced = price(
        turns=turns,
        events=events,
        usage=usage,
        remote=usage["external"],
        rates=DEFAULTS,
        agent="test",
        mode="text",
        task="book",
        verdict="pass",
        required_tool="book",
    )
    ledger = {x["component"]: x for x in priced["ledger"]}
    assert priced["passed"] and ledger["Language model"]["usd"] == 0.03
    assert ledger["Model estimate"]["usd"] > 0 and ledger["Tools"]["usd"] == DEFAULTS["tool_call"]


@pytest.mark.parametrize(
    "kind", ["redirect", "timeout", "missing", "malformed", "large", "invalid", "upstream"]
)
async def test_turn_failure_no_retry(sandbox, kind):
    requests = []

    def agent(req):
        requests.append(req)
        if kind == "redirect":
            return httpx.Response(307, headers={"Location": "https://other.example"})
        if kind == "timeout":
            raise httpx.ReadTimeout("timeout")
        if kind == "large":
            return httpx.Response(200, content=b"x" * 150000)
        if kind == "invalid":
            return httpx.Response(
                200,
                json={
                    "message": "yes",
                    "is_terminal": True,
                    "tool_calls": [{"name": "tool", "output": {"ok": "false"}}],
                },
            )
        if kind == "upstream":
            return httpx.Response(503, text="private-token")
        if kind == "malformed":
            return httpx.Response(200, text="plain")
        return httpx.Response(200, json={"message": "ok"})

    sandbox(agent)
    with pytest.raises(RuntimeError) as err:
        await endpoint.send_turn("abc", 3, "test")
    assert "private-token" not in str(err.value)
    assert len(requests) == 1
