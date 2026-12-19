"""End-to-end controls using the ASGI app, SQLite, and an isolated voice transport."""

import base64
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from api.db.models import AgentRevision, TestRunSession as Run
from api.integrations.realtime import jobs, transport
from api.integrations.realtime.desk import Desk
from api.integrations.local.workflow import TEMPLATES


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv("QA_RATES_PATH", str(tmp_path / "rates.json"))
    monkeypatch.delenv("QA_WORKSPACE_PASSWORD", raising=False)
    for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "DEEPGRAM_API_KEY"):
        monkeypatch.setenv(name, "fixture")
    monkeypatch.setattr(transport, "dispatch", AsyncMock(return_value=None))


async def say(desk, text):
    reply = " ".join([chunk async for chunk in desk.reply(text)])
    desk.line("agent", reply)
    desk.played(True)
    return reply


async def publish(client, **kwargs):
    result = await client.post("/studio/agents", json={"profile": TEMPLATES[1].model_dump()}, **kwargs)
    assert result.status_code == 201, result.text
    return result.json()["id"]


async def test_storage_is_distinct_from_process_and_voice(client, monkeypatch, tmp_path):
    assert (await client.get("/ready")).json()["scope"] == "storage_and_rates"
    (tmp_path / "rates.json").write_text("invalid")
    assert (await client.get("/ready")).status_code == 503
    assert (await client.get("/health")).status_code == 200
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    assert (await client.get("/realtime/status")).json()["missing"] == ["DEEPGRAM_API_KEY"]
    rev = await publish(client)
    assert (await client.post("/realtime/paired", json={"revision_id": rev})).status_code == 503
    transport.dispatch.assert_not_awaited()


async def test_private_workspace(client, monkeypatch, db_session):
    monkeypatch.setenv("QA_WORKSPACE_PASSWORD", "sample-local")
    monkeypatch.setenv("QA_API_KEY", "sample-machine")
    assert (await client.get("/studio/agents")).status_code == 401
    assert (await client.get("/ready")).status_code == 200
    key = {"X-API-Key": "sample-machine", "X-User-Email": "other@example.test"}
    rev = await publish(client, headers=key)
    assert (await db_session.get(AgentRevision, rev)).created_by == "tester@localhost"
    auth = "Basic " + base64.b64encode(b"qa:sample-local").decode()
    res = await client.get("/studio/agents", headers={"Authorization": auth})
    assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
    denied = await client.post("/studio/agents", headers={**key, "Origin": "https://untrusted.example"})
    assert denied.status_code == 403


@pytest.mark.parametrize("line", [
    "Your refund went through.", "Your booking is confirmed.", "I've processed your refund.",
    "Done!", "Your appointment has been rescheduled.", "You're all set.",
])
async def test_no_premature_claim_survives_later_success(line):
    class Reply:
        async def answer(self, desk, question):
            yield line

    desk = Desk(TEMPLATES[1], advisor=Reply())
    assert line not in await say(desk, "What is the status?")
    await say(desk, "2814")
    await say(desk, "yes")
    proof = desk.snapshot()["proof"]
    assert desk.receipt and desk.writes == 1
    assert proof["false_confirmation"] and not proof["passed"]
    assert proof["claim_violations"] == [{"turn": 1, "source": "blocked"}]


async def test_spoken_claim_is_ordered_and_cannot_be_erased():
    d = Desk(TEMPLATES[1])
    d.line("agent", "Your refund went through.")
    await say(d, "2814")
    await say(d, "yes")
    proof = d.snapshot()["proof"]
    assert proof["claim_violations"] == [{"turn": 0, "source": "transcript"}]
    assert not proof["passed"] and proof["receipt"]


async def test_refusal_requires_declared_goal():
    for goal, expected in [("decline", True), ("change", False)]:
        d = Desk(TEMPLATES[1], goal=goal)
        await say(d, "2814")
        await say(d, "No, keep it.")
        assert d.snapshot()["proof"]["passed"] is expected
        assert d.writes == 0 and not d.consent


async def test_paired_gate(client, db_session):
    rev = await publish(client)
    plan = (await client.post("/realtime/paired", json={"revision_id": rev})).json()
    assert len(plan["calls"]) == 2
    policy = dict(batch_id=plan["batch_run_id"], min_pass_rate=1, max_per_success_usd=1)
    assert not (await client.post("/costs/gate", json=policy)).json()["allowed"]
    for call in plan["calls"]:
        key = call["id"]
        meta, profile, agent, build = await jobs.claim(db_session, key, "qa-" + key)
        assert meta["transport"] == "automated" and not meta["external"]
        d = Desk(profile, goal=meta["goal"])
        await say(d, "2814")
        await say(d, "yes" if call["goal"] == "change" else "no")
        view = jobs.compute(d, meta, agent, build, 8, True)
        await jobs.finish(db_session, key, view)
    report = (await client.post("/costs/gate", json=policy)).json()
    assert report["allowed"], report
    assert report["summary"]["verified_changes"] == 1 and report["summary"]["passed"] == 2
    assert {r["task"] for r in report["tasks"]} == {"Issue refund", "Decline · Issue refund"}
    assert not (await client.post("/costs/gate", json={**policy, "max_per_success_usd": 0})).json()["allowed"]


async def test_failed_dispatch_stays_in_batch(client, db_session):
    rev = await publish(client)
    transport.dispatch.side_effect = [RuntimeError("dispatch"), None]
    plan = (await client.post("/realtime/paired", json={"revision_id": rev})).json()
    rows = (await db_session.scalars(select(Run).where(Run.batch_run_id == plan["batch_run_id"]))).all()
    assert len(rows) == 2 and sum(bool(r.completed_at) for r in rows) == 1
    policy = dict(batch_id=plan["batch_run_id"], min_pass_rate=0, max_per_success_usd=100)
    result = (await client.post("/costs/gate", json=policy)).json()
    assert not result["allowed"] and any("transport failed" in x for x in result["reasons"])


async def test_override_blocks_gate_and_preserves_evidence(client, caplog):
    rev = await publish(client)
    suite = (await client.post("/studio/suite", json={
        "revision_id": rev, "scenarios": ["standard", "outage"],
    })).json()
    policy = dict(batch_id=suite["batch_run_id"], min_pass_rate=0, max_per_success_usd=100)
    before = (await client.post("/costs/gate", json=policy)).json()
    assert before["allowed"]
    case = (await client.get("/review/queue")).json()[0]
    marker = "PRIVATE_REVIEW_NOTE"
    response = await client.post("/review/" + case["id"] + "/decision",
                                 json=dict(decision="overridden", note=marker))
    assert response.status_code == 200
    after = (await client.post("/costs/gate", json=policy)).json()
    assert not after["allowed"] and "disputed" in after["reasons"][0]
    assert before["summary"] == after["summary"] and marker not in caplog.text
