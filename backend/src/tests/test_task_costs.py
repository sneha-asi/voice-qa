"""Exercise a complete local run with deterministic caller and judge responses."""

from unittest.mock import AsyncMock
from sqlalchemy.ext.asyncio import async_sessionmaker

from api.costing import DEFAULTS
from api.db.models import RunStatus
from api.schemas.simulation import AgentConfig, VoiceConfig
from api.services.simulation import service
from api.services.evaluation import service as grading


async def test_card_updates(client, tmp_path, monkeypatch):
    monkeypatch.setenv("QA_RATES_PATH", str(tmp_path / "rates.json"))
    assert (await client.get("/costs/rates")).json() == DEFAULTS
    new = dict(DEFAULTS, handoff=9)
    assert (await client.post("/costs/rates", json=new)).json() == new
    assert (await client.post("/costs/rates", json=dict(new, callback=-1))).status_code == 422
    assert (await client.get("/costs/rates")).json() == new


async def test_run_to_report(client, db_engine, db_session, make_run, make_test_case, tmp_path, monkeypatch):
    monkeypatch.setenv("QA_RATES_PATH", str(tmp_path / "card.json"))
    monkeypatch.setattr(service, "AsyncSessionLocal", async_sessionmaker(db_engine, expire_on_commit=False))
    monkeypatch.setattr(service, "get_fast_llm_provider", lambda: AsyncMock())
    monkeypatch.setattr(
        service.PersonaEngine, "generate_reply", AsyncMock(side_effect=["7512", "yes", "please try again"])
    )

    def metric(name):
        return dict(name=name, score=1.0, reasoning="Expected", evidence="", source="test")

    for evaluator, fields in [
        (grading.ConversationEvaluator, grading._CORE_METRICS[:3]),
        (grading.SemanticEvaluator, grading._CORE_METRICS[3:]),
    ]:
        monkeypatch.setattr(
            evaluator, "evaluate", AsyncMock(return_value=([metric(n) for n in fields], "ok"))
        )
    case = await make_test_case(structured_spec={"scenario_type": "tool_failure", "intent": "Reschedule"})
    run = await make_run(
        test_case_id=case.id,
        status=RunStatus.pending,
        agent_config_type="local",
        provider_agent_id="local-service",
        created_by="tester@localhost",
    )
    await db_session.commit()
    key = run.id
    await service.ConversationRunnerService(db_session)._execute_run(
        key, case.id, AgentConfig(type="local", provider_agent_id="local-service", build="b2"), VoiceConfig()
    )
    db_session.expire_all()
    reply = (await client.get("/simulation/runs/" + key)).json()
    assert reply["status"] == "completed"
    cost = reply["cost_summary"]["economics"]
    assert cost["passed"] and cost["agent_usd"] == 0.015 and cost["waste_usd"] == 0.005
    assert cost["task"] == "Reschedule" and cost["build"] == "b2"
    assert len(reply["tool_calls"]) == 3
    report = (await client.get("/reports/" + key)).json()
    assert report["economics"] == cost
    assert (await client.get("/costs/summary?created_by=other")).json()["records"] == []
    summary = (await client.get("/costs/summary?created_by=tester%40localhost")).json()
    assert summary["summary"]["per_success_usd"] == 0.015
    assert summary["records"][0]["run_id"] == key
    assert (await client.get("/review/transcripts?query=confirmed")).json()[0]["run_id"] == key


async def test_two_reference_builds(client, tmp_path, monkeypatch):
    monkeypatch.setenv("QA_RATES_PATH", str(tmp_path / "card.json"))
    ids = []
    for build in ("v1", "v2"):
        result = await client.post(
            "/simulation/reference-suite",
            json={"agent_id": "local-service", "build": build, "retry_once": build == "v2"},
        )
        assert result.status_code == 201
        key = result.json()["batch_run_id"]
        ids.append(key)
        status = (await client.get("/simulation/batch/" + key)).json()
        assert status["completed"] == 5
    data = (await client.get("/costs/summary")).json()
    assert data["summary"]["passed"] == 9
    assert data["summary"]["failure_usd"] == 5
    latest = next(t for t in data["tasks"] if t["build"] == "v2" and "Reschedule" in t["task"])
    assert latest["delta_pass_rate"] == 0.25
    assert latest["delta_per_success_usd"] < 0
    diff = await client.get("/regression/batch/" + ids[1] + "/diff?baseline_batch_id=" + ids[0])
    assert diff.status_code == 200 and len(diff.json()["per_test_case"]) == 5
    assert len((await client.get("/review/queue")).json()) == 1


def test_model_reporting_and_required_tool():
    from api.costing import price
    from api.services.simulation.usage import record_reply

    meter = {}
    record_reply(meter, {"usage": {"model_cost_usd": 0.007}})
    record_reply(meter, {"usage": {"prompt_tokens": 1000, "completion_tokens": 1000}, "model": "gpt-4o"})
    row = price(
        turns=[],
        events=[],
        verdict="pass",
        rates=DEFAULTS,
        agent="external",
        task="Booking",
        mode="text",
        remote=True,
        usage=meter,
        required_tool="book",
    )
    assert row["agent_usd"] == 0.0195
    assert row["passed"] is False
    assert row["waste_usd"] == row["total_usd"]
    assert row["evidence"][0]["tool"] == "book"
    record_reply(meter, {"usage": {"model_cost_usd": -1}})
    assert meter["reported_model_calls"] == 2
