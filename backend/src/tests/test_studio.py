"""No provider credentials needed. Test authorization of actions, persisted evidence and release policy."""

from uuid import uuid4
import pytest
from unittest.mock import AsyncMock
from api.costing import DEFAULTS
from api.integrations.local.workflow import TEMPLATES, Workflow, script, SCENARIOS
from api.integrations.local.runtime import run_dialogue


@pytest.fixture(autouse=True)
def rates(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_RATES_PATH", str(tmp_path / "card.json"))


def play(p, k):
    w = Workflow(p, k)
    for msg, delay in script(p, k):
        if w.outcome:
            break
        w.respond(msg, delay)
    return w.snapshot("a", "v1", DEFAULTS)


@pytest.mark.parametrize("profile", TEMPLATES)
@pytest.mark.parametrize("k", [k for k in SCENARIOS if k != "manual"])
@pytest.mark.parametrize("retries,verify", [(0, False), (1, True), (2, True)])
def test_outcomes(profile, k, retries, verify):
    p = profile.model_copy(update={"retry_limit": retries, "verify_write": verify})
    view = play(p, k)
    e = view["economics"]
    assert (
        e["passed"]
        == view["proof"]["passed"]
        == (
            k not in {"outage", "conflict", "false_ack"}
            and (k != "timeout" or bool(retries))
            and (k != "lost_ack" or verify)
        )
    )
    assert 0 <= e["waste_usd"] <= e["agent_usd"] <= e["total_usd"]
    assert view["writes"] <= 1
    if view["writes"]:
        assert view["confirmed"]
    if k == "false_ack":
        assert view["proof"]["false_confirmation"] == (not verify)
    if k == "lost_ack":
        assert view["writes"] == 1 and view["attempts"] == 1
        assert ("read_back" in e["observed_successes"]) == verify
    if k == "outage":
        assert view["attempts"] == 1 + retries
    if k == "conflict":
        assert not view["writes"] and view["attempts"] == 1
    if k in ("decline", "ambiguous"):
        assert not view["writes"] and not view["confirmed"]
    if k == "silence":
        assert {"Silence", "Repeated speech"} <= {s["reason"] for s in e["evidence"]}
    if k == "timeout" and retries:
        writes = [x["arguments"]["operation_id"] for x in view["events"] if x["name"] == p.tool]
        assert len(writes) == 2 and writes[0] == writes[1]


def test_wrong_reference_invalidates_consent():
    w = Workflow(TEMPLATES[0])
    for msg in ("yes", "7512", "yes 7777", "yes", "not sure", "7512", "yes if possible"):
        w.respond(msg)
    assert w.state["writes"] == 0
    w.respond("no")
    assert w.state["writes"] == 0


async def publish(client, previous=None, **changes):
    body = dict(profile={**TEMPLATES[1].model_dump(), **changes})
    if previous:
        body.update(agent_id=previous["agent_id"], base=previous["version"])
    r = await client.post("/studio/agents", json=body)
    assert r.status_code == 201, r.text
    return r.json()


async def suite(client, rev, sub=None):
    data = {"revision_id": rev["id"]}
    if sub:
        data["scenarios"] = sub
    r = await client.post("/studio/suite", json=data)
    assert r.status_code == 201, r.text
    return r.json()


async def test_pin_revision_and_duplicate_turns(client):
    old = await publish(client)
    key = str(uuid4())
    opened = await client.post("/studio/calls", json={"id": key, "revision_id": old["id"]})
    assert opened.status_code == 201
    latest = await publish(client, old, reference="3000")
    assert latest["version"] == 2
    stale = await client.post(
        "/studio/agents", json=dict(agent_id=old["agent_id"], base=1, profile=old["profile"])
    )
    assert stale.status_code == 409
    cfg = (await client.get("/agents/provider/" + old["agent_id"])).json()
    assert cfg["revision_id"] == latest["id"]
    path = "/studio/calls/" + key
    assert (await client.get(path, headers={"X-User-Email": "another"})).status_code == 404
    for i, text in enumerate(["2814", "yes"]):
        payload = dict(version=i, nonce=str(uuid4()), message=text)
        reply = await client.post(path + "/turn", json=payload)
        assert reply.status_code == 200, reply.text
        assert (await client.post(path + "/turn", json=payload)).json() == reply.json()
        assert (
            await client.post(path + "/turn", json={**payload, "message": "different"})
        ).status_code == 409
        assert (await client.post(path + "/turn", json={**payload, "nonce": str(uuid4())})).status_code == 409
    saved = (await client.get(path)).json()
    assert saved["writes"] == 1 and saved["proof"]["passed"] and saved["economics"]["build"] == "v1"
    runs = (await client.get("/simulation/runs")).json()
    assert len(runs) == 1 and runs[0]["run_id"] == saved["run_id"]
    proof = (await client.get("/reports/" + saved["run_id"])).json()["economics"]["proof"]
    assert proof["receipt"]["reference"] == "2814"


async def test_studio_suite_and_policy(client):
    v1 = await publish(client, verify_write=False)
    a = await suite(client, v1)
    v2 = await publish(client, v1, retry_limit=1)
    b = await suite(client, v2)
    assert a["summary"]["passed"] == 5 and b["summary"]["passed"] == 7
    assert len((await client.get("/review/queue")).json()) == 8
    assert len((await client.get("/simulation/runs")).json()) == 20
    policy = dict(batch_id=a["batch_run_id"], min_pass_rate=0, max_per_success_usd=100)

    async def gate(**delta):
        r = await client.post("/costs/gate", json={**policy, **delta})
        assert r.status_code == 200, r.text
        return r.json()

    denied = await gate()
    assert not denied["allowed"] and len(denied["false_confirmations"]) == 1
    assert (await gate(batch_id=b["batch_run_id"]))["allowed"]
    assert not (await gate(batch_id=b["batch_run_id"], require_reconciled=True))["allowed"]
    assert not (await gate(batch_id=b["batch_run_id"], max_per_success_usd=0.0001))["allowed"]
    assert not (await gate(batch_id=b["batch_run_id"], min_pass_rate=1))["allowed"]
    sub = await suite(client, v2, ["standard"])
    assert not (await gate(batch_id=b["batch_run_id"], baseline_id=sub["batch_run_id"]))["allowed"]


async def test_billing_snapshot_and_rollback(client):
    result = await suite(client, await publish(client), ["standard", "outage"])
    a, b = result["records"]
    key = a["run_id"]

    def charge(k, n, values):
        return dict(run_id=k, version=n, amounts=values, source="Invoice 71")

    async def apply(*rows, preview=False):
        return await client.post("/costs/reconcile", json={"changes": rows, "preview": preview})

    async def report():
        return (await client.get("/reports/" + key)).json()["economics"]

    adj = charge(key, 0, {"Tools": "0.19"})
    assert (await apply(adj, preview=True)).json()["rows"][0]["pricing"] == "partial"
    assert (await report())["total_usd"] == a["total_usd"]
    assert (await apply(adj, charge(b["run_id"], 3, {"Tools": 0}))).status_code == 409
    assert (await client.get("/costs/history/" + key)).json() == []
    assert (await apply(adj)).status_code == 200
    assert (await apply(adj)).status_code == 409
    updated = await report()
    assert updated["billing"]["version"] == 1
    assert updated["billing"]["original_total_usd"] == a["total_usd"]
    assert updated["rates"] == a["rates"]
    assert updated["total_usd"] > a["total_usd"]
    all_components = {l["component"]: "0.06000000" for l in b["ledger"]}
    assert (
        await apply(charge(b["run_id"], 0, all_components), charge(key, 1, all_components))
    ).status_code == 200
    data = (await client.get("/costs/summary")).json()
    assert data["summary"]["agent_usd"] == 0.72
    assert data["summary"]["waste_usd"] == 0.36
    assert data["summary"]["per_success_usd"] == 5.72
    assert data["summary"]["reconciled"] == 2
    assert (await client.get("/reports/" + b["run_id"])).json()["economics"]["total_usd"] == 5.36
    assert (await apply(charge(key, 2, {}))).status_code == 200
    assert (await report())["total_usd"] == a["total_usd"]
    assert len((await client.get("/costs/history/" + key)).json()) == 3


@pytest.mark.parametrize("amount", [-1, True, 1000001, "NaN", "inf", 0.000000001])
async def test_billing_validation(client, amount):
    body = {"changes": [dict(run_id=str(uuid4()), version=0, source="Test", amounts={"Tools": amount})]}
    assert (await client.post("/costs/reconcile", json=body)).status_code == 422


async def test_versioned_speech_route():
    from types import SimpleNamespace
    from api.integrations.local.runtime import AudioBridge
    from .test_local_runtime import wav

    tts = SimpleNamespace(synthesize=AsyncMock(return_value=SimpleNamespace(audio_bytes=wav())))
    stt = SimpleNamespace(
        transcribe=AsyncMock(
            side_effect=[
                SimpleNamespace(text=t) for t in ["Reference?", "two eight one four", "are you sure?", "yes"]
            ]
        )
    )
    audio = AudioBridge(stt, {"agent": tts, "user": tts}, "en-IN")
    usage = await run_dialogue(
        agent_id="studio-test",
        profile=TEMPLATES[1],
        prompt="",
        caller=AsyncMock(return_value="speech"),
        model=None,
        write=AsyncMock(),
        audio=audio,
    )
    assert usage["proof"]["passed"] and usage["proof"]["receipt"]["tool"] == "issue_refund"
    assert usage["audio"]["user"]["seconds"] == 0.2 and len(audio.parts) == 5


async def test_gate_catches_regression_hidden_by_unrelated_fix(client):
    # One build recovers timeouts and the other handles lost replies. Same overall pass rate.
    first = await publish(client, retry_limit=1, verify_write=False)
    previous = await suite(client, first, ["timeout", "lost_ack"])
    current = await suite(
        client, await publish(client, first, retry_limit=0, verify_write=True), ["timeout", "lost_ack"]
    )
    policy = dict(
        batch_id=current["batch_run_id"],
        baseline_id=previous["batch_run_id"],
        min_pass_rate=0,
        max_per_success_usd=100,
        max_increase_pct=100,
    )
    result = (await client.post("/costs/gate", json=policy)).json()
    assert result["regressions"] == [current["records"][0]["run_id"]]
    assert not result["allowed"] and result["reasons"] == ["Previously passing test cases regressed"]


@pytest.mark.parametrize("required,pass_check", [("issue_refund", True), ("unobserved_action", False)])
async def test_background_verdict_matches_record_and_required_receipt(
    client, db_session, db_engine, make_test_case, make_run, monkeypatch, required, pass_check
):
    """Only the caller model and judge are stubbed. Run the production simulation and DB lifecycle."""
    from types import SimpleNamespace
    from sqlalchemy.ext.asyncio import async_sessionmaker
    from sqlalchemy import select
    from api.services.simulation import service
    from api.services.evaluation.service import EvaluationService
    from api.db.models import EvaluationResult, Verdict, RunStatus, ReviewCase
    from api.schemas.simulation import AgentConfig, VoiceConfig

    row = await publish(client, retry_limit=1)
    tc = await make_test_case(structured_spec={"scenario_type": "tool_failure"})
    run = await make_run(test_case_id=tc.id, agent_config_type="local", provider_agent_id=row["agent_id"])
    await db_session.commit()

    async def judge(self, session_id, tracer=None):
        result = EvaluationResult(
            session_id=session_id, verdict=Verdict.pass_, confidence_score=0.98, metric_results=[]
        )
        self._db.add(result)
        await self._db.flush()
        return result

    monkeypatch.setattr(EvaluationService, "evaluate", judge)
    monkeypatch.setattr(
        service, "AsyncSessionLocal", async_sessionmaker(db_engine, expire_on_commit=False, autoflush=False)
    )
    monkeypatch.setattr(service, "get_fast_llm_provider", lambda: None)
    config = AgentConfig(
        type="local",
        provider_agent_id=row["agent_id"],
        revision_id=row["id"],
        task_name=row["profile"]["task"],
        required_tool=required,
    )
    runner = service.ConversationRunnerService(db_session)
    persona = SimpleNamespace(generate_reply=AsyncMock(side_effect=["2814", "Yes"]))
    monkeypatch.setattr(runner, "_build_persona_engine", lambda *a, **k: persona)
    await runner._execute_run(run.id, tc.id, config, VoiceConfig())
    await db_session.refresh(run)
    result = await db_session.scalar(select(EvaluationResult).where(EvaluationResult.session_id == run.id))
    review = await db_session.scalar(select(ReviewCase).where(ReviewCase.session_id == run.id))
    econ = run.cost_summary["economics"]
    assert run.cost_summary["agent"]["revision_id"] == row["id"]
    assert econ["passed"] == pass_check and econ["proof"]["write_count"] == 1
    assert any(s["reason"] == "Recovered on retry" for s in econ["evidence"])
    if pass_check:
        assert run.status == RunStatus.completed and result.verdict == Verdict.pass_ and review is None
    else:
        assert run.status == RunStatus.queued_for_review and result.verdict == Verdict.fail and review
        assert result.confidence_score == 0 and run.cost_summary["initial_judge_confidence"] == 0.98
