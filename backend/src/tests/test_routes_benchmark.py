"""In-memory tests for benchmarks and prompt history."""

class TestBenchmarks:
    async def test_create_returns_201(self, client):
        resp = await client.post(
            "/benchmarks",
            json={"agent_id": "agent-1", "target_scores": {"overall_confidence": 0.85, "flow_adherence": 0.9}},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["agent_id"] == "agent-1"
        assert body["target_scores"]["overall_confidence"] == 0.85
        assert body["id"]

    async def test_get_latest_benchmark(self, client, make_benchmark):
        await make_benchmark(agent_id="agent-9", target_scores={"overall_confidence": 0.7})
        resp = await client.get("/benchmarks/agent-9")
        assert resp.status_code == 200
        assert resp.json()["target_scores"]["overall_confidence"] == 0.7

    async def test_get_benchmark_none_when_missing(self, client):
        resp = await client.get("/benchmarks/no-such-agent")
        assert resp.status_code == 200
        assert resp.json() is None


class TestPromptIterations:
    async def test_first_iteration_is_number_one(self, client):
        resp = await client.post(
            "/prompts/iterate",
            json={"agent_id": "agent-2", "prompt_text": "v1 prompt"},
        )
        assert resp.status_code == 201
        assert resp.json()["iteration_number"] == 1

    async def test_iteration_number_increments(self, client):
        await client.post("/prompts/iterate", json={"agent_id": "agent-3", "prompt_text": "v1"})
        second = await client.post("/prompts/iterate", json={"agent_id": "agent-3", "prompt_text": "v2"})
        assert second.json()["iteration_number"] == 2

    async def test_list_iterations(self, client, make_prompt_iteration):
        await make_prompt_iteration(agent_id="agent-4", iteration_number=1)
        await make_prompt_iteration(agent_id="agent-4", iteration_number=2)
        resp = await client.get("/prompts/agent-4")
        assert resp.status_code == 200
        assert len(resp.json()) == 2
