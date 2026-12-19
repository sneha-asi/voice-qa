"""Exercise discovery, task tools and audio routing without any service calls."""
import io
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
import wave

from api.integrations.local.runtime import AudioBridge, settings, run_dialogue, CUSTOM
from api.integrations.provider.agent_service import ProviderAgentService
from api.schemas.simulation import AgentConfig


def wav():
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        w.writeframes(b"\x10\0" * 1600)
    return out.getvalue()


class TestLocalRuntime(unittest.IsolatedAsyncioTestCase):
    async def test_agent_list_config(self):
        with patch.dict("os.environ", {"PROVIDER_API_BASE_URL": ""}):
            svc = ProviderAgentService()
            items = await svc.list_agents()
            self.assertEqual(len(items), 3)
            for item in items:
                detail = await svc.get_full_agent_config(item["id"])
                self.assertEqual(detail.runtime, "local")
                self.assertTrue(detail.system_prompt.prompt)
                self.assertEqual(len(detail.tools), 0 if item["id"] == CUSTOM else 3)
            with self.assertRaises(LookupError):
                await svc.get_full_agent_config("no-agent")
        self.assertEqual(AgentConfig(type="local", local_prompt="Hello").type, "local")

    async def test_speech_input_drives_tools_and_recording(self):
        from tempfile import TemporaryDirectory
        synth = AsyncMock(return_value=SimpleNamespace(audio_bytes=wav()))
        recognizer = AsyncMock(side_effect=[SimpleNamespace(text=t) for t in
            ["Hello", "four eight two one", "confirm?", "yes", "try again?", "please retry"]])
        bridge = AudioBridge(SimpleNamespace(transcribe=recognizer),
                           {k: SimpleNamespace(synthesize=synth) for k in ["user", "agent"]}, "en-IN")
        write = AsyncMock()
        meter = await run_dialogue(agent_id="local-delivery", prompt="", scenario="retry", model=None,
            audio=bridge, caller=AsyncMock(return_value="audio input"), write=write)
        self.assertEqual(meter["outcome"], "completed")
        self.assertEqual(meter["tool_attempts"], 3)
        self.assertEqual(meter["tool_failures"], 1)
        self.assertEqual(meter["audio"]["user"]["seconds"], .3)
        self.assertEqual(synth.await_count, 7)
        self.assertEqual(recognizer.await_count, 6)
        self.assertEqual(write.await_count, 7)
        self.assertEqual(write.await_args_list[1].args[1], "four eight two one")
        self.assertEqual(write.await_args_list[-1].args[2][0]["name"], "reschedule")
        with TemporaryDirectory() as tmp:
            with wave.open(bridge.save(tmp, "test_1"), "rb") as w:
                self.assertEqual(w.getnframes(), 1600 * 7 + 4000 * 6)
            with self.assertRaises(ValueError):
                bridge.save(tmp, "../test")

    async def test_custom_prompt_and_history(self):
        model = SimpleNamespace(generate=AsyncMock(side_effect=[
            SimpleNamespace(content="Which day?", estimated_cost_usd=.01),
            SimpleNamespace(content="Thank you, goodbye.", estimated_cost_usd=.02)]))
        write = AsyncMock()
        meter = await run_dialogue(agent_id=CUSTOM, prompt="Test calendar", model=model,
            caller=AsyncMock(side_effect=["book", "Tuesday"]), write=write)
        self.assertEqual(meter["agent_model_cost_usd"], .03)
        self.assertEqual(meter["agent_model_calls"], 2)
        self.assertEqual(meter["outcome"], "conversation_ended")
        messages = model.generate.await_args.kwargs["messages"]
        self.assertIn("Test calendar", messages[0].content)
        self.assertIn("Tuesday", [m.content for m in messages])
        self.assertEqual(write.await_count, 5)

    async def test_turn_limit(self):
        model = SimpleNamespace(generate=AsyncMock(return_value=SimpleNamespace(content="Again?", estimated_cost_usd=0)))
        meter = await run_dialogue(agent_id=CUSTOM, prompt="test", model=model,
            caller=AsyncMock(return_value="hello"), write=AsyncMock())
        self.assertEqual(meter["outcome"], "turn_limit")
        self.assertEqual(meter["agent_model_calls"], 8)

    async def test_speech_error_keeps_partial_usage(self):
        meter = {}
        voice = SimpleNamespace(synthesize=AsyncMock(side_effect=TimeoutError))
        with self.assertRaises(TimeoutError):
            await run_dialogue(agent_id="local-service", prompt="", caller=AsyncMock(), model=None, write=AsyncMock(),
                               audio=AudioBridge(None, {"agent": voice}, "en-IN"), meter=meter)
        self.assertEqual(meter["outcome"], "interrupted")
        self.assertEqual(meter["audio"]["agent"]["tts_calls"], 1)
        self.assertEqual(meter["audio"]["agent"]["seconds"], 0)
