"""Turn-based audio bridge for the QA runner. Each run owns its own state."""

from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path
import re
import time
import wave

from .engine import AGENTS, Call, config

CUSTOM = "local-custom"
CUSTOM_PROMPT = (
    "You are a support agent for a bicycle rental shop. Ask for the rider's preferred "
    "day and bike size. Explain that pickup is between 9 am and 5 pm. "
    "Summarize the request and ask for confirmation. Do not claim to create a booking. "
    "Say goodbye once the rider confirms."
)


def catalog():
    choices = [(key, agent.name) for key, agent in AGENTS.items()]
    choices.append((CUSTOM, "Custom voice agent"))
    from .. import endpoint

    if endpoint.address():
        choices.append((endpoint.ENDPOINT, endpoint.definition()["agent_name"]))
    return [
        {
            "id": key,
            "name": title,
            "call_direction": "inbound",
            "voice_enabled": True,
            "runtime": "local",
            "status": "active",
        }
        for key, title in choices
    ]


def settings(key):
    from .. import endpoint

    if key == endpoint.ENDPOINT:
        return endpoint.definition()
    if key in AGENTS:
        return config(key)
    if key != CUSTOM:
        raise LookupError("Unknown local agent")
    return {
        "agent_id": CUSTOM,
        "agent_name": "Custom voice agent",
        "runtime": "local",
        "voice_agent_type": "VOICE_PIPELINE",
        "call_direction": "inbound",
        "system_prompt": {
            "prompt_id": CUSTOM,
            "prompt_type": "base_prompt",
            "prompt": CUSTOM_PROMPT,
            "opening_dialogue": "Hello, how can I help?",
        },
        "llm_config": {"provider": "configured"},
        "tts_config": {"provider": "sarvam"},
        "stt_config": {"provider": "sarvam"},
    }


class AudioBridge:
    def __init__(self, recognizer, voices, language):
        self.recognizer, self.voices, self.language = recognizer, voices, language
        self.parts = []
        self.rate = None
        self.usage = {
            r: {"characters": 0, "seconds": 0.0, "tts_calls": 0, "stt_calls": 0} for r in ("agent", "user")
        }

    @classmethod
    def configured(cls, language):
        from api.services.voice.providers.sarvam import SarvamSTT, SarvamTTS

        return cls(
            SarvamSTT(),
            {
                "agent": SarvamTTS(speaker=os.getenv("AGENT_SPEAKER") or "shubh"),
                "user": SarvamTTS(speaker=os.getenv("CALLER_SPEAKER") or "ritu"),
            },
            language,
        )

    async def exchange(self, role, text, listen=True):
        stats = self.usage[role]
        stats["tts_calls"] += 1
        stats["characters"] += len(text)
        audio = await asyncio.wait_for(self.voices[role].synthesize(text, language=self.language), 35)
        with wave.open(io.BytesIO(audio.audio_bytes), "rb") as w:
            rate = w.getframerate()
            if (
                w.getnchannels() != 1
                or w.getsampwidth() != 2
                or rate <= 0
                or (self.rate and self.rate != rate)
            ):
                raise ValueError("Speech must be mono PCM16 with a consistent sample rate")
            pcm = w.readframes(w.getnframes())
        if not pcm or len(pcm) % 2:
            raise ValueError("Empty speech response")
        self.rate = rate
        self.parts.append(pcm)
        stats["seconds"] = round(stats["seconds"] + len(pcm) / (2 * rate), 5)
        if not listen:
            return text
        stats["stt_calls"] += 1
        heard = await asyncio.wait_for(
            self.recognizer.transcribe(audio.audio_bytes, language=self.language), 35
        )
        if not heard.text.strip():
            raise ValueError("No speech recognized")
        return heard.text.strip()

    def save(self, directory, run_id):
        if not self.parts:
            return None
        if not re.fullmatch("[a-zA-Z0-9_-]+", run_id):
            raise ValueError("Invalid recording ID")
        folder = Path(directory)
        folder.mkdir(exist_ok=True, parents=True)
        dest = folder / (run_id + ".wav")
        tmp = dest.with_suffix(".tmp")
        with wave.open(str(tmp), "wb") as out:
            out.setparams((1, 2, self.rate, 0, "NONE", "NONE"))
            out.writeframes((b"\0\0" * (self.rate // 4)).join(self.parts))
        tmp.replace(dest)
        return str(dest)


async def run_dialogue(
    *,
    agent_id,
    prompt,
    caller,
    model,
    write,
    audio=None,
    scenario="standard",
    reference="",
    meter=None,
    profile=None,
    session_id=None,
):
    """Feed recognized speech into the listening side and yield each turn for persistence."""
    from api.llm.interfaces import LLMMessage
    from .. import endpoint
    from api.services.simulation.usage import record_reply

    meter = meter if meter is not None else {}
    meter.update(
        {
            "tool_attempts": 0,
            "tool_failures": 0,
            "outcome": "interrupted",
            "agent_model_calls": 0,
            "agent_model_cost_usd": 0.0,
            "audio": audio.usage if audio else {},
        }
    )
    definition = profile.definition(agent_id) if profile else settings(agent_id)
    opening = definition["system_prompt"]["opening_dialogue"]
    if profile:
        from .workflow import Workflow

        task = Workflow(profile, "timeout" if scenario == "retry" else scenario)
    else:
        task = None if agent_id in (CUSTOM, endpoint.ENDPOINT) else Call(agent_id, scenario, reference)
    if agent_id == endpoint.ENDPOINT:
        meter["external"] = True
    history = [
        LLMMessage(
            role="system",
            content=(prompt or CUSTOM_PROMPT)
            + "\nReply to the caller in one natural sentence. Do not claim external actions. End with goodbye when done.",
        ),
        LLMMessage(role="assistant", content=opening),
    ]

    async def exchange(role, text, listen=True):
        return await audio.exchange(role, text, listen) if audio else text

    heard = await exchange("agent", opening)
    await write("agent", heard, [], None)
    limit = profile.max_turns if profile else 8
    for i in range(limit):
        caller_text = await caller()
        heard = await exchange("user", caller_text)
        await write("user", heard, [], None)
        start = time.perf_counter()
        if task:
            before = len(task.events)
            answer = task.respond(heard)
            events = task.events[before:]
            meter["tool_attempts"] += len(events)
            meter["tool_failures"] += sum(not e["output"]["ok"] for e in events)
            done = task.outcome
            if profile:
                meter["proof"] = task.proof()
        elif agent_id == endpoint.ENDPOINT:
            reply = await endpoint.send_turn(session_id, i, heard)
            record_reply(meter, reply.model_dump())
            events = [e.model_dump() for e in reply.tool_calls]
            meter["tool_attempts"] += len(events)
            meter["tool_failures"] += sum(not e["output"]["ok"] for e in events)
            answer = reply.message
            done = "conversation_ended" if reply.is_terminal else ""
        else:
            history.append(LLMMessage(role="user", content=heard))
            response = await asyncio.wait_for(
                model.generate(messages=history, temperature=0.15, max_tokens=140), 45
            )
            meter["agent_model_calls"] += 1
            meter["agent_model_cost_usd"] = round(
                meter["agent_model_cost_usd"] + response.estimated_cost_usd, 8
            )
            for key in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            ):
                meter[key] = meter.get(key, 0) + getattr(response, key, 0)
            meter["model"] = getattr(response, "model", "")
            answer = response.content.strip()
            if not answer:
                raise ValueError("Empty model reply")
            history.append(LLMMessage(role="assistant", content=answer))
            done = "conversation_ended" if re.search(r"\b(?:goodbye|bye)\b", answer, re.I) else ""
            events = []
        terminal = bool(done) or i == limit - 1
        spoken = await exchange("agent", answer, not terminal)
        await write("agent", spoken, events, round((time.perf_counter() - start) * 1000))
        if terminal:
            meter["outcome"] = done or "turn_limit"
            return meter
