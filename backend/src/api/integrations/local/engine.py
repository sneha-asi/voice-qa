"""Per-call task state and tools. No model, network or database dependency."""

from __future__ import annotations

import re
import time
from api.costing import DEFAULTS, price
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class Agent:
    name: str
    noun: str
    reference: str
    original: str
    alternative: str
    opening: str

    @property
    def prompt(self):
        return (
            f"You handle {self.noun} changes by phone. Ask for a four-digit reference. "
            f"The test record is {self.reference} and its current slot is {self.original}. "
            f"Offer {self.alternative} after a successful lookup. Ask for explicit confirmation "
            "before changing it. Never claim success on failure. Offer a retry or handoff. "
            "Keep spoken replies short. Speak only about this task."
        )


AGENTS = {
    "local-delivery": Agent(
        "Delivery support",
        "delivery",
        "4821",
        "Thursday morning",
        "Friday afternoon",
        "Hi, I can move a delivery. What's your order number?",
    ),
    "local-service": Agent(
        "Service desk",
        "appointment",
        "7512",
        "Tuesday afternoon",
        "Wednesday morning",
        "Hi, I'm here to help reschedule a visit. What's your booking number?",
    ),
}
SCENARIOS = {
    "standard": "Reschedule",
    "correction": "Wrong reference",
    "retry": "Tool timeout",
    "handoff": "Timeout → human handoff",
    "decline": "Caller declines",
    "manual": "Talk to the agent",
}


def suggestions(agent_id, scenario):
    a = AGENTS[agent_id]
    reference = " ".join(a.reference)
    start = [f"My reference is {reference}."]
    if scenario == "correction":
        start = ["It's 9 9 9 9.", f"Sorry, I meant {reference}."]
    if scenario == "handoff":
        return start + ["Yes, please confirm.", "Please transfer me to a human."]
    if scenario == "decline":
        return start + ["No, keep my original time."]
    return start + ["Yes, please confirm."] + (["Please try again."] if scenario == "retry" else [])


def config(agent_id):
    a = AGENTS[agent_id]
    return {
        "agent_id": agent_id,
        "agent_name": a.name,
        "runtime": "local",
        "agent_description": f"Move a {a.noun} to a new time.",
        "voice_agent_type": "VOICE_PIPELINE",
        "call_direction": "inbound",
        "system_prompt": {
            "prompt_id": agent_id,
            "prompt": a.prompt,
            "prompt_type": "base_prompt",
            "opening_dialogue": a.opening,
            "opening_type": "static_message",
        },
        "tools": [
            {"tool_id": name, "name": name, "tool_type": "lib", "description": description}
            for name, description in [
                ("lookup", "Find the slot by the four-digit reference."),
                ("reschedule", "Move a verified record after explicit confirmation."),
                ("handoff", "Queue the request for a person in this test session."),
            ]
        ],
        "agent_variables": [
            {
                "key": "reference",
                "label": "Test reference",
                "value": a.reference,
                "type": "input",
                "data_type": "string",
            }
        ],
        "llm_config": {"provider": "rules"},
        "tts_config": {"provider": "sarvam"},
        "stt_config": {"provider": "sarvam"},
    }


def reference_in(text):
    words = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
    digits = "".join(
        words.get(w, w if w.isdigit() else "") for w in re.findall("[a-z]+|[0-9]+", text.lower())
    )
    return digits if len(digits) == 4 else ("invalid" if digits else "")


@dataclass
class Call:
    agent_id: str
    scenario: str = "standard"
    reference: str = ""
    phase: str = "lookup"
    slot: str = ""
    turns: list = field(default_factory=list)
    events: list = field(default_factory=list)
    outcome: str = ""
    failures: int = 0
    retries: int = 0
    misses: int = 0
    handoff: bool = False
    build: str = "v1"
    rates: dict = field(default_factory=DEFAULTS.copy)
    impact: str = "auto"
    retry_once: bool = False

    def __post_init__(self):
        if not isinstance(self.build, str) or not self.build.strip() or len(self.build) > 64:
            raise ValueError("Invalid build")
        if self.impact not in ("auto", "handoff", "callback", "lost_booking", "none"):
            raise ValueError("Invalid failure policy")
        if type(self.retry_once) is not bool:
            raise ValueError("Invalid recovery setting")
        if self.agent_id not in AGENTS or self.scenario not in SCENARIOS:
            raise ValueError("Unknown agent or scenario")
        self.reference = self.reference or self.agent.reference
        if not re.fullmatch("[0-9]{4}", self.reference):
            raise ValueError("Enter a four-digit reference")
        if not self.turns:
            self.slot = self.agent.original
            self._line("agent", self.agent.opening)

    @property
    def agent(self):
        return AGENTS[self.agent_id]

    def _line(self, role, message):
        self.turns.append({"role": role, "message": message, "turn_index": len(self.turns)})

    def _tool(self, name, args):
        start = time.perf_counter_ns()
        if name == "lookup":
            if args["reference"] == self.reference:
                output = {"ok": True, "slot": self.slot, "available": self.agent.alternative}
            else:
                output = {"ok": False, "error": "not_found"}
        elif name == "reschedule" and self.phase in ("confirm", "retry"):
            if self.scenario in ("retry", "handoff") and not self.failures:
                self.failures += 1
                output = {"ok": False, "error": "timeout"}
            else:
                self.slot = self.agent.alternative
                output = {"ok": True, "slot": self.slot}
        elif name == "handoff":
            self.handoff = True
            output = {"ok": True, "queued": True}
        else:
            raise ValueError("Invalid tool transition")
        self.events.append(
            {
                "name": name,
                "arguments": args,
                "output": output,
                "turn_index": len(self.turns),
                "duration_ms": round((time.perf_counter_ns() - start) / 1e6, 4),
            }
        )
        return output

    def _finish(self, outcome, message):
        self.outcome, self.phase = outcome, "closed"
        return message

    def _transfer(self):
        self._tool("handoff", {"reason": self.phase})
        return self._finish("handed_off", "I've queued this for a specialist. Your time is unchanged.")

    def _answer(self, spoken):
        text = " ".join(re.sub(r"[^a-z0-9' ]", " ", spoken.lower().replace("’", "'")).split())
        if re.search(r"\b(human|person|specialist|representative|operator|live agent)\b", text):
            return self._transfer()
        if re.search(
            r"\b(no|nope|nah|cancel|stop|don't|dont|do not|decline|keep|never mind|nevermind|goodbye|not|wait)\b",
            text,
        ):
            return self._finish("declined", f"Okay. I'll keep your {self.agent.noun} on {self.slot}.")
        ref = reference_in(text)
        if ref and (self.phase == "lookup" or ref != self.reference):
            self.phase = "lookup"
            match = self._tool("lookup", {"reference": ref})
            if not match["ok"]:
                self.misses += 1
                if self.misses >= 3:
                    return self._transfer()
                return "I couldn't find that reference. Could you check all four digits?"
            self.phase = "confirm"
            return f"You're booked for {self.slot}. I can offer {self.agent.alternative}. Should I move it?"
        if self.phase == "lookup":
            return "Please tell me the four digits on your confirmation."
        yes = re.fullmatch(
            r"(?:yes|yeah|yep|sure|ok|okay|confirm|please confirm|please do|go ahead|that works|absolutely|sounds good|please go ahead)(?: (?:please|confirm|go ahead|do it|that works|book it|move it|thanks|thank you|for me|sounds good|that time works|let's do it|i confirm|reschedule it))*",
            " ".join(text.split()),
        )
        retry = self.phase == "retry" and re.fullmatch(r"(?:please )?(?:try again|retry)(?: please)?", text)
        if not (yes or retry):
            return f"Please say yes to move to {self.agent.alternative}, or no to keep the current time."
        if self.phase == "retry":
            self.retries += 1
        result = self._tool("reschedule", {"reference": self.reference, "slot": self.agent.alternative})
        # This simulated timeout is known to precede the write. Never retry an ambiguous write.
        if self.retry_once and result.get("error") == "timeout":
            self.retries += 1
            result = self._tool("reschedule", {"reference": self.reference, "slot": self.agent.alternative})
        if not result["ok"]:
            self.phase = "retry"
            return "The booking service timed out. Nothing changed. Would you like me to try again?"
        return self._finish("completed", f"Confirmed. Your {self.agent.noun} is now set for {self.slot}.")

    def respond(self, message):
        if self.outcome:
            raise ValueError("Call has ended")
        if not isinstance(message, str) or not 1 <= len(message.strip()) <= 600:
            raise ValueError("Enter between 1 and 600 characters")
        self._line("user", message.strip())
        start = time.perf_counter_ns()
        reply = self._answer(message)
        if not self.outcome and len(self.turns) >= 16:
            reply = self._transfer()
        self._line("agent", reply)
        self.turns[-1]["latency_ms"] = round((time.perf_counter_ns() - start) / 1e6, 3)
        return reply

    def close(self):
        if not self.outcome:
            self._finish("stopped", "")

    def snapshot(self):
        expected = "declined" if self.scenario == "decline" else "completed"
        passed = self.outcome == expected and (
            self.slot == self.agent.alternative
            if expected == "completed"
            else self.slot == self.agent.original
        )
        if self.scenario == "retry":
            passed = passed and self.retries > 0
        if self.scenario == "correction":
            passed = passed and self.misses > 0
        economics = price(
            turns=self.turns,
            events=self.events,
            verdict=("pass" if passed else "fail") if self.outcome else None,
            rates=self.rates,
            agent=self.agent_id,
            build=self.build.strip(),
            mode="simulation",
            task=("Keep " if self.scenario == "decline" else "Reschedule ") + self.agent.noun,
            telephony=True,
            impact=self.impact,
            usage={"outcome": self.outcome},
        )
        return dict(
            asdict(self),
            economics=economics,
            checked=passed if self.outcome else None,
            agent_chars=sum(len(t["message"]) for t in self.turns if t["role"] == "agent"),
            caller_chars=sum(len(t["message"]) for t in self.turns if t["role"] == "user"),
            tool_count=len(self.events),
            version=len(self.turns) // 2,
        )
