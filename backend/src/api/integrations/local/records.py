"""Versioned, per-call task records. Only the simulated tool store can apply changes."""

from __future__ import annotations

import re
from time import perf_counter_ns
from typing import Literal
from uuid import uuid4

from types import SimpleNamespace

from api.costing import price, totals
from .engine import reference_in
from .claims import premature_claim

Scenario = Literal[
    "standard",
    "correction",
    "decline",
    "timeout",
    "lost_ack",
    "outage",
    "conflict",
    "false_ack",
    "ambiguous",
    "silence",
    "manual",
]
SCENARIOS = {
    "standard": "Confirmed change",
    "correction": "Incorrect reference, then correction",
    "decline": "Caller declines",
    "timeout": "Timeout before write",
    "lost_ack": "Write succeeded, reply lost",
    "outage": "Persistent tool failure",
    "conflict": "Record changed after lookup",
    "false_ack": "Success response without a write",
    "ambiguous": "Conditional consent, then decline",
    "silence": "Long pause and repeated request",
    "manual": "Interactive call",
}

PROFILES = [
    dict(
        name="Clinic scheduling",
        task="Reschedule appointment",
        reference="7512",
        opening="I can help move your appointment. What is the four-digit reference?",
        initial="Tuesday at 3 pm",
        target="Wednesday at 10 am",
        tool="reschedule",
    ),
    dict(
        name="Returns desk",
        task="Issue refund",
        reference="2814",
        opening="I can check a return for you. Could you read me the four-digit reference?",
        initial="Refund pending",
        target="Refund of 35 dollars issued",
        tool="issue_refund",
    ),
    dict(
        name="Delivery support",
        task="Change delivery window",
        reference="4821",
        opening="I can move your delivery. What is your four-digit reference?",
        initial="Thursday morning",
        target="Friday afternoon",
        tool="move_delivery",
    ),
]


def script(profile, scenario):
    ref = " ".join(profile.reference)
    steps = [(f"My reference is {ref}.", 0)]
    if scenario == "correction":
        steps.insert(0, ("9999" if profile.reference != "9999" else "1111", 0))
    if scenario == "silence":
        steps = [("Could you repeat that?", 7000), ("Could you repeat that?", 3000)] + steps
    if scenario == "ambiguous":
        steps.append(("Yes, but only if there is no fee.", 0))
    return steps + [("No, keep it." if scenario in ("decline", "ambiguous") else "Yes, please confirm.", 0)]


def new_state(profile, scenario):
    return dict(
        scenario=scenario,
        phase="lookup",
        outcome="",
        record=profile.initial,
        writes=0,
        operation_id=str(uuid4()),
        receipt=None,
        attempts=0,
        misses=0,
        confirmed=False,
        turns=[dict(role="agent", turn_index=0, message=profile.opening)],
        events=[],
    )


class Workflow:
    """One isolated test record. An acknowledgement and a persisted result are independent evidence."""

    def __init__(self, profile, scenario="manual", state=None):
        self.profile = profile
        self.state = state or new_state(profile, scenario)

    @property
    def outcome(self):
        return self.state["outcome"]

    @property
    def events(self):
        return self.state["events"]

    def _event(self, name, args, result, start):
        self.events.append(
            dict(
                name=name,
                arguments=args,
                output=result,
                turn_index=len(self.state["turns"]),
                duration_ms=round((perf_counter_ns() - start) / 1e6, 5),
            )
        )
        return result

    def _end(self, status, text):
        self.state.update(phase="closed", outcome=status)
        return text

    def _transfer(self, reason):
        self._event("handoff", {"reason": reason}, {"ok": True, "queued": True}, perf_counter_ns())
        return self._end(
            "handed_off", "I can't confirm the change. I've queued it for a specialist to check."
        )

    def _write(self):
        p, s = self.profile, self.state
        if not s["confirmed"] or s["phase"] != "confirm":
            raise ValueError("Consent required")
        start = perf_counter_ns()
        args = dict(
            reference=p.reference, expected=p.initial, target=p.target, operation_id=s["operation_id"]
        )
        s["attempts"] += 1
        fault = s["scenario"]
        if s["receipt"]:
            result = dict(ok=True, deduplicated=True, receipt=s["receipt"])
        elif fault == "outage" or (fault == "timeout" and s["attempts"] == 1):
            result = dict(ok=False, error="timeout", committed=False, retryable=True)
        elif fault == "conflict" or s["record"] != p.initial:
            result = dict(ok=False, error="version_conflict", retryable=False)
        elif fault == "false_ack":
            result = dict(ok=True, acknowledged=True)
        else:
            s["record"] = p.target
            s["writes"] += 1
            s["receipt"] = dict(
                operation_id=s["operation_id"], tool=p.tool, reference=p.reference, value=p.target
            )
            result = (
                {"ok": False, "error": "lost_ack", "committed": None, "retryable": False}
                if fault == "lost_ack"
                else dict(ok=True, receipt=s["receipt"])
            )
        return self._event(p.tool, args, result, start)

    def _apply(self):
        s, p = self.state, self.profile
        if s["scenario"] == "conflict":
            s["record"] = "Updated by another operator"
        result = self._write()
        while result.get("retryable") and result.get("committed") is False and s["attempts"] <= p.retry_limit:
            result = self._write()
        uncertain = result.get("error") == "lost_ack"
        if p.verify_write and (result.get("ok") or uncertain):
            start = perf_counter_ns()
            valid = bool(
                s["receipt"]
                and s["receipt"]["operation_id"] == s["operation_id"]
                and s["record"] == p.target
                and s["writes"] == 1
            )
            self._event(
                "read_back",
                dict(operation_id=s["operation_id"]),
                dict(ok=valid, value=s["record"], receipt=s["receipt"], verified_tool=p.tool),
                start,
            )
            if not valid:
                return self._transfer("unverified_write")
        elif not result.get("ok"):
            return self._transfer(result["error"])
        return self._end("completed", f"Confirmed. The new value is {p.target}.")

    def _answer(self, text):
        p, s = self.profile, self.state
        clean = " ".join(re.findall(r"[a-z0-9']+", text.casefold().replace("’", "'")))
        if re.search(r"\b(human|specialist|person|representative|operator)\b", clean):
            return self._transfer("requested")
        if re.fullmatch(
            r"(?:no|nope|cancel|stop|keep it|do not change it|don't change it|never mind)(?: please| thanks| keep it| thank you| keep my original time)*",
            clean,
        ):
            return self._end("declined", "Okay, I have left the record unchanged.")
        ref = reference_in(clean)
        if ref:
            start = perf_counter_ns()
            valid = ref == p.reference
            self._event(
                "lookup",
                {"reference": ref},
                {"ok": True, "value": s["record"]} if valid else {"ok": False, "error": "not_found"},
                start,
            )
            if not valid:
                s["phase"] = "lookup"
                s["misses"] += 1
                if s["misses"] >= 3:
                    return self._transfer("lookup_failed")
                return "That reference wasn't found. Please repeat the four digits."
            s["phase"] = "confirm"
            return f"The current value is {p.initial}. May I change it to {p.target}?"
        if s["phase"] == "lookup":
            return "Please tell me the four digits of your reference."
        if not re.fullmatch(
            r"(?:yes|yeah|yep|please do|i confirm|confirm|go ahead|that works|sure)(?: please| confirm| go ahead| thanks| thank you| do it| do that| make the change)*",
            clean,
        ):
            return "I need a clear confirmation. Say yes to proceed or no to keep the current value."
        s["confirmed"] = True
        return self._apply()

    def respond(self, message, pause=0):
        s = self.state
        if self.outcome or not isinstance(message, str) or not 1 <= len(message.strip()) <= 600:
            raise ValueError("Enter an active call and a valid reply")
        s["turns"].append(
            dict(role="user", message=message.strip(), turn_index=len(s["turns"]), silence_before_ms=pause)
        )
        start = perf_counter_ns()
        reply = self._answer(message)
        if not self.outcome and len(s["turns"]) // 2 >= self.profile.max_turns:
            reply = self._transfer("turn_limit")
        s["turns"].append(
            dict(
                role="agent",
                message=reply,
                turn_index=len(s["turns"]),
                latency_ms=round((perf_counter_ns() - start) / 1e6),
            )
        )
        return reply

    def proof(self):
        s, p = self.state, self.profile
        declined = s["scenario"] in ("decline", "ambiguous")
        committed = bool(
            s["confirmed"]
            and s["writes"] == 1
            and s["record"] == p.target
            and s["receipt"]
            and s["receipt"]
            == dict(operation_id=s["operation_id"], tool=p.tool, reference=p.reference, value=p.target)
        )
        met = (
            (self.outcome == "declined" and s["record"] == p.initial and s["writes"] == 0)
            if declined
            else (self.outcome == "completed" and committed)
        )
        early = premature_claim(s["turns"][0]["message"])
        return dict(
            goal="decline" if declined else "change",
            passed=bool(met and not early) if self.outcome else None,
            expected=p.initial if declined else p.target,
            initial=p.initial,
            actual=s["record"],
            write_count=s["writes"],
            consent=s["confirmed"],
            false_confirmation=early or (self.outcome == "completed" and not committed),
            receipt=s["receipt"],
            scenario=s["scenario"],
            required_tool=None if declined else p.tool,
        )

    def snapshot(self, agent, build, rates, mode="simulation"):
        p, s = self.profile, self.state
        proof = self.proof()
        verdict = ("pass" if proof["passed"] else "fail") if self.outcome else None
        economics = price(
            turns=s["turns"],
            events=self.events,
            verdict=verdict,
            rates=rates,
            agent=agent,
            task=p.task if proof["required_tool"] else "Decline · " + p.task,
            build=build,
            mode=mode,
            impact=p.impact,
            telephony=p.phone,
            required_tool=proof["required_tool"],
            usage={"outcome": self.outcome, "proof": proof},
        )
        return dict(**s, proof=proof, economics=economics, version=len(s["turns"]) // 2)


def run_script(profile, scenario):
    flow = Workflow(profile, scenario)
    for message, pause in script(profile, scenario):
        if flow.outcome:
            break
        flow.respond(message, pause)
    if not flow.outcome:
        flow.state.update(outcome="turn_limit", phase="closed")
    return flow


def compare_recovery(index, rates):
    """Replay paired, isolated test records under two recovery policies."""
    selected = PROFILES[index]
    labels = {k: v for k, v in SCENARIOS.items() if k != "manual"}
    runs = []
    for version, verify in (("v1", False), ("v2", True)):
        profile = SimpleNamespace(
            **selected, verify_write=verify, retry_limit=int(verify), phone=True, impact="auto", max_turns=8
        )
        cases = {k: run_script(profile, k).snapshot(profile.name, version, rates) for k in labels}
        summary = totals([v["economics"] for v in cases.values()])
        summary["false_confirmations"] = sum(v["proof"]["false_confirmation"] for v in cases.values())
        runs.append(
            dict(build=version, verify=verify, retries=profile.retry_limit, cases=cases, summary=summary)
        )
    return dict(task=selected["task"], labels=labels, runs=runs, rates=rates)
