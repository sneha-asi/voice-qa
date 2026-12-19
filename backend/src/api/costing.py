"""USD estimates for the agent under test. All monetary values use eight decimal places."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path

# Illustrative inputs. Rates are USD per indicated unit, impacts are per failed task.
DEFAULTS = {
    "stt_min": 0.007,
    "tts_1k_chars": 0.016,
    "llm_min": 0.025,
    "phone_min": 0.014,
    "platform_min": 0.04,
    "tool_call": 0.005,
    "handoff": 5.0,
    "callback": 2.0,
    "lost_booking": 25.0,
    "other_failure": 0.0,
}


def card(values):
    if not isinstance(values, dict) or set(values) != set(DEFAULTS):
        raise ValueError("A complete rate card is required")
    if any(
        type(x) not in (int, float) or not 0 <= x <= 1_000_000 or not math.isfinite(x)
        for x in values.values()
    ):
        raise ValueError("Use nonnegative rates up to 1,000,000")
    return {k: round(float(values[k]), 8) for k in DEFAULTS}


def rate_path():
    return Path(os.environ.get("QA_RATES_PATH") or "data/qa-rates.json")


def read_rates(path=None):
    try:
        return card(json.loads((path or rate_path()).read_text()))
    except FileNotFoundError:
        return DEFAULTS.copy()


def save_rates(values, path=None):
    validated = card(values)
    dest = path or rate_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, mode="w", delete=False) as f:
        json.dump(validated, f)
    os.replace(f.name, dest)
    return validated


def field(row, key, default=None):
    value = row.get(key, default) if isinstance(row, dict) else getattr(row, key, default)
    return getattr(value, "value", value)


def money(x):
    return round(x, 8)


def price(
    *,
    turns,
    events,
    verdict,
    rates,
    agent,
    task,
    build="v1",
    mode="voice",
    impact="auto",
    telephony=False,
    usage=None,
    remote=False,
    elapsed=None,
    required_tool=None,
):
    """Price one call. A pending evaluation cannot contribute a success or a failure."""
    rates = card(rates)
    usage = usage or {}
    outcome = usage.get("outcome")
    voice = mode != "text"
    audio = usage.get("audio") or {}
    units = {"user": 0, "agent": 0}
    repeated = {"user": 0, "agent": 0}
    seen, signals, pending = set(), [], set()
    silence = 0.0
    for turn in turns:
        role = field(turn, "role")
        if role not in units:
            continue
        message = field(turn, "message") or ""
        idx = field(turn, "turn_index")
        units[role] += len(message)
        phrase = " ".join(re.findall(r"\w+", message.casefold()))
        if (role, phrase) in seen and len(phrase) >= 6:
            repeated[role] += len(message)
            signals.append(dict(turn=idx, reason="Repeated speech", characters=len(message)))
        seen.add((role, phrase))
        pause = max(0, (field(turn, "silence_before_ms") or 0) / 1000)
        if pause >= 2:
            silence += pause
            signals.append(dict(turn=idx, reason="Silence", seconds=pause))

    handoff = outcome == "handed_off"
    successes = set()
    proof = usage.get("proof") or {}
    failures = 0
    for event in events:
        name = field(event, "tool_name") or field(event, "name") or "tool"
        data = field(event, "output") or {}
        if not isinstance(data, dict):
            data = {}
        status = field(event, "validation_status")
        bad = (
            data.get("ok") is False
            or data.get("success") is False
            or bool(data.get("error"))
            or data.get("status") in ("failed", "error", "timeout")
            or status == "fail"
            or (status == "missing" and not data)
        )
        args = field(event, "arguments") or {}
        operation = args.get("operation_id") if isinstance(args, dict) else None
        if type(operation) not in (int, str):
            operation = None
        action_key = (name, operation)
        if bad:
            failures += 1
            signals.append(dict(turn=field(event, "turn_index"), reason="Failed tool", tool=name))
            pending.add(action_key)
        elif (
            data.get("ok") is True
            or data.get("success") is True
            or status == "pass"
            or data.get("status") == "success"
        ):
            if action_key in pending:
                signals.append(
                    dict(turn=field(event, "turn_index"), reason="Recovered on retry", tool=name)
                )
            pending.discard(action_key)
            successes.add(name)
            # Read-back evidence is trusted only when the operation, value and tool match
            # both the failed write and the isolated record.
            receipt = data.get("receipt")
            if (
                name == "read_back"
                and isinstance(receipt, dict)
                and receipt
                and receipt == proof.get("receipt")
            ):
                action = receipt.get("tool")
                if (
                    isinstance(action, str)
                    and operation
                    and (action, operation) in pending
                    and receipt.get("operation_id") == operation
                    and data.get("verified_tool") == action
                    and data.get("value") == receipt.get("value") == proof.get("expected")
                    and proof.get("write_count") == 1
                ):
                    pending.discard((action, operation))
                    successes.add(action)
                    signals.append(
                        dict(
                            turn=field(event, "turn_index"), reason="Verified after lost reply", tool=action
                        )
                    )
            if name.lower() in ("handoff", "transfer_to_human", "escalate_to_human"):
                handoff = True
    blocked = handoff or bool(pending) or outcome in ("turn_limit", "interrupted", "stopped")
    if proof.get("passed") is False:
        blocked = True
        signals.append(
            dict(
                reason=(
                    "False confirmation"
                    if proof.get("false_confirmation")
                    else "Record did not meet the task goal"
                )
            )
        )
    missing_receipt = bool(verdict and required_tool and required_tool not in successes)
    if missing_receipt:
        signals.append(dict(reason="No success receipt for required tool", tool=required_tool))
    passed = None if verdict is None else verdict == "pass" and not blocked and not missing_receipt
    if verdict == "pass" and (blocked or missing_receipt):
        signals.append(dict(reason="Outcome evidence contradicts the QA pass"))

    # The local audio bridge supplies exact PCM durations. Otherwise use a spoken
    # equivalent of 15 characters per second, or the connected session duration.
    seconds = {r: (audio[r]["seconds"] if r in audio else n / 15) for r, n in units.items()}
    length = sum(seconds.values()) + silence
    source = "PCM seconds" if audio else "Speech estimate"
    if elapsed is not None and voice:
        length = max(0.0, elapsed)
        source = "Session seconds"
    duplicate_s = sum(seconds[r] * repeated[r] / max(1, units[r]) for r in units)
    fraction = min(1, (duplicate_s + silence) / length) if length else 0
    agent_chars = audio.get("agent", {}).get("characters", units["agent"])
    ledger = []

    def line(component, key, quantity, basis, share=0, exact_cost=None):
        qty = round(max(0, quantity), 9)
        rate = rates[key] if key else None
        amount = money(qty * rate if exact_cost is None else exact_cost)
        wasted = amount if passed is False else money(amount * min(1, share))
        meter_type = "measured"
        if qty == 0:
            meter_type = "inactive"
        elif (
            key == "llm_min"
            or (key in ("stt_min", "tts_1k_chars") and not audio)
            or (key in ("phone_min", "platform_min") and source == "Speech estimate")
        ):
            meter_type = "estimated"
        elif key is None and remote:
            meter_type = "reported"
        ledger.append(
            dict(
                meter=meter_type,
                waste_share=1 if passed is False else min(1, share),
                component=component,
                key=key,
                quantity=qty,
                rate=rate,
                basis=basis,
                usd=amount,
                waste_usd=wasted,
            )
        )

    line(
        "Speech to text",
        "stt_min",
        seconds["user"] / 60 if voice else 0,
        (
            "PCM sent to recognizer"
            if usage.get("transport")
            else ("Caller PCM" if audio else "Estimated caller speech")
        ),
        repeated["user"] / max(1, units["user"]),
    )
    if remote:
        metered = usage.get("reported_model_calls", 0)
        replies = max(metered, usage.get("agent_responses", 0))
        if metered:
            line(
                "Language model",
                None,
                metered,
                "Reported token usage or model spend",
                fraction,
                usage["reported_model_usd"],
            )
        if not metered or replies > metered:
            share = 1 - metered / max(1, replies)
            line(
                "Model estimate" if metered else "Language model",
                "llm_min",
                length / 60 * share,
                "Time proxy for unavailable tokens",
                fraction,
            )
    else:
        line(
            "Language model",
            None,
            usage.get("agent_model_calls", 0),
            "Agent tokens at model rates" if usage.get("agent_model_calls") else "Rule-based agent",
            fraction,
            usage.get("agent_model_cost_usd", 0),
        )
    line(
        "Text to speech",
        "tts_1k_chars",
        agent_chars / 1000 if voice else 0,
        "Submitted characters" if audio else "Transcript characters",
        repeated["agent"] / max(1, units["agent"]),
    )
    line(
        "Telephony",
        "phone_min",
        length / 60 if voice and telephony else 0,
        source if telephony and voice else "No phone leg",
        fraction,
    )
    attempts = max(len(events), usage.get("tool_attempts", 0))
    line(
        "Tools",
        "tool_call",
        attempts,
        "Observed attempts",
        max(failures, usage.get("tool_failures", 0)) / max(1, attempts),
    )
    line(
        "Platform", "platform_min", length / 60 if voice else 0, source if voice else "Text only", fraction
    )
    if not remote and usage.get("missing_usage"):
        # Interrupted streaming generations can end before the usage trailer.
        line(
            "Model estimate",
            "llm_min",
            length / 60 * usage["missing_usage"] / max(1, usage["agent_model_calls"]),
            "Usage missing on interrupted model streams",
            fraction,
        )
        signals.append(dict(reason="Missing token counts on a model stream"))
    if usage.get("interruptions"):
        signals.append(dict(reason=f'Caller interrupted {usage["interruptions"]} times'))

    base = money(sum(x["usd"] for x in ledger))
    waste = money(sum(x["waste_usd"] for x in ledger))
    kind = None
    if passed is False:
        kind = ("handoff" if handoff else "other_failure") if impact == "auto" else impact
        if kind not in ("handoff", "callback", "lost_booking", "other_failure", "none"):
            raise ValueError("Unknown impact")
    penalty = rates.get(kind, 0)
    return dict(
        currency="USD",
        estimated=True,
        proof=proof,
        pricing_version=2,
        pricing_status="estimated",
        rate_fallback=bool(usage.get("fallback_rates")),
        excluded_qa_audio=bool(audio),
        transport=usage.get("transport"),
        task=task,
        agent=agent,
        build=build,
        mode=mode,
        passed=passed,
        verdict=verdict,
        outcome=outcome,
        unresolved_tools=sorted({tool for tool, _ in pending}),
        required_tool=required_tool,
        observed_successes=sorted(successes),
        duration_seconds=round(length, 3),
        duration_basis=source,
        rates=rates,
        ledger=ledger,
        evidence=signals,
        agent_usd=base,
        waste_usd=waste,
        failure_kind=kind,
        failure_usd=penalty,
        total_usd=money(base + penalty),
    )


def totals(rows):
    graded = [x for x in rows if x["passed"] is not None]
    passed = sum(x["passed"] for x in graded)
    # A safe refusal is a QA pass, never a completed mutation. Exclude unrelated judges.
    changes = [x for x in graded if (x.get("proof") or {}).get("goal") == "change"]
    verified = sum(
        bool(x["passed"] and x["proof"].get("receipt") and x["proof"].get("write_count") == 1
             and x["proof"].get("actual") == x["proof"].get("expected"))
        for x in changes
    )
    change_cost = money(sum(x["total_usd"] for x in changes))
    sums = {
        name: money(sum(x[name] for x in graded))
        for name in ("agent_usd", "failure_usd", "total_usd", "waste_usd")
    }
    return dict(
        **sums,
        attempts=len(graded),
        change_attempts=len(changes),
        verified_changes=verified,
        change_total_usd=change_cost,
        per_verified_change_usd=money(change_cost / verified) if verified else None,
        ungraded_usd=money(sum(x["total_usd"] for x in rows if x["passed"] is None)),
        reconciled=sum(x.get("pricing_status") == "reconciled" for x in graded),
        passed=passed,
        ungraded=len(rows) - len(graded),
        pass_rate=round(passed / len(graded), 5) if graded else None,
        per_success_usd=money(sums["total_usd"] / passed) if passed else None,
    )


def summarize(rows):
    """Rows are newest first. Compare builds only within the same agent, task and mode."""
    groups = {}
    for row in rows:
        key = (row["agent"], row["task"], row["mode"])
        groups.setdefault(key, {}).setdefault(row["build"], []).append(row)
    result = []
    for (agent, task, mode), versions in groups.items():
        before = None
        history = []
        for build, batch in reversed(list(versions.items())):
            entry = dict(agent=agent, task=task, mode=mode, build=build, **totals(batch))
            if before:
                entry["previous"] = before["build"]
                for name in ("per_success_usd", "pass_rate"):
                    a, b = entry[name], before[name]
                    entry["delta_" + name] = None if a is None or b is None else money(a - b)
                entry["rates_changed"] = any(r["rates"] != previous_rates for r in batch + previous_batch)
                entry["cases_changed"] = sorted(x.get("test_case_id", "") for x in batch) != sorted(
                    x.get("test_case_id", "") for x in previous_batch
                )
            previous_batch = batch
            previous_rates = batch[0]["rates"]
            before = entry
            history.append(entry)
        result.extend(reversed(history))
    return dict(summary=totals(rows), tasks=result)
