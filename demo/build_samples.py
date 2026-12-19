"""Generate replay fixtures from the same state transitions as live sessions."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))
from api.integrations.local.engine import AGENTS, SCENARIOS, Call, suggestions


def build():
    agents, calls = [], {}
    for key, agent in AGENTS.items():
        scripts = {s: suggestions(key, s) for s in SCENARIOS if s != "manual"}
        agents.append(
            dict(
                id=key,
                name=agent.name,
                reference=agent.reference,
                slot=agent.alternative,
                opening=agent.opening,
                scripts=scripts,
            )
        )
        calls[key] = {}
        for s, lines in scripts.items():
            call = Call(key, s)
            frames = [call.snapshot()]
            for line in lines:
                call.respond(line)
                frames.append(call.snapshot())
            assert frames[-1]["checked"] == (s != "handoff"), (s, frames[-1])
            calls[key][s] = frames
            if s in ("retry", "handoff"):
                call = Call(key, s, retry_once=True)
                frames = [call.snapshot()]
                for line in lines:
                    call.respond(line)
                    frames.append(call.snapshot())
                    if call.outcome:
                        break
                assert frames[-1]["checked"]
                calls[key][s + "-recover"] = frames
    from api.costing import DEFAULTS

    from api.integrations.local.records import compare_recovery

    return dict(
        rates=DEFAULTS,
        agents=agents,
        scenarios=SCENARIOS,
        calls=calls,
        comparisons=[compare_recovery(i, DEFAULTS) for i in range(3)],
    )


if __name__ == "__main__":
    Path(__file__).with_name("samples.js").write_text(
        "window.SAMPLES=" + json.dumps(build(), separators=(",", ":")) + ";\n"
    )
