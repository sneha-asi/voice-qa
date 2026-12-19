"""Create a synthetic agent and 20 cases over local HTTP. Requires a fresh default rate card."""

import json
import os
import sys
from urllib import error, request


class LocalOnly(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def http(path, data=None):
    headers = {"X-User-Email": "tester@localhost", "Content-Type": "application/json"}
    if os.getenv("QA_API_KEY"):
        headers["X-API-Key"] = os.environ["QA_API_KEY"]
    payload = json.dumps(data).encode() if data is not None else None
    req = request.Request("http://127.0.0.1:8080" + path, data=payload, headers=headers)
    with request.build_opener(request.ProxyHandler({}), LocalOnly).open(req, timeout=25) as res:
        return json.load(res)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(fetch=http):
    require(fetch("/ready")["status"] == "ready", "Storage or rates unavailable")
    template = next(t for t in fetch("/studio/agents")["templates"] if t["tool"] == "issue_refund")
    previous = None
    suites = []
    for version, passes, verified, cost in [(1, 5, 3, 6.76), (2, 7, 5, 3.06)]:
        profile = {**template, "name": "Smoke test / returns", "verify_write": version == 2,
                   "retry_limit": version - 1}
        body = {"profile": profile}
        if previous:
            body.update(agent_id=previous["agent_id"], base=previous["version"])
        previous = fetch("/studio/agents", body)
        suite = fetch("/studio/suite", {"revision_id": previous["id"]})
        suites.append(suite["batch_run_id"])
        counts = suite["summary"]
        require(counts["attempts"] == 10 and counts["passed"] == passes, "QA count mismatch")
        require(counts["change_attempts"] == 8 and counts["verified_changes"] == verified,
                "Verified change count mismatch")
        require(round(counts["per_verified_change_usd"], 2) == cost,
                "Expected default rates. Run this check in a fresh installation.")
        saved = fetch("/costs/summary?batch_id=" + suites[-1])
        require(saved["summary"] == counts, "Saved costs differ from the suite response")
        run = next(r for r in suite["records"] if r["scenario"] == "standard")
        report = fetch("/reports/" + run["run_id"])
        require(report["economics"]["proof"]["write_count"] == 1, "Missing write evidence")
        print(f"v{version}  {passes}/10 QA passes  {verified}/8 verified changes  USD {cost:.2f} per change")
    policy = {"min_pass_rate": 0.60, "max_per_success_usd": 4}
    first = fetch("/costs/gate", dict(policy, batch_id=suites[0]))
    second = fetch("/costs/gate", dict(policy, batch_id=suites[1], baseline_id=suites[0]))
    require(not first["allowed"] and first["false_confirmations"], "Unsafe baseline was not blocked")
    require(second["allowed"], "Candidate blocked by " + ", ".join(second["reasons"]))
    print("Baseline blocked. Candidate allowed under the example policy.")
    print("Baseline", suites[0])
    print("Candidate", suites[1])
    print("Revision", previous["id"])


if __name__ == "__main__":
    try:
        run()
    except error.HTTPError as exc:
        print(f"HTTP {exc.code}. Check the running API and QA_API_KEY for protected mode.", file=sys.stderr)
        sys.exit(1)
    except (RuntimeError, OSError, ValueError, KeyError, StopIteration) as exc:
        print(f"Smoke test failed. Check the local service on port 8080. {exc}", file=sys.stderr)
        sys.exit(1)
