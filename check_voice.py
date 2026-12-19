"""Run a bounded number of automated two-party voice calls. This uses paid speech and room services."""

import argparse
import concurrent.futures
import json
import math
import os
import time
import urllib.request
import uuid


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request(path, data=None):
    headers = {"Content-Type": "application/json", "X-User-Email": "tester@localhost"}
    if os.getenv("QA_API_KEY"):
        headers["X-API-Key"] = os.environ["QA_API_KEY"]
    req = urllib.request.Request(
        "http://127.0.0.1:8080/realtime/" + path,
        data=None if data is None else json.dumps(data).encode(),
        headers=headers,
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect).open(
        req, timeout=25
    ) as res:
        return json.load(res)


def call(revision, key=None, goal="change"):
    begin = time.monotonic()
    try:
        if not key:
            key = request("start", dict(revision_id=revision, mode="automated", sandbox=False))["id"]
        while time.monotonic() - begin < 325:
            data = request("calls/" + key)
            if data["finished"]:
                result = data.get("economics") or {}
                usage = data.get("usage") or {}
                return dict(
                    id=key, goal=goal,
                    passed=result.get("passed") is True and not usage.get("transport_error"),
                    error=data.get("error") or usage.get("transport_error"),
                    seconds=result.get("duration_seconds"),
                    agent_usd=result.get("agent_usd"),
                    first_audio_ms=usage.get("first_audio_ms", []),
                    writes=result.get("proof", {}).get("write_count"),
                    interruptions=usage.get("interruptions"),
                )
            time.sleep(1.5)
        raise TimeoutError
    except Exception as e:
        if key:
            try:
                request("calls/" + key + "/end", {})
            except Exception:
                pass
        return dict(id=key, goal=goal, passed=False, error=type(e).__name__)


def summarize(results):
    times = sorted(x for row in results for x in row.get("first_audio_ms", []))
    good = sum(row["passed"] and row.get("writes") == (0 if row.get("goal") == "decline" else 1) for row in results)
    return dict(
        passed=good,
        total=len(results),
        p95_first_audio_ms=times[math.ceil(0.95 * len(times)) - 1] if times else None,
        estimated_agent_usd=round(sum(row.get("agent_usd") or 0 for row in results), 8),
        unpriced=sum(row.get("agent_usd") is None for row in results),
        calls=results,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("revision_id", type=uuid.UUID)
    cli.add_argument("--calls", type=int, choices=range(1, 21), default=1)
    cli.add_argument("--parallel", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--paired", action="store_true", help="Run two paid calls as a single release suite")
    args = cli.parse_args()
    if args.paired:
        if args.calls != 1 or args.parallel != 1:
            cli.error("Use --paired on its own. It always starts two simultaneous calls.")
        try:
            plan = request("paired", dict(revision_id=str(args.revision_id)))
            if [e["goal"] for e in plan["calls"]] != ["change", "decline"]:
                raise ValueError("Unexpected suite goals")
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [pool.submit(call, None, item["id"], item["goal"]) for item in plan["calls"]]
                report = summarize([task.result() for task in tasks])
            report["batch_run_id"] = plan["batch_run_id"]
            print(json.dumps(report, indent=2))
            return int(report["passed"] != 2 or report["unpriced"] > 0)
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(json.dumps({"error": str(error)}))
            return 2
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
        report = summarize(list(pool.map(call, [str(args.revision_id)] * args.calls)))
    print(json.dumps(report, indent=2))
    return int(report["passed"] != args.calls or report["unpriced"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
