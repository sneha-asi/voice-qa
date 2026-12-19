"""Exit 0 for a passed suite, 1 for a blocked release, 2 for an invalid response or connection error."""

import argparse
import json
import os
import sys
import urllib.request
from urllib.parse import urlparse


def main(argv=None):
    cli = argparse.ArgumentParser(description="Check task quality and cost thresholds against a saved suite.")
    cli.add_argument("batch_id")
    cli.add_argument("--baseline")
    cli.add_argument("--api", default="http://127.0.0.1:8080")
    cli.add_argument("--max-usd", type=float, required=True, help="Maximum USD per successful task")
    cli.add_argument("--min-pass", type=float, default=0.80, help="Minimum pass rate from 0 to 1")
    cli.add_argument("--max-growth", type=float, default=0, help="Maximum percentage increase over baseline")
    cli.add_argument("--require-reconciled", action="store_true")
    args = cli.parse_args(argv)
    base = urlparse(args.api)
    if base.scheme != "https" and not (
        base.scheme == "http" and base.hostname in ("127.0.0.1", "localhost", "::1")
    ):
        cli.error("Use HTTPS or a local URL")
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("QA_API_KEY"):
        headers["X-API-Key"] = key
    try:
        data = json.dumps(
            dict(
                batch_id=args.batch_id,
                baseline_id=args.baseline,
                max_per_success_usd=args.max_usd,
                min_pass_rate=args.min_pass,
                max_increase_pct=args.max_growth,
                require_reconciled=args.require_reconciled,
            ),
            allow_nan=False,
        ).encode()
        req = urllib.request.Request(args.api.rstrip("/") + "/costs/gate", data=data, headers=headers)

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        with urllib.request.build_opener(NoRedirect).open(req, timeout=20) as res:
            report = json.load(res)
        if not isinstance(report, dict) or type(report.get("allowed")) is not bool:
            raise ValueError("Missing gate decision")
        print(json.dumps(report, indent=2))
        return 0 if report["allowed"] else 1
    except (OSError, ValueError) as err:
        print("Unable to check the release:", err, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
