"""Exercise CI exit codes without an external server."""

import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch
from check_release import main


class ReleaseTest(unittest.TestCase):
    def run_check(self, result):
        with patch("urllib.request.build_opener") as opener, redirect_stdout(io.StringIO()), redirect_stderr(
            io.StringIO()
        ):
            if isinstance(result, Exception):
                opener.return_value.open.side_effect = result
            else:
                opener.return_value.open.return_value = io.BytesIO(json.dumps(result).encode())
            rc = main(
                [
                    "current",
                    "--baseline",
                    "previous",
                    "--min-pass",
                    ".95",
                    "--max-usd",
                    ".70",
                    "--require-reconciled",
                ]
            )
            data = json.loads(opener.return_value.open.call_args.args[0].data)
            self.assertEqual(
                (
                    data["baseline_id"],
                    data["min_pass_rate"],
                    data["max_per_success_usd"],
                    data["require_reconciled"],
                ),
                ("previous", 0.95, 0.70, True),
            )
            return rc

    def test_allow(self):
        self.assertEqual(self.run_check({"allowed": True}), 0)

    def test_block(self):
        self.assertEqual(self.run_check({"allowed": False}), 1)

    def test_malformed_or_offline(self):
        for obj in (None, {}, {"allowed": "false"}, TimeoutError()):
            self.assertEqual(self.run_check(obj), 2)


if __name__ == "__main__":
    unittest.main()
