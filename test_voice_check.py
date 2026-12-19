import unittest
from unittest.mock import patch
import check_voice


class TestVoiceCheck(unittest.TestCase):
    def test_success(self):
        with patch(
            "check_voice.request",
            side_effect=[
                {"id": "a"},
                {
                    "finished": True,
                    "usage": {"first_audio_ms": [45, 110]},
                    "economics": {"passed": True, "agent_usd": 0.002, "proof": {"write_count": 1}},
                },
            ],
        ) as req:
            r = check_voice.summarize([check_voice.call("xyz")])
            self.assertEqual((r["passed"], r["p95_first_audio_ms"]), (1, 110))
            self.assertFalse(req.call_args_list[0].args[1]["sandbox"])

    def test_timeout(self):
        with patch("check_voice.request", side_effect=[{"id": "a"}, TimeoutError(), {}]) as req:
            r = check_voice.summarize([check_voice.call("xyz")])
            self.assertEqual(r["unpriced"], 1)
            req.assert_called_with("calls/a/end", {})

    def test_duplicate_write(self):
        self.assertEqual(check_voice.summarize([dict(passed=True, writes=2)])["passed"], 0)

    def test_decline_requires_no_write(self):
        rows = [dict(passed=True, writes=1, goal="change"), dict(passed=True, writes=0, goal="decline")]
        self.assertEqual(check_voice.summarize(rows)["passed"], 2)
        rows[1]["writes"] = 1
        self.assertEqual(check_voice.summarize(rows)["passed"], 1)
