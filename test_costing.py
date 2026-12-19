"""Run alongside the console tests with python3 -B -m unittest."""

import unittest
import tempfile
import uuid
from pathlib import Path

from start import Journal
from api.costing import DEFAULTS, card, price, summarize, totals
from api.integrations.local.engine import Call, suggestions


class PricingTests(unittest.TestCase):
    def record(self, **options):
        return price(
            **dict(
                dict(turns=[], events=[], verdict="pass", rates=DEFAULTS, agent="test", task="Book a visit"),
                **options,
            )
        )

    def test_success_of_other_operation_cannot_hide_failed_write(self):
        def event(key, ok):
            return dict(name="reserve", arguments={"operation_id": key}, output={"ok": ok})

        events = [event("first", False), event("other", True)]
        bad = self.record(events=events, required_tool="reserve")
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["unresolved_tools"], ["reserve"])
        events.append(event("first", True))
        self.assertTrue(self.record(events=events, required_tool="reserve")["passed"])

    def test_failed_handoff(self):
        rates = dict.fromkeys(DEFAULTS, 0)
        rates.update(platform_min=0.09, handoff=5)
        row = self.record(rates=rates, elapsed=240, usage={"outcome": "handed_off"})
        self.assertEqual(
            (row["agent_usd"], row["waste_usd"], row["failure_usd"], row["total_usd"]), (0.36, 0.36, 5, 5.36)
        )
        self.assertFalse(row["passed"])
        self.assertIsNone(totals([row])["per_success_usd"])
        combined = totals([row, self.record(rates=rates, elapsed=120)])
        self.assertEqual(combined["per_success_usd"], 5.54)
        self.assertEqual(combined["pass_rate"], 0.5)

    def test_tool_evidence_overrides_claim_then_recovers(self):
        events = [dict(name="book", output={"ok": False}, turn_index=3)]
        self.assertFalse(self.record(events=events)["passed"])
        self.assertFalse(self.record(events=events + [dict(name="lookup", output={"ok": True})])["passed"])
        events.append(dict(name="book", output={"ok": True}, turn_index=5))
        row = self.record(events=events)
        self.assertTrue(row["passed"])
        self.assertEqual(row["waste_usd"], DEFAULTS["tool_call"])
        self.assertEqual(row["agent_usd"], row["waste_usd"] * 2)

    def test_repeated_speech_and_pauses(self):
        turns = [
            dict(role="user", message="Friday?", turn_index=0),
            dict(role="user", message="friday", silence_before_ms=3000, turn_index=2),
        ]
        row = self.record(turns=turns, telephony=True)
        self.assertEqual({x["reason"] for x in row["evidence"]}, {"Silence", "Repeated speech"})
        self.assertGreater(row["waste_usd"], 0)
        self.assertLessEqual(row["waste_usd"], row["agent_usd"])

    def test_cost_source_and_text_exclusions(self):
        usage = dict(
            audio={"user": dict(seconds=60, characters=2000), "agent": dict(seconds=30, characters=1000)},
            agent_model_calls=2,
            agent_model_cost_usd=0.121,
        )
        row = self.record(usage=usage, telephony=False)
        self.assertEqual([x["usd"] for x in row["ledger"]], [0.007, 0.121, 0.016, 0, 0, 0.06])
        self.assertEqual(self.record(usage=usage, mode="text", telephony=True)["total_usd"], 0.121)
        self.assertEqual(self.record(remote=True, elapsed=60)["ledger"][1]["usd"], 0.025)

    def test_summary_includes_failures_and_separates_cohorts(self):
        rows = [
            self.record(build="v2", elapsed=60),
            self.record(build="v2", verdict="fail", impact="callback"),
            self.record(build="v1", elapsed=60),
            self.record(agent="another"),
            self.record(mode="text"),
            self.record(verdict=None),
        ]
        data = summarize(rows)
        self.assertEqual(len(data["tasks"]), 4)
        self.assertEqual(data["summary"]["ungraded"], 1)
        self.assertEqual(data["tasks"][0]["delta_per_success_usd"], 2)
        self.assertEqual(data["tasks"][0]["delta_pass_rate"], -0.5)
        self.assertEqual(data["tasks"][0]["previous"], "v1")
        self.assertIsNone(totals([])["per_success_usd"])

    def test_validation_and_price_lock(self):
        for x in (-1, 1_000_001, None, "0", False, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                card(dict(DEFAULTS, handoff=x))
        with tempfile.TemporaryDirectory() as tmp:
            db = Journal(Path(tmp) / "calls.sqlite3")
            key = str(uuid.uuid4())
            db.create("local-service", "handoff", key, "v2")
            db.rates(dict(DEFAULTS, handoff=20))
            for n, line in enumerate(suggestions("local-service", "handoff")):
                db.update(key, "turn", str(uuid.uuid4()), n, line)
            row = db.get(key)["economics"]
            self.assertFalse(row["passed"])
            self.assertEqual(row["failure_usd"], 5)
            self.assertEqual(row["agent_usd"], row["waste_usd"])
            self.assertEqual(db.rates()["handoff"], 20)

    def test_all_sample_outcomes(self):
        for scenario in ("retry", "handoff", "correction", "standard", "decline"):
            c = Call("local-service", scenario)
            for line in suggestions(c.agent_id, scenario):
                c.respond(line)
            snapshot = c.snapshot()
            self.assertEqual(snapshot["checked"], snapshot["economics"]["passed"])
            self.assertEqual(snapshot["checked"], scenario != "handoff")


class RecoveryPricingTests(unittest.TestCase):
    def test_declines_are_not_changes(self):
        from api.integrations.local.records import compare_recovery
        a, b = [v["summary"] for v in compare_recovery(1, DEFAULTS)["runs"]]
        for row, passes, changes, amount in [(a, 5, 3, 6.76), (b, 7, 5, 3.06)]:
            self.assertEqual((row["passed"], row["verified_changes"]), (passes, changes))
            self.assertEqual((row["attempts"], row["change_attempts"]), (10, 8))
            self.assertEqual(round(row["per_verified_change_usd"], 2), amount)
        self.assertIsNone(totals([])["per_verified_change_usd"])
