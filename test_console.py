"""Offline contract tests. Run with python3 -B -m unittest test_console."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from uuid import uuid4

from start import Console, Journal, AGENTS
from api.integrations.local.engine import Call, suggestions
from api.integrations.local.store import Conflict


def uid():
    return str(uuid4())


class SessionTests(unittest.TestCase):
    def setUp(self):
        box = TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.path = Path(box.name) / "data.sqlite"
        self.db = Journal(self.path)
        self.key = uid()
        self.db.create("local-delivery", "manual", self.key)

    def test_all_automatic_dialogues(self):
        for key in AGENTS:
            for scenario in ("standard", "retry", "decline", "correction"):
                with self.subTest(key=key, scenario=scenario):
                    call = Call(key, scenario)
                    for line in suggestions(key, scenario):
                        call.respond(line)
                    view = call.snapshot()
                    self.assertTrue(view["checked"])
                    self.assertEqual(
                        view["tool_count"],
                        {"standard": 2, "retry": 3, "decline": 1, "correction": 3}[scenario],
                    )
                    self.assertEqual(view["retries"], int(scenario == "retry"))
                    self.assertEqual(
                        view["agent_chars"],
                        sum(len(t["message"]) for t in call.turns if t["role"] == "agent"),
                    )

    def test_retries_are_idempotent(self):
        token = uid()
        request = (self.key, "turn", token, 0, "four eight two one")
        first = self.db.update(*request)
        self.assertEqual(first, self.db.update(*request))
        with self.assertRaises(Conflict):
            self.db.update(self.key, "turn", token, 0, "something else")
        self.assertEqual(first["phase"], "confirm")
        with self.assertRaises(Conflict):
            self.db.update(self.key, "turn", uid(), 0, "yes")
        self.assertEqual(len(Journal(self.path).get(self.key)["turns"]), 3)

    def test_parallel_confirmation_once(self):
        self.db.update(self.key, "turn", uid(), 0, "4821")

        def writer(_):
            try:
                return self.db.update(self.key, "turn", uid(), 1, "yes")["outcome"]
            except Conflict:
                return "stale"

        with ThreadPoolExecutor(4) as pool:
            outcomes = list(pool.map(writer, range(4)))
        self.assertEqual(outcomes.count("completed"), 1)
        self.assertEqual(self.db.get(self.key)["tool_count"], 2)

    def test_handoff_has_no_side_effect_on_other_calls(self):
        a = Call("local-service")
        for _ in range(3):
            a.respond("9999")
        self.assertTrue(a.handoff)
        self.assertEqual(a.outcome, "handed_off")
        self.assertFalse(a.snapshot()["checked"])
        self.assertFalse(self.db.get(self.key)["events"])

    def test_reconfirm_on_reference_change(self):
        a = Call("local-service")
        a.respond("yes")
        self.assertEqual(a.phase, "lookup")
        a.respond("7512")
        a.respond("yes 7777")
        a.respond("yes")
        self.assertEqual(a.slot, a.agent.original)
        a.respond("7512")
        a.respond("yes if available next month")
        self.assertFalse(a.outcome)
        a.respond("No, don't change it")
        self.assertEqual(a.slot, a.agent.original)
        self.assertEqual(a.outcome, "declined")

    def test_stopped_does_not_accept_turn(self):
        self.db.update(self.key, "end", uid(), 0)
        with self.assertRaises(Conflict):
            self.db.update(self.key, "turn", uid(), 0, "hello")

    def test_validation(self):
        for bad in ("", " " * 6, "x" * 601, None):
            with self.assertRaises(ValueError):
                self.db.update(self.key, "turn", uid(), 0, bad)
        self.assertEqual(self.db.get(self.key)["version"], 0)
        self.assertRaises(ValueError, Call, "unknown")
        self.assertRaises(ValueError, Call, "local-service", "unknown")

    def http(self, path, body=None, origin="http://localhost:8000"):
        data = json.dumps(body).encode() if body is not None else b""
        verb = "POST" if data else "GET"
        head = (
            f"{verb} {path} HTTP/1.0\r\nHost: localhost:8000\r\nOrigin: {origin}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
        ).encode()
        result = io.BytesIO()
        sock = SimpleNamespace(makefile=lambda *_: io.BytesIO(head + data), sendall=result.write)
        Console(sock, ("127.0.0.1", 1234), SimpleNamespace(server_port=8000, journal=self.db))
        headers, content = result.getvalue().split(b"\r\n\r\n", 1)
        return int(headers.split()[1]), json.loads(content) if b"application/json" in headers else content

    def test_suite_rates_and_recovery(self):
        status, rates = self.http("/rates")
        self.assertEqual(status, 200)
        rates["handoff"] = 7.25
        self.assertEqual(self.http("/rates", rates)[0], 200)
        self.assertEqual(self.http("/rates", {"unknown": 1})[0], 400)
        for automatic in (False, True):
            key = uid()
            status, result = self.http(
                "/calls",
                dict(
                    id=key,
                    agent_id="local-service",
                    scenario="handoff",
                    build="v2" if automatic else "v1",
                    retry_once=automatic,
                ),
            )
            self.assertEqual(status, 201)
            for message in suggestions("local-service", "handoff"):
                status, result = self.http(
                    "/calls/" + key + "/turn", dict(version=result["version"], nonce=uid(), message=message)
                )
                self.assertEqual(status, 200)
                if result["outcome"]:
                    break
            self.assertEqual(result["checked"], automatic)
            self.assertEqual(result["economics"]["failure_usd"], 0 if automatic else 7.25)
            self.assertEqual(result["economics"]["passed"], automatic)

    def test_recovery_pairs(self):
        for i in range(3):
            code, data = self.http("/recovery/" + str(i))
            self.assertEqual(code, 200)
            old, new = data["runs"]
            self.assertEqual(old["summary"]["passed"], 5)
            self.assertEqual(new["summary"]["passed"], 7)
            self.assertTrue(old["cases"]["false_ack"]["proof"]["false_confirmation"])
            self.assertFalse(new["cases"]["false_ack"]["proof"]["false_confirmation"])
            self.assertEqual(new["cases"]["lost_ack"]["writes"], 1)
            self.assertEqual(new["cases"]["lost_ack"]["attempts"], 1)
            self.assertEqual(new["cases"]["outage"]["outcome"], "handed_off")
        self.assertEqual(self.http("/recovery/7")[0], 404)
        self.db.rates({**self.db.rates(), "handoff": 8})
        self.assertEqual(self.http("/recovery/1")[1]["runs"][1]["summary"]["failure_usd"], 24)

    def test_http_contract(self):
        for path in ("/", "/console.js", "/samples.js", "/style.css"):
            self.assertEqual(self.http(path)[0], 200)
        self.assertEqual(self.http("/../start.py")[0], 404)
        self.assertEqual(self.http("/calls", origin="https://example.org")[0], 403)
        self.assertEqual(self.http("/calls", {})[0], 400)
        self.assertEqual(self.http("/calls/" + uid())[0], 404)
        self.assertEqual(len(self.http("/agents/provider")[1]["agents"]), 2)
        self.assertTrue(self.http("/agents/provider/local-service")[1]["tools"])
        key = uid()
        status, initial = self.http("/calls", dict(id=key, agent_id="local-service", scenario="standard"))
        self.assertEqual(status, 201)
        self.assertEqual(initial["phase"], "lookup")
        for i, message in enumerate(["7512", "yes"]):
            status, call = self.http("/calls/" + key + "/turn", dict(version=i, nonce=uid(), message=message))
            self.assertEqual(status, 200)
        self.assertTrue(call["checked"])
        self.assertEqual(self.http("/calls/" + key)[1], call)
        self.assertEqual(len(self.http("/calls")[1]), 2)
        self.assertEqual(self.http("/calls/" + key + "/end", dict(version=2, nonce=uid()))[0], 409)


if __name__ == "__main__":
    unittest.main()
