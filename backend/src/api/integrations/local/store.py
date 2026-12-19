"""SQLite call journal, with one transaction per accepted turn."""

import json
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import asdict

from .engine import Call
from pathlib import Path
from api.costing import read_rates, save_rates


class Conflict(ValueError):
    pass


class Journal:
    def __init__(self, path):
        self.path = path
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS calls (
                  id TEXT PRIMARY KEY, created REAL NOT NULL, state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS receipts (
                  id TEXT NOT NULL, nonce TEXT NOT NULL, request TEXT NOT NULL,
                  PRIMARY KEY(id,nonce)
                );
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    @staticmethod
    def load(db, key):
        row = db.execute("SELECT state FROM calls WHERE id=?", (key,)).fetchone()
        if not row:
            raise LookupError("Unknown call")
        return Call(**json.loads(row[0]))

    def list(self):
        with closing(self.connect()) as db:
            return [
                dict(id=key, created=created, **Call(**json.loads(data)).snapshot())
                for key, created, data in db.execute("SELECT * FROM calls ORDER BY created DESC LIMIT 50")
            ]

    def get(self, key):
        with closing(self.connect()) as db:
            return dict(id=key, **self.load(db, key).snapshot())

    def rates(self, values=None):
        path = Path(self.path).with_suffix(".rates.json")
        return read_rates(path) if values is None else save_rates(values, path)

    def create(self, agent_id, scenario, key, build="v1", impact="auto", retry_once=False):
        if str(uuid.UUID(key)) != key:
            raise ValueError("Invalid call ID")
        state = Call(
            agent_id, scenario, build=build, rates=self.rates(), impact=impact, retry_once=retry_once
        )
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO calls VALUES(?,?,?)", (key, time.time(), json.dumps(asdict(state)))
            )
            state = self.load(db, key)
            if (state.agent_id, state.scenario, state.build, state.impact, state.retry_once) != (
                agent_id,
                scenario,
                build,
                impact,
                retry_once,
            ):
                raise Conflict("Call ID already used")
        return dict(id=key, **state.snapshot())

    def update(self, key, action, nonce, version, message=""):
        if str(uuid.UUID(nonce)) != nonce or type(version) is not int:
            raise ValueError("Invalid turn ID or version")
        request = json.dumps([action, version, message])
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            state = self.load(db, key)
            receipt = db.execute(
                "SELECT request FROM receipts WHERE id=? AND nonce=?", (key, nonce)
            ).fetchone()
            if receipt:
                if request != receipt[0]:
                    raise Conflict("Turn ID already used")
            else:
                if state.outcome or version != len(state.turns) // 2:
                    raise Conflict("Call changed. Reload the latest turn.")
                if action == "end":
                    state.close()
                elif action == "turn":
                    state.respond(message)
                else:
                    raise ValueError("Unknown operation")
                db.execute("INSERT INTO receipts VALUES(?,?,?)", (key, nonce, request))
                db.execute("UPDATE calls SET state=? WHERE id=?", (json.dumps(asdict(state)), key))
        return dict(id=key, **state.snapshot())
