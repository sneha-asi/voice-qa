"""Check database initialization and upgrades for unversioned schemas."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from alembic import command
from alembic.config import Config

from api.db.bootstrap import classify_db_state, inspect_table_names, run_migrations

_BACKEND = Path(__file__).resolve().parents[2]


def _alembic_config(db_url: str) -> Config:
    """An Alembic Config pointed at a throwaway SQLite DB (cwd-independent)."""
    cfg = Config(str(_BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(_BACKEND / "alembic"))
    return cfg


def _column_names(db_path: Path, table: str) -> set[str]:
    """Read a table's column names off a SQLite file via PRAGMA."""
    conn = sqlite3.connect(db_path)
    try:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    finally:
        conn.close()

# The core application tables present in the 0001 baseline. Any one of them
# proves "the app schema already exists"; we key the classifier off the
# sentinel table name that bootstrap.py uses.
_LEGACY_AUTO_CREATED = {
    "test_case_specs",
    "conversation_specs",
    "test_run_sessions",
    "conversation_turns",
    "tool_call_events",
    "evaluation_results",
    "review_cases",
    "benchmarks",
    "prompt_iterations",
    "prompt_suggestions",
    "batch_runs",
}


class TestClassifyDbState:
    """The decision table that protects the first Alembic deploy."""

    def test_legacy_auto_created_db_needs_stamp(self):
        """App tables exist, no alembic_version → stamp the baseline first.

        This is the exact production shape that caused the outage.
        """
        assert classify_db_state(_LEGACY_AUTO_CREATED) == "stamp"

    def test_db_already_under_alembic_is_ok(self):
        """App tables + alembic_version → already migrated, just upgrade."""
        tables = _LEGACY_AUTO_CREATED | {"alembic_version"}
        assert classify_db_state(tables) == "ok"

    def test_fresh_empty_db_is_ok(self):
        """No tables at all → let Alembic build from scratch (no stamp)."""
        assert classify_db_state(set()) == "ok"

    def test_only_alembic_version_is_ok(self):
        """Version table but no app schema → not the legacy shape; don't stamp."""
        assert classify_db_state({"alembic_version"}) == "ok"

    def test_partial_app_schema_without_version_needs_stamp(self):
        """Even a single legacy app table with no version is the stamp case.

        We don't require the full set — any app table is the signal.
        """
        assert classify_db_state({"test_run_sessions"}) == "stamp"

    def test_any_non_version_table_without_version_needs_stamp(self):
        """Robustness: ANY non-bookkeeping table (not a fixed sentinel) → stamp.

        This is the residual bug behind the outage: production introspection
        surfaced a table set that did not contain the chosen sentinel, so the
        old check returned 'ok', skipped the stamp, and re-ran 0001 → "table
        already exists". Keying off "any app table" closes that gap.
        """
        assert classify_db_state({"benchmarks"}) == "stamp"
        assert classify_db_state({"some_legacy_table", "another_one"}) == "stamp"


class TestInspectTableNames:
    """The live path: introspect a real database and classify it."""

    def test_inspects_real_sqlite_and_classifies_stamp(self, tmp_path):
        """A DB carrying the sentinel table but no alembic_version → 'stamp'."""
        db_path = tmp_path / "legacy.db"
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("CREATE TABLE test_run_sessions (id TEXT PRIMARY KEY)")
            conn.commit()
        finally:
            conn.close()

        names = inspect_table_names(f"sqlite+aiosqlite:///{db_path}")
        assert "test_run_sessions" in names
        assert classify_db_state(names) == "stamp"

    def test_inspects_empty_sqlite_as_ok(self, tmp_path):
        """An empty database introspects to no tables → 'ok'."""
        db_path = tmp_path / "empty.db"
        # Touch the file so SQLite opens an (empty) database.
        sqlite3.connect(db_path).close()

        names = inspect_table_names(f"sqlite+aiosqlite:///{db_path}")
        assert names == set()
        assert classify_db_state(names) == "ok"


class TestRunMigrations:
    """End-to-end: prove the self-heal recovers the exact production shape.

    These tests drive the real Alembic migrations against a throwaway SQLite DB.
    They are plain ``def`` (not async): Alembic's env.py runs the async engine
    via ``asyncio.run``, which must not nest inside pytest-asyncio's loop.
    """

    def test_legacy_db_is_stamped_then_upgraded_to_head(self, tmp_path, monkeypatch):
        """Upgrade an unversioned baseline schema to the current revision."""
        db_path = tmp_path / "legacy.db"
        async_url = f"sqlite+aiosqlite:///{db_path}"
        monkeypatch.setenv("DATABASE_URL", async_url)

        # 1. Build the legacy 0001-era schema (no cost_summary, no batch_runs).
        cfg = _alembic_config(async_url)
        command.upgrade(cfg, "0001_initial")

        # 2. Keep application tables and drop the version marker.
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("DROP TABLE alembic_version")
            conn.commit()
        finally:
            conn.close()

        names = inspect_table_names(async_url)
        assert "test_run_sessions" in names
        assert "alembic_version" not in names
        assert "batch_runs" not in names  # 0003 not applied yet
        assert "cost_summary" not in _column_names(db_path, "test_run_sessions")

        # 3. Self-heal: stamp baseline, then upgrade only the additive migrations.
        action = run_migrations(async_url)

        assert action == "stamp"
        healed = inspect_table_names(async_url)
        assert "alembic_version" in healed  # bookmark now recorded
        assert "batch_runs" in healed  # 0003 applied
        assert "cost_summary" in _column_names(db_path, "test_run_sessions")  # 0002 applied

    def test_already_versioned_db_upgrades_without_stamp(self, tmp_path, monkeypatch):
        """A DB already under Alembic (has alembic_version) → plain upgrade."""
        db_path = tmp_path / "versioned.db"
        async_url = f"sqlite+aiosqlite:///{db_path}"
        monkeypatch.setenv("DATABASE_URL", async_url)

        # Bring it partway under Alembic control (stops at 0001, version row kept).
        cfg = _alembic_config(async_url)
        command.upgrade(cfg, "0001_initial")
        assert "alembic_version" in inspect_table_names(async_url)

        action = run_migrations(async_url)

        assert action == "ok"  # not the legacy shape — no stamp needed
        healed = inspect_table_names(async_url)
        assert "batch_runs" in healed  # upgrade still carried it to head

    def test_fresh_empty_db_builds_from_scratch(self, tmp_path, monkeypatch):
        """A genuinely empty DB → no stamp, Alembic builds the whole schema."""
        db_path = tmp_path / "fresh.db"
        async_url = f"sqlite+aiosqlite:///{db_path}"
        monkeypatch.setenv("DATABASE_URL", async_url)
        # Touch the file so it's a valid (empty) SQLite database.
        sqlite3.connect(db_path).close()

        action = run_migrations(async_url)

        assert action == "ok"
        healed = inspect_table_names(async_url)
        assert "alembic_version" in healed
        assert "batch_runs" in healed
        assert "cost_summary" in _column_names(db_path, "test_run_sessions")


class TestRunMigrationsSelfCorrects:
    """The belt-and-braces path: recover even when introspection lies.

    Classification depends on introspection, and in production introspection
    returned a table set that did NOT reflect the real schema — so the stamp
    was skipped and ``upgrade head`` re-ran 0001 against existing tables. These
    tests prove the fallback catches that exact "table already exists" symptom,
    stamps the baseline, and still reaches head — regardless of *why*
    introspection misfired.
    """

    def test_recovers_when_introspection_misses_existing_tables(
        self, tmp_path, monkeypatch
    ):
        """Recover when introspection misses existing baseline tables."""
        db_path = tmp_path / "blind.db"
        async_url = f"sqlite+aiosqlite:///{db_path}"
        monkeypatch.setenv("DATABASE_URL", async_url)

        # Build the legacy 0001-era schema, then strip the version bookmark so it
        # looks exactly like the production database did.
        cfg = _alembic_config(async_url)
        command.upgrade(cfg, "0001_initial")
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("DROP TABLE alembic_version")
            conn.commit()
        finally:
            conn.close()

        # Simulate the production introspection misfire: pretend the DB is empty,
        # so classify_db_state returns 'ok' and the stamp is (wrongly) skipped.
        import api.db.bootstrap as bootstrap_mod

        monkeypatch.setattr(
            bootstrap_mod, "inspect_table_names", lambda *a, **k: set()
        )

        action = run_migrations(async_url)

        # The fallback caught "table already exists", stamped, and retried.
        assert action == "stamp"
        # Real introspection (the test's own import is unaffected by the patch).
        healed = inspect_table_names(async_url)
        assert "alembic_version" in healed  # bookmark now recorded
        assert "batch_runs" in healed  # 0003 applied
        assert "cost_summary" in _column_names(db_path, "test_run_sessions")  # 0002

    def test_already_stamped_failure_is_not_retried(self, tmp_path, monkeypatch):
        """If we DID stamp and the upgrade still fails, the error must propagate.

        The fallback only fires for the un-stamped path; a genuine migration bug
        must not be masked or looped on.
        """
        db_path = tmp_path / "broken.db"
        async_url = f"sqlite+aiosqlite:///{db_path}"
        monkeypatch.setenv("DATABASE_URL", async_url)

        # Legacy shape so classify → 'stamp' (real introspection sees the table).
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("CREATE TABLE test_run_sessions (id TEXT PRIMARY KEY)")
            conn.commit()
        finally:
            conn.close()

        # Make the upgrade blow up unconditionally to confirm no retry/masking.
        import api.db.bootstrap as bootstrap_mod

        calls = {"n": 0}

        def _boom(cfg, rev):
            calls["n"] += 1
            raise RuntimeError("table already exists (simulated)")

        monkeypatch.setattr(bootstrap_mod.command, "upgrade", _boom)

        import pytest

        with pytest.raises(RuntimeError, match="simulated"):
            run_migrations(async_url)
        assert calls["n"] == 1  # upgrade attempted exactly once — no retry loop
