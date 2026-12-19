"""Alembic migration tests."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from api.db.models import Base

_BACKEND = Path(__file__).resolve().parents[2]
_NEW = {"agent_revisions", "studio_calls", "cost_adjustments"}
_EXPECTED_TABLES = _NEW | {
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
    "sop_documents",
}


def _alembic_config(db_path: Path, monkeypatch) -> Config:
    """Build an Alembic Config pointed at a throwaway SQLite file.

    env.py reads the connection string from DATABASE_URL, so we set it here.
    """
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    cfg = Config(str(_BACKEND / "alembic.ini"))
    # Resolve script_location absolutely so the test is cwd-independent.
    cfg.set_main_option("script_location", str(_BACKEND / "alembic"))
    return cfg


def _schema_snapshot(db_path: Path) -> tuple[dict[str, dict[str, bool]], dict[str, set[str]]]:
    """Return ({table: {column: nullable}}, {table: pk_columns}) for a SQLite file."""
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        insp = inspect(engine)
        columns: dict[str, dict[str, bool]] = {}
        pks: dict[str, set[str]] = {}
        for table in insp.get_table_names():
            if table == "alembic_version":
                continue
            columns[table] = {c["name"]: bool(c["nullable"]) for c in insp.get_columns(table)}
            pks[table] = set(insp.get_pk_constraint(table).get("constrained_columns") or [])
        return columns, pks
    finally:
        engine.dispose()


def test_upgrade_head_creates_all_tables(tmp_path, monkeypatch):
    """`alembic upgrade head` builds every expected table."""
    db_path = tmp_path / "upgrade.db"
    cfg = _alembic_config(db_path, monkeypatch)

    command.upgrade(cfg, "head")

    columns, _ = _schema_snapshot(db_path)
    assert set(columns) == _EXPECTED_TABLES


def test_downgrade_to_base_drops_everything(tmp_path, monkeypatch):
    """`alembic downgrade base` tears the whole schema back down."""
    db_path = tmp_path / "roundtrip.db"
    cfg = _alembic_config(db_path, monkeypatch)

    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")

    columns, _ = _schema_snapshot(db_path)
    # Every application table is gone (only Alembic's bookkeeping table remains).
    assert columns == {}


def test_downgrade_one_reverts_latest_migration(tmp_path, monkeypatch):
    """Exercise the new migration and the previous SOP migration in both directions."""
    db_path = tmp_path / "one_step.db"
    cfg = _alembic_config(db_path, monkeypatch)

    # At head, sop_documents exists alongside the earlier-migration tables/columns.
    command.upgrade(cfg, "head")
    columns, _ = _schema_snapshot(db_path)
    assert set(columns) == _EXPECTED_TABLES
    assert "sop_documents" in columns
    assert "batch_run_id" in columns["test_run_sessions"]  # 0003 untouched by this step
    assert "cost_summary" in columns["test_run_sessions"]  # 0002 untouched by this step

    command.downgrade(cfg, "-1")
    columns, _ = _schema_snapshot(db_path)
    assert set(columns) == _EXPECTED_TABLES - _NEW
    # Down one more step to check SOP reversibility.
    command.downgrade(cfg, "-1")
    columns, _ = _schema_snapshot(db_path)
    assert set(columns) == _EXPECTED_TABLES - _NEW - {"sop_documents"}
    assert "batch_runs" in columns  # 0003 survives a single-step downgrade
    assert "batch_run_id" in columns["test_run_sessions"]
    assert "cost_summary" in columns["test_run_sessions"]

    # Back up to head: sop_documents restored (reversible).
    command.upgrade(cfg, "head")
    columns, _ = _schema_snapshot(db_path)
    assert set(columns) == _EXPECTED_TABLES
    assert "sop_documents" in columns


def test_migration_matches_orm_models(tmp_path, monkeypatch):
    """The migrated schema is column-for-column identical to Base.metadata.

    This is the safety net: if a model column is added/changed without a matching
    migration, this parity check fails. Compares table names, every column's
    nullability, and primary keys — the structural facts that must agree across
    backends (type *rendering* differs between MySQL and SQLite, so it's excluded).
    """
    # 1. Schema after migration.
    migrated_db = tmp_path / "migrated.db"
    cfg = _alembic_config(migrated_db, monkeypatch)
    command.upgrade(cfg, "head")
    migrated_cols, migrated_pks = _schema_snapshot(migrated_db)

    # 2. Schema built directly from the ORM models (the old init_db path).
    model_db = tmp_path / "models.db"
    model_engine = create_engine(f"sqlite:///{model_db}")
    Base.metadata.create_all(model_engine)
    model_engine.dispose()
    model_cols, model_pks = _schema_snapshot(model_db)

    assert set(migrated_cols) == set(model_cols)
    for table in model_cols:
        assert migrated_cols[table] == model_cols[table], f"column mismatch in {table}"
        assert migrated_pks[table] == model_pks[table], f"primary key mismatch in {table}"
