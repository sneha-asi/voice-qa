"""add batch_runs table + test_run_sessions.batch_run_id (batch regression)

Revision ID: 0003_batch_runs
Revises: 0002_cost_summary
Create Date: 2026-06-03

Adds the ``batch_runs`` table (one row per POST /simulation/batch-run) and a
nullable ``batch_run_id`` column on ``test_run_sessions`` linking each child run
to its batch. Nullable so existing single-run sessions stay valid with no backfill.

Like the other migrations, this uses SQLAlchemy column types (not raw DDL) so it
renders correctly on MySQL (production) and SQLite (tests) alike. The
``batch_run_id`` column is added without a DB-level foreign-key constraint: the
relationship is enforced at the ORM layer, and a plain ALTER ADD COLUMN keeps the
migration portable to SQLite (which cannot add a named FK via ALTER). The
``test_migration_matches_orm_models`` parity test compares column nullability and
primary keys (not FKs), so this stays in sync with ``api.db.models``.
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_batch_runs"
down_revision: Union[str, None] = "0002_cost_summary"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Enum value set (SQLAlchemy member names) — frozen copy of api.db.models.BatchRunStatus.
_BATCH_RUN_STATUS = ("pending", "running", "completed", "failed")


def upgrade() -> None:
    op.create_table(
        "batch_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("agent_id", sa.String(length=255), nullable=True),
        sa.Column("status", sa.Enum(*_BATCH_RUN_STATUS, name="batchrunstatus"), nullable=False),
        sa.Column("total_runs", sa.Integer(), nullable=False),
        sa.Column("completed_runs", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.add_column(
        "test_run_sessions",
        sa.Column("batch_run_id", sa.String(length=36), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("test_run_sessions", "batch_run_id")
    op.drop_table("batch_runs")
