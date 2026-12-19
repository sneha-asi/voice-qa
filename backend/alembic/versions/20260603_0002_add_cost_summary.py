"""add cost_summary to test_run_sessions (per-run cost tracking)

Revision ID: 0002_cost_summary
Revises: 0001_initial
Create Date: 2026-06-03

Adds a nullable JSON ``cost_summary`` column to ``test_run_sessions`` so each run
can store its aggregated token usage and estimated USD cost (computed by the
per-run cost accumulator in ``api.llm.cost``). Nullable so every existing row
stays valid with no backfill.

Uses ``sa.JSON()`` (not raw DDL) so it renders as MySQL JSON in production and
as JSON/TEXT on the SQLite test backend alike.
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_cost_summary"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "test_run_sessions",
        sa.Column("cost_summary", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("test_run_sessions", "cost_summary")
