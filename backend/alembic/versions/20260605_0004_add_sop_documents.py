"""add sop_documents table (SOP Upload + Gap Analysis)

Revision ID: 0004_sop_documents
Revises: 0003_batch_runs
Create Date: 2026-06-05

Adds the ``sop_documents`` table. An SOP captures what the agent *should* do:
``raw_content`` is the original uploaded text and ``sections`` holds the
LLM-parsed breakdown. ``agent_id`` is indexed (``ix_sop_documents_agent_id``) so
fetching the latest SOP for an agent is a cheap lookup.

Like the other migrations, this uses SQLAlchemy column types (not raw DDL) so it
renders correctly on MySQL (production) and SQLite (tests) alike. No DB-level
foreign key on ``agent_id`` — agent IDs are external (Provider) identifiers, not a
local table, exactly as ``benchmarks.agent_id`` and ``prompt_iterations.agent_id``
are modelled.
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004_sop_documents"
down_revision: Union[str, None] = "0003_batch_runs"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "sop_documents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("agent_id", sa.String(length=255), nullable=False),
        sa.Column("title", sa.String(length=500), nullable=False),
        sa.Column("raw_content", sa.Text(), nullable=False),
        sa.Column("sections", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_sop_documents_agent_id", "sop_documents", ["agent_id"])


def downgrade() -> None:
    op.drop_index("ix_sop_documents_agent_id", table_name="sop_documents")
    op.drop_table("sop_documents")
