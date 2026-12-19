"""Versioned workflows, durable conversations and append-only billing adjustments."""

from alembic import op
import sqlalchemy as sa

revision = "0005_studio"
down_revision = "0004_sop_documents"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "agent_revisions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("agent_id", sa.String(48), nullable=False, index=True),
        sa.Column("version", sa.Integer, nullable=False),
        sa.Column("profile", sa.JSON, nullable=False),
        sa.Column("created_by", sa.String(255)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("agent_id", "version", name="uq_agent_revision"),
    )
    op.create_table(
        "studio_calls",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("revision_id", sa.String(36), sa.ForeignKey("agent_revisions.id"), nullable=False),
        sa.Column("version", sa.Integer, nullable=False),
        sa.Column("state", sa.JSON, nullable=False),
        sa.Column("rates", sa.JSON, nullable=False),
        sa.Column("requests", sa.JSON, nullable=False),
        sa.Column("owner", sa.String(255)),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("test_run_sessions.id")),
    )
    op.create_table(
        "cost_adjustments",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("test_run_sessions.id"), index=True, nullable=False),
        sa.Column("version", sa.Integer, nullable=False),
        sa.Column("source", sa.String(160), nullable=False),
        sa.Column("amounts", sa.JSON, nullable=False),
        sa.Column("created_by", sa.String(255)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("run_id", "version", name="uq_adjustment_revision"),
    )


def downgrade():
    for table in ("cost_adjustments", "studio_calls", "agent_revisions"):
        op.drop_table(table)
