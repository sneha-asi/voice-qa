"""initial baseline — full Voice QA schema (10 tables)

Revision ID: 0001_initial
Revises:
Create Date: 2026-06-03

Baseline migration capturing the current schema defined in api.db.models. This
mirrors what ``Base.metadata.create_all`` produced via the old ``init_db()``
auto-create, so an existing database and a freshly-migrated one are identical.

Types are SQLAlchemy column types (not raw DDL), so this migration renders
correctly on MySQL (production) and SQLite (tests) alike.

The enum value sets are hard-coded here rather than imported from
``api.db.models`` so this baseline stays a frozen, self-contained snapshot
(a migration must keep applying even if the models are later refactored). The
strings are the SQLAlchemy enum *member names* the ORM persists — note that
``ValidationStatus`` and ``Verdict`` store ``pass_`` (the member name), matching
exactly what the old ``Base.metadata.create_all`` produced. The
``test_migration_matches_orm_models`` test guards that this stays in sync.
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Enum value sets (SQLAlchemy member names) — frozen copies of api.db.models.
_TEST_CASE_SOURCE = ("text", "openapi", "yaml", "data_harvester")
_RUN_STATUS = (
    "pending", "running", "awaiting_evaluation", "evaluated",
    "queued_for_review", "reviewed", "completed", "failed",
)
_SIMULATION_MODE = ("scripted", "goal_based", "voice_agent_to_agent")
_TURN_ROLE = ("user", "agent")
_VALIDATION_STATUS = ("pass_", "fail", "missing")
_VERDICT = ("pass_", "partial", "fail")
_REVIEW_STATUS = ("pending_review", "in_review", "approved", "overridden")
_PRIORITY = ("high", "medium", "low")


def upgrade() -> None:
    # ── test_case_specs (no FK deps) ────────────────────────────────────────
    op.create_table(
        "test_case_specs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("raw_requirement", sa.Text(), nullable=False),
        sa.Column("openapi_spec", sa.JSON(), nullable=True),
        sa.Column("source", sa.Enum(*_TEST_CASE_SOURCE, name="testcasesource"), nullable=False),
        sa.Column("yaml_scenario", sa.Text(), nullable=True),
        sa.Column("data_harvester_ref", sa.JSON(), nullable=True),
        sa.Column("structured_spec", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_by", sa.String(length=255), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )

    # ── benchmarks (no FK deps) ─────────────────────────────────────────────
    op.create_table(
        "benchmarks",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("agent_id", sa.String(length=36), nullable=False),
        sa.Column("target_scores", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_benchmarks_agent_id", "benchmarks", ["agent_id"])

    # ── test_run_sessions (FK -> test_case_specs; self-FK baseline_run_id) ──
    op.create_table(
        "test_run_sessions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("test_case_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.Enum(*_RUN_STATUS, name="runstatus"), nullable=False),
        sa.Column("agent_config_type", sa.String(length=50), nullable=True),
        sa.Column("voice_enabled", sa.Boolean(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("baseline_run_id", sa.String(length=36), nullable=True),
        sa.Column("drift_summary", sa.JSON(), nullable=True),
        sa.Column("recording_path", sa.Text(), nullable=True),
        sa.Column("livekit_room_name", sa.String(length=255), nullable=True),
        sa.Column("provider_agent_id", sa.String(length=255), nullable=True),
        sa.Column("created_by", sa.String(length=255), nullable=True),
        sa.ForeignKeyConstraint(["test_case_id"], ["test_case_specs.id"]),
        sa.ForeignKeyConstraint(["baseline_run_id"], ["test_run_sessions.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    # ── conversation_specs (FK -> test_case_specs) ──────────────────────────
    op.create_table(
        "conversation_specs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("test_case_id", sa.String(length=36), nullable=False),
        sa.Column("agent_endpoint", sa.Text(), nullable=True),
        sa.Column("agent_config", sa.JSON(), nullable=True),
        sa.Column("voice_config", sa.JSON(), nullable=True),
        sa.Column("simulation_mode", sa.Enum(*_SIMULATION_MODE, name="simulationmode"), nullable=False),
        sa.Column("persona", sa.JSON(), nullable=True),
        sa.Column("expected_flow", sa.JSON(), nullable=True),
        sa.Column("expected_tool_calls", sa.JSON(), nullable=True),
        sa.Column("success_criteria", sa.Text(), nullable=True),
        sa.Column("max_turns", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["test_case_id"], ["test_case_specs.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    # ── conversation_turns (FK -> test_run_sessions) ────────────────────────
    op.create_table(
        "conversation_turns",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("role", sa.Enum(*_TURN_ROLE, name="turnrole"), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("silence_before_ms", sa.Integer(), nullable=True),
        sa.Column("audio_ref", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(["session_id"], ["test_run_sessions.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    # ── tool_call_events (FK -> test_run_sessions) ──────────────────────────
    op.create_table(
        "tool_call_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("tool_name", sa.String(length=255), nullable=False),
        sa.Column("called_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("arguments", sa.JSON(), nullable=False),
        sa.Column("output", sa.JSON(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("validation_status", sa.Enum(*_VALIDATION_STATUS, name="validationstatus"), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["test_run_sessions.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    # ── evaluation_results (FK -> test_run_sessions, session_id UNIQUE) ─────
    op.create_table(
        "evaluation_results",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("verdict", sa.Enum(*_VERDICT, name="verdict"), nullable=False),
        sa.Column("confidence_score", sa.Float(), nullable=False),
        sa.Column("metric_results", sa.JSON(), nullable=False),
        sa.Column("deepeval_results", sa.JSON(), nullable=True),
        sa.Column("ragas_results", sa.JSON(), nullable=True),
        sa.Column("voice_metrics", sa.JSON(), nullable=True),
        sa.Column("raw_judge_response", sa.Text(), nullable=True),
        sa.Column("evaluated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["test_run_sessions.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("session_id"),
    )

    # ── review_cases (FK -> test_run_sessions, session_id UNIQUE) ───────────
    op.create_table(
        "review_cases",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.Enum(*_REVIEW_STATUS, name="reviewstatus"), nullable=False),
        sa.Column("decision", sa.Text(), nullable=True),
        sa.Column("override_note", sa.Text(), nullable=True),
        sa.Column("reviewed_by", sa.String(length=255), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["session_id"], ["test_run_sessions.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("session_id"),
    )

    # ── prompt_iterations (FK -> benchmarks, test_run_sessions) ─────────────
    op.create_table(
        "prompt_iterations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("agent_id", sa.String(length=36), nullable=False),
        sa.Column("benchmark_id", sa.String(length=36), nullable=True),
        sa.Column("prompt_text", sa.Text(), nullable=False),
        sa.Column("iteration_number", sa.Integer(), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("confidence_score", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["benchmark_id"], ["benchmarks.id"]),
        sa.ForeignKeyConstraint(["run_id"], ["test_run_sessions.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_prompt_iterations_agent_id", "prompt_iterations", ["agent_id"])

    # ── prompt_suggestions (FK -> test_run_sessions, benchmarks) ────────────
    op.create_table(
        "prompt_suggestions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("session_id", sa.String(length=36), nullable=False),
        sa.Column("benchmark_id", sa.String(length=36), nullable=True),
        sa.Column("priority", sa.Enum(*_PRIORITY, name="priority"), nullable=False),
        sa.Column("failure_mode", sa.Text(), nullable=False),
        sa.Column("suggestion", sa.Text(), nullable=False),
        sa.Column("expected_impact", sa.Text(), nullable=False),
        sa.Column("affected_metrics", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["test_run_sessions.id"]),
        sa.ForeignKeyConstraint(["benchmark_id"], ["benchmarks.id"]),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    # Drop in reverse dependency order so FK constraints never block a drop.
    op.drop_table("prompt_suggestions")
    op.drop_index("ix_prompt_iterations_agent_id", table_name="prompt_iterations")
    op.drop_table("prompt_iterations")
    op.drop_table("review_cases")
    op.drop_table("evaluation_results")
    op.drop_table("tool_call_events")
    op.drop_table("conversation_turns")
    op.drop_table("conversation_specs")
    op.drop_table("test_run_sessions")
    op.drop_index("ix_benchmarks_agent_id", table_name="benchmarks")
    op.drop_table("benchmarks")
    op.drop_table("test_case_specs")
