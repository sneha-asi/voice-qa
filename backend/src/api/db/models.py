"""SQLAlchemy async ORM models.

Database: MySQL (aiomysql driver). JSON columns used in place of PostgreSQL JSONB.
All PKs are UUID stored as CHAR(36). Timestamps use timezone-aware DateTime.
"""

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    UniqueConstraint,
    Integer,
    String,
    Text,
)
from sqlalchemy import event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class RunStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    awaiting_evaluation = "awaiting_evaluation"
    evaluated = "evaluated"
    queued_for_review = "queued_for_review"
    reviewed = "reviewed"
    completed = "completed"
    failed = "failed"


class TurnRole(str, enum.Enum):
    user = "user"
    agent = "agent"


class ValidationStatus(str, enum.Enum):
    pass_ = "pass"
    fail = "fail"
    missing = "missing"

    # Make .value return the canonical string so DB stores "pass", not "pass_"
    @classmethod
    def _missing_(cls, value):
        for member in cls:
            if member.value == value:
                return member
        return None


class Verdict(str, enum.Enum):
    pass_ = "pass"
    partial = "partial"
    fail = "fail"

    @classmethod
    def _missing_(cls, value):
        for member in cls:
            if member.value == value:
                return member
        return None


class ReviewStatus(str, enum.Enum):
    pending_review = "pending_review"
    in_review = "in_review"
    approved = "approved"
    overridden = "overridden"


class TestCaseSource(str, enum.Enum):
    text = "text"
    openapi = "openapi"
    yaml = "yaml"
    data_harvester = "data_harvester"


class Priority(str, enum.Enum):
    high = "high"
    medium = "medium"
    low = "low"


class SimulationMode(str, enum.Enum):
    scripted = "scripted"
    goal_based = "goal_based"
    voice_agent_to_agent = "voice_agent_to_agent"


class BatchRunStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class TestCaseSpec(Base):
    """Parsed test case from agent system prompt or requirements."""

    __tablename__ = "test_case_specs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    raw_requirement: Mapped[str] = mapped_column(Text, nullable=False)
    openapi_spec: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    source: Mapped[TestCaseSource] = mapped_column(
        Enum(TestCaseSource), nullable=False, default=TestCaseSource.text
    )
    yaml_scenario: Mapped[str | None] = mapped_column(Text, nullable=True)
    data_harvester_ref: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    structured_spec: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)  # Google email of creator

    conversation_specs: Mapped[list["ConversationSpec"]] = relationship(
        back_populates="test_case", cascade="all, delete-orphan"
    )
    sessions: Mapped[list["TestRunSession"]] = relationship(
        back_populates="test_case", cascade="all, delete-orphan"
    )


class ConversationSpec(Base):
    """Hydrated conversation plan for a single test scenario."""

    __tablename__ = "conversation_specs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    test_case_id: Mapped[str] = mapped_column(String(36), ForeignKey("test_case_specs.id"), nullable=False)
    agent_endpoint: Mapped[str | None] = mapped_column(Text, nullable=True)
    agent_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    voice_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    simulation_mode: Mapped[SimulationMode] = mapped_column(
        Enum(SimulationMode), nullable=False, default=SimulationMode.goal_based
    )
    persona: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    expected_flow: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    expected_tool_calls: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    success_criteria: Mapped[str | None] = mapped_column(Text, nullable=True)
    max_turns: Mapped[int] = mapped_column(Integer, nullable=False, default=20)

    test_case: Mapped["TestCaseSpec"] = relationship(back_populates="conversation_specs")


# Security: strip auth_headers from agent_config before persist
@event.listens_for(ConversationSpec.agent_config, "set")
def _strip_auth_headers(target, value, oldvalue, initiator):
    if isinstance(value, dict):
        value.pop("auth_headers", None)
    return value


class TestRunSession(Base):
    """A single test execution run against the agent under test."""

    __tablename__ = "test_run_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    test_case_id: Mapped[str] = mapped_column(String(36), ForeignKey("test_case_specs.id"), nullable=False)
    status: Mapped[RunStatus] = mapped_column(Enum(RunStatus), nullable=False, default=RunStatus.pending)
    agent_config_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    voice_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    baseline_run_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("test_run_sessions.id"), nullable=True
    )
    drift_summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # aggregated token usage + estimated USD cost for this run.
    # Shape: {calls, input_tokens, output_tokens, cached_tokens, total_tokens,
    #         estimated_cost_usd, by_model: {model: {...}}}. Populated by
    #         ConversationRunnerService from the per-run cost accumulator.
    cost_summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    recording_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    livekit_room_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    provider_agent_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)  # Google email of creator
    # when this run was dispatched as part of a batch, links to the BatchRun.
    # Nullable so single-run sessions (POST /simulation/run) stay valid with no batch.
    batch_run_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("batch_runs.id"), nullable=True)

    test_case: Mapped["TestCaseSpec"] = relationship(back_populates="sessions")
    batch_run: Mapped["BatchRun | None"] = relationship(back_populates="sessions")
    turns: Mapped[list["ConversationTurn"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", order_by="ConversationTurn.turn_index"
    )
    tool_calls: Mapped[list["ToolCallEvent"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    evaluation: Mapped["EvaluationResult | None"] = relationship(
        back_populates="session", uselist=False, cascade="all, delete-orphan"
    )
    review_case: Mapped["ReviewCase | None"] = relationship(
        back_populates="session", uselist=False, cascade="all, delete-orphan"
    )


class ConversationTurn(Base):
    """A single turn in a conversation (one user or agent message)."""

    __tablename__ = "conversation_turns"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(String(36), ForeignKey("test_run_sessions.id"), nullable=False)
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[TurnRole] = mapped_column(Enum(TurnRole), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    silence_before_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_ref: Mapped[str | None] = mapped_column(Text, nullable=True)

    session: Mapped["TestRunSession"] = relationship(back_populates="turns")


class ToolCallEvent(Base):
    """A tool call the agent makes during a conversation turn."""

    __tablename__ = "tool_call_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(String(36), ForeignKey("test_run_sessions.id"), nullable=False)
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    tool_name: Mapped[str] = mapped_column(String(255), nullable=False)
    called_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    arguments: Mapped[dict] = mapped_column(JSON, nullable=False)
    output: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    validation_status: Mapped[ValidationStatus] = mapped_column(
        Enum(ValidationStatus), nullable=False, default=ValidationStatus.missing
    )

    session: Mapped["TestRunSession"] = relationship(back_populates="tool_calls")


class EvaluationResult(Base):
    """LLM-as-judge evaluation result for a completed test run."""

    __tablename__ = "evaluation_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("test_run_sessions.id"), nullable=False, unique=True
    )
    verdict: Mapped[Verdict] = mapped_column(Enum(Verdict), nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    metric_results: Mapped[dict] = mapped_column(JSON, nullable=False)
    deepeval_results: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    ragas_results: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    voice_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    raw_judge_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    session: Mapped["TestRunSession"] = relationship(back_populates="evaluation")


class ReviewCase(Base):
    """Human review queue item for low-confidence evaluations."""

    __tablename__ = "review_cases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("test_run_sessions.id"), nullable=False, unique=True
    )
    status: Mapped[ReviewStatus] = mapped_column(
        Enum(ReviewStatus), nullable=False, default=ReviewStatus.pending_review
    )
    decision: Mapped[str | None] = mapped_column(Text, nullable=True)
    override_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    session: Mapped["TestRunSession"] = relationship(back_populates="review_case")


class Benchmark(Base):
    """Per-agent benchmark targets for the optimization loop."""

    __tablename__ = "benchmarks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    agent_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    target_scores: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)


class PromptIteration(Base):
    """Tracks prompt versions during the optimization loop.

    Each iteration stores the prompt text used and the resulting confidence score.
    """

    __tablename__ = "prompt_iterations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    agent_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    benchmark_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("benchmarks.id"), nullable=True)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    iteration_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    run_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("test_run_sessions.id"), nullable=True)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)


class PromptSuggestion(Base):
    """LLM-generated prompt improvement suggestion.

    Created when evaluation scores fall below benchmark targets.
    """

    __tablename__ = "prompt_suggestions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(String(36), ForeignKey("test_run_sessions.id"), nullable=False)
    benchmark_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("benchmarks.id"), nullable=True)
    priority: Mapped[Priority] = mapped_column(Enum(Priority), nullable=False, default=Priority.medium)
    failure_mode: Mapped[str] = mapped_column(Text, nullable=False)
    suggestion: Mapped[str] = mapped_column(Text, nullable=False)
    expected_impact: Mapped[str] = mapped_column(Text, nullable=False)
    affected_metrics: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)


class BatchRun(Base):
    """A batch of test runs dispatched together.

    Groups the N TestRunSession rows created from one POST /simulation/batch-run.
    Per-run progress (queued/running/completed/failed) is derived live from the
    child sessions; ``status`` and ``completed_runs`` are refreshed on each status
    read rather than incremented by the background tasks (avoids lost-update races
    when many runs finish concurrently in the same event loop).
    """

    __tablename__ = "batch_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    agent_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[BatchRunStatus] = mapped_column(
        Enum(BatchRunStatus), nullable=False, default=BatchRunStatus.pending
    )
    total_runs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completed_runs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    sessions: Mapped[list["TestRunSession"]] = relationship(back_populates="batch_run")


class SOPDocument(Base):
    """A Standard Operating Procedure document for an agent (SOP Upload + Gap Analysis).

    The SOP captures what the agent *should* do. ``raw_content`` is the original
    uploaded text; ``sections`` is the LLM-parsed breakdown — a list of
    ``{id, title, content, requirements[]}`` where each requirement is a specific
    behaviour the agent must exhibit. Gap analysis later compares these
    requirements against the agent's live prompt to find covered / partial / gap
    coverage. ``agent_id`` is indexed so the latest SOP for an agent is a cheap lookup.
    """

    __tablename__ = "sop_documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    agent_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    raw_content: Mapped[str] = mapped_column(Text, nullable=False)
    sections: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now, onupdate=_now
    )


class AgentRevision(Base):
    __tablename__ = "agent_revisions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    agent_id: Mapped[str] = mapped_column(String(48), index=True)
    version: Mapped[int] = mapped_column(Integer)
    profile: Mapped[dict] = mapped_column(JSON)
    created_by: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    __table_args__ = (UniqueConstraint("agent_id", "version", name="uq_agent_revision"),)


class StudioCall(Base):
    __tablename__ = "studio_calls"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    revision_id: Mapped[str] = mapped_column(ForeignKey("agent_revisions.id"))
    version: Mapped[int] = mapped_column(Integer, default=0)
    state: Mapped[dict] = mapped_column(JSON)
    rates: Mapped[dict] = mapped_column(JSON)
    requests: Mapped[dict] = mapped_column(JSON, default=dict)
    owner: Mapped[str | None] = mapped_column(String(255))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("test_run_sessions.id"))


class CostAdjustment(Base):
    __tablename__ = "cost_adjustments"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(ForeignKey("test_run_sessions.id"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(160))
    amounts: Mapped[dict] = mapped_column(JSON)
    created_by: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    __table_args__ = (UniqueConstraint("run_id", "version", name="uq_adjustment_revision"),)
