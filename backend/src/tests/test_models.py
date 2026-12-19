"""Tests for SQLAlchemy ORM models — verifies all models exist with correct fields."""
import uuid
import pytest
from datetime import datetime, timezone


class TestTestCaseSpec:
    def test_model_importable(self):
        from api.db.models import TestCaseSpec
        assert TestCaseSpec is not None

    def test_has_required_columns(self):
        from api.db.models import TestCaseSpec
        cols = {c.name for c in TestCaseSpec.__table__.columns}
        assert {"id", "raw_requirement", "openapi_spec", "structured_spec", "created_at"}.issubset(cols)

    def test_instantiation(self):
        from api.db.models import TestCaseSpec
        record = TestCaseSpec(
            id=str(uuid.uuid4()),
            raw_requirement="User should book a flight",
            structured_spec={"intent": "book_flight"},
        )
        assert record.raw_requirement == "User should book a flight"

    def test_openapi_spec_nullable(self):
        from api.db.models import TestCaseSpec
        col = TestCaseSpec.__table__.columns["openapi_spec"]
        assert col.nullable is True


class TestConversationSpec:
    def test_model_importable(self):
        from api.db.models import ConversationSpec
        assert ConversationSpec is not None

    def test_has_required_columns(self):
        from api.db.models import ConversationSpec
        cols = {c.name for c in ConversationSpec.__table__.columns}
        assert {"id", "test_case_id", "agent_endpoint", "persona", "expected_flow",
                "expected_tool_calls", "success_criteria", "max_turns"}.issubset(cols)

    def test_max_turns_default(self):
        from api.db.models import ConversationSpec
        col = ConversationSpec.__table__.columns["max_turns"]
        assert col.default.arg == 20


class TestTestRunSession:
    def test_model_importable(self):
        from api.db.models import TestRunSession
        assert TestRunSession is not None

    def test_has_required_columns(self):
        from api.db.models import TestRunSession
        cols = {c.name for c in TestRunSession.__table__.columns}
        assert {"id", "test_case_id", "status", "started_at", "completed_at",
                "baseline_run_id", "drift_summary"}.issubset(cols)

    def test_status_enum_values(self):
        from api.db.models import RunStatus
        valid = {"pending", "running", "awaiting_evaluation", "evaluated",
                 "queued_for_review", "reviewed", "completed", "failed"}
        assert {e.value for e in RunStatus} == valid


class TestConversationTurn:
    def test_model_importable(self):
        from api.db.models import ConversationTurn
        assert ConversationTurn is not None

    def test_has_required_columns(self):
        from api.db.models import ConversationTurn
        cols = {c.name for c in ConversationTurn.__table__.columns}
        assert {"id", "session_id", "turn_index", "role", "message", "timestamp", "latency_ms"}.issubset(cols)

    def test_role_enum_values(self):
        from api.db.models import TurnRole
        assert {e.value for e in TurnRole} == {"user", "agent"}

    def test_latency_ms_nullable(self):
        from api.db.models import ConversationTurn
        col = ConversationTurn.__table__.columns["latency_ms"]
        assert col.nullable is True


class TestToolCallEvent:
    def test_model_importable(self):
        from api.db.models import ToolCallEvent
        assert ToolCallEvent is not None

    def test_has_required_columns(self):
        from api.db.models import ToolCallEvent
        cols = {c.name for c in ToolCallEvent.__table__.columns}
        assert {"id", "session_id", "turn_index", "tool_name", "called_at",
                "arguments", "output", "duration_ms", "validation_status"}.issubset(cols)

    def test_validation_status_enum_values(self):
        from api.db.models import ValidationStatus
        assert {e.value for e in ValidationStatus} == {"pass", "fail", "missing"}


class TestEvaluationResult:
    def test_model_importable(self):
        from api.db.models import EvaluationResult
        assert EvaluationResult is not None

    def test_has_required_columns(self):
        from api.db.models import EvaluationResult
        cols = {c.name for c in EvaluationResult.__table__.columns}
        assert {"id", "session_id", "verdict", "confidence_score",
                "metric_results", "raw_judge_response", "evaluated_at"}.issubset(cols)

    def test_verdict_enum_values(self):
        from api.db.models import Verdict
        assert {e.value for e in Verdict} == {"pass", "partial", "fail"}


class TestReviewCase:
    def test_model_importable(self):
        from api.db.models import ReviewCase
        assert ReviewCase is not None

    def test_has_required_columns(self):
        from api.db.models import ReviewCase
        cols = {c.name for c in ReviewCase.__table__.columns}
        assert {"id", "session_id", "status", "decision",
                "override_note", "reviewed_by", "reviewed_at"}.issubset(cols)

    def test_review_status_enum_values(self):
        from api.db.models import ReviewStatus
        assert {e.value for e in ReviewStatus} == {"pending_review", "in_review", "approved", "overridden"}


class TestSOPDocument:
    """SOP document model (Standard Operating Procedure upload + gap analysis)."""

    def test_model_importable(self):
        from api.db.models import SOPDocument
        assert SOPDocument is not None

    def test_has_required_columns(self):
        from api.db.models import SOPDocument
        cols = {c.name for c in SOPDocument.__table__.columns}
        assert {"id", "agent_id", "title", "raw_content", "sections",
                "created_at", "updated_at"}.issubset(cols)

    def test_tablename(self):
        from api.db.models import SOPDocument
        assert SOPDocument.__tablename__ == "sop_documents"

    def test_agent_id_indexed_and_required(self):
        from api.db.models import SOPDocument
        col = SOPDocument.__table__.columns["agent_id"]
        assert col.index is True
        assert col.nullable is False

    def test_sections_nullable(self):
        # sections are populated by the LLM parse step, so an SOP can exist before parsing.
        from api.db.models import SOPDocument
        assert SOPDocument.__table__.columns["sections"].nullable is True

    def test_raw_content_required(self):
        from api.db.models import SOPDocument
        assert SOPDocument.__table__.columns["raw_content"].nullable is False

    def test_instantiation(self):
        from api.db.models import SOPDocument
        record = SOPDocument(
            id=str(uuid.uuid4()),
            agent_id="agent-123",
            title="Late Delivery",
            raw_content="If the customer reports a late delivery, fetch the order status first.",
            sections=[{"id": "s1", "title": "Verify order", "content": "...", "requirements": []}],
        )
        assert record.agent_id == "agent-123"
        assert record.title == "Late Delivery"
        assert record.sections[0]["id"] == "s1"
