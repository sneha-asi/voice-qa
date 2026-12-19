"""Tests for structured JSON logging.

Verifies the JSON formatter emits one valid JSON object per log line with the
required fields (timestamp, level, component, message), that
request_id is pulled from the contextvar set by the request-id middleware, and
that structured extras (duration_ms, session_id, agent_id, ...) and exceptions
are surfaced. Also checks that configure_logging() is idempotent.
"""
import json
import logging
import sys

import pytest

from api.logging_config import (
    JsonFormatter,
    RequestIdFilter,
    bind_request_id,
    configure_logging,
    request_id_ctx,
    reset_request_id,
)


def _make_record(
    *, name="api.routes.example", level=logging.INFO, msg="hello", args=None, exc_info=None
) -> logging.LogRecord:
    return logging.LogRecord(name, level, __file__, 10, msg, args, exc_info)


def _format(record: logging.LogRecord) -> dict:
    """Run the record through the filter + formatter like the real handler does."""
    RequestIdFilter().filter(record)
    return json.loads(JsonFormatter().format(record))


class TestJsonFormatter:
    def test_emits_valid_json_with_core_fields(self):
        out = _format(_make_record(msg="hello world"))
        assert out["level"] == "INFO"
        assert out["component"] == "api.routes.example"
        assert out["message"] == "hello world"
        assert out["timestamp"].endswith("Z")  # ISO-8601 UTC

    def test_includes_request_id_from_contextvar(self):
        token = bind_request_id("req-123")
        try:
            out = _format(_make_record())
            assert out["request_id"] == "req-123"
        finally:
            reset_request_id(token)

    def test_omits_request_id_when_unset(self):
        # No request in flight → key should be absent, not null.
        assert request_id_ctx.get() is None
        out = _format(_make_record())
        assert "request_id" not in out

    def test_includes_duration_ms_extra(self):
        rec = _make_record(msg="request handled")
        rec.duration_ms = 12.5
        out = _format(rec)
        assert out["duration_ms"] == 12.5

    def test_surfaces_arbitrary_structured_extras(self):
        rec = _make_record()
        rec.session_id = "sess-9"
        rec.agent_id = "agent-1"
        out = _format(rec)
        assert out["session_id"] == "sess-9"
        assert out["agent_id"] == "agent-1"

    def test_message_with_args_is_interpolated(self):
        out = _format(_make_record(msg="run %s done", args=("r1",)))
        assert out["message"] == "run r1 done"

    def test_captures_exception_traceback(self):
        try:
            raise ValueError("boom")
        except ValueError:
            rec = _make_record(level=logging.ERROR, msg="failed", exc_info=sys.exc_info())
        out = _format(rec)
        assert "ValueError: boom" in out["exception"]

    def test_output_is_single_line(self):
        line = JsonFormatter().format(_make_record(msg="multi\nline"))
        assert "\n" not in line  # message newlines must be JSON-escaped, not raw


class TestConfigureLogging:
    def test_installs_single_json_handler_idempotently(self):
        configure_logging()
        configure_logging()
        root = logging.getLogger()
        json_handlers = [h for h in root.handlers if getattr(h, "_voice_qa_json", False)]
        assert len(json_handlers) == 1
        assert isinstance(json_handlers[0].formatter, JsonFormatter)
        # Filter must not be stacked on repeat calls.
        assert sum(isinstance(f, RequestIdFilter) for f in json_handlers[0].filters) == 1

    def test_respects_log_level_env(self, monkeypatch):
        monkeypatch.setenv("LOG_LEVEL", "WARNING")
        configure_logging()
        assert logging.getLogger().level == logging.WARNING
        configure_logging("INFO")  # restore for the rest of the suite

    def test_keeps_sqlalchemy_engine_quiet(self):
        configure_logging("INFO")
        assert logging.getLogger("sqlalchemy.engine").level == logging.WARNING
