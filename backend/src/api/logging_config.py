"""Structured JSON logging for the Voice QA backend.

Every log line is emitted as a single JSON object containing (at minimum)
``timestamp``, ``level``, ``component`` and ``message`` — plus ``request_id``
when a request is in flight and any structured fields passed via ``extra=``
(``duration_ms``, ``session_id``, ``agent_id`` …).

``request_id`` is propagated through a ``ContextVar`` set by the request-id
middleware in :mod:`api.main`, so existing ``logger.info(...)`` calls
automatically gain the correlation id without touching every call site.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
from contextvars import ContextVar, Token

# Set per-request by the api.main request-id middleware; None outside a request.
request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)

# Attributes that exist on a vanilla LogRecord. Anything *not* in this set was
# attached via ``extra=`` and should be surfaced in the JSON payload.
_RESERVED_RECORD_ATTRS = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "taskName", "message", "asctime", "request_id",
}


class RequestIdFilter(logging.Filter):
    """Stamp every record with the current request_id (may be None)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_ctx.get()
        return True


class JsonFormatter(logging.Formatter):
    """Render a LogRecord as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "timestamp": _dt.datetime.fromtimestamp(record.created, _dt.timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "component": record.name,
            "message": record.getMessage(),
        }

        request_id = getattr(record, "request_id", None)
        if request_id:
            payload["request_id"] = request_id

        # Surface structured extras (duration_ms, session_id, agent_id, …).
        for key, value in record.__dict__.items():
            if key in _RESERVED_RECORD_ATTRS or key in payload or key.startswith("_"):
                continue
            payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(level: str | None = None) -> None:
    """Install the JSON formatter on the root logger. Idempotent.

    Safe to call more than once (e.g. on app import + in tests): it reuses the
    single handler it owns rather than stacking duplicate handlers/filters.
    """
    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    root = logging.getLogger()
    root.setLevel(level_name)

    handler = next(
        (h for h in root.handlers if getattr(h, "_voice_qa_json", False)), None
    )
    if handler is None:
        handler = logging.StreamHandler()
        handler._voice_qa_json = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    handler.setFormatter(JsonFormatter())
    if not any(isinstance(f, RequestIdFilter) for f in handler.filters):
        handler.addFilter(RequestIdFilter())

    # SQLAlchemy's engine logger is chatty at INFO; keep it at WARNING.
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    for name in ("httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(name).setLevel(logging.WARNING)


def bind_request_id(request_id: str) -> Token:
    """Bind ``request_id`` to the logging context; returns a reset token."""
    return request_id_ctx.set(request_id)


def reset_request_id(token: Token) -> None:
    """Undo a previous :func:`bind_request_id` using its token."""
    request_id_ctx.reset(token)
