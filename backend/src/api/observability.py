"""Error tracking via Sentry.

Sentry is optional. When ``SENTRY_DSN`` is unset (local dev, tests) every
function here is a safe no-op, mirroring the project's rule that observability
(Langfuse/Sentry) must never block the app. When the DSN is present *and* the
``sentry-sdk`` package is installed, the FastAPI/Starlette integrations capture
unhandled exceptions automatically, and :func:`set_request_context` attaches
correlation data (request_id, user email) so captured errors are traceable.

Dependency: ``sentry-sdk[fastapi]`` (declared in pyproject). The import is
guarded so the suite — and the app — still run if it isn't installed yet.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

try:  # sentry-sdk is an optional dependency; degrade gracefully if absent.
    import sentry_sdk
    from sentry_sdk.integrations.fastapi import FastApiIntegration
    from sentry_sdk.integrations.starlette import StarletteIntegration
except ImportError:  # pragma: no cover - exercised only when the dep is absent
    sentry_sdk = None  # type: ignore[assignment]
    FastApiIntegration = None  # type: ignore[assignment]
    StarletteIntegration = None  # type: ignore[assignment]

# Set True once init_sentry() has successfully initialised the SDK.
_initialized = False


def init_sentry() -> bool:
    """Initialise Sentry if ``SENTRY_DSN`` is set and the SDK is installed.

    Returns True when Sentry was initialised, False otherwise (no DSN / SDK
    missing). The app continues to run either way.
    """
    global _initialized

    dsn = os.getenv("SENTRY_DSN", "").strip()
    if not dsn:
        logger.info("SENTRY_DSN not set — error tracking disabled")
        return False
    if sentry_sdk is None:
        logger.warning("SENTRY_DSN set but sentry-sdk not installed — error tracking disabled")
        return False

    integrations = [
        integration()
        for integration in (StarletteIntegration, FastApiIntegration)
        if integration is not None
    ]
    sentry_sdk.init(
        dsn=dsn,
        environment=os.getenv("APP_ENV", "development"),
        integrations=integrations,
        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.0") or 0.0),
        send_default_pii=False,  # we attach only request_id + email explicitly
    )
    _initialized = True
    logger.info("Sentry error tracking initialised")
    return True


def set_request_context(*, request_id: str | None = None, user_email: str | None = None) -> None:
    """Attach request scope to Sentry so captured errors carry correlation data.

    Safe no-op when Sentry is not active.
    """
    if not _initialized or sentry_sdk is None:
        return
    try:
        scope = sentry_sdk.get_current_scope()
        if request_id:
            scope.set_tag("request_id", request_id)
        if user_email:
            scope.set_user({"email": user_email})
    except Exception:  # pragma: no cover - never let telemetry break a request
        logger.debug("Failed to set Sentry request context", exc_info=True)
