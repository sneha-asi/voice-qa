"""FastAPI application entry point."""

from dotenv import load_dotenv

load_dotenv(override=False)

import os
import asyncio
import secrets
import time
import uuid
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.security import HTTPBasic
from sqlalchemy import select
from api.costing import read_rates
from api.db.models import CostAdjustment, AgentRevision, TestRunSession
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from api.db.session import init_db, get_db_session
from api.logging_config import bind_request_id, configure_logging, reset_request_id
from api.observability import init_sentry, set_request_context
from api.routes.test_cases import router as test_cases_router
from api.routes.simulation import router as simulation_router
from api.routes.batch import router as batch_router
from api.routes.sop import router as sop_router
from api.routes.rag import router as rag_router
from api.routes.review import router as review_router
from api.routes.reference import router as reference_router
from api.routes.realtime import router as realtime_router
from api.routes.studio import router as studio_router
from api.routes.costs import router as costs_router
from api.routes.agents import router as agents_router
from api.routes.evaluation import router as evaluation_router
from api.routes.benchmark import router as benchmark_router
from api.routes.reporting import router as reporting_router
from api.routes.regression import router as regression_router

# JSON-structured logging; optional Sentry error tracking.
# Both degrade gracefully when unconfigured (LOG_LEVEL / SENTRY_DSN unset).
configure_logging()
init_sentry()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Voice QA backend starting up")
    await init_db()
    yield
    logger.info("Voice QA backend shutting down")


# Rate limiter — protects LLM-backed and simulation endpoints from abuse
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="Voice QA API",
    version="1.0.0",
    description="AI-powered QA engine for conversational agents",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS origins from env var in production, localhost only in dev
_app_env = os.getenv("APP_ENV", "development")
_default_origins = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:8080",
]
_cors_origins_str = os.getenv("CORS_ALLOWED_ORIGINS", "")
if _cors_origins_str:
    _cors_origins = [o.strip() for o in _cors_origins_str.split(",") if o.strip()]
elif _app_env == "development":
    _cors_origins = _default_origins
else:
    # Production: only allow the production frontend domain
    _cors_origins = []

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID", "X-API-Key", "X-User-Email"],
)

app.include_router(test_cases_router)
app.include_router(simulation_router)
app.include_router(batch_router)
app.include_router(sop_router)
app.include_router(rag_router)
app.include_router(review_router)
app.include_router(costs_router)
app.include_router(studio_router)
app.include_router(realtime_router)
app.include_router(reference_router)
app.include_router(agents_router)
app.include_router(evaluation_router)
app.include_router(benchmark_router)
app.include_router(reporting_router)
app.include_router(regression_router)


_basic = HTTPBasic(auto_error=False)


@app.middleware("http")
async def authenticate_request(request: Request, call_next):
    """One private workspace. A browser password and the CLI key are separate server secrets."""
    if request.method == "OPTIONS" or request.url.path in ("/health", "/api/health", "/ready"):
        return await call_next(request)
    if request.method not in ("GET", "HEAD"):
        origin = request.headers.get("origin")
        if origin and origin not in _cors_origins and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Unexpected origin"}, status_code=403)
    api_key = os.getenv("QA_API_KEY", "")
    password = os.getenv("QA_WORKSPACE_PASSWORD", "")
    if _app_env != "development" and not api_key.strip():
        return JSONResponse(
            {"error": {"code": "MISCONFIGURED", "message": "Server API key not configured"}},
            status_code=503,
        )
    if api_key or password:
        accepted = bool(api_key.strip()) and secrets.compare_digest(
            request.headers.get("X-API-Key", "").encode(), api_key.encode()
        )
        if not accepted and password.strip():
            try:
                credentials = await _basic(request)
            except HTTPException:
                credentials = None
            accepted = bool(credentials and credentials.username == "qa" and secrets.compare_digest(
                credentials.password.encode(), password.encode()
            ))
        if not accepted:
            return JSONResponse(
                {"error": {"code": "UNAUTHORIZED", "message": "Workspace authentication required"}},
                status_code=401, headers={"WWW-Authenticate": 'Basic realm="Voice QA"'} if password else {},
            )
        # The packaged UI and SIP worker both use this single operator. Ignore browser-supplied identity.
        request.scope["headers"] = [
            (name, value) for name, value in request.scope["headers"]
            if name.lower() != b"x-user-email"
        ] + [(b"x-user-email", b"tester@localhost")]
    return await call_next(request)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    """Attach a UUID request_id to every response and to the log/error context.

    bind request_id to the logging contextvar so every log line emitted
    during this request carries it, and emit one structured line per request with
    duration_ms. mirror request_id into the Sentry scope so
    any unhandled exception is captured with that context.
    """
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    token = bind_request_id(request_id)
    set_request_context(request_id=request_id)

    start = time.perf_counter()
    status_code = 500  # default if call_next raises (unhandled error)
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if not request.url.path.startswith("/assets/"):
            response.headers["Cache-Control"] = "no-store"
        return response
    finally:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "request handled",
            extra={
                "duration_ms": duration_ms,
                "method": request.method,
                "path": getattr(request.scope.get("route"), "path", "unmatched"),
                "status_code": status_code,
            },
        )
        reset_request_id(token)


@app.get("/health", tags=["ops"])
async def health():
    """Liveness only. No database or external services."""
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
async def ready(db=Depends(get_db_session)):
    """Local storage and rate card. Never spends credits or connects to voice providers."""
    try:
        async with asyncio.timeout(3):
            for model in (AgentRevision, TestRunSession, CostAdjustment):
                await db.execute(select(model).limit(0))
            await asyncio.to_thread(read_rates)
    except Exception:
        return JSONResponse({"status": "unavailable"}, status_code=503)
    return {"status": "ready", "scope": "storage_and_rates"}


# A local single-container build serves the React client on the same origin.
if os.getenv("QA_WEB_ROOT"):
    from pathlib import Path
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    web_root = Path(os.environ["QA_WEB_ROOT"])
    app.mount("/assets", StaticFiles(directory=web_root / "assets"), name="assets")

    async def web_page():
        return FileResponse(web_root / "index.html")

    for route in (
        "/",
        "/signin",
        "/optimize",
        "/dashboard",
        "/agents",
        "/runs",
        "/runs/{run_id}",
        "/runs/{run_id}/evaluation",
        "/runs/{run_id}/live",
        "/settings",
        "/review",
        "/studio",
        "/costs",
    ):
        app.add_api_route(route, web_page, methods=["GET"], include_in_schema=False)
