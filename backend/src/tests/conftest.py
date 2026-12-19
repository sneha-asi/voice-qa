"""Shared pytest fixtures for route integration tests.

Provides:
  - an in-memory SQLite engine (aiosqlite + StaticPool) with all tables created,
  - a single shared AsyncSession per test (used for both seeding and the request),
  - an httpx.AsyncClient wired to the FastAPI app via ASGITransport, with
    get_db_session overridden to use the shared in-memory session,
  - an autouse fixture that neutralises the auth middleware so requests pass
    regardless of the developer's local .env (testing rule: no real services),
  - ORM seed-factory fixtures so each route test can build exactly the rows it needs.

Why a shared session (not a fresh one per request): the routes call db.flush()
and rely on the session dependency to commit. Reusing one session means data the
test seeds is immediately visible to the route, and rows the route creates are
visible to follow-up assertions — all without a real MySQL or commit round-trip.
Tests run sequentially so the single session is never used concurrently.

Every fixture is function-scoped, so each test gets a brand-new in-memory DB —
perfect isolation, no cross-test leakage.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from api.db.models import (
    Base,
    BatchRun,
    BatchRunStatus,
    Benchmark,
    EvaluationResult,
    PromptIteration,
    ReviewCase,
    ReviewStatus,
    RunStatus,
    TestCaseSpec,
    TestCaseSource,
    TestRunSession,
    Verdict,
)
from api.db.session import get_db_session


def _now() -> datetime:
    return datetime.now(timezone.utc)


@pytest_asyncio.fixture
async def db_engine():
    """A fresh in-memory SQLite engine with every table created.

    StaticPool keeps a single underlying connection so all sessions share the
    same in-memory database (otherwise each connection would get its own empty DB).
    """
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine) -> AsyncSession:
    """A single shared session for both seeding and the request under test."""
    SessionLocal = async_sessionmaker(
        bind=db_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )
    async with SessionLocal() as session:
        yield session


@pytest.fixture(autouse=True)
def _auth_inert(monkeypatch):
    """Make the X-API-Key middleware inert for the whole test session.

    main.py captures APP_ENV at import time, so we patch the module attribute
    directly (env vars set after import won't change it). We also clear any
    QA_API_KEY the middleware reads per-request.
    """
    import api.main as main

    monkeypatch.setattr(main, "_app_env", "development", raising=False)
    monkeypatch.delenv("QA_API_KEY", raising=False)
    monkeypatch.delenv("QA_WORKSPACE_PASSWORD", raising=False)


@pytest.fixture(autouse=True)
def _disable_rate_limits(monkeypatch):
    """Turn off slowapi rate limiting for the duration of every route test.

    Each route module owns its own Limiter instance, decorated per-endpoint
    (e.g. @limiter.limit("5/minute")). Those limits are keyed on the client IP,
    which is a single constant under httpx's ASGITransport, so back-to-back test
    requests would otherwise share one window and eventually 429. Rate limiting
    is not under test here, so we disable each limiter; monkeypatch restores them.
    """
    import api.main as main
    import api.routes.batch as batch
    import api.routes.benchmark as benchmark
    import api.routes.regression as regression
    import api.routes.simulation as simulation
    import api.routes.test_cases as test_cases

    for mod in (main, batch, benchmark, regression, simulation, test_cases):
        monkeypatch.setattr(mod.limiter, "enabled", False, raising=False)


@pytest_asyncio.fixture
async def client(db_engine, db_session) -> AsyncClient:
    """Async test client with get_db_session overridden to the shared session."""
    from api.main import app

    async def _override_get_db_session():
        # Yield the shared session; the db_session fixture owns its lifecycle.
        yield db_session

    app.dependency_overrides[get_db_session] = _override_get_db_session
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()


# ── Seed-factory fixtures ──────────────────────────────────────────────────────
# Each returns an async callable so tests can build only the rows they need.
# FK constraints are not enforced by SQLite by default, so factories accept
# arbitrary id strings without requiring the parent row to exist.


@pytest.fixture
def make_test_case(db_session):
    async def _make(
        *,
        raw_requirement: str = "Book a flight from BOM to DEL",
        source: TestCaseSource = TestCaseSource.text,
        structured_spec: dict | None = None,
        created_by: str | None = None,
    ) -> TestCaseSpec:
        tc = TestCaseSpec(
            raw_requirement=raw_requirement,
            source=source,
            structured_spec=structured_spec,
            created_by=created_by,
        )
        db_session.add(tc)
        await db_session.flush()
        return tc

    return _make


@pytest.fixture
def make_run(db_session):
    async def _make(
        *,
        test_case_id: str = "tc-1",
        status: RunStatus = RunStatus.completed,
        agent_config_type: str | None = "provider_api",
        voice_enabled: bool = False,
        provider_agent_id: str | None = None,
        created_by: str | None = None,
        drift_summary: dict | None = None,
        livekit_room_name: str | None = None,
        batch_run_id: str | None = None,
    ) -> TestRunSession:
        run = TestRunSession(
            test_case_id=test_case_id,
            status=status,
            agent_config_type=agent_config_type,
            voice_enabled=voice_enabled,
            provider_agent_id=provider_agent_id,
            created_by=created_by,
            drift_summary=drift_summary,
            livekit_room_name=livekit_room_name,
            batch_run_id=batch_run_id,
            started_at=_now(),
            completed_at=_now(),
        )
        db_session.add(run)
        await db_session.flush()
        return run

    return _make


@pytest.fixture
def make_batch(db_session):
    async def _make(
        *,
        agent_id: str | None = "agent-1",
        status: BatchRunStatus = BatchRunStatus.running,
        total_runs: int = 0,
        completed_runs: int = 0,
    ) -> BatchRun:
        batch = BatchRun(
            agent_id=agent_id,
            status=status,
            total_runs=total_runs,
            completed_runs=completed_runs,
            started_at=_now(),
        )
        db_session.add(batch)
        await db_session.flush()
        return batch

    return _make


def _default_metrics() -> list[dict]:
    return [
        {"name": "flow_adherence", "score": 0.95, "reasoning": "all steps", "evidence": "turn 3", "source": "conversation_evaluator"},
        {"name": "slot_coverage", "score": 0.88, "reasoning": "all slots", "evidence": "turns 2-5", "source": "conversation_evaluator"},
        {"name": "outcome_completion", "score": 0.90, "reasoning": "confirmed", "evidence": "turn 8", "source": "conversation_evaluator"},
        {"name": "intent_recognition", "score": 0.93, "reasoning": "matched", "evidence": "all turns", "source": "semantic_evaluator"},
        {"name": "response_relevance", "score": 0.87, "reasoning": "on topic", "evidence": "turns 1-8", "source": "semantic_evaluator"},
        {"name": "hallucination_score", "score": 0.96, "reasoning": "no fabrication", "evidence": "turn 6", "source": "semantic_evaluator"},
        {"name": "tone_appropriateness", "score": 0.85, "reasoning": "professional", "evidence": "all turns", "source": "semantic_evaluator"},
    ]


@pytest.fixture
def make_evaluation(db_session):
    async def _make(
        *,
        session_id: str,
        verdict: Verdict = Verdict.pass_,
        confidence_score: float = 0.91,
        metric_results: list[dict] | None = None,
        deepeval_results: dict | None = None,
        ragas_results: dict | None = None,
        voice_metrics: dict | None = None,
        raw_judge_response: str | None = "raw judge text",
    ) -> EvaluationResult:
        ev = EvaluationResult(
            session_id=session_id,
            verdict=verdict,
            confidence_score=confidence_score,
            metric_results=metric_results if metric_results is not None else _default_metrics(),
            deepeval_results=deepeval_results,
            ragas_results=ragas_results,
            voice_metrics=voice_metrics,
            raw_judge_response=raw_judge_response,
        )
        db_session.add(ev)
        await db_session.flush()
        return ev

    return _make


@pytest.fixture
def make_review_case(db_session):
    async def _make(
        *,
        session_id: str,
        status: ReviewStatus = ReviewStatus.pending_review,
    ) -> ReviewCase:
        case = ReviewCase(session_id=session_id, status=status)
        db_session.add(case)
        await db_session.flush()
        return case

    return _make


@pytest.fixture
def make_benchmark(db_session):
    async def _make(
        *,
        agent_id: str = "agent-1",
        target_scores: dict | None = None,
    ) -> Benchmark:
        bench = Benchmark(
            agent_id=agent_id,
            target_scores=target_scores or {"overall_confidence": 0.85, "flow_adherence": 0.90},
        )
        db_session.add(bench)
        await db_session.flush()
        return bench

    return _make


@pytest.fixture
def make_prompt_iteration(db_session):
    async def _make(
        *,
        agent_id: str = "agent-1",
        prompt_text: str = "You are a helpful assistant.",
        iteration_number: int = 1,
        confidence_score: float | None = None,
    ) -> PromptIteration:
        it = PromptIteration(
            agent_id=agent_id,
            prompt_text=prompt_text,
            iteration_number=iteration_number,
            confidence_score=confidence_score,
        )
        db_session.add(it)
        await db_session.flush()
        return it

    return _make
