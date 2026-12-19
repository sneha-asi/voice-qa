"""API routes for benchmarks + prompt iterations."""
import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import Benchmark, EvaluationResult, PromptIteration
from api.db.session import get_db_session
from api.llm.factory import get_llm_provider
from api.services.suggestions.service import PromptSuggestionService
from api.schemas.benchmark import (
    BenchmarkResponse,
    CreateBenchmarkRequest,
    CreatePromptIterationRequest,
    GenerateSuggestionsRequest,
    PromptIterationResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["benchmarks"])
limiter = Limiter(key_func=get_remote_address)


def _error(status: int, code: str, message: str, request_id: str, details: dict | None = None) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


# ── Benchmarks ────────────────────────────────────────────────────────────────

@router.post("/benchmarks", response_model=BenchmarkResponse, status_code=201)
@limiter.limit("10/minute")
async def create_benchmark(
    request: Request,
    body: CreateBenchmarkRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Create or update benchmark targets for an agent."""
    request_id = getattr(request.state, "request_id", "")
    try:
        benchmark = Benchmark(
            agent_id=body.agent_id,
            target_scores=body.target_scores,
        )
        db.add(benchmark)
        await db.flush()
        return BenchmarkResponse.model_validate(benchmark)
    except Exception as exc:
        logger.exception("Failed to create benchmark: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)


@router.get("/benchmarks/{agent_id}", response_model=BenchmarkResponse | None)
async def get_benchmark(
    agent_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Get the latest benchmark for an agent."""
    request_id = getattr(request.state, "request_id", "")
    try:
        result = await db.execute(
            select(Benchmark)
            .where(Benchmark.agent_id == agent_id)
            .order_by(Benchmark.created_at.desc())
            .limit(1)
        )
        benchmark = result.scalar_one_or_none()
        if benchmark is None:
            return None
        return BenchmarkResponse.model_validate(benchmark)
    except Exception as exc:
        logger.exception("Failed to get benchmark: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)


# ── Prompt Iterations ─────────────────────────────────────────────────────────

@router.post("/prompts/iterate", response_model=PromptIterationResponse, status_code=201)
@limiter.limit("10/minute")
async def create_prompt_iteration(
    request: Request,
    body: CreatePromptIterationRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Store a new prompt iteration."""
    request_id = getattr(request.state, "request_id", "")
    try:
        # Get next iteration number for this agent
        result = await db.execute(
            select(func.max(PromptIteration.iteration_number))
            .where(PromptIteration.agent_id == body.agent_id)
        )
        max_iter = result.scalar() or 0

        iteration = PromptIteration(
            agent_id=body.agent_id,
            benchmark_id=body.benchmark_id,
            prompt_text=body.prompt_text,
            iteration_number=max_iter + 1,
            run_id=body.run_id,
            confidence_score=body.confidence_score,
        )
        db.add(iteration)
        await db.flush()
        return PromptIterationResponse.model_validate(iteration)
    except Exception as exc:
        logger.exception("Failed to create prompt iteration: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)


@router.get("/prompts/{agent_id}", response_model=list[PromptIterationResponse])
async def list_prompt_iterations(
    agent_id: str,
    db: AsyncSession = Depends(get_db_session),
):
    """List all prompt iterations for an agent (newest first)."""
    try:
        result = await db.execute(
            select(PromptIteration)
            .where(PromptIteration.agent_id == agent_id)
            .order_by(PromptIteration.created_at.desc())
        )
        return [PromptIterationResponse.model_validate(p) for p in result.scalars().all()]
    except Exception as exc:
        logger.exception("Failed to list prompt iterations: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", "")


# ── Suggestions ───────────────────────────────────────────────────────────────

class SuggestionsResponse(BaseModel):
    """POST /suggestions/generate response."""
    benchmark_met: bool
    current_confidence: float
    target_confidence: float
    prompt_suggestions: list[dict]


@router.post("/suggestions/generate", response_model=SuggestionsResponse)
@limiter.limit("5/minute")
async def generate_suggestions(
    request: Request,
    body: GenerateSuggestionsRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Generate prompt improvement suggestions based on eval vs benchmark."""
    request_id = getattr(request.state, "request_id", "")
    run_id = body.run_id
    agent_id = body.agent_id
    current_prompt = body.current_prompt

    # Get evaluation
    result = await db.execute(
        select(EvaluationResult).where(EvaluationResult.session_id == run_id)
    )
    eval_result = result.scalar_one_or_none()
    if not eval_result:
        return _error(404, "NOT_FOUND", f"No evaluation for run {run_id}", request_id)

    # Get benchmark
    bench_result = await db.execute(
        select(Benchmark)
        .where(Benchmark.agent_id == agent_id)
        .order_by(Benchmark.created_at.desc())
        .limit(1)
    )
    benchmark = bench_result.scalar_one_or_none()
    target_confidence = 0.75
    target_scores = {
        "flow_adherence": 0.75,
        "slot_coverage": 0.75,
        "outcome_completion": 0.75,
        "intent_recognition": 0.75,
        "response_relevance": 0.75,
        "hallucination_score": 0.75,
        "tone_appropriateness": 0.75,
    }
    if benchmark:
        target_scores = benchmark.target_scores
        target_confidence = target_scores.get("overall_confidence", 0.75)

    llm = get_llm_provider()
    svc = PromptSuggestionService(llm)
    suggestions = await svc.generate_suggestions(
        current_prompt=current_prompt,
        metric_results=eval_result.metric_results,
        target_scores=target_scores,
    )

    benchmark_met = eval_result.confidence_score >= target_confidence

    return SuggestionsResponse(
        benchmark_met=benchmark_met,
        current_confidence=round(eval_result.confidence_score, 4),
        target_confidence=target_confidence,
        prompt_suggestions=suggestions,
    )
