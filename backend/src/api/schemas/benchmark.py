"""Pydantic v2 schemas for benchmark + prompt iteration APIs."""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class CreateBenchmarkRequest(BaseModel):
    agent_id: str
    target_scores: dict[str, float]  # {"flow_adherence": 0.85, ...}


class BenchmarkResponse(BaseModel):
    id: str
    agent_id: str
    target_scores: dict[str, float]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CreatePromptIterationRequest(BaseModel):
    agent_id: str
    benchmark_id: str | None = None
    prompt_text: str = Field(..., max_length=50000)
    run_id: str | None = None
    confidence_score: float | None = None


class GenerateSuggestionsRequest(BaseModel):
    run_id: str
    agent_id: str
    current_prompt: str = Field(..., max_length=50000)


class PromptIterationResponse(BaseModel):
    id: str
    agent_id: str
    benchmark_id: str | None = None
    prompt_text: str
    iteration_number: int
    run_id: str | None = None
    confidence_score: float | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
