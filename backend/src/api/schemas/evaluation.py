"""Pydantic v2 schemas for evaluation API."""
from pydantic import BaseModel, ConfigDict


class MetricResultSchema(BaseModel):
    """A single evaluation metric result"""

    name: str
    score: float
    reasoning: str
    evidence: str
    source: str  # "conversation_evaluator" | "semantic_evaluator"


class EvaluationResponse(BaseModel):
    """GET /evaluation/{run_id} response"""

    verdict: str
    confidence_score: float
    metric_results: list[MetricResultSchema]
    deepeval_results: dict | None = None
    ragas_results: dict | None = None
    voice_metrics: dict | None = None
    raw_judge_response: str | None = None

    model_config = ConfigDict(from_attributes=True)
