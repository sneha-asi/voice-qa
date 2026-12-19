"""Pydantic v2 schemas for reports API."""
from datetime import datetime
from pydantic import BaseModel


class MetricScore(BaseModel):
    name: str
    score: float


class ToolCallSummary(BaseModel):
    turn: int
    tool: str
    status: str  # pass | fail | missing


class ChartsData(BaseModel):
    metric_scores: dict[str, float]
    tool_call_timeline: list[ToolCallSummary]


class ReportSummary(BaseModel):
    total_turns: int
    verdict: str
    confidence_score: float
    voice_enabled: bool
    agent_config_type: str | None
    started_at: datetime | None
    completed_at: datetime | None


class ReportResponse(BaseModel):
    economics: dict | None = None
    run_id: str
    summary: ReportSummary
    metrics: list[MetricScore]
    deepeval_summary: dict | None = None
    ragas_summary: dict | None = None
    voice_metrics: dict | None = None
    charts_data: ChartsData
