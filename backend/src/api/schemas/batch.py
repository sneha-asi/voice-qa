"""Pydantic v2 schemas for batch simulation runs.

POST /simulation/batch-run        → BatchRunRequest  → BatchRunResponse
GET  /simulation/batch/{batch_id} → BatchStatusResponse

Reuses the canonical AgentConfig / VoiceConfig from schemas.simulation so a
batch run is configured exactly like a single run, only with many test cases.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from api.schemas.simulation import AgentConfig, VoiceConfig


class BatchRunRequest(BaseModel):
    """POST /simulation/batch-run — run one agent config against many test cases."""

    test_case_ids: list[str] = Field(..., min_length=1, description="Test cases to run in this batch")
    agent_config: AgentConfig
    voice_config: VoiceConfig = Field(default_factory=VoiceConfig)
    input_variables: dict[str, str] = Field(
        default_factory=dict,
        description="Per-run values forwarded to every dispatched run (same shape as single run).",
    )


class BatchRunResponse(BaseModel):
    """POST /simulation/batch-run response — returns immediately (async dispatch)."""

    batch_run_id: str
    total_queued: int


class BatchStatusResponse(BaseModel):
    """GET /simulation/batch/{batch_run_id} — live progress derived from child runs."""

    batch_run_id: str
    status: str  # pending | running | completed | failed
    total_runs: int
    queued: int
    running: int
    completed: int
    failed: int
    run_ids: list[str] = Field(default_factory=list)
