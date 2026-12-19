"""Pydantic request/response schemas for the SOP feature (S4.2)."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


# ── Upload ──────────────────────────────────────────────────────────────────
class SOPUploadRequest(BaseModel):
    """Body for POST /sop/upload — paste SOP text directly."""

    agent_id: str = Field(..., min_length=1, max_length=255)
    title: str = Field(..., min_length=1, max_length=500)
    content: str = Field(..., min_length=1)


class SOPUploadResponse(BaseModel):
    """What the caller gets back after an upload + parse."""

    sop_id: str
    agent_id: str
    title: str
    sections_count: int


class GenerateSOPRequest(BaseModel):
    """Body for POST /sop/generate — draft an SOP when the user has none.

    The SOP is drafted from the agent's role/system prompt (best-practice
    procedures for the inferred domain), then stored like any other SOP.
    """

    agent_id: str = Field(..., min_length=1, max_length=255)
    agent_prompt: str = Field(..., min_length=1)
    title: str | None = Field(default=None, max_length=500)


# ── Read ────────────────────────────────────────────────────────────────────
class SOPSection(BaseModel):
    """One parsed section of an SOP: a heading + its atomic requirements."""

    id: str
    title: str
    content: str = ""
    requirements: list[str] = Field(default_factory=list)


class SOPResponse(BaseModel):
    """The stored SOP, returned by GET /sop/{agent_id}."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    agent_id: str
    title: str
    raw_content: str
    sections: list[SOPSection] | None = None
    created_at: datetime
    updated_at: datetime


# ── Gap report ────────────────────────────────────────────────────────────────
class AnalyzeGapsRequest(BaseModel):
    """Body for POST /sop/analyze — compare a prompt against the stored SOP.

    ``agent_prompt`` is optional: if omitted the route can fetch the agent's
    live prompt from the agent provider before calling the service.
    """

    agent_id: str = Field(..., min_length=1, max_length=255)
    agent_prompt: str | None = None


class GapRequirement(BaseModel):
    """A single requirement's verdict against the prompt."""

    requirement: str
    status: str  # "covered" | "partial" | "gap"
    prompt_evidence: str | None = None
    recommendation: str | None = None


class GapSection(BaseModel):
    """Per-section breakdown of requirement verdicts."""

    section_title: str
    requirements: list[GapRequirement] = Field(default_factory=list)


class GapReport(BaseModel):
    """The full coverage report returned by gap analysis."""

    agent_id: str
    sop_title: str
    total_requirements: int
    covered: int
    partial: int
    gaps: int
    coverage_percentage: float  # covered / total (0.0–1.0)
    sections: list[GapSection] = Field(default_factory=list)


# ── Call adherence (behavior, not just prompt) ────────────────────────────────
class AnalyzeCallRequest(BaseModel):
    """Body for POST /sop/analyze-call — score a real run against the SOP.

    Unlike gap analysis (prompt vs. SOP), this judges the agent's *actual*
    behavior on a completed run: did the agent DO what the SOP requires?
    """

    agent_id: str = Field(..., min_length=1, max_length=255)
    run_id: str = Field(..., min_length=1, max_length=36)


class CallRequirement(BaseModel):
    """One SOP requirement judged against what the agent actually did."""

    requirement: str
    status: str  # "followed" | "violated" | "not_applicable"
    evidence: str | None = None       # turn reference, e.g. "turn 4"
    reasoning: str | None = None


class CallSection(BaseModel):
    """Per-section breakdown of behavior verdicts for one call."""

    section_title: str
    requirements: list[CallRequirement] = Field(default_factory=list)


class SOPCallReport(BaseModel):
    """Adherence report: how well one call followed the SOP.

    ``not_applicable`` requirements are excluded from the denominator, so a
    single-scenario call isn't penalised for SOP steps it never needed.
    ``adherence_percentage`` = followed / (followed + violated).
    """

    agent_id: str
    run_id: str
    sop_title: str
    total_applicable: int
    followed: int
    violated: int
    not_applicable: int
    adherence_percentage: float  # followed / applicable (0.0–1.0)
    sections: list[CallSection] = Field(default_factory=list)


# ── Apply SOP to prompt (bake the rules into the agent's instructions) ────────
class ApplySOPRequest(BaseModel):
    """Body for POST /sop/apply — rewrite the prompt to follow the SOP."""

    agent_id: str = Field(..., min_length=1, max_length=255)
    current_prompt: str = Field(default="")


class ApplySOPResponse(BaseModel):
    """A revised system prompt that incorporates the SOP's requirements.

    ``revised_prompt`` is the full new prompt (the caller reviews it before
    saving — it never auto-saves). ``changes`` is a short list of what was
    added/changed, so the user can see at a glance what the SOP contributed.
    """

    agent_id: str
    sop_title: str
    revised_prompt: str
    changes: list[str] = Field(default_factory=list)
