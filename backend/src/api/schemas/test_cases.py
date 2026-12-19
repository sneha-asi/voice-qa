"""Pydantic v2 request/response schemas for test-cases API."""
from datetime import datetime
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ExpectedToolCallSchema(BaseModel):
    name: str
    required: bool = True


class StructuredSpecSchema(BaseModel):
    intent: str
    expected_flow: list[str]
    expected_tool_calls: list[ExpectedToolCallSchema]
    success_criteria: str


class AgentToolSchema(BaseModel):
    name: str | None = None          # Provider sometimes returns null — tolerated and filtered by AgentContext
    display_name: str | None = None
    description: str | None = None
    is_enabled: bool = True


class SilenceTimerSchema(BaseModel):
    check_customer_count: int | None = None
    check_customer_timeout: int | None = None
    hangup_timeout: int | None = None


class AgentContext(BaseModel):
    agent_name: str | None = None
    call_direction: str | None = None
    tools: list[AgentToolSchema] = []
    opening_dialogue: str | None = None
    system_prompt: str | None = None
    silence_timer: SilenceTimerSchema | None = None
    language: str | None = None
    tts_provider: str | None = None
    stt_provider: str | None = None

    @field_validator("tools", mode="before")
    @classmethod
    def drop_null_name_tools(cls, v: list) -> list:
        """Strip tools where name is null/empty — Provider occasionally returns these.

        Without this, Pydantic raises string_type validation errors and the
        entire ingest request fails even though the rest of the agent context
        is perfectly valid.

        Handles both raw dicts (from JSON deserialization) and already-constructed
        AgentToolSchema objects (e.g., when called from tests or internally).
        """
        if not isinstance(v, list):
            return v
        result = []
        for t in v:
            if isinstance(t, dict):
                # Raw JSON dict — only keep if name is non-null and non-empty
                if t.get("name"):
                    result.append(t)
            else:
                # Already an object (AgentToolSchema or similar) — check name attr
                name = getattr(t, "name", "")
                if name:
                    result.append(t)
        return result


class IngestTestCaseRequest(BaseModel):
    """POST /test-cases/ingest — at least one of text, openapi_spec, yaml_scenario required."""
    text: str | None = Field(None, max_length=51200)            # 50 KB
    openapi_spec: dict | None = None
    yaml_scenario: str | None = Field(None, max_length=51200)   # 50 KB
    agent_context: AgentContext | None = None
    scenario_count: int = 6

    @model_validator(mode="after")
    def at_least_one_source(self) -> Self:
        if not any([self.text, self.openapi_spec, self.yaml_scenario]):
            raise ValueError("At least one of text, openapi_spec, or yaml_scenario is required")
        return self

    @model_validator(mode="after")
    def validate_scenario_count(self) -> "IngestTestCaseRequest":
        if not (1 <= self.scenario_count <= 10):
            raise ValueError("scenario_count must be between 1 and 10")
        return self


class TestCaseSpecResponse(BaseModel):
    """Response shape for a single test case."""
    id: str
    raw_requirement: str
    source: str
    openapi_spec: dict | None = None
    yaml_scenario: str | None = None
    structured_spec: dict | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ScenarioResponse(BaseModel):
    test_case_id: str
    scenario_type: str
    label: str
    spec: TestCaseSpecResponse


class IngestTestCaseResponse(BaseModel):
    """POST /test-cases/ingest response."""
    test_case_id: str
    spec: TestCaseSpecResponse
    scenarios: list[ScenarioResponse] = []


class UploadRowError(BaseModel):
    """One per-row validation failure in a bulk upload."""
    row: int
    field: str
    message: str


class UploadTestCasesResponse(BaseModel):
    """POST /test-cases/upload — bulk import result with a per-row error report."""
    imported: int
    failed: int
    errors: list[UploadRowError] = []
    test_case_ids: list[str] = []
