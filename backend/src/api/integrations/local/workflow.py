"""Validated, publishable agent definitions for the QA service."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .records import PROFILES, Scenario, SCENARIOS, Workflow, script, run_script

__all__ = ["Profile", "Scenario", "SCENARIOS", "TEMPLATES", "Workflow", "script", "run_script"]


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80)
    task: str = Field(min_length=1, max_length=100)
    opening: str = Field(min_length=1, max_length=320)
    reference: str = Field(pattern=r"^[0-9]{4}$")
    initial: str = Field(min_length=1, max_length=100)
    target: str = Field(min_length=1, max_length=100)
    tool: str = Field(pattern=r"^[a-z][a-z0-9_]{1,47}$")
    retry_limit: int = Field(default=0, ge=0, le=2, strict=True)
    verify_write: bool = True
    knowledge: str = Field(default="", max_length=24000)
    instructions: str = Field(default="", max_length=1200)
    impact: Literal["auto", "none", "handoff", "callback", "lost_booking", "other_failure"] = "auto"
    phone: bool = True
    max_turns: int = Field(default=8, ge=4, le=15, strict=True)

    @model_validator(mode="after")
    def validate_record(self):
        if self.initial.casefold() == self.target.casefold() or self.tool in (
            "lookup",
            "search_knowledge",
            "recall_record",
            "read_back",
            "handoff",
            "transfer_to_human",
            "escalate_to_human",
        ):
            raise ValueError("Use a distinct target and a unique write tool name")
        return self

    def definition(self, key):
        prompt = (
            f"You handle this task: {self.task}. Ask for the reference, which is {self.reference} in this test. "
            f"Current value: {self.initial}. Proposed value: {self.target}. "
            "Require explicit consent. Never repeat an uncertain write. Check the record or offer a handoff."
        )
        return dict(
            agent_id=key,
            agent_name=self.name,
            runtime="local",
            call_direction="inbound",
            voice_agent_type="VOICE_PIPELINE",
            agent_description=self.task,
            system_prompt=dict(
                prompt_id=key, prompt=prompt, prompt_type="base_prompt", opening_dialogue=self.opening
            ),
            tools=[
                dict(tool_id=name, tool_type="lib", name=name, description=description)
                for name, description in [
                    ("lookup", "Verify reference"),
                    (self.tool, "Apply confirmed change"),
                    ("read_back", "Verify persisted value"),
                    ("handoff", "Escalate unresolved requests"),
                ]
            ],
            agent_variables=[
                dict(
                    key="reference",
                    label="Test reference",
                    value=self.reference,
                    type="input",
                    data_type="string",
                )
            ],
            llm_config={"provider": "rules"},
            tts_config={"provider": "sarvam"},
            stt_config={"provider": "sarvam"},
        )


TEMPLATES = [Profile(**data) for data in PROFILES]
