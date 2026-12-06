"""Request bodies for the REST API (responses are documented per route)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

OutputLength = Literal["short", "medium", "long", "extra_long"]


class PromptOptimizeRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=100_000)
    use_llm: bool | None = Field(None, description="Force/disable helper-LLM extraction (default: on if HELPER_MODEL set).")
    llm_validate: bool = False


class Priorities(BaseModel):
    quality: float = Field(ge=0)
    performance: float = Field(ge=0)
    environment: float = Field(ge=0)


class RouteRequest(BaseModel):
    optimized_prompt: str = Field(min_length=1, max_length=200_000)
    output_length: OutputLength | None = None
    execute: bool = False
    priorities: Priorities | None = None
    baseline_model: str | None = None


class PipelineRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=100_000)
    attached_document_ids: list[int] = Field(default_factory=list, max_length=20,
                                             description="Documents (from /documents/convert) sent with this prompt.")
    conversation_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    output_length: OutputLength | None = None
    include_context: bool = True
    execute: bool = False
    priorities: Priorities | None = None
    baseline_model: str | None = None


class MessageIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=100_000)


class ContextBuildRequest(BaseModel):
    conversation_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    current_request: str = Field(min_length=1, max_length=100_000)
    system_prompt: str = ""


class CompareRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=100_000)
    output_length: OutputLength | None = None
    baseline_model: str | None = None
