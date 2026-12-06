"""Pydantic contracts for the Prompt Reorganizer."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal[
    "role", "objective", "context", "requirement", "constraint", "workflow_step",
    "input", "output", "technology", "evaluation", "example", "code", "other",
]


class InfoItem(BaseModel):
    """One atomic piece of information from the prompt."""

    text: str = Field(min_length=1, description="The information, keeping the user's wording, numbers, names and URLs exactly.")
    category: Category
    mandatory: bool = Field(True, description="False only if the user marked it optional (e.g. 'if possible', 'optionally').")
    order: int = Field(0, description="Position in the original prompt (0-based).")


class Extraction(BaseModel):
    items: list[InfoItem]
    technologies: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    passed: bool
    checks: dict[str, bool]
    missing_numbers: list[str] = []
    missing_urls: list[str] = []
    missing_keywords: list[str] = []
    keyword_coverage: float = 1.0
    notes: list[str] = []


class ReorganizeResult(BaseModel):
    original_prompt: str
    optimized_prompt: str
    original_tokens: int
    optimized_tokens: int
    token_reduction_percentage: float
    token_count_method: str
    token_count_exact: bool
    extraction_method: Literal["llm", "rule_based"]
    validation_status: Literal["success", "fallback_original"]
    used_fallback: bool
    validation: ValidationReport
    sections: dict[str, list[str]] = {}
    llm_usage: dict = {}
