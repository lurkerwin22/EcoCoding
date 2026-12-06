"""Step 5: answer quality evaluation (heuristic, plus optional LLM judge).

Heuristic checks (cheap, no LLM):
* non-empty and not a refusal;
* length adequate for the expected output-length category;
* coding tasks contain code;
* requirement coverage: share of key terms from the prompt's requirements/constraints
  that appear in the answer.
If JUDGE_MODEL is configured, an LLM judge score (0-1) is averaged in.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from backend.components.llm_router.dataset import LENGTHS
from backend.core.config import get_settings
from backend.core.exceptions import LLMUnavailable
from backend.llm import client
from backend.utils.text_utils import keywords
from backend.utils.token_counter import count_tokens

_REFUSAL = re.compile(r"^\s*(i'?m sorry|i cannot|i can'?t|as an ai|i am unable|i'm unable)", re.I)


class Evaluation(BaseModel):
    score: float
    passed: bool
    checks: dict[str, float]
    method: str
    notes: list[str] = []


class _Judge(BaseModel):
    score: float = Field(ge=0, le=1)
    reason: str = ""


def _requirement_terms(prompt: str) -> set[str]:
    sec = re.findall(r"## (?:Requirements|Constraints|Expected Output|Objective)\n(.*?)(?=\n## |\Z)", prompt, re.S)
    text = "\n".join(sec) if sec else prompt
    return set(keywords(text))


def evaluate_answer(prompt: str, answer: str, categories: dict[str, float], output_length: str,
                    threshold: float | None = None) -> Evaluation:
    threshold = get_settings().quality_threshold if threshold is None else threshold
    checks: dict[str, float] = {}
    notes: list[str] = []
    if not answer or not answer.strip():
        return Evaluation(score=0.0, passed=False, checks={"non_empty": 0.0}, method="heuristic", notes=["Empty answer."])
    checks["not_refusal"] = 0.0 if _REFUSAL.search(answer) else 1.0
    tokens = count_tokens(answer).tokens
    expected = LENGTHS.get(output_length, 1000)
    checks["length_adequacy"] = round(min(1.0, tokens / (0.15 * expected)), 3)
    if categories.get("coding", 0) >= 0.3:
        checks["contains_code"] = 1.0 if ("```" in answer or re.search(r"\b(def|function|class|return|import)\b", answer)) else 0.0
    terms = _requirement_terms(prompt)
    if terms:
        ans = answer.lower()
        checks["requirement_coverage"] = round(sum(1 for t in terms if t in ans) / len(terms), 3)
    score = sum(checks.values()) / len(checks)
    method = "heuristic"

    s = get_settings()
    if s.judge_model:
        try:
            judge, _ = client.structured(s.judge_model, _Judge,
                                         "Rate how well the ANSWER fulfils the REQUEST (0 = useless, 1 = fully correct and complete).",
                                         f"REQUEST:\n{prompt[:6000]}\n\nANSWER:\n{answer[:8000]}", max_tokens=300)
            checks["llm_judge"] = round(judge.score, 3)
            score = 0.4 * score + 0.6 * judge.score
            method = "heuristic+llm_judge"
            if judge.reason:
                notes.append(judge.reason[:300])
        except LLMUnavailable as exc:
            notes.append(f"LLM judge unavailable: {exc.message}")
    if checks["not_refusal"] == 0.0:
        score = min(score, 0.2)
    return Evaluation(score=round(score, 3), passed=score >= threshold, checks=checks, method=method, notes=notes)
