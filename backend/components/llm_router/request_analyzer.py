"""Step 1: request analysis - task categories, complexity, quality and latency needs.

Deterministic keyword/structure scoring by default (no LLM call needed to route).
An optional helper-LLM classifier can be enabled with use_llm=True.
All category weights are validated to sum to 1.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

from backend.core.config import get_settings
from backend.core.exceptions import LLMUnavailable
from backend.llm import client
from backend.utils.token_counter import count_tokens

CATEGORIES = ["coding", "mathematics", "reasoning", "science", "instruction_following",
              "long_context", "tool_use", "knowledge", "vision", "general"]

_PATTERNS: dict[str, list[str]] = {
    "coding": [r"\bcode\b", r"\bfunction\b", r"\bpython\b", r"\bjavascript\b", r"\btypescript\b", r"\bjava\b",
               r"\bapi\b", r"\bbug\b", r"\bdebug", r"\brefactor", r"\bsql\b", r"\bclass\b", r"\bscript\b",
               r"\bimplement", r"\bcompile", r"\bendpoint", r"\bunit tests?\b", r"\bregex\b", r"```", r"\bfastapi\b",
               r"\breact\b", r"\bdocker", r"\balgorithm"],
    "mathematics": [r"\bcalculat", r"\bequation", r"\bintegral", r"\bderivative", r"\bprove\b", r"\bproof\b",
                    r"\bprobabilit", r"\bmatrix", r"\balgebra", r"\bgeometr", r"\bstatistic", r"\bsolve\b",
                    r"[0-9]\s*[\^*/+=-]\s*[0-9x]", r"\btheorem"],
    "reasoning": [r"\bwhy\b", r"\banaly[sz]", r"\bcompare\b", r"\btrade-?offs?\b", r"\bstep by step\b",
                  r"\breason", r"\bevaluate\b", r"\bpros and cons\b", r"\bstrategy\b", r"\bdecide\b", r"\bplan\b",
                  r"\barchitecture\b", r"\bdesign\b", r"\bimplications?\b"],
    "science": [r"\bphysics\b", r"\bchemi", r"\bbiolog", r"\bmolecul", r"\bquantum\b", r"\bexperiment",
                r"\bhypothes", r"\bscientific\b", r"\bprotein", r"\bthermodynamic", r"\bclimate\b"],
    "instruction_following": [r"\bformat\b", r"\bexactly\b", r"\bjson\b", r"\btable\b", r"\bbullet",
                              r"\bno more than\b", r"\bat most\b", r"\bwords?\b", r"\btemplate\b", r"\bmust\b",
                              r"\bdo not\b", r"\bdon't\b", r"\bconstraints?\b"],
    "long_context": [r"\bdocument\b", r"\bsummari[sz]e\b", r"\bthe following (text|report|article)\b",
                     r"\battached\b", r"\bexcerpts?\b", r"\btranscript\b", r"\bpdf\b"],
    "tool_use": [r"\bagent", r"\btool", r"\bfunction call", r"\bterminal\b", r"\bshell\b", r"\bcommand line\b",
                 r"\bworkflow automation\b", r"\bbrowse\b", r"\bapi calls?\b"],
    "knowledge": [r"\bwhat is\b", r"\bwho (is|was)\b", r"\bwhen did\b", r"\bdefine\b", r"\bhistory of\b",
                  r"\bfacts?\b", r"\bexplain\b", r"\bdefinition\b"],
    "vision": [r"\bimage\b", r"\bphoto\b", r"\bpicture\b", r"\bdiagram\b", r"\bscreenshot\b", r"\bchart\b"],
}

_HIGH_QUALITY = re.compile(r"\b(production|critical|accurate|accuracy|precise|rigorous|legal|medical|financial|"
                           r"security|safety|exam|proof|prove|no mistakes|carefully|thorough)\b", re.I)
_TIME_SENSITIVE = re.compile(r"\b(urgent|asap|quick(ly)?|fast|real[- ]time|immediately|right now|in a hurry|"
                             r"low latency|instantly)\b", re.I)
_LENGTH_HINTS = [
    ("short", re.compile(r"\b(one (sentence|line|word)|briefly|short answer|tl;?dr|yes or no|in a few words|one-liner)\b", re.I)),
    ("extra_long", re.compile(r"\b(full (report|application|implementation)|complete (backend|system|codebase)|"
                              r"comprehensive|in depth|detailed report|entire|whole project)\b", re.I)),
    ("long", re.compile(r"\b(essay|article|report|detailed|tutorial|documentation|multiple files|test suite)\b", re.I)),
]


class RequestAnalysis(BaseModel):
    categories: dict[str, float]
    complexity: float = Field(ge=0, le=1)
    quality_requirement: str  # standard | high
    time_sensitive: bool
    suggested_output_length: str
    input_tokens: int
    input_tokens_exact: bool
    signals: dict
    method: str

    @field_validator("categories")
    @classmethod
    def _sum_to_one(cls, v: dict[str, float]) -> dict[str, float]:
        total = sum(v.values())
        if not v or abs(total - 1.0) > 1e-6:
            raise ValueError(f"category weights must sum to 1 (got {total})")
        return v


class _LLMCategories(BaseModel):
    categories: dict[str, float]
    complexity: float = Field(ge=0, le=1)


def _normalise(scores: dict[str, float], min_share: float = 0.08) -> dict[str, float]:
    scores = {k: v for k, v in scores.items() if v > 0}
    if not scores:
        return {"general": 1.0}
    total = sum(scores.values())
    shares = {k: v / total for k, v in scores.items()}
    shares = {k: v for k, v in shares.items() if v >= min_share} or {max(shares, key=shares.get): 1.0}
    total = sum(shares.values())
    rounded = {k: round(v / total, 4) for k, v in sorted(shares.items(), key=lambda kv: -kv[1])}
    # fix rounding so the weights sum to exactly 1
    first = next(iter(rounded))
    rounded[first] = round(rounded[first] + 1.0 - sum(rounded.values()), 4)
    return rounded


def keyword_scores(text: str) -> dict[str, float]:
    t = text.lower()
    return {cat: float(sum(len(re.findall(p, t)) for p in pats)) for cat, pats in _PATTERNS.items()}


def estimate_complexity(text: str, tokens: int, scores: dict[str, float]) -> tuple[float, dict]:
    requirements = len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)])\s+", text)) + \
        len(re.findall(r"\b(must|should|need to|required|ensure)\b", text, re.I))
    hard_domains = sum(1 for c in ("coding", "mathematics", "reasoning", "science", "tool_use") if scores.get(c, 0) > 0)
    length_term = min(1.0, tokens / 800)
    req_term = min(1.0, requirements / 12)
    domain_term = min(1.0, hard_domains / 3)
    hq = 1.0 if _HIGH_QUALITY.search(text) else 0.0
    complexity = round(min(1.0, 0.30 * length_term + 0.30 * req_term + 0.30 * domain_term + 0.10 * hq), 3)
    return complexity, {"length_term": round(length_term, 3), "requirements_found": requirements,
                        "hard_domains": hard_domains, "high_quality_keywords": bool(hq)}


def suggest_length(text: str, scores: dict[str, float], complexity: float) -> str:
    for label, rx in _LENGTH_HINTS:
        if rx.search(text):
            return label
    if scores.get("coding", 0) >= 2:  # code answers are rarely shorter than ~1,000 tokens
        return "long" if complexity > 0.5 else "medium"
    return "medium" if complexity >= 0.25 else "short"


def analyze_request(text: str, *, use_llm: bool = False) -> RequestAnalysis:
    tc = count_tokens(text)
    scores = keyword_scores(text)
    if tc.tokens > 3000:
        scores["long_context"] = scores.get("long_context", 0) + 3
    method = "keyword_rules"
    categories = _normalise(scores)
    complexity, signals = estimate_complexity(text, tc.tokens, scores)

    if use_llm and get_settings().helper_llm_enabled:
        try:
            res, _ = client.structured(get_settings().helper_model, _LLMCategories,
                                       f"Classify the task. Allowed categories: {', '.join(CATEGORIES)}. "
                                       "Weights in [0,1] must sum to 1. complexity in [0,1].", text[:6000])
            cats = {k: v for k, v in res.categories.items() if k in CATEGORIES and v > 0}
            if cats:
                categories, complexity, method = _normalise(cats, 0.0), round(res.complexity, 3), "llm"
        except LLMUnavailable:
            pass

    if "general" not in categories and max(scores.values() or [0]) <= 1:
        # weak evidence for any specific category: blend in general capability
        categories = _normalise({**{k: v * 2 for k, v in categories.items()}, "general": 1.0})

    return RequestAnalysis(
        categories=categories, complexity=complexity,
        quality_requirement="high" if _HIGH_QUALITY.search(text) else "standard",
        time_sensitive=bool(_TIME_SENSITIVE.search(text)),
        suggested_output_length=suggest_length(text, scores, complexity),
        input_tokens=tc.tokens, input_tokens_exact=tc.exact, signals=signals, method=method,
    )
