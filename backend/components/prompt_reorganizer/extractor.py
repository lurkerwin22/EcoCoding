"""Step 2: information extraction.

Primary path: ONE helper-LLM call returning structured JSON (validated by Pydantic).
Fallback path: deterministic rule-based classification of preprocessed units, used
when no helper model is configured or the LLM call/validation fails.
"""
from __future__ import annotations

import re

from backend.components.prompt_reorganizer.preprocess import Unit, strip_step_prefix
from backend.components.prompt_reorganizer.schemas import Extraction, InfoItem
from backend.core.config import get_settings
from backend.core.exceptions import LLMUnavailable
from backend.core.logging import get_logger
from backend.llm import client

log = get_logger("prompt.extractor")

SYSTEM_PROMPT = """You restructure user prompts for LLMs. Split the prompt into ATOMIC information items.
Rules:
- Keep the user's wording. Never add requirements, assumptions or facts that are not in the prompt.
- Copy every number, unit, name, URL and code block EXACTLY.
- Each item gets one category: role, objective, context, requirement, constraint, workflow_step,
  input, output, technology, evaluation, example, code, other.
- mandatory=false ONLY when the user marked it optional ("if possible", "optionally", "nice to have").
- order = position of the item in the original prompt.
- Drop only greetings/thanks/politeness. Keep negations (not, never, don't, avoid) intact.
- List technologies mentioned in `technologies`."""

TECH_TERMS = {
    "python", "javascript", "typescript", "java", "c++", "c#", "go", "rust", "sql", "react", "vue", "angular",
    "fastapi", "flask", "django", "node", "node.js", "express", "pandas", "numpy", "pytorch", "tensorflow",
    "docker", "kubernetes", "aws", "gcp", "azure", "postgresql", "mysql", "mongodb", "redis", "langchain",
    "litellm", "tiktoken", "pydantic", "html", "css", "tailwind", "next.js", "git", "linux", "bash", "excel",
}

_RULES: list[tuple[str, re.Pattern]] = [
    ("role", re.compile(r"\b(you are|act as|as an? (expert|senior|professional)|your role)\b", re.I)),
    ("evaluation", re.compile(r"\b(success (criteria|metric)|evaluat\w+|criteria|benchmark|measured? by|test cases?|accuracy of)\b", re.I)),
    ("constraint", re.compile(r"\b(must not|mustn't|do not|don't|never|avoid|without|no more than|at most|at least|maximum|minimum|limit\w*|only use|deadline|within \d|under \d|budget)\b", re.I)),
    ("output", re.compile(r"\b(return|output|respond|reply|format|in json|as a table|markdown|deliver\w*|produce|the result should)\b", re.I)),
    ("input", re.compile(r"\b(given|input|i have|here is|here are|attached|provided|the data(set)? (is|contains))\b", re.I)),
    ("workflow_step", re.compile(r"^(first|then|next|after that|afterwards|finally|step \d+|lastly)\b", re.I)),
    ("requirement", re.compile(r"\b(must|should|need(s)? to|required?|ensure|make sure|has to|have to|support|include|implement|handle)\b", re.I)),
    ("objective", re.compile(r"^(write|create|build|develop|design|explain|summari[sz]e|generate|implement|analy[sz]e|fix|debug|translate|compare|help|draft|calculate|find|make|convert|optimi[sz]e)\b|\b(goal|objective|aim) (is|:)", re.I)),
]
_OPTIONAL_RE = re.compile(r"\b(optional(ly)?|if possible|nice to have|ideally|if you can|bonus|could also)\b", re.I)


def classify_unit(unit: Unit) -> str:
    if unit.is_code:
        return "code"
    if unit.is_numbered:
        return "workflow_step"
    for cat, rx in _RULES:
        if rx.search(unit.text):
            return cat
    return "requirement" if unit.is_list_item else "context"


def rule_based_extract(units: list[Unit]) -> Extraction:
    items: list[InfoItem] = []
    techs: list[str] = []
    for u in units:
        cat = classify_unit(u)
        optional = bool(_OPTIONAL_RE.search(u.text))
        if optional and cat == "context":
            cat = "requirement"
        text = strip_step_prefix(u.text) if cat == "workflow_step" and not u.is_numbered else u.text
        items.append(InfoItem(text=text, category=cat, mandatory=not optional, order=u.order))
        if not u.is_code:
            for tok in re.findall(r"[A-Za-z][A-Za-z0-9+#.]*", u.text):
                t = tok.lower().rstrip(".")
                if t in TECH_TERMS and t not in [x.lower() for x in techs]:
                    techs.append(tok.rstrip("."))
    # If nothing was identified as the objective, promote the first non-role/context unit.
    if items and not any(i.category == "objective" for i in items):
        for it in items:
            if it.category not in ("role", "code"):
                it.category = "objective"
                break
    return Extraction(items=items, technologies=techs)


def llm_extract(prompt: str) -> tuple[Extraction, dict]:
    settings = get_settings()
    extraction, result = client.structured(settings.helper_model, Extraction, SYSTEM_PROMPT, prompt)
    usage = {"model": result.model, "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
             "latency_s": result.latency_s}
    return extraction, usage


def extract(prompt: str, units: list[Unit], use_llm: bool | None = None) -> tuple[Extraction, str, dict]:
    """Return (extraction, method, llm_usage)."""
    settings = get_settings()
    if use_llm is None:
        use_llm = settings.helper_llm_enabled
    if use_llm:
        try:
            extraction, usage = llm_extract(prompt)
            if extraction.items:
                return extraction, "llm", usage
        except LLMUnavailable as exc:
            log.warning("LLM extraction unavailable, using rule-based fallback: %s", exc.message)
    return rule_based_extract(units), "rule_based", {}
