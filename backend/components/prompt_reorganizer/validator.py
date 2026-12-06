"""Step 5: information-preservation validation (deterministic, optional LLM check).

Checks that the structured Markdown still contains every number, URL and code
block, enough of the original content words, and no fewer negations (a lost
"not" flips meaning). Failing validation makes the pipeline fall back to the
original prompt.
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from backend.components.prompt_reorganizer.schemas import ValidationReport
from backend.core.config import get_settings
from backend.core.exceptions import LLMUnavailable
from backend.llm import client
from backend.utils.text_utils import code_blocks_in, keywords, numbers_in, urls_in

_NEGATION_RE = re.compile(r"\b(not|never|no|don't|do not|doesn't|mustn't|cannot|can't|won't|without|avoid)\b", re.I)
# Words removed on purpose by preprocessing (greetings, politeness, step adverbs replaced by numbering).
_FILLER_WORDS = {"hello", "thanks", "thank", "hey", "kindly", "advance", "much", "help", "first", "firstly",
                 "then", "next", "finally", "lastly", "afterwards", "additionally"}


class _LLMCheck(BaseModel):
    preserved: bool
    missing_information: list[str] = []
    changed_meaning: list[str] = []


def validate(original: str, markdown: str, *, keyword_threshold: float = 0.9, use_llm: bool = False) -> ValidationReport:
    notes: list[str] = []
    out_lower = markdown.lower()

    miss_num = sorted(n for n in numbers_in(original) if n not in numbers_in(markdown))
    miss_url = sorted(u for u in urls_in(original) if u not in markdown)
    codes_ok = all(c in markdown for c in code_blocks_in(original))

    orig_kw = {k for k in keywords(original) if k not in _FILLER_WORDS}
    out_kw = set(keywords(markdown))
    missing_kw = sorted(k for k in orig_kw if k not in out_kw and k not in out_lower)
    coverage = 1.0 if not orig_kw else round(1 - len(missing_kw) / len(orig_kw), 3)

    neg_ok = len(_NEGATION_RE.findall(markdown)) >= len(_NEGATION_RE.findall(original))
    non_empty = bool(markdown.strip())

    checks = {
        "non_empty": non_empty,
        "numbers_preserved": not miss_num,
        "urls_preserved": not miss_url,
        "code_blocks_preserved": codes_ok,
        "keyword_coverage": coverage >= keyword_threshold,
        "negations_preserved": neg_ok,
    }

    if use_llm and get_settings().helper_llm_enabled:
        try:
            verdict, _ = client.structured(
                get_settings().judge_model or get_settings().helper_model, _LLMCheck,
                "Compare ORIGINAL and RESTRUCTURED prompts. Report information missing from RESTRUCTURED or whose meaning changed.",
                f"ORIGINAL:\n{original}\n\nRESTRUCTURED:\n{markdown}",
            )
            checks["llm_meaning_preserved"] = verdict.preserved and not verdict.changed_meaning
            notes += [f"LLM: missing '{m}'" for m in verdict.missing_information]
            notes += [f"LLM: changed '{m}'" for m in verdict.changed_meaning]
        except LLMUnavailable as exc:
            notes.append(f"LLM validation skipped: {exc.message}")

    return ValidationReport(
        passed=all(checks.values()),
        checks=checks,
        missing_numbers=miss_num,
        missing_urls=miss_url,
        missing_keywords=missing_kw[:50],
        keyword_coverage=coverage,
        notes=notes,
    )
