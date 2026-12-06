"""Prompt Reorganizer pipeline: preprocess -> extract -> organise -> markdown -> validate."""
from __future__ import annotations

import hashlib
from collections import OrderedDict

from backend.components.prompt_reorganizer.extractor import extract
from backend.components.prompt_reorganizer.markdown_generator import generate_markdown
from backend.components.prompt_reorganizer.organizer import organize
from backend.components.prompt_reorganizer.preprocess import preprocess
from backend.components.prompt_reorganizer.schemas import ReorganizeResult, ValidationReport
from backend.components.prompt_reorganizer.validator import validate
from backend.core.exceptions import ValidationFailed
from backend.utils.token_counter import count_tokens, reduction_pct

# Prompts this short are already compact: Markdown headers would only add tokens.
MIN_TOKENS_TO_RESTRUCTURE = 25
# Accept a restructured prompt that is at most this much larger than the original
# (structure can be worth a few tokens, but never a large increase).
MAX_GROWTH = 0.10

_cache: "OrderedDict[str, ReorganizeResult]" = OrderedDict()
_CACHE_SIZE = 256


def reorganize(prompt: str, *, use_llm: bool | None = None, llm_validate: bool = False,
               token_model: str | None = None) -> ReorganizeResult:
    if not prompt or not prompt.strip():
        raise ValidationFailed("Prompt is empty.")

    cache_key = hashlib.sha256(f"{use_llm}|{llm_validate}|{token_model}|{prompt}".encode()).hexdigest()
    if cache_key in _cache:  # avoid repeating identical extraction work
        _cache.move_to_end(cache_key)
        return _cache[cache_key]

    original_count = count_tokens(prompt, token_model)
    normalised, units = preprocess(prompt)

    def _fallback(reason: str, report: ValidationReport | None = None, method: str = "rule_based", usage: dict | None = None):
        rep = report or ValidationReport(passed=True, checks={}, notes=[])
        rep.notes.append(reason)
        return ReorganizeResult(
            original_prompt=prompt, optimized_prompt=prompt,
            original_tokens=original_count.tokens, optimized_tokens=original_count.tokens,
            token_reduction_percentage=0.0, token_count_method=original_count.method,
            token_count_exact=original_count.exact, extraction_method=method,
            validation_status="fallback_original", used_fallback=True, validation=rep, llm_usage=usage or {},
        )

    if original_count.tokens < MIN_TOKENS_TO_RESTRUCTURE:
        result = _fallback(f"Prompt is already compact (<{MIN_TOKENS_TO_RESTRUCTURE} tokens); kept as-is.")
    else:
        extraction, method, usage = extract(normalised, units, use_llm=use_llm)
        sections = organize(extraction)
        markdown = generate_markdown(sections, extraction.technologies)
        # LLM output paraphrases more than rules do, so the keyword bar is lower.
        report = validate(normalised, markdown, keyword_threshold=0.9 if method == "rule_based" else 0.8,
                          use_llm=llm_validate)
        optimized_count = count_tokens(markdown, token_model)
        if not report.passed:
            result = _fallback("Validation failed: returning the original prompt.", report, method, usage)
        elif optimized_count.tokens > original_count.tokens * (1 + MAX_GROWTH):
            result = _fallback(
                f"Structured version would add {optimized_count.tokens - original_count.tokens} tokens; kept original.",
                report, method, usage)
        else:
            result = ReorganizeResult(
                original_prompt=prompt, optimized_prompt=markdown,
                original_tokens=original_count.tokens, optimized_tokens=optimized_count.tokens,
                token_reduction_percentage=reduction_pct(original_count.tokens, optimized_count.tokens),
                token_count_method=optimized_count.method, token_count_exact=optimized_count.exact,
                extraction_method=method, validation_status="success", used_fallback=False,
                validation=report, sections={k: [i.text for i in v] for k, v in sections.items()},
                llm_usage=usage,
            )

    _cache[cache_key] = result
    if len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return result
