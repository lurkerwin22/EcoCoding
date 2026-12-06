"""Step 3: optimisation - summarise older conversation content.

Pinned user instructions/decisions/facts are never summarised away: they are kept
verbatim by the selector. The summary covers the remaining older turns.
LLM summarisation (helper model) when configured, extractive otherwise.
"""
from __future__ import annotations

from backend.components.context_manager.analyzer import ContextItem
from backend.core.config import get_settings
from backend.core.exceptions import LLMUnavailable
from backend.core.logging import get_logger
from backend.llm import client
from backend.utils.text_utils import split_sentences

log = get_logger("context.optimizer")

SUMMARY_SYSTEM = """Summarise this earlier part of a conversation for future context.
Keep: user goals, facts, numbers, names, open questions, what the assistant already delivered.
Mark assistant suggestions as "Assistant suggested: ..." (they are NOT user decisions).
Drop greetings, repetition and long explanations. Use terse bullet points. Never invent content."""


def extractive_summary(items: list[ContextItem], max_sentences_per_turn: int = 2) -> str:
    lines: list[str] = []
    for it in items:
        sents = split_sentences(it.text.replace("\n", " "))
        if not sents:
            continue
        kept = sents[:max_sentences_per_turn]
        text = " ".join(kept)
        if len(text) > 300:
            text = text[:297].rsplit(" ", 1)[0] + "..."
        label = "User" if it.role == "user" else "Assistant (suggested)"
        lines.append(f"- {label}: {text}")
    return "\n".join(lines)


def summarize(items: list[ContextItem]) -> tuple[str, str]:
    """Return (summary_text, method)."""
    if not items:
        return "", "none"
    settings = get_settings()
    if settings.helper_llm_enabled:
        transcript = "\n".join(f"{i.role.upper()}: {i.text}" for i in items)
        try:
            res = client.complete(settings.helper_model, [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": transcript},
            ], max_tokens=600)
            if res.text.strip():
                return res.text.strip(), "llm"
        except LLMUnavailable as exc:
            log.warning("LLM summary failed, using extractive summary: %s", exc.message)
    return extractive_summary(items), "extractive"
