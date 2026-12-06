"""Token counting.

Different providers use different tokenizers, so every count carries a `method`
and an `exact` flag:

* OpenAI-family models -> tiktoken (o200k_base / cl100k_base): exact.
* Everything else, or when tiktoken's encoding files cannot be loaded
  (e.g. offline) -> character heuristic (~4 chars/token): an *estimate*.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import lru_cache

_O200K_PREFIXES = ("gpt-4o", "gpt-4.1", "gpt-5", "o1", "o3", "o4", "gpt-oss")
_CL100K_PREFIXES = ("gpt-4", "gpt-3.5", "text-embedding")

# Approximate per-message overhead for chat formats (role markers etc.).
MESSAGE_OVERHEAD = {"openai": 4, "anthropic": 5, "default": 4}


@dataclass(frozen=True)
class TokenCount:
    tokens: int
    method: str
    exact: bool

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=4)
def _encoding(name: str):
    try:
        import tiktoken

        return tiktoken.get_encoding(name)
    except Exception:  # missing package or encoding file unavailable offline
        return None


def _encoding_name_for(model: str | None) -> str | None:
    if not model:
        return None
    m = model.lower().split("/")[-1]
    if m.startswith(_O200K_PREFIXES):
        return "o200k_base"
    if m.startswith(_CL100K_PREFIXES):
        return "cl100k_base"
    return None


def heuristic_tokens(text: str) -> int:
    if not text:
        return 0
    # Blend of char-based and word-based estimates; robust for prose and code.
    chars = len(text) / 4.0
    words = len(re.findall(r"\w+|[^\w\s]", text)) * 0.75
    return max(1, round((chars + words) / 2))


def count_tokens(text: str, model: str | None = None) -> TokenCount:
    text = text or ""
    enc_name = _encoding_name_for(model)
    if enc_name:
        enc = _encoding(enc_name)
        if enc is not None:
            return TokenCount(len(enc.encode(text)), f"tiktoken:{enc_name}", True)
    # Generic default: cl100k if available, but labelled as an estimate because
    # it is not the target model's tokenizer.
    enc = _encoding("cl100k_base")
    if enc is not None:
        return TokenCount(len(enc.encode(text)), "tiktoken:cl100k_base(proxy)", False)
    return TokenCount(heuristic_tokens(text), "heuristic:chars/4", False)


def count_messages(messages: list[dict], model: str | None = None, provider: str = "default") -> TokenCount:
    overhead = MESSAGE_OVERHEAD.get(provider, MESSAGE_OVERHEAD["default"])
    total, exact, method = 0, True, None
    for msg in messages:
        c = count_tokens(str(msg.get("content", "")), model)
        total += c.tokens + overhead
        exact = exact and c.exact
        method = c.method
    # Message overhead is itself approximate for non-OpenAI providers.
    exact = exact and provider == "openai"
    return TokenCount(total + 3, f"{method or 'n/a'}+overhead", exact)


def reduction_pct(original: int, optimized: int) -> float:
    if original <= 0:
        return 0.0
    return round((original - optimized) / original * 100, 2)
