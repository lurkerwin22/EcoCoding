"""Which dataset models can actually be called, and how (LiteLLM model strings).

A dataset API ID is NOT proof a model is callable. A model becomes callable only when:
  * it is listed in ROUTER_MODEL_MAP (explicit, always wins), or
  * ROUTER_AUTO_MAP=true and the API key of a provider that serves it is set in the environment.

Every mapping carries a `match` label so answers stay honest:
  * "dataset_host"   - same model on the same host as in the dataset (impact estimate applies directly);
  * "other_host"     - same model weights/version served by another host (e.g. Llama 3.3 70B on Groq instead
                       of AWS): the dataset impact estimate is for the dataset's host, not the one called;
  * "equivalent"     - a close substitute (other size/version or a moving alias such as deepseek-chat).
                       Only used when ROUTER_ALLOW_EQUIVALENTS=true;
  * "manual"         - from ROUTER_MODEL_MAP.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from backend.core.config import get_settings

KEY_ENV = {
    "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY",
    "xai": "XAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY", "mistral": "MISTRAL_API_KEY",
    "groq": "GROQ_API_KEY", "bedrock": "AWS_ACCESS_KEY_ID",
}

# Groq-hosted models (checked 2026-12-06 against console.groq.com/docs/models and /deprecations).
# Same weights as these dataset entries, different host:
GROQ_SAME_MODEL = {
    "meta.llama3-1-8b-instruct-v1:0": "groq/llama-3.1-8b-instant",
    "us.meta.llama3-3-70b-instruct-v1:0": "groq/llama-3.3-70b-versatile",
}
# Close substitutes (only with ROUTER_ALLOW_EQUIVALENTS=true): smaller/older Llamas -> nearest Groq Llama.
GROQ_EQUIVALENT = {
    "meta.llama3-8b-instruct-v1:0": "groq/llama-3.1-8b-instant",
    "us.meta.llama3-2-1b-instruct-v1:0": "groq/llama-3.1-8b-instant",
    "us.meta.llama3-2-3b-instruct-v1:0": "groq/llama-3.1-8b-instant",
    "meta.llama3-70b-instruct-v1:0": "groq/llama-3.3-70b-versatile",
    "meta.llama3-1-70b-instruct-v1:0": "groq/llama-3.3-70b-versatile",
    "us.meta.llama3-1-70b-instruct-v1:0": "groq/llama-3.3-70b-versatile",
    # Llama 4 Maverick/Scout were retired on Groq (2026-03-09 / 2026-07-17) and are deliberately not mapped:
    # Groq's suggested replacement (gpt-oss) is a different model family, not an equivalent.
}
MISTRAL_API = {  # dataset (Azure) API ID -> Mistral La Plateforme model
    "mistral-medium-2505": ("mistral/mistral-medium-2505", "other_host"),
    "Mistral-Large-2411": ("mistral/mistral-large-2411", "other_host"),
    "Mistral-Nemo": ("mistral/open-mistral-nemo", "other_host"),
    "Mistral-small": ("mistral/mistral-small-latest", "equivalent"),
}
_EFFORT_RE = re.compile(r"\((minimal|low|medium|high)\)", re.I)


@dataclass(frozen=True)
class CallTarget:
    litellm_model: str
    provider: str
    match: str
    params: dict = field(default_factory=dict)


def _has_key(provider: str) -> bool:
    return bool(os.getenv(KEY_ENV[provider]))


def _effort(model_name: str) -> dict:
    m = _EFFORT_RE.search(model_name or "")
    if not m:
        return {}
    effort = m.group(1).lower()
    # "minimal" exists for GPT-5 family only; others accept low/medium/high
    return {"reasoning_effort": effort}


def candidates_for(model: str, api_id: str | None, company: str | None, host: str | None) -> list[CallTarget]:
    """All ways this dataset model could be called, best first (provider keys not checked here)."""
    api_id = str(api_id or "")
    out: list[CallTarget] = []
    allow_eq = get_settings().allow_equivalents
    if company == "OpenAI":
        out.append(CallTarget(f"openai/{api_id}", "openai", "other_host" if host == "Azure" else "dataset_host",
                              _effort(model)))
    elif company == "Anthropic":
        out.append(CallTarget(f"anthropic/{api_id}", "anthropic", "dataset_host"))
    elif company == "Google":
        out.append(CallTarget(f"gemini/{api_id.split('/')[-1]}", "gemini",
                              "dataset_host" if "AI Studio" in model else "other_host"))
    elif company == "xAI":
        out.append(CallTarget(f"xai/{api_id}", "xai", "dataset_host",
                              _effort(model) if "mini" in api_id else {}))
    elif company == "DeepSeek":
        if host == "DeepSeek" and allow_eq:
            # deepseek-chat / deepseek-reasoner are moving aliases to DeepSeek's current version
            out.append(CallTarget(f"deepseek/{api_id}", "deepseek", "equivalent"))
    elif company == "Mistral AI" and api_id in MISTRAL_API:
        target, match = MISTRAL_API[api_id]
        if match != "equivalent" or allow_eq:
            out.append(CallTarget(target, "mistral", match))
    if host == "AWS":
        out.append(CallTarget(f"bedrock/{api_id}", "bedrock", "dataset_host"))
    if api_id in GROQ_SAME_MODEL:
        out.append(CallTarget(GROQ_SAME_MODEL[api_id], "groq", "other_host"))
    elif allow_eq and api_id in GROQ_EQUIVALENT:
        out.append(CallTarget(GROQ_EQUIVALENT[api_id], "groq", "equivalent"))
    return out


def resolve(model: str, api_id: str | None, company: str | None = None, host: str | None = None) -> CallTarget | None:
    s = get_settings()
    manual = s.model_map.get(str(api_id or "")) or s.model_map.get(model)
    if manual:
        return CallTarget(manual, manual.split("/", 1)[0], "manual", _effort(model))
    if not s.auto_map:
        return None
    rank = {"dataset_host": 0, "other_host": 1, "equivalent": 2}
    usable = [t for t in candidates_for(model, api_id, company, host) if _has_key(t.provider)]
    return sorted(usable, key=lambda t: rank[t.match])[0] if usable else None


def configured_providers() -> list[str]:
    return [p for p in KEY_ENV if _has_key(p)]
