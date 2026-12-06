"""Provider-agnostic LLM access through LiteLLM.

LiteLLM gives one `completion()` call for OpenAI, Anthropic, Google, Mistral, etc.
API keys are read by LiteLLM from the usual env vars (OPENAI_API_KEY, ANTHROPIC_API_KEY...).
We never log or return them.

Version note: written against litellm>=1.50 (`litellm.completion`, `response.usage`).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from backend.core.config import get_settings
from backend.core.exceptions import LLMUnavailable
from backend.core.logging import get_logger

log = get_logger("llm")
T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float = 0.0
    extra: dict = field(default_factory=dict)


def _litellm():
    try:
        import litellm

        litellm.drop_params = True  # ignore params a provider does not support
        return litellm
    except ImportError as exc:  # pragma: no cover
        raise LLMUnavailable("litellm is not installed") from exc


def complete(model: str, messages: list[dict], *, max_tokens: int = 1024, temperature: float = 0.0,
             json_mode: bool = False, params: dict | None = None) -> LLMResult:
    if not model:
        raise LLMUnavailable("No model configured for this call.")
    litellm = _litellm()
    kwargs = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature,
                  timeout=get_settings().llm_timeout_s)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if params:  # e.g. reasoning_effort for reasoning variants; unsupported params are dropped by LiteLLM
        kwargs.update(params)
        if "reasoning_effort" in params:
            kwargs.pop("temperature", None)  # reasoning models reject custom temperature
    start = time.perf_counter()
    try:
        resp = litellm.completion(**kwargs)
    except Exception as exc:
        log.warning("LLM call failed for model=%s: %s", model, type(exc).__name__)
        raise LLMUnavailable(f"LLM call failed ({type(exc).__name__}).") from exc
    latency = time.perf_counter() - start
    usage = getattr(resp, "usage", None)
    text = resp.choices[0].message.content or ""
    return LLMResult(
        text=text,
        model=model,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        latency_s=round(latency, 3),
    )


def _extract_json(text: str) -> dict:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            text = text[start:end + 1]
    return json.loads(text)


def structured(model: str, schema: type[T], system: str, user: str, *, max_tokens: int = 2048) -> tuple[T, LLMResult]:
    """Ask for JSON matching a Pydantic schema; validate it; one repair retry."""
    schema_json = json.dumps(schema.model_json_schema())
    messages = [
        {"role": "system", "content": f"{system}\n\nReturn ONLY a JSON object matching this JSON schema:\n{schema_json}"},
        {"role": "user", "content": user},
    ]
    last_err: Exception | None = None
    for _ in range(2):
        result = complete(model, messages, max_tokens=max_tokens, json_mode=True)
        try:
            return schema.model_validate(_extract_json(result.text)), result
        except (ValueError, ValidationError) as exc:
            last_err = exc
            messages += [
                {"role": "assistant", "content": result.text},
                {"role": "user", "content": f"That JSON was invalid: {str(exc)[:400]}. Return corrected JSON only."},
            ]
    raise LLMUnavailable(f"Structured output failed validation: {last_err}")
