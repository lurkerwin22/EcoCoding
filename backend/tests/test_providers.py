from backend.components.llm_router.providers import resolve


def _cfg(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from backend.core.config import get_settings
    get_settings.cache_clear()


def test_nothing_callable_without_keys():
    assert resolve("Llama 3.3 70B", "us.meta.llama3-3-70b-instruct-v1:0", "Meta", "AWS") is None


def test_groq_key_maps_same_model_only_by_default(monkeypatch):
    _cfg(monkeypatch, GROQ_API_KEY="gsk_test")
    t = resolve("Llama 3.3 70B", "us.meta.llama3-3-70b-instruct-v1:0", "Meta", "AWS")
    assert t.litellm_model == "groq/llama-3.3-70b-versatile" and t.match == "other_host"
    assert resolve("Llama 3 70B", "meta.llama3-70b-instruct-v1:0", "Meta", "AWS") is None
    assert resolve("Llama 4 Maverick", "us.meta.llama4-maverick-17b-instruct-v1:0", "Meta", "AWS") is None


def test_groq_equivalents_are_opt_in_and_labelled(monkeypatch):
    _cfg(monkeypatch, GROQ_API_KEY="gsk_test", ROUTER_ALLOW_EQUIVALENTS="true")
    t = resolve("Llama 3 70B", "meta.llama3-70b-instruct-v1:0", "Meta", "AWS")
    assert t.litellm_model == "groq/llama-3.3-70b-versatile" and t.match == "equivalent"


def test_native_providers_and_reasoning_effort(monkeypatch):
    _cfg(monkeypatch, OPENAI_API_KEY="sk-test", ANTHROPIC_API_KEY="x", GEMINI_API_KEY="x", XAI_API_KEY="x")
    t = resolve("GPT-5 mini (minimal)", "gpt-5-mini-2025-08-07", "OpenAI", "Azure")
    assert t.litellm_model == "openai/gpt-5-mini-2025-08-07" and t.params == {"reasoning_effort": "minimal"}
    assert resolve("Claude 4.5 Haiku", "claude-haiku-4-5-20251001", "Anthropic", "Anthropic").match == "dataset_host"
    assert resolve("Gemini 2.5 Flash (Vertex)", "google/gemini-2.5-flash", "Google", "Google").litellm_model == "gemini/gemini-2.5-flash"
    assert resolve("Grok 3 mini Reasoning (high)", "grok-3-mini-beta", "xAI", "xAI").params == {"reasoning_effort": "high"}


def test_bedrock_preferred_over_groq_when_both_keys(monkeypatch):
    _cfg(monkeypatch, GROQ_API_KEY="g", AWS_ACCESS_KEY_ID="a")
    t = resolve("Llama 3.1 8B", "meta.llama3-1-8b-instruct-v1:0", "Meta", "AWS")
    assert t.litellm_model == "bedrock/meta.llama3-1-8b-instruct-v1:0" and t.match == "dataset_host"


def test_manual_map_wins(monkeypatch):
    _cfg(monkeypatch, GROQ_API_KEY="g", ROUTER_MODEL_MAP='{"meta.llama3-1-8b-instruct-v1:0": "groq/custom"}')
    assert resolve("Llama 3.1 8B", "meta.llama3-1-8b-instruct-v1:0", "Meta", "AWS").match == "manual"
