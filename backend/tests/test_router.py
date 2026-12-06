import json

import pytest

from backend.components.llm_router import router as router_mod
from backend.components.llm_router.dataset import column_report, load_table
from backend.components.llm_router.evaluator import evaluate_answer
from backend.components.llm_router.request_analyzer import RequestAnalysis, analyze_request
from backend.components.llm_router.router import route
from backend.components.llm_router.scoring import global_weights, minmax
from backend.components.llm_router.selector import select_model
from backend.core.exceptions import DatasetUnavailable
from backend.llm.client import LLMResult

CODING = "Implement a FastAPI endpoint in Python with unit tests. It must validate input and handle errors."
SIMPLE = "What is the capital of France?"
MATH = "Solve this integral and prove the theorem rigorously step by step, show the derivative."


def test_dataset_columns_resolved_with_naming_variants():
    t = load_table()
    rep = column_report(t)
    assert rep["performance"]["resolved"]["ttft_s"] == "First AnswerToken (s)"
    assert "mean_combined_energy_wh" in rep["environment"]["resolved"]
    assert set(t.df["length"]) == {"short", "medium", "long", "extra_long"}


def test_missing_dataset(monkeypatch, tmp_path):
    monkeypatch.setenv("DATASET_PATH", str(tmp_path / "nope.csv"))
    from backend.core.config import get_settings
    get_settings.cache_clear()
    with pytest.raises(DatasetUnavailable):
        load_table()


def test_categories_multilabel_sum_to_one():
    a = analyze_request(CODING + " Also compute the probability with an equation.")
    assert abs(sum(a.categories.values()) - 1) < 1e-9
    assert "coding" in a.categories and "mathematics" in a.categories
    with pytest.raises(ValueError):
        RequestAnalysis(categories={"coding": 0.5}, complexity=0.1, quality_requirement="standard",
                        time_sensitive=False, suggested_output_length="short", input_tokens=1,
                        input_tokens_exact=False, signals={}, method="x")


def test_normalisation_is_bounded_and_ignores_nan():
    import pandas as pd
    s = minmax(pd.Series([1.0, None, 3.0]))
    assert s.iloc[0] == 0 and s.iloc[2] == 1 and pd.isna(s.iloc[1])


def test_dynamic_weights():
    simple, _ = global_weights(0.0, "standard", False)
    hard, _ = global_weights(0.9, "high", False)
    urgent, _ = global_weights(0.2, "standard", True)
    assert hard["quality"] > simple["quality"] and simple["environment"] > hard["environment"]
    assert urgent["performance"] > simple["performance"]
    for w in (simple, hard, urgent):
        assert abs(sum(w.values()) - 1) < 1e-3


def test_simple_task_gets_smaller_model_than_complex():
    t = load_table()
    s, _ = select_model(t, analyze_request(SIMPLE), "short")
    m, _ = select_model(t, analyze_request(MATH), "long")
    assert s.selected_model["model"] in {"Tiny-1", "Small-2"}
    assert m.selected_model["quality_score"] > s.selected_model["quality_score"]
    assert s.selected_model["model"] != s.baseline_model["model"]  # not the flagship by default


def test_coding_prefers_coding_model():
    sel, _ = select_model(load_table(), analyze_request(CODING), "medium")
    assert sel.selected_model["model"] == "Coder-4"


def test_exclusions_explained_and_missing_not_zero():
    sel, _ = select_model(load_table(), analyze_request(SIMPLE), "medium")
    excluded = {e["model"] for e in sel.excluded_models}
    assert {"NoBench-7", "NoEnergy-8"} <= excluded
    for m in sel.ranked_models:
        assert m["model"] not in excluded


def test_output_length_changes_impact():
    t = load_table()
    a = analyze_request(SIMPLE)
    short, _ = select_model(t, a, "short")
    xl, _ = select_model(t, a, "extra_long")
    pick = short.selected_model["model"]
    xl_same = next(m for m in xl.ranked_models if m["model"] == pick)
    assert xl_same["estimated_impact_per_query"]["energy_wh"] > short.selected_model["estimated_impact_per_query"]["energy_wh"]


def test_model_identification_and_savings():
    r = route(SIMPLE, output_length="short")
    sm = r.selection.selected_model
    assert sm["api_id"] and sm["provider"]
    sav = r.impact["savings_vs_baseline"]["energy_wh"]
    assert sav["saving_pct"] > 0 and "dataset_estimate" in r.impact["basis"]
    assert r.execution_status == "not_requested"


def test_execution_disabled_and_unmapped(monkeypatch):
    assert route(SIMPLE, execute=True).execution_status == "disabled"
    monkeypatch.setenv("ENABLE_EXECUTION", "true")
    from backend.core.config import get_settings
    get_settings.cache_clear()
    assert route(SIMPLE, execute=True).execution_status == "no_callable_model"


def test_escalation_on_poor_answer(monkeypatch):
    monkeypatch.setenv("ENABLE_EXECUTION", "true")
    mapping = {m: f"fake/{m}" for m in ["tiny-1", "small-2", "mid-3", "coder-4", "big-5", "huge-6"]}
    monkeypatch.setenv("ROUTER_MODEL_MAP", json.dumps(mapping))
    from backend.core.config import get_settings
    get_settings.cache_clear()
    calls = []

    def fake_complete(model, messages, **kw):
        calls.append(model)
        text = "I'm sorry, I cannot help." if len(calls) == 1 else \
            "```python\nfrom fastapi import FastAPI\napp = FastAPI()\n```\nEndpoint validates input, handles errors, includes unit tests. " * 8
        return LLMResult(text=text, model=model, input_tokens=50, output_tokens=200, latency_s=0.1)

    monkeypatch.setattr(router_mod.client, "complete", fake_complete)
    r = route(CODING, execute=True)
    assert r.execution_status == "accepted_after_escalation"
    assert len(r.attempts) == 2 and r.attempts[0].evaluation.passed is False
    assert r.impact["generation_total"]["energy_wh"] == pytest.approx(
        sum(a.estimated_impact["energy_wh"] for a in r.attempts))


def test_evaluator_heuristics():
    good = evaluate_answer("## Requirements\n- Return a Python function that sorts numbers",
                           "```python\ndef sort_numbers(xs):\n    return sorted(xs)\n```\nThis Python function sorts numbers and returns them.",
                           {"coding": 1.0}, "short")
    bad = evaluate_answer("Write code", "I'm sorry, I cannot do that.", {"coding": 1.0}, "short")
    assert good.passed and not bad.passed


def test_number_parsing_matches_real_dataset_formats():
    import pandas as pd
    from backend.components.llm_router.dataset import _norm, to_number
    out = to_number(pd.Series(["70%", "1,079", "\u221211", "--", None, "3.5"]))
    assert out.tolist()[:3] == [70.0, 1079.0, -11.0] and out.isna().tolist()[3:5] == [True, True] and out.iloc[5] == 3.5
    assert _norm("LiveCodeBench (Coding)") == _norm("LiveCodeBench")
    assert _norm("\U0001d70f\u00b2-Bench Telecom (Agentic Tool Use)") == _norm("\u03c4\u00b2-Bench Telecom")
    assert _norm("Mean Combined Water (Site, mL)") != _norm("Mean Combined Water (Source, mL)")


def test_decommissioned_model_then_fallback(monkeypatch):
    """Provider rejects the mapped model (e.g. decommissioned on Groq) -> next candidate -> fallback model."""
    monkeypatch.setenv("ENABLE_EXECUTION", "true")
    monkeypatch.setenv("ROUTER_MODEL_MAP", json.dumps({"small-2": "groq/retired-model"}))
    monkeypatch.setenv("ROUTER_FALLBACK_MODEL", "groq/openai/gpt-oss-120b")
    from backend.core.config import get_settings
    get_settings.cache_clear()
    from backend.core.exceptions import LLMUnavailable

    def fake_complete(model, messages, **kw):
        if model == "groq/retired-model":
            raise LLMUnavailable("LLM call failed (NotFoundError).")
        return LLMResult(text="Paris is the capital of France. " * 10, model=model, input_tokens=10, output_tokens=30)

    monkeypatch.setattr(router_mod.client, "complete", fake_complete)
    r = route(SIMPLE, execute=True, output_length="short")
    assert [a.status for a in r.attempts] == ["error", "success"]
    assert r.execution_status == "fallback" and r.final_model["fallback"] is True
    assert r.impact["generation_total"]["energy_wh"] is None  # never invent the fallback's impact
    assert "not estimated" in r.impact["generation_total_note"]
    assert "Small-2" in r.execution_note or "retired-model" in r.execution_note


def test_below_floor_mapped_model_is_used_and_flagged(monkeypatch):
    monkeypatch.setenv("ENABLE_EXECUTION", "true")
    monkeypatch.setenv("ROUTER_MODEL_MAP", json.dumps({"tiny-1": "groq/tiny"}))
    from backend.core.config import get_settings
    get_settings.cache_clear()
    monkeypatch.setattr(router_mod.client, "complete", lambda model, messages, **kw: LLMResult(
        text="```python\nfrom fastapi import FastAPI\n```\nEndpoint validates input and handles errors with unit tests. " * 6,
        model=model))
    r = route(CODING, execute=True)
    assert r.attempts and r.attempts[0].model == "Tiny-1"
    assert "quality floor" in r.execution_note
