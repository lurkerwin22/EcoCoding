"""LLM Router: analyse -> estimate -> select -> execute -> evaluate -> escalate.

Model identification (from the dataset) is kept separate from callability:
a model is only *called* if its API ID (or name) is mapped to a LiteLLM model
string in ROUTER_MODEL_MAP and ENABLE_EXECUTION=true. Otherwise the router
returns the recommendation and estimates without claiming the model is callable.
"""
from __future__ import annotations

import pandas as pd
from pydantic import BaseModel

from backend.components.llm_router.dataset import LENGTHS, load_table
from backend.components.llm_router.providers import CallTarget, resolve
from backend.components.llm_router.evaluator import Evaluation, evaluate_answer
from backend.components.llm_router.request_analyzer import RequestAnalysis, analyze_request
from backend.components.llm_router.selector import (
    IMPACT_FIELDS, Selection, escalation_ladder, impact_of, savings, select_model,
)
from backend.core.config import get_settings
from backend.core.exceptions import LLMUnavailable
from backend.core.logging import get_logger
from backend.llm import client

log = get_logger("router")


class Attempt(BaseModel):
    model: str
    api_id: str | None
    litellm_model: str
    status: str  # success | error
    answer: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float | None = None
    evaluation: Evaluation | None = None
    estimated_impact: dict
    error: str | None = None


class RouteResult(BaseModel):
    analysis: RequestAnalysis
    selection: Selection
    execution_status: str
    execution_note: str
    attempts: list[Attempt] = []
    final_answer: str | None = None
    final_model: dict | None = None
    impact: dict


def target_for(model: str, row) -> CallTarget | None:
    if row is None:
        return None
    return resolve(model, row.get("api_id"), row.get("company"), row.get("host"))


def callable_name(model: str, api_id: str | None) -> str | None:  # kept for backwards compatibility
    t = resolve(model, api_id)
    return t.litellm_model if t else None


def _sum_impacts(impacts: list[dict]) -> dict:
    out = {}
    for k in IMPACT_FIELDS:
        vals = [i.get(k) for i in impacts]
        out[k] = round(sum(vals), 6) if vals and all(v is not None for v in vals) else None
    return out


def route(prompt: str, *, messages: list[dict] | None = None, output_length: str | None = None,
          execute: bool = False, priorities: dict[str, float] | None = None, baseline_model: str | None = None,
          use_llm_classifier: bool = False, analysis_text: str | None = None) -> RouteResult:
    s = get_settings()
    analysis = analyze_request(analysis_text or prompt, use_llm=use_llm_classifier)
    length = output_length or analysis.suggested_output_length
    table = load_table()
    selection, ranked = select_model(table, analysis, length, priorities=priorities,
                                     baseline_strategy=s.baseline_strategy, baseline_model=baseline_model)
    by_model = {r["model"]: r for _, r in ranked.iterrows()}

    attempts: list[Attempt] = []
    final_answer, final_model = None, None
    if not execute:
        status, note = "not_requested", "Selection only: no model was called."
    elif not s.enable_execution:
        status, note = "disabled", "Execution is turned off on the backend (ENABLE_EXECUTION=false)."
    else:
        selected = selection.selected_model["model"]
        order = [selected] + [m for m in escalation_ladder(ranked, selected) if m != selected]
        # Only models mapped in ROUTER_MODEL_MAP are callable. Preference order:
        # 1) the recommended model and its escalation ladder, 2) other eligible models by rank,
        # 3) mapped models below the quality floor (flagged), 4) ROUTER_FALLBACK_MODEL (not in dataset).
        is_callable = lambda m: target_for(m, by_model[m]) is not None  # noqa: E731
        candidates = [m for m in order if is_callable(m)]
        tier_note = ""
        if not candidates:
            candidates = [r["model"] for _, r in ranked.iterrows() if r["eligible"] and is_callable(r["model"])]
        if not candidates:
            below = [r["model"] for _, r in ranked.sort_values("quality_score", ascending=False).iterrows()
                     if is_callable(r["model"])]
            if below:
                candidates = below
                tier_note = "No mapped model meets the quality floor; used the strongest mapped model instead. "
        if candidates and candidates[0] != selected and not tier_note:
            tier_note = f"Recommended model '{selected}' is not mapped as callable; used the best mapped eligible model. "
        plan = [(m, target_for(m, by_model[m]), by_model[m]) for m in candidates]
        if s.fallback_model:
            plan.append((s.fallback_model.split("/", 1)[-1],
                         CallTarget(s.fallback_model, s.fallback_model.split("/", 1)[0], "fallback"), None))
        if not plan:
            status, note = "no_callable_model", ("None of the models is mapped in ROUTER_MODEL_MAP and no "
                                                 "ROUTER_FALLBACK_MODEL is set; returning the recommendation only.")
        else:
            msgs = messages or [{"role": "user", "content": prompt}]
            status, successes = "best_effort", 0
            for name, tgt, row in plan:
                if successes >= 1 + s.max_escalations:
                    break
                lm = tgt.litellm_model
                is_fallback = row is None
                if row is not None:
                    est = impact_of(row)
                    if tgt.match in ("other_host", "equivalent"):
                        est["basis"] += (f"; estimate is for '{name}' as hosted in the dataset ({row.get('host')}), "
                                         f"the call went to {lm} ({tgt.match.replace('_', ' ')})")
                else:
                    est = {**{k: None for k in IMPACT_FIELDS},
                           "basis": "not estimated: fallback model is not in the dataset"}
                api_id = row.get("api_id") if row is not None else None
                try:
                    res = client.complete(lm, msgs, max_tokens=int(LENGTHS[length] * 1.5), params=tgt.params or None)
                except LLMUnavailable as exc:
                    # e.g. model decommissioned by the provider, bad key, rate limit: try the next candidate
                    attempts.append(Attempt(model=name, api_id=api_id, litellm_model=lm, status="error",
                                            estimated_impact=est, error=exc.message))
                    continue
                successes += 1
                ev = evaluate_answer(prompt, res.text, analysis.categories, length)
                attempts.append(Attempt(model=name, api_id=api_id, litellm_model=lm, status="success",
                                        answer=res.text, input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                                        latency_s=res.latency_s, evaluation=ev, estimated_impact=est))
                final_answer = res.text
                final_model = {"model": name, "api_id": api_id,
                               "provider": row.get("company") if row is not None else lm.split("/", 1)[0],
                               "litellm_model": lm, "fallback": is_fallback, "match": tgt.match}
                if ev.passed:
                    status = "fallback" if is_fallback else ("accepted" if successes == 1 else "accepted_after_escalation")
                    break
            if not any(a.status == "success" for a in attempts):
                status = "all_calls_failed"
            failed = [f"{a.model} ({a.error})" for a in attempts if a.status == "error"]
            note = tier_note + {
                "accepted": "The answer passed the quality check.",
                "accepted_after_escalation": "Escalated to a stronger model after a failed quality check.",
                "fallback": "Answered by ROUTER_FALLBACK_MODEL (not in the dataset: no impact estimate).",
                "best_effort": "No answer passed the quality threshold; returned the last answer.",
                "all_calls_failed": "Every model call failed.",
            }.get(status, "") + (f" Failed calls: {'; '.join(failed)}." if failed else "")

    sel_impact = {k: selection.selected_model["estimated_impact_per_query"].get(k) for k in IMPACT_FIELDS}
    base_impact = {k: selection.baseline_model["estimated_impact_per_query"].get(k) for k in IMPACT_FIELDS}
    executed = [a.estimated_impact for a in attempts if a.status == "success"]
    if executed:
        # _sum_impacts returns None per indicator if any executed model has no dataset value (e.g. fallback model)
        actual = _sum_impacts(executed)
        total_note = ("sum over executed attempts (escalations included)" if actual.get("energy_wh") is not None
                      else "not estimated: an executed model is not in the dataset")
    else:
        actual, total_note = sel_impact, "single query on the selected model (nothing executed)"
    impact = {
        "basis": "dataset_estimate: per-query Combined-scenario means for the output-length category; "
                 "not a measurement of this request.",
        "output_length": length,
        "selected_model_per_query": sel_impact,
        "baseline_model_per_query": base_impact,
        "generation_total": actual,
        "generation_total_note": total_note,
        "savings_vs_baseline": savings(base_impact, actual),
    }
    return RouteResult(analysis=analysis, selection=selection, execution_status=status, execution_note=note,
                       attempts=attempts, final_answer=final_answer, final_model=final_model, impact=impact)


def helper_call_impact(model_name: str, n_calls: int) -> dict:
    """Dataset estimate for helper-LLM calls (extraction, summary, judge), if the helper model is in the dataset."""
    if n_calls <= 0:
        return {"calls": 0, "estimate": None, "note": "No helper LLM calls (deterministic Python path)."}
    try:
        table = load_table()
    except Exception:
        return {"calls": n_calls, "estimate": None, "note": "Dataset unavailable."}
    df = table.for_length("short")
    name = model_name.split("/")[-1]
    match = df[(df["api_id"].astype(str) == name) | (df["model"].astype(str) == name)] if "api_id" in df else df[df["model"] == name]
    if match.empty:
        return {"calls": n_calls, "estimate": None,
                "note": f"Helper model '{model_name}' not in dataset: overhead not estimated (unmeasured)."}
    per = impact_of(match.iloc[0])
    return {"calls": n_calls,
            "estimate": {k: round(per[k] * n_calls, 6) if per.get(k) is not None else None for k in IMPACT_FIELDS},
            "note": "Upper-bound estimate using the 'Short' (300 output tokens) category per call."}


def dataset_models(length: str = "medium") -> list[dict]:
    table = load_table()
    df = table.for_length(length)
    cols = ["model", "api_id", "company", "size", "host", "intelligence_index", "ttft_s", "median_tokens_per_s",
            *IMPACT_FIELDS.values(), "latest_snapshot", "days_since_seen"]
    cols = [c for c in cols if c in df]
    out = df[cols].sort_values("model").astype(object).where(pd.notna(df[cols]), None)
    records = out.to_dict(orient="records")
    max_age = get_settings().max_snapshot_age_days
    for r in records:  # same rule the selector uses to exclude likely-retired models
        r["active"] = not (max_age > 0 and r.get("days_since_seen") is not None and r["days_since_seen"] > max_age)
        t = resolve(r["model"], r.get("api_id"), r.get("company"), r.get("host"))
        r["callable"] = {"litellm_model": t.litellm_model, "match": t.match} if t else None
    return records
