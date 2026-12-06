"""Step 3: model selection - rank candidates and pick the best balanced model.

1. Score every model for the request's output-length category.
2. Exclude models lacking minimum data (no quality data at all, or no Combined energy) - with reasons.
3. Eligible = quality >= quality floor (floor rises with complexity), so simple tasks
   can go to small models and complex ones cannot.
4. final = wq*quality + wp*performance + we*environment  (missing performance -> weights renormalised, flagged).
5. Baseline for comparison = the strategy in BASELINE_STRATEGY (default: always the
   highest Intelligence Index model, i.e. "use the flagship for everything").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel

from backend.components.llm_router.dataset import LENGTHS, ModelTable
from backend.components.llm_router.request_analyzer import RequestAnalysis
from backend.components.llm_router.scoring import (
    environment_scores, global_weights, performance_scores, quality_floor, quality_scores, safe, tier_labels,
)
from backend.core.config import get_settings
from backend.core.exceptions import NoEligibleModel, ValidationFailed

IMPACT_FIELDS = {
    "energy_wh": "mean_combined_energy_wh",
    "carbon_gco2e": "mean_combined_carbon_g",
    "water_site_ml": "mean_combined_water_site_ml",
    "water_source_ml": "mean_combined_water_source_ml",
    "water_total_ml": "mean_combined_water_total_ml",
}


class Selection(BaseModel):
    output_length: str
    output_tokens_assumed: int
    global_weights: dict[str, float]
    weighting_rules: list[str]
    quality_floor: float
    ranked_models: list[dict]
    selected_model: dict
    baseline_model: dict
    excluded_models: list[dict]
    data_coverage: dict
    explanation: str


def impact_of(row: pd.Series) -> dict:
    out = {k: safe(round(float(row[c]), 6)) if c in row and pd.notna(row[c]) else None for k, c in IMPACT_FIELDS.items()}
    out["energy_wh_std"] = safe(row.get("std_combined_energy_wh"))
    out["basis"] = "dataset_estimate (Combined scenario, mean of recent snapshots)"
    return out


def _identity(row: pd.Series) -> dict:
    return {
        "model": row["model"], "api_id": safe(row.get("api_id")), "provider": safe(row.get("company")),
        "size": safe(row.get("size")), "host": safe(row.get("host")), "hardware": safe(row.get("hardware")),
        "context_window": safe(row.get("context_window")), "tier": row.get("tier"),
    }


def _model_entry(row: pd.Series, categories: dict) -> dict:
    return {
        **_identity(row),
        "final_score": safe(round(row["final_score"], 4)) if pd.notna(row["final_score"]) else None,
        "quality_score": safe(round(row["quality_score"], 4)),
        "performance_score": safe(round(row["performance_score"], 4)) if pd.notna(row["performance_score"]) else None,
        "environment_score": safe(round(row["environment_score"], 4)),
        "quality_coverage": safe(row["quality_coverage"]),
        "quality_proxy_categories": [c for c in str(row["quality_proxy_categories"]).split(",") if c],
        "category_quality": {c: safe(round(row[f"q_{c}"], 4)) if pd.notna(row[f"q_{c}"]) else None for c in categories},
        "intelligence_index": safe(row.get("intelligence_index")),
        "performance": {"ttft_s": safe(row.get("ttft_s")), "median_tokens_per_s": safe(row.get("median_tokens_per_s")),
                        "est_response_time_s": safe(row.get("est_response_time_s"))},
        "estimated_impact_per_query": impact_of(row),
        "eligible": bool(row["eligible"]),
        "snapshots_used": safe(row.get("snapshots_used")),
        "latest_snapshot": row.get("latest_snapshot"),
        "length_latest_snapshot": row.get("length_latest_snapshot"),
    }


def score_models(table: ModelTable, analysis: RequestAnalysis, output_length: str,
                 priorities: dict[str, float] | None = None) -> tuple[pd.DataFrame, dict, list[str], float, list[dict]]:
    if output_length not in LENGTHS:
        raise ValidationFailed(f"output_length must be one of {list(LENGTHS)}")
    df = table.for_length(output_length).reset_index(drop=True)
    if df.empty:
        raise NoEligibleModel(f"No dataset rows for output length '{output_length}'.")

    excluded: list[dict] = []
    max_age = get_settings().max_snapshot_age_days
    if "days_since_seen" in df and max_age > 0:
        stale = df["days_since_seen"] > max_age
        for _, r in df[stale].iterrows():
            excluded.append({"model": r["model"], "reason": f"not in the last {max_age} days of snapshots "
                                                            f"(last seen {r['latest_snapshot']}); likely retired"})
        df = df[~stale].reset_index(drop=True)
    has_env = df["mean_combined_energy_wh"].notna()
    for m in df.loc[~has_env, "model"]:
        excluded.append({"model": m, "reason": "missing Combined energy estimate for this output length"})
    df = df[has_env].reset_index(drop=True)

    df = df.join(quality_scores(df, analysis.categories, table.benchmark_keys))
    no_q = df["quality_score"].isna()
    for m in df.loc[no_q, "model"]:
        excluded.append({"model": m, "reason": "no benchmark data for the task categories nor Intelligence Index"})
    df = df[~no_q].reset_index(drop=True)
    if df.empty:
        raise NoEligibleModel("No model has both quality and environmental data.", {"excluded": excluded})

    df = df.join(performance_scores(df, output_length)).join(environment_scores(df))
    df["tier"] = tier_labels(df)
    weights, rules = global_weights(analysis.complexity, analysis.quality_requirement, analysis.time_sensitive, priorities)

    wq, wp, we = weights["quality"], weights["performance"], weights["environment"]
    perf = df["performance_score"]
    full = wq * df["quality_score"] + wp * perf.fillna(0) + we * df["environment_score"]
    no_perf = (wq * df["quality_score"] + we * df["environment_score"]) / (wq + we)
    df["final_score"] = full.where(perf.notna(), no_perf)
    df["performance_missing"] = perf.isna()

    floor = quality_floor(df["quality_score"], analysis.complexity, analysis.quality_requirement)
    df["eligible"] = df["quality_score"] >= floor - 1e-9
    return df, weights, rules, floor, excluded


def pick_baseline(df: pd.DataFrame, strategy: str, baseline_model: str | None = None) -> pd.Series:
    if baseline_model:
        match = df[(df["model"] == baseline_model) | (df["api_id"] == baseline_model)]
        if not match.empty:
            return match.iloc[0]
    if strategy == "max_quality_for_task":
        return df.sort_values("quality_score", ascending=False).iloc[0]
    if "intelligence_index" in df and df["intelligence_index"].notna().any():
        return df.sort_values("intelligence_index", ascending=False, na_position="last").iloc[0]
    return df.sort_values("quality_score", ascending=False).iloc[0]


def select_model(table: ModelTable, analysis: RequestAnalysis, output_length: str, *,
                 priorities: dict[str, float] | None = None, baseline_strategy: str = "max_intelligence",
                 baseline_model: str | None = None, top_k: int = 10) -> tuple[Selection, pd.DataFrame]:
    df, weights, rules, floor, excluded = score_models(table, analysis, output_length, priorities)
    ranked = df.sort_values(["eligible", "final_score"], ascending=[False, False]).reset_index(drop=True)
    best = ranked.iloc[0]
    baseline = pick_baseline(df, baseline_strategy, baseline_model)

    cov = {
        "candidates_scored": int(len(df)),
        "models_excluded": len(excluded),
        "eligible_models": int(df["eligible"].sum()),
        "selected_quality_coverage": safe(best["quality_coverage"]),
        "selected_uses_intelligence_index_proxy_for": [c for c in str(best["quality_proxy_categories"]).split(",") if c],
        "performance_missing_for": df.loc[df["performance_missing"], "model"].tolist(),
        "dataset": {"source": table.source, "raw_rows": table.n_rows_raw, "snapshot_range": table.snapshot_range},
    }
    top_cats = ", ".join(f"{k} {v:.0%}" for k, v in list(analysis.categories.items())[:3])
    explanation = (
        f"Task looks like {top_cats} (complexity {analysis.complexity:.2f}). Weights: quality {weights['quality']:.0%}, "
        f"performance {weights['performance']:.0%}, environment {weights['environment']:.0%}. "
        f"{int(df['eligible'].sum())} of {len(df)} models meet the quality floor ({floor:.2f}). "
        f"{best['model']} ranks first with quality {best['quality_score']:.2f}, environment {best['environment_score']:.2f}"
        + (f", performance {best['performance_score']:.2f}" if pd.notna(best['performance_score']) else ", performance n/a")
        + f". Estimates are for a {output_length.replace('_', ' ')} answer (~{LENGTHS[output_length]} output tokens)."
    )
    sel = Selection(
        output_length=output_length, output_tokens_assumed=LENGTHS[output_length],
        global_weights=weights, weighting_rules=rules, quality_floor=round(floor, 4),
        ranked_models=[_model_entry(r, analysis.categories) for _, r in ranked.head(top_k).iterrows()],
        selected_model=_model_entry(best, analysis.categories),
        baseline_model={**_model_entry(baseline, analysis.categories), "strategy": baseline_model or baseline_strategy},
        excluded_models=excluded, data_coverage=cov, explanation=explanation,
    )
    return sel, ranked


def escalation_ladder(ranked: pd.DataFrame, current_model: str, min_step: float = 0.05) -> list[str]:
    """Models with clearly higher quality than the current one, best balanced first."""
    cur = ranked[ranked["model"] == current_model]
    if cur.empty:
        return []
    q = float(cur.iloc[0]["quality_score"])
    stronger = ranked[ranked["quality_score"] >= q + min_step].copy()
    # prefer a modest step up (balanced score) rather than jumping straight to the biggest model
    return stronger.sort_values("final_score", ascending=False)["model"].tolist()


def savings(baseline: dict, optimized: dict) -> dict:
    out = {}
    for k in IMPACT_FIELDS:
        b, o = baseline.get(k), optimized.get(k)
        if b is None or o is None or b == 0:
            out[k] = None
        else:
            out[k] = {"baseline": round(b, 6), "optimized": round(o, 6), "saving_pct": round((b - o) / b * 100, 2)}
    return out


def nan_to_none(d):
    if isinstance(d, dict):
        return {k: nan_to_none(v) for k, v in d.items()}
    if isinstance(d, list):
        return [nan_to_none(v) for v in d]
    if isinstance(d, float) and np.isnan(d):
        return None
    return d
