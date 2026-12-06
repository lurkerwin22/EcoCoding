"""Step 2-3 core: quality / performance / environmental scores and dynamic weighting.

All three scores are in [0, 1] and "higher is better".

Quality (task-specific)
    For each task category c with weight w_c, q_c(model) = mean of the model's
    min-max normalised benchmarks mapped to c (missing benchmarks are skipped,
    never treated as 0). If a model has none of c's benchmarks, the Intelligence
    Index is used as a proxy and flagged. quality = sum_c w_c q_c / sum_c w_c
    (over categories with data). `coverage` = weight share measured directly.

Performance
    estimated response time = TTFT + output_tokens / (median tokens/s), using the
    output-length category's token count. Score = 1 - minmax(log(time)).
    Log scale because TTFT ranges from <1s to >230s for reasoning models.

Environment (Combined scenario, chosen output-length category)
    score = 1 - [0.4 minmax(log energy) + 0.4 minmax(log carbon) + 0.2 minmax(log total water)]
    so lower consumption => higher score.

Global weights (documented rules, see `global_weights`)
    start from base weights, shift weight from environment to quality as complexity
    rises, add quality for high-accuracy requests and performance for urgent ones.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backend.components.llm_router.dataset import LENGTHS

CATEGORY_BENCHMARKS: dict[str, list[str]] = {
    "coding": ["livecodebench", "scicode", "humaneval", "terminal_bench"],
    "mathematics": ["aime_2025", "aime_2024", "math_500"],
    "reasoning": ["hle", "gpqa", "mmlu_pro"],
    "science": ["gpqa", "critpt", "scicode"],
    "instruction_following": ["ifbench"],
    "long_context": ["aa_lcr"],
    "tool_use": ["terminal_bench", "tau2_telecom", "apex_agents", "gdpval"],
    "knowledge": ["omniscience_accuracy", "omniscience_non_hallucination", "omniscience_index", "mmlu_pro"],
    "vision": ["mmmu_pro"],
    "general": ["intelligence_index"],
}

BASE_WEIGHTS = {"quality": 0.40, "performance": 0.20, "environment": 0.40}
ENV_INDICATOR_WEIGHTS = {"mean_combined_energy_wh": 0.4, "mean_combined_carbon_g": 0.4, "mean_combined_water_total_ml": 0.2}


def minmax(series: pd.Series, log: bool = False) -> pd.Series:
    s = series.astype(float)
    if log:
        s = np.log(s.where(s > 0))
    lo, hi = s.min(skipna=True), s.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi):
        return pd.Series(np.nan, index=series.index)
    if hi - lo < 1e-12:
        return s.where(s.isna(), 1.0)
    return (s - lo) / (hi - lo)


def global_weights(complexity: float, quality_requirement: str, time_sensitive: bool,
                   override: dict[str, float] | None = None) -> tuple[dict[str, float], list[str]]:
    if override:
        total = sum(max(0.0, v) for v in override.values()) or 1.0
        w = {k: round(max(0.0, override.get(k, 0.0)) / total, 4) for k in BASE_WEIGHTS}
        return w, ["User-provided priorities override the rules."]
    w = dict(BASE_WEIGHTS)
    rules = [f"Base weights {BASE_WEIGHTS}."]
    shift = round(0.30 * complexity, 4)
    w["quality"] += shift
    w["environment"] -= shift
    rules.append(f"Complexity {complexity:.2f}: moved {shift:.2f} from environment to quality.")
    if quality_requirement == "high":
        w["quality"] += 0.10
        w["environment"] -= 0.10
        rules.append("High-accuracy wording detected: +0.10 quality, -0.10 environment.")
    if time_sensitive:
        w["performance"] += 0.15
        w["quality"] -= 0.05
        w["environment"] -= 0.10
        rules.append("Time-sensitive wording detected: +0.15 performance.")
    w = {k: max(0.10, v) for k, v in w.items()}
    total = sum(w.values())
    return {k: round(v / total, 4) for k, v in w.items()}, rules


def quality_scores(df: pd.DataFrame, categories: dict[str, float], benchmark_keys: list[str]) -> pd.DataFrame:
    norm = {b: minmax(df[b]) for b in benchmark_keys if b in df and df[b].notna().any()}
    proxy = norm.get("intelligence_index")
    q_num = pd.Series(0.0, index=df.index)
    q_den = pd.Series(0.0, index=df.index)
    direct = pd.Series(0.0, index=df.index)
    proxy_used = pd.Series("", index=df.index, dtype=object)
    per_cat = {}
    for cat, w in categories.items():
        benches = [norm[b] for b in CATEGORY_BENCHMARKS.get(cat, []) if b in norm]
        cat_score = pd.concat(benches, axis=1).mean(axis=1, skipna=True) if benches else pd.Series(np.nan, index=df.index)
        has_direct = cat_score.notna()
        if proxy is not None:
            use_proxy = ~has_direct & proxy.notna()
            cat_score = cat_score.where(has_direct, proxy)
            proxy_used = proxy_used.where(~use_proxy, proxy_used + cat + ",")
        per_cat[cat] = cat_score
        avail = cat_score.notna()
        q_num += (cat_score.fillna(0) * w).where(avail, 0)
        q_den += pd.Series(w, index=df.index).where(avail, 0)
        direct += pd.Series(w, index=df.index).where(has_direct, 0)
    out = pd.DataFrame(index=df.index)
    out["quality_score"] = (q_num / q_den).where(q_den > 0)
    out["quality_coverage"] = direct.round(4)
    out["quality_proxy_categories"] = proxy_used.str.rstrip(",")
    for cat, s in per_cat.items():
        out[f"q_{cat}"] = s
    return out


def performance_scores(df: pd.DataFrame, length: str) -> pd.DataFrame:
    out_tokens = LENGTHS[length]
    ttft = df["ttft_s"].where(df["ttft_s"].notna(), df.get("median_first_chunk_s"))
    tps = df["median_tokens_per_s"].where(df["median_tokens_per_s"] > 0)
    resp_time = ttft + out_tokens / tps
    out = pd.DataFrame(index=df.index)
    out["est_response_time_s"] = resp_time.round(2)
    out["performance_score"] = 1 - minmax(resp_time, log=True)
    return out


def environment_scores(df: pd.DataFrame) -> pd.DataFrame:
    parts, weights = [], []
    for col, w in ENV_INDICATOR_WEIGHTS.items():
        if col in df and df[col].notna().any():
            parts.append(minmax(df[col], log=True) * w)
            weights.append(w)
    out = pd.DataFrame(index=df.index)
    if not parts:
        out["environment_score"] = np.nan
        return out
    combined = pd.concat(parts, axis=1)
    # renormalise per row over indicators that are present
    present = pd.concat([p.notna() * w for p, w in zip(parts, weights)], axis=1).sum(axis=1)
    out["environment_score"] = (1 - combined.sum(axis=1, skipna=True) / present).where(present > 0)
    return out


HARD_CATEGORIES = ("coding", "mathematics", "reasoning", "science", "tool_use")


def quality_floor(qualities: pd.Series, complexity: float, quality_requirement: str,
                  categories: dict[str, float] | None = None) -> float:
    """Minimum quality an eligible model must reach (quantile of candidates).

    quantile = 0.15 + 0.70*complexity (+0.20 if hard domains dominate) (+0.10 if high accuracy), capped at 0.95.
    """
    hard = sum((categories or {}).get(c, 0.0) for c in HARD_CATEGORIES)
    q = 0.15 + 0.70 * complexity + (0.20 if hard >= 0.5 else 0.0) + (0.10 if quality_requirement == "high" else 0.0)
    q = min(0.95, q)
    vals = qualities.dropna()
    return float(vals.quantile(q)) if len(vals) else 0.0


def tier_labels(df: pd.DataFrame) -> pd.Series:
    ii = df["intelligence_index"] if "intelligence_index" in df else pd.Series(np.nan, index=df.index)
    if ii.notna().sum() >= 3:
        lo, hi = ii.quantile(1 / 3), ii.quantile(2 / 3)
        return ii.map(lambda v: "unknown" if pd.isna(v) else ("small" if v <= lo else "medium" if v <= hi else "powerful"))
    return pd.Series("unknown", index=df.index)


def safe(v):
    if v is None:
        return None
    try:
        if isinstance(v, (float, np.floating)) and (math.isnan(v) or math.isinf(v)):
            return None
    except TypeError:
        pass
    if isinstance(v, np.generic):
        return v.item()
    return v
