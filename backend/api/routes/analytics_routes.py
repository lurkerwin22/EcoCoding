from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from backend.api.dependencies import get_metrics
from backend.components.llm_router.router import route
from backend.components.prompt_reorganizer.pipeline import reorganize
from backend.schemas.requests import CompareRequest

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/overview")
async def overview() -> dict:
    return get_metrics().overview()


@router.get("/history")
async def history(limit: int = 50) -> list[dict]:
    return get_metrics().history(min(max(limit, 1), 500))


def _compare(req: CompareRequest) -> dict:
    reorg = reorganize(req.prompt)
    res = route(reorg.optimized_prompt, output_length=req.output_length, baseline_model=req.baseline_model)
    sel, base = res.selection.selected_model, res.selection.baseline_model
    return {
        "output_length": res.selection.output_length,
        "baseline": {"prompt_tokens": reorg.original_tokens, "model": base["model"], "api_id": base["api_id"],
                     "strategy": base["strategy"], "quality_score": base["quality_score"],
                     "performance": base["performance"], "impact_per_query": base["estimated_impact_per_query"]},
        "optimized": {"prompt_tokens": reorg.optimized_tokens, "model": sel["model"], "api_id": sel["api_id"],
                      "quality_score": sel["quality_score"], "performance": sel["performance"],
                      "impact_per_query": sel["estimated_impact_per_query"]},
        "token_reduction_percentage": reorg.token_reduction_percentage,
        "environmental_savings": res.impact["savings_vs_baseline"],
        "quality_delta": round(sel["quality_score"] - base["quality_score"], 4),
        "basis": res.impact["basis"],
    }


@router.post("/compare")
async def compare(req: CompareRequest) -> dict:
    """Baseline (original prompt + baseline model) vs optimized (reorganized prompt + routed model)."""
    return await run_in_threadpool(_compare, req)
