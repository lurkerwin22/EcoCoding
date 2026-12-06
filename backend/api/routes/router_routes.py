from typing import Literal

from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from backend.components.llm_router.dataset import column_report, load_table
from backend.components.llm_router.request_analyzer import RequestAnalysis, analyze_request
from backend.components.llm_router.router import dataset_models, route
from backend.core.config import get_settings
from backend.schemas.requests import RouteRequest

router = APIRouter(prefix="/router", tags=["LLM Router"])


@router.post("/analyze", response_model=RequestAnalysis)
async def analyze(req: RouteRequest) -> RequestAnalysis:
    return analyze_request(req.optimized_prompt)


@router.post("/select")
async def select(req: RouteRequest) -> dict:
    """Rank models for the prompt; with execute=true (and ENABLE_EXECUTION) also call, evaluate and escalate."""
    res = await run_in_threadpool(
        route, req.optimized_prompt, output_length=req.output_length, execute=req.execute,
        priorities=req.priorities.model_dump() if req.priorities else None, baseline_model=req.baseline_model)
    return res.model_dump()


@router.get("/models")
async def models(output_length: Literal["short", "medium", "long", "extra_long"] = "medium") -> list[dict]:
    """Per-model dataset values used by the router (no invented values: missing = null)."""
    return await run_in_threadpool(dataset_models, output_length)


@router.get("/dataset/status")
async def dataset_status() -> dict:
    table = await run_in_threadpool(load_table)
    df = table.df
    return {"source": table.source, "raw_rows": table.n_rows_raw, "models": int(df["model"].nunique()),
            "providers": int(df["company"].nunique()) if "company" in df else None,
            "snapshot_range": table.snapshot_range, "recent_snapshots_averaged": get_settings().recent_snapshots,
            "columns": column_report(table)}


@router.get("/callable-models")
async def callable_models(output_length: Literal["short", "medium", "long", "extra_long"] = "medium") -> dict:
    """Dataset models the router may call with the current keys/config (availability is checked at call time)."""
    s = get_settings()
    rows = await run_in_threadpool(dataset_models, output_length)
    callable_rows = [{"model": r["model"], "api_id": r["api_id"], "provider": r["company"], "active": r["active"],
                      **r["callable"]} for r in rows if r["callable"]]
    from backend.components.llm_router.providers import configured_providers
    return {"execution_enabled": s.enable_execution, "auto_map": s.auto_map,
            "allow_equivalents": s.allow_equivalents, "providers_with_keys": configured_providers(),
            "fallback_model": s.fallback_model or None, "count": len(callable_rows), "models": callable_rows}
