from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from backend.components.prompt_reorganizer.pipeline import reorganize
from backend.components.prompt_reorganizer.schemas import ReorganizeResult
from backend.schemas.requests import PromptOptimizeRequest

router = APIRouter(prefix="/prompts", tags=["Prompt Reorganizer"])


@router.post("/optimize", response_model=ReorganizeResult)
async def optimize_prompt(req: PromptOptimizeRequest) -> ReorganizeResult:
    """Restructure a raw prompt into validated Markdown (falls back to the original if validation fails)."""
    return await run_in_threadpool(reorganize, req.prompt, use_llm=req.use_llm, llm_validate=req.llm_validate)
